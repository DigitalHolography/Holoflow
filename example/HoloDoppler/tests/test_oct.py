# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Check OCT cuts against independent, unfused NumPy operations."""

import struct

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from holodoppler.config.models import RunConfig
from holodoppler.config.profiles import profiles
from holodoppler.outputs.hdf5 import output_path, product_archive


def test_oct_configuration():
    cfg = profiles()["oct"]
    assert cfg.derived()["depth_bins"] == 512
    assert cfg.derived()["output_frequency_hz"] == 50000 / 512
    assert cfg.pipeline.cuts.z.interval("z", 512) == slice(66, 83)
    with pytest.raises(ValueError, match="x cut"):
        cfg.pipeline.view_shapes((512, 224))
    with pytest.raises(ValueError, match="y cut"):
        cfg.pipeline.view_shapes((171, 512))
    data = cfg.model_dump(mode="json")
    data["pipeline"]["cuts"]["z"]["start"] = 496
    with pytest.raises(ValidationError, match="z cut"):
        RunConfig.model_validate(data)
    data["pipeline"]["cuts"]["z"]["width"] = 15
    data["outputs"]["products"] = ["moment0"]
    with pytest.raises(ValidationError, match="products not available"):
        RunConfig.model_validate(data)


@pytest.mark.parametrize("profile", ["oct", "fast_fft", "fast_pca"])
def test_optional_filter(profile):
    data = profiles()[profile].model_dump(mode="json")
    pipeline = data["pipeline"]
    pipeline.pop("filter2d")
    assert RunConfig.model_validate(data).pipeline.filter2d is None
    pipeline["filter2d"] = dict(inner_radius=0, outer_radius=3)
    assert RunConfig.model_validate(data).pipeline.filter2d.inner_radius == 0
    pipeline["filter2d"]["inner_radius"] = 3
    with pytest.raises(ValidationError, match="inner_radius"):
        RunConfig.model_validate(data)


@pytest.mark.parametrize("changes", [
    dict(method="minmax"), dict(scope="per_frame"), dict(range=[99, 1]), dict(range=[-1, 100]),
    dict(range=[10, 10]), dict(products=[]), dict(products=["moment0"]), dict(products=["oct_xy", "oct_xy"]),
])
def test_invalid_oct_contrast(changes):
    data = profiles()["oct"].model_dump(mode="json")
    data["pipeline"]["postprocessing"]["contrast"].update(changes)
    with pytest.raises(ValidationError):
        RunConfig.model_validate(data)


@pytest.mark.parametrize("products,selected", [
    (["oct_xy", "oct_xz", "oct_yz"], ["oct_xz", "oct_yz"]),
    (["oct_yz", "oct_xy"], ["oct_xy", "oct_xz"]),
    (["oct_xy"], ["oct_xz"]),
    (["oct_xy"], None),
])
def test_oct_contrast_across_batches(tmp_path, products, selected):
    data = profiles()["oct"].model_dump(mode="json")
    data["input"]["path"] = str(tmp_path / "input.holo")
    data["outputs"] = dict(products=products, batch_size=2)
    post = data["pipeline"]["postprocessing"]
    if selected is None:
        post.pop("contrast")
    else:
        post["contrast"]["products"] = selected
    config = RunConfig.model_validate(data)
    views = {"oct_xy": np.arange(18, dtype=np.float32).reshape(3, 2, 3),
             "oct_xz": np.arange(36, dtype=np.float32).reshape(3, 4, 3) ** 2,
             "oct_yz": np.full((3, 2, 4), 7, dtype=np.float32)}
    shapes = {name: image.shape[1:] for name, image in views.items()}
    packed = np.concatenate([views[name].reshape(3, 1, -1) for name in products], axis=2)
    active = set(selected or []) & set(products)
    path = output_path(config)
    assert path.name == ("input_display.h5" if active else "input.h5")
    with product_archive(path, config, 3, view_shapes=shapes) as writer:
        writer.append(packed[:2])
        writer.append(packed[2:])
        assert not path.exists()
    with h5py.File(path) as output:
        assert set(output) == set(products)
        for name in products:
            expected = views[name]
            attrs = output[name].attrs
            if name in active:
                limits = np.percentile(expected, [0.5, 99.5]).astype(np.float32)
                expected = np.clip(expected, *limits)
                np.testing.assert_array_equal(attrs["display_limits"], limits)
                np.testing.assert_array_equal(attrs["percentiles"], [0.5, 99.5])
            else:
                assert "display_limits" not in attrs and "percentiles" not in attrs
            np.testing.assert_array_equal(output[name][:], expected)


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_nonfinite_contrast_preserves_archive(tmp_path, invalid):
    config = profiles()["oct"]
    config.outputs.products = ["oct_yz"]
    path = tmp_path / "input_display.h5"
    path.write_bytes(b"previous archive")
    with pytest.raises(ValueError, match="oct_yz.*nonfinite"):
        with product_archive(path, config, 1, overwrite=True, view_shapes={"oct_yz": (1, 2)}) as writer:
            writer.append(np.array([[[1, invalid]]], dtype=np.float32))
    assert path.read_bytes() == b"previous archive"


def reference(packet, method, filtered):
    """Keep filtering separate so a wrong combined mask or extra FFT scale is visible."""
    z, h, w = packet.shape
    dy, dx = 12e-6, 14e-6
    wavelength, distance = 852e-9, 0.002
    field = np.fft.fft(packet.astype(np.float64), axis=0)
    if filtered:
        radius = np.hypot((np.arange(h) - h // 2)[:, None], np.arange(w) - w // 2)
        mask = np.fft.ifftshift((radius >= 1) & (radius < 3))
        field = np.fft.ifft2(np.fft.fft2(field) * mask)
    if method == "angular_spectrum":
        fy, fx = np.fft.fftfreq(h, dy)[:, None], np.fft.fftfreq(w, dx)
        phase = 2 * np.pi * distance * np.sqrt(wavelength**-2 - fy**2 - fx**2)
        field = np.fft.ifft2(np.fft.fft2(field) * np.exp(1j * phase))
    else:
        y = (np.arange(h) - round(h / 2))[:, None] * dy
        x = (np.arange(w) - round(w / 2)) * dx
        chirp = np.exp(1j * np.pi * (x**2 + y**2) / (wavelength * distance))
        field = np.fft.fftshift(np.fft.fft2(field * chirp, norm="ortho"), axes=(-2, -1))
    magnitude = abs(field)
    return {"oct_xy": magnitude[1:3].mean(axis=0),
            "oct_xz": magnitude[:, 4, :],
            "oct_yz": magnitude[:, :, 2:7].mean(axis=2).T}


@pytest.mark.parametrize("method,filtered,names,spatial_ffts", [
    ("angular_spectrum", True, ["oct_yz", "oct_xy", "oct_xz"], 2),
    ("angular_spectrum", False, ["oct_yz"], 2),
    ("fresnel", True, ["oct_xy", "oct_xz", "oct_yz"], 3),
])
def test_oct_recording(tmp_path, hf, method, filtered, names, spatial_ffts):
    from holodoppler.pipeline import build_pipeline
    from holodoppler.runtime.runner import run

    raw = np.random.default_rng(59).integers(0, 256, (13, 5, 7), dtype=np.uint8)
    source = tmp_path / "input.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 7, 5, 13,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    data = profiles()["oct"].model_dump(mode="json")
    data["input"]["path"] = str(source)
    data["acquisition"]["pixel_pitch_m"] = [12e-6, 14e-6]
    data["pipeline"].update(
        partitioning=dict(window_size=4),
        postprocessing=dict(contrast=None),
        propagation=dict(method=method, distance_m=0.002),
        filter2d=dict(inner_radius=1, outer_radius=3) if filtered else None,
        cuts=dict(x=dict(start=2, width=4), y=dict(start=4, width=0), z=dict(start=1, width=1)),
    )
    data["outputs"] = dict(products=names, batch_size=2)
    config = RunConfig.model_validate(data)
    nodes = hf.trace(build_pipeline, config, 12).to_json()["nodes"].values()
    assert sum(node["type"] == "numpy.fft.fft2" for node in nodes) == spatial_ffts
    # Three distinct packets exercise a partial final download. Frame 13 is discarded.
    with h5py.File(run(config), "r") as archive:
        assert set(archive) == set(names)
        for i in range(3):
            expected = reference(raw[4*i:4*i+4], method, filtered)
            for name in names:
                image = expected[name]
                assert archive[name].shape == (3, *image.shape)
                assert archive[name].dtype == np.float32
                np.testing.assert_allclose(archive[name][i], image,
                                           rtol=2e-4, atol=1e-5 * image.max())
