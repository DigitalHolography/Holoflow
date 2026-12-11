# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import struct

import h5py
import numpy as np
import pytest

from holodoppler.config.models import RunConfig
from holodoppler.config.profiles import profiles


def corrected_image(image, sigma):
    radius = int(4 * sigma + 0.5)
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    weights /= weights.sum()
    def blur(line):
        return np.convolve(np.pad(line, radius, mode="symmetric"), weights, mode="valid")
    background = np.apply_along_axis(blur, 1, np.apply_along_axis(blur, 0, image))
    return np.divide(image, background, out=np.zeros_like(background), where=background != 0)


def config_for(tmp_path, method, images, products, *, window=None, sigma=1.5):
    frames, h, w = images.shape
    path = tmp_path / "input.holo"
    path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, w, h, frames,
                                 images.nbytes, 0, bytes(35)) + images.tobytes())
    cfg = profiles()["fast_" + method].model_dump()
    cfg["input"]["path"] = str(path)
    cfg["outputs"].update(products=products, batch_size=3)
    pipe = cfg["pipeline"]
    pipe["partitioning"]["window_size"] = 4
    if method == "fft":
        pipe["temporal_analysis"]["frequency_selection"]["ranges"] = [[1, 3]]
    else:
        pipe["temporal_analysis"]["components"] = [1, 4]
    pipe["postprocessing"]["flatfield"]["sigma_px"] = sigma
    if window:
        pipe["postprocessing"]["sliding_average"] = {"window_size": window, "discard_first": 1}
    return RunConfig.model_validate(cfg)


@pytest.mark.parametrize("method,primary,window", [
    ("fft", "moment0", None), ("fft", "moment0", 3),
    ("pca", "pca_sum", None), ("pca", "pca_sum", 3),
])
def test_recording_flatfield(tmp_path, hf, method, primary, window):
    from holodoppler.runtime.runner import run
    raw = np.random.default_rng(42).integers(0, 100, (28, 5, 7), dtype=np.uint16)
    corrected = primary + "_ff"
    cfg = config_for(tmp_path, method, raw, [corrected, primary], window=window)
    cfg.outputs.export_graphs = bool(shutil.which("dot"))
    with h5py.File(run(cfg)) as archive:
        images = archive[primary][:]
        base = images if not window else np.array([images[i:i+window].mean(0)
                                                   for i in range(1, len(images)-window+1)])
        expected = np.stack([corrected_image(image, 1.5) for image in base])
        series = archive[corrected]
        assert series.attrs["sigma_px"] == 1.5
        assert series.attrs["source"] == primary + ("_avg" if window else "")
        np.testing.assert_allclose(series[:], expected, rtol=2e-5, atol=1e-6)
        if window:
            assert series.attrs["first_frame"] == 4 and series.attrs["window_size"] == window
            pre = np.mean([corrected_image(im, 1.5) for im in images[1:1+window]], axis=0)
            assert not np.allclose(pre, expected[0], rtol=1e-3)
    if cfg.outputs.export_graphs:
        report, = tmp_path.glob("input_graphs/run-*/section_cuda_graphs.json")
        for kind, count in (("scipy.ndimage.correlate1d", 2), ("numpy.divide_or_zero", 1)):
            stages = [section for section in json.loads(report.read_text())
                      for task in section["tasks"] if task["kind"] == kind]
            assert len(stages) == count and all(s["launches"] > 0 for s in stages)

    cfg.outputs.export_graphs = False
    cfg.outputs.products = [corrected]
    with h5py.File(run(cfg, overwrite=True)) as archive:
        assert set(archive) == {corrected}
        np.testing.assert_allclose(archive[corrected][:], expected, rtol=2e-5, atol=1e-6)
    cfg.outputs.export_hdf5 = False
    assert run(cfg) is None


def test_fft_hidden_intensity(tmp_path, hf):
    from holodoppler.runtime.runner import run
    raw = np.random.default_rng(16).integers(0, 100, (28, 5, 7), dtype=np.uint16)
    cfg = config_for(tmp_path, "fft", raw, ["moment1", "moment0"], window=3)
    with h5py.File(run(cfg)) as ref:
        moment, average = ref["moment1"][:], ref["moment1_avg"][:]
        corrected = np.stack([corrected_image(im, 1.5) for im in ref["moment0_avg"]])
    cfg.outputs.products = ["moment0_ff", "moment1"]
    with h5py.File(run(cfg, overwrite=True)) as archive:
        assert set(archive) == {"moment0_ff", "moment1", "moment1_avg"}
        np.testing.assert_allclose(archive["moment0_ff"][:], corrected, rtol=2e-5)
        np.testing.assert_allclose(archive["moment1"][:], moment)
        np.testing.assert_allclose(archive["moment1_avg"][:], average)


def test_empty_corrected_stream(tmp_path, hf):
    from holodoppler.runtime.runner import run
    raw = np.zeros((8, 3, 5), dtype=np.uint16)
    cfg = config_for(tmp_path, "fft", raw, ["moment0_ff"], window=4)
    with h5py.File(run(cfg)) as archive:
        assert set(archive) == {"moment0_ff"}
        series = archive["moment0_ff"]
        assert series.shape == (0, 3, 5) and "first_frame" not in series.attrs


def test_constant_flatfield(tmp_path, hf):
    from holodoppler.computations.postprocessing import flatfield
    raw = np.stack((np.zeros((5, 7), "uint16"), np.full((5, 7), 23, "uint16")))
    cfg = config_for(tmp_path, "fft", raw, ["moment0_ff"], sigma=35)
    def graph():
        data = hf.sources.holofile(cfg.input.path, batch_size=1, loop=False).to("device")
        with hf.numpy.target():
            return hf.sinks.numpy(flatfield(data.astype(hf.numpy.float32),
                                            cfg.pipeline.postprocessing.flatfield))
    with hf.trace(graph).compile(capture=False) as execution:
        execution.start()
        zero, constant = execution.result()
    np.testing.assert_array_equal(zero, 0)
    np.testing.assert_allclose(constant, 1, rtol=2e-5)
