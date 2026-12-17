# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Offline, slice-at-a-time preview of an OCT depth archive."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zlib

import h5py
import numpy as np


def _png(path, pixels, *, phase=False):
    """Write 8-bit grayscale or indexed color PNG using unfiltered rows."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    height, width = pixels.shape
    header = struct.pack(">IIBBBBB", width, height, 8, 3 if phase else 0, 0, 0, 0)
    with path.open("wb") as stream:
        stream.write(b"\x89PNG\r\n\x1a\n")
        stream.write(chunk(b"IHDR", header))
        if phase:
            # Negative, zero and positive phase match the legend in the HTML.
            colors = np.array([[54, 118, 219], [236, 241, 238], [216, 79, 49]])
            palette = np.vstack([np.interp(np.arange(256), [0, 128, 255], channel) for channel in colors.T])
            stream.write(chunk(b"PLTE", palette.T.astype(np.uint8).tobytes()))
        rows = np.zeros((height, width + 1), dtype=np.uint8)
        rows[:, 1:] = pixels
        stream.write(chunk(b"IDAT", zlib.compress(rows.tobytes(), level=1)))
        stream.write(chunk(b"IEND", b""))


def _previews(archive, directory, volume, depth):
    raw, corrected, phase = (archive[name][volume, depth] for name in ("oct_xy_raw", "oct_xy", "cao_phase"))
    if not all(np.isfinite(image).all() for image in (raw, corrected, phase)):
        raise ValueError(f"Nonfinite preview at volume {volume}, depth window {depth}")
    # Share one linear stretch per XY comparison, including through the DC bin.
    low, high = np.percentile(np.stack((raw, corrected)), [0.2, 99.8])
    for key, image in (("raw", raw), ("corrected", corrected)):
        scaled = (image - low) * (255 / (high - low)) if high > low else np.zeros_like(image)
        _png(directory / f"{volume}-{depth}-{key}.png", np.rint(np.clip(scaled, 0, 255)))
    limit = float(np.max(np.abs(phase)))
    scaled = phase / (limit or 1) * 127.5 + 127.5
    _png(directory / f"{volume}-{depth}-phase.png", np.rint(scaled), phase=True)
    return [float(low), float(high), limit]


def _write_report(source, directory):
    assets = directory / "previews"
    with h5py.File(source, "r") as archive:
        required = {"oct_xy_raw", "oct_xy", "cao_phase", "cao_coefficients", "cao_depth_windows",
                    "cao_valid", "cao_feature_fraction", "cao_retained_fraction"}
        if not required.issubset(archive):
            raise ValueError(f"Missing depth report data: {sorted(required.difference(archive))}")
        coefficients = archive["cao_coefficients"]
        n, windows, _ = coefficients.shape
        data = dict(modes=archive.attrs["zernike_modes"].tolist(),
                    aspect=archive["oct_xy"].shape[-1] / archive["oct_xy"].shape[-2],
                    first=int(archive.attrs["first_frame"]), stride=int(archive.attrs["output_frame_stride"]),
                    gain=float(archive.attrs["cao_correction_gain"]), windows=archive["cao_depth_windows"][:].tolist(),
                    coefficients=coefficients[:].tolist(), scales=[], valid=archive["cao_valid"][:].tolist(),
                    retained=archive["cao_retained_fraction"][:].tolist(),
                    features=archive["cao_feature_fraction"][:].tolist())
        if "cao_pair_residuals" in archive:
            data["residual"] = np.median(archive["cao_pair_residuals"][:], axis=-1).tolist()
        assets.mkdir(parents=True, exist_ok=True)
        for t in range(n):
            data["scales"].append([_previews(archive, assets, t, z) for z in range(windows)])
    template = Path(__file__).with_name("depth_report.html").read_text(encoding="utf-8")
    page = directory / "comparison.html"
    page.write_text(template.replace("/*DATA*/", json.dumps(data, allow_nan=False)), encoding="utf-8")


def render_depth_report(source):
    """Finish every preview before replacing any part of an existing report."""
    source = Path(source)
    directory = source.with_suffix("")
    directory.mkdir(parents=True, exist_ok=True)
    page = directory / "comparison.html"
    with TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        _write_report(source, staging)
        assets = directory / "previews"
        assets.mkdir(exist_ok=True)
        for preview in (staging / "previews").iterdir():
            preview.replace(assets / preview.name)
        (staging / page.name).replace(page)
    return page
