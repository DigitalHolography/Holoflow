# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""NumPy oracles and deterministic edge cases for HoloDoppler workloads."""

import numpy as np


def inputs(x):
    rng = np.random.default_rng(x["input_seed"])
    pattern = x["doppler"]
    shape = x["inputs"]["x"]["shape"]
    t = shape[0]
    a = rng.uniform(0.03, 1.8, shape).astype("f4")
    cols = a.reshape(t, -1)
    if pattern in ("negentropy", "welch-average"):
        a = (a + 1j * rng.uniform(-1, 1, shape)).astype("c8")
        a[:, 0, 0] = 0
        if pattern == "negentropy":
            a[2, 0, 1], a[0, 0, 2] = np.nan, np.inf
    elif pattern == "gaussian-width":
        f = np.fft.fftfreq(t) * t
        cols[:, 0] = 0
        cols[:, 1] = np.exp(-0.5 * (f / 3) ** 2)
        cols[:, 2] = 1
        cols[0, 3], cols[0, 4] = np.nan, np.inf
    elif pattern == "cumulative-frequency":
        cols[:, :6] = 0
        cols[0, 1], cols[t // 2, 2] = 1, 1
        cols[0, 3], cols[1, 3] = 3, 1
        cols[1, 4], cols[2, 5] = -1, np.nan
    elif pattern == "joint-moments":
        cols[:, 0] = 1
    elif pattern in ("band-ratio", "directional-flatfield"):
        cols[:, 0] = 0
        cols[t // 2 :, 1] = 0
    elif pattern == "histogram-stretch":
        a = np.clip(a - 0.35, 0, 1)
        a[0] = 0.25
        a[1].flat[: a[1].size // 2] = 0
        a[1].flat[a[1].size // 2 :] = 1
        # Both requested CDF thresholds tie exactly on occupied bins.
        n = a[2].size
        a[2].flat[: n // 2] = 0.1
        a[2].flat[n // 2 : 7 * n // 8] = 0.4
        a[2].flat[7 * n // 8 :] = 0.9
    elif pattern == "masked-mean":
        a[0] = np.nan
        a[1] = 0
        a[2:, ::5, ::7] = np.nan
    elif pattern == "nyquist-score":
        cols[:, 0] = 0
        cols[0, 0] = 1
        if t % 2 == 0:
            # The center Nyquist bin has weight one. Its distant partner's
            # contribution rounds away, giving an exact 1/4 score.
            cols[:, 2] = 0
            cols[t // 2, 2], cols[0, 2] = 1, 3
    elif pattern == "pca-rank":
        a = np.sort(a.astype("f8"), axis=0)[::-1].copy()
        a[:, :3] = 0
        a[:, 1], a[0, 2], a[-1, 3:] = 1, 1, -0.01
    elif pattern == "peak-refinement":
        a[:, 0, 0] = a[:, -1, -1] = 0
        a[0, 0, 0] = a[0, -1, -1] = 4
        a[1] = 1
    elif pattern == "weighted-rows":
        a = np.triu(np.where(a < 1, 0, a), 1).astype("f8")
        a += a.T.copy()
        a[1] = a[:, 1] = 0
        y, z = (rng.normal(size=shape) for _ in range(2))
        return {"x": a, "sy": y - y.T, "sx": z - z.T}
    return {"x": np.ascontiguousarray(a)}


def gaussian_background(image):
    weights = np.exp(-0.5 * np.arange(-2, 3) ** 2)
    weights /= weights.sum()
    for axis in (0, 1):
        padded = np.pad(image, [(2, 2) if i == axis else (0, 0) for i in range(2)], mode="edge")
        image = np.einsum(
            "...k,k->...", np.lib.stride_tricks.sliding_window_view(padded, 5, axis), weights
        )
    return image


def negentropy(a):
    t = len(a)
    k = np.fft.fftfreq(t) * t
    mag = np.abs(a).astype("f8") * ((abs(k) >= 2) & (abs(k) <= 8))[:, None, None]
    out = [(mag * np.log(np.where(mag > 0, mag, 1))).sum(axis=0)]
    return out


def gaussian_width(a):
    t = len(a)
    psd = abs(a).astype("f8")
    lags = np.abs(np.fft.fft(psd, axis=0)[1:3])
    first, second = lags
    total = psd.sum(axis=0)
    tol = 100 * np.finfo("f8").eps * total
    valid = np.isfinite(total) & (total > 0) & (first > second) & (second > tol)
    scale = 2 * np.sqrt(2 * np.log(2)) * 100 * t / (np.pi * np.sqrt(6))
    out = [np.where(valid, scale * np.sqrt(np.log(first) - np.log(second)), 0.0)]
    return out


def cumulative_frequency(a):
    t = len(a)
    k = np.fft.fftfreq(t) * t
    folded = np.stack(
        [a[np.rint(abs(k)) == j].sum(axis=0, dtype="f8") for j in range(t // 2 + 1)]
    )
    cdf = folded.cumsum(axis=0)
    valid = (np.isfinite(a) & (a >= 0)).all(axis=0) & (cdf[-1] > 0)
    out = [np.where(valid, (cdf >= 0.75 * cdf[-1]).argmax(axis=0) * 100.0, 0.0)]
    return out


def band_ratio(a, variant):
    t = len(a)
    k = np.fft.fftfreq(t) * t
    freq = np.rint(abs(k))
    first = a[(freq > 1) & (freq < 5)].mean(axis=0)
    last = a[(freq > 6) & (freq < (7 if variant == "empty-band" else 12))].mean(axis=0)
    ratio = last / first
    out = [first, last, np.where(np.isfinite(ratio), ratio, 0)]
    return out


def joint_moments(a):
    t = len(a)
    k = np.fft.fftfreq(t) * t
    selected = (np.rint(abs(k)) > 1) & (np.rint(abs(k)) < 10)
    out = [
        (a[selected] * (100 * k[selected, None, None]) ** n).sum(axis=0) for n in range(3)
    ]
    return out


def welch_average(a, variant):
    t = len(a)
    taper = np.hanning(17)[:-1] if variant == "hann" else np.ones(16)
    powers = [
        abs(
            np.fft.fft(
                a[s : s + 16] * taper.astype("f4")[:, None, None], axis=0, norm="ortho"
            )
        )
        ** 2
        for s in range(0, t - 15, 8)
    ]
    out = [(np.mean(powers, axis=0) / np.mean(taper**2)).astype("f4")]
    return out


def histogram_stretch(a):
    result = []
    for frame in a:
        bins = np.floor(np.clip(frame, 0, 1) * 65535 + 0.5).astype("i4")
        cdf = np.bincount(bins.ravel(), minlength=65536).cumsum() / frame.size
        lo, hi = np.array([(cdf > 0.5).argmax(), (cdf >= 0.875).argmax()]) / 65535.0
        result.append(
            np.clip((frame - lo) / (hi - lo), 0, 1) if lo < hi else np.clip(frame, 0, 1)
        )
    out = [np.asarray(result, dtype="f4")]
    return out


def directional_flatfield(a, variant):
    t = len(a)
    pos, neg = a[1:8].sum(axis=0), a[t - 8 : t - 1].sum(axis=0)
    bg = pos + neg
    if variant == "gaussian":
        bg = gaussian_background(bg)
    out = []
    for image in (pos, neg):
        flat = np.where(bg > 0, image / bg, 0)
        out.append(
            (flat * image.sum(dtype="f8") / (flat.sum(dtype="f8") or 1)).astype("f4")
        )
    return out


def masked_mean(a):
    h, w = a.shape[-2:]
    yy, xx = np.ogrid[:h, :w]
    mask = ((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2 <= 1
    masked = np.where(mask, a, np.nan)
    mean = np.nanmean(masked, axis=(1, 2), keepdims=True)
    out = [a / mean]
    return out


def nyquist_score(a):
    t = len(a)
    weights = np.exp(-0.5 * ((0.5 - abs(np.fft.fftfreq(t))) * t) ** 2)
    score = (a * weights[:, None]).sum(axis=0) / a.sum(axis=0, dtype="f8")
    out = [score, ((np.arange(a.shape[1]) < 2) | (score >= 0.25)).astype("u1")]
    return out


def pca_rank(a, variant):
    t = len(a)
    energy = np.maximum(a.astype("f8"), 0)
    total = energy.sum(axis=0)
    prob = energy / np.where(total > 0, total, 1)
    if variant == "effective":
        rank = np.exp(-(prob * np.log(np.where(prob > 0, prob, 1))).sum(axis=0))
    elif variant == "participation":
        rank = 1 / (prob**2).sum(axis=0)
    else:
        rank = 1 + (prob.cumsum(axis=0) < (0.8 - np.finfo(a.dtype).eps * t)).sum(axis=0)
    out = [np.where(total > 0, np.minimum(t, np.ceil(rank)), 0).astype("u4")]
    return out


def peak_refinement(a):
    b, h, w = a.shape
    peaks = a.reshape(b, -1).argmax(axis=1)
    y = np.clip(peaks // w, 1, h - 2)
    col = np.clip(peaks % w, 1, w - 2)
    idx = np.arange(b)
    center = a[idx, y, col].astype("f8")
    out = []
    for coord, extent, dy, dx in [(y, h, 1, 0), (col, w, 0, 1)]:
        left = a[idx, y - dy, col - dx]
        right = a[idx, y + dy, col + dx]
        delta = 0.5 * (left - right) / (left - 2 * center.astype("f4") + right + 1e-12)
        out.append((coord + delta - extent // 2).astype("f4"))
    return out


def weighted_rows(a, sy, sx):
    t = len(a)
    rows = np.arange(t) != t // 2
    weights = a[rows].astype("f8")
    out = [
        weights.sum(axis=1) + 1e-12,
        -(weights * sy[rows]).sum(axis=1),
        -(weights * sx[rows]).sum(axis=1),
    ]
    return out


FORMULAS = {
    "negentropy": negentropy,
    "gaussian-width": gaussian_width,
    "cumulative-frequency": cumulative_frequency,
    "band-ratio": band_ratio,
    "joint-moments": joint_moments,
    "welch-average": welch_average,
    "histogram-stretch": histogram_stretch,
    "directional-flatfield": directional_flatfield,
    "masked-mean": masked_mean,
    "nyquist-score": nyquist_score,
    "pca-rank": pca_rank,
    "peak-refinement": peak_refinement,
    "weighted-rows": weighted_rows,
}


VARIANT_FORMULAS = {"pca-rank", "directional-flatfield", "welch-average", "band-ratio"}


def reference(x, arrays):
    import warnings

    kwargs = {"variant": x["variant"]} if x["doppler"] in VARIANT_FORMULAS else {}
    args = [arrays["sy"], arrays["sx"]] if x["doppler"] == "weighted-rows" else []
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = FORMULAS[x["doppler"]](arrays["x"], *args, **kwargs)
    return {**arrays, **dict(zip(x["outputs"], out, strict=True))}
