# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Window coefficients for spectral estimation."""

from operator import index


def get_window(window, Nx, fftbins=True):
    import numpy as np

    length = index(Nx)
    if length < 0:
        raise ValueError("Window length must be nonnegative")
    if length <= 1:
        return np.ones(length)
    args = ()
    if isinstance(window, tuple):
        window, *args = window
    elif isinstance(window, (int, float)):
        window, args = "kaiser", (window,)
    size = length + int(fftbins)
    position = np.arange(size, dtype=np.float64)
    center = (size - 1) / 2
    x = position / (size - 1)
    name = window.lower()
    cosines = {
        "hann": (0.5, 0.5), "hanning": (0.5, 0.5), "hamming": (0.54, 0.46),
        "blackman": (0.42, 0.5, 0.08), "blackmanharris": (0.35875, 0.48829, 0.14128, 0.01168),
        "nuttall": (0.3635819, 0.4891775, 0.1365995, 0.0106411),
        "flattop": (0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368),
    }
    if name in cosines:
        result = sum(value * np.cos(k * (2 * np.pi * x - np.pi)) for k, value in enumerate(cosines[name]))
    elif name in ("boxcar", "rect", "rectangular", "ones"):
        result = np.ones(size)
    elif name == "bartlett":
        result = 1 - np.abs(position - center) / center
    elif name in ("triangle", "triang"):
        result = 1 - np.abs(position - center) / ((size + size % 2) / 2)
    elif name == "cosine":
        result = np.sin(np.pi * (position + 0.5) / size)
    elif name == "bohman":
        r = np.abs(2 * x - 1)
        result = (1 - r) * np.cos(np.pi * r) + np.sin(np.pi * r) / np.pi
        result[[0, -1]] = 0
    elif name == "barthann":
        r = np.abs(x - .5)
        result = .62 - .48 * r + .38 * np.cos(2 * np.pi * r)
    elif name == "parzen":
        r = np.abs(position - center) / (size / 2)
        result = np.where(r <= 0.5, 1 - 6 * r**2 + 6 * r**3, 2 * (1 - r)**3)
    elif name == "lanczos":
        result = np.sinc(2 * x - 1)
    elif name == "kaiser" and len(args) == 1:
        result = np.kaiser(size, args[0])
    elif name == "tukey":
        alpha, = args or (0.5,)
        r = np.abs(2 * x - 1)
        result = np.ones(size) if alpha <= 0 else np.cos(np.pi / 2 * np.clip((r - 1 + alpha) / alpha, 0, 1))**2
    elif name == "gaussian" and len(args) == 1:
        result = np.exp(-0.5 * ((position - center) / args[0])**2)
    else:
        raise ValueError(f"Unsupported spectral window: {window!r}")
    return result[:length]
