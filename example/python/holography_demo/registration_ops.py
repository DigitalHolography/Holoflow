# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Fixed-reference translation and affine registration of scientific maps."""

import numpy as np
from holoflow import cv2

from .numerics import ellipse


def parabola(left, center, right):
    curvature = left + right - 2 * center
    return 0.5 * (left - right) / curvature if abs(curvature) >= 1e-12 else 0.0


def shift_from_peak(corr, subpixel):
    h, w = corr.shape
    y, x = np.unravel_index(corr.argmax(), corr.shape)
    dy, dx = (y if y <= h // 2 else y - h), (x if x <= w // 2 else x - w)
    if subpixel:
        dy += parabola(corr[(y - 1) % h, x], corr[y, x], corr[(y + 1) % h, x])
        dx += parabola(corr[y, (x - 1) % w], corr[y, x], corr[y, (x + 1) % w])
    return float(dy), float(dx)


def reference_fft(image, radius):
    mask = ellipse(image.shape, radius)
    average = image[mask].mean() if mask.any() else 0
    return np.fft.fft2(np.where(mask, image - average, 0))


def translation(fixed, image, radius, subpixel):
    moving = reference_fft(image, radius)
    correlation = np.abs(np.fft.ifft2(moving * fixed.conj()))
    dy, dx = shift_from_peak(correlation, subpixel)
    return -dy, -dx


def shift_image(image, shift, subpixel):
    if not subpixel:
        return np.roll(image, tuple(map(round, shift)), axis=(-2, -1))
    fy, fx = (np.fft.fftfreq(n).astype(np.float32) for n in image.shape[-2:])
    ramp = np.exp(-2j * np.pi * (fy[:, None] * shift[0] + fx[None, :] * shift[1]))
    result = np.fft.ifft2(np.fft.fft2(image) * ramp)
    return (result if np.iscomplexobj(image) else result.real).astype(image.dtype, copy=False)


def affine(reference, moving, settings, index):
    y, x = np.indices(reference.shape)
    h, w = reference.shape
    mask = (x - (w - 1) / 2)**2 + (y - (h - 1) / 2)**2 <= (settings.ecc_radius * min(h, w) / 2)**2
    warp = np.eye(2, 3, dtype=np.float32)
    score = 1.0
    if index:
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
            score, warp = cv2.findTransformECC(reference, moving, warp, cv2.MOTION_AFFINE, criteria, mask)
        except cv2.error:
            return None, np.array([index, *([np.nan] * 11)], dtype=np.float32)
        if score < settings.ecc_min_correlation:
            warp = np.eye(2, 3, dtype=np.float32)
    (a, b, tx), (c, d, ty) = warp
    angle = np.arctan2(c - b, a + d)
    scale = np.sqrt(max(a * d - b * c, 0))
    diag = [index, tx, ty, np.degrees(angle), scale, a, b, c, d,
            b + scale * np.sin(angle), c - scale * np.sin(angle), score]
    return warp, np.asarray(diag, dtype=np.float32)


def warp_image(image, matrix, background):
    if matrix is None:
        return image
    shape = image.shape[-2:]
    options = dict(flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=background)
    frames = [cv2.warpAffine(part, matrix, shape[::-1], **options) for part in image.reshape(-1, *shape)]
    return np.stack(frames).reshape(image.shape)
