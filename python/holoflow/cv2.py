# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Affine registration operations for NumPy arrays."""

from .scipy.ndimage import gaussian_filter

MOTION_AFFINE = 2
TERM_CRITERIA_COUNT = 1
TERM_CRITERIA_EPS = 2
INTER_LINEAR = 1
WARP_INVERSE_MAP = 16
BORDER_CONSTANT = 0


class error(RuntimeError):
    pass


def _coordinates(shape):
    import numpy as np

    y, x = np.indices(shape, dtype=np.float32)
    return x, y


def _transform(matrix, x, y):
    return (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2],
            matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2])


def _bilinear(src, x, y, border):
    import numpy as np

    h, w = src.shape[:2]
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    sx, sy = x - x0, y - y0
    if src.ndim > 2:
        sx, sy = sx[..., None], sy[..., None]
    result = np.zeros((*x.shape, *src.shape[2:]), dtype=np.result_type(src.dtype, np.float32))
    for dx, wx in ((0, 1 - sx), (1, sx)):
        for dy, wy in ((0, 1 - sy), (1, sy)):
            ix, iy = x0 + dx, y0 + dy
            valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            sample = src[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
            if src.ndim > 2:
                valid = valid[..., None]
            result += np.where(valid, sample, border) * wx * wy
    return result


def warpAffine(src, M, dsize, dst=None, flags=INTER_LINEAR, borderMode=BORDER_CONSTANT, borderValue=0):
    """Resample an affine map with linear interpolation and a constant border."""
    import numpy as np

    if flags & ~WARP_INVERSE_MAP != INTER_LINEAR or borderMode != BORDER_CONSTANT:
        raise ValueError("warpAffine supports linear interpolation and constant borders")
    matrix = np.asarray(M, dtype=np.float64).reshape(2, 3)
    if not flags & WARP_INVERSE_MAP:
        matrix = np.linalg.inv(np.vstack((matrix, [0, 0, 1])))[:2]
    x, y = _transform(matrix, *_coordinates((dsize[1], dsize[0])))
    result = _bilinear(np.asarray(src), np.round(x * 32) / 32, np.round(y * 32) / 32, borderValue)
    if np.issubdtype(src.dtype, np.integer):
        limits = np.iinfo(src.dtype)
        result = np.clip(np.rint(result), limits.min, limits.max)
    if dst is not None:
        dst[...] = result
        return dst
    return result.astype(src.dtype, copy=False)


def findTransformECC(templateImage, inputImage, warpMatrix, motionType=MOTION_AFFINE,
                     criteria=(TERM_CRITERIA_COUNT | TERM_CRITERIA_EPS, 50, 0.001),
                     inputMask=None, gaussFiltSize=5):
    """Estimate an affine warp by iteratively maximizing normalized correlation."""
    import numpy as np

    if motionType != MOTION_AFFINE:
        raise ValueError("Only affine ECC is supported")
    template = np.asarray(templateImage, dtype=np.float32)
    moving = np.asarray(inputImage, dtype=np.float32)
    if template.ndim != 2 or template.shape != moving.shape or min(template.shape) < 3:
        raise ValueError("ECC requires equal two-dimensional images with at least three pixels per axis")
    size = int(gaussFiltSize)
    if size < 1 or size % 2 != 1:
        raise ValueError("gaussFiltSize must be a positive odd integer")
    if size > 1:
        sigma = 0.3 * ((size - 1) / 2 - 1) + 0.8
        template = gaussian_filter(template, sigma, mode="mirror", radius=size // 2)
        moving = gaussian_filter(moving, sigma, mode="mirror", radius=size // 2)
    mask = np.ones(moving.shape, dtype=bool) if inputMask is None else np.asarray(inputMask, dtype=bool)
    gy, gx = np.gradient(moving)
    x, y = _coordinates(template.shape)
    h, w = template.shape
    warp = (np.eye(2, 3, dtype=np.float32) if warpMatrix is None else
            np.asarray(warpMatrix, dtype=np.float32).reshape(2, 3).copy())
    last_score = -np.inf
    kind, count, eps = criteria
    if not kind & TERM_CRITERIA_COUNT:
        count = 200
    for _ in range(max(1, count)):
        wx, wy = _transform(warp, x, y)
        valid = (wx >= 0) & (wx <= w - 1) & (wy >= 0) & (wy <= h - 1)
        valid &= mask[np.clip(np.rint(wy).astype(int), 0, h - 1), np.clip(np.rint(wx).astype(int), 0, w - 1)]
        if np.count_nonzero(valid) < 6:
            raise error("ECC has insufficient overlap")
        px, py = wx[valid], wy[valid]
        reference = template[valid].astype(np.float64)
        sample = _bilinear(moving, px, py, 0).astype(np.float64)
        reference -= reference.mean()
        sample -= sample.mean()
        cross = np.dot(reference, sample)
        energy_ref = np.dot(reference, reference)
        energy_img = np.dot(sample, sample)
        if min(energy_ref, energy_img) <= 0:
            raise error("ECC is undefined for constant images")
        score = cross / np.sqrt(energy_ref * energy_img)
        if kind & TERM_CRITERIA_EPS and abs(score - last_score) < eps:
            break
        last_score = score
        dx, dy = _bilinear(gx, px, py, 0), _bilinear(gy, px, py, 0)
        ix, iy = x[valid], y[valid]
        jacobian = np.stack((ix * dx, iy * dx, dx, ix * dy, iy * dy, dy), axis=1).astype(np.float64)
        hessian = jacobian.T @ jacobian
        rhs = jacobian.T @ np.column_stack((sample, reference))
        try:
            estimates = np.linalg.solve(hessian, rhs)
        except np.linalg.LinAlgError as exc:
            raise error("ECC affine parameters are underdetermined") from exc
        denominator = cross - np.dot(rhs[:, 1], estimates[:, 0])
        if denominator <= 0:
            raise error("ECC did not converge")
        lighting = (energy_img - np.dot(rhs[:, 0], estimates[:, 0])) / denominator
        delta = lighting * estimates[:, 1] - estimates[:, 0]
        warp += delta.reshape(2, 3)
        if not np.isfinite(warp).all():
            raise error("ECC produced a nonfinite warp")
    if warpMatrix is not None:
        warpMatrix[...] = warp
    return float(score), warp
