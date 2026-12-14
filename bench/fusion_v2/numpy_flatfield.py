# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Divisive flat-field correction on one reduced HoloDoppler PCA plane."""

ID = "numpy-flatfield"
INPUT_DTYPE = "float32"
FREQUENCIES, IMAGES = (1,), ((320, 512),)
AXES = ("y", "x")
SIGMA, RADIUS = 35, 140
# At least one radius on each side so circular convolution cannot reach the crop.
PADDED = (600, 800)
METADATA = dict(matrix_input=True, sigma_px=SIGMA, radius=RADIUS, reflected_fft_shape=PADDED,
                description="Divisive correction. Periodic FFT changes the boundary condition.")
GRAPH_INPUTS = CONSTANT_INPUTS = {"weights", "zero"}
STAGES = [dict(name=name, kind="scipy.ndimage.correlate1d", inputs=[src, "weights"],
               settings=dict(axis=axis, mode="symmetric", cval=0., origin=0))
          for name, src, axis in (("vertical", "input", 0), ("background", "vertical", 1))]
CORRECTION = [dict(name="ratio", kind="numpy.divide", inputs=["input", "background"], settings={}),
              dict(name="corrected", kind="numpy.where", inputs=["background", "ratio", "zero"], settings={})]
STAGES.extend(CORRECTION)
CANDIDATES = [dict(id=key, label=label, role=role, source="bench/fusion_v2/numpy_flatfield.py",
                   equivalent=key != "fft-periodic")
              for key, label, role in (
                  ("decomposed", "NumPy primitives", "reference"),
                  ("spatial", "Tiled symmetric FIR + divide", "local"),
                  ("fft-periodic", "Periodic FFT (different edges)", "local"),
                  ("fft-reflect", "Reflected FFT", "local"),
                  ("cooperative", "Cooperative compiler", "compiler"))]


def generate_frame(rng, shape):
    import numpy as np
    # Positive intensities with a gradient make wrapping across the edges visible.
    y, x = np.indices(shape, dtype=np.float32)
    return (1 + y / shape[0] + x / shape[1]) * (0.75 + 0.5 * rng.random(shape, dtype=np.float32))


def prepare_inputs(shape, sigma=SIGMA, padded=PADDED):
    import numpy as np
    if shape != IMAGES[0]:
        raise ValueError("The flat-field tiles and halo are sized for a 320 x 512 plane")
    radius = int(4 * sigma + 0.5)
    if not 0 < radius < min(shape) // 2 or any(p < n + 2 * radius for p, n in zip(padded, shape)):
        raise ValueError("Invalid radius or insufficient reflected halo")
    offsets = np.arange(-radius, radius + 1)
    w = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights = (w / w.sum()).astype(np.float32)

    def response(h, width):
        kernel = np.zeros((h, width))
        kernel[np.ix_(offsets, offsets)] = np.outer(weights.astype(np.float64), weights)
        return (np.fft.rfft2(kernel).real / kernel.size).astype(np.float32)

    return dict(weights=weights, zero=np.zeros(1, np.float32), periodic=response(*shape), reflected=response(*padded))


def python_reference(x, weights, mode="symmetric", **unused):
    import numpy as np
    background = x.astype(np.float64)
    radius = len(weights) // 2
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        background = np.apply_along_axis(np.convolve, axis, np.pad(background, pad, mode),
                                          weights, "valid")
    return np.divide(x, background, out=np.zeros_like(x), where=background != 0)


def validation_reference(key, frame, aux, expected, actual, info, index):
    import numpy as np
    diff = np.abs(actual - expected)
    radius = len(aux["weights"]) // 2
    inner = diff[radius:-radius, radius:-radius]
    border = np.ones(diff.shape, dtype=bool)
    border[radius:-radius, radius:-radius] = False
    info.setdefault("vs_reflected", {})[index] = dict(
        max_abs_edge=float(diff[border].max()), max_abs_interior=float(inner.max()),
        mean_abs_edge=float(diff[border].mean()))
    if key.endswith("-periodic"):
        return python_reference(frame, aux["weights"], mode="wrap")
    return expected


def local_candidate(program, image, params, key, padded_shape=PADDED):
    if key in ("spatial", "spatial-periodic"):
        radius = params["weights"].shape[0] // 2
        prefix = f"#define R {radius}\n#define WRAP {int(key == 'spatial-periodic')}\n"
        vertical, horizontal = prefix + VERTICAL, prefix + HORIZONTAL
        temp = program.map(vertical, [image, params["weights"]], image.shape, "F32")
        out = program.map(horizontal, [temp, params["weights"], image], image.shape, "F32")
        return out, dict(backend="tiled-fir", cuda_source=[vertical, horizontal])
    reflect = key == "fft-reflect"
    pad = f"#define ROWS {padded_shape[0]}\n#define COLS {padded_shape[1]}\n" + REFLECT
    padded = program.map(pad, [image], padded_shape, "F32") if reflect else image
    response = params["reflected" if reflect else "periodic"]
    out = program.flatfield_fft(image, padded, response)
    return out, dict(backend="cuFFT R2C + C2R load/store callbacks", fft_shape=padded.shape,
                     boundary="symmetric" if reflect else "wrap", cuda_source=pad if reflect else "")


REFLECT = '''extern "C" __global__ void map_kernel(const float *image, float *out) {
    constexpr int rows = ROWS, cols = COLS;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int x = i % cols - (cols - 512) / 2, y = i / cols - (rows - 320) / 2;
    x = x < 0 ? -1-x : (x >= 512 ? 1023-x : x);
    y = y < 0 ? -1-y : (y >= 320 ? 639-y : y);
    out[i] = image[y*512+x];
}'''

# 32 columns by 8 rows per block. Load each reflected halo once and pair
# equidistant samples since the finite Gaussian is symmetric.
VERTICAL = '''extern "C" __global__ void map_kernel(
    const float *image, const float *w, float *out) {
    __shared__ float tile[8+2*R][32];
    int t = threadIdx.x, x = (blockIdx.x % 16)*32 + t%32, y = (blockIdx.x / 16)*8;
    for (int r = t/32; r < 8+2*R; r += 8) {
        int j = y+r-R;
        j = WRAP ? (j+320)%320 : (j < 0 ? -1-j : (j >= 320 ? 639-j : j));
        tile[r][t%32] = image[j*512+x];
    }
    __syncthreads();
    int center = t/32+R;
    float sum = tile[center][t%32] * w[R];
    #pragma unroll 10
    for (int k = 1; k <= R; ++k)
        sum = fmaf(tile[center-k][t%32]+tile[center+k][t%32], w[R+k], sum);
    out[(y+t/32)*512+x] = sum;
}'''

HORIZONTAL = '''extern "C" __global__ void map_kernel(
    const float *temp, const float *w, const float *image, float *out) {
    __shared__ float tile[256+2*R];
    int t = threadIdx.x, x = (blockIdx.x % 2)*256, row = (blockIdx.x / 2)*512;
    for (int r = t; r < 256+2*R; r += 256) {
        int j = x+r-R;
        j = WRAP ? (j+512)%512 : (j < 0 ? -1-j : (j >= 512 ? 1023-j : j));
        tile[r] = temp[row+j];
    }
    __syncthreads();
    float sum = tile[t+R] * w[R];
    #pragma unroll 10
    for (int k = 1; k <= R; ++k)
        sum = fmaf(tile[t+R-k]+tile[t+R+k], w[R+k], sum);
    int i = row+x+t;
    out[i] = sum == 0.f ? 0.f : image[i] / sum;
}'''
