# Copyright 2026 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Temporal averaging and spatial flat-field correction of reconstructed planes."""
from ctypes import c_float
from math import isfinite

from ..runtime.bindings import load_holoflow

hf = load_holoflow()


def divide_or_zero(x, denominator, *, node_id=None):
    """Mask zero denominators in a device expression."""
    np = hf.numpy
    with np.target():
        return np.where(denominator, np.divide(x, denominator), 0.0, node_id=node_id)


def scale(x, bounds=None, *, node_id=None):
    """Round finite samples to float32 intensity levels for recording."""
    np = hf.numpy
    with np.target():
        finite = np.isfinite(x)
        if bounds is None:
            largest = float.fromhex("0x1.fffffep127")
            low = np.min(x, where=finite, initial=largest)
            high = np.max(x, where=finite, initial=-largest)
        else:
            low, high = (c_float(v).value for v in bounds)
            if not (isfinite(low) and isfinite(high) and low < high):
                raise ValueError("Expected increasing finite float32 bounds")
            low, high = np.asarray(low), np.asarray(high)
        gain = divide_or_zero(255.0, high - low)
        levels = np.floor(np.clip((x - low) * gain, 0.0, 255.0) + 0.5)
        return np.where(finite, levels, 0.0, node_id=node_id)


def periodic_background(image, sigma):
    """Circular convolution with the same finite Gaussian as gaussian_filter."""
    hnp = hf.numpy
    h, w = image.shape[-2:]
    radius = int(4 * sigma + 0.5)
    if radius == 0:
        return image

    # Build the mask from scalar parameters in the graph's constant section.
    offsets = hnp.arange(-radius, radius + 1)
    weights = hnp.exp(hnp.square(offsets * (1.0 / sigma)) * -0.5)
    weights = weights / hnp.sum(weights, axis=0, keepdims=True)
    positive, negative = weights[radius:], weights[:radius]

    def response(length):
        # Put offset zero first and negative taps at the end of a whole
        # number of periods. Fold overlapping taps for small images.
        periods = (weights.shape[0] + length - 1) // length
        gap = periods * length - weights.shape[0]
        head = hnp.pad(positive, (0, gap)) if gap else positive
        kernel = hnp.concatenate((head, negative))
        if periods > 1:
            kernel = hnp.sum(kernel.reshape((periods, length)), axis=0)
        return hnp.fft.fft(kernel, norm="forward").astype(hnp.float32)

    # The two forward-normalized spectra include the inverse FFT scale.
    vertical = response(h)
    horizontal = vertical if w == h else response(w)
    mask = vertical.reshape((h, 1)) * horizontal[:w // 2 + 1]
    # Odd-sized FP32 planes in consecutive queue slots can start four bytes
    # off the complex alignment required by cuFFT's real transform.
    aligned = hnp.copy(image) if (h * w) % 2 else image
    spectrum = hnp.fft.rfft2(aligned, norm="backward")
    return hnp.fft.irfft2(spectrum * mask, s=(h, w), norm="forward")


def flatfield(image, settings):
    from holoflow.scipy.ndimage import gaussian_filter

    with hf.numpy.target():
        if settings.method == "fft_periodic":
            background = periodic_background(image, settings.sigma_px)
        else:
            background = gaussian_filter(image, settings.sigma_px, axes=(-2, -1))
        return divide_or_zero(image, background, node_id="flatfield_divide")


def sliding_average_outputs(group, settings, *, target_capacity):
    _, products, height, width = group.shape
    with hf.numpy.target():
        # Stack rows so the image kernel averages every product independently.
        planes = group.reshape((1, products * height, width), copy=False)
        planes = hf.numpy.copy(planes)
        averaged = hf.sliding_average(planes, target_capacity, settings.window_size,
                                      discard_first=settings.discard_first,
                                      node_id="output_sliding_average")
        return averaged.reshape(group.shape, copy=False)
