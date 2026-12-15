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

"""Single-FFT Fresnel propagation of holograms or temporal modes."""

from math import copysign, pi, remainder, tau

from holodoppler.runtime.bindings import load_holoflow

hnp = load_holoflow().numpy


def phase_factors(shape, *, pixel_pitch_m, wavelength_m, distance_m, apply_output_phase_offset, prefix=""):
    height, width = shape
    dy, dx = pixel_pitch_m
    wavelength_z = wavelength_m * distance_m

    # ---- Sensor coordinates ---------------------------------------------------------------------
    # Broadcast a column of y coordinates and a row of x coordinates, both in metres.
    cy, cx = round(height / 2), round(width / 2)
    y = hnp.arange(-cy, height - cy).reshape((height, 1)) * dy
    x = hnp.arange(-cx, width - cx) * dx
    radius_squared = hnp.square(y) + hnp.square(x)

    # ---- Input quadratic phase ------------------------------------------------------------------
    # All planes share the same Fresnel chirp for this wavelength and distance.
    Qin = hnp.exp(radius_squared * (1j * pi / wavelength_z), node_id=prefix + "Qin")

    # ---- Optional output phase ------------------------------------------------------------------
    Qout = None
    if apply_output_phase_offset:
        # Qout changes the phase but leaves the field magnitude unchanged.
        # In native FFT order f = k / (N * pitch). Since k is integral, each
        # axis coefficient can be reduced modulo a turn before float32 evaluation.
        ky = hnp.fft.fftfreq(height, d=1 / height).reshape((height, 1))
        kx = hnp.fft.fftfreq(width, d=1 / width)
        phase_y = hnp.square(ky) * remainder(pi * wavelength_z / (height * dy)**2, tau)
        phase_x = hnp.square(kx) * remainder(pi * wavelength_z / (width * dx)**2, tau)
        offset = remainder(tau * distance_m / wavelength_m - copysign(pi / 2, distance_m), tau)
        Qout = hnp.exp((phase_y + phase_x + offset) * 1j, node_id=prefix + "Qout")
    return Qin, Qout


def remove_spatial_dc(samples, config):
    """Project out the sensor vector mapped to a spatial constant by Fresnel."""
    n, h, w = samples.shape
    if not config.pipeline.propagation.apply_output_phase_offset:
        # Without Qout the spatial DC direction is the first sensor pixel.
        mask = hnp.arange(0, h * w).reshape((h, w))
        return hnp.where(mask, samples, 0.0)

    # u = A^H 1 / sqrt(h*w), for the unitary propagation A. The projection
    # is independent of the forward FFT scale. Rows contain sensor frames.
    # Keep these constants local to the section before the input queue.
    # Sharing the propagation nodes across the queue creates a graph cycle.
    Qin, Qout = phase_factors(
        (h, w), pixel_pitch_m=config.acquisition.pixel_pitch_m,
        wavelength_m=config.acquisition.wavelength_m, distance_m=config.pipeline.propagation.distance_m,
        apply_output_phase_offset=True, prefix="svd_",
    )
    u = hnp.conj(hnp.fft.fft2(Qout, norm="ortho") * Qin) * (h * w)**-0.5
    u = u.reshape((h * w, 1))
    x = samples.reshape((n, h * w)).astype(hnp.complex64)
    projected = x + (-1.0 * (x @ hnp.conj(u))) @ u.T
    return projected.reshape((n, h, w))


def propagate(frames, *, pixel_pitch_m, wavelength_m, distance_m, apply_output_phase_offset,
              normalization="ortho"):
    """Reconstruct the complex field a signed distance from the sensor."""
    Qin, Qout = phase_factors(
        frames.shape[-2:], pixel_pitch_m=pixel_pitch_m, wavelength_m=wavelength_m,
        distance_m=distance_m, apply_output_phase_offset=apply_output_phase_offset,
    )
    # ---- Fresnel diffraction --------------------------------------------------------------------
    # Transform the two spatial axes independently for each frame or mode.
    samples = frames if frames.dtype in (hnp.float32, hnp.complex64) else frames.astype(hnp.float32)
    field = hnp.fft.fft2(samples * Qin, norm=normalization)

    if Qout is not None:
        field = field * Qout

    return field
