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

"""Reconstruct Doppler images from a hologram recording.

Holoflow traces the NumPy-like operations in each stage into a graph for the GPU.
"""

from .computations import adaptive_optics
from .computations.adaptive_optics.pupil import correct_depths, scan_depths
from .computations.oct import pack_views
from .computations.postprocessing import output_planes, pack_products, sliding_average_outputs
from .computations.spatial_propagation import angular_spectrum, filter2d, fresnel
from .computations.temporal_analysis import pca, svd
from .computations.temporal_analysis.fft import select_bins, spectral_moments, temporal_fft
from .config.oct import OCTPipeline
from .outputs.products import ProductStreams
from .runtime import recording
from .runtime.bindings import load_holoflow, stage

hf = load_holoflow()
hnp = hf.numpy


# -------------------------------------------------------------------------------------------------
# Top-level pipeline
# -------------------------------------------------------------------------------------------------


@stage("Acquisition")
def build_pipeline(config, end):
    """Trace complete (time, y, x) packets up to the exclusive end frame."""
    # ---- Hologram input -------------------------------------------------------------------------
    source = config.input
    frames = hf.sources.holofile(
        source.path,
        batch_size=config.pipeline.partitioning.window_size,
        load_kind=source.load_kind,
        loop=config.steady_state,
        start_frame=source.first_frame,
        end_frame=end,
        node_id="recording",
    )
    # Resolve output names to source images. For example, moment0_ff needs moment0.
    products = ProductStreams(config, end=end)
    frames = recording.upload_frames(frames, config, products)
    settings = config.pipeline.filter2d
    with stage("Spatial filter"):
        mask = filter2d.mask(frames.shape[-2:], settings) if settings is not None else None

    # ---- Temporal analysis at the sensor --------------------------------------------------------
    analysis = config.pipeline.temporal_analysis
    if isinstance(config.pipeline, OCTPipeline):
        # Depth is the complete, unshifted temporal FFT. Extract cuts only after propagation.
        with stage("Temporal FFT"):
            spectrum = temporal_fft(frames, norm=analysis.normalization)
        if config.pipeline.depth_scan:
            with stage("Depth scan"):
                output(scan_depths(spectrum, config, mask, products.original), None, config)
            return
        diagnostics = None
        if config.pipeline.cao:
            with stage("Adaptive optics"):
                field, diagnostics = correct_depths(spectrum, config, mask, measure_only=not products.sources)
        else:
            field = propagate(spectrum, config, mask)
        with stage("OCT cuts"):
            if config.pipeline.propagation.method == "fresnel":
                field = hnp.fft.fftshift(field, axes=(-2, -1))
            views = pack_views(field, config.pipeline.cuts, products.original, config.outputs.uint8_ranges, diagnostics)
            output(recording.queue_products(views), None, config)
        return

    bins = config.fft_bins()
    temporal_first = analysis.transform_order == "temporal_first"
    filtering = analysis.method == "fft" and analysis.svd is not None and analysis.svd.enabled
    # Temporal centering commutes with Fresnel for both transform orders.
    with stage("Temporal centering"):
        planes = svd.center_frames(frames, analysis.svd) if filtering else frames
    if temporal_first:
        if filtering and mask is not None:
            # Filtering changes the covariance and must precede spatial DC removal.
            # The symmetric mask maps real frames to real frames up to roundoff.
            with stage("Spatial filter"):
                planes = filter2d.apply(planes, mask).astype(hnp.float32)
            mask = None
        # Propagate only the selected complex frequencies or real PCA modes.
        planes = temporal_transform(planes, config, bins)
    elif bins and 0 not in bins and not filtering:
        # Subtract the same frame throughout the packet to reduce cancellation.
        # This changes only the excluded DC bin.
        with stage("Temporal centering"):
            planes = frames.astype(hnp.float32)
            planes = planes - planes[:1, :, :]

    # ---- Computational adaptive optics ----------------------------------------------------------
    diagnostics = None
    if config.pipeline.cao:
        if mask is not None:
            with stage("Spatial filter"):
                planes = filter2d.apply(planes, mask)
            mask = None
        with stage("Adaptive optics"):
            planes, diagnostics = adaptive_optics.correct(planes, config, measure_only=not products.sources)
        if not products.sources:
            original, _ = cao_branches(None, diagnostics, products, None)
            output(original, None, config)
            return

    # ---- Spatial propagation --------------------------------------------------------------------
    field = propagate(planes, config, mask)

    # ---- Temporal analysis after propagation ----------------------------------------------------
    if not temporal_first:
        # Each pixel now has a complex time series for Fourier analysis or PCA.
        field = temporal_transform(field, config, bins)

    # ---- Data extraction ------------------------------------------------------------------------
    # Compute spectral moments or sum the magnitudes of the selected PCA modes.
    images = extract_data(field, config, products.sources, bins, image_shape=frames.shape[-2:])

    # ---- Postprocessing -------------------------------------------------------------------------
    original, averaged = postprocess(images, products, config, diagnostics)

    # ---- Output ---------------------------------------------------------------------------------
    output(original, averaged, config)


@stage("Postprocessing")
def postprocess(images, products, config, diagnostics=None):
    """Prepare original and averaged products in the requested order."""
    post = config.pipeline.postprocessing
    ranges = config.outputs.uint8_ranges if config.steady_state else None

    # ---- Center and stack images ----------------------------------------------------------------
    centered = {name: hnp.fft.fftshift(images[name]) for name in products.sources}
    group = pack_products(centered, products.sources)

    # ---- Original images ------------------------------------------------------------------------
    if diagnostics is not None:
        original, source = cao_branches(group, diagnostics, products, ranges)
        if not products.averaged:
            return original, None
    elif not products.averaged:
        if not products.original:
            # Only averages were requested and the recording is shorter than one window.
            hf.sinks.void(group)
            return None, None
        # Apply any requested flat-field correction and uint8 scaling to the original images.
        original = output_planes(group, products.sources, products.original, post.flatfield, ranges)
        return recording.queue_products(original), None

    else:
        original, source = recording.output_branches(group, products, config, ranges)

    # ---- Sliding average ------------------------------------------------------------------------
    # Average the float images before flat-field correction or uint8 conversion.
    settings = post.sliding_average
    if products.window > 1:
        settings = settings.model_copy(update={"discard_first": settings.discard_first + products.window - 1})
    averaged = sliding_average_outputs(
        source,
        settings,
        target_capacity=recording.queue_capacity(config, sliding_average=True),
    )

    # ---- Averaged images ------------------------------------------------------------------------
    averaged = output_planes(averaged, products.sources, products.averaged, post.flatfield, ranges)
    if any(name.endswith("_ff") for name in products.averaged):
        # Keep the host transfer outside the filter's CUDA graph.
        averaged = recording.queue_products(averaged, node_id="device_flatfield_products")
    return original, averaged


@stage("Adaptive optics outputs")
def cao_branches(group, diagnostics, products, ranges):
    """Keep diagnostics and original images on a single packet-aligned stream."""
    source = None
    if products.averaged:
        source = recording.queue_products(hnp.copy(group), node_id="cao_average_input")
    if not products.original:
        if source is None:
            hf.sinks.void(group if group is not None else diagnostics["cao_phase"])
        return None, source

    names = [name for name in products.original if name not in products.diagnostics]
    original = None
    if names:
        original = output_planes(group, products.sources, names, products.flatfield,
                                 ranges if products.window == 1 else None)
    if products.diagnostics:
        parts = [original] if original is not None else []
        parts.extend(diagnostics[name] for name in products.diagnostics)
        row = hnp.concatenate([part.reshape((-1,)) for part in parts]) if len(parts) > 1 else parts[0]
        original = row.reshape((1, 1, -1))

    # Suppress the sensor warmup on the GPU before download and latency measurement.
    if products.window > 1:
        flat = hnp.copy(original.reshape((1, -1, original.shape[-1])))
        valid = hf.sliding_average(flat, 4, 1, discard_first=products.window - 1,
                                   node_id="cao_complete_windows")
        original = valid.reshape(original.shape)
    if ranges and products.window > 1:
        original = output_planes(original, names, names, products.flatfield, ranges)
    return recording.queue_products(hnp.copy(original)), source


@stage("Output")
def output(original, averaged, config):
    """Stream finite results to the runner or discard steady-state downloads."""
    def deliver(group, name):
        if config.steady_state:
            hf.sinks.void(group, node_id=name)
        else:
            hf.sinks._array_stream(group, batch_size=config.outputs.batch_size, node_id=name)

    # Measure one stream per recording, preferring the original packet cadence.
    if averaged is not None:
        if original is None:
            averaged = recording.measured_output(averaged, config, averaged=True)
        elif config.steady_state:
            averaged = averaged.to("host", node_id="download_averages")
        deliver(averaged, "averaged_products")
    if original is not None:
        deliver(recording.measured_output(original, config), "products")


# -------------------------------------------------------------------------------------------------
# Reconstruction stages
# -------------------------------------------------------------------------------------------------


def propagate(planes, config, mask):
    acquisition = config.acquisition
    propagation = config.pipeline.propagation
    with stage("Angular spectrum" if propagation.method == "angular_spectrum" else "Fresnel"):
        return _propagate(planes, acquisition, propagation, mask)


def _propagate(planes, acquisition, propagation, mask):
    if propagation.method == "angular_spectrum":
        return angular_spectrum.propagate(
            planes,
            pixel_pitch_m=acquisition.pixel_pitch_m,
            wavelength_m=acquisition.wavelength_m,
            distance_m=propagation.distance_m,
            mask=mask,
        )

    if mask is not None:
        planes = filter2d.apply(planes, mask)
    return fresnel.propagate(
        planes,
        pixel_pitch_m=acquisition.pixel_pitch_m,
        wavelength_m=acquisition.wavelength_m,
        distance_m=propagation.distance_m,
        normalization=propagation.normalization,
        apply_output_phase_offset=propagation.apply_output_phase_offset,
    )


def temporal_transform(field, config, bins):
    analysis = config.pipeline.temporal_analysis
    temporal_first = analysis.transform_order == "temporal_first"
    if analysis.method == "fft":
        if analysis.svd is not None and analysis.svd.enabled:
            with stage("SVD"):
                field = svd.filter_frames(field, config, queue_packets=recording.queue_capacity(config))
        with stage("Temporal FFT"):
            spectrum = temporal_fft(field, norm=analysis.normalization)
            return select_bins(spectrum, bins) if temporal_first else spectrum
    with stage("PCA"):
        if temporal_first:
            return pca.project_frames(
                field,
                analysis.components,
                queue_packets=recording.queue_capacity(config),
            )
        return pca.project_field(field, analysis.components)


@stage("Data extraction")
def extract_data(field, config, names, bins, *, image_shape):
    analysis = config.pipeline.temporal_analysis
    if analysis.method == "fft":
        return spectral_moments(
            field,
            bins=bins,
            fft_length=config.pipeline.partitioning.window_size,
            sampling_frequency_hz=config.effective_sampling_frequency_hz,
            bins_selected=analysis.transform_order == "temporal_first",
            orders=[int(name.removeprefix("moment")) for name in names],
        )
    if analysis.transform_order == "temporal_first":
        return {"pca_sum": pca.sum_mode_magnitudes(field)}
    return {"pca_sum": pca.sum_projected_magnitudes(field, image_shape)}
