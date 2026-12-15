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

"""Connect the recording source and product stream to the packet graph."""
from ..computations.postprocessing import flatfield, scale, sliding_average_outputs
from ..outputs.products import ProductStreams
from ..pipeline import build_products
from .bindings import load_holoflow

hf = load_holoflow()
hnp = hf.numpy


def output_planes(group, sources, names, settings, ranges=None):
    bases = [name.removesuffix("_avg") for name in names]
    if bases == sources and not ranges:
        return group
    with hnp.target():
        planes = []
        for name, base in zip(names, bases):
            i = sources.index(base.removesuffix("_ff"))
            plane = group[0, i] if ranges else group[:, i:i + 1]
            if base.endswith("_ff"):
                plane = flatfield(plane, settings)
            if ranges:
                bounds = None if ranges == "auto" else ranges.get(name, ranges[base])
                plane = scale(plane, bounds).astype(hnp.uint8)
                plane = plane.reshape((1, 1, *plane.shape), copy=False)
            planes.append(plane)
        if len(planes) > 1:
            return hnp.concatenate(planes, axis=1)
        return hnp.copy(planes[0]) if planes[0].offset else planes[0]


def measured_output(group, name, config, *, averaged=False):
    size = config.pipeline.partitioning.window_size
    avg = config.pipeline.postprocessing.sliding_average
    group = group.to("host", node_id="download_products")
    group = hf.batch_queue(group, 2, 1, 1, node_id="host_products")
    group = hf.throughput(group, node_id="output_fps")
    group = hf.latency_end(group, source_node_id="ingress", node_id="latency",
                           first_frame=avg.discard_first * size if averaged else 0,
                           window_frames=avg.window_size * size if averaged else size,
                           stride_frames=size)
    if config.steady_state:
        hf.sinks.void(group, node_id=name)
    else:
        hf.sinks._array_stream(group, batch_size=config.outputs.batch_size, node_id=name)


def output_branches(group, streams, settings, ranges, *, queue_packets):
    if not streams.original:
        return None, hf.batch_queue(group, queue_packets, 1, 1, node_id="device_products")
    if ranges == "auto":
        # Pack in the reconstruction section. Averaging still consumes the original floats.
        raw = output_planes(group, streams.sources, streams.original, settings, ranges)
        original = hf.batch_queue(raw, 2, 1, 1, node_id="raw_bytes")
        source = hf.batch_queue(group, queue_packets, 1, 1, node_id="device_products")
    else:
        raw, source = hf.multi_reader_batch_queue(group, queue_packets, 1, 1, 2, node_id="device_products")
        original = output_planes(raw, streams.sources, streams.original, settings, ranges)
    return original, source


def use_u8_pca(frames, config):
    """Keep the original shared cast unless both products can fuse their input conversion."""
    analysis = config.pipeline.temporal_analysis
    return (config.cooperative_fusion and analysis.method == "pca"
            and analysis.transform_order == "temporal_first"
            and analysis.components[1] - analysis.components[0] == 16
            and frames.dtype == hnp.uint8 and frames.shape == (32, 320, 512)
            and frames.strides == (320 * 512, 512, 1) and frames.offset % 16 == 0)


def recording_graph(config, end):
    size = config.pipeline.partitioning.window_size
    streams = ProductStreams(config)
    ranges = config.outputs.uint8_ranges if config.steady_state else None
    post = config.pipeline.postprocessing
    average = post.sliding_average
    count = (end - config.input.first_frame) // size
    # A sliding window can span multiple passes over a short recording.
    has_averages = average is not None and (config.steady_state or average.output_count(count) > 0)
    analysis = config.pipeline.temporal_analysis
    continuous_pca = (config.steady_state and has_averages and analysis.method == "pca"
                      and analysis.transform_order == "temporal_first")
    # Allow two producer reservations while the consumer still holds two packets.
    queue_packets = 4 if continuous_pca else 2
    frames = hf.sources.holofile(
        config.input.path, batch_size=size, load_kind=config.input.load_kind, loop=config.steady_state,
        start_frame=config.input.first_frame, end_frame=end, node_id="recording",
    )
    if streams.original or has_averages:
        frames = hf.latency_start(frames, node_id="ingress")
    frames = hf.throughput(frames, node_id="input_fps")
    if config.input.load_kind == "live":
        frames = hf.batch_queue(frames, 2 * size, size, size, node_id="host_frames")
    frames = frames.to("device", node_id="upload_frames")
    direct_u8 = use_u8_pca(frames, config)
    if not direct_u8:
        # With direct U8 products, the four-packet PCA input queue owns the upload buffer.
        frames = hf.batch_queue(frames, 4 * size, size, size, node_id="device_frames")
    with hnp.target():
        products = build_products(frames, config, streams.sources, queue_packets=queue_packets,
                                  direct_u8=direct_u8)
        planes = []
        for name in streams.sources:
            image = products[name]
            planes.append(image.reshape((1, *image.shape), copy=False))
        group = hnp.concatenate(planes) if len(planes) > 1 else planes[0]
        group = group.reshape((1, *group.shape), copy=False)
    if not streams.original and not has_averages:
        hf.sinks.void(group)
        return
    if not has_averages:
        original = output_planes(group, streams.sources, streams.original, post.flatfield, ranges)
        original = hf.batch_queue(original, 2, 1, 1, node_id="device_products")
        measured_output(original, "products", config)
        return
    original, source = output_branches(group, streams, post.flatfield, ranges, queue_packets=queue_packets)
    # Unlike BatchQueue, SlidingAverage counts the ring's empty slot in its target.
    averaged = sliding_average_outputs(source, average, target_capacity=queue_packets + 1 if continuous_pca else 2)
    averaged = output_planes(averaged, streams.sources, streams.averaged, post.flatfield, ranges)
    if any(name.endswith("_ff") for name in streams.averaged):
        # Host transfer requires ordinary execution. Keep it outside the filter's CUDA graph.
        averaged = hf.batch_queue(averaged, 2, 1, 1, node_id="device_flatfield_products")
    if not streams.original:
        measured_output(averaged, "averaged_products", config, averaged=True)
        return
    if config.steady_state:
        hf.sinks.void(averaged.to("host", node_id="download_averages"), node_id="averaged_products")
    else:
        hf.sinks._array_stream(averaged, config.outputs.batch_size, node_id="averaged_products")
    measured_output(original, "products", config)
