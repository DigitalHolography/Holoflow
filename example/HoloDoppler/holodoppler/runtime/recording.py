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

"""Upload packets and manage queues, transfers and performance metrics."""
from ..computations.postprocessing import output_planes
from .bindings import load_holoflow

hf = load_holoflow()
hnp = hf.numpy


def queue_capacity(config, *, sliding_average=False):
    """Reserve room for two writes and two reads at the sliding average and PCA queues."""
    analysis = config.pipeline.temporal_analysis
    if (config.steady_state and config.pipeline.postprocessing.sliding_average is not None
            and analysis.transform_order == "temporal_first"):
        # SlidingAverage counts the ring's empty slot in its target.
        if sliding_average:
            return 5
        if analysis.method == "pca" or (analysis.svd is not None and analysis.svd.enabled):
            return 4
    return 2


def measured_output(group, config, *, averaged=False):
    """Download and measure one stream, accounting for the averaging window."""
    size = config.pipeline.partitioning.window_size
    avg = config.pipeline.postprocessing.sliding_average if averaged else None
    correction = getattr(config.pipeline, "correction_window", 1)
    group = group.to("host", node_id="download_products")
    group = hf.batch_queue(group, 2, 1, 1, node_id="host_products")
    group = hf.throughput(group, node_id="output_fps")
    return hf.latency_end(group, source_node_id="ingress", node_id="latency",
                          first_frame=avg.discard_first * size if averaged else 0,
                          window_frames=(correction + (avg.window_size - 1 if avg else 0)) * size,
                          stride_frames=size)


def queue_products(group, *, node_id="device_products"):
    return hf.batch_queue(group, 2, 1, 1, node_id=node_id)


def output_branches(group, products, config, ranges):
    """Deliver original products while preserving the float planes for averaging."""
    settings = config.pipeline.postprocessing.flatfield
    queue_packets = queue_capacity(config)
    if not products.original:
        return None, hf.batch_queue(group, queue_packets, 1, 1, node_id="device_products")
    if ranges == "auto":
        # Pack in the reconstruction section. Averaging still consumes the original floats.
        raw = output_planes(group, products.sources, products.original, settings, ranges)
        original = queue_products(raw, node_id="raw_bytes")
        source = hf.batch_queue(group, queue_packets, 1, 1, node_id="device_products")
    else:
        raw, source = hf.multi_reader_batch_queue(group, queue_packets, 1, 1, 2, node_id="device_products")
        original = output_planes(raw, products.sources, products.original, settings, ranges)
    return original, source


def use_u8_pca(frames, config):
    """Keep the original shared cast unless both products can fuse their input conversion."""
    analysis = config.pipeline.temporal_analysis
    return (config.cooperative_fusion and analysis.method == "pca"
            and analysis.transform_order == "temporal_first"
            and analysis.components[1] - analysis.components[0] == 16
            and frames.dtype == hnp.uint8 and frames.shape == (32, 320, 512)
            and frames.strides == (320 * 512, 512, 1) and frames.offset % 16 == 0)


def upload_frames(frames, config, products):
    """Upload each packet and signal when PCA can consume the sensor bytes directly."""
    size = config.pipeline.partitioning.window_size
    if products.original or products.averaged:
        frames = hf.latency_start(frames, node_id="ingress")
    frames = hf.throughput(frames, node_id="input_fps")
    if config.input.load_kind == "live":
        frames = hf.batch_queue(frames, 2 * size, size, size, node_id="host_frames")
    frames = frames.to("device", node_id="upload_frames")
    direct_u8 = use_u8_pca(frames, config)
    if not direct_u8:
        # With direct U8 products, the four-packet PCA input queue owns the upload buffer.
        frames = hf.batch_queue(frames, 4 * size, size, size, node_id="device_frames")
    return frames, direct_u8


def recording_graph(config, end):
    """Keep the original graph entry point for callers such as the PCIe study."""
    from ..pipeline import build_pipeline

    return build_pipeline(config, end)
