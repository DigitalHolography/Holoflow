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
from ..computations.postprocessing import sliding_average_outputs
from ..pipeline import build_products
from .bindings import load_holoflow

hf = load_holoflow()
hnp = hf.numpy


def recording_graph(config, end):
    size = config.pipeline.partitioning.window_size
    frames = hf.sources.holofile(
        config.input.path, batch_size=size, load_kind=config.input.load_kind, loop=False,
        start_frame=config.input.first_frame, end_frame=end, node_id="recording",
    )
    frames = hf.latency_start(frames, node_id="ingress")
    frames = hf.throughput(frames, node_id="input_fps")
    if config.input.load_kind == "live":
        frames = hf.batch_queue(frames, 2 * size, size, size, node_id="host_frames")
    frames = frames.to("device", node_id="upload_frames")
    frames = hf.batch_queue(frames, 2 * size, size, size, node_id="device_frames")
    with hnp.target():
        products = build_products(frames, config)
        planes = []
        for name in config.outputs.products:
            image = products[name]
            planes.append(image.reshape((1, *image.shape), copy=False))
        group = hnp.concatenate(planes) if len(planes) > 1 else planes[0]
        group = group.reshape((1, *group.shape), copy=False)
    average = config.pipeline.postprocessing.sliding_average
    count = (end - config.input.first_frame) // size
    if average is None or average.output_count(count) == 0:
        group = hf.batch_queue(group, 2, 1, 1, node_id="device_products")
    else:
        group, source = hf.multi_reader_batch_queue(group, 2, 1, 1, 2, node_id="device_products")
        averaged = sliding_average_outputs(source, average)
        hf.sinks._array_stream(averaged, batch_size=config.outputs.batch_size, node_id="averaged_products")
    group = group.to("host", node_id="download_products")
    group = hf.batch_queue(group, 2, 1, 1, node_id="host_products")
    group = hf.throughput(group, node_id="output_fps")
    group = hf.latency_end(group, source_node_id="ingress", node_id="latency",
                           window_frames=size, stride_frames=size)
    hf.sinks._array_stream(group, batch_size=config.outputs.batch_size, node_id="products")
