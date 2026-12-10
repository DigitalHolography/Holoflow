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

"""Execute a finite recording and publish its outputs."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from ..outputs.graphs import graphviz_executable, render_graphs
from ..outputs.hdf5 import output_path, product_archive
from .bindings import load_holoflow
from .metrics import RunMetrics
from .recording import recording_graph


@contextmanager
def perfetto_trace(hf, directory):
    if not hf._native.perfetto_available():
        raise ValueError("outputs.export_perfetto requires a Holoflow build with ENABLE_PERFETTO=ON")
    with TemporaryDirectory(dir=directory) as staging:
        capture = hf._native.ProfileCapture(staging)
        try:
            yield
        finally:
            capture.close()
        trace = Path(staging) / "trace_events.perfetto-trace"
        destination = directory / trace.name
        trace.replace(destination)
        print(f"Perfetto trace written to {destination}")


def run(config, *, overwrite=False):
    if config.figures:
        raise ValueError("Figure rendering is pending; run requires an empty figures mapping")
    destination = output_path(config)
    source = Path(config.input.path)
    with source.open("rb") as stream:
        if stream.read(4) != b"HOLO":
            raise ValueError(f"Expected a HOLO recording: {source}")
    hf = load_holoflow()
    length = hf._native.file_frame_count(str(source))
    end = config.input.end_frame or length
    size = config.pipeline.partitioning.window_size
    count = (end - config.input.first_frame) // size
    if end > length or count < 1:
        raise ValueError("Frame interval must lie within the recording and contain a complete packet")
    if destination.is_dir():
        raise IsADirectoryError(destination)
    if destination.exists():
        if source.samefile(destination):
            raise ValueError(f"Output path refers to the input recording: {source}")
        if not overwrite:
            raise FileExistsError(destination)

    dot = graphviz_executable() if config.outputs.export_graphs else None
    graph_dir = destination.parent / (source.stem + "_graphs") if dot else None
    metrics = RunMetrics()
    with product_archive(destination, config, count, overwrite=overwrite) as writer:
        with (perfetto_trace(hf, destination.parent) if config.outputs.export_perfetto else nullcontext()):
            graph = hf.trace(recording_graph, config, config.input.first_frame + count * size)
            with graph.compile(log_dir=graph_dir, capture=False) as execution:
                execution.start()
                while True:
                    finished, batch = execution._read_array_batch("products")
                    metrics.receive(execution)
                    if batch is not None:
                        writer.append(batch)
                    if finished:
                        break
                execution.wait()
                metrics.receive(execution)
        if dot:
            hf._native.flush_diagnostics()
            render_graphs(execution.artifacts, dot, destination.parent)
    metrics.report()
    return destination
