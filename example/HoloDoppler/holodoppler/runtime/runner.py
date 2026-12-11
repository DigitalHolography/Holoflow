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
from time import perf_counter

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
    if destination is not None and destination.is_dir():
        raise IsADirectoryError(destination)
    if destination is not None and destination.exists():
        if source.samefile(destination):
            raise ValueError(f"Output path refers to the input recording: {source}")
        if not overwrite:
            raise FileExistsError(destination)

    dot = graphviz_executable() if config.outputs.export_graphs else None
    directory = Path(config.outputs.directory or source.parent)
    if dot or config.outputs.export_perfetto:
        directory.mkdir(parents=True, exist_ok=True)
    graph_dir = directory / (source.stem + "_graphs") if dot else None
    metrics = RunMetrics()
    preparation_ms = None
    with product_archive(destination, config, count, overwrite=overwrite) as writer:
        if destination is not None and not writer.count and not writer.average_count:
            writer.create_datasets(hf._native.file_frame_shape(str(source)))
        with (perfetto_trace(hf, directory) if config.outputs.export_perfetto else nullcontext()):
            graph = hf.trace(recording_graph, config, config.input.first_frame + count * size)
            preparation = hf._native._BenchmarkPreparation() if config.prepare_cuda else None
            with graph.compile(log_dir=graph_dir, capture=False) as execution:
                if preparation is not None:
                    started = perf_counter()
                    preparation.complete()
                    preparation_ms = (perf_counter() - started) * 1000
                execution.start()
                streams = ["products"] if writer.count else []
                if writer.average_count:
                    streams.append("averaged_products")
                while streams:
                    for stream in tuple(streams):
                        if stream == "averaged_products" and "products" in streams:
                            if writer.average.output_count(writer.written) <= writer.averages_written:
                                continue
                        finished, batch = execution._read_array_batch(stream)
                        if batch is not None:
                            writer.append(batch, averaged=stream == "averaged_products")
                        if finished:
                            streams.remove(stream)
                    metrics.receive(execution)
                execution.wait()
                metrics.receive(execution)
        if dot:
            hf._native.flush_diagnostics()
            render_graphs(execution.artifacts, dot, directory)
    metrics.report(has_outputs=bool(writer.count or writer.average_count))
    if preparation_ms is not None:
        print(f"CUDA preparation: {preparation_ms:.3f} ms")
    if writer.average:
        print(f"Averaged images per product: {writer.averages_written:,}")
    return destination
