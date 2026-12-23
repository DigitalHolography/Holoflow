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

"""Run finite recordings or continuous playback with optional profiling."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter, sleep

from ..config.oct import OCTPipeline
from ..computations.adaptive_optics.pupil import diagnostic_layout
from ..outputs.graphs import graphviz_executable, render_graphs
from ..outputs.hdf5 import output_path, product_archive
from ..pipeline import build_pipeline
from .bindings import load_holoflow
from .metrics import RunMetrics


class _DiscardPartialRecording(Exception):
    """Unwind the staged archive without publishing a truncated recording."""


@contextmanager
def perfetto_trace(hf, directory, recording):
    destination = directory / "trace_events.perfetto-trace"

    def preflight():
        if destination.exists() and destination.samefile(recording):
            raise ValueError(f"Perfetto output refers to the input recording: {destination}")

    preflight()
    if not hf._native.perfetto_available():
        raise ValueError("outputs.export_perfetto requires a Holoflow build with ENABLE_PERFETTO=ON")
    with TemporaryDirectory(dir=directory) as staging:
        capture = hf._native.ProfileCapture(staging)
        try:
            yield
        finally:
            capture.close()
        preflight()
        (Path(staging) / destination.name).replace(destination)
        print(f"Perfetto trace written to {destination}")


def _capture_window(native, execution, settings, packet_size, finished):
    if finished.wait(settings.warmup_seconds) or execution.completed():
        print("Nsight capture incomplete: execution ended during warm-up.", flush=True)
        return
    print(f"Starting Nsight capture for {settings.capture_seconds:g} s.", flush=True)
    try:
        native._profiler_start()
        try:
            start = execution.progress()
            interrupted = finished.wait(settings.capture_seconds) or execution.completed()
            end = execution.progress()
            if not interrupted:
                # Stop submitting work before the profiler starts flushing its buffers.
                execution.stop()
        finally:
            # Nsight can spend considerably longer flushing a trace than collecting it.
            stopping = perf_counter()
            native._profiler_stop()
            stop_seconds = perf_counter() - stopping
    except Exception:
        print("Nsight capture incomplete due to an error.", flush=True)
        raise
    seconds = end["timestamp_seconds"] - start["timestamp_seconds"]
    status = "incomplete" if interrupted else "complete"
    print(f"Nsight capture {status}: {seconds:.3f} s (profiler stop took {stop_seconds:.3f} s)", flush=True)
    if seconds > 0:
        for node, scale, unit in (("input_fps", packet_size, "frames/s"), ("output_fps", 1, "packets/s")):
            if node in end["successful_emissions"]:
                count = end["successful_emissions"][node] - start["successful_emissions"][node]
                print(f"  {node}: {count * scale / seconds:,.1f} {unit}", flush=True)


@contextmanager
def nsight_capture(native, execution, config):
    if not config.nsight.enabled:
        yield None
        return
    # Keep both markers on one thread, independent of Python batch delivery and disk I/O.
    finished = Event()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="nsight") as pool:
        capture = pool.submit(_capture_window, native, execution, config.nsight,
                              config.pipeline.partitioning.window_size, finished)
        try:
            yield capture
        finally:
            finished.set()
            capture.result()


def _drain_recording(execution, metrics, writer, capture):
    streams = ["products"] if writer.count else []
    if writer.average_count:
        streams.append("averaged_products")
    while streams:
        # A timed stop leaves array streams without an EOF marker.
        if capture is not None and execution._get().stop_requested() and not execution.completed():
            break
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


def _play_continuously(execution, metrics, capture):
    if capture is None:
        print("Continuous playback. Press Ctrl+C to stop.", flush=True)
    else:
        print("Continuous playback until Nsight capture ends. Press Ctrl+C to stop early.", flush=True)
    try:
        while not execution._get().stop_requested():
            metrics.receive(execution)
            if capture is not None and capture.done():
                capture.result()
                break
            sleep(0.02)
    except KeyboardInterrupt:
        print("\nStopping continuous playback.", flush=True)
    finally:
        if not execution._get().stop_requested():
            execution.stop()
        execution.wait()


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
    oct_cao = isinstance(config.pipeline, OCTPipeline) and config.pipeline.cao is not None
    pairs = None
    view_shapes = None
    if isinstance(config.pipeline, OCTPipeline):
        shape = hf._native.file_frame_shape(str(source))
        view_shapes = config.pipeline.view_shapes(shape)
        if config.pipeline.cao:
            diagnostics, pairs = diagnostic_layout(config, shape)
            view_shapes.update(diagnostics)
    elif config.pipeline.cao and any(name.startswith("cao_") for name in config.outputs.products):
        shape = hf._native.file_frame_shape(str(source))
        cao = config.pipeline.cao
        view_shapes = dict.fromkeys(config.outputs.products, shape)
        view_shapes.update(cao_phase=shape, cao_coefficients=(len(cao.zernike_modes),),
                           cao_shack_hartmann=cao.sensor_shape(shape))
    if destination is not None and destination.is_dir():
        raise IsADirectoryError(destination)
    if destination is not None and destination.exists():
        if source.samefile(destination):
            raise ValueError(f"Output path refers to the input recording: {source}")
        if not overwrite:
            raise FileExistsError(destination)

    dot = graphviz_executable() if config.outputs.export_graphs else None
    directory = Path(config.outputs.directory or source.parent)
    if oct_cao:
        directory /= source.stem + ("_oct_cao_depth" if config.pipeline.depth_scan else "_oct_cao")
    if dot or config.outputs.export_perfetto:
        directory.mkdir(parents=True, exist_ok=True)
    graph_dir = directory / (source.stem + "_graphs") if dot else None
    metrics = RunMetrics()
    preparation_ms = None
    archive = nullcontext() if config.steady_state else product_archive(
        destination, config, count, overwrite=overwrite, view_shapes=view_shapes)
    with suppress(_DiscardPartialRecording), archive as writer:
        if destination is not None and pairs is not None:
            writer.write_oct_cao_metadata(config.pipeline.depth_scan or config.pipeline.cuts.z.interval("z", size), pairs)
        if destination is not None and view_shapes is None and not writer.count and not writer.average_count:
            writer.create_datasets(hf._native.file_frame_shape(str(source)))
        with (perfetto_trace(hf, directory, source) if config.outputs.export_perfetto else nullcontext()):
            graph = hf.trace(build_pipeline, config, config.input.first_frame + count * size)
            preparation = hf._native._BenchmarkPreparation() if config.prepare_cuda else None
            started = perf_counter()
            with graph.compile(log_dir=graph_dir, capture=False,
                               fuse_tasks=config.cooperative_fusion,
                               cooperative_fusion=config.cooperative_fusion,
                               algebraic_simplification=config.algebraic_simplification,
                               fuse_specialized_tasks=False) as execution:
                compilation_ms = (perf_counter() - started) * 1000
                if config.cooperative_fusion:
                    print(f"Cooperative regions: {len(execution.cooperative_stages)}")
                    for name, nodes in execution.cooperative_stages.items():
                        print(f"  {name} ({execution.cooperative_paths[name]}): {', '.join(nodes)}")
                if preparation is not None:
                    started = perf_counter()
                    preparation.complete()
                    preparation_ms = (perf_counter() - started) * 1000
                execution.start()
                with nsight_capture(hf._native, execution, config) as capture:
                    if config.steady_state:
                        _play_continuously(execution, metrics, capture)
                    else:
                        _drain_recording(execution, metrics, writer, capture)
                truncated = writer is not None and capture is not None and not execution.completed()
                metrics.receive(execution)
        if dot:
            hf._native.flush_diagnostics()
            render_graphs(execution.artifacts, dot, directory, recording=source,
                          large_graph=bool(config.pipeline.cao and config.pipeline.cao.transync.enabled))
        if truncated:
            if destination is not None:
                print("Nsight capture ended before EOF. Discarding partial HDF5 output.")
                destination = None
            raise _DiscardPartialRecording
    metrics.report(has_outputs=writer is None or bool(writer.count or writer.average_count))
    print(f"Graph compilation: {compilation_ms:.3f} ms")
    if preparation_ms is not None:
        print(f"CUDA preparation: {preparation_ms:.3f} ms")
    if writer is not None and writer.average:
        print(f"Averaged images per product: {writer.averages_written:,}")
    if destination is not None and oct_cao and config.pipeline.depth_scan and config.pipeline.depth_scan.report_html:
        from ..outputs.depth_report import render_depth_report
        print(f"Depth report written to {render_depth_report(destination)}")
    return destination
