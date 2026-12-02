# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Run scientific profiles and publish completed exports."""

from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from math import prod
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from zipfile import ZipFile

import holoflow as hf
import numpy as np

from .graph import show_graph_report
from .products import ProfileProcessor
from .scientific import can_trace, scientific_pipeline


_HEADER = Struct("<IHHIIIQB35x")
_HDF5_BUFFER_BYTES = 320 * 1024**2
_PREVIEW = {"lsci": "RATIO", "pca_accumulation": "pca_sum_ff"}


def preview_product(config):
    if config.pipeline == "fast" and config.time.method == "pca":
        return "pca_sum"
    return _PREVIEW.get(config.pipeline, "moment0ff")


def read_recording(path):
    with path.open("rb") as file:
        raw = file.read(_HEADER.size)
    if len(raw) != _HEADER.size:
        raise ValueError("Incomplete Holofile header")
    magic, _, depth, width, height, count, _, byte_order = _HEADER.unpack(raw)
    if magic != 0x4F4C4F48 or depth not in (8, 16) or byte_order not in (0, 1):
        raise ValueError("Expected an 8- or 16-bit Holofile")
    dtype = "u1" if depth == 8 else ("<u2" if byte_order == 0 else ">u2")
    return np.memmap(path, dtype=dtype, mode="r", offset=_HEADER.size, shape=(count, height, width))


def selected_backend(config):
    traced = can_trace(config)
    if config.execution.backend == "cuda" and not traced:
        raise ValueError("The selected profile options require execution.backend: auto or numpy")
    return "cuda" if traced and config.execution.backend != "numpy" else "numpy"


def _validate_products(products, available):
    missing = set(products) - set(available)
    if missing:
        raise ValueError(f"Unknown output products: {', '.join(sorted(missing))}")


def _write_sample(staging, arrays, maps, index, length):
    for name, image in maps.items():
        if name not in arrays:
            arrays[name] = np.lib.format.open_memmap(staging / f"{name}.npy", mode="w+", dtype=image.dtype,
                                                    shape=(length, *image.shape))
        arrays[name][index] = image


def _run_host(config, staging=None, *, benchmark=False):
    source = config.input
    recording = read_recording(source.path)

    def read(start, count):
        return recording[start:start + count * source.frame_step:source.frame_step]

    def process_cycle(processor, deadline=None):
        for index in range(config.output_count):
            if deadline is not None and perf_counter() >= deadline:
                break
            start = source.start_frame + index * config.output_stride
            frames = read(start, config.group_frames)
            yield index, processor.process(frames, index)

    start = perf_counter()
    if source.mode == "looping":
        duration = config.execution.benchmark_seconds if benchmark else source.duration_seconds
        baseline = start + (config.execution.warmup_seconds if benchmark else 0)
        deadline = None if duration is None else baseline + duration
        frames = groups = 0
        try:
            while deadline is None or perf_counter() < deadline:
                processor = ProfileProcessor(config, read)
                for _, _maps in process_cycle(processor, deadline):
                    if perf_counter() >= baseline:
                        frames += config.group_frames
                        groups += 1
                    if source.max_fps:
                        sleep(config.group_frames / source.max_fps)
        except KeyboardInterrupt:
            pass
        elapsed = max(0.0, perf_counter() - baseline)
        return None, dict(backend="numpy", input_frames=frames, output_groups=groups, seconds=elapsed,
                          input_frames_per_second=frames / elapsed if elapsed else None)

    collection = {} if config.output.collect or config.viewer.enabled else None
    products = config.output.products
    projections = dict(config.output.time_projections) if staging is not None else {}
    processor = ProfileProcessor(config, read)
    files = {}
    seen = set()
    try:
        for index, maps in process_cycle(processor):
            seen.update(maps)
            if staging is not None:
                _write_sample(staging, files, {name: image for name, image in maps.items()
                                               if not products or name in products or name in projections},
                              index, config.output_count)
            maps = {name: image for name, image in maps.items() if not products or name in products}
            if collection is not None:
                for name, image in maps.items():
                    if name not in collection:
                        collection[name] = np.empty((config.output_count, *image.shape), dtype=image.dtype)
                    collection[name][index] = image
        static = processor.finish(config.output_count)
        _validate_products(products, seen | static.keys())
        _validate_products(projections, seen)
        static = {name: image for name, image in static.items() if not products or name in products}
        if staging is not None:
            for name, image in static.items():
                np.save(staging / f"{name}.npy", image)
        if collection is not None:
            collection.update(static)
    finally:
        for array in files.values():
            array.flush()
            array._mmap.close()
    elapsed = perf_counter() - start
    frames = config.group_frames * config.output_count
    return collection, dict(backend="numpy", input_frames=frames, output_groups=config.output_count,
                            seconds=elapsed, input_frames_per_second=frames / elapsed)


def _run_traced(config, staging=None):
    from .cli import TerminalMetrics

    metrics = TerminalMetrics()
    start = perf_counter()
    artifacts = hf.Artifacts.create(config.graph.log_dir) if config.graph.enabled else None
    graph = hf.trace(scientific_pipeline, config, staging)
    with graph._compile(artifacts, capture=config.graph.perfetto, fuse_tasks=config.graph.fuse_tasks) as run:
        run.start()
        duration = config.input.duration_seconds
        deadline = None if duration is None else perf_counter() + duration
        cancelled = False
        try:
            while not run.completed():
                metrics.receive(run)
                if deadline is not None and perf_counter() >= deadline:
                    run.stop()
                    break
                sleep(0.01)
        except KeyboardInterrupt:
            run.stop()
            cancelled = True
        run.wait()
        metrics.receive(run)
        elapsed = perf_counter() - start
        metrics.summary(elapsed)
        if cancelled:
            raise RuntimeError("Run cancelled")
        collect = config.output.collect or config.viewer.enabled
        result = run.result() if collect else None
    if artifacts is not None:
        show_graph_report(artifacts.compiled_dot, config.graph.open_browser)
        show_graph_report(artifacts.descriptor_dot, config.graph.open_browser, descriptor=True)
    return result


def _hdf5_metadata(archive, config):
    archive.attrs["pipeline"] = config.pipeline
    archive.attrs["config_json"] = json.dumps(asdict(config), default=str)
    archive.attrs["first_frame"] = config.input.start_frame
    archive.attrs["output_frame_stride"] = config.output_stride
    if config.input.sampling_hz is not None:
        archive.attrs["sampling_hz"] = config.input.sampling_hz
        archive.attrs["output_fps"] = config.input.sampling_hz / config.output_stride


def _projection_png(archive_path, name):
    return archive_path.with_name(f"{archive_path.stem}_{name}_time_projection.png")


def _write_projection(archive, temporary, name, formats, average):
    if "h5" in formats:
        archive.create_dataset(f"{name}_time_projection", data=average)
    if "png" in formats:
        from matplotlib.image import imsave

        if average.ndim != 2 or np.iscomplexobj(average):
            raise ValueError(f"PNG time projection requires a real 2D image: {name}")
        imsave(_projection_png(temporary, name), average, cmap="gray")


def _can_stream_hdf5(config, backend):
    source, output = config.input, config.output
    return (backend == "cuda" and config.pipeline == "fast" and source.mode == "finite"
            and source.duration_seconds is None and source.max_fps is None
            and config.output_stride == config.group_span
            and config.aberration.mode == "none"
            and not (config.viewer.enabled or output.collect)
            and output.format == "hdf5" and output.compression == 0)


def _stream_hdf5(config, temporary):
    import h5py

    names = ()
    sink = "hdf5_outputs"
    products = config.output.products
    projections = dict(config.output.time_projections)
    totals = {}

    def connect_stream(maps):
        nonlocal names
        names = tuple(maps)
        images = tuple(image.reshape((1, *image.shape), copy=False) for image in maps.values())
        group = hf.concatenate(images) if len(images) > 1 else images[0]
        group_bytes = prod(group.shape) * np.dtype(np.float32).itemsize
        batch_size = max(1, _HDF5_BUFFER_BYTES // group_bytes)
        queued = hf.batch_queue(group.reshape((1, *group.shape), copy=False),
                                config.queues.output_images, 1, 1, node_id="export_device_queue")
        hf.sinks._array_stream(queued, batch_size, node_id=sink)

    graph = hf.trace(scientific_pipeline, config, stream_output=connect_stream)
    log_dir = config.graph.log_dir if config.graph.enabled else None
    with h5py.File(temporary, "w") as archive, graph.compile(
        log_dir=log_dir, capture=config.graph.perfetto, fuse_tasks=config.graph.fuse_tasks
    ) as run:
        _hdf5_metadata(archive, config)
        run.start()
        first = 0
        while True:
            finished, batch = run._read_array_batch(sink)
            if batch is not None:
                end = first + len(batch)
                if end > config.output_count:
                    raise RuntimeError("HDF5 stream emitted more output groups than expected")
                for index, name in enumerate(names):
                    array = batch[:, index]
                    if not products or name in products:
                        if first == 0:
                            chunk_frames = max(1, 1024**2 // array[0].nbytes)
                            archive.create_dataset(name, (config.output_count, *array.shape[1:]), dtype=array.dtype,
                                                   chunks=(min(chunk_frames, config.output_count), *array.shape[1:]))
                        archive[name][first:end] = array
                    if name in projections:
                        total = array.sum(axis=0, dtype=np.float64)
                        if name in totals:
                            totals[name] += total
                        else:
                            totals[name] = total
                first = end
                print(f"Wrote {first:,}/{config.output_count:,} output groups", flush=True)
            if finished:
                break
        run.wait()
        if first != config.output_count:
            raise RuntimeError("HDF5 stream ended before all output groups were written")
        for name, formats in projections.items():
            _write_projection(archive, temporary, name, formats, totals[name] / first)
    if run.artifacts is not None:
        show_graph_report(run.artifacts.compiled_dot, config.graph.open_browser)
        show_graph_report(run.artifacts.descriptor_dot, config.graph.open_browser, descriptor=True)


def _commit_export(temporary, destination):
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    temporary.rename(destination)


def _commit_time_projections(temporary, config):
    for name, formats in config.output.time_projections:
        if "png" in formats:
            _commit_export(_projection_png(temporary, name), _projection_png(config.output.path, name))


def _publish(config, staging):
    destination = config.output.path
    temporary = staging / destination.name
    inputs = sorted(staging.glob("*.npy"))
    if not inputs:
        raise RuntimeError("No scientific arrays were produced for export")
    if config.output.format == "numpy":
        with ZipFile(temporary, "w", allowZip64=True) as archive:
            for path in inputs:
                archive.write(path, path.name)
    else:
        import h5py

        projections = dict(config.output.time_projections)
        products = config.output.products
        with h5py.File(temporary, "w") as archive:
            _hdf5_metadata(archive, config)
            level = config.output.compression
            options = {"compression": "gzip", "compression_opts": level} if level else {}
            for path in inputs:
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                try:
                    if not products or path.stem in products:
                        dataset = archive.create_dataset(path.stem, shape=array.shape, dtype=array.dtype, **options)
                        per_slice = max(1, array[0].nbytes) if array.ndim and len(array) else 1
                        batch = max(1, (8 * 1024**2) // per_slice)
                        if array.ndim:
                            for offset in range(0, len(array), batch):
                                dataset[offset:offset + batch] = array[offset:offset + batch]
                        else:
                            dataset[()] = array
                    if path.stem in projections:
                        dtype = np.complex128 if np.iscomplexobj(array) else np.float64
                        _write_projection(archive, temporary, path.stem, projections[path.stem],
                                          array.mean(axis=0, dtype=dtype))
                finally:
                    array._mmap.close()
    _commit_time_projections(temporary, config)
    _commit_export(temporary, destination)


def run_profile(config, *, benchmark=False):
    backend = selected_backend(config)
    if benchmark:
        config = replace(config, viewer=replace(config.viewer, enabled=False),
                         output=replace(config.output, path=None, collect=False))
        if backend == "cuda":
            log_dir = config.graph.log_dir if config.graph.enabled else None
            report = hf.benchmark(scientific_pipeline, args=(config,), mode=config.input.mode,
                                  source_node_id="profile_source", warmup_seconds=config.execution.warmup_seconds,
                                  duration_seconds=config.execution.benchmark_seconds, log_dir=log_dir,
                                  fuse_tasks=config.graph.fuse_tasks, latency_node_id="latency")
            return {"backend": backend, "pipeline": config.pipeline, **report.to_json()}
        _, report = _run_host(config, benchmark=True)
        return {"pipeline": config.pipeline, **report}
    with ExitStack() as stack:
        staging = None
        if (path := config.output.path) is not None:
            if path.exists():
                raise FileExistsError(f"Output already exists: {path}")
            for name, formats in config.output.time_projections:
                if "png" in formats and (projection := _projection_png(path, name)).exists():
                    raise FileExistsError(f"Output already exists: {projection}")
            if config.output.format == "hdf5":
                try:
                    import h5py
                except ImportError as exc:
                    raise ValueError("HDF5 export requires h5py. Run uv sync --inexact --group examples --group hdf5") from exc
            path.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(stack.enter_context(TemporaryDirectory(prefix="holoflow-", dir=path.parent)))
            if _can_stream_hdf5(config, backend):
                started = perf_counter()
                temporary = staging / path.name
                try:
                    _stream_hdf5(config, temporary)
                except KeyboardInterrupt:
                    raise RuntimeError("Run cancelled") from None
                _commit_time_projections(temporary, config)
                _commit_export(temporary, path)
                print(f"Exported {path} in {perf_counter() - started:.3f} s")
                return None
        if backend == "cuda":
            result = _run_traced(config, staging)
        else:
            result, report = _run_host(config, staging)
            print(f"NumPy: {report['output_groups']:,} outputs, {report['seconds']:.3f} s")
        if staging is not None:
            started = perf_counter()
            _publish(config, staging)
            print(f"Exported {config.output.path} in {perf_counter() - started:.3f} s")
    return result
