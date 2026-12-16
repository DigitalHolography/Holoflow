# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Launch the CLI under Nsight Systems before importing the CUDA bindings."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def _executable():
    if override := os.environ.get("NSYS_PATH"):
        if not Path(override).is_file():
            raise FileNotFoundError(f"NSYS_PATH does not point to an executable: {override}")
        return override
    if executable := shutil.which("nsys"):
        return executable
    if program_files := os.environ.get("ProgramFiles"):
        vendor = Path(program_files) / "NVIDIA Corporation"
        candidates = vendor.glob("Nsight Systems */target-windows-x64/nsys.exe")
        latest = max(candidates, default=None,
                     key=lambda p: tuple(map(int, re.findall(r"\d+", p.parents[1].name))))
        if latest:
            return str(latest)
    raise FileNotFoundError("nsight.enabled requires Nsight Systems. Set NSYS_PATH to the nsys executable.")


def already_profiling():
    # Also support launches from the Nsight UI or an external nsys command.
    return bool(os.environ.get("NSYS_PROFILING_SESSION_ID") or os.environ.get("_HOLODOPPLER_NSYS_CHILD"))


def launch(config, settings):
    executable = _executable()
    source = Path(config.input.path)
    directory = Path(config.outputs.directory or source.parent).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    method = config.pipeline.temporal_analysis.method
    # Escape literal percent signs. Nsight assigns the first unused report number.
    prefix = str(directory / f"{source.stem}_{method}").replace("%", "%%")
    trace = "cuda-sw" if config.nsight.cuda_trace == "software" else "cuda"
    graph_trace = config.nsight.cuda_graph_trace
    if config.nsight.task_attribution:
        # Graphs are built at execution startup, before the timed cudaProfilerStart window.
        trace += ",nvtx"
        graph_trace += ":nvtx-precapture"
    command = [
        executable, "profile", f"--trace={trace}",
        "--sample=none", f"--cuda-graph-trace={graph_trace}",
        "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
        "--flush-on-cudaprofilerstop=true", "--output", prefix + "_%n",
        sys.executable, "-m", "holodoppler.cli", "run", str(settings.resolve()),
    ]
    print(f"Nsight Systems reports will be saved in {directory}", flush=True)
    env = dict(os.environ, _HOLODOPPLER_NSYS_CHILD="1", HOLOFLOW_NSYS_LIMIT_QUERIES="1",
               PYTHONUNBUFFERED="1")
    with subprocess.Popen(command, env=env) as profiler:
        try:
            return profiler.wait()
        except KeyboardInterrupt:
            # The console also signals Nsight. Allow it to finish writing the report.
            print("\nWaiting for Nsight Systems to finish...", flush=True)
            return profiler.wait()
