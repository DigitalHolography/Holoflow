# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Capture steady-state fast PCA with and without graph construction NVTX."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "example/HoloDoppler"
sys.path.insert(0, str(EXAMPLE))
sys.path.insert(0, str(ROOT / "build/msvc-multi/python/Release"))

from holodoppler.config.loading import load
from holodoppler.runtime import nsight


def capture(config, folder, name, *, child=("-m", "holodoppler.cli", "run")):
    dest = folder / name
    dest.mkdir(parents=True, exist_ok=False)
    config.outputs.directory = str(dest)
    settings = dest / "profile.yaml"
    settings.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    nvtx = name == "attribution"
    cmd = [nsight._executable(), "profile", "--trace=cuda,nvtx" if nvtx else "--trace=cuda",
           "--sample=none", "--cuda-graph-trace=node:nvtx-precapture" if nvtx else "--cuda-graph-trace=node",
           "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
           "--flush-on-cudaprofilerstop=true", "--output", str(dest / name).replace("%", "%%"),
           sys.executable, *child, str(settings)]
    env = dict(os.environ, _HOLODOPPLER_NSYS_CHILD="1", HOLOFLOW_NSYS_LIMIT_QUERIES="1", PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join(sys.path[:2] + [os.environ.get("PYTHONPATH", "")]))
    print(subprocess.list2cmdline(cmd), flush=True)
    with (dest / "capture.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    if not (dest / f"{name}.nsys-rep").is_file():
        raise RuntimeError(f"No report produced, inspect {dest / 'capture.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--profile", type=Path, default=EXAMPLE / "configs/recordings/fast_pca.yaml")
    parser.add_argument("--capture", choices=("standard", "attribution", "both"), default="both")
    args = parser.parse_args()
    cfg = load(args.profile)
    if (cfg.pipeline.temporal_analysis.method != "pca" or not cfg.cooperative_fusion or
            cfg.pipeline.partitioning.window_size != 32 or
            cfg.pipeline.postprocessing.flatfield.method != "fft_periodic" or
            cfg.outputs.products != ["pca_sum", "pca_sum_ff"]):
        parser.error("Use the cooperative 32-frame PCA profile with pca_sum, pca_sum_ff and fft_periodic")
    cfg.outputs.export_hdf5 = cfg.outputs.export_perfetto = False
    cfg.outputs.export_graphs = True
    cfg.input.load_kind = "cpu_cached"
    cfg.input.end_frame = cfg.input.first_frame + 128 * cfg.pipeline.partitioning.window_size
    cfg.steady_state = cfg.nsight.enabled = True
    for name in ("standard", "attribution"):
        if args.capture in ("both", name):
            capture(cfg, args.folder.resolve(), name)


if __name__ == "__main__":
    main()
