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

"""Check the production compiler on exactly one trace, outside the resident-buffer timings."""

import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from workload import mismatch, operands, topological


def check_fresnel(case, inputs, expected):
    examples = str(Path(__file__).resolve().parents[2] / "example/python")
    if examples not in sys.path:
        sys.path.insert(0, examples)
    from fresnel_fusion import MODES, trace_recording
    from holoflow._graph import _legacy_operations

    field = inputs["x"]
    batch, height, width = field.shape
    kind = case["variation"]
    # Float fixtures derive from exactly representable half-integer camera samples.
    frames = (field.real * 2).astype(np.uint8) if kind in ("f32", "cf32") else field
    if kind == "f16":
        frames = np.rint(field.astype(np.float32) * 10).astype(np.uint8)
    evidence = {}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "camera.holo"
        with path.open("wb") as stream:
            header = struct.pack(
                "<IHHIIIQB35s", 0x4F4C4F48, 66, frames.itemsize * 8,
                width, height, batch, frames.nbytes, 0, bytes(35),
            )
            stream.write(header)
            frames.tofile(stream)
        optics = case["x"]["inputs"]["lens"]["optics"]
        with _legacy_operations():
            graph = trace_recording(path, batch, kind, optics)
            manual = trace_recording(path, batch, kind, optics, manual=True)
        required = {
            "compiled": "FusedFFT2",
            "manual": "FresnelDiffraction",
            "cooperative": "CooperativeFusion",
        }
        for mode, flags in MODES.items():
            trace = manual if mode == "manual" else graph
            with trace.compile(Path(directory) / mode, capture=False, **flags) as run:
                run.start()
                magnitude = run.result()
            dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
            markers = [m for m in required.values() if m in dot]
            if (mode in required and required[mode] not in markers) or (
                mode == "decomposed" and markers
            ):
                raise ValueError(f"{mode} Fresnel graph has unexpected compiled markers {markers}")
            if mode == "cooperative" and (
                run.cooperative_paths.get("magnitude") != "cufft2-load-store-callbacks"
                or "FusedFFT2" in markers
            ):
                raise ValueError(f"Expected cooperative FFT2 load and store callbacks in {run.cooperative_paths}")
            if mode == "cooperative":
                stages = run.cooperative_stages.get("magnitude", [])
                required_stages = list(topological(case["x"]))
                if stages[-len(required_stages):] != required_stages:
                    raise ValueError(f"Expected {required_stages} in one FFT2 host, got {stages}")
            evidence[mode] = dict(
                absorbed=run.cooperative_stages,
                compiled_markers=markers,
                host_paths=run.cooperative_paths,
                witness=mismatch({"magnitude": magnitude}, expected, case["x"]["accuracy"], False),
            )
    return evidence


def check_compiler(case, inputs, expected):
    if case.get("lineage") == "fresnel-diffraction":
        return check_fresnel(case, inputs, expected)
    from holoflow._graph import _legacy_operations, operation

    import holoflow as hf

    x = case["x"]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "clock.holo"
        # The Gram matcher requires a raw U8 source. Other fixtures use one zero
        # frame to drive the finite scheduler with the resident runner's input arrays.
        gram = case["lineage"] == "pca-gram"
        frames = 1
        if gram:
            field = inputs["x"]
            frames = field.shape[0] * field.shape[1]
            with path.open("wb") as stream:
                stream.write(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 512, 320,
                                         frames, field.nbytes, 0, bytes(35)))
                field.tofile(stream)
        else:
            path.write_bytes(
                struct.pack("<IHHIIIQB35sH", 0x4F4C4F48, 66, 16, 1, 1, 1, 2, 0, bytes(35), 0)
            )

        def pipeline():
            clock = hf.sources.holofile(path, batch_size=frames, loop=False).to("device")
            values = {}
            for key, array in inputs.items():
                if gram and key == "x":
                    values[key] = clock.reshape(array.shape, copy=False)
                    continue
                tensor = hf.asarray(array.real)
                if np.iscomplexobj(array):
                    tensor = tensor.astype(hf.complex64) + hf.asarray(array.imag) * 1j
                if key == "x":
                    zero = clock.astype(hf.float32).reshape((1,) * array.ndim, copy=False)
                    tensor = tensor + (
                        zero if tensor.dtype == zero.dtype else zero.astype(tensor.dtype)
                    )
                values[key] = tensor
            for name in topological(x):
                node = x["graph"]["nodes"][name]
                values[name] = operation(
                    node["type"],
                    tuple(values[k] for k in operands(x, name)),
                    node["params"],
                    node_id=name,
                )
            return tuple(
                hf.sinks.numpy(values[k] if expected[k].ndim else values[k].reshape((1,), copy=False),
                               length=expected[k].shape[0] if expected[k].ndim else 1)
                for k in x["outputs"]
            )

        with _legacy_operations():
            graph = hf.trace(pipeline)
        evidence = {}
        modes = [("false", False, False), ("true", True, False)]
        if case.get("pipeline_sites") or case["family"] == "reduction" or any(c.get("host_offer") for c in case["candidates"]):
            modes[0] = ("false", False, True)
            modes.append(("cooperative", True, True))
        for label, enabled, cooperative in modes:
            with graph.compile(
                Path(directory) / label,
                capture=False,
                fuse_tasks=enabled,
                cooperative_fusion=cooperative,
                fuse_specialized_fft=not cooperative,
            ) as run:
                run.start()
                arrays = run.result()
            dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
            if gram and ("FusedMatmul" in dot) != enabled:
                raise ValueError(f"Unexpected Gram lowering with fuse_tasks={enabled}")
            planned = {
                c["host_offer"]["recipe"]["absorbed"][-1]
                for c in case["candidates"]
                if c.get("host_offer", {}).get("selected")
            }
            missing = (
                sorted(planned - run.cooperative_paths.keys()) if cooperative and enabled else []
            )
            evidence[label] = {
                "missing_selected_hosts": missing,
                "host_paths": run.cooperative_paths,
                "absorbed": run.cooperative_stages,
                "witness": mismatch(
                    {k: a if expected[k].ndim else a.reshape(()) for k, a in zip(x["outputs"], arrays, strict=True)},
                    expected,
                    x["accuracy"],
                    False,
                ),
                "compiled_markers": [
                    m
                    for m in (
                        "CooperativeFusion",
                        "FusedFFT2",
                        "FusedMatmul",
                        "cuFFT power store callback",
                        "power_bands",
                        "cuFFT inverse projection store callback",
                    )
                    if m in dot
                ],
            }
    if case["family"] == "reduction" and "cooperative" in evidence:
        evidence["cooperative"]["study_reduction_probe"] = True
    return evidence
