# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Use the production scheduler for zero-input producers hoisted out of resident sections."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from time import monotonic

import holoflow as hf
from holoflow._graph import operation
import numpy as np

from archive import ROOT, digest
from pair_cases import frame, kind
from workload import NP


def source_identity(binary_dir):
    binary = Path(hf._native.__file__).resolve()
    if binary.parent != binary_dir.resolve().parents[2] / "python/Release/holoflow":
        raise ValueError(f"Unexpected Python native binary {binary}")
    files = [p for tree in ("src/python", "src/numpy", "src/holoflow", "src/holotask", "src/holonp", "src/scipy")
             for p in (ROOT / tree).rglob("*") if p.suffix in (".cc", ".cu", ".cuh", ".hh")]
    if any(p.stat().st_mtime_ns > binary.stat().st_mtime_ns for p in files):
        raise RuntimeError("Python native binary predates its sources")
    return dict(python_binary=digest(binary),
                python_sources={str(p.relative_to(ROOT)): digest(p) for p in files},
                python_modules={str(p.relative_to(binary.parent)): digest(p) for p in binary.parent.rglob("*.py")})


def finite(case, record, args, policies, validate):
    graph, data, refs = frame(case, 0)
    record.update(graph=graph, exports=list(refs), fixed_inputs=True)
    marker = args.out / "marker.holo"
    content = struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 2, 1, 2, 8, 0, bytes(35))
    content += struct.pack("<4H", 1, 0, 0, 1)
    if not marker.exists():
        with marker.open("xb") as f:
            f.write(content)
    if marker.read_bytes() != content:
        raise ValueError("Unexpected marker payload")

    def trace():
        # A constant alone has no EOF. The dynamic suffix provides it without
        # rounding or casting the pair's exported value, including U32 indices.
        src = hf.sources.holofile(marker.resolve(), batch_size=1, loop=False).to("device")
        x = src.astype(hf.float32).reshape((1, 2))
        idx = operation("numpy.argmax", (x,), {"axis": 1})
        nodes = {k: (operation("numpy.array", (), dict(dtype=kind(v), shape=list(v.shape),
                                                       values=v.ravel().tolist()), k),)
                 for k, v in data.items()}
        for node in graph:
            names = node["inputs"]
            ports = node.get("source_ports", [0] * len(names))
            inputs = tuple(nodes[k][p] for k, p in zip(names, ports, strict=True))
            result = operation(node["kind"], inputs, node["settings"], node["name"])
            nodes[node["name"]] = result if isinstance(result, tuple) else (result,)
        sinks = {}
        for k, ref in refs.items():
            value = nodes[k][0]
            if value.shape != ref.shape or value.dtype.name != np.dtype(NP[kind(ref)]).name:
                raise AssertionError(f"Unexpected descriptor for {k}")
            suffix = idx if kind(ref) == "U32" else idx.astype(hf.float32)
            if kind(ref) in ("U8", "CF32"):
                suffix = suffix.astype(value.dtype)
            packet = operation("numpy.concatenate", (value.reshape((ref.size,)), suffix), {"axis": 0})
            sinks[k] = hf.sinks.numpy(packet)
        return sinks

    plan = hf.trace(trace)
    spec = record["trace"] = plan.to_json()
    if (any(spec["nodes"][n["name"]]["type"] != n["kind"] for n in graph)
            or not any(e["from"] == "p" and e["to"] == "c" for e in spec["edges"])):
        raise ValueError("Trace changed the public pair")
    primitive = {}
    for key in args.modes:
        algebra, fusion = policies[key]
        row = record["results"][key] = dict(status="compiling", checks={}, samples_us=[])
        with TemporaryDirectory(dir=args.out) as temp:
            begin = monotonic()
            # capture=False disables Perfetto only. Section diagnostics report CUDA graphs.
            with plan.compile(temp, capture=False, fuse_tasks=fusion, cooperative_fusion=fusion,
                              algebraic_simplification=algebra, fuse_specialized_tasks=False) as run:
                row.update(compile_ms=1000 * (monotonic() - begin), status="running",
                           paths=run.cooperative_paths, groups=run.cooperative_stages)
                row["pair_fused"] = any({"p", "c"}.issubset(v) for v in run.cooperative_stages.values())
                if not fusion and run.cooperative_stages:
                    raise ValueError("Unexpected fusion in primitive run")
                run.start()
                packets = run.result()
            hf._native.flush_diagnostics()
            for name in ("section_cuda_graphs", "plan_selection"):
                file = run.artifacts.directory / (name + ".json")
                row[name] = json.loads(file.read_text(encoding="utf-8")) if file.exists() else None
        if packets.keys() != refs.keys():
            raise AssertionError("Wrong finite outputs")
        for i in range(2):
            values = {}
            for k, ref in refs.items():
                packet = packets[k]
                if packet.shape != (2 * (ref.size + 1),) or packet.dtype != NP[kind(ref)]:
                    raise AssertionError(f"Wrong packet shape or dtype for {k}")
                block = packet.reshape(2, -1)[i]
                if block[-1] != i:
                    raise AssertionError(f"Packet marker mismatch for {k}")
                values[k] = block[:-1].reshape(ref.shape)
            validate(row, case, primitive, f"packet-{i}", 0, values, refs)
        row["status"] = "validated"
