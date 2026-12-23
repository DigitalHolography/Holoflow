# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Replay a finite inventory through the resident production compiler and NumPy."""

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from time import monotonic
import zlib

import numpy as np

from archive import DEFAULT, ROOT, digest, seal
from conditions import MODES, ring_count, time_programs
from corpus import canonical
from families import FAMILIES, SHAPES, mixed_cases, product_fft_cases, sensor_cases
from generated_graphs import GENERATORS, generated_cases
from inventory import MAX_OPERATIONS, manifest, small_cases, stages
from precision import references, validate as validate_exports, valid_metrics
from run import bench_lock, ci_active, command, utc, worker_log
from study import load_gpu
from workload import decode, download, inputs_for, reference

ABI = 1
PASSES = {"primitive": (False, False), "algebra": (True, False),
          "fusion": (False, True), "both": (True, True)}
CHECKPOINT_SECONDS = 1
PROGRESS_SECONDS = 10


def requested_passes(selection):
    return dict(PASSES, heuristic=(True, True)) if selection == "ablation" else PASSES


def cases(args):
    if args.suite == "small":
        yield from small_cases(args.max_operations)
    elif args.suite == "sensor":
        yield from sensor_cases(sizes=args.size)
    elif args.suite == "product-fft":
        yield from product_fft_cases(sizes=args.size)
    else:
        builders, generate = (FAMILIES, mixed_cases) if args.suite == "mixed" else (GENERATORS, generated_cases)
        names = args.family or [n for n, spec in builders.items() if spec[0] == args.split]
        yield from generate(sizes=args.size, families=names)


def generate_code(commands, configuration, multi):
    """Target properties may override the architecture recorded in CMakeCache."""
    targets = {"numpy", "numpy_project_fft", "scipy", "holonp", "holotask", "holoflow",
               "fusion_study_common", "fusion_study_dx", "_fusion_gpu"}
    by_target = {}
    if not commands.is_file() or not configuration:
        return by_target
    for entry in json.loads(commands.read_text(encoding="utf-8")):
        if not entry["file"].endswith(".cu"):
            continue
        path = entry.get("output", "").replace("\\", "/")
        match = re.search(r"CMakeFiles/([^/]+)\.dir/(.*)", path)
        if not match or match[1] not in targets or (multi and not match[2].startswith(configuration + "/")):
            continue
        command = entry.get("command") or " ".join(entry["arguments"])
        flags = re.findall(r'(?:--generate-code|-gencode)[= ]([^"\s]+)', command)
        by_target.setdefault(match[1], set()).add(tuple(flags))
    return {name: sorted(values) for name, values in by_target.items()}


def build_options(binary):
    cache = next((p / "CMakeCache.txt" for p in binary.parents if (p / "CMakeCache.txt").is_file()), None)
    if cache is None:
        return {"configuration": None}
    settings = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        if line.startswith(("CMAKE_CUDA_ARCHITECTURES:", "PROJECT_CUDA_ARCHS:", "CMAKE_CUDA_FLAGS",
                            "CMAKE_CXX_FLAGS", "FRESNEL_BENCH_CUDA_ARCH:", "CMAKE_GENERATOR:",
                            "CMAKE_BUILD_TYPE:", "CMAKE_CONFIGURATION_TYPES:")):
            key, value = line.split("=", 1)
            settings[key.partition(":")[0]] = value
    configs = settings.get("CMAKE_CONFIGURATION_TYPES")
    if configs:
        configuration = binary.parent.name
        if configuration not in configs.split(";"):
            raise ValueError(f"{binary} is outside the configured CMake configurations")
    else:
        configuration = settings.get("CMAKE_BUILD_TYPE")
    codes = generate_code(cache.with_name("compile_commands.json"), configuration, bool(configs))
    return dict(settings, configuration=configuration, generate_code=codes)


def native_paths():
    """Source closure of _fusion_gpu, including linked task and measurement libraries."""
    suffixes = {".cc", ".cu", ".cuh", ".h", ".hh", ".hxx", ".hpp", ".cpp", ".inl"}
    for path in Path(__file__).parent.resolve().iterdir():
        if path.suffix in suffixes and path.name not in {"pca_download.cu", "pca_eigh.cc"}:
            yield path
    for lib in ("numpy", "holonp", "holoflow", "scipy", "holotask", "logging", "holoflow_event",
                "holocam", "curaii", "holofile"):
        yield from (path for path in (ROOT / "src" / lib).rglob("*") if path.suffix in suffixes)


def native_identity(binary, baseline, commands_sha256=None):
    fingerprint = digest(binary)
    if baseline:
        # A pinned pre-change binary can outlive its checkout. Never attach
        # current source digests to that binary or reuse its old Python hashes.
        original = json.loads(baseline.read_text(encoding="utf-8"))
        if (original["abi"] != ABI or original["binary"] != fingerprint
                or not original["native_sources"]):
            raise ValueError("Baseline ABI, binary or native snapshot mismatch")
        native = {key: original[key] for key in ("abi", "binary", "native_sources", "commit", "build_options")}
        if "native_schema" in original:
            native["native_schema"] = original["native_schema"]
        if commands_sha256:
            commands = binary.with_name("compile_commands.json")
            options = native["build_options"]
            if digest(commands) != commands_sha256.lower() or "generate_code" in options:
                raise ValueError("Invalid or redundant archived compile commands")
            options["generate_code"] = generate_code(commands, options["configuration"],
                                                     bool(options.get("CMAKE_CONFIGURATION_TYPES")))
            native["archived_compile_commands"] = commands_sha256.lower()
        return native
    native = list(native_paths())
    built = binary.stat().st_mtime_ns
    for path in native:
        if path.stat().st_mtime_ns > built:
            raise RuntimeError(f"{path} changed after {binary} was built")
    return dict(abi=ABI, native_schema=2, binary=fingerprint, commit=command("git", "rev-parse", "HEAD"),
                native_sources={str(p.relative_to(ROOT)): digest(p) for p in native},
                build_options=build_options(binary))


def require_matching_protocol(left, right):
    for key in ("abi", "build_options", "scripts", "driver", "target", "device_mask", "python",
                "numpy", "passes", "selection", "mode", "suite", "split", "inventory"):
        if canonical(left[key]) != canonical(right[key]):
            raise ValueError(f"Comparison protocol differs on {key}")
    for key in ("validation_schema", "scope"):
        if canonical(left.get(key)) != canonical(right.get(key)):
            raise ValueError(f"Comparison protocol differs on {key}")
    if not left["build_options"].get("configuration") or not left["build_options"].get("CMAKE_GENERATOR"):
        raise ValueError("Missing CMake cache or unknown configuration for paired comparison")
    codes = left["build_options"].get("generate_code", {})
    if not {"numpy", "scipy", "_fusion_gpu"}.issubset(codes) or any(
            not variants or not all(variants) for variants in codes.values()):
        raise ValueError("Missing CUDA target architecture evidence for paired comparison")


def script_hashes():
    here = Path(__file__).parent.resolve()
    scripts = [here / name for name in (
        "playground.py", "inventory.py", "families.py", "corpus.py", "workload.py", "conditions.py",
        "cooperative.py", "numpy_pca.py", "study.py", "run.py", "archive.py", "generated_graphs.py",
        "precision.py")]
    return {str(p.relative_to(ROOT)): digest(p) for p in scripts}


def identity(gpu, args):
    binary = Path(gpu.__file__).resolve()
    if (binary.parent != args.binary_dir.resolve() or getattr(gpu, "playground_abi", None) != ABI
            or not hasattr(gpu.Program, "compiled_outputs")):
        raise RuntimeError(f"Rebuild _fusion_gpu ABI {ABI} under {args.binary_dir}")
    if args.selection != "heuristic" and getattr(gpu, "joint_selection_abi", None) != 2:
        raise RuntimeError("Rebuild _fusion_gpu for joint selection schema 2")
    native = native_identity(binary, args.baseline_manifest, args.baseline_commands_sha256)
    spec = dict(**native, scripts=script_hashes(), validation_schema=2,
                scope=dict(families=list(args.family or []), sizes=list(args.size),
                           max_operations=args.max_operations),
                driver=command("nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"),
                target=dict(gpu.target()), device_mask=os.environ.get("CUDA_VISIBLE_DEVICES"),
                python=sys.version, numpy=np.__version__, passes=requested_passes(args.selection),
                selection=args.selection, mode=args.mode,
                suite=args.suite, split=args.split, inventory=manifest(cases(args)))
    if args.compare_to:
        require_matching_protocol(spec, json.loads(args.compare_to.read_text(encoding="utf-8")))
    return spec


def journal(out, spec):
    """Keep immutable provenance and a transactional prefix of checked cases."""
    header = out / "manifest.json"
    database = out / "cases.sqlite"
    encoded = canonical(spec)
    if not header.exists():
        if database.exists():
            raise ValueError("Missing manifest for an existing journal")
        seal(header, encoded)
    elif header.read_text(encoding="utf-8") != encoded:
        raise ValueError("Inputs, sources, build, device or protocol changed. Use a fresh --out")
    db = sqlite3.connect(database)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, digest TEXT)")
            db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (digest(header),))
            if db.execute("SELECT digest FROM metadata WHERE id=1").fetchone()[0] != digest(header):
                raise ValueError("Journal belongs to a different manifest")
            db.execute("CREATE TABLE IF NOT EXISTS results (seq INTEGER PRIMARY KEY, "
                       "case_id TEXT UNIQUE, passed INTEGER, data BLOB)")
        return db
    except BaseException:
        db.close()
        raise


def rows(db):
    for seq, key, passed, data in db.execute("SELECT * FROM results ORDER BY seq"):
        row = json.loads(zlib.decompress(data))
        if (seq, key, bool(passed)) != (row["seq"], row["case"]["id"], row["passed"]):
            raise ValueError(f"Invalid record {seq}")
        yield row


def store(db, seq, row):
    data = zlib.compress(canonical(dict(row, seq=seq)).encode(), level=1)
    db.execute("INSERT INTO results VALUES (?, ?, ?, ?)", (seq, row["case"]["id"], row["passed"], data))


def resume(db, stream, mode=None, selection="heuristic"):
    done = 0
    for done, row in enumerate(rows(db), 1):
        case = next(stream, None)
        if done != row["seq"] or case is None or case["id"] != row["case"]["id"]:
            raise ValueError(f"Checkpoint is not a prefix of this inventory at {done}")
        if not row["passed"] or not complete(row, case, mode, selection):
            raise RuntimeError(f"Failed checkpoint at {done}: {case['id']}. Inspect the failure before rerunning")
    return done


def frames(x, l2):
    def expected(inputs):
        oracle = reference(x, inputs, exports_only=True)
        return {name: oracle[name] for name in x["outputs"]}

    physical, logical = inputs_for(x)
    first = expected(logical)
    dynamic, slots, size = ring_count(x, {**logical, **first}, l2)
    alternate, updated = inputs_for({**x, "input_seed": x["input_seed"] + 1})
    for name in logical.keys() - set(dynamic):
        updated[name], alternate[name] = logical[name], physical[name]
    if not dynamic or set(dynamic) != logical.keys() - set(x.get("constants", [])):
        raise ValueError("Every nonconstant input must change on replay")
    return (physical, alternate), (first, expected(updated)), dynamic, slots, size


def verify_passes(evidence, graph, x, algebra, fusion, joint=False):
    rewrites = (["algebraic_simplification"] if algebra else []) + (["cooperative"] if fusion else [])
    physical = evidence["stages"]
    selected = any(s["kind"] == "CooperativeFusion" for s in physical)
    calls = int(fusion)
    if joint:
        report = evidence["joint_selection"]
        forms, calls = report.get("forms", []), report["fusion_trials"]
        pruned = report.get("pruned", {})
        labels = [r["label"] for r in forms]
        order = ["heuristic", "original", "canonical"]
        if (report.get("schema") != 2 or report.get("status") != "completed"
                or report.get("launch_bytes") != 1 << 20 or "forms" not in report
                or labels != [name for name in order if name not in pruned]
                or not set(pruned).issubset(order) or not all(pruned.values())
                or not max(1, len(labels)) <= calls <= len(order)
                or any(not re.fullmatch("v1-[0-9a-f]{16}", r[k]) for r in forms for k in ("id", "fused_id"))
                or any(r["bytes"] < 0 or r["launches"] <= 0 or r["regions"] < 0
                       or r["score"] != min(2**64 - 1, r["bytes"] + (r["launches"] << 20))
                       or not math.isfinite(r["fusion_us"]) or r["fusion_us"] < 0 for r in forms)):
            raise ValueError("Incomplete joint selection evidence")
        if forms:
            winner = min(forms, key=lambda r: (r["score"], r["bytes"], r["launches"]))
            if (report["selected"] != winner["label"]
                    or winner["regions"] != sum(s["kind"] == "CooperativeFusion" for s in physical)):
                raise ValueError("Joint selection winner or fusion count mismatch")
        elif report["selected"] != "unfused" or selected:
            raise ValueError("Missing legal fallback")
    elif "joint_selection" in evidence:
        raise ValueError("Unexpected joint selection")
    if (evidence["algebraic_pass_calls"] != int(algebra)
            or evidence["cooperative_pass_calls"] != calls
            or not physical or any(not s["name"] or not s["kind"] for s in physical)
            or evidence["cooperative_region_selected"] is not selected or (selected and not fusion)
            or evidence["enabled_rewrites"] != rewrites
            or evidence["input_graph"] != graph
            or evidence["requested_outputs"] != [[name, 0] for name in x["outputs"]]
            or evidence["constant_inputs"] != x.get("constants", [])):
        raise ValueError("Compiled graph or pass evidence disagrees with the request")
    if not rewrites or (joint and not forms):
        def nodes(stages):
            return sorted((s["name"], s["kind"]) for s in stages)

        if nodes(evidence["stages"]) != nodes(graph):
            raise ValueError("Unexpected change to the primitive graph")


def complete(record, case, mode, selection="heuristic", *, require_precision=True):
    """Use exactly the same evidence gate for new results and resumed records."""
    expected = ["initial", "updated"] + (["slot-1", "slot-0"] if mode == "rotating" else [])
    try:
        passes = requested_passes(selection)
        if require_precision and not (0 <= record["reference_s"] <= record["seconds"] < math.inf):
            return False
        if (record["mode"] != mode or record["selection"] != selection or set(record["results"]) != set(passes)
                or record["slot_bytes"] <= 0
                or (record["slots"] < 2 if mode == "rotating" else record["slots"] != 1)
                or canonical(record["case"]) != canonical({k: v for k, v in case.items() if k != "candidates"})):
            return False
        graph = stages(case)
        for key, flags in passes.items():
            row = record["results"][key]
            if (row["status"] != "validated" or row["validated"] != expected
                    or type(row["kernels"]) is not int or row["kernels"] <= 0
                    or not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("compile_ms", "capture_launch_ms"))):
                return False
            if require_precision and (set(row["fp64_errors"]) != set(expected) or not all(
                    valid_metrics(errors, case["x"]["outputs"]) for errors in row["fp64_errors"].values())):
                return False
            verify_passes(row["compiler"], graph, case["x"], *flags,
                          joint=key == "both" and selection != "heuristic")
            samples = row["samples_us"]
            if len(samples) != (7 if mode else 0) or not all(math.isfinite(t) and t > 0 for t in samples):
                return False
            if mode and (len(row["repetitions"]) != 7 or not all(
                    isinstance(n, int) and n > 0 for n in row["repetitions"])):
                return False
            if mode == "evicted" and (len(row["sweep_us"]) != 7 or not all(
                    math.isfinite(t) and t >= 0 for t in row["sweep_us"])):
                return False
            if mode and any((work + pre) * n < 20_000 - 1e-6 for work, pre, n in zip(
                    samples, row["sweep_us"] if mode == "evicted" else [0.] * 7, row["repetitions"], strict=True)):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def evaluate(gpu, case, l2, mode=None, sweep=None, selection="heuristic"):
    begin = monotonic()
    graph, x = stages(case), case["x"]
    exports = [(name, 0) for name in x["outputs"]]
    data, expected, dynamic, slots, size = frames(x, l2)
    high = [references(case, frame) for frame in data]
    reference_s = monotonic() - begin

    def upload(name, array):
        return gpu.upload(array.shape, x["inputs"][name]["dtype"], array.tobytes())

    inputs = {k: upload(k, a) for k, a in data[0].items()}
    rings = ([gpu.Ring(inputs[k], slots, upload(k, data[1][k])) for k in dynamic]
             if mode == "rotating" else [])
    results, programs, primitive, primitive_errors = {}, {}, {}, {}
    record = dict(case={k: v for k, v in case.items() if k != "candidates"}, started=utc(),
                  results=results, mode=mode, selection=selection, reference_s=reference_s,
                  slot_bytes=size, slots=slots if rings else 1)

    def validate(values, index, replay):
        ref = primitive.get(index)
        # Reuse the checked error summaries only for bit-identical exports, including
        # signs of zeros, NaN payloads, and the original order of output ports.
        if ref and list(values) == list(ref) and all(
                v.dtype == ref[k].dtype and v.shape == ref[k].shape
                and np.array_equal(v.reshape(-1).view(np.uint8), ref[k].reshape(-1).view(np.uint8))
                for k, v in values.items()):
            errors = primitive_errors[index]
        else:
            failure, errors = validate_exports(case, values, expected[index], high[index], ref)
            if failure:
                row.update(status="validation-failed", witness=dict(failure, replay=replay))
                return False
        if key == "primitive" and index not in primitive:
            primitive[index] = values
            primitive_errors[index] = errors
        row["fp64_errors"][replay] = errors
        row["validated"].append(replay)
        return True

    passes = requested_passes(selection)
    for key, (algebra, fusion) in passes.items():
        if key != "primitive" and results["primitive"]["status"] != "validated":
            break
        row = results[key] = dict(status="unmeasured", validated=[], fp64_errors={}, samples_us=[])
        try:
            program = gpu.Program()
            joint = key == "both" and selection != "heuristic"
            start = monotonic()
            buffers, encoded = program.compiled_outputs(
                inputs, canonical(graph), exports, algebra, fusion, set(x.get("constants", [])),
                **({"joint": True} if joint else {}))
            row["compile_ms"] = 1000 * (monotonic() - start)
            row["compiler"] = evidence = json.loads(encoded)
            verify_passes(evidence, graph, x, algebra, fusion, joint)
            outputs = dict(zip(x["outputs"], buffers, strict=True))
            start = monotonic()
            program.prepare()
            row["capture_launch_ms"] = 1000 * (monotonic() - start)
            if not validate({k: download(b) for k, b in outputs.items()}, 0, "initial"):
                continue
            for k in dynamic:
                inputs[k].overwrite(data[1][k].tobytes())
            program.sample(1)
            if not validate({k: download(b) for k, b in outputs.items()}, 1, "updated"):
                continue
            row["kernels"] = program.kernel_count()
            if rings:
                # Slot zero is the original allocation, just overwritten for replay.
                for k in dynamic:
                    inputs[k].overwrite(data[0][k].tobytes())
                banks = {k: gpu.Ring(b, slots) for k, b in outputs.items()}
                program.prepare_ring([*rings, *banks.values()])
                for i in (1, 0):
                    values = {k: decode(outputs[k], bank.download(i)) for k, bank in banks.items()}
                    if not validate(values, i, f"slot-{i}"):
                        break
                if row["status"] == "validation-failed":
                    continue
            row["status"] = "validated"
            if mode:
                programs[key] = program
        except (MemoryError, RuntimeError, ValueError) as err:
            row.update(status="execution-error", reason=str(err))
            break
        finally:
            for k in dynamic:
                inputs[k].overwrite(data[0][k].tobytes())
    if mode and len(programs) == len(passes):
        time_programs(programs, {mode: results}, [mode], sweep)
    record["seconds"] = monotonic() - begin
    record["passed"] = complete(record, case, mode, selection)
    return record


def execute(db, spec, gpu, args):
    stream = cases(args)
    total = spec["inventory"]["count"]
    done = initial = resume(db, stream, args.mode, args.selection)
    start = checked = progress = monotonic()
    l2 = spec["target"]["l2_bytes"]
    sweep = gpu.CacheSweep(4 * l2) if args.mode == "evicted" else None
    before = worker_log(args.runner_root)
    if ci_active():
        raise RuntimeError("Local CI is active")
    print(canonical(dict(completed=done, total=total, output=str(args.out))), flush=True)
    for case in stream:
        row = evaluate(gpu, case, l2, args.mode, sweep, args.selection)
        done += 1
        store(db, done, row)
        now = monotonic()
        stop = (not row["passed"] or done == total or now - start >= args.seconds
                or (args.limit and done - initial >= args.limit))
        if stop or now - checked >= CHECKPOINT_SECONDS or args.mode:
            if ci_active() or worker_log(args.runner_root) != before:
                db.rollback()
                raise RuntimeError("Discarded batch overlapping local CI. Resume after it finishes")
            db.commit()
            checked = monotonic()
        if stop or now - progress >= PROGRESS_SECONDS:
            elapsed = monotonic() - start
            print(canonical(dict(completed=done, total=total, seconds=elapsed,
                                 remaining_s=(total - done) * elapsed / (done - initial),
                                 case=case["id"], case_s=row["seconds"])), flush=True)
            progress = now
        if not row["passed"]:
            print(canonical({k: r.get("witness", r.get("reason", r["status"]))
                             for k, r in row["results"].items()}), flush=True)
            return 1
        if stop:
            break
    return 0 if done == total else 2


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=["small", "mixed", "generated", "sensor", "product-fft"], default="small")
    parser.add_argument("--max-operations", type=int, choices=range(1, MAX_OPERATIONS + 1),
                        default=MAX_OPERATIONS)
    parser.add_argument("--split", choices=["development", "held-out"], default="development")
    parser.add_argument("--family", choices=(*FAMILIES, *GENERATORS), action="append")
    parser.add_argument("--size", choices=SHAPES, action="append")
    parser.add_argument("--mode", choices=MODES, help="Enable selective timing")
    parser.add_argument("--selection", choices=("heuristic", "joint", "ablation"), default="heuristic",
                        help="Ablation compares joint and heuristic forms under the same fusion pass")
    parser.add_argument("--limit", type=int, help="Stop after this many additional cases")
    parser.add_argument("--seconds", type=float, default=120, help="Soft execution budget, exit 2 if partial")
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    parser.add_argument("--baseline-manifest", type=Path, help="Native provenance for an archived binary")
    parser.add_argument("--baseline-commands-sha256", help="Authenticate archived compile_commands.json for older manifests")
    parser.add_argument("--compare-to", type=Path, help="Require a matching measurement protocol manifest")
    parser.add_argument("--runner-root", type=Path, default=Path.home() / "actions-runner")
    args = parser.parse_args(argv)
    if args.baseline_commands_sha256 and not args.baseline_manifest:
        parser.error("--baseline-commands-sha256 needs --baseline-manifest")
    if args.suite == "small" and (args.family or args.size or args.split == "held-out" or args.mode):
        parser.error("Use --suite mixed or generated for families, sizes, held-out cases or timing")
    if args.suite in ("sensor", "product-fft") and (args.family or args.split != "development"):
        parser.error(f"{args.suite} is a separate development-only suite")
    builders = FAMILIES if args.suite == "mixed" else GENERATORS
    if any(n not in builders or builders[n][0] != args.split for n in args.family or ()):
        parser.error("Selected family is outside this suite or split")
    args.size = args.size or (("odd", "camera", "large") if args.suite == "product-fft" else ("odd", "even"))
    if args.mode and set(args.size).intersection(("odd", "even")):
        parser.error("Choose --size tile, camera or large for timing")
    if not math.isfinite(args.seconds) or args.seconds <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("Provide a positive execution budget")
    return args


def main():
    args = arguments()
    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        if ci_active():
            raise RuntimeError("Local CI is active")
        gpu = load_gpu(args.binary_dir)
        spec = identity(gpu, args)
        with closing(journal(args.out, spec)) as db:
            return execute(db, spec, gpu, args)


if __name__ == "__main__":
    sys.exit(main())
