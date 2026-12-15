# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
import json
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from archive import backup_v1, seal
import fresnel_mean_abs
import mean_abs
import nsys_pca_report
import numpy_pca
import square_abs
from volume import declaration
from overview import archive_cases, fusion_status
from report_v2 import build_index, render
from run import FRESNEL, FRESNEL_F32, collect_cells, guarded_cell, main


class StudyTest(unittest.TestCase):
    def test_direct_pca_counts_projections(self):
        types = {0: "numpy.reshape", 1: "numpy.astype", 3: "numpy.matmul", 5: "numpy.astype",
                 8: "numpy.matmul", 23: "numpy.fft.fft2", 24: "numpy.abs", 25: "numpy.sum",
                 26: "numpy.fft.fftshift"}
        for auto, partial, qualified in ((False, False, False), (True, False, False), (True, True, False),
                                         (False, False, True), (True, False, True)):
            with self.subTest(auto=auto, partial=partial, qualified=qualified), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                tail = ({48: "numpy.astype", 51: "numpy.copy", 72: "numpy.astype", 97: "RFFT2",
                         98: "numpy.multiply", 99: "IRFFT2", 120: "numpy.astype", 122: "numpy.concatenate"}
                        if auto else {30: "numpy.copy", 56: "RFFT2", 57: "numpy.multiply",
                                      58: "IRFFT2", 61: "numpy.concatenate"})
                nodes = {f"node_{k}": dict(type=v) for k, v in (types | tail).items()}
                if qualified:
                    nodes["node_97" if auto else "node_56"]["type"] = "numpy.fft.rfft2"
                    nodes["node_99" if auto else "node_58"]["type"] = "numpy.fft.irfft2"
                if auto:
                    nodes["raw_bytes"] = dict(type="BatchQueue")
                for mode, name in (("attribution", "slots"), ("standard", "details")):
                    folder = root / mode
                    seal(folder / "pca_graphs/run-1/graph_spec.json", json.dumps(dict(nodes=nodes)))
                    launches = [("gram", 3, 5), ("finish_gram", 3, 5), ("project", 8, 2), ("project", 8, 3)]
                    rows = [dict(stream=1, slot=i, kernel=kernel, calls=calls, total_ns=10*calls,
                                 task=f"graph: node_{task} (CooperativeFusion)")
                            for i, (kernel, task, calls) in enumerate(launches)]
                    if partial and mode == "attribution":
                        rows[-1]["task"] = None
                    timeline = [dict(kernel_count=15, summed_kernel_duration_ns=150)]
                    for stem, data in ((name, rows), ("summary", rows), ("timeline_summary", timeline)):
                        seal(folder / f"{stem}.json", json.dumps(dict(ok=True, data=dict(rows=data))))
                if partial:
                    with self.assertRaisesRegex(ValueError, "Incomplete U8 projection attribution"):
                        nsys_pca_report.attribute(root)
                    continue
                _, packets, groups, _, labels, counter = nsys_pca_report.attribute(root)
                self.assertEqual((packets, counter), (5, "node_8"))
                self.assertEqual(len(groups[counter]), 2)
                self.assertEqual(len(groups["node_3"]), 2)
                self.assertIn("projection", labels[counter])
                self.assertNotIn("node_0", labels)

    def test_matrix_cells_keep_their_physical_shape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "runs" / "rows"
            spec = declaration(numpy_pca.MagnitudeSum())
            manifest = dict(schema=1, run=run.name, experiment=spec, protocol="test",
                            environment={"target": {"gpu": "test GPU"}})
            seal(run / "manifest.json", json.dumps(manifest))
            rows = [dict(candidate=c["id"], samples_us=[10] * 7, repetitions=[10] * 7,
                         run=run.name, shape=[163840, 16], mode="rotating", graph_replay=True,
                         experiment=spec["id"], ci_window={"overlap": False}, status="validated", evidence={})
                    for c in spec["candidates"]]
            seal(run / "cells/f1-163840x16-rotating.jsonl", "\n".join(map(json.dumps, rows)))
            db = root / "index.sqlite"
            build_index(run.parent, db)
            with closing(sqlite3.connect(db)) as con:
                cases = archive_cases(con)
            measured, = [c for c in cases if c["status"] != "Pending"]
            self.assertEqual((measured["rank"], measured["shape"]), ("2D", "163840 × 16"))
            self.assertEqual(len(cases), 9)

    def test_float32_fresnel_grid_matches_each_complex_experiment(self):
        bases = (*FRESNEL, fresnel_mean_abs)
        self.assertEqual(len(FRESNEL_F32), len(bases))
        for base, variant in zip(bases, FRESNEL_F32):
            with self.subTest(experiment=base.ID):
                original = declaration(base)
                self.assertEqual(original["dtype"], "complex64")
                self.assertEqual(declaration(variant), dict(original, id=base.ID + "-f32", dtype="float32"))

    @unittest.skipUnless(find_spec("plotly"), "offline report needs the fusion-study dependency group")
    def test_strategy_table_includes_reference_and_excludes_compiler(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "runs" / "fft-test"
            spec = declaration(fresnel_mean_abs)
            spec.update(frequencies=[7], images=[[24, 32]])
            manifest = dict(schema=1, run=run.name, experiment=spec, protocol="test",
                            environment={"target": {"gpu": "test GPU"}})
            seal(run / "manifest.json", json.dumps(manifest))
            for mode in ("same", "rotating"):
                times = {"decomposed": 10, "s1-compact": 5 if mode == "same" else 15, "cooperative": 2}
                rows = [dict(candidate=c["id"], samples_us=[times.get(c["id"], 20)] * 7, repetitions=[10] * 7,
                             run=run.name, shape=[7, 24, 32], mode=mode, graph_replay=True,
                             experiment=spec["id"], ci_window={"overlap": False}, status="validated", evidence={})
                        for c in spec["candidates"]]
                seal(run / f"cells/f7-24x32-{mode}.jsonl", "\n".join(map(json.dumps, rows)))
            page = render(run).read_text(encoding="utf-8")
            self.assertIn("<td>S0 · 1.00×</td><td>S1 · 2.00×</td><td>Pending</td>", page)

    def test_check_validates_one_candidate_without_publishing(self):
        with tempfile.TemporaryDirectory() as temp:
            argv = ["run.py", "check", "--experiment", "square-abs", "--candidate", "norm-squared", "--archive", temp]
            row = dict(candidate="norm-squared", evidence={"max_abs_errors": [0., 0.]})
            with patch("sys.argv", argv), patch("run.volume.measure", return_value=[row]) as measure, patch("builtins.print"):
                main()
            self.assertEqual(measure.call_args.args[2:], (8, 24, 32, "same"))
            self.assertEqual(measure.call_args.kwargs, dict(candidate_ids={"norm-squared"}, validate_only=True))
            self.assertEqual([p.name for p in Path(temp).rglob("*") if p.is_file()], ["benchmark.lock"])

    def test_comparison_worker_includes_only_selected_and_reference_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            argv = ["run.py", "_cell", "--experiment", "square-abs", "--candidate", "magnitude-square",
                    "--shape", "9", "7", "11", "--mode", "same", "--output", str(Path(temp) / "cell.json")]
            with patch("sys.argv", argv), patch("run.volume.measure", return_value=[]) as measure:
                main()
            self.assertEqual(measure.call_args.kwargs["candidate_ids"], {"magnitude-square", "cooperative", "decomposed"})

    @unittest.skipUnless(find_spec("numpy"), "complex Fresnel references require NumPy")
    def test_fresnel_impulse_on_centered_rectangular_grid(self):
        import numpy as np

        # A corner impulse produces a constant spectrum with the phase of the lens at that corner.
        height, width = 3, 6
        field = np.zeros((2, height, width), dtype=np.complex64)
        field[:, 0, 0] = [1, 1j]
        y, x = np.indices((height, width))
        radius_squared = ((y - 2) ** 2 + (x - 3) ** 2) * (20e-6) ** 2
        lens = np.exp(1j * np.pi * radius_squared / (852e-9 * 0.492))
        spectrum = np.broadcast_to(field[:, :1, :1] * lens[0, 0], field.shape)
        for experiment in FRESNEL:
            with self.subTest(experiment=experiment.ID):
                result = experiment.python_reference(field, **experiment.prepare_inputs(field.shape))
                expected = spectrum * lens if experiment.METADATA.get("output_phase") else spectrum
                self.assertEqual(result.dtype, np.complex64)
                np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-6)

    def test_coverage_requires_evidence_of_fused_execution(self):
        source = square_abs.STAGES
        fused = dict(kind="CooperativeFusion", backend="cuda-map",
                     settings={"absorbed": ["magnitude", "power"]})
        self.assertEqual(fusion_status(source, {"stages": [fused]}), "Full")
        additional = dict(kind="Mean", name="moment")
        self.assertEqual(fusion_status(source + [additional], {"stages": [fused, additional]}), "Partial")
        for path in ("tile-primitive-fallback", "fft-separate-map", "fft2-separate-map"):
            self.assertEqual(fusion_status(source, {"stages": [dict(fused, backend=path)]}), "Fallback")
        self.assertEqual(fusion_status(source, {"stages": source}), "Unfused")
        self.assertEqual(fusion_status(source, {"stages": [dict(fused, backend="")]}), "Unknown")
        self.assertEqual(fusion_status(source, {}), "Unknown")

    @unittest.skipUnless(find_spec("plotly"), "offline report needs the fusion-study dependency group")
    def test_report_uses_decomposed_median_from_same_condition(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "runs" / "report-test"
            spec = declaration(square_abs)
            manifest = dict(schema=1, run=run.name, experiment=spec, protocol="test",
                            environment={"target": {"gpu": "test GPU"}})
            seal(run / "manifest.json", json.dumps(manifest))
            for mode, reference in [("same", 7), ("rotating", 21)]:
                rows = []
                for candidate in spec["candidates"]:
                    key = candidate["id"]
                    time_us = {"decomposed": reference, "cooperative": 14, "magnitude-square": 28,
                               "norm-squared": 18}[key]
                    stages = [{"kind": "Square"}]
                    if key == "cooperative" and mode == "rotating":
                        stages = [dict(kind="CooperativeFusion", backend="cuda-map",
                                       settings={"absorbed": ["magnitude", "power"]})]
                    rows.append(dict(run=run.name, experiment=spec["id"], candidate=key,
                                     shape=[32, 320, 512], mode=mode, graph_replay=True,
                                     samples_us=[time_us] * 6 + [time_us * 10], repetitions=[8] * 7,
                                     ci_window={"overlap": False}, status="validated",
                                     evidence={"stages": stages}))
                seal(run / "cells" / f"f32-320x512-{mode}.jsonl", "\n".join(map(json.dumps, rows)))
            page = render(run).read_text(encoding="utf-8")
            overview = (run.parent.parent / "index.html").read_text(encoding="utf-8")
            cases = json.loads(re.search(r'<script type="application/json" id="records">(.*?)</script>',
                                         overview, re.S).group(1))
            self.assertEqual(len(cases), 36)
            self.assertFalse(any(c["full_grid"] for c in cases))
            self.assertEqual(sum(c["status"] == "Pending" for c in cases), 34)
            self.assertTrue(all(c["tags"] == ["map"] for c in cases))
            self.assertEqual({c["mode"]: (c["winner"], c["best"], c["speed"]) for c in cases if "best" in c},
                             {"same": ("norm-squared", 18, 0.5), "rotating": ("cooperative", 14, 1.5)})
            with closing(sqlite3.connect(run.parent.parent / "index.sqlite")) as con:
                # The two sealed comparisons form a complete run only for this smaller grid.
                spec.update(frequencies=[32], images=[[320, 512]], modes=["same", "rotating"])
                con.execute("UPDATE runs SET manifest=?", (json.dumps(manifest),))
                self.assertFalse(any(c["full_grid"] for c in archive_cases(con)))
                with patch("volume.FREQUENCIES", [32]), patch("volume.IMAGES", [(320, 512)]), \
                        patch("volume.MODES", ["same", "rotating"]):
                    self.assertTrue(all(c["full_grid"] for c in archive_cases(con)))
            data = json.loads(re.search(r'<script id="records" type="application/json">(.*?)</script>',
                                        page, re.S).group(1))
            self.assertEqual(len(data["points"]), 8)
            for point in data["points"]:
                self.assertEqual(point["shape"], [32, 320, 512])
                if point["role"] == "reference":
                    self.assertEqual(point["speed"], 1)
                elif point["role"] == "compiler":
                    self.assertEqual(point["us"], 14)
                    self.assertEqual(point["speed"], {"same": 0.5, "rotating": 1.5}[point["mode"]])

    def test_archive_immutable_and_index_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            run = base / "runs" / "test"
            spec = declaration(mean_abs)
            # The original batched runs used these five candidates.
            spec["candidates"] = [c for c in spec["candidates"] if c["id"] in
                                  ("decomposed", "pixel", "tile-32", "tile-16", "cooperative")]
            del spec["axes"]
            spec["batches"] = 4
            seal(run / "manifest.json", json.dumps(dict(schema=1, run="test", experiment=spec)))
            path = run / "cells/f16-24x32-rotating.jsonl"
            rows = [dict(candidate=c["id"], samples_us=list(range(1,8)), repetitions=[10]*7,
                         run="test", shape=[4,16,24,32], mode="rotating", graph_replay=True,
                         experiment=spec["id"], ci_window={"overlap":False}, status="validated", evidence={})
                    for c in spec["candidates"]]
            seal(path, "\n".join(map(json.dumps,rows)))
            with self.assertRaises(FileExistsError):
                seal(path, "duplicate")
            build_index(run.parent, base / "index")
            with closing(sqlite3.connect(base / "index")) as con:
                self.assertEqual(con.execute("select count(*),min(median_us) from measurements").fetchone(), (5,4))
                self.assertEqual(con.execute("select count(*) from rounds").fetchone()[0],35)
                self.assertEqual(con.execute("select tag from experiment_tags order by tag").fetchall(),
                                 [("map",), ("reduction",)])
                self.assertEqual(json.loads(con.execute("select input_shape from measurements limit 1").fetchone()[0]),
                                 [4, 16, 24, 32])
            seal(path.with_name("broken.jsonl"), json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "Incomplete comparison"):
                build_index(run.parent, base / "other")

    def test_verified_backup_survives_source_change(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "old"
            for name in ("cases.jsonl","xy.jsonl","report.html","runs/r.jsonl","catalogs/c.jsonl"):
                seal(source / name, name)
            output = backup_v1(Path(temp) / "archive", source)
            (source / "report.html").write_text("later")
            with ZipFile(backup_v1(Path(temp) / "archive", source)) as z:
                self.assertEqual(z.read("report.html"), b"report.html")
                self.assertIn("runs/r.jsonl", json.loads(z.read("SHA256.json")))
            self.assertTrue(output.exists())

    def test_ci_overlap_discards_first_attempt(self):
        attempts = []
        class Worker:
            returncode = 0
            def __init__(self, args):
                attempts.append(1)
                self.finished = len(attempts) > 1
                Path(args[-1]).write_text(json.dumps([len(attempts)]))
            def poll(self):
                return 0 if self.finished else None
        with patch("run.subprocess.Popen", Worker), patch("run.worker_log",return_value="log"), \
                patch("run.ci_active",side_effect=[False,True,False,False]), patch("run.stop_worker") as stop:
            rows, window = guarded_cell(Path("."), Path("."), (16,24,32), "rotating", square_abs.ID)
        self.assertEqual(rows,[2])
        self.assertFalse(window["overlap"])
        self.assertEqual(stop.call_count,2)

    def test_resume_only_missing_cells(self):
        spec = dict(id=square_abs.ID, frequencies=[16], images=[[24,32]], modes=["same","rotating"])
        cell = ([{"candidate":"decomposed"}], {"overlap":False})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            with patch("run.guarded_cell", side_effect=[cell, KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    collect_cells(path, spec, path, path)
            saved, = (path / "cells").glob("*.jsonl")
            original = saved.read_bytes()
            with patch("run.guarded_cell", return_value=cell) as retry:
                collect_cells(path, spec, path, path)
            retry.assert_called_once_with(path, path, (16,24,32), "rotating", square_abs.ID)
            self.assertEqual(saved.read_bytes(), original)
            self.assertEqual(len(list((path / "cells").glob("*.jsonl"))), 2)


if __name__ == "__main__":
    unittest.main()
