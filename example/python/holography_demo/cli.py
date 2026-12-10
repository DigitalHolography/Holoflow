# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Run a YAML-configured holography pipeline with live performance metrics."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import sys
import time

import holoflow as hf
import yaml

from .config import load_config
from .graph import show_graph_report
from .pipeline import pipeline


class TerminalMetrics:
    def __init__(self):
        self.live = {}
        self.final = {}

    def receive(self, run):
        changed = False
        while (event := run.receive_event()) is not None:
            kind = event.data["type"]
            if kind in ("throughput", "latency"):
                self.live[event.node_id] = event.data
                changed = True
            elif kind in ("throughput_summary", "latency_summary"):
                self.final[event.node_id] = event.data
        if changed and sys.stdout.isatty():
            rates = [self.live.get(node, {}).get("fps", 0.0) for node in ("input_fps", "output_fps")]
            latency = self.live.get("latency", {})
            ages = " | ".join(f"{key} {latency[key + '_ms']['mean']:.2f} ms"
                              for key in ("newest", "oldest") if latency.get(key + "_ms"))
            print(f"\rInput {rates[0]:,.1f} FPS | Output {rates[1]:,.1f} images/s | {ages}".ljust(105),
                  end="", flush=True)

    def summary(self, elapsed):
        if sys.stdout.isatty():
            print("\r" + " " * 105 + "\r", end="")
        for node, label, unit in (("input_fps", "Input", "frames/s"),
                                  ("output_fps", "Output", "images/s")):
            data = self.final[node]
            count = data["total_frames"]
            rate = count / data["elapsed_seconds"] if data["elapsed_seconds"] > 0 else 0.0
            print(f"{label}: {count:,} in {data['elapsed_seconds']:.3f} s ({rate:,.1f} {unit})")
        data = self.final["latency"]
        print(f"Latency: {data['matched_outputs']:,} matched, {data['unmatched_outputs']:,} unmatched")
        for key in ("newest_ms", "oldest_ms"):
            if (stats := data[key]) is not None:
                details = ", ".join(f"{name} {stats[name]:.3f}" for name in ("latest", "min", "mean", "max"))
                print(f"  {key.removesuffix('_ms')} frame (ms): {details}")
        print(f"Trace-to-drain wall time: {elapsed:.3f} s")


def _run_pipeline(config, stack, previous=None):
    metrics = TerminalMetrics()
    started = time.perf_counter()
    graph = hf.trace(pipeline, config)
    artifacts = hf.Artifacts.create(config.graph["log_dir"]) if config.graph["enabled"] else None
    run = stack.enter_context(
        graph._compile(artifacts, capture=config.graph.perfetto, previous=previous,
                       fuse_tasks=config.graph.fuse_tasks)
    )
    run.start()
    duration = config.input["duration_seconds"]
    deadline = None if duration is None else time.monotonic() + duration
    try:
        while not run.completed():
            metrics.receive(run)
            if deadline is not None and time.monotonic() >= deadline:
                run.stop()
                break
            time.sleep(0.01)
    except KeyboardInterrupt:
        run.stop()
    run.wait()
    elapsed = time.perf_counter() - started
    metrics.receive(run)
    metrics.summary(elapsed)
    images = run.result() if config.viewer["enabled"] and run.completed() else None
    return images, run


_SOLVERS = {
    "single_reference": ("Single reference", "#808080"),
    "full_pairwise": ("Full-pairwise Laplacian", "black"),
    "transync": ("TranSync", "#0072B2"),
}


def run_demo(config):
    if config.pipeline != "legacy":
        from .execution import run_profile

        return run_profile(config)
    reports = []
    with ExitStack() as stack:
        if config.viewer["cao_compare_modes"]:
            images = {}
            previous = None
            for mode in ("single_reference", "full_pairwise"):
                label, _ = _SOLVERS[mode]
                setup = "graph update" if previous is not None else "fresh compile"
                print(f"{label} ({setup})", flush=True)
                if mode == "full_pairwise":
                    print("This pipeline supplies the pair measurements for both full-pairwise and TranSync.")
                settings = replace(config, aberration=replace(config.aberration, slope_mode=mode))
                result, previous = _run_pipeline(settings, stack, previous)
                reports.append((label, previous.artifacts))
                if result is None:
                    images = None
                    break
                images[mode] = result["coefficients"]
                if mode == "single_reference":
                    center_slopes = result["slopes"]
                else:
                    from .transync import compare_recording

                    images["transync"], images["convergence"] = compare_recording(
                        config, center_slopes, result["slopes"], result["pair_shifts"])
        else:
            images, run = _run_pipeline(config, stack)
            reports.append((None, run.artifacts))
    for label, artifacts in reports:
        if artifacts is not None:
            if label is not None:
                print(f"{label} graph", flush=True)
            show_graph_report(artifacts.compiled_dot, config.graph["open_browser"])
            show_graph_report(artifacts.descriptor_dot, config.graph["open_browser"], descriptor=True)
            if artifacts.perfetto.is_file():
                print(f"Perfetto trace: {artifacts.perfetto}")
    return images


def show_images(images):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    fig, ax = plt.subplots()
    fig.subplots_adjust(bottom=0.2)
    image = ax.imshow(images[0], cmap="gray")

    def update(index):
        frame = images[int(index)]
        image.set_data(frame)
        image.autoscale()
        ax.set_title(f"Image {int(index) + 1} / {len(images)}")
        fig.canvas.draw_idle()

    slider = None
    if len(images) > 1:
        slider = Slider(fig.add_axes((0.2, 0.07, 0.6, 0.03)), "Image",
                        0, len(images) - 1, valstep=1, valinit=0)
        slider.on_changed(update)
    update(0)
    plt.show()


def create_coefficient_viewer(coefficients, modes, discard_first, *,
                              single_reference=None, slope_mode="full_pairwise", transync=None):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")
    histories = [(slope_mode, coefficients)]
    if single_reference is not None:
        histories.insert(0, ("single_reference", single_reference))
    if transync is not None:
        histories.append(("transync", transync))
    if any(history.shape != coefficients.shape for _, history in histories):
        raise ValueError("CAO comparison requires matching coefficient histories")
    updates = range(discard_first, len(coefficients))
    for axis, mode in zip(axes, (4, 5, 6)):
        for solver, history in histories:
            label, color = _SOLVERS[solver]
            axis.plot(updates, history[discard_first:, modes.index(mode)],
                      label=label, color=color, linewidth=0.6,
                      zorder=3 if solver == "full_pairwise" else 2)
        axis.set_ylabel(f"a{mode} (rad)")
        if len(histories) > 1:
            axis.legend()
    axes[-1].set_xlabel("CAO update")
    figure.suptitle("CAO coefficient history")
    return figure


def comparison_figures(images, modes, discard):
    import matplotlib.pyplot as plt

    original = create_coefficient_viewer(images["full_pairwise"], modes, discard,
                                         single_reference=images["single_reference"])
    robust = create_coefficient_viewer(images["full_pairwise"], modes, discard, transync=images["transync"])
    original.suptitle("CAO coefficient history · Center reference vs full-pairwise")
    robust.suptitle("CAO coefficient history · Full-pairwise vs TranSync")
    for left, right in zip(original.axes, robust.axes):
        bounds = (*left.get_ylim(), *right.get_ylim())
        left.set_ylim(min(bounds), max(bounds))
        right.set_ylim(left.get_ylim())
    convergence, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
    fraction, rms = images["convergence"].T
    axes[0].plot(100 * fraction, ".-")
    axes[0].set_ylabel("Retained edges (%)")
    axes[1].plot(rms, ".-")
    axes[1].set_ylabel("All-edge residual RMS (slope units)")
    axes[1].set_xlabel("TranSync iteration")
    convergence.suptitle("Mean across post-warm-up CAO updates")
    return original, robust, convergence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to the YAML configuration")
    parser.add_argument("--input", help="Override input.path")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preview", action="store_true", help="Display the first complete processing group")
    modes.add_argument("--benchmark", action="store_true", help="Measure headless processing and print JSON")
    modes.add_argument("--synthetic-study", action="store_true",
                       help="Evaluate the three slope estimators on four seeded noise models")
    parser.add_argument("--no-fusion", action="store_true", help="Disable graph task fusion")
    args = parser.parse_args()
    try:
        if args.synthetic_study:
            import matplotlib.pyplot as plt
            from .config import load_synthetic_settings
            from .transync_study import synthetic_study

            synthetic_study(load_synthetic_settings(args.config))
            plt.show()
            return
        config = load_config(args.config, input_path=args.input, preview=args.preview)
        if args.no_fusion:
            config = replace(config, graph=replace(config.graph, fuse_tasks=False))
        if args.benchmark:
            if config.pipeline == "legacy":
                config = replace(config, viewer=replace(config.viewer, enabled=False, cao_diagnostics=False,
                                                        cao_coefficients_only=False, cao_compare_modes=False))
                report = hf.benchmark(pipeline, args=(config,), mode=config.input.mode,
                                      fuse_tasks=config.graph.fuse_tasks,
                                      warmup_seconds=config.execution.warmup_seconds,
                                      duration_seconds=config.execution.benchmark_seconds).to_json()
            else:
                from .execution import run_profile

                report = run_profile(config, benchmark=True)
            print(json.dumps(report, indent=2))
            return
        images = run_demo(config)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        parser.error(str(error))
    if config.pipeline != "legacy":
        if images and (config.viewer.enabled or args.preview):
            from .execution import preview_product

            name = preview_product(config)
            if name not in images:
                name = next((name for name, result in images.items() if result.ndim == 3), None)
            if name is not None:
                show_images(images[name])
        return
    if images is not None and config.viewer["cao_coefficients_only"]:
        import matplotlib.pyplot as plt

        discard = config.correction_window - 1
        modes = config.aberration["zernike_modes"]
        if config.viewer["cao_compare_modes"]:
            comparison_figures(images, modes, discard)
        else:
            create_coefficient_viewer(images["coefficients"], modes, discard,
                                      slope_mode=config.aberration["slope_mode"])
        plt.show()
    elif isinstance(images, dict):
        import matplotlib.pyplot as plt
        from .viewer import create_viewer

        discard = config.correction_window - 1
        dashboard = create_viewer(images, xy_offset=discard + config.postprocessing["average_window"] - 1,
                                  discard_first=discard, zernike_modes=config.aberration["zernike_modes"])
        plt.show()
    elif images is not None:
        show_images(images)
