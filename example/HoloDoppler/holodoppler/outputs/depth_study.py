# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Offline, recording-specific OCT study. No Holoflow bindings needed after acquisition."""

import argparse
import json
from pathlib import Path
import struct

import h5py
import numpy as np
import yaml

from .depth_report import _png

SOURCE = Path(r"D:\OCT_20201023_155140_8b.holo")
STEM = SOURCE.stem + "_oct_cao_depth"
ROOT = Path(r"D:\holoflow_holodoppler_out") / (STEM + "_experiments")
TRAIN = [0, 3, 6, 9, 12, 16, 21, 25]
TEST = [v for v in range(26) if v not in TRAIN]
WIDTHS = (8, 16)
NOMINAL = 2
DISTANCES = range(5)
GRID = np.arange(-2, 2.01, .25, dtype=np.float32)
POLICIES = ("raw", "legacy", "scalar", "split", "debiased", "selected")
METRICS = ("contrast", "gradient", "smoothed", "normalized_gradient", "normalized_smoothed")


def recording():
    with SOURCE.open("rb") as stream:
        if struct.unpack("<4s2xHIII", stream.read(20)) != (b"HOLO", 8, 512, 512, 26 * 512):
            raise ValueError("Expected 26 complete uint8 OCT volumes")
    return np.memmap(SOURCE, dtype=np.uint8, mode="r", offset=64, shape=(26, 512, 512, 512))


def _archive(root, width, distance):
    directory = root / f"w{width}_d{distance}"
    if (width, distance) == (16, NOMINAL) and not directory.exists():
        directory = root.parent
    return directory / (STEM + ".h5")


def measurements(root, width, distance):
    path = _archive(root, width, distance)
    with h5py.File(path) as archive:
        config = json.loads(archive.attrs["config_json"])
        p = config["pipeline"]
        acq = config["acquisition"]
        scan = p["depth_scan"]
        intervals = [(z, z + width) for z in range(0, 512, width)]
        if not (archive.attrs["first_frame"] == 0 and archive.attrs["output_frame_stride"] == 512
                and Path(config["input"]["path"]).name == SOURCE.name
                and np.array_equal(archive.attrs["zernike_modes"], [4, 5, 6])
                and p["propagation"] == dict(method="angular_spectrum", distance_m=distance / 1000)
                and p["filter2d"] == dict(inner_radius=40, outer_radius=362)
                and p["temporal_analysis"]["normalization"] == "backward"
                and acq["wavelength_m"] == 852e-9 and acq["pixel_pitch_m"] == [12e-6, 12e-6]
                and p["cao"]["subapertures"] == 7
                and p["cao"]["transync"] == dict(enabled=True, c=.9, max_iterations=30, min_threshold=1e-8)
                and p["cao"]["slope_mode"] == "full_pairwise" and p["cao"]["skip_outside_pupil"]
                and p["cao"]["correlation_roi"] == dict(pattern="box", radius=.5)
                and p["cao"]["zernike_modes"] == [4, 5, 6]
                and scan["start"] == 0 and scan["stop"] == 512 and scan["window_size"] == width
                and scan["min_feature_fraction"] == .25 and scan["min_retained_fraction"] == .5
                and np.array_equal(archive["cao_depth_windows"][:], intervals)):
            raise ValueError(f"Unexpected OCT geometry or sampling in {path}")
        if distance == NOMINAL and ("oct_xy_raw" not in archive
                                    or archive["oct_xy_raw"].shape != (26, len(intervals), 512, 512)
                                    or p["postprocessing"]["contrast"] is not None):
            raise ValueError(f"Expected unclipped nominal oct_xy_raw in {path}")
        result = {key: archive["cao_" + key][:] for key in
                  ("coefficients_measured", "valid", "feature_fraction", "retained_fraction")}
        result["residual_px"] = np.median(archive["cao_pair_residuals"][:], axis=-1)
        for key, values in result.items():
            shape = (26, len(intervals), 3) if key == "coefficients_measured" else (26, len(intervals))
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {key} in {path}")
        result["valid"] = result["valid"].astype(bool)
        return result


def optics():
    """Unwrapped rad/mm up to piston, exact complex transfer and covered-grid Noll modes."""
    y, x = np.indices((512, 512), dtype=float)
    r2 = (x - 256)**2 + (y - 256)**2
    mask = (r2 >= 40**2) & (r2 < 362**2)
    rho2 = r2 * (852e-9 / (512 * 12e-6))**2
    k = 2 * np.pi * .001 / 852e-9
    phase = -k * rho2 / (1 + np.sqrt(1 - rho2))
    transfer = np.stack([mask * np.exp(1j * d * (phase + k)) for d in DISTANCES]).astype(np.complex64)
    # The 7x7 tiles cover 511 samples, starting at index zero on each axis.
    u, v = (x - 255) / 255.5, (y - 255) / 255.5
    basis = np.stack([np.sqrt(3) * (2 * (u*u + v*v) - 1), 2 * np.sqrt(6) * u*v, np.sqrt(6) * (u*u - v*v)])
    support = (u*u + v*v <= 1) & mask
    design = np.stack([np.ones_like(u), 2*u, 2*v, *basis])[:, support].T
    expected = np.linalg.lstsq(design, phase[support], rcond=None)[0][3:]
    return basis.astype(np.float32), transfer, expected


def spectrum(volume):
    field = np.fft.fft(volume, axis=0).astype(np.complex64)
    for start in range(0, len(field), 16):
        block = field[start:start + 16]
        block[:] = np.fft.fftshift(np.fft.fft2(block), axes=(-2, -1))
    return field


def views(pupil, basis, corrections):
    """Mean XY magnitudes, one per correction. Centering changes only the IFFT phase."""
    images = []
    for c in corrections:
        phase = np.einsum("m,myx->yx", c, basis)
        field = np.fft.ifft2(pupil * np.exp(-1j * phase))
        images.append(np.abs(field).mean(axis=0))
    return np.asarray(images, dtype=np.float32)


def scores(images):
    """Periodic XY differences, normalized for brightness, before and after smoothing."""
    mean = images.mean(axis=(-1, -2), dtype=float)

    def gradient(data):
        return sum(((data - np.roll(data, 1, axis=a))**2).mean(axis=(-1, -2), dtype=float)
                   for a in (-1, -2)) / mean**2

    weights = np.exp(-.5 * (np.arange(-5, 6) / 1.25)**2)
    smooth = images
    for axis in (-1, -2):
        smooth = sum(np.float32(w) * np.roll(smooth, j, axis=axis)
                     for j, w in enumerate(weights / weights.sum(), start=-5))
    return np.column_stack((images.std(axis=(-1, -2), dtype=float) / mean, gradient(images), gradient(smooth)))


def regularize(utility, supported, penalty=.005):
    """Maximize utility minus squared gain jumps independently on each contiguous run."""
    output = np.full(len(utility), len(GRID) // 2, dtype=int)
    cost = penalty * (GRID[:, None] - GRID)**2
    boundaries = np.flatnonzero(np.diff(np.r_[False, supported, False]))
    for start, stop in boundaries.reshape(-1, 2):
        best = utility[start]
        previous = []
        for z in range(start + 1, stop):
            choices = best[:, None] - cost
            previous.append(choices.argmax(axis=0))
            best = utility[z] + choices.max(axis=0)
        # Prefer zero over a nonzero constant when the run is completely flat.
        j = np.argmax(best - np.abs(GRID) * 1e-12)
        for z in reversed(range(start, stop)):
            output[z] = j
            if z > start:
                j = previous[z - start - 1][j]
    return output


def metrics(images):
    normalized = scores(images)
    gradient = normalized[:, 1:] * images.mean(axis=(-1, -2), dtype=float)[:, None]**2
    return np.column_stack((normalized[:, 0], gradient, normalized[:, 1:]))


def _sweep(pupil, basis, coefficients, gains):
    metric = metrics(views(pupil, basis, coefficients * gains))[:, 2]
    if not np.all(np.isfinite(metric) & (metric > 0)):
        raise ValueError("Invalid training gradient")
    return np.log(metric.astype(float))


def select_policy(table):
    """Mask unsupported or ineffective candidates and update one width table in place."""
    achieved = np.asarray(table["train_log_gain"])
    gains = np.asarray(table["gains_z4_z56"])
    # A repeated zero-gain reduction can differ from its baseline by a few ulps.
    fallback = ((np.asarray(table["support"])[:, None] < 3) | (achieved <= 1e-12)
                | np.all(gains == 0, axis=-1))
    achieved[fallback] = 0
    gains[fallback] = 0
    table.update(gains_z4_z56=gains.tolist(), train_log_gain=achieved.tolist(),
                 selected=np.where(achieved.max(axis=1) > 0, achieved.argmax(axis=1) + 2, 0).tolist())


def train(root):
    """One coordinate pass. Never use a perturbed acquisition or a held-out score to choose gains."""
    raw = recording()
    basis, transfer, expected = optics()
    bias = np.array([NOMINAL * expected[0], 0, 0], np.float32)
    nominal = {w: measurements(root, w, NOMINAL) for w in WIDTHS}
    policy = dict(source=SOURCE.name, nominal_mm=NOMINAL, train=TRAIN, held_out=TEST,
                  modes=[4, 5, 6], expected_rad_per_mm=expected.tolist(), subtract_rad=bias.tolist(), widths={})
    zero = len(GRID) // 2
    scalar = np.repeat(GRID[:, None], 3, axis=1)
    defocus = scalar.copy()
    defocus[:, 1:] = 0
    reference = {w: np.zeros((26, 512 // w)) for w in WIDTHS}
    first = {}
    for step in (0, 1):
        accumulated = {w: np.zeros((512 // w, 3, len(GRID))) for w in WIDTHS}
        for v in TRAIN:
            print(f"Training pass {step + 1}, volume {v}", flush=True)
            field = spectrum(raw[v])
            for w, data in nominal.items():
                for z in np.flatnonzero(data["valid"][v]):
                    pupil = field[z*w:(z+1)*w] * transfer[NOMINAL]
                    measured = data["coefficients_measured"][v, z]
                    if step == 0:
                        values = _sweep(pupil, basis, measured, scalar)
                        reference[w][v, z] = values[zero]
                        accumulated[w][z, 0] += values - values[zero]
                    for i, c in enumerate((measured, measured - bias), start=1):
                        gains = defocus
                        if step:
                            gains = scalar.copy()
                            gains[:, 0] = first[w][z, i]
                        accumulated[w][z, i] += _sweep(pupil, basis, c, gains) - reference[w][v, z]
            del field
        for w, data in nominal.items():
            count = data["valid"][TRAIN].sum(axis=0)
            utility = accumulated[w] / np.maximum(count[:, None, None], 1)
            index = np.column_stack([regularize(u, count >= 3) for u in utility.transpose(1, 0, 2)])
            achieved = np.take_along_axis(utility, index[..., None], axis=2)[..., 0]
            if step == 0:
                first[w] = GRID[index]
                policy["widths"][w] = {"support": count.tolist(), "scalar_log_gain": achieved[:, 0].tolist()}
                continue
            table = policy["widths"][w]
            achieved[:, 0] = table.pop("scalar_log_gain")
            gains = np.stack([first[w], GRID[index]], axis=-1)
            gains[:, 0, 1] = gains[:, 0, 0]
            table.update(gains_z4_z56=gains, train_log_gain=achieved)
            select_policy(table)
    policy["candidates"] = list(POLICIES[2:5])
    policy["policies"] = list(POLICIES)
    (root / "calibration.yaml").write_text(yaml.safe_dump(policy, sort_keys=False), encoding="utf-8")
    return policy


def corrections(data, table, bias):
    """Expand learned gains without consulting the nominal measurement at inference."""
    measured = data["coefficients_measured"]
    out = np.zeros((*measured.shape[:-1], len(POLICIES), 3), np.float32)
    out[..., 1, :] = -measured
    gains = np.asarray(table["gains_z4_z56"], dtype=np.float32)[..., [0, 1, 1]]
    out[..., 2:5, :] = measured[..., None, :] * gains
    out[..., 4, :] = (measured - bias) * gains[:, 2]
    out[..., 5, :] = out[..., np.arange(len(gains)), table["selected"], :]
    out[~data["valid"]] = 0
    return out


def _study_data(root, w, policy, expected):
    scans = [measurements(root, w, d) for d in DISTANCES]
    data = {key: np.stack([s[key] for s in scans]) for key in scans[0]}
    data["correction"] = corrections(data, policy["widths"][w], np.array(policy["subtract_rad"], np.float32))
    paired = data["valid"] & data["valid"][NOMINAL]
    c = data["coefficients_measured"]
    data["paired"] = paired
    data["delta"] = np.where(paired[..., None], c - c[NOMINAL], 0)
    offset = np.arange(5) - NOMINAL
    data["residual_rad"] = data["delta"] - offset[:, None, None, None] * expected
    data["residual_rad"][~paired] = np.nan
    data["scores"] = np.empty((*paired.shape, len(POLICIES), len(METRICS)))
    data["nrmse"] = np.zeros((*paired.shape, 3))
    data["stretch"] = np.empty((*paired.shape[1:], 2))
    data["nominal_raw_nrmse"] = np.empty(paired.shape[1:])
    return data


def nrmse(images, reference):
    return np.sqrt(np.mean((images - reference)**2, axis=(-2, -1), dtype=float)
                   / np.mean(reference**2, dtype=float))


def _preview(directory, key, images, stretch):
    # Preserve the same intensity mapping for every distance, even when a candidate clips.
    low, high = stretch
    reduced = images.reshape(len(images), 256, 2, 256, 2).mean(axis=(2, 4))
    pixels = np.rint(np.clip((reduced - low) * (255 / (high - low or 1)), 0, 255)).astype(np.uint8)
    for i, image in enumerate(pixels):
        _png(directory / f"{key}-{i}.png", image)


def _window(directory, data, field, optics_data, v, w, z):
    basis, transfer, _ = optics_data
    field = field[z*w:(z+1)*w]
    reference = None
    results = np.empty((len(DISTANCES), len(POLICIES), 512, 512), np.float32)
    for d in (NOMINAL, 0, 1, 3, 4):
        idx = d, v, z
        pupil = field * transfer[d]
        commands = np.vstack((data["correction"][idx], data["delta"][idx]))
        # Raw fallback, selected policy and differential correction can share an IFFT.
        unique, inverse = np.unique(commands, axis=0, return_inverse=True)
        images = views(pupil, basis, unique)
        inverse = inverse.ravel()
        data["scores"][idx] = metrics(images)[inverse[:-1]]
        results[d] = images[inverse[:-1]]
        focus = results[d]
        if d == NOMINAL:
            reference = focus[0]
            stretch = np.percentile(reference[::2, ::2], [.05, 99.95])
            data["stretch"][v, z] = stretch
            _preview(directory, f"{w}-{v}-{z}-{d}", focus[[0, -1]], stretch)
        else:
            restored = images[inverse[-1]]
            exact = views(pupil * (transfer[NOMINAL] * transfer[d].conj()), basis, commands[:1])[0]
            data["nrmse"][idx] = nrmse(np.stack([focus[0], restored, exact]), reference)
            _preview(directory, f"{w}-{v}-{z}-{d}", np.stack([focus[0], focus[-1], restored]), stretch)
    return results


def _check_nominal(root, data, v, w, z, images):
    with h5py.File(_archive(root, w, NOMINAL)) as archive:
        for i, image in enumerate(images):
            reference = archive["oct_xy_raw"][v, z + i]
            error = nrmse(image[NOMINAL, 0], reference)
            data["nominal_raw_nrmse"][v, z + i] = error
            if not error < 1e-4:
                raise ValueError(f"OCT reference mismatch at volume {v}, width {w}, window {z+i}: {error}")


def _check_policy(policy, expected):
    if (policy["train"] != TRAIN or policy["held_out"] != TEST
            or policy["policies"] != list(POLICIES) or policy["candidates"] != list(POLICIES[2:5])
            or policy["nominal_mm"] != NOMINAL or policy["modes"] != [4, 5, 6]
            or not np.allclose(policy["subtract_rad"], [NOMINAL * expected[0], 0, 0])
            or not np.allclose(policy["expected_rad_per_mm"], expected)):
        raise ValueError("Incompatible gain calibration")


def evaluate(root):
    """Store full-resolution metrics. The small PNGs are for inspection only."""
    policy = yaml.safe_load((root / "calibration.yaml").read_text(encoding="utf-8"))
    optical = optics()
    expected = optical[2]
    _check_policy(policy, expected)
    raw = recording()
    data = {w: _study_data(root, w, policy, expected) for w in WIDTHS}
    directory = root / "study_previews"
    directory.mkdir(exist_ok=True)
    matched = np.empty_like(data[16]["scores"])
    raw_error = np.empty_like(data[16]["valid"], dtype=float)
    for v in range(len(raw)):
        print(f"Evaluating volume {v}", flush=True)
        field = spectrum(raw[v])
        for z in range(32):
            a = _window(directory, data[8], field, optical, v, 8, 2*z)
            b = _window(directory, data[8], field, optical, v, 8, 2*z + 1)
            _check_nominal(root, data[8], v, 8, 2*z, [a, b])
            combined = (a + b) / 2
            del a, b
            matched[:, v, z] = metrics(combined.reshape(-1, 512, 512)).reshape(5, len(POLICIES), -1)
            wide = _window(directory, data[16], field, optical, v, 16, z)
            _check_nominal(root, data[16], v, 16, z, [wide])
            raw_error[:, v, z] = [nrmse(i[0], j[0]) for i, j in zip(combined, wide)]
            if not np.all(raw_error[:, v, z] < 1e-4):
                raise ValueError(f"8-bin recombination mismatch at volume {v}, window {z}")
            del wide, combined
        del field

    # Compare estimates only where the two halves and their common 16-bin estimate are usable.
    valid = data[8]["valid"]
    support = valid[..., ::2] & valid[..., 1::2] & data[16]["valid"]
    c = data[8]["coefficients_measured"]
    for w, values in data.items():
        if not np.all(values["nrmse"][..., 2] < 1e-4):
            raise ValueError(f"Inverse transfer mismatch for width {w}")
        if not np.isfinite(values["scores"]).all() or not np.isfinite(values["nrmse"]).all():
            raise ValueError(f"Nonfinite metrics for width {w}")
    with h5py.File(root / "metrics.h5", "w") as archive:
        archive["calibration_yaml"] = yaml.safe_dump(policy, sort_keys=False)
        archive.attrs.update(train=TRAIN, held_out=TEST, expected_rad_per_mm=expected,
                             distance_mm=list(DISTANCES), nominal_mm=NOMINAL, modes=[4, 5, 6],
                             policies=POLICIES, metrics=METRICS, nrmse=["before", "after", "exact"],
                             axes="distance, volume, window[, policy, metric or mode]")
        archive["matched/scores8"] = matched
        archive["matched/valid"] = support
        archive["matched/raw_nrmse"] = raw_error
        archive["matched/adjacent_difference"] = np.where(
            support[..., None], c[..., ::2, :] - c[..., 1::2, :], np.nan)
        archive["matched/mean_minus_16"] = np.where(
            support[..., None], (c[..., ::2, :] + c[..., 1::2, :]) / 2 - data[16]["coefficients_measured"], np.nan)
        for w, values in data.items():
            error = values["nrmse"]
            use = values["paired"] & (error[..., 0] > 0)
            values["recovery"] = 1 - np.divide(error[..., 1], error[..., 0],
                                                out=np.full_like(error[..., 0], np.nan), where=use)
            for name, array in values.items():
                archive[f"w{w}/{name}"] = array


def _median(values):
    return np.median(values, axis=0).tolist() if len(values) else None


def _changes(scores):
    """Median of paired per-window percentage changes from the raw view."""
    return _median(100 * (scores / scores[:, :1] - 1))


def summarize(data, volumes=TEST):
    """Held-out metrics. Pair differential observations but score independent focus on its own support."""
    valid = data["valid"][:, volumes]
    paired = data["paired"][:, volumes]
    x = paired * (np.arange(5) - NOMINAL)[:, None, None]
    delta = data["delta"][:, volumes]
    denominator = np.sum(x**2)
    slope = (np.einsum("dtz,dtzm->m", x, delta) / denominator).tolist() if denominator else None
    rows = []
    for d in DISTANCES:
        c = data["coefficients_measured"][d, volumes]
        spread = [np.std(row[keep], axis=0) for row, keep in zip(c.transpose(1, 0, 2), valid[d].T)
                  if np.count_nonzero(keep) >= 2]
        scores = data["scores"][d, volumes]
        error = data["nrmse"][d, volumes][paired[d]]
        recovery = data["recovery"][d, volumes][paired[d]]
        rows.append(dict(valid=int(valid[d].sum()), total=int(valid[d].size), paired=int(paired[d].sum()),
                         temporal_std_rad=_median(spread), focus_pct=_changes(scores[valid[d]]),
                         with_fallback_pct=_changes(scores.reshape(-1, *scores.shape[-2:])),
                         delta_rad=_median(delta[d][paired[d]]),
                         absolute_residual_rad=_median(abs(data["residual_rad"][d, volumes][paired[d]])),
                         nrmse=_median(error), recovery=_median(recovery[np.isfinite(recovery)])))
    return dict(slope_rad_per_mm=slope, distances=rows)


def _matched(archive, wide, volumes=TEST):
    group = archive["matched"]
    rows = []
    for d in DISTANCES:
        keep = group["valid"][d, volumes]
        narrow = group["scores8"][d, volumes][keep]
        direct = wide[d, volumes][keep]
        rows.append(dict(valid=int(keep.sum()), total=int(keep.size),
                         adjacent_rad=_median(abs(group["adjacent_difference"][d, volumes][keep])),
                         difference_rad=_median(abs(group["mean_minus_16"][d, volumes][keep])),
                         recombined_pct=_changes(narrow), direct_pct=_changes(direct),
                         relative_pct=_median(100 * (narrow / direct - 1))))
    return rows


def render(root):
    summary = {}
    independent = [v for v in TEST if v not in (19, 20)]
    sensitivity = dict(held_out=independent)
    with h5py.File(root / "metrics.h5") as archive:
        policy = yaml.safe_load(archive["calibration_yaml"][()])
        attrs = archive.attrs
        _check_policy(policy, attrs["expected_rad_per_mm"])
        for key, expected in dict(train=TRAIN, held_out=TEST, policies=POLICIES, metrics=METRICS,
                                  modes=[4, 5, 6], distance_mm=list(DISTANCES), nominal_mm=NOMINAL).items():
            if not np.array_equal(attrs[key], expected):
                raise ValueError(f"Unexpected {key} in metrics archive")
        report = dict(train=TRAIN, policies=POLICIES, metrics=METRICS, expected=policy["expected_rad_per_mm"],
                      calibration=policy["widths"])
        for w in WIDTHS:
            data = {key: ds[:] for key, ds in archive[f"w{w}"].items()}
            summary[w] = summarize(data)
            sensitivity[w] = summarize(data, independent)
            report[w] = {key: data[key].tolist() for key in
                         ("valid", "paired", "coefficients_measured", "nrmse", "feature_fraction",
                          "retained_fraction", "residual_px", "stretch")}
            report[w]["selected"] = data["correction"][..., -1, :].tolist()
            report[w]["change"] = (100 * (data["scores"][..., -1, :3] / data["scores"][..., 0, :3] - 1)).tolist()
            summary[w]["max_reference_nrmse"] = float(data["nominal_raw_nrmse"].max())
            summary[w]["max_inverse_nrmse"] = float(data["nrmse"][..., 2].max())
        wide = archive["w16/scores"][:]
        summary["matched"] = _matched(archive, wide)
        sensitivity["matched"] = _matched(archive, wide, independent)
        summary["max_recombination_nrmse"] = float(archive["matched/raw_nrmse"][:].max())
    results = dict(metrics=METRICS, policies=POLICIES, held_out=TEST, expected=report["expected"],
                   results=summary, excluding_19_20=sensitivity)
    (root / "summary.json").write_text(json.dumps(results, allow_nan=False, indent=2), encoding="utf-8")
    template = Path(__file__).with_name("depth_study.html").read_text(encoding="utf-8")
    payload = json.dumps(dict(report, summary=summary), allow_nan=False, separators=(",", ":"))
    page = root / "study.html"
    page.write_text(template.replace("/*DATA*/", payload), encoding="utf-8")
    return page


def acquire(root):
    """Use the existing graph and skip complete compatible runs. Never overwrite an acquisition."""
    from ..config.models import RunConfig
    from ..config.profiles import profiles
    from ..runtime.runner import run

    profile = profiles()["oct_cao_depth"]
    for w in WIDTHS:
        for d in DISTANCES:
            if _archive(root, w, d).is_file():
                measurements(root, w, d)
                continue
            config = profile.model_dump()
            config["pipeline"]["depth_scan"].update(window_size=w, report_html=False)
            config["pipeline"]["propagation"]["distance_m"] = d / 1000
            outputs = config["outputs"]
            outputs.update(directory=str(root / f"w{w}_d{d}"), export_graphs=False, export_perfetto=False)
            if d != NOMINAL:
                outputs["products"] = [name for name in outputs["products"]
                                       if name.startswith("cao_") and name != "cao_phase"]
            run(RunConfig.model_validate(config))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    steps = dict(acquire=acquire, train=train, evaluate=evaluate, render=render)
    parser.add_argument("step", choices=steps)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    steps[args.step](args.root)
