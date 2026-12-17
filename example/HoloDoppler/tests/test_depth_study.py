# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Offline checks for the recording-specific pupil study."""

import json

import h5py
import numpy as np
import pytest
import yaml

from holodoppler.config.profiles import profiles
from holodoppler.outputs import depth_study as study


def test_archives_must_match(tmp_path):
    profiles_by_name = profiles()
    base = profiles_by_name["oct_cao_depth"]
    narrow = profiles_by_name["oct_cao_depth_8"]
    assert narrow.outputs.directory != base.outputs.directory
    assert narrow.input == base.input and narrow.nsight == base.nsight
    scan = narrow.pipeline.depth_scan
    assert scan.count == 64 and base.pipeline.depth_scan.count == 32
    path = study._archive(tmp_path, 8, 2)
    path.parent.mkdir()
    with h5py.File(path, "w") as archive:
        archive.attrs.update(config_json=narrow.model_dump_json(), first_frame=0,
                             output_frame_stride=512, zernike_modes=[4, 5, 6])
        archive["cao_depth_windows"] = scan.intervals()
        archive["cao_coefficients_measured"] = np.ones((26, 64, 3))
        archive["cao_pair_residuals"] = np.ones((26, 64, 2))
        for key in ("valid", "feature_fraction", "retained_fraction"):
            archive["cao_" + key] = np.ones((26, 64))
    with pytest.raises(ValueError, match="oct_xy_raw"):
        study.measurements(tmp_path, 8, 2)
    with h5py.File(path, "a") as archive:
        archive.create_dataset("oct_xy_raw", shape=(26, 64, 512, 512), dtype="f4")
    assert study.measurements(tmp_path, 8, 2)["valid"].all()
    with h5py.File(path, "a") as archive:
        config = json.loads(archive.attrs["config_json"])
        config["pipeline"]["cao"]["transync"]["max_iterations"] = 0
        archive.attrs["config_json"] = json.dumps(config)
    with pytest.raises(ValueError, match="geometry"):
        study.measurements(tmp_path, 8, 2)


def test_projection_and_inverse():
    basis, transfer, expected = study.optics()
    assert expected[0] == pytest.approx(-1.33665077, abs=1e-6)
    assert np.max(abs(expected[1:])) < 1e-5
    assert transfer[0, 256, 295] == 0 and transfer[0, 256, 296] == 1
    # Compare against a known real object in native FFT order.
    obj = np.random.default_rng(42).random((2, 16, 16), dtype=np.float32)
    field = np.fft.fftshift(np.fft.fft2(obj), axes=(-2, -1))
    modes = basis[:, ::32, ::32]
    c = np.array([-.8, .25, .75], np.float32)
    aberrated = field * np.exp(1j * sum(a * b for a, b in zip(c, modes)))
    raw, restored = study.views(aberrated, modes, np.stack([np.zeros_like(c), c]))
    assert study.nrmse(raw, obj.mean(axis=0)) > .1
    np.testing.assert_allclose(restored, obj.mean(axis=0), atol=1e-6)


def test_periodic_gradients():
    # The alternating columns have a jump of two at every pixel, including the wrap.
    image = np.tile([1, 3], (16, 8)).astype(np.float32)
    raw, brighter = study.metrics(np.stack([image, image * 2]))
    np.testing.assert_allclose(raw[[0, 1, 3]], [.5, 4, 1])
    assert 0 < raw[2] < .01
    np.testing.assert_allclose(brighter, raw * [1, 4, 4, 1, 1])


def test_skip_unsupported_depths():
    utility = np.zeros((3, len(study.GRID)))
    utility[0, 0] = utility[2, -1] = .01
    index = study.regularize(utility, [True, False, True], penalty=1)
    np.testing.assert_array_equal(study.GRID[index], [-2, 0, 2])


def test_frozen_calibration(tmp_path, monkeypatch):
    # Only training data exist. Three windows give positive, flat and insufficient support.
    raw = {v: np.ones((512, 1, 1)) for v in study.TRAIN}
    monkeypatch.setattr(study, "recording", lambda: raw)
    monkeypatch.setattr(study, "spectrum", lambda volume: volume)
    monkeypatch.setattr(study, "optics", lambda: (None, np.ones(5), np.array([-1., 0, 0])))

    def nominal(root, w, distance):
        assert distance == 2
        valid = np.zeros((26, 512 // w), bool)
        valid[study.TRAIN, :2] = True
        valid[study.TRAIN[:2], 2] = True
        measured = np.ones((*valid.shape, 3), np.float32)
        measured[:, 1] = 0
        return dict(valid=valid, coefficients_measured=measured)

    def sweep(pupil, modes, c, gains):
        utility = -np.sum((c * gains - 1)**2, axis=1, dtype=float)
        if np.ptp(gains[:, 0]) == 0 and (not c.any() or gains[0, 0] == 0):
            # Second pass with no effective correction. Simulate reduction noise.
            utility += 2e-15
        return utility

    monkeypatch.setattr(study, "measurements", nominal)
    monkeypatch.setattr(study, "_sweep", sweep)
    policy = study.train(tmp_path)
    assert yaml.safe_load((tmp_path / "calibration.yaml").read_text()) == policy
    assert len(policy["held_out"]) == 18 and {19, 20} <= set(policy["held_out"])
    for w in study.WIDTHS:
        table = policy["widths"][w]
        # Bias subtraction can increase a zero defocus estimate when the synthetic target is positive.
        assert table["selected"][0] == 2 and table["selected"][2:] == [0] * (512 // w - 2)
        assert not np.any(table["gains_z4_z56"][1][:2])
        assert table["train_log_gain"][1][1] == 0
        assert not np.any(table["train_log_gain"][2:])
        # Reapply selection to a saved table with a spurious unsupported improvement.
        table["train_log_gain"][2][1] = .01
        table["gains_z4_z56"][2][1] = [1, 1]
        study.select_policy(table)
        assert table["selected"][2] == 0 and not np.any(table["gains_z4_z56"][2])
        assert table["train_log_gain"][2][1] == 0
        data = nominal(tmp_path, w, 2)
        applied = study.corrections(data, table, np.array(policy["subtract_rad"]))
        np.testing.assert_array_equal(applied[0, 0, -1], [1, 1, 1])
        np.testing.assert_array_equal(applied[0, 0, 1], [-1, -1, -1])
        assert not applied[~data["valid"]].any()


def test_summary_uses_paired_held_out_support():
    shape = (5, 26, 1)
    c = np.zeros((*shape, 3))
    c[..., 0] = -1.5 * (np.arange(5) - 2)[:, None, None]
    c[:, study.TRAIN] = 99
    valid = np.ones(shape, bool)
    valid[0, study.TEST[0]] = False
    c[0, study.TEST[0]] = 100
    valid[2, study.TEST[1]] = False
    c[0, study.TEST[1]] = 100
    scores = np.ones((*shape, 6, 5))
    scores[..., 5, 2] = 1.1
    scores[0, study.TEST[0], :, :] = 1
    # Eight 0% and eight 20% changes, plus a valid 20% change with no nominal fit.
    scores[0, study.TEST[1:10], 0, 5, 2] = 1.2
    scores[0, study.TEST[10:], 0, 5, 2] = 1
    summary = study.summarize(dict(valid=valid, paired=valid & valid[2], delta=c, scores=scores,
                                   coefficients_measured=c, residual_rad=c, recovery=np.zeros(shape),
                                   nrmse=np.zeros_like(c)))
    assert summary["slope_rad_per_mm"] == [-1.5, 0, 0]
    row = summary["distances"][0]
    assert row["paired"] == 16 and row["valid"] == 17
    assert row["focus_pct"][-1][2] == pytest.approx(20)
