# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

import sys
from unittest.mock import patch

import pytest
import yaml

from holodoppler.cli import main
from holodoppler.config.profiles import profiles
from holodoppler.runtime import nsight


@pytest.mark.parametrize("use_directory", [True, False])
@pytest.mark.parametrize("attribution", [True, False])
def test_automatic_capture(tmp_path, monkeypatch, use_directory, attribution):
    monkeypatch.delenv("NSYS_PROFILING_SESSION_ID", raising=False)
    monkeypatch.delenv("_HOLODOPPLER_NSYS_CHILD", raising=False)
    monkeypatch.setenv("NSYS_PATH", sys.executable)
    cfg = profiles()["fast_pca"]
    cfg.input.path = str(tmp_path / "my recording.holo")
    cfg.nsight.enabled = True
    cfg.nsight.task_attribution = attribution
    directory = tmp_path / "my reports" if use_directory else tmp_path
    if use_directory:
        cfg.outputs.directory = str(directory)
    settings = tmp_path / "pca study.yaml"
    settings.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    with patch.object(nsight.subprocess, "Popen") as start:
        start.return_value.__enter__.return_value.wait.return_value = 7
        assert main(["run", str(settings)]) == 7
    start.assert_called_once()
    command, = start.call_args.args
    assert directory.is_dir()
    assert command[:2] == [sys.executable, "profile"]
    assert [arg for arg in command if arg.startswith("--trace=")] == [
        "--trace=cuda,nvtx" if attribution else "--trace=cuda"]
    assert [arg for arg in command if arg.startswith("--cuda-graph-trace=")] == [
        "--cuda-graph-trace=node:nvtx-precapture" if attribution else "--cuda-graph-trace=node"]
    assert command[-5:] == [sys.executable, "-m", "holodoppler.cli", "run", str(settings)]
    assert command[command.index("--output") + 1] == str(directory / "my recording_pca_%n")
    assert "--capture-range=cudaProfilerApi" in command
    assert "--capture-range-end=stop" in command
    assert "--flush-on-cudaprofilerstop=true" in command
    assert start.call_args.kwargs["env"]["HOLOFLOW_NSYS_LIMIT_QUERIES"] == "1"
    monkeypatch.setenv("_HOLODOPPLER_NSYS_CHILD", start.call_args.kwargs["env"]["_HOLODOPPLER_NSYS_CHILD"])
    assert nsight.already_profiling()


def test_windows_discovery(tmp_path, monkeypatch):
    monkeypatch.delenv("NSYS_PATH", raising=False)
    monkeypatch.setattr(nsight.shutil, "which", lambda name: None)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="NSYS_PATH"):
        nsight._executable()
    for version in ("2026.9", "2026.10"):
        path = tmp_path / "NVIDIA Corporation" / f"Nsight Systems {version}" / "target-windows-x64" / "nsys.exe"
        path.parent.mkdir(parents=True)
        path.touch()
    assert nsight._executable() == str(path)
