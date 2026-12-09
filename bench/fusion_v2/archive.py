# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Local study archive. Only sealed comparison cells are inputs to the report."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "Holoflow/studies"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def seal(path, content):
    """Atomically publish a complete immutable file without replacing an earlier result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(content.encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            file.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def backup_v1(archive, source=ROOT / "build/fusion"):
    target = archive / "v1" / "before-v2.zip"
    if target.exists():
        return target
    files = [source / n for n in ("cases.jsonl", "xy.jsonl", "report.html")]
    files += sorted((source / "catalogs").glob("*.jsonl"))
    files += sorted((source / "runs").glob("*.jsonl"))
    files += sorted(source.glob("*-ci-window.json"))
    if not (source / "report.html").exists() or not list((source / "runs").glob("*.jsonl")):
        raise FileNotFoundError(f"Expected an existing v1 report and saved runs in {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        hashes = {p.relative_to(source).as_posix(): digest(p) for p in files}
        with ZipFile(temp, "w", ZIP_DEFLATED) as z:
            for name in hashes:
                z.write(source / name, name)
            z.writestr("SHA256.json", json.dumps(hashes, indent=2))
        with ZipFile(temp) as z:
            for name, expected in hashes.items():
                with z.open(name) as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                        raise ValueError(f"Backup verification failed for {name}")
        os.link(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target
