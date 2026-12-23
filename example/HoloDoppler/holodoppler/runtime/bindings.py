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

"""Locate installed Holoflow bindings or the repository's Release build."""
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import sys


def load_holoflow():
    try:
        return import_module("holoflow")
    except ModuleNotFoundError as exc:
        if exc.name != "holoflow":
            raise

    root = Path(__file__).resolve().parents[4]
    package_dir = root / "build" / "msvc-multi" / "python" / "Release"
    if not (package_dir / "holoflow" / "__init__.py").is_file():
        raise ModuleNotFoundError(
            "Build the Holoflow Release Python bindings with ENABLE_PYTHON=ON "
            "or install them in this environment.", name="holoflow"
        )
    sys.path.insert(0, str(package_dir))
    try:
        return import_module("holoflow")
    finally:
        sys.path.remove(str(package_dir))


@contextmanager
def stage(name):
    """Keep the same trace on bindings predating stage overview support."""
    factory = getattr(load_holoflow()._graph, "_stage", None)
    if factory is None:
        yield
    else:
        with factory(name):
            yield
