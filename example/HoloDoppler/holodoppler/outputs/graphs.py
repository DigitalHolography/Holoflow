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

"""Render DOT artifacts emitted by the Holoflow compiler."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def graphviz_executable():
    dot = shutil.which("dot")
    if dot is None:
        raise ValueError("outputs.export_graphs requires Graphviz (dot on PATH)")
    return dot


def render_graphs(artifacts, dot, output_dir, *, large_graph=False):
    # Bound ranking and crossing reduction for unrolled TranSync iterations.
    layout = (["-Gnewrank=true", "-Gnslimit=1", "-Gnslimit1=1", "-Gsplines=line", "-Gmclimit=0.1"]
              if large_graph else [])
    for path in (artifacts.descriptor_dot, artifacts.compiled_dot):
        rendered = subprocess.run([dot, *layout, "-Tsvg", str(path), "-o", str(path.with_suffix(".svg"))],
                                  capture_output=True, text=True, errors="replace")
        if rendered.returncode:
            raise RuntimeError(f"Graphviz failed to render {path}: {rendered.stderr.strip()}")
    with TemporaryDirectory(dir=output_dir) as temporary:
        staged = []
        for graph in (artifacts.descriptor_dot, artifacts.compiled_dot):
            for source in (graph, graph.with_suffix(".svg")):
                target = Path(temporary) / source.name
                shutil.copyfile(source, target)
                staged.append(target)
        for target in staged:
            target.replace(output_dir / target.name)
    print(f"Graphs written to {output_dir}")
