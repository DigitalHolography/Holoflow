# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Build local viewers for declarative and compiled DOT artifacts."""

from html import escape
import json
import shutil
import subprocess
import webbrowser


def write_graph_report(dot_path, *, descriptor=False):
    kind = "Declarative" if descriptor else "Compiled"
    stem = "descriptor_graph" if descriptor else "compiled_graph"
    dot_source = dot_path.read_bytes().decode("utf-8")
    # Escaping '<' keeps graph text from terminating the script element.
    script_source = json.dumps(dot_source).replace("<", r"\u003c")
    svg = dot_path.with_name(f"{stem}.svg")
    diagram = "<p>Graphviz rendering is unavailable. The original DOT is below.</p>"
    if dot := shutil.which("dot"):
        try:
            preview = dot_source
            if descriptor:
                from holoflow import _native

                spec = json.loads(dot_path.with_suffix(".json").read_text(encoding="utf-8"))
                # Large array literals can turn a single node into thousands of lines.
                for node in spec["nodes"].values():
                    node["debug"] = False
                preview = _native.Graph(json.dumps(spec)).to_dot()
            subprocess.run([dot, "-Tsvg", "-o", str(svg)], input=preview.encode("utf-8"),
                           check=True, capture_output=True, timeout=30)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            pass
        else:
            if descriptor:
                diagram = ('<input id="full-size" type="checkbox">'
                           '<label for="full-size">Show full size</label>')
            else:
                diagram = ""
            diagram += f'<div class="diagram"><img src="{svg.name}" alt="{kind} Holoflow graph"></div>'

    report = dot_path.with_name(f"{stem}.html")
    report.write_text(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{kind} Holoflow graph</title>
<style>
  body {{ font: 16px system-ui; margin: 2rem; color: #17212e; }}
  .actions {{ display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; }}
  .diagram {{ overflow: auto; max-height: 70vh; border: 1px solid #b8c3d1; margin: 1rem 0; }}
  img {{ display: block; }}
  #full-size:not(:checked) ~ .diagram img {{ max-width: 100%; max-height: 70vh; margin: auto; }}
  textarea {{ box-sizing: border-box; width: 100%; min-height: 16rem; font-family: monospace; }}
</style>
<h1>{kind} Holoflow graph</h1>
<div class="actions">
  <button id="copy" type="button">Copy DOT</button>
  <a href="{escape(dot_path.name)}" download>Download DOT</a>
  <span id="status" role="status"></span>
</div>
{diagram}
<label for="source">DOT source</label>
<textarea id="source" readonly spellcheck="false"></textarea>
<script>
const dotSource = {script_source};
const source = document.getElementById("source");
const status = document.getElementById("status");
source.value = dotSource;
document.getElementById("copy").addEventListener("click", async () => {{
  status.textContent = "";
  try {{
    await navigator.clipboard.writeText(dotSource);
    status.textContent = "DOT copied.";
    return;
  }} catch {{}}
  source.focus();
  source.select();
  let copied = false;
  try {{ copied = document.execCommand("copy"); }} catch {{}}
  status.textContent = copied ? "DOT copied." : "DOT selected. Use your clipboard shortcut to copy.";
}});
</script>
</html>
""", encoding="utf-8")
    return report


def show_graph_report(dot_path, open_browser, *, descriptor=False):
    kind = "Declarative" if descriptor else "Compiled"
    print(f"{kind} DOT: {dot_path}", flush=True)
    report = write_graph_report(dot_path, descriptor=descriptor)
    print(f"Graph report: {report}", flush=True)
    if open_browser:
        try:
            opened = webbrowser.open(report.as_uri(), new=2)
        except (OSError, webbrowser.Error):
            opened = False
        if not opened:
            print("Open the graph report path in your browser to view it.", flush=True)
