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

"""Present the graph probes' periodic samples and whole-run summaries."""
import sys
import time


class RunMetrics:
    def __init__(self):
        self.samples = {}
        self.final = {}
        self.last_display = 0.0

    def receive(self, execution):
        updated = False
        while (event := execution.receive_event()) is not None:
            kind = event.data["type"]
            if kind in ("throughput_summary", "latency_summary"):
                self.final[event.node_id] = event.data
            elif kind in ("throughput", "latency"):
                self.samples[event.node_id] = event.data
                updated = True
        now = time.monotonic()
        if updated and sys.stdout.isatty() and now - self.last_display >= 0.9:
            self.last_display = now
            rates = [self.samples.get(node, {}).get("fps") for node in ("input_fps", "output_fps")]
            latency = self.samples.get("latency", {}).get("oldest_ms")
            values = [f"{rate:,.1f}" if rate is not None else "—" for rate in rates]
            age = f"{latency['mean']:.2f} ms" if latency else "—"
            print(f"\rInput {values[0]} frames/s | Output {values[1]} packets/s | Latency {age}".ljust(90),
                  end="", flush=True)

    def report(self, *, has_outputs=True):
        if self.last_display:
            print()
        print(f"{'Throughput':<16}{'Count':>12}{'Average rate':>22}")
        for node, label, unit in (("input_fps", "Input frames", "frames/s"),
                                  ("output_fps", "Output packets", "packets/s")):
            if node == "output_fps" and not has_outputs:
                print(f"{label:<16}{0:>12}")
                return
            data = self.final[node]
            # Stopped loops have counts and elapsed time but no finite-run average.
            elapsed = data["elapsed_seconds"]
            rate = f"{data['total_frames'] / elapsed:,.1f} {unit}" if elapsed > 0 else "—"
            print(f"{label:<16}{data['total_frames']:>12,}{rate:>22}")
        latency = self.final["latency"]
        print(f"Host-ready latency ({latency['matched_outputs']:,} matched, "
              f"{latency['unmatched_outputs']:,} unmatched)")
        if stats := latency["oldest_ms"]:
            print(f"{'Min (ms)':>12}{'Mean (ms)':>12}{'Max (ms)':>12}")
            print(f"{stats['min']:12.3f}{stats['mean']:12.3f}{stats['max']:12.3f}")
