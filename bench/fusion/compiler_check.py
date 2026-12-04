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

"""Check the production compiler on exactly one trace, outside the resident-buffer timings."""

from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from workload import mismatch, operands, topological


def check_fft(case, inputs, expected):
    import holoflow as hf
    from holoflow._graph import operation

    x = case["x"]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "clock.holo"
        # One zero-valued frame drives the finite scheduler. The graph sees the same
        # input arrays as the resident-buffer runner, with a mutable field and fixed lens.
        path.write_bytes(
            struct.pack("<IHHIIIQB35sH", 0x4F4C4F48, 66, 16, 1, 1, 1, 2, 0, bytes(35), 0)
        )

        def pipeline():
            zero = (
                hf.sources.holofile(path, batch_size=1, loop=False).to("device").astype(hf.float32)
            )
            values = {}
            for key, array in inputs.items():
                tensor = hf.asarray(array.real)
                if np.iscomplexobj(array):
                    tensor = tensor.astype(hf.complex64) + hf.asarray(array.imag) * 1j
                if key == "x":
                    tensor = tensor + (
                        zero if tensor.dtype == zero.dtype else zero.astype(tensor.dtype)
                    )
                values[key] = tensor
            for name in topological(x):
                node = x["graph"]["nodes"][name]
                values[name] = operation(
                    node["type"],
                    tuple(values[k] for k in operands(x, name)),
                    node["params"],
                    node_id=name,
                )
            return tuple(
                hf.sinks.numpy(values[k], length=expected[k].shape[0]) for k in x["outputs"]
            )

        graph = hf.trace(pipeline)
        evidence = {}
        for enabled in (False, True):
            with graph.compile(
                Path(directory) / str(enabled), capture=False, fuse_tasks=enabled
            ) as run:
                run.start()
                arrays = run.result()
            dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
            evidence[str(enabled).lower()] = {
                "witness": mismatch(
                    dict(zip(x["outputs"], arrays, strict=True)), expected, x["accuracy"], False
                ),
                "compiled_markers": [
                    m
                    for m in (
                        "FusedFFT2",
                        "cuFFT power store callback",
                        "power_bands",
                        "cuFFT inverse projection store callback",
                    )
                    if m in dot
                ],
            }
    return evidence
