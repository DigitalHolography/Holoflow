# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Operand-order controls for HoloDoppler reductions and spectral propagation."""
import json

from numpy_pca import op


class Spectral:
    INPUT_DTYPE = "float32"
    CANDIDATES = [
        dict(id=key, label=label, role=role, source="bench/fusion_v2/numpy_spectral.py")
        for key, label, role in (
            ("decomposed", "NumPy primitives", "reference"),
            ("volume-first", "Compiler with volume on the left", "local"),
            ("cooperative", "Compiler with coefficient on the left", "compiler"),
        )
    ]

    def local_candidate(self, program, field, inputs, key):
        # Change only operand order. Both compiler candidates use the same passes.
        stages = [dict(s, inputs=s["inputs"][::-1]) if s["kind"] == "numpy.multiply" else s
                  for s in self.STAGES]
        out, raw = program.compiled_graph(dict(input=field, **inputs), json.dumps(stages),
                                          True, self.CONSTANT_INPUTS)
        return out, json.loads(raw)

    def execution_evidence(self, key, shape, info):
        paths = [s.get("backend") for s in info["stages"] if s["kind"] == "CooperativeFusion"]
        if key == "decomposed":
            if paths:
                raise RuntimeError(f"Unexpected cooperative reference: {paths}")
        elif len(paths) != 1 or paths[0] not in self.BACKENDS:
            raise RuntimeError(f"Missing spectral region for {key}: {paths}")
        return dict(operand_order="volume-first" if key == "volume-first" else "coefficient-first")


class Moments(Spectral):
    """Request the signed moment first to make output port mixups observable."""
    FREQUENCIES = (14, 32, 64)
    BACKENDS = {"cuda-weighted-sums"}
    RTOL = ATOL = 0

    def __init__(self, orders):
        self.orders = orders
        self.ID = "numpy-moments-" + "".join(map(str, orders))
        self.METADATA = dict(orders=orders, description="Shared leading-axis sums of a power volume.")
        self.CONSTANT_INPUTS = {f"w{i}" for i in orders if i}
        self.STAGES = []
        for i in orders:
            if i:
                self.STAGES.append(op(f"p{i}", "multiply", f"w{i}", "input"))
            self.STAGES.append(op(f"m{i}", "sum", f"p{i}" if i else "input", axis=[0], keepdims=False))
        self.STAGES.append(op("images", "concatenate", *(f"m{i}" for i in orders), axis=0))

    @staticmethod
    def generate_frame(rng, shape):
        import numpy as np
        # Small powers and integer bin weights give exact sums throughout the grid.
        return rng.integers(0, 16, size=shape, dtype=np.uint8).astype(np.float32)

    def prepare_inputs(self, shape):
        import numpy as np
        n = shape[0]
        bins = np.rint(np.fft.fftfreq(n) * n).astype(np.float32)[:, None, None]
        return {f"w{i}": bins**i for i in self.orders if i}

    def python_reference(self, x, **weights):
        import numpy as np
        return np.concatenate([(x * weights.get(f"w{i}", 1)).sum(axis=0, dtype=np.float64)
                               for i in self.orders]).astype(np.float32)


class Propagation(Spectral):
    ID = "numpy-hermitian-product"
    OUTPUT_DTYPE = "complex64"
    FREQUENCIES = (7, 32, 64)
    CONSTANT_INPUTS = {"lens"}
    BACKENDS = {"cufft-hermitian-load", "fft-hermitian-separate"}
    METADATA = dict(peak_atol=2e-6, description="Real temporal FFT, complex lens and spatial FFT.")
    STAGES = [op("temporal", "fft.fft", "input", axis=0, inverse=False, norm="backward"),
              op("weighted", "multiply", "lens", "temporal"),
              op("field", "fft.fft2", "weighted", axes=[-2, -1], inverse=False, norm="ortho")]

    @staticmethod
    def prepare_inputs(shape):
        import numpy as np
        h, w = shape[-2:]
        y, x = np.ogrid[:h, :w]
        phase = ((y - h // 2)**2 + (x - w // 2)**2) * 0.125
        return dict(lens=np.exp(1j * phase).astype(np.complex64))

    @staticmethod
    def python_reference(x, lens):
        import numpy as np
        spectrum = np.fft.fft(x.astype(np.float64), axis=0)
        return np.fft.fft2(lens * spectrum, norm="ortho").astype(np.complex64)


CASES = (Moments((1, 0, 2)), Moments((1, 0)), Moments((1, 2)), Moments((1, 0, 2, 3)), Propagation())
