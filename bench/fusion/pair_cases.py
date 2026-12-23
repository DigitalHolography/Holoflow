# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""One concrete direct-edge witness per compatible public NumPy factory pair."""
from itertools import product
import numpy as np

from corpus import identifier
from numpy_pca import op
from operation_pairs import SOURCES, public_operations

SOURCE = {s.removeprefix("numpy.") for s in SOURCES}
EIGH = "linalg.eigh"
INVERSE = "fft.irfft2"
FORWARD = {"fft.fft", "fft.fft2", "fft.rfft2"}
MAP = {"abs", "add", "astype", "clip", "conj", "divide", "exp", "floor", "greater",
       "isfinite", "multiply", "square", "subtract", "where"}
REDUCE = {"min", "max", "sum"}
VIEW = {"reshape", "slice", "transpose"}
TRANSFER = VIEW | {"copy", "concatenate", "fft.fftshift"}
INDEX = {"take", "take_along_axis"}
MATRIX = {"argmax", "fft.fft2", "fft.rfft2", INVERSE, EIGH, "matmul", "take_along_axis"}
REAL_ONLY = REDUCE | {"abs", "arange", "clip", "floor", INVERSE, "subtract", "array"}
CONSUMERS = MAP | REDUCE | TRANSFER | INDEX | FORWARD | {INVERSE, EIGH, "matmul", "argmax", "pad"}
SEEDS = (20261223, 20261224)
TYPES = {"f": "F32", "c": "CF32", "u": "U32"}


def kind(value):
    return "U8" if value.dtype == np.uint8 else TYPES[value.dtype.kind]


def classify(a, b):
    # All ports count. A mask can feed extrema/where and argmax can feed a gather.
    if b in SOURCE:
        return "invalid", "arrays.cu: no input ports"
    if a in {"scalar", "arange"} and b in MATRIX:
        return "unsupported", "arrays.cu, detail.cuh: rank-one output, matrix input required"
    if a == "argmax" and b not in TRANSFER | INDEX | {"astype"}:
        return "unsupported", "reduction.cu: U32 output, no U32 input port"
    if a in {"isfinite", "greater"} and b not in TRANSFER | {"astype", "min", "max", "where"}:
        return "unsupported", "elementwise.cu: U8 output, no U8 input port"
    if a in FORWARD and b in REDUCE | {"floor", "clip", "greater", "subtract", "argmax", "fft.rfft2"}:
        return "unsupported", "fft.cu: CF32 output, no CF32 input port"
    if b == INVERSE and a in REAL_ONLY:
        return "unsupported", "fft.cu: CF32 required, no CF32 output"
    return "probe", None


def inventory(scope, only, size):
    names = [name.removeprefix("numpy.") for name in public_operations()]
    if set(names) != SOURCE | CONSUMERS or len(names) != 36:
        raise ValueError("Registry changed, audit pair contracts")
    for a, b in product(sorted(names, key=lambda a: a in SOURCE), names):
        pair = f"{a}:{b}"
        if scope != "all" and (a in SOURCE) != (scope == "sources"):
            continue
        if only and pair not in only:
            continue
        status, reason = classify(a, b)
        if size == "tile" and (a not in MAP or b not in MAP | REDUCE or status != "probe"):
            raise ValueError(f"Tile timing supports compatible map to map/reduction pairs only: {pair}")
        case = dict(pair=pair, producer=a, consumer=b, size=size, classification=status, reason=reason,
                    seeds=list(SEEDS), route="finite" if a in SOURCE else "resident")
        yield dict(case, id=identifier("pair", case))


def align(vectors, values, observed):
    # Solver phases are arbitrary. Only rotate within exactly repeated eigenspaces.
    basis = vectors.copy()
    for value in np.unique(values):
        mask = values == value
        q = vectors[:, mask]
        u, _, vh = np.linalg.svd(q.conj().T @ observed[:, mask])
        basis[:, mask] = q @ (u @ vh)
    return basis


def frame(case, index, observed=None):
    a, b = case["producer"], case["consumer"]
    rng = np.random.default_rng(SEEDS[index])
    graph, data, refs = [], {}, {}
    n = 2 if b in {INVERSE, EIGH} or a == EIGH else 4
    shape = (128, 192) if case["size"] == "tile" else (n, n)
    complex_edge = b == INVERSE and a not in FORWARD

    def samples(dims):
        return rng.integers(-12, 13, dims).astype(np.float32) / np.float32(8)

    def external(name, value):
        x = data[name] = np.ascontiguousarray(value)
        if x.dtype.kind in "fc":
            return x.astype(np.complex128 if np.iscomplexobj(x) else np.float64)
        return x

    def stage(name, k, src, x, port=0):
        args, params = [src], {}

        def extra(label, value, first=False):
            key = name + "_" + label
            args.insert(0 if first else len(args), key)
            return external(key, value)

        def peer(dims):
            return samples(dims).astype(np.complex64 if np.iscomplexobj(x) else np.float32)

        if k in {"abs", "conj", "exp", "floor", "square", "copy", "isfinite"}:
            y = getattr(np, k)(x)
            if k == "isfinite":
                y = y.astype(np.uint8)
        elif k in {"add", "subtract", "multiply", "divide", "greater"}:
            rhs = np.full((1,), 2 ** (index + 1), np.float32) if k == "divide" else samples(x.shape)
            y = getattr(np, k)(x, extra("rhs", rhs))
            if k == "greater":
                y = y.astype(np.uint8)
        elif k == "astype":
            target = "CF32" if name == "p" and complex_edge else "F32"
            params = dict(target=target)
            y = x.astype(np.complex128) if target == "CF32" else x.real.astype(np.float64)
        elif k == "clip":
            lo, hi = (extra(label, np.array([v], np.float32)) for label, v in (("lo", -.75), ("hi", .75)))
            y = np.clip(x, lo, hi)
        elif k == "where":
            if x.dtype == np.uint8:
                mask, left = x, extra("left", samples(x.shape))
            else:
                mask = extra("mask", rng.integers(0, 2, x.shape, dtype=np.uint8), first=True)
                left = x
            y = np.where(mask, left, extra("right", samples(x.shape)))
        elif k in REDUCE:
            params = dict(axis=[0], keepdims=False)
            if x.dtype == np.uint8:
                params["initial"] = 4 if k == "min" else -4
                y = getattr(np, k)(extra("value", samples(x.shape), first=True), axis=0,
                                   where=x.astype(bool), initial=params["initial"])
            else:
                y = getattr(np, k)(x, axis=0)
        elif k == "argmax":
            params = dict(axis=1, keepdims=True)
            y = x.argmax(**params).astype(np.uint32)
        elif k == "matmul":
            y = np.einsum("ik,kj->ij", x, extra("matrix", peer((x.shape[1], n))), optimize=False)
        elif k == EIGH:
            params = dict(uplo="L")
            values, vectors = np.linalg.eigh(x, UPLO="L")
            if observed is not None:
                vectors = align(vectors, values, observed[name + "1"])
            refs[name + "0"], refs[name + "1"] = values, vectors
            y = vectors if b in MATRIX else values
        elif k in FORWARD | {INVERSE}:
            params = dict(axis=-1) if k == "fft.fft" else dict(axes=[-2, -1])
            if k == INVERSE:
                params["s"] = [x.shape[-2], 2 * (x.shape[-1] - 1)]
                if not np.allclose(np.fft.rfft2(np.fft.irfft2(x, **params)), x, rtol=0, atol=1e-12):
                    raise ValueError("Non-Hermitian packed input")
            y = getattr(np.fft, k.split(".")[1])(x, **params)
        elif k == "fft.fftshift":
            params = dict(axes=[-1])
            y = np.fft.fftshift(x, axes=-1)
        elif k == "reshape":
            params = dict(shape=list(shape) if name == "p" else [x.size])
            y = x.reshape(params["shape"])
        elif k == "transpose":
            axes = list(range(x.ndim))
            if name != "p" or b != "argmax":
                axes.reverse()
            params = dict(axes=axes)
            y = x.transpose(axes)
        elif k == "slice":
            start = int(x.shape[0] > 1)
            params = dict(slices=[dict(start=start)])
            y = x[start:]
        elif k == "concatenate":
            params = dict(axis=0)
            other = peer(x.shape) if x.dtype.kind in "fc" else np.zeros(x.shape, x.dtype)
            y = np.concatenate((x, extra("second", other)))
        elif k == "pad":
            widths = [[0, 1]] * x.ndim
            params = dict(pad_width=widths, mode="constant")
            y = np.pad(x, widths)
        elif k in INDEX:
            along = k == "take_along_axis"
            params = dict(axis=1 if along else 0)
            if x.dtype == np.uint32:
                values, indices = extra("value", samples(shape), first=True), x
            else:
                dims = x.shape if along else (x.shape[0],)
                indices = extra("indices", rng.integers(0, x.shape[params["axis"]], dims, dtype=np.uint32))
                values = x
            y = getattr(np, k)(values, indices, **params)
        else:
            raise ValueError(f"No fixture for {k}")
        node = op(name, k, *args, **params)
        if port:
            node["source_ports"] = [port if v == src else 0 for v in args]
        graph.append(node)
        return np.atleast_1d(y)

    if a in SOURCE:
        if a == "arange":
            x = np.arange(-1, 1, .25, dtype=np.float64)
            graph.append(op("p", a, dtype="F32", device="Device", start=-1, stop=1, step=.25))
        elif a == "scalar":
            x = np.array([.625], np.float64)
            graph.append(op("p", a, dtype="F32", value=.625))
        else:
            x = samples(shape).astype(np.float64)
            graph.append(op("p", a, dtype="F32", shape=list(shape), values=x.ravel().tolist()))
    else:
        dims = {"slice": (n+1, n), "pad": (n-1, n-1), "reshape": (n*n,),
                "concatenate": (n//2, n)}.get(a, (2, *shape) if a in REDUCE else shape)
        values = samples(dims)
        if a == EIGH:
            values = np.diag(np.array([2 + index, 1 + index], np.float32))
        if a == INVERSE:
            values = np.fft.rfft2(values.astype(np.float64)).astype(np.complex64)
        elif complex_edge and a != "astype":
            values = values.astype(np.complex64)
        elif a == "astype" and not complex_edge:
            values = (values + 1j * samples(dims)).astype(np.complex64)
        x = stage("p", a, "input", external("input", values))
    y = stage("c", b, "p", x, int(a == EIGH and b in MATRIX))
    if b != EIGH:
        refs["result" if b in VIEW else "c"] = y
    if b in VIEW:
        graph.append(op("result", "copy", "c"))
    for name in ("p", "c"):
        if name + "1" in refs:
            for port in (0, 1):
                graph.append(dict(op(name + str(port), "copy", name), source_ports=[port]))
    return graph, data, refs
