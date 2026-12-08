# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Resident CUDA schedules for the upstream HoloDoppler study."""

import json
from math import prod

import numpy as np

# The study runner's tensor allocator has no F64 enum. CF32 provides aligned
# eight-byte slots; kernels and decoding use double for these buffers.
STORAGE = {
    "double": "CF32",
    "float2": "CF32",
    "float": "F32",
    "unsigned": "U32",
    "unsigned char": "U8",
}


class Kernels:
    def __init__(self, gpu, program, inputs, fused):
        self.gpu = gpu
        self.program = program
        self.types = {b: "float2" if b.dtype == "CF32" else "float" for b in inputs.values()}
        self.fused = fused

    def constant(self, values):
        data = np.ascontiguousarray(values, dtype="f8")
        buf = self.gpu.upload(list(data.shape), "CF32", data.tobytes())
        self.types[buf] = "double"
        return buf

    def source(self, args, types, count, body):
        ports = [f"const {self.types[b]} *{name}" for name, b in args.items()]
        ports.extend(f"{kind} *o{j}" for j, kind in enumerate(types))
        return f'extern "C" __global__ void map_kernel({", ".join(ports)}) {{\n' + (
            f"int tid=blockIdx.x*blockDim.x+threadIdx.x; if(tid>={count}) return;\n{body}\n}}"
        )

    def emit(self, args, shape, types, body):
        bufs = self.program.map_outputs(
            self.source(args, types, prod(shape), body),
            list(args.values()),
            list(shape),
            [STORAGE[k] for k in types],
        )
        self.types.update(zip(bufs, types, strict=True))
        return bufs

    def one(self, args, shape, kind, body):
        return self.emit(args, shape, [kind], body)[0]

    def sums(self, args, shape, extent, terms, setup, direct=()):
        """Separate term volumes and reductions, or accumulate all terms in one loop."""
        size = prod(shape)
        if self.fused:
            init = " ".join(f"double s{k}=0;" for k in range(len(terms)))
            add = " ".join(f"s{k}+=({expr});" for k, expr in enumerate(terms))
            store = " ".join(f"o{k}[i]=s{k};" for k in range(len(terms)))
            body = f"int i=tid; {init} for(int j=0;j<{extent};++j){{ {setup} {add} }} {store}"
            return self.emit(args, shape, ["double"] * len(terms), body)
        result = []
        for index, expr in enumerate(terms):
            if index in direct:
                body = f"int i=tid; double s=0; for(int j=0;j<{extent};++j){{ {setup} s+=({expr}); }} o0[i]=s;"
                result.append(self.one(args, shape, "double", body))
                continue
            volume = self.one(
                args,
                [extent, *shape],
                "double",
                f"int j=tid/{size}, i=tid%{size}; {setup} o0[tid]={expr};",
            )
            result.append(
                self.one(
                    {"v": volume},
                    shape,
                    "double",
                    f"double s=0; for(int j=0;j<{extent};++j) s+=v[j*{size}+tid]; o0[tid]=s;",
                )
            )
        return result


def spectral(k, p, v, x):
    t, *shape = x.shape
    n = prod(shape)
    freq = np.rint(np.fft.fftfreq(t) * t).astype(int)
    setup = f"int idx=j*{n}+i; double a=x[idx];"
    if p == "negentropy":
        mask = k.constant((abs(freq) >= 2) & (abs(freq) <= 8))
        return k.sums(
            {"x": x, "w": mask},
            shape,
            t,
            ["mag*log(mag>0 ? mag : 1.)"],
            f"float2 z=x[j*{n}+i]; double mag=w[j]*hypotf(z.x,z.y);",
        )
    if p == "joint-moments":
        w = k.constant(np.where((abs(freq) > 1) & (abs(freq) < 10), 1.0, 0.0))
        f = k.constant(100.0 * freq)
        return k.sums(
            {"x": x, "w": w, "f": f}, shape, t, ["a*w[j]", "a*w[j]*f[j]", "a*w[j]*f[j]*f[j]"], setup
        )
    if p == "gaussian-width":
        angles = -2 * np.pi * freq / t
        weights = k.constant(
            np.stack((np.cos(angles), np.sin(angles), np.cos(2 * angles), np.sin(2 * angles)))
        )
        sums = k.sums(
            {"x": x, "w": weights},
            shape,
            t,
            ["fabs(a)"] + [f"fabs(a)*w[{j * t}+j]" for j in range(4)],
            setup,
            direct=(0,),
        )
        return [
            k.one(
                dict(zip(("power", "r", "s", "u", "v"), sums, strict=True)),
                shape,
                "double",
                f"""double first=hypot(r[tid],s[tid]), second=hypot(u[tid],v[tid]);
            double total=power[tid], tol=100*2.220446049250313e-16*total;
            bool valid=isfinite(total)&&total>0&&isfinite(first)&&isfinite(second)&&first>second&&second>tol;
            o0[tid]=valid ? {2 * np.sqrt(2 * np.log(2)) * 100 * t / (np.pi * np.sqrt(6)):.17g}*
                sqrt(log(first)-log(second)) : 0;""",
            )
        ]
    if p == "band-ratio":
        masks = [
            (abs(freq) > 1) & (abs(freq) < 5),
            (abs(freq) > 6) & (abs(freq) < (7 if v == "empty-band" else 12)),
        ]
        first, last = k.sums(
            {"x": x, "w": k.constant(np.stack(masks))},
            shape,
            t,
            ["w[j]?a:0", f"w[{t}+j]?a:0"],
            setup,
            direct=(0, 1),
        )

        def mean(name, mask):
            return f"{name}[tid]/{int(mask.sum())}.0" if mask.any() else 'nan("")'

        return k.emit(
            {"a": first, "b": last},
            shape,
            ["float"] * 3,
            f"float u={mean('a', masks[0])}, v={mean('b', masks[1])}; float r=v/u;"
            "o0[tid]=u; o1[tid]=v; o2[tid]=isfinite(r)?r:0;",
        )
    if p == "nyquist-score":
        weights = k.constant(np.exp(-0.5 * ((0.5 - abs(np.fft.fftfreq(t))) * t) ** 2))
        num, den = k.sums({"x": x, "w": weights}, shape, t, ["a*w[j]", "a"], setup, direct=(1,))
        return k.emit(
            {"a": num, "b": den},
            shape,
            ["double", "unsigned char"],
            "double s=a[tid]/b[tid]; o0[tid]=s; o1[tid]=(tid<2 || s>=.25);",
        )
    raise ValueError(p)


def cumulative(k, x):
    t, *shape = x.shape
    n = prod(shape)
    bins = t // 2 + 1
    # Invalid samples propagate through the fold; negative and nonfinite input
    # are invalid even if their opposite-frequency partners would cancel them.
    fold = f"""double a=x[j*{n}+i], b=(j && 2*j!={t}) ? x[({t}-j)*{n}+i] : 0;
             double val=(a>=0 && b>=0 && isfinite(a) && isfinite(b)) ? a+b : nan("");"""
    if k.fused:
        return [
            k.one(
                {"x": x},
                shape,
                "double",
                f"""
            int i=tid; double total=0;
            for(int j=0;j<{bins};++j){{ {fold} total+=val; }}
            double out=0, prefix=0;
            if(total>0 && isfinite(total)) for(int j=0;j<{bins};++j){{
                {fold} prefix+=val; if(prefix>=.75*total){{out=100.*j;break;}}
            }} o0[i]=out;""",
            )
        ]
    full = [bins, *shape]
    folded = k.one({"x": x}, full, "double", f"int i=tid%{n},j=tid/{n}; {fold} o0[tid]=val;")
    # One lane per pixel writes its complete prefix sequence.
    prefix = k.one(
        {"x": folded},
        full,
        "double",
        f"""
        if(tid<{n}){{double s=0; for(int j=0;j<{bins};++j){{int at=j*{n}+tid; s+=x[at]; o0[at]=s;}}}}""",
    )
    return [
        k.one(
            {"x": prefix},
            shape,
            "double",
            f"""
        double total=x[{(bins - 1) * n}+tid], out=0;
        if(isfinite(total)&&total>0) for(int j=0;j<{bins};++j)
            if(x[j*{n}+tid]>=.75*total){{out=100.*j;break;}} o0[tid]=out;""",
        )
    ]


def welch(k, v, x):
    t, h, w = x.shape
    win, stride = 16, 8
    segments = 1 + (t - win) // stride
    taper = np.hanning(win + 1)[:-1] if v == "hann" else np.ones(win)
    n = h * w
    packed = k.one(
        {"x": x, "w": k.constant(taper)},
        [win, segments * n],
        "float2",
        f"""
        int j=tid/{segments * n}, s=(tid/{n})%{segments};
        float2 a=x[(s*{stride}+j)*{n}+tid%{n}]; float z=w[j];
        o0[tid]=make_float2(a.x*z,a.y*z);""",
    )
    fft = k.program.task(
        "FFT", json.dumps({"axis": 0, "inverse": False, "norm": "ortho"}), [packed]
    )
    k.types[fft] = "float2"
    power = "(z.x*z.x+z.y*z.y)"
    if not k.fused:
        fft = k.one({"x": fft}, [win, segments * n], "float", f"float2 z=x[tid]; o0[tid]={power};")
    term = f"float2 z=x[at]; total+={power};" if k.fused else "total+=x[at];"
    return [
        k.one(
            {"x": fft},
            [win, h, w],
            "float",
            f"""
        float total=0; for(int s=0;s<{segments};++s){{
            int at=(tid/{n}*{segments}+s)*{n}+tid%{n}; {term}
        }} o0[tid]=total/{segments * np.mean(taper**2):.17g};""",
        )
    ]


def pca_rank(k, v, x):
    t, n = x.shape
    shape = [n]
    if k.fused:
        args = {"x": x}
        prologue = f"double total=0; for(int j=0;j<{t};++j) total+=fmax(0.,(double)x[j*{n}+tid]);"
        term = f"fmax(0.,(double)x[j*{n}+tid])/total"
    else:
        pos = k.one({"x": x}, x.shape, "double", "o0[tid]=fmax(0.,(double)x[tid]);")
        total = k.one(
            {"x": pos},
            shape,
            "double",
            f"double a=0;for(int j=0;j<{t};++j)a+=x[j*{n}+tid];o0[tid]=a;",
        )
        prob = k.one(
            {"x": pos, "s": total}, x.shape, "double", f"o0[tid]=s[tid%{n}]>0?x[tid]/s[tid%{n}]:0;"
        )
        args = {"x": prob, "s": total}
        prologue = "double total=s[tid];"
        term = f"x[j*{n}+tid]"
    update, finish = {
        "effective": ("if(p>0) a-=p*log(p);", "ceil(exp(a))"),
        "participation": ("a+=p*p;", "ceil(1./a)"),
        "fraction": (f"a+=p; if(a>=.8-{np.finfo('f8').eps * t:.17g}){{rank=j+1;break;}}", "rank"),
    }[v]
    return [
        k.one(
            args,
            shape,
            "unsigned",
            f"""
        {prologue} if(total<=0){{o0[tid]=0;return;}}
        double a=0; int rank={t}; for(int j=0;j<{t};++j){{double p={term}; {update}}}
        o0[tid]=(unsigned)fmin((double){t},(double)({finish}));""",
        )
    ]


def execute(gpu, program, desc, inputs, backend):
    from doppler_spatial import directional, histogram, masked, peak, weighted_rows

    block_mean = backend in ("doppler-block-mean", "doppler-block-normalize")
    if backend not in ("primitive", "doppler-fused") and not (
        desc["doppler"] == "masked-mean" and block_mean
    ):
        raise ValueError(backend)
    k = Kernels(gpu, program, inputs, backend == "doppler-fused")
    for name, buf in inputs.items():
        if desc["inputs"][name]["dtype"] == "F64":
            k.types[buf] = "double"
    p, v, x = desc["doppler"], desc["variant"], inputs["x"]
    if p == "cumulative-frequency":
        out = cumulative(k, x)
    elif p == "welch-average":
        out = welch(k, v, x)
    elif p == "pca-rank":
        out = pca_rank(k, v, x)
    elif p == "directional-flatfield":
        out = directional(k, v, x)
    elif p == "weighted-rows":
        out = weighted_rows(k, inputs)
    elif p == "masked-mean":
        out = masked(k, x, backend)
    elif p in ("histogram-stretch", "peak-refinement"):
        out = {"histogram-stretch": histogram, "peak-refinement": peak}[p](k, x)
    else:
        out = spectral(k, p, v, x)
    return dict(zip(desc["outputs"], out, strict=True))
