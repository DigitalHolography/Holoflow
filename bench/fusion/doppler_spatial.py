# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Image, histogram and Shack–Hartmann reduction schedules."""

import numpy as np


def histogram(k, x):
    frames, h, w = x.shape
    n = h * w
    levels = 65536
    quant = "(unsigned)floorf(fminf(1,fmaxf(0,x[tid]))*65535.f+.5f)"
    data = x
    if not k.fused:
        data = k.one({"x": x}, x.shape, "unsigned", f"o0[tid]={quant};")
    hist = k.one({}, [frames, levels], "unsigned", "o0[tid]=0;")
    key = quant if k.fused else "x[tid]"
    source = k.source(
        {"x": data}, ["unsigned"], frames * n, f"atomicAdd(o0+(tid/{n})*65536+{key},1u);"
    )
    k.program.map_into(source, [data], [hist], frames * n)
    # Each tile covers 256 adjacent intensity levels.
    tiles = k.one(
        {"hist": hist},
        [frames, 256],
        "unsigned",
        "unsigned s=0; for(int j=0;j<256;++j)s+=hist[256*tid+j]; o0[tid]=s;",
    )
    scan = """__shared__ unsigned s[256]; int lane=threadIdx.x;
        s[lane]=x[tid]; __syncthreads();
        for(int d=1;d<256;d*=2){
            unsigned prev=lane>=d?s[lane-d]:0;
            __syncthreads(); s[lane]+=prev; __syncthreads();
        }"""
    tile_ends = k.one({"x": tiles}, [frames, 256], "unsigned", scan + "o0[tid]=s[lane];")
    if k.fused:
        args = {"hist": hist, "ends": tile_ends}
        search = """int tile=0;while(tile<255 && ends[256*tid+tile]<target)++tile;
            unsigned sum=tile?ends[256*tid+tile-1]:0; int bin=tile*256;
            while(bin<65535 && (sum+=hist[tid*65536+bin])<target)++bin;"""
    else:
        cdf = k.one(
            {"x": hist, "ends": tile_ends},
            [frames, levels],
            "unsigned",
            scan + "int tile=(tid/256)%256; o0[tid]=s[lane]+(tile?ends[tid/256-1]:0);",
        )
        args = {"cdf": cdf}
        search = """int lo=0, hi=65535; while(lo<hi){int mid=(lo+hi)/2;
            if(cdf[tid*65536+mid]<target)lo=mid+1;else hi=mid;} int bin=lo;"""
    bounds = k.emit(
        args,
        [frames],
        ["unsigned", "unsigned"],
        f"""
        for(int side=0;side<2;++side){{unsigned target=side?{(7 * n + 7) // 8}:{n // 2 + 1};
            {search} if(side)o1[tid]=bin;else o0[tid]=bin;}}""",
    )
    return [
        k.one(
            {"x": x, "low": bounds[0], "high": bounds[1]},
            x.shape,
            "float",
            f"""
        double lo=low[tid/{n}]/65535.,hi=high[tid/{n}]/65535.;
        double value=hi>lo?(x[tid]-lo)/(hi-lo):x[tid];
        o0[tid]=fmin(1.,fmax(0.,value));""",
        )
    ]


def directional(k, v, x):
    t, h, w = x.shape
    n = h * w
    shape = [h, w]
    pos, neg = k.sums(
        {"x": x},
        shape,
        t,
        ["j>=1 && j<8 ? a : 0", f"j>={t - 8} && j<{t - 1} ? a : 0"],
        f"double a=x[j*{n}+i];",
        direct=(0, 1),
    )
    bg = k.one({"p": pos, "q": neg}, shape, "double", "o0[tid]=p[tid]+q[tid];")
    if v == "gaussian":
        weight = np.exp(-0.5 * np.arange(-2, 3) ** 2)
        weights = k.constant(weight / weight.sum())
        for address in (
            f"min({h - 1},max(0,tid/{w}+d))*{w}+tid%{w}",
            f"(tid/{w})*{w}+min({w - 1},max(0,tid%{w}+d))",
        ):
            bg = k.one(
                {"x": bg, "w": weights},
                shape,
                "double",
                f"double s=0;for(int d=-2;d<=2;++d)s+=w[d+2]*x[{address}];o0[tid]=s;",
            )
    args = {"p": pos, "q": neg, "b": bg}
    components = ["p[at]", "q[at]", "b[at]>0?p[at]/b[at]:0", "b[at]>0?q[at]/b[at]:0"]
    if not k.fused:
        for key, channel in (("u", pos), ("v", neg)):
            args[key] = k.one(
                {"x": channel, "b": bg}, shape, "double", "o0[tid]=b[tid]>0?x[tid]/b[tid]:0;"
            )
        components[2:] = ["u[at]", "v[at]"]
    # Bound the serial part of each spatial sum; each tile emits four partials.
    tiles = (n + 255) // 256
    parts = k.sums(
        args,
        [tiles],
        256,
        [f"at<{n}?({term}):0" for term in components],
        "int at=i*256+j;",
        direct=range(4),
    )
    totals = k.emit(
        dict(zip(("a", "b", "c", "d"), parts, strict=True)),
        [1],
        ["double"] * 4,
        " ".join(
            f"double s{j}=0;for(int i=0;i<{tiles};++i)s{j}+={key}[i];o{j}[0]=s{j};"
            for j, key in enumerate("abcd")
        ),
    )
    return k.emit(
        dict(**args, sp=totals[0], sq=totals[1], fp=totals[2], fq=totals[3]),
        shape,
        ["float"] * 2,
        (
            "double flat_p=b[tid]>0?p[tid]/b[tid]:0, flat_q=b[tid]>0?q[tid]/b[tid]:0;"
            if k.fused
            else "double flat_p=u[tid], flat_q=v[tid];"
        )
        + "o0[tid]=flat_p*sp[0]/(fp[0]>0?fp[0]:1);o1[tid]=flat_q*sq[0]/(fq[0]>0?fq[0]:1);",
    )


def masked_block(k, x, mask, inline_divide):
    planes, h, w = x.shape
    pixels = h * w
    # map_into launches 256 threads per block independently of the output shape.
    # Allocate the resident output before capture; every replay overwrites it.
    shape = x.shape if inline_divide else [planes]
    kind, storage, itemsize = ("float", "F32", 4) if inline_divide else ("double", "CF32", 8)
    output = k.gpu.upload(list(shape), storage, bytes(int(np.prod(shape)) * itemsize))
    k.types[output] = kind
    args = {"x": x, "mask": mask}
    finish = (
        f"""__shared__ double mean;
        if (lane == 0) mean = sums[0] / counts[0];
        __syncthreads();
        for (int j = lane; j < {pixels}; j += blockDim.x)
            o0[start + j] = x[start + j] / mean;"""
        if inline_divide
        else "if (lane == 0) o0[blockIdx.x] = sums[0] / counts[0];"
    )
    body = f"""
        const int lane = threadIdx.x, start = blockIdx.x * {pixels};
        __shared__ double sums[256];
        __shared__ int counts[256];
        double sum = 0;
        int count = 0;
        for (int j = lane; j < {pixels}; j += blockDim.x) {{
            const float value = x[start + j];
            if (mask[j] && !isnan(value)) {{ sum += value; ++count; }}
        }}
        sums[lane] = sum;
        counts[lane] = count;
        __syncthreads();
        for (int offset = blockDim.x / 2; offset; offset /= 2) {{
            if (lane < offset) {{
                sums[lane] += sums[lane + offset];
                counts[lane] += counts[lane + offset];
            }}
            __syncthreads();
        }}
        {finish}
    """
    threads = planes * 256
    k.program.map_into(
        k.source(args, [kind], threads, body), list(args.values()), [output], threads
    )
    return output


def masked(k, x, backend):
    frames, h, w = x.shape
    n = h * w
    yy, xx = np.ogrid[:h, :w]
    mask = k.constant(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2 <= 1.0)
    args = {"x": x, "mask": mask}
    if backend == "doppler-block-normalize":
        return [masked_block(k, x, mask, inline_divide=True)]
    if backend == "doppler-block-mean":
        means = masked_block(k, x, mask, inline_divide=False)
        return [k.one({"x": x, "m": means}, x.shape, "float", f"o0[tid]=x[tid]/m[tid/{n}];")]
    if k.fused:
        value = "x[at]"
        cond = "mask[j] && !isnan(x[at])"
    else:
        masked = k.one(args, x.shape, "float", f'o0[tid]=mask[tid%{n}]?x[tid]:nanf("");')
        args = {"x": masked}
        value = "x[at]"
        cond = "!isnan(x[at])"
    means = k.one(
        args,
        [frames],
        "double",
        f"""
        int count=0; double sum=0; for(int j=0;j<{n};++j){{int at=tid*{n}+j;
            if({cond}){{sum+={value}; ++count;}}}} o0[tid]=sum/count;""",
    )
    return [k.one({"x": x, "m": means}, x.shape, "float", f"o0[tid]=x[tid]/m[tid/{n}];")]


def peak(k, x):
    frames, h, w = x.shape
    n = h * w
    find = f"""int peak=0; for(int j=1;j<{n};++j) if(row[j]>row[peak])peak=j;"""
    decl = f"const float *row=x+tid*{n};"
    args = {"x": x}
    if not k.fused:
        args["indices"] = k.one(args, [frames], "unsigned", decl + find + "o0[tid]=peak;")
        find = "int peak=indices[tid];"
    return k.emit(
        args,
        [frames],
        ["float"] * 2,
        decl
        + find
        + f"""
        int y=max(1,min({h - 2},peak/{w})), col=max(1,min({w - 2},peak%{w}));
        int at=y*{w}+col; float c=row[at];
        for(int axis=0;axis<2;++axis){{int step=axis?1:{w};
            float l=row[at-step],r=row[at+step]; float delta=.5f*(l-r)/(l-2*c+r+1e-12f);
            if(axis)o1[tid]=col+delta-{w // 2};else o0[tid]=y+delta-{h // 2};}}""",
    )


def weighted_rows(k, inputs):
    rows, cols = inputs["x"].shape
    diagonal, y, x = k.sums(
        inputs,
        [rows - 1],
        cols,
        ["w", "-w*sy[at]", "-w*sx[at]"],
        f"int at=(i+(i>={rows // 2}))*{cols}+j; double w=x[at];",
    )
    diagonal = k.one({"x": diagonal}, [rows - 1], "double", "o0[tid]=x[tid]+1e-12;")
    return [diagonal, y, x]
