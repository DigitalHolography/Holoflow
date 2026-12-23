# Direct U8 input for temporal-first PCA

## Shared conversion

The Python example places one float32 conversion before the multi-reader queue. The compiler can keep the packet in bytes when every reader absorbs the conversion. The [queue examples](README.md#shared-conversions-and-linear-maps) compare 15 and 16 modes with fusion enabled and disabled. The historical control in this study adds an upload queue to reproduce the original two-queue schedule. That queue owns its output, so the shared cast must remain between the queues.

## Gram precision

The backend label `cuda-u8-gram` identifies the input format. The current
standalone Gram product uses a wide integer accumulator. The standalone
projection uses float32 fused multiply-adds. Downstream operations that
require source rounding normally retain float32 SGEMM with a private
conversion buffer. The Holovibes F32 PCA graph opts into direct rounding
on its two matrix products using `allow_u8_rounding`. This allows the
Gram result to feed the eigensolver without allocating a float32 sample
matrix. Check both the algorithm and the absence of `source_rounding`
and `scratch_bytes` before claiming the conversion was eliminated. The
study records the standalone algorithm in `resident.json` and the algorithms
of each streaming run in `measurements.jsonl`. Check the compiled DOT
annotation for the implementation on each branch.

The timings and image differences below describe the historical streaming
implementation with integer accumulation on the Gram path. A current PCA run
needs a fresh throughput comparison with its own rounding behavior.

## Historical decision

The integrated U8 kernels increased median HoloDoppler throughput by **6.20%**
on an RTX 3090. The comparison uses the fast PCA profile at 32 × 320 × 512
with ascending components [0, 16). The eigensolver and projected planes stay
in float32. Raw images changed by 2.65% relative L2.

In the RTX 3090 capture `260108_test_pca_12.sqlite`, the shared cast took
247.89 ms over 5,707 launches, or 8.05% of summed CUDA kernel time and 4.17%
of launches. The Gram product took 371.30 ms and projection took 269.88 ms.
The streams overlapped, with 3.081 s of kernel durations in 1.511 s. The exact
source revision of that capture is unknown. Use unprofiled throughput for the
decision.

## Computation

The baseline converts a 5 MiB U8 packet to 20 MiB of float32 once, before
the Gram and projection readers split. Both readers use the same conversion.
The candidate uploads directly into their shared U8 queue. Adjacent batch
queues would both own the connecting buffer. With four usable packets and
one spare slot per ring, the two original input queues reserve 25 + 100 MiB
and the single U8 queue reserves 25 MiB. This calculation excludes scratch,
downstream buffers and CUDA graph resources.

The uncentered Gram matrix is `X @ X.T` for a 32 × 163840 sensor matrix.
Each 512-pixel dot product is bounded by 33,292,800 and fits in a signed
32-bit accumulator. A saturated full dot product reaches 10,653,696,000,
which exceeds even unsigned 32-bit range. Sum the partials in 64 bits and
round once to float32 for the existing Jacobi solver. Projection converts
samples as it reads them and uses float32 coefficients and accumulation.

Rounding the Gram matrix once can rotate closely spaced weak eigenvectors.
Check the projection with a fixed basis separately from the downstream
image differences caused by recomputing the basis.

## Acceptance criteria

Require exact agreement with a wide integer Gram reference rounded once to
float32, and check projection against a float64 reference. Compare the first
72 raw sums and nine full 64-packet windows per averaged product. Report raw
image differences and require relative L2 differences of at most 1% for
both the averaged and flat-field corrected products. Require at least 5%
higher median output packets/s and wins in at least three of four paired
rounds before adopting the candidate.

## Results

The benchmark-only prototype (`20261215T113325Z`) gained 6.44% and won
four pairs. Cooperative fusion (`20261215T113651Z`) gained 6.31%. The table
uses the final build after adding a fallback guard for unsupported matmul
settings, run `v2/pca-u8/20261215T114028Z` on top of `78dfc340` with local
changes, CUDA 13.5, driver 621.47 and an RTX 3090. The archive records the
effective profile, source hashes and both
Release module hashes. The study used `260108_test.holo`, 0.386 m Fresnel
propagation, backward normalization, the atomic magnitude sum and periodic
flat-field correction. The original FP32 path kept cooperative fusion enabled.

| Measurement | Shared cast, median (range) | Direct U8, median (range) |
|---|---:|---:|
| Gram including conversion, µs | 84.62 (82.04–87.71) | 14.72 (14.23–15.79) |
| Projection, µs | 42.64 (41.95–43.68) | 25.72 (25.57–26.50) |
| Output packets/s | 3,934 (3,918–3,946) | 4,178 (4,169–4,181) |

Resident timings use seven interleaved round means with the same input buffer.
Only the baseline Gram timing includes the shared conversion. The streaming
comparison includes the queue change, both downloads and automatic U8 scaling.
It loops 128 CPU-cached packets with a 0.5 s warm-up and a 1 s unprofiled
window in each run, alternating order across four pairs. Compilation and CUDA
preparation precede warm-up. Direct U8 won all four pairs. All direct runs
selected `cuda-u8-gram` and `cuda-u8-projection`. Both variants selected
`cufft2-atomic-sum` in every run.

| Float32 product | Images | Relative L2 | Maximum absolute difference |
|---|---:|---:|---:|
| Raw sum | 72 | 2.6478% | 1,535.54 |
| Sliding average | 9 | 0.4702% | 228.00 |
| Flat-field corrected | 9 | 0.4711% | 0.02493 |

These are whole-stack differences against the original implementation on
one recording. Finite runs use two-packet intermediate queues, steady runs
use four. Each implementation's automatic U8 output was within one level of
scaling its own float32 images. The two implementations produce different
raw images. The direct Gram matched the integer oracle on zero, saturated,
constant, random, correlated and recorded inputs. Projection also passed
with the coefficient slice starting at column seven.

## Reproduce

Use the HoloDoppler Python environment and a Release build with
`ENABLE_BENCHMARKS` and `ENABLE_PYTHON` enabled. Point a copy of the
fast PCA profile at a recording containing at least 128 complete packets.
Use temporal-first PCA, cooperative fusion, a 64-packet sliding mean,
`[pca_sum, pca_sum_ff]` and automatic U8 scaling. From the repository root run

```powershell
cmake --build --preset build-Release --target holoflow_python _fusion_gpu
example/HoloDoppler/.venv/Scripts/python.exe bench/fusion/pca_u8.py --profile recording.yaml
```

The [driver](pca_u8.py) temporarily disables direct U8 input for the baseline
and keeps other cooperative passes enabled. It writes results under
`%LOCALAPPDATA%/Holoflow/studies/v2/pca-u8`. A missing backend, failed
numerical check or competing CI worker invalidates the run.
