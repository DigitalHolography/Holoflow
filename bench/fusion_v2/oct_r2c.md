# Real-input OCT benchmark

Run the Release `_fusion_gpu` target with the HoloDoppler Python environment.
The benchmark uses a fixed copy of the numerical settings from the
[OCT profile](../../example/HoloDoppler/configs/profiles/oct.yaml).
Local edits to the profile do not change this study.

```powershell
cmake -P bench/fusion_v2/build_native.cmake
.\.venv\Scripts\python.exe -u bench/fusion_v2/oct_r2c.py "D:\OCT_20201023_155140_8b.holo"
```

Use `--binary-dir` to select another Release build, `--archive` to change the
study root or `--check` to run the same validation without collecting timings.
The runner prints the local directory under `v2/oct-r2c`. Keep the manifest,
per-scope JSON and summary together. A missing summary indicates an incomplete
run. The script holds the benchmark lock and rejects overlap with the CI worker.

Pass `--compare-hermitian` to include the automatic compiler schedule
(`auto`) in the raw-to-magnitude validation and the complete three-view
comparison. The compiler must report `cufft-hermitian-inverse`. The control A
keeps the previous cooperative optimizations with Hermitian lowering disabled.

## RTX 5090 compiler comparison

Run `20261216T132252Z` used the compiler patch on `52ef0a1a`. With two rotating
GPU-resident inputs, `cufft-hermitian-inverse` took **4.488 ms per volume**
through the three packed views (222.8 volumes/s, seven round means spanning
4.485–4.553 ms). It saved **30.66%** versus A (6.472 ms) and 24.29% versus
B (5.927 ms), winning every round against both. The 0.30% difference from
the hand-paired C (4.501 ms) fell below the 5% threshold.

All 26 windows passed the view comparison. The compiler reflects both
spatial frequency coordinates and conjugates the source before applying
the transfer, which also supports asymmetric filters. This run measured
the even OCT transfer and excluded host transfers, display and file I/O.

Unprofiled HoloDoppler playback in `v2/hermitian/20261216T130544Z` looped
26 CPU-cached windows and downloaded all three float32 views to the host,
with contrast and HDF5 disabled. Median throughput rose from **151.45 to
213.91 volumes/s** (+41.24%). Each build ran separately with one second
of warmup followed by three consecutive two-second measurements.

## Original RTX 5090 benchmark

Run `20261216T123535Z` used the benchmark patch on `d932734c`, CUDA 13.5,
cuFFT 12.5 and driver 621.47. The rotating measurement includes resident
uint8 input through all three packed views. Each of seven rounds averaged
eight replays per candidate.

| Candidate | Median ms | Range of round means, ms | Volumes/s | Same-buffer median ms |
|---|---:|---:|---:|---:|
| A · fused compiler | 6.471 | 6.467–6.589 | 154.5 | 6.484 |
| B · R2C | 5.924 | 5.918–6.086 | 168.8 | 5.920 |
| C · R2C with paired propagation | 4.500 | 4.498–4.633 | 222.2 | 4.505 |

B saved 8.45% of A's time. C saved 30.46% versus A (1.438× throughput)
and 24.04% versus B. All three comparisons won seven of seven rounds
in both modes. The rotating temporal median fell from 1.116 to 0.553 ms
with R2C. Spatial medians were 5.273, 5.261 and 3.841 ms for A, B and C.
Sharing the forward spatial transform provided the larger saving.

All checks passed. Across the 26 recorded windows, the worst cut difference
from A used 0.80% or less of the tolerance. The runner took 199 s including
references and validation. Complete graph preparation took 385, 440 and
343 ms respectively in this run, with no control for cold caches. Each graph
had 12 kernel nodes. Both custom plans reserved about 2,562 MiB of explicit
scratch and reported zero additional cuFFT workspace. Peak VRAM and the
compiler's internal allocations were unmeasured.

## What changes

Each packet contains 512 real 512 × 512 uint8 frames at 50 kHz.
The runner uses the v5 HOLO header and skips the JSON footer. The temporal FFT
is unscaled and in native bin order. All candidates use the same precomputed
complex64 transfer on the spatial FFT grid, with 12 µm pitch, 852 nm wavelength,
2 mm propagation and a hard annulus `40 <= radius < 362` in bins. Only the
inverse spatial FFT is normalized, by `1 / 512²`.

| Candidate | Temporal output planes | Forward spatial FFTs | Inverse spatial FFTs |
|---|---:|---:|---:|
| A · cooperative compiler baseline | 512 | 512 | 512 |
| B · R2C with conjugate expansion on forward load | 257 | 512 | 512 |
| C · R2C with paired propagation on inverse load | 257 | 257 | 512 |

A requires the compiler to report `cufft-sensor-load` and
`cufft2-load-store-callbacks` for the corresponding stages.
B and C load the resident sensor bytes through a cuFFT R2C callback.
Both preserve DC and Nyquist once each. Their callback bindings follow the
current graph slot. A nominal full-size scratch allocation covers cuFFT's
address requirements without staging an expanded spectrum.

For real measurements, the temporal planes obey `U[512-k] = conj(U[k])`.
With the even spatial transfer `H`, propagating the negative plane gives
the conjugate of propagating the positive plane with `conj(H)`. Thus C
can share `S = fft2(U[k])` and emit `abs(ifft2(S * H))` at k and
`abs(ifft2(S * conj(H)))` at 512-k. The runner checks transfer symmetry.
This shortcut relies on discarding phase and would need reconsideration
for an asymmetric spatial filter or complex-valued output.

Every complete graph materializes the float32 magnitude volume, then uses
the same compiled slab, mean and packing operations. The slabs use Python
half-open intervals. XY averages z[66:83], XZ averages y[155:172], and YZ
averages x[208:225] and transposes to (y, z). The two side slabs and the
transposed result are copied into contiguous arrays. The resident output
is three 512 × 512 float32 images in that order.

## Checks and timing

Two distinct recording windows and a seeded random packet use full-spectrum
NumPy FFTs in double precision. Additional short-period patterns exercise
DC, Nyquist, both signs of a travelling wave and zero input. The runner checks
every retained temporal bin and every magnitude plane, including exact zero
planes. The per-pixel limit is `2e-4 * abs(reference) + 1e-5 * peak`, where
the peak is computed independently for each plane or view. B and C also
match A's three cuts for all 26 windows. Both ring slots must reproduce
their single-buffer outputs after capture and after replay.

The temporal measurement ends at the native complex spectrum. Spatial timing
starts with a resident spectrum and ends at the full magnitude volume.
The `volume` scope checks raw input through magnitude without timing it.
The `complete` measurement covers the entire resident packet through packed
views. File input, host transfers, display, percentile contrast and HDF5 output
are excluded. Report rotating inputs as the primary measurement and reuse of
one buffer separately. The common timer interleaves seven rounds of at least
20 ms after at least two seconds of warmup per scope. The JSON reports
round means, medians, equivalent throughput, time saved and paired wins.
Use a 5% median time reduction and at least six wins to identify a meaningful
gain. Compare C against both A and B to isolate the value of sharing.

The custom plans report their cuFFT workspace queries and explicit scratch
bytes separately. These figures exclude the compiler's internal allocations,
ring storage, graph resources and the volume passed to the cuts. They cannot
be used as peak device memory or DRAM traffic measurements.
