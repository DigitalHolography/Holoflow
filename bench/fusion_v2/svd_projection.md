# SVD projection for Doppler moments

The [HoloDoppler example](../../example/HoloDoppler/README.md#reject-clutter-with-svd) estimates a temporal basis from the complete packet. A selected projection combines the filter with the requested Fourier rows. The large matrix multiplication then produces only the frequencies consumed by Fresnel propagation.

## Current comparison

The sensor and automatic variants trace one projection, FFT and frequency selection. The study checks that enabling algebraic simplification introduces `Fourier rows` in the compiled graph. The sensor control disables algebraic simplification and keeps cooperative fusion enabled. [The explicit projection](svd_control.py) reproduces the former Python shortcut as a separate control. The spatial-first variant supplies a fourth comparison. Pass `--validate-only` to check all four schedules without timing.

Validation run `20261217T112940Z` used Release bindings on the working tree based on `f91ef44a`, an RTX 3090 and driver 621.47. All 16 schedule and workload combinations passed the pixel limits below. Each used 72 packets of `260108_test.holo`. The table gives the largest relative L2 error among the automatic plan's outputs for each comparison. The [linear examples](README.md#shared-conversions-and-linear-maps) exercise the same compiler rule without an eigensolver.

| Centered workload | First packet vs double precision | All products vs sensor FFT |
|---|---:|---:|
| 32 frames, reject 4 | 7.91e−6 | 4.41e−7 |
| 32 frames, reject 50% energy | 1.02e−5 | 4.89e−7 |
| 64 frames, reject 4 | 7.85e−6 | 3.98e−7 |
| 64 frames, reject 50% energy | 7.89e−6 | 4.62e−7 |

## Historical results

Run `20261215T191602Z` used an RTX 3090, driver 621.47 and the local Release bindings on the working tree based on `e3c3f0f9`. All nine schedule and workload combinations passed the numerical checks. Values are median end-to-end packets/s with the observed minimum and maximum in parentheses.

| Centered workload | Spatial first | Sensor full FFT | Selected projection | Gain over sensor full FFT |
|---|---:|---:|---:|---:|
| 32 frames, reject 4 | 831 (829–837) | 1,020 (1,015–1,023) | 1,860 (1,857–1,868) | +82.4% |
| 32 frames, reject 50% energy | 944 (941–946) | 1,063 (1,021–1,065) | 1,856 (1,838–1,868) | +74.7% |
| 64 frames, reject 4 | 423 (422–425) | 484 (481–487) | 925 (922–928) | +91.1% |

Selected projection won all seven rounds in each comparison. The sensor full FFT was the faster baseline in all three. Median graph compilation for selected projection was about 149 ms for 32 frames and 214 ms for 64. These timings apply to the stated recording, hardware and band. The benchmark forces each schedule. A separate trace test checks automatic selection and fallback.

## Reproduce

Use the Release Python bindings and the example environment. From the repository root run

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
.\example\HoloDoppler\.venv\Scripts\python.exe bench/fusion_v2/svd_projection.py 'C:\path\to\260108_test.holo'
```

The [study](svd_projection.py) stores the profiles, source hashes, validation errors, compiler logs and paired timings under `%LOCALAPPDATA%\Holoflow\studies\v2\svd-projection`. It uses the first 72 packets of a 320 × 512 U8 recording, the 37 kHz sampling rate and the 8–16 kHz band. Both transforms use backward normalization. Temporal mean removal is on. Spatial mean removal, output phase and Nyquist rejection are off.

For each schedule the first packet's three moments are checked against an independent double-precision spatial-first calculation. The full sensor FFT supplies the comparison for all 72 raw maps per moment, nine 64-packet sliding means per moment and nine corrected intensity images. Each pixel must satisfy `|error| ≤ 2e−4 |reference| + 1e−5 max|reference|` with the maximum taken over its image. A failing schedule receives no timing.

The unprofiled measurements loop over CPU-cached input, including upload, both float32 downloads and discard sinks. Each of seven alternating rounds uses a 0.25 s warm-up and a 0.5 s measurement. Throughput counts raw output packets. Graph compilation and preparation are outside the interval. The adoption threshold is at least 5% higher median throughput and six paired wins against the fastest validated alternative.

## Numerical checks

The recording contains duplicate camera data. The first 72 packets have 36 distinct contents at 32 frames and 72 at 64 frames, checked by SHA-256. The [replay tests](../../example/HoloDoppler/tests/test_svd.py) also use synthetic packets with changing amplitudes and positions. They cover all six modes, including the uncentered signed filter, independently of these timings.

In the initial run `20261215T191118Z`, centering after propagation exceeded tolerance on some first-moment pixels. With four modes removed from 32 frames, 244 raw pixels and one averaged pixel differed from the sensor path beyond tolerance, and three first-packet pixels failed the double-precision reference. Subtracting the requested temporal mean before the spatial FFT reduced the raw first-moment relative L2 difference from 1.57 × 10⁻⁵ to 1.18 × 10⁻⁶ in run `20261215T191339Z`. The two orders then passed the original tolerances across all three workloads.

Centering is an explicit filter choice. A separate GPU diagnostic on 32-frame packets 0 and 2 compared the sensor projector with a double-precision calculation. With centering and four strongest modes removed, the Frobenius distance between the projectors was below 8 × 10⁻⁶. Without centering it was 0.014–0.017 for four strongest modes and 0.59–0.65 for four weakest modes. For the latter the gap at the cutoff was less than 8 × 10⁻⁸ of the largest eigenvalue. Small solver residuals alone cannot guarantee a stable rejected subspace. The signed filter preserves the requested uncentered semantics.

## Intermediate storage and fusion

The earlier implementation wrote `samples + mean * -1.0` to trigger a `cuda-map` for the last two operations. With plain subtraction in `20261215T191339Z`, selected projection reached 1,674, 1,680 and 838 packets/s in table order. The validation files were identical across those two separate runs.

### Paired centering comparison

Run `20261215T231638Z` compared five ways to center the same packets on the RTX 3090. The Python example now casts once and subtracts the mean directly. The compiler recognizes the shared cast and produces one kernel for the measured stacks. No YAML changes are needed.

| Centering schedule | Kernel launches | 32 frames, µs | 64 frames, µs |
|---|---:|---:|---:|
| Negate and add in a map | 3 | 117.4 | 232.1 |
| Generic subtraction | 3 | 166.7 | 349.5 |
| Shape-specialized subtraction | 3 | 114.9 | 226.2 |
| Cast separately inside the reduction and subtraction | 2 | 44.5 | 93.0 |
| Keep samples across the reduction and subtraction | 1 | **34.7** | **70.4** |

These are median GPU times for centering alone, using CUDA Graph replay with rotating device buffers. The early 64-frame rounds were unusually slow for all five schedules, with outliers up to 3.7 ms. The cause is unknown. A separate 64-frame repeat in `20261215T231948Z` gave medians of 232.4, 339.5, 229.6, 68.8 and 88.0 µs in table order. One kernel won seven of seven rounds, taking 68.37–70.59 µs compared with 87.67–91.44 µs for two kernels.

The first three schedules materialize both the cast and the mean. Generic subtraction computes broadcast indices from runtime strides. Both generated maps specialize those indices for the shape. A static `sm_86` inspection with `cuobjdump` found 40 registers and 42 variable division or remainder sites across the generic kernel's PTX. The site count covers the whole program and does not indicate how often each operation executes. Offline `ptxas` compilation of cached NVRTC PTX gave both maps 14 registers, 56 instructions, no dynamic divisions or remainders, and the same `FADD R9,-R4,R7` with no multiply. The one-kernel schedules used 48 and 90 registers respectively for 32 and 64 frames, with no stack or local memory reported.

With two kernels, each reads the original bytes and converts them to float32. Only the mean image crosses the kernel boundary. With one kernel, each thread reads a pixel across the packet once, keeps its samples, computes their mean, then writes the centered values. For `N` frames the estimated bytes per pixel across stages fall from `17N + 8` to `6N + 8` with two kernels and `5N` with one. These counts include each input once per stage and exclude cache effects.

The full selected-projection pipeline used the same validation, warm-up and measurement intervals described above. The table shows median packets/s over seven paired rounds with varied order.

| Workload | Negate and add | Generic subtraction | Specialized subtraction | Two kernels | One kernel | Gain over negate and add |
|---|---:|---:|---:|---:|---:|---:|
| 32 frames, reject 4 | 2,027 | 1,810 | 2,025 | 2,347 | **2,387** | +17.8% |
| 32 frames, reject 50% energy | 2,019 | 1,806 | 2,013 | 2,324 | **2,377** | +17.8% |
| 64 frames, reject 4 | 1,005 | 900 | 1,003 | 1,159 | **1,183** | +17.6% |

Specializing the subtraction alone brought throughput within 0.3% of negating and adding on all three workloads. One kernel reduced the median time for centering by about 70% compared with negating and adding. The full pipeline gained 1.7–2.3% over two kernels. One kernel beat both alternatives in all seven rounds of each workload. Median graph compilation times in table order were 149, 148 and 215 ms with one kernel, compared with 149, 153 and 223 ms for negating and adding. The largest absolute difference from negating and adding was zero across the raw maps, sliding averages and corrected intensity images for all five schedules.

The local archive at `%LOCALAPPDATA%\Holoflow\studies\v2\svd-projection\20261215T231638Z` contains `harness.py`, the device and pipeline results, and two ways to reconstruct the trial. Starting from `b6829f24`, restore the missing final newline in a copy of `local.diff` by appending one LF byte before using `git apply`. Starting from the working tree with its pre-existing signed-stride changes, apply `center-review.patch` as supplied. Rebuild the Release Python bindings and benchmark module, copy the archived `center-review.patch` to `build/`, and run the archived `harness.py` from the repository root with the recording path. The schedule override was specific to this experiment. The [NumPy compiler](../../src/numpy/README.md#cooperative-planning) selects the production path automatically.

### Projection storage

For 32 frames the full sensor path produces a 20 MiB filtered float32 packet followed by a 40 MiB complex64 spectrum. The selected path computes seven independent complex frequencies using fourteen real rows (8.75 MiB) and restores the conjugates before propagation. Both paths propagate 14 planes (17.5 MiB). These are logical array sizes. Buffer reuse and queue capacities affect peak device memory.

The compiler logs show `cufft2-load-store-callbacks` for the Fresnel chirp and power calculation, followed by `cuda-weighted-sums` for the three moments on both sensor paths. The selected path removes the full temporal FFT. The next comparisons worth measuring are

- Consume centered samples directly in the Gram and projection kernels. The existing U8 projection specializes in 16 rows and expects an uncentered input. A 14-row extension alone would leave the centered packet in memory.
- Pack the real and imaginary projection rows and restore negative frequencies when loading the Fresnel FFT. This could eliminate intermediate copies. Each sign still needs its own spatial transform.
- Compare fused rank selection and Nyquist scoring with the existing graph on longer packets. Their matrices are small relative to the pixel data, so measure their share before developing a kernel.
