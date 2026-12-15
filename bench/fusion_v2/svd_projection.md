# SVD projection for Doppler moments

The [HoloDoppler example](../../example/HoloDoppler/README.md#reject-clutter-with-svd) estimates a temporal basis from the complete packet. A selected projection combines the filter with the requested Fourier rows. The large matrix multiplication then produces only the frequencies consumed by Fresnel propagation.

## Results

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

Writing temporal centering as addition of the negated mean lets the compiler fuse negation and broadcast addition in one `cuda-map`. The mean reduction stays separate. With direct subtraction in `20261215T191339Z`, selected projection reached 1,674, 1,680 and 838 packets/s in table order. The validation files were identical across these two runs. The runs were separate, so the difference is indicative rather than a paired estimate of the centering cost.

For 32 frames the full sensor path produces a 20 MiB filtered float32 packet followed by a 40 MiB complex64 spectrum. The selected path computes seven independent complex frequencies using fourteen real rows (8.75 MiB) and restores the conjugates before propagation. Both paths propagate 14 planes (17.5 MiB). These are logical array sizes. Buffer reuse and queue capacities affect peak device memory.

The compiler logs show `cufft2-load-store-callbacks` for the Fresnel chirp and power calculation, followed by `cuda-weighted-sums` for the three moments on both sensor paths. The selected path removes the full temporal FFT. The next comparisons worth measuring are

- Combine integer conversion and temporal centering with the Gram and projection inputs. The existing U8 projection specializes in 16 rows and expects an uncentered input. A 14-row extension alone would leave the centering cost.
- Pack the real and imaginary projection rows and restore negative frequencies when loading the Fresnel FFT. This could eliminate intermediate copies. Each sign still needs its own spatial transform.
- Compare fused rank selection and Nyquist scoring with the existing graph on longer packets. Their matrices are small relative to the pixel data, so measure their share before developing a kernel.
