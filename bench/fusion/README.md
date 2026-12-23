# Fusion study

The [compiler playground](PLAYGROUND.md) checks graph coverage, replay
correctness and the effect of choosing an algebraic form after fusion.
It can resume a bounded run on the same inputs and binary.

Use [run.py](run.py) to [check one edit](#check-one-edit) or compare candidate schedules. The [fusion corpus](CORPUS.md) covers primitive graphs, cooperative hosts and the Min study. Both use the same `_fusion_gpu` module.

The first experiment takes a contiguous complex64 volume in `(z, y, x)` order and computes `np.abs(volume).mean(axis=0, keepdims=True)`, producing a float32 image of shape `(1, y, x)`. It crosses depths 8, 16, 32 and 64 with images of 24 × 32, 63 × 65 and 320 × 512 pixels. The twelve inputs include the 32 × 320 × 512 volume. The report and SQLite index retain the full input shape for both the current experiment and earlier batched runs. [Experiment definition](mean_abs.py)

The `square-abs` experiment uses the same twelve inputs and returns a float32 volume of the same shape. Its reference runs Holonp Abs followed by Square. The two local kernels compute magnitude followed by multiplication, or evaluate `real² + imag²` directly. The latter can round differently. The automatic candidate compiles the original two-node graph with cooperative lowering enabled. [Experiment definition](square_abs.py)

### Spectral expressions

The [spectral cases](numpy_spectral.py) compare three executions of each expression. The reference runs the individual primitives. The `volume-first` control compiles `volume * coefficient` and the `cooperative` candidate compiles `coefficient * volume`. Both require the expected backend and replay two input seeds against NumPy. The control uses the current compiler, so this measures sensitivity to operand order within one build.

| Experiment | Inputs and expected result |
|---|---|
| `numpy-moments-102` | Sum signed, unweighted and squared-frequency power in that output order. |
| `numpy-moments-10`, `numpy-moments-12` | Share a power read between two sums with or without an unweighted output. |
| `numpy-moments-1023` | Add a cubic weight to check the four-output limit. |
| `numpy-hermitian-product` | Pair opposite frequencies of a real temporal FFT before multiplying by the complex spatial lens and running FFT2. |

The moment cases use float32 power samples with integer values from 0 to 15 and signed bin weights for exact comparisons on the declared grid. The FFT case accepts the explicit Hermitian implementation when callbacks are unavailable. The emitted stages identify the selected path.

```powershell
.venv/Scripts/python bench/fusion/run.py check --experiment numpy-moments-12 --candidate cooperative --shape 14 320 512
.venv/Scripts/python bench/fusion/run.py check --experiment numpy-hermitian-product --candidate volume-first --shape 32 320 512 --compare --mode rotating
```

#### Replay measurements

On 2026-12-17 the Release build based on `f91ef44a` ran on an RTX 3090 with driver 621.47 and CUDA 13.5. Inputs were 14 × 320 × 512 for moments and 32 × 320 × 512 for propagation. Times in µs are medians of seven interleaved round means with the observed range in parentheses. The runs rotated resident buffers.

| Expression | Individual primitives | Volume first | Coefficient first |
|---|---:|---:|---:|
| Moments 102 | 149.93 (145.00–167.39) | 23.20 (22.83–24.73) | 23.63 (22.92–24.63) |
| Moments 10 | 79.78 (78.98–91.36) | 20.01 (19.95–20.88) | 20.03 (19.88–20.91) |
| Moments 12 | 126.93 (124.83–133.03) | 20.24 (19.97–20.40) | 20.25 (20.04–20.34) |
| Moments 1023 | 204.83 (203.16–209.16) | 27.20 (26.61–27.77) | 26.47 (26.21–27.58) |
| Hermitian product | 944.38 (904.45–992.43) | 276.79 (276.43–283.24) | 279.88 (274.95–312.40) |

Both orders selected `cuda-weighted-sums` for moments and `cufft-hermitian-load` for propagation. On seeds 17 and 18, moments matched NumPy exactly and the largest absolute propagation error for either compiled order was 1.03e−5. Both orders beat the individual primitives in every round. Neither order had a consistent advantage. These timings cover graph replay only and provide no comparison with earlier builds.

### Shared conversions and linear maps

The [finite examples](linear_examples.py) compile each Python trace twice, changing only one compiler setting. Six changing packets exercise queue wraparound. These checks use the Release bindings and HoloDoppler environment.

```powershell
example/HoloDoppler/.venv/Scripts/python.exe bench/fusion/linear_examples.py
```

| Expression | Compiler choice to verify |
|---|---|
| Share `frames.astype(float32)` between a Gram product and a 15-mode projection | Fuse both products when enabled, including the partial output tile. Keep one conversion when disabled. |
| Change only the projection to 16 modes | Verify the same choices with a full output tile. |
| Select FFT bins after a one-frame circular delay | Compose the Fourier rows with the delay matrix. |
| Select FFT bins after `X - B @ (A @ X)` | Compose two distinct rectangular maps and the residual. |
| Select FFT bins after `C @ (B @ (A @ X))` | Compose all three factors in order. |
| Double the delay matrix | Keep the FFT because the map can amplify its input. |
| Subtract a single row from the entire matrix by broadcasting | Keep the FFT because the product and packet have different shapes. |
| Subtract `(1 - 2**-23) * X` using a scaled identity | Keep the FFT to preserve a small residual. |
| Mix opposite frames with weights `0.5` and `0.5 - 2**-24` | Keep the FFT to preserve the small difference between weights. |
| Subtract a half-scaled copy with one weight increased by `2**-24` or two decreased by that amount | Keep the FFT even though the residual is large in the time domain. |
| Subtract a matrix product with just one nonzero entry of `2**-23` | Keep the FFT because the weights have no normalized row or column. |

The queue examples use 32 × 320 × 512 samples with integer values from 0 to 7, so every Gram entry is exact in float32. An identity basis makes the projected values directly observable. The FFT examples use centered 32 × 5 × 7 packets and request bins `[25, 0, 7, 16, 3]`. They compare complex output with a double-precision NumPy FFT, including DC, Nyquist and both signs of bin 7. These examples use no eigensolver. Cooperative fusion stays off during the FFT checks.

On 2026-12-17 the RTX 3090 passed four queue checks and twenty FFT checks. Both matrix outputs matched NumPy exactly. The largest absolute error for a composed FFT was 2.29e−5. The queue checks count standalone conversion tasks in the execution report because graph drawings also show stages absorbed by matrix products.

The cancellation example uses unscaled FFTs and two deviations of opposite sign from a background of 128. With deviations of ±64 at frames 4 and 20, subtracting nearly equal Fourier coefficients in float32 lost 29% of the signal at bin 7. A bound on the time-domain signal alone cannot prevent cancellation at individual frequencies. The [replay tests](../../example/HoloDoppler/tests/test_svd.py) run all ten FFT examples in both modes.

A separate check exposed a limit of the original float32 FFT. In the first `weak_residual` packet, changing the sign of the single perturbation to `-2**-24` gave zero at DC and Nyquist with both planner settings. The double-precision reference gives 3.81e−6 at both bins. This case failed the double-precision tolerance even with all rewrites disabled. It is excluded from the passing counts above. The positive perturbation and paired negative perturbations passed the original tolerance.

### Spatial Filter2D

Holovibes builds the [annular response](../../src/holovibes/src/pipeline/processing/filter2d.hh)
from NumPy arrays before the current and delayed CAO readers. On real PCA
planes it uses a packed RFFT2, multiplies by a real response, then calls
IRFFT2 with the original height and width. The inverse is unscaled for F32.
For F16 storage the graph widens to F32, normalizes the inverse by the
pixel count and rounds back to F16. SM120 retains the native half path.
Complex input keeps the historical `1+i` response and swaps four equal
quadrants, preserving any odd trailing row and column. Angular spectrum
continues to incorporate the filter in its own transfer function.

The generic `packed_pair` schedule accepts private forward and weighted
spectra when the forward transform is unscaled and the output has the
original image dimensions. A compact F32 weight of shape
`(height, width//2 + 1)` broadcasts across leading dimensions. The
`cufft-rfft2-irfft2-load` implementation binds the current weight pointer
on the execution stream before the inverse. If load callbacks are
disabled, unavailable or guarded by a downstream decision such as
Shack–Hartmann peak selection, `fft-rfft2-irfft2-separate` multiplies
the private spectrum in place. Both keep the potentially destructive
inverse off externally visible buffers. An exported spectrum or another
consumer keeps the corresponding primitive operations.

The `GraphBuilderTest.Filter2D*` checks cover CAO placement and compare
the expression with the full double-precision inverse DFT of the filter
response. `CompilerTest.test_packed_spatial_pair` checks lowering and
replay with rotating images and weights, odd widths, an offset view,
disabled callbacks, protected outputs and exported intermediates.

Run `python bench/fusion/pca_filter2d.py --width 512` from the repository
root after building `_fusion_gpu`. Repeat with `--width 1024`. Supply
`--holo path/to/recording.holo` for matching U8 data or omit it for seeded
random bytes. The defaults use B=4 windows of 32 frames, K=16 modes starting
at column 0 and two hard inner radii, 3 and 10 pixels. Use `--radius 3` for
one radius. The outer cutoff at 1024 pixels lies outside both spectra.

The [experiment](pca_filter2d.py) compares native Filter2D and the packed pair
with two [research kernels](pca_filter2d_kernels.cuh). For radius r, a basis
of 2r−1 real Fourier vectors per axis spans the rejected disk. The first
schedule reconstructs and subtracts the disk from each PCA plane. The second
extracts those frequencies from the U8 frames, applies the temporal projection
to their coefficients, and subtracts the reconstruction inside the full
projection. Neither schedule is deployed.

All four schedules time resident GPU data from Gram and Eigh through Fresnel
magnitude. Each checks both rotating slots against FP64 using the same verified
GPU eigenvectors. Seven interleaved timing rounds follow warmup. The reported
times exclude transfers, queueing, CAO, focus updates and display.

### Byte products and weighted FFT2

The [product-fft suite](PLAYGROUND.md) runs 11 development graphs per size
against FP64. The odd size exercises fallback. The 320 × 512 and 800 × 1024
images exercise the two supported FFT schedules on SM86. The compiler joins
a U8 matrix product with a weighted forward FFT2 only when intervening
reshapes are private, compact views. The weight may be any compact complex64
image. Both complex output and a final float32 magnitude are supported.
An exported product, explicit copy, disabled callback or protected precision
decision keeps separate operations. HoloDoppler opts into alternate FP32
rounding for the combined projection and its blurred float correction.
Zero-radius correction and uint8 recording retain the original safeguards.

Each of **B** windows contains 32 frames. **K** is the number of selected
rows of the coefficient matrix (1–32). **G** is the number of output modes
sharing each input load within a row block. The compiler chooses G = 1 for
K = 1, G = 4 for K = 2–4 and G = 8 otherwise. The last group runs FFTs
only for valid rows. Row blocks read the image ceil(K/G) times per window.
The [logical traffic estimate](PLAYGROUND.md) counts a single input read.

Run these examples from the repository root with a matching Release
`_fusion_gpu` build. The shared cuFFTDx object compiles one architecture,
preferring SM86 in multi-architecture builds. To study SM120, configure
both `-DPROJECT_CUDA_ARCHS=120` and `-DFRESNEL_BENCH_CUDA_ARCH=120`.
SM120 supports the experimental schedules only. Production selection
remains disabled there pending validation.

```powershell
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/playground.py --suite product-fft --selection joint --out build/study/product-fft
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/pca_chirp.py --width 512 --batch 4 --start 15 --retained 17
.\.codex-msvc.cmd .\.venv\Scripts\python.exe -B bench/fusion/pca_chirp_holovibes.py --width 1024 --batch 1 --start 1 --retained 7
```

[pca_chirp.py](pca_chirp.py) compares complex spectra using supplied or
seeded bases. Its compiler baseline exports the projected planes to keep
the FP32 projection and cuFFT load callback separate. The `dx-split`
control keeps that projection and changes the FFT schedule. Compare it
with `dx-four` and `dx-eight` to isolate the gain from sharing projection
and row FFT work. [pca_chirp_holovibes.py](pca_chirp_holovibes.py) includes
Gram, eigensolving and magnitude. Its baseline uses per-window cuFFT load
and store callbacks. Both scripts validate two rotating inputs before
seven interleaved timing rounds and report GPU time per batch. These timings
exclude transfers, queueing, display, and focus-update latency.

### SVD projection

The [SVD study](svd_projection.md) compares spatial-first filtering, sensor filtering followed by a full temporal FFT, the original explicit projection and automatic algebraic planning. It checks the compiled graph, moment images, sliding means and flat-field correction before timing.

### OCT angular propagation

The [OCT study](oct_r2c.md) benchmarks a full 512-frame temporal FFT, a real-input FFT and a variant that shares the forward spatial FFT between opposite temporal frequencies. It checks the full magnitude volume and the three selected views before timing resident replay through the cuts.

### PCIe transfers

The RTX 3090 negotiated PCIe Gen4 ×16 under load. For 32 U8 input frames at 320 × 512, the upload is 5 MiB per packet. The raw sum, sliding mean and corrected output together require 1.875 MiB in float32. At 3,316 packets/s that is 17.38 GB/s in and 6.52 GB/s out. Transfer times can overlap computation and each other. These results show a transfer cost, with no evidence of a hard limit on downloads.

Run [pca_pcie.py](pca_pcie.py) using the HoloDoppler environment and `--profile` pointing to a local 32-frame temporal-first profile with cooperative fusion, a 64-packet sliding mean, periodic flat-field correction and products `[pca_sum, pca_sum_ff]`. Use `--paired` to time only the production float32 and fixed-range uint8 paths. The script loops 128 cached packets with both native sinks, alternating the run order across four rounds of 0.5 s warm-up and 1 s unprofiled measurement. The local archive is under `v2/pca-pcie`.

| Experiment | Median packets/s | Change within run |
|---|---:|---:|
| Float32 control, run 20261214T071818Z | 3,315.9 | baseline |
| GPU-cached source with device copy | 3,563.9 | +7.48% |
| Replace both downloads with device copies | 3,366.6 | +1.53% |
| Replace uploads and downloads with device copies | 3,518.9 | +6.12% |
| Copy the first quarter of each output buffer | 3,460.1 | +4.35% |
| Per-plane `astype(strategy="scaled")` and concatenation | 3,014.4 | −9.09% |
| Float32 control, run 20261214T072213Z | 3,225.0 | baseline |
| Fixed ranges with GPU packing | 3,353.8 | +3.99% |

The quarter-buffer control intentionally discards pixels to isolate copy size. Device copies consume GPU resources too. The fixed-range path combines conversion and packing into one kernel per output group, replacing the float32 concatenation for the averaged group. The gains include this change. Nsight Systems showed 1,966,080 → 491,520 downloaded bytes per packet and about 84.6 → 24.1 µs of summed download time. Uploads stayed at 5,242,880 bytes per packet.

The [example windows](../../example/HoloDoppler/README.md#reduce-pcie-traffic-during-continuous-playback) clipped no pixels on 72 raw sums and nine full sliding windows of `260108_test.holo`. Decoding the bytes gave relative L2 errors of 0.320% for raw sums, 0.161% for averages and 0.080% after correction. Different recordings can clip. The setting is optional and confined to steady-state downloads.

#### Device copies in fast PCA

The NumPy backend uses a stream-ordered `cudaMemcpyAsync` when the source and destination slice both occupy contiguous byte ranges in C order. Singleton strides do not affect that test. Materializing reshapes use the same rule, views keep their aliases, and concatenation checks each input against the full output strides. Strided transfers still use the elementwise `numpy::Transfer` kernel.

On an RTX 3090 (WDDM, driver 621.47, CUDA 13.5), Nsight Systems showed one 640 KiB D2D copy before averaging (`node_51`, 345 graph pointer combinations) and two 160 KiB D2D copies for the packed output (`node_122`). The original transfer kernels disappeared. Uploads stayed at 5 MiB and downloads at 480 KiB per packet. These measurements do not establish PCIe saturation.

**The driver still used SMs.** CUPTI recorded all 4,133 pre-average copies and 8,138 output slices on compute channels. Nsight Compute measured 640 and 320 thread blocks respectively in isolated graph replays. The [CUDA overlap preference](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html) is a hint. The driver used compute channels even with that hint and split batches. A graph memcpy node or overlap with a kernel alone cannot establish DMA.

Release run `20261215T120509Z` compared the candidate with `744330b6` on the same buffers. Each result is the median of seven interleaved timing rounds. Payload throughput counts each byte once. Nsight Compute counters came from seven separate graph replays per case with `--graph-profiling graph`, using `sm__cycles_active.sum` across SMs and `smsp__inst_executed.sum` across warp schedulers. The counters measure isolated work per replay. Device utilization during playback is a separate metric.

| Operation | Replay µs, original → CUDA | Payload GB/s | SM active cycles | Warp instructions | Blocks |
|---|---:|---:|---:|---:|---:|
| F32 copy | 5.631 → 2.378 | 116.4 → 275.6 | 941,440 → 270,032 | 1,684,480 → 92,160 | 640 → 640 |
| Two U8 planes concatenated | 11.484 → 3.146 | 28.5 → 104.2 | 1,749,324 → 226,155 | 3,973,120 → 46,080 | 1,280 → 320 |

The copy delivered 2.37× the payload throughput with 71.3% fewer SM active cycles. Concatenation delivered 3.65× the throughput with 87.1% fewer SM active cycles. Both improved in all seven rounds, including slower early samples. The copy ranged from 5.61–27.14 µs originally and 2.36–8.71 µs with CUDA. The concatenation ranged from 11.39–57.24 µs and 3.14–11.25 µs respectively.

Four unprofiled pairs alternated order on 128 CPU-cached packets of `260108_test.holo`, using the [queue study](#pca-queue-capacity) configuration B with automatic uint8 scaling, 0.5 s warm-up and 1 s measurement. Median throughput rose 0.50% from 4,186 to 4,207 packets/s (paired changes +0.11% to +1.05%). The averaged sink rose from 4,189 to 4,208 packets/s. Median whole-run mean raw latency changed from 1.181 to 1.183 ms. We adopted the CUDA path because it reduced SM work and maintained pipeline throughput, even though the driver still scheduled the transfers on SMs.

Changed-input resident replays matched byte for byte. Across 754 raw, 691 averaged and 691 corrected images, the maximum absolute F32 differences were 0.00293, 0.00684 and 1.07e−6 respectively, within the [queue study tolerances](pca_queues.py). Automatic uint8 output differed by at most one level.

#### SM downloads and automatic scaling

Run `example/HoloDoppler/.venv/Scripts/python.exe bench/fusion/pca_download.py --profile <path>` with the same profile and a Release binding built with `ENABLE_BENCHMARKS`. The benchmark screens 4, 32 and 128 blocks for each SM variant, then alternates order over four rounds with 0.5 s warm-up and 1 s measurement. These are end-to-end medians from RTX 3090 run `v2/pca-download/20261214T073834Z`.

| Output | Transfer | Blocks | Packets/s | vs float32 CUDA |
|---|---|---:|---:|---:|
| Float32 | cudaMemcpyAsync | — | 3,304.5 | baseline |
| Float32 | SM copy to mapped host memory | 128 | 2,822.1 | −14.60% |
| Auto uint8 | cudaMemcpyAsync | — | 3,226.6 | −2.36% |
| Auto uint8 | SM copy of packed bytes | 32 | 2,962.4 | −10.35% |
| Auto uint8 | Pack directly into mapped host memory | 32 | 2,435.5 | −26.30% |

This initial study used two kernels to find the range and pack the planes in each group. This cuts the download from 1,920 to 480 KiB per packet. SM copies lost 8.2% against CUDA copies of the same packed bytes. The direct host packing experiment also materializes the averaged float32 group before conversion. SM downloads remain benchmark-only.

All three byte paths matched independent per-image min/max scaling within one byte across 72 raw sums, nine averages and nine corrected images. Decoding with the reference extrema gave relative L2 errors of 0.218%, 0.122% and 0.057%, respectively. The production steady-state path sends no range metadata.

#### Fusing automatic conversion

The initial placement experiment used an explicit grouped packing kernel. Each column gives median packets/s over four alternating rounds on the RTX 3090, using the same recording and timing as above. The first run used graph substitutions to test early packing. The second used the integrated graph. Compare rows within a column.

| Output path | 20261214T075216Z | 20261214T075339Z |
|---|---:|---:|
| Float32 | 3,309 | 3,301 |
| Separate flat-field division, two-pass scaling | 3,417 | 3,403 |
| Division inside two-pass scaling | 3,421 | 3,398 |
| One cooperative launch per group, raw packing after queue | 3,540 | 3,495 |
| One cooperative launch per group, raw packing before queue | 3,568 | 3,447 |

The one-launch conversion improved throughput in both runs. Folding division into the two-pass implementation alone had little effect. The queue placement results varied, so run `20261214T075445Z` compared only the two fused paths with two-second measurement windows. Packing before the queue won all four pairs, with medians of 3,577 vs 3,528 packets/s (+1.4%). The integrated path uses this placement. All uint8 variants passed the same per-image checks as the SM study.

The raw conversion follows the completed Fresnel magnitude sum. Its float32 output still feeds the sliding average. The CUDA kernel keeps pixels across a grid barrier so each plane can use its own exact extrema.

#### Compiler-controlled conversion

HoloDoppler now composes levels from NumPy primitives and casts each plane to uint8 before concatenating for grouped downloads. The measurements below used the earlier dedicated scale node. Run [pca_download.py](pca_download.py) with `--fusion` to compare the full compiler switch with standard CUDA copies. The benchmark overrides the profile switch in memory. Run `20261214T080423Z` used two alternating rounds on the RTX 3090.

| Compiler fusion | Float32 packets/s | Auto uint8 packets/s |
|---|---:|---:|
| Off | 2,424 | 2,288 |
| On | 3,321 | 3,372 |

The switch affects upstream PCA and Fresnel operations too. Compare columns within a row to estimate the cost of changing the output. With fusion enabled, the compiler reported three `autoscale-cast-grid` regions, including one that absorbed `flatfield_divide`. Both settings passed the per-image checks against their respective float32 controls. These short runs give lower fused throughput than the earlier explicit grouped kernel. The current planner handles each plane separately.

### PCA queue capacity

Run `example/HoloDoppler/.venv/Scripts/python.exe bench/fusion/pca_queues.py <new-folder> --profile <path>` from the repository root. The [driver](pca_queues.py) checks finite outputs, times seven alternating rounds and collects separate Nsight Systems traces. Use `--mode time` to skip profiling.

RTX 3090 run `v2/pca-queues/20261215T110410Z` looped the full CPU-cached `260108_test.holo` with 32-frame packets, temporal-first PCA, cooperative fusion, a 64-packet sliding mean, periodic flat-field correction and automatic uint8 scaling for `[pca_sum, pca_sum_ff]`. Throughput uses a 1.5 s unprofiled interval after 5 s of warm-up. Latency is the median of whole-run mean times from ingress to the raw sum becoming host-ready, including warm-up. Averaged outputs have no latency probe in this configuration.

| Queue targets | Median packets/s (min–max) | Raw latency (ms) |
|---|---:|---:|
| Baseline, sliding average at 2 and three two-packet queues | 3,403 (3,381–3,429) | 2.424 |
| A, sliding average at 5 | 3,675 (3,651–3,687) | 2.253 |
| B, A plus covariance, eigenvectors and device products at 4 packets | 3,957 (3,945–3,962) | 2.122 |

B improved both metrics over baseline in all seven pairs. Both candidates passed the FP32 tolerances and stayed within one uint8 level over 754 raw images and 691 images per averaged product. On this profile B added 3.141 MiB of queue storage and increased the total CUDA graph variant count from 173 to 447. Larger windows can exceed the 4,096-variant limit per section and trigger fallback. Check the compiled graphs and remeasure for other profiles.

In matched Nsight Systems captures (10–1,500 ms), the share of launch calls that started before the previous iteration finished on the same section's GPU stream rose from 3.0% to 84.2% for projection and Fresnel, 4.0% to 74.2% for the eigensolver and 0% to 66.9% for flat-field correction. The union of GPU activity intervals covered 95.43% of the baseline window and 99.52% with B. SM occupancy is a separate metric.

### HoloDoppler FFT

The [bidirectional Fresnel study](bidirectional_fresnel.md) compares full and real temporal FFTs, cuFFT callbacks and paired cuFFTDx propagation for seven frequency pairs. It measures resident packet-to-moment and spectrum-to-moment GPU time separately.

### HoloDoppler PCA on the standalone NumPy backend

The [direct U8 study](pca_u8.md) compares the original shared float32 conversion with `cuda-u8-gram` and `cuda-u8-projection`. It measures complete temporal-first playback and separate CUDA Graph timings, including the effect of Gram rounding on weak components.

The [FP32 eigensolver study](pca_eigh.md) ranks the temporal-first pipeline costs from Nsight Systems. The NumPy backend now uses single-matrix cuSOLVER Jacobi for contiguous 32 × 32 FP32 inputs. Integration raised median throughput by 13.30% on the RTX 3090.

The [FP32 PCA order study](pca_order.md) compares spatial-first and temporal-first execution on the RTX 3090. Propagating the 16 selected components and accumulating magnitudes in a cuFFT store callback raised steady-state throughput from 2,003 to 2,902 packets/s. Relative L2 changed by 3.42% for the raw sum and 0.61% after flat-field correction.

The earlier spatial-first [Nsight Systems study](nsys_pca.md) measures the full steady-state PCA pipeline on the RTX 3090. It connects the kernel summary to compiled tasks and checks three possible optimizations against output accuracy and unprofiled throughput.

These [experiments](numpy_pca.py) register the same NumPy factories and cooperative hosts as the Python runner. The input field and lens stay on the GPU. Each comparison includes the unfused NumPy graph, explicit candidates and the compiler result. Inspect the emitted backend to detect a cuFFT fallback.

| Experiment | Computation and candidates |
| --- | --- |
| `numpy-fresnel` | Cast 32 × 320 × 512 U8 samples to float32, apply the resident complex lens and run orthonormal FFT2. Compare a separate fused input map with a cuFFT load callback. |
| `numpy-pca-gram` | Form `conj(X) @ X.T` for 32 × 163840 complex64 samples. The explicit candidate conjugates the transposed operand in cuBLAS and corrects the small output. The transpose remains a view. |
| `numpy-pca-abs-sum` | Sum complex magnitudes over the last axis of a contiguous 163840 × K projection for K of 8, 16 and 32. Compare one thread, eight lanes and one warp per row. |
| `numpy-pca-projection` | Time the complete projection, magnitude and sum for 32 complex frames and 16 components. Compare cuBLAS and the cooperative compiler with two register-tiled CUDA kernels. |

Use `run --experiment numpy-pca-abs-sum` to archive all component counts. For a single matrix, `check --experiment numpy-pca-abs-sum --candidate subgroup --shape 1 163840 16 --compare --mode rotating` uses the leading 1 as a grid coordinate. Device tensors and archived shapes remain rank two. The RTX 3090 uses `FRESNEL_BENCH_CUDA_ARCH=86`.

#### NumPy planner timings

These local Release measurements on an RTX 3090 compare the baseline at `423034ff`, the first algebraic planner with a dedicated scale primitive, and the current planner with standard NumPy primitives. Values are median GPU microseconds over seven rounds of `conditions.time_programs` using rotating resident buffers. All three runs enabled cooperative fusion. Scaling used 320 × 512 float32 planes with uint8 output, either directly or after an equal-shape `divide_or_zero`. Fixed bounds were [−4, 4].

| Workload | Baseline (µs) | Dedicated scale (µs) | Composed (µs) |
|---|---:|---:|---:|
| Fixed scale | 4.13 | 4.06 | 2.99 |
| Divide and fixed scale | 4.34 | 4.31 | 3.93 |
| Automatic scale | 5.75 | 5.46 | 6.25 |
| Divide and automatic scale | 7.40 | 5.78 | 7.73 |
| PCA Gram | 119.61 | 118.55 | 117.58 |
| PCA projection | 59.02 | 59.63 | 59.78 |
| `conj(A) @ B`, complex64, (2048, 1024) × (1024, 8) | 74.33 | 37.04 | 37.38 |

All four composed scaling cases matched the float32 reference byte for byte. Fixed ranges ran as a single map. Automatic ranges used one cooperative grid, with slower rotating-buffer medians than the dedicated primitive. On repeated buffers the composed automatic cases measured 4.77 and 5.27 µs respectively.

For the narrow product the planner replaced one 32 MiB conjugation pass with two passes moving 384 KiB in total. Small differences can reflect clock and cache variation. Timings exclude compilation. On this machine the composed scaling graphs took 73–270 ms to build on a cold kernel cache and 4–43 ms on a later run.

#### Divisive flat-field correction

Run `.venv/Scripts/python bench/fusion/run.py run --experiment numpy-flatfield`. The [experiment](numpy_flatfield.py) uses one reduced 320 × 512 float32 plane, σ = 35 px and the same finite 281-tap Gaussian on each axis. Two positive synthetic images include a gradient to expose boundary differences. The reference uses two NumPy backend correlations and a zero-safe division.

The spatial kernels reuse shared-memory tiles and pair symmetric taps. The final pass also divides. Both FFT candidates use a resident spectrum of the finite kernel. The [inverse cuFFT callbacks](flatfield_fft.hh) apply the spectrum on load and divide on store. Timings include address binding and any padding and cropping. The reflected transform uses a 600 × 800 plane with at least 140 pixels of halo on every side. The periodic transform wraps at the image edges. It has its own wrap-mode oracle and is excluded from equivalent schedule rankings. Each candidate records edge and interior errors against the reflected reference under `vs_reflected`.

RTX 3090 run `20261213T192451Z-d71a1dc6`. Values are median microseconds per resident graph replay across seven interleaved rounds.

| Candidate | Rotating | Same | Evicted |
| --- | ---: | ---: | ---: |
| NumPy primitives | 348.46 | 344.98 | 344.05 |
| Cooperative compiler | 350.71 | 344.98 | 340.79 |
| Tiled spatial | 70.33 | 69.94 | 70.11 |
| Reflected FFT | 41.98 | 39.49 | 40.33 |
| Periodic FFT (changed edges) | 19.05 | 18.58 | 20.13 |

##### Crossover by Gaussian width

Run `.venv/Scripts/python bench/fusion/flatfield_crossover.py` for the rotating-buffer sweep. Use `--sigma 7.5 8 9 9.5 11 11.5 18 35` to select widths or `--mode same` or `--mode evicted` to change the cache condition. The [sweep](flatfield_crossover.py) saves its manifest, per-width replay samples and `medians_us.csv` in the study archive under `v2/crossovers/<timestamp>/`. Each replay includes division. The two boundary conditions have separate spatial baselines and NumPy oracles.

On the RTX 3090 at 320 × 512, runs `20261213T193608Z` and `20261213T193702Z` gave these first observed wins against the corresponding tiled spatial implementation. The graph uses the HoloDoppler real FFT primitives with a resident mask. The callback implementations are study prototypes.

| FFT path | Last spatial win (σ in px) | First FFT win (σ in px) | Taps at first win |
| --- | ---: | ---: | ---: |
| Periodic callbacks | 7.5 | 8 | 65 |
| Periodic graph | 9 | 9.5 | 77 |
| Reflected callbacks | 11 | 11.5 | 93 |

Reflected padding rounds each dimension up to the nearest length with prime factors 2, 3 and 5. This can reverse the ranking. At σ = 18 a follow-up comparison measured 37.45 µs spatially, 40.50 µs for 480 × 675, 33.96 µs for 480 × 720 and 29.39 µs for 512 × 720. A selector should account for transform dimensions. These crossovers apply to the study tiles, while the default HoloDoppler reflected graph still uses generic correlations.

#### PCA projection through magnitude sum

Run `.venv/Scripts/python bench/fusion/run.py run --experiment numpy-pca-projection` from the repository root. This covers nodes 22–24 of fast PCA. It projects a transposed 32 × 163840 complex64 field onto columns 0–15 of a resident 32 × 32 complex64 orthonormal basis. The coefficient row stride remains 32 elements. Both inputs are runtime data.

RTX 3090 run `20261213T222520Z-6957510a` measured these median microseconds per resident graph replay over seven interleaved rounds. Intermediate sizes count materialized projection and magnitude matrices only. The `handwritten` candidate preserves the original compiled CUDA kernel in the benchmark. The `projection-abs-sum` candidate is the earlier NVRTC prototype.

| Candidate | Kernels | Intermediate | Rotating | Same | Evicted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decomposed | 3 | 30 MiB | 172.94 | 172.84 | 170.19 |
| `cublas-row8` | 2 | 20 MiB | 123.93 | 122.05 | 120.59 |
| `projection-abs` | 2 | 10 MiB | 84.75 | 85.32 | 82.86 |
| `projection-abs-sum` | 1 | 0 MiB | 57.73 | 58.17 | 57.06 |
| `handwritten` | 1 | 0 MiB | 58.39 | 58.64 | 56.95 |
| Cooperative `cuda-matmul-transform-reduce` | 1 | 0 MiB | 57.37 | 57.46 | 56.77 |

The generated kernel met the replacement criterion in every cache condition (at most 1.05 times the handwritten median). Maximum absolute error against the complex128 NumPy reference rounded to float32 was 7.63e-6 across seeds 17 and 18. Comparisons with cuBLAS also change the multiplication kernel. Replay timings exclude compilation, the eigensolver, transfers and other pipeline stages.

For the projection graph alone, three paired calls to `Program.compiled_graph` with resident inputs took a median 28.3 ms with an empty Holoflow NVRTC disk cache and 7.8 ms with a populated cache. Each pair used a fresh cache directory in the same process, with the first program released before recompiling. This includes graph construction and module loading. The CUDA driver cache was left enabled.

#### Generated matmul reductions

The cooperative host stages the right matrix in shared memory and assigns a row to each thread. It generates zero or more unary operations from the nodes' scalar contributions, then reduces their float32 results by sum or mean. For example, run `.venv/Scripts/python bench/fusion/run.py check --experiment numpy-matmul-complex64-32x16-abs-square-sum --candidate cublas-transform --compare`. Use `--candidate cooperative` for direct sums, where the decomposed graph already provides the cuBLAS baseline.

These additional same-buffer checks used 163840 output rows and the same two seeds. Columns show median microseconds. The right operand has a row stride of LD elements.

| Type | K × N | LD | Transform and reduction | Decomposed | cuBLAS + fused reduction | Generated |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| float32 | 16 × 4 | 4 | sum | 63.92 | — | 15.32 |
| float32 | 32 × 16 | 32 | square, mean | 104.03 | 56.01 | 31.11 |
| complex64 | 16 × 8 | 8 | abs, mean | 76.88 | 67.53 | 28.35 |
| complex64 | 32 × 16 | 32 | abs, square, sum | 205.74 | 122.74 | 57.28 |
| complex64 | 64 × 32 | 64 | abs, sum | 298.14 | 228.92 | 189.67 |

The widest tested case retained a speedup of 1.21× over cuBLAS with a fused reduction. The implementation uses conservative limits of K ≤ 64 and N ≤ 32. These checks do not establish a crossover for every shape or GPU.

### Shipped imaging specializations

These experiments use the local-candidate slot for an explicitly selected production task. The decomposed reference uses Holonp primitives, and the automatic candidate applies cooperative lowering to that same graph. The Python references show coefficient casts, selected components and output dtypes. [Experiment definitions](imaging_recipes.py)

| Experiment | Measured computation |
| --- | --- |
| `matmul-gram` | Convert a U8 matrix to float32 and form the complete Gram matrix. Each batch contains 32 frames of 163,840 pixels. |
| `matmul-projection` | Convert the coefficient matrix to float16, transpose, select components 2 through 5, and multiply by the float16 frame matrix. Output is float16. The specialized task consumes the original U8 pixels and float32 coefficient view. |
| `phase-correction` | Rotate a complex64 field by the negative phase from horizontal tilt, vertical tilt and defocus. Basis maps are constant. The three coefficients are sliced from a runtime input. |
| `spatial-flatfield` | Subtract a separable 5 × 3 binomial blur with replicated edges. The reference uses two sequences of Pad, SlidingWindowView, Multiply and Sum. |
| `filter2d-bandpass` | Apply a radial bandpass to each float32 plane using RFFT2, a resident response and normalized IRFFT2. The response is prepared before timing for both paths. |

The matrix runs vary batch count over 1, 2 and 4 at the specialized task's supported frame size. The other three runs cross depths 4 and 32 with 64 × 96 and 320 × 512 images. All use the three standard cache conditions. Each archived manifest includes the NumPy reference and its numeric tolerances.

`pctclip-full-image` and `pctclip-ellipse` map one finite float32 image to uint8. The former sorts all pixels. The latter sorts pixels whose centers lie inside a centered ellipse with horizontal and vertical radii of 45% of the image width and height. Both select the 1st and 99th percentiles using zero-based ranks `floor(p * (N - 1) / 100)`, scale the entire image between those bounds, saturate to [0, 255], and round half up. Equal bounds produce zeros. The reference uses individual Holonp tasks. The local candidate keeps the same gather and CUB-backed Holonp sort, then reads both ranks and writes display bytes in one kernel. The fixed ROI indices are uploaded before timing, and gathering and sorting the current frame are timed on every replay. The grid covers 128 × 192, 320 × 512 and 720 × 1280 images in all three buffer conditions. [Python computation and candidates](percentile_clip.py)

`map-display-12` uses the same twelve shapes with float32 input and output. It removes a dark offset, thresholds the magnitude in the square-root domain, and maps the recovered signal to a display intensity in [0, 1]. The decomposed graph runs twelve Holonp tasks. A local CUDA kernel evaluates all twelve steps in one pass, and the cooperative compiler receives the same graph as the reference. All three read the same resident float32 calibration scalars. The decomposed timings include Holonp's scalar broadcasting. [Twelve-step Python computation](map_display.py)

The four Fresnel experiments use the same twelve complex64 volumes and return the complex field. With `L` the centered spatial lens, the two propagation cases compute `fft2(field * L)` over the final two axes. The two output-phase cases compute `fft2(field * L) * L`, matching the output-plane multiplication in Holoflow. Each pair includes a precomputed lens uploaded before timing and a lens regenerated once per volume inside every replay. The latter reuses the generated lens on both sides of the FFT when output phase is enabled.

All four use 852 nm wavelength, 0.492 m propagation distance and 20 µm pixel pitch. The reference uses individual Holonp tasks. The local candidate requests a cuFFT lens load callback and uses a separate Holonp Multiply when output phase is enabled. The automatic candidate uses cooperative lowering. Complex results are checked against NumPy with a peak-scaled absolute tolerance.

Each Fresnel experiment also has a `-f32` variant, including `fresnel-mean-abs-f32`. The field uses one float32 per sample. The lens remains complex64 whether uploaded or regenerated. Multiplying the real field by this lens gives a complex field, so the FFT is still complex-to-complex. The local cuFFT load callback and cuFFTDx row kernels read float32 directly. All variants retain their original shapes, cache conditions and output dtypes. Run one with `run.py run --experiment fresnel-constant-lens-f32` or select its name in the top-level report.

### Fresnel followed by mean magnitude

`fresnel-mean-abs` computes `abs(fft2(field * lens, axes=(-2, -1))).mean(axis=0, keepdims=True)` with a precomputed spatial lens. Each output pixel averages magnitudes across planes. Inputs are contiguous complex64 and the result is a single float32 image. Depths 7, 8, 16, 32 and 64 cross the three image sizes and all three cache conditions. Each implementation uses FP32 and is checked against NumPy on two frames with `rtol=atol=2e-5`. [Experiment definition](fresnel_mean_abs.py)

| Strategy | Execution |
| --- | --- |
| S0 | Four separate Holonp tasks run Multiply, FFT2, Abs and Mean. |
| S1 | cuFFT multiplies by the lens on load and stores FP32 magnitudes. Holonp Mean reads those magnitudes. |
| S2 | cuFFT multiplies on load and atomically adds magnitudes on store. Every replay clears the accumulator and divides the result by depth. |
| S3 | cuFFTDx computes every final column FFT for one spatial column sequentially across depth, accumulating magnitudes in registers. |
| S4 | Four final column FFTs execute concurrently per block. Shared memory combines four planes. |
| S5 | Four final column FFTs execute concurrently for up to two groups in sequence. Registers and shared memory combine up to eight planes. |

S3–S5 multiply by the lens during the row FFT and write transposed complex row results for the column FFT. S4 and S5 write partial sums and use one more kernel when the depth exceeds their group size. The cooperative compiler independently lowers the same graph as S0. Select a compiler point in the report to inspect its actual backend. The strategy table compares measured medians on the recorded GPU and layout.

The cuFFTDx schedules use the existing Fresnel benchmark architecture setting. For an RTX 5090, configure with `cmake --preset msvc-multi -DFRESNEL_BENCH_CUDA_ARCH=120` and rebuild with `cmake -P bench/fusion/build_native.cmake`.

For seven 320 × 512 planes the logical traffic at the final FFT output and downstream reduction is 26.875 MiB for S0, 9.375 MiB for S1, 0.625 MiB for S3 and S5, and 3.125 MiB for S4. The often-quoted 18.125 MiB assumes a separate fused magnitude-and-mean kernel after the FFT. These counts exclude FFT inputs, earlier FFT passes, scratch and cache effects. S2 traffic depends on atomic execution.

## Check one edit

With the Release extension built, edit the experiment's Python definition and run one of these commands from the repository root. `Program.map` and `map_into` compile edited kernel source with NVRTC on the active GPU.

```powershell
.venv/Scripts/python bench/fusion/run.py check --experiment square-abs --candidate norm-squared --shape 32 320 512
.venv/Scripts/python bench/fusion/run.py check --experiment mean-abs-frequency --candidate pair-z4 --shape 32 320 512 --compare --mode rotating
```

`check` replays the selected candidate on seeds 17 and 18 and checks both outputs against NumPy. Its default shape is `8 24 32`. Add `--compare` to time one shape and cache condition against the decomposed reference and the cooperative compiler. The comparison uses the usual CI overlap guard and reports the median of seven round means for each candidate. Results go to the console. Use `run` for the published grid and archive.

### Develop a native Min schedule

Configure once with the dtype under development (`F32`, `CF32`, `U8` or `U16`). The focused target compiles the Min schedules for that dtype and the local GPU, reuses the benchmark bindings and other kernel objects, and writes a separate Python module. Set `FUSION_MIN_DEV_ARCH` to an explicit CUDA architecture such as `120-real` to override the default `native`.

```powershell
cmake --preset msvc-multi -DFUSION_MIN_DEV_DTYPE=F32
cmake -DTARGET=_fusion_gpu_min_dev -P bench/fusion/build_native.cmake
.venv/Scripts/python bench/fusion/min_study.py --check F32 --binary-dir build/msvc-multi/bench/fusion/min-dev/Release
```

After each native edit, repeat the build and correctness check. The study build command serialises other invocations of the same command in this build tree. Run manual CMake configuration and other Ninja builds in that tree sequentially. The self-hosted runner uses a separate checkout.

### Integration and published runs

```powershell
cmake --preset msvc-multi
cmake -P bench/fusion/build_native.cmake
ctest --preset test-Release -R "^(FusionV2Archive|FusionV2Compiler)$"
ctest --preset test-Release
uv sync --group fusion-study --inexact
.venv/Scripts/python bench/fusion/run.py run
.venv/Scripts/python bench/fusion/run.py run --experiment square-abs
.venv/Scripts/python bench/fusion/run.py run --experiment fresnel-constant-lens
.venv/Scripts/python bench/fusion/run.py run --experiment fresnel-recomputed-lens
.venv/Scripts/python bench/fusion/run.py run --experiment fresnel-constant-lens-phase-offset
.venv/Scripts/python bench/fusion/run.py run --experiment fresnel-recomputed-lens-phase-offset
.venv/Scripts/python bench/fusion/run.py run --experiment fresnel-mean-abs
.venv/Scripts/python bench/fusion/run.py resume
.venv/Scripts/python bench/fusion/run.py report
```

`run` starts a new measurement series. `resume` defaults to the newest run, checks the saved measurement environment and fills missing comparisons. Both refresh the archive overview on completion. `report` rebuilds the overview and all detail pages from archived records, including partially completed runs. Pass `--run-id ID` to select a run for resume or detail-page regeneration. Use `--archive PATH` to choose another archive.

On Windows the default archive is `%LOCALAPPDATA%/Holoflow/studies`. The first run with an existing v1 study saves and verifies `v1/before-v2.zip`, including the catalogs, runs, CI windows and full HTML report. Existing v1 results remain available. V2 stores a manifest and immutable JSONL comparisons in `v2/runs/ID/`. A comparison contains all candidates and the baseline for one shape and cache condition. An interrupted worker cannot publish a partial comparison. If a local Actions job starts, the supervisor stops its own worker, waits and retries that comparison. Set `--runner-root` if the Actions runner lives outside `~/actions-runner`.

## What is timed

The reference and automatic candidate go through the native Holoflow compiler on the same resident-input graph. The reference enables no fusion hooks. The automatic configuration registers only cooperative lowering. Resident boundaries supply an input and mark the output observable. The harness binds those buffers to the **task instances and CUDA stream produced by compilation**. The report records the emitted stages, absorbed nodes and cooperative execution path. A compiler that leaves primitive stages in place has a measurable result.

The local mean candidates include three v1 schedules and two schedules that process adjacent output pixels in pairs. One assigns each pair to a thread. The other splits its depth reduction across four lanes and combines their partial sums with warp shuffles. Every candidate replays its workload in the same benchmark CUDA Graph timing harness. This measures GPU computation, excluding stream scheduler startup, file I/O, graph construction, CPU dispatch and host transfers.

To repeat the 320 × 512 comparison at all four depths and all three buffer conditions, run `.venv/Scripts/python bench/fusion/run.py run --experiment mean-abs-frequency --image 320 512`. For Nsight Compute on Windows, the following command captures one validated compiler graph at depth 32. The profiler flushes caches before graph replay with `--cache-control all`. Select `decomposed` to profile the primitive graph including its intermediate reuse.

```powershell
ncu --profile-from-start off --graph-profiling graph --cache-control all --clock-control none --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed .venv/Scripts/python.exe bench/fusion/profile_mean.py cooperative --shape 32 320 512
```

Two seeded complex64 inputs check the output shape, declared dtype and agreement with NumPy. All experiments use a relative tolerance of `2e-5`. The absolute tolerance is `2e-5` for the mean and square experiments and `2e-5 * max(1, max(abs(reference)))` for the complex FFT results. Device timestamps measure seven interleaved round means under three conditions. Same-buffer timing reuses addresses, rotating timing spans more than twice L2 across input and output slots, and evicted timing sweeps four L2 capacities before each observation. Each speedup divides the current comparison's decomposed median by its candidate median.

## Explore without running the GPU

Bookmark `v2/index.html` and refresh it after a run. Filters apply to both the pattern summaries and the underlying comparisons. Each run, full input shape and buffer condition counts once. Completion uses the planned grid. Fusion coverage counts comparisons where one executing cooperative stage absorbs the entire pattern. The win rate counts comparisons where the compiler takes less time than the paired decomposed reference. Both rates use measured comparisons as their denominator.

The experiment table shows average speedup and signed throughput change against the paired decomposed reference. **Best fusion speedup** averages the fastest validated fusion in each comparison. **Holoflow speedup** averages the automatic compiler result, including fallbacks and losses. Speedups are arithmetic means of paired ratios with equal weight per comparison. **Share of best throughput** averages best fusion time divided by Holoflow time. Each filtered comparison lists the winning candidate and the measured decomposed time.

Edit [experiment_tags.json](experiment_tags.json) and run `report` to apply tags to existing and future results. New experiments without catalog entries appear as `untagged`. The SQLite index provides an `experiment_tags` table. In the overview, group by individual tags to see coverage for every experiment containing an operation, or choose exact combinations to distinguish map-only from map + reduction.

Select **Full 3D size grid** in the experiment table for the newest matching run that measured all declared image sizes, depths and buffer conditions. Each comparison also links to its own run and shape. Select a chart point for the seven timings, replay counts, kernel source or compiler evidence. The table compares the compiler with the fastest local schedule.

`report` rebuilds `v2/index.sqlite` across the archived v2 runs. Query `runs`, `measurements` and `rounds`. For example:

```sql
SELECT frequency, height, width, candidate, median_us
FROM measurements
WHERE run = ? AND mode = 'rotating'
ORDER BY height, width, frequency, median_us;
```

The index and HTML are disposable. Back up the run manifests and `cells/*.jsonl` to preserve the measurements.
