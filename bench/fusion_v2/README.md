# Fusion study v2

The first experiment takes a contiguous complex64 volume in `(z, y, x)` order and computes `np.abs(volume).mean(axis=0, keepdims=True)`, producing a float32 image of shape `(1, y, x)`. It crosses depths 8, 16, 32 and 64 with images of 24 × 32, 63 × 65 and 320 × 512 pixels. The twelve inputs include the 32 × 320 × 512 volume. The report and SQLite index retain the full input shape for both the current experiment and earlier batched runs. [Experiment definition](mean_abs.py)

The `square-abs` experiment uses the same twelve inputs and returns a float32 volume of the same shape. Its reference runs Holonp Abs followed by Square. The two local kernels compute magnitude followed by multiplication, or evaluate `real² + imag²` directly. The latter can round differently. The automatic candidate compiles the original two-node graph with cooperative lowering enabled. [Experiment definition](square_abs.py)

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

The cuFFTDx schedules use the existing Fresnel benchmark architecture setting. For an RTX 5090, configure with `cmake --preset msvc-multi -DFRESNEL_BENCH_CUDA_ARCH=120` and rebuild with `cmake -P bench/fusion_v2/build_native.cmake`.

For seven 320 × 512 planes the logical traffic at the final FFT output and downstream reduction is 26.875 MiB for S0, 9.375 MiB for S1, 0.625 MiB for S3 and S5, and 3.125 MiB for S4. The often-quoted 18.125 MiB assumes a separate fused magnitude-and-mean kernel after the FFT. These counts exclude FFT inputs, earlier FFT passes, scratch and cache effects. S2 traffic depends on atomic execution.

## Check one edit

With the Release extension built, edit the experiment's Python definition and run one of these commands from the repository root. `Program.map` and `map_into` compile edited kernel source with NVRTC on the active GPU.

```powershell
.venv/Scripts/python bench/fusion_v2/run.py check --experiment square-abs --candidate norm-squared --shape 32 320 512
.venv/Scripts/python bench/fusion_v2/run.py check --experiment mean-abs-frequency --candidate pair-z4 --shape 32 320 512 --compare --mode rotating
```

`check` replays the selected candidate on seeds 17 and 18 and checks both outputs against NumPy. Its default shape is `8 24 32`. Add `--compare` to time one shape and cache condition against the decomposed reference and the cooperative compiler. The comparison uses the usual CI overlap guard and reports the median of seven round means for each candidate. Results go to the console. Use `run` for the published grid and archive.

### Develop a native Min schedule

Configure once with the dtype under development (`F32`, `CF32`, `U8` or `U16`). The focused target compiles the Min schedules for that dtype and the local GPU, reuses the benchmark bindings and other kernel objects, and writes a separate Python module. Set `FUSION_MIN_DEV_ARCH` to an explicit CUDA architecture such as `120-real` to override the default `native`.

```powershell
cmake --preset msvc-multi -DFUSION_MIN_DEV_DTYPE=F32
cmake -DTARGET=_fusion_gpu_min_dev -P bench/fusion_v2/build_native.cmake
.venv/Scripts/python bench/fusion/min_study.py --check F32 --binary-dir build/msvc-multi/bench/fusion/min-dev/Release
```

After each native edit, repeat the build and correctness check. The study build command serialises other invocations of the same command in this build tree. Run manual CMake configuration and other Ninja builds in that tree sequentially. The self-hosted runner uses a separate checkout.

### Integration and published runs

```powershell
cmake --preset msvc-multi
cmake -P bench/fusion_v2/build_native.cmake
ctest --preset test-Release -R "^(FusionV2Archive|FusionV2Compiler)$"
ctest --preset test-Release
uv sync --group fusion-study --inexact
.venv/Scripts/python bench/fusion_v2/run.py run
.venv/Scripts/python bench/fusion_v2/run.py run --experiment square-abs
.venv/Scripts/python bench/fusion_v2/run.py run --experiment fresnel-constant-lens
.venv/Scripts/python bench/fusion_v2/run.py run --experiment fresnel-recomputed-lens
.venv/Scripts/python bench/fusion_v2/run.py run --experiment fresnel-constant-lens-phase-offset
.venv/Scripts/python bench/fusion_v2/run.py run --experiment fresnel-recomputed-lens-phase-offset
.venv/Scripts/python bench/fusion_v2/run.py run --experiment fresnel-mean-abs
.venv/Scripts/python bench/fusion_v2/run.py resume
.venv/Scripts/python bench/fusion_v2/run.py report
```

`run` starts a new measurement series. `resume` defaults to the newest run, checks the saved measurement environment and fills missing comparisons. Both refresh the archive overview on completion. `report` rebuilds the overview and all detail pages from archived records, including partially completed runs. Pass `--run-id ID` to select a run for resume or detail-page regeneration. Use `--archive PATH` to choose another archive.

On Windows the default archive is `%LOCALAPPDATA%/Holoflow/studies`. The first run with an existing v1 study saves and verifies `v1/before-v2.zip`, including the catalogs, runs, CI windows and full HTML report. Existing v1 results remain available. V2 stores a manifest and immutable JSONL comparisons in `v2/runs/ID/`. A comparison contains all candidates and the baseline for one shape and cache condition. An interrupted worker cannot publish a partial comparison. If a local Actions job starts, the supervisor stops its own worker, waits and retries that comparison. Set `--runner-root` if the Actions runner lives outside `~/actions-runner`.

## What is timed

The reference and automatic candidate go through the native Holoflow compiler on the same resident-input graph. The reference enables no fusion hooks. The automatic configuration registers only cooperative lowering. Resident boundaries supply an input and mark the output observable. The harness binds those buffers to the **task instances and CUDA stream produced by compilation**. The report records the emitted stages, absorbed nodes and cooperative execution path. A compiler that leaves primitive stages in place has a measurable result.

The local mean candidates include three v1 schedules and two schedules that process adjacent output pixels in pairs. One assigns each pair to a thread. The other splits its depth reduction across four lanes and combines their partial sums with warp shuffles. Every candidate replays its workload in the same benchmark CUDA Graph timing harness. This measures GPU computation, excluding stream scheduler startup, file I/O, graph construction, CPU dispatch and host transfers.

To repeat the 320 × 512 comparison at all four depths and all three buffer conditions, run `.venv/Scripts/python bench/fusion_v2/run.py run --experiment mean-abs-frequency --image 320 512`. For Nsight Compute on Windows, the following command captures one validated compiler graph at depth 32. The profiler flushes caches before graph replay with `--cache-control all`. Select `decomposed` to profile the primitive graph including its intermediate reuse.

```powershell
ncu --profile-from-start off --graph-profiling graph --cache-control all --clock-control none --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed .venv/Scripts/python.exe bench/fusion_v2/profile_mean.py cooperative --shape 32 320 512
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
