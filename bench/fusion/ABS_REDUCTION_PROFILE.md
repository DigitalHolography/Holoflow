# Why absolute reductions slow down with fusion

The two cases in the fusion dashboard exercise different reductions. A scalar maximum needs cooperation across the device. An axis mean has 3,072 independent output pixels and a choice of how many threads to spend on each pixel.

| Study case | Input | Python decomposition and timing reference |
|---|---|---|
| [reduce-abs-max / whole](#real-absolute-value-followed-by-a-global-maximum) | Contiguous F32, `(16, 37, 67)` | `a = np.abs(x)` then `out = np.max(a)` |
| [xy-moment-0 / base](#complex-magnitude-followed-by-an-axis-mean) | Contiguous complex64, `(4, 16, 24, 32)` | `a = np.abs(x)` then `out = np.mean(a, axis=1, keepdims=True)` |

Both reference graphs run the corresponding Holonp GPU tasks. NumPy supplies the independent correctness oracle. All speedups below divide the decomposed GPU graph time by the candidate time in the same cache condition.

The [full fusion dashboard](../../build/fusion/report.html) includes both studies under **Cases**. The case index shows the fastest rotating-input schedule. Open a case to compare each candidate with the decomposed reference under all three cache conditions.

## Real absolute value followed by a global maximum

| Schedule | Same input (µs) | Rotating inputs (µs) | After L2 sweep (µs) | Rotating speedup |
|---|---:|---:|---:|---:|
| Decomposed Abs + Max | 3.169 | 3.540 | 3.759 | 1.00× |
| One thread scans the whole array | 214.965 | 471.314 | 473.795 | 0.0075× |
| One 256-thread block | 6.820 | 15.475 | 15.854 | 0.23× |
| CUB TransformReduce, `cuda::maximum` | 3.164 | 4.315 | 4.508 | 0.82× |
| Transform iterator + CUB Max | 3.192 | 4.328 | 4.551 | 0.82× |
| CUB TransformReduce, `fmaxf` control | 2.581 | 3.496 | 3.706 | 1.01× |
| 78 partial blocks + one final block | 2.269 | 2.838 | 3.026 | 1.25× |
| **78 partial blocks, last block finishes** | **2.162** | **2.725** | **2.883** | **1.30×** |

**The comparator matters.** In the rotating Nsight Systems capture the decomposition first launches Abs across 155 blocks (0.910 µs). Its 10-block Max reads those freshly written magnitudes (1.102 µs), then one block finishes (0.580 µs). CUB TransformReduce removes the Abs launch, but its 10-block first pass takes 2.799 µs on the frame input. Its final block takes another 0.703 µs. The iterator follows essentially the same schedule.

| First reduction pass, Nsight Compute | Blocks × threads | Warp instructions executed | Global-load sectors |
|---|---:|---:|---:|
| Holonp Max on materialized magnitudes | 10 × 256 | 6,594 | 4,958 |
| CUB TransformReduce with `cuda::maximum` | 10 × 256 | 23,014 | 4,958 |
| Transform iterator + CUB Max | 10 × 256 | 23,380 | 4,958 |
| CUB TransformReduce with `fmaxf` | 10 × 256 | 6,602 | 4,958 |

The compiled `cuda::maximum` and iterator paths contain explicit NaN tests, comparisons and selects. Holonp's F32 Max uses `fmaxf`. Substituting that operation in the same CUB TransformReduce call keeps the transform, input, launch grid and initial value fixed. The resulting SASS includes `FMNMX` with an absolute-value operand. First-pass time drops to 2.119 µs in the rotating trace and the complete graph reaches approximate parity with the decomposition. This isolates an implementation difference that would otherwise look like a cost inherent to fusing Abs.

**The scheduling opportunity is the first read of the frame.** Assign the 39,664 inputs to 78 blocks of 256 threads, each reducing up to two magnitudes per thread. The two-pass version writes 78 partial maxima and launches one block to combine them. The rotating trace measured 1.367 µs for the first kernel and 0.654 µs for the second. The single-launch version publishes each partial, issues a device fence, then increments a completion counter. The last arriving block combines the partials. That kernel took 2.048 µs. Its advantage over the two-pass graph comes from eliminating the interval between launches. The counter wraps after the final arrival and the scratch belongs to one stream-ordered graph instance.

**Numerical behavior also differed.** With an all-NaN input the decomposed GPU graph and both new block schedules returned `-inf`. The two zero-initialized CUB TransformReduce variants returned zero, and iterator + CUB Max returned the lowest finite F32 value. When a single `-7` or `-inf` was inserted into an otherwise NaN frame, all of these paths returned 7 or positive infinity respectively. Ordinary NumPy `max` propagates NaN. The last-block graph also passed 64 consecutive replays with the winning sample moving and its magnitude falling from 64 to 1.

## Complex magnitude followed by an axis mean

| Schedule | Same input (µs) | Rotating inputs (µs) | After L2 sweep (µs) | Rotating speedup |
|---|---:|---:|---:|---:|
| Decomposed Abs + Mean | 3.096 | 3.534 | 3.512 | 1.00× |
| Dedicated MeanAbs task | 7.593 | 11.209 | 12.260 | 0.32× |
| Compiler Mean host | 3.458 | 7.092 | 7.100 | 0.50× |
| One thread per pixel, fixed indexing | 3.627 | 7.203 | 7.212 | 0.49× |
| 32 pixels × 8 frequency groups per block | 1.385 | 2.023 | 2.005 | 1.75× |
| **16 pixels × 16 frequencies per block** | **1.272** | **1.706** | **1.675** | **2.07×** |

Nsight Systems shows a 192-block magnitude kernel followed by a 12-block mean in the reference. Both existing fusions put all the work in 12 blocks of 256 threads. One thread then loads and computes 16 complex magnitudes for its output pixel. The dedicated task also decodes multidimensional indices using runtime stride arrays and 64-bit division. Nsight Compute counted 143,040 warp instructions and 18,048 global-load sectors for that kernel, versus 26,688 instructions and 12,288 sectors for the compiler host. The fixed-index control still takes 7.203 µs. Removing dynamic indexing alone leaves most of the compiler host's slowdown in place.

The 16 × 16 tile assigns adjacent lanes to adjacent pixels and splits the frequency loop across threads. Each thread computes one magnitude. The block combines 16 contributions per pixel in shared memory and writes the mean. This gives the magnitude calculation 192 blocks again, while eliminating the intermediate F32 volume. It executes 74,880 warp instructions and requests the same 12,288 global-load sectors as the compiler host. More independent work wins here even though the tile executes more instructions. The seven rotating round means ranged from 1.701 to 1.710 µs, versus 3.518 to 3.557 µs for the decomposition.

The rotating Nsight Systems trace shows where that time goes. Across 64 replays the separate magnitude and mean kernels averaged 1.071 and 1.697 µs. The MeanAbs task took 10.598 µs in one kernel, the compiler host took 6.481 µs and the 16 × 16 tiled kernel took 1.066 µs. These are individual kernel durations. The table measures the entire graph and includes the intervals between kernels.

## Scope and reproduction

Measured on a GeForce RTX 5090 (SM 120, 96 MiB L2), driver 616.92, CUDA 13.4, Nsight Systems 2026.5.1 and Nsight Compute 2026.3. Each unprofiled entry is the median of seven interleaved round means from the study's device-timestamp CUDA graphs. Same-input graphs reuse addresses. Rotating graphs use 1,269 frame slots for max and 497 for mean, covering more than twice L2. Swept graphs read 384 MiB before each observation and exclude that sweep from the elapsed time. Only frame inputs and outputs rotate. Scratch stays private to each schedule. The local CI runner had no active job during the accepted measurements.

The fixture uses two finite signed input seeds, including checks on rebound graph addresses. Max must match NumPy exactly and the complex means use the corpus tolerance. The tile uses the existing complex magnitude expression and changes the summation order. These data cover the two stated shapes, axes and dtypes. Production dispatch would also need an eligibility rule for layout, numerical behavior and sizes.

Build the Release fusion benchmark, then run either case from the repository root in PowerShell. The driver can construct and enrich each original fixture directly. To replay a saved corpus, pass `--catalog` with its enriched JSONL file. The recorded run used catalog `b9f51afd61cf2514245d46445c103d040932517db012c99b6a82f5eb2849f850`.

```powershell
$driver = "bench/fusion/abs_reduction_profile.py"
$python = ".venv/Scripts/python.exe"
$out = "build/abs-profile"
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($case in "max","mean") {
    & $python $driver --case $case --out "$out/$case.json"
}
```

To profile a single prepared graph, set `$nsys` to the installed Nsight Systems executable. The examples below use the tiled mean. Supply any backend name from the timing JSON with the corresponding case. Setup, NVRTC compilation, graph capture and correctness checks occur before the capture range.

```powershell
& $nsys profile --trace=cuda --sample=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o "$out/mean-tile-16-rotating" $python $driver --case mean --capture tile-16 --capture-rotating --replays 64
$metrics = "smsp__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,launch__grid_size,launch__block_size,launch__registers_per_thread"
ncu --profile-from-start off --graph-profiling node --cache-control none --clock-control none --metrics $metrics -o "$out/mean-tile-16" $python $driver --case mean --capture tile-16 --replays 1
```

Nsight Systems rotating traces include 1-thread timing markers. Exclude them when counting workload launches. Nsight Compute counts above come from a single warm replay with native clocks. A separate sweep-before-capture counter run reported zero L2 read misses even on the first input kernel. It could not establish the DRAM traffic of an uninstrumented rotating graph. Use the independent rotating and swept timings for frame latency.

To rebuild the full dashboard from the saved `max-final.json`, `mean-final.json` and `ci-window.json` measurements:

```powershell
& $python bench/fusion/import_abs_profile.py --catalog build/fusion/catalogs/b9f51afd61cf2514245d46445c103d040932517db012c99b6a82f5eb2849f850.jsonl
& $python bench/fusion/study.py report
```
