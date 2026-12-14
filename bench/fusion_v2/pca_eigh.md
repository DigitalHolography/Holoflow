# Temporal-first PCA eigensolvers on the RTX 3090

**The NumPy backend now selects single-matrix cuSOLVER Jacobi for contiguous 32 × 32 FP32 inputs.** Both stored triangles are supported. Strided inputs, other sizes and complex matrices retain the padded solver. Fast PCA uses the new path automatically.

## Integration verification

Run `20261213T231731Z` compared the production path with the original padded solver and cuSolverDx. The study keeps the original solver under the private benchmark name `study.Xsyev`. It checks that the NumPy factory creates the Jacobi task and leaves the production operation mapping unchanged for the Jacobi run.

| Solver | Isolated µs | Graph compile ms | Packets/s | Frames/s | Gain |
|---|---:|---:|---:|---:|---:|
| Original padded solver | 138.23 | 205.5 | 2,921.8 | 93,496 | baseline |
| cuSolverDx | 99.60 | 266.5 | 3,314.0 | 106,047 | +13.42% |
| NumPy Jacobi | 80.77 | 211.9 | 3,310.5 | 105,935 | +13.30% |

Both alternatives cleared the 5% threshold. The highest pipeline median changed between runs, with less than 0.2% separating the two alternatives in either run and overlapping ranges. Jacobi has lower setup and isolated execution costs and uses the existing cuSOLVER library. All 132 solver checks passed again. Production Jacobi changed the raw sum by 5.259%, the averaged image by 0.954% and the corrected image by 0.927% relative L2 against the padded solver.

### Production capture

The integration run includes `nsight/standard/standard.nsys-rep`. A separate fast PCA trace using the default NumPy solver and 128 cached packets recorded 103,326 kernels over 1.512 s. The four kernels on stream 19 were two transposes, `syevj_music_kernel` and `batch_parallel_jacobi_algo1`. Section 5 contained only `pca_eigensolver` and reported 12,664 graph launches including warm-up, zero ordinary iterations and zero pointer or tuple misses.

| Work | µs per packet | Share of summed kernel time |
|---|---:|---:|
| Fresnel FFT with callbacks | 102.91 | 23.67% |
| Jacobi with layout conversions | 92.01 | 21.16% |
| Gram GEMM and split-K reduction | 64.60 | 14.86% |
| Projection GEMM | 46.37 | 10.67% |
| U8 to FP32 conversion | 39.14 | 9.00% |
| Flat-field FFTs | 31.27 | 7.19% |

These estimates use 4,696 projection launches and 2.042 s of summed kernel time. The FFTs now account for 30.86% combined. The Gram computation and the conversion shared with projection account for 23.86%. Measure any future changes against unprofiled throughput because the streams overlap.

## Original capture

`260108_test_pca_5.nsys-rep` on GPU 0 contains 197,249 kernel launches. Summed durations were 2.167 s over a 1.525 s kernel timeline. Multiple streams run concurrently, so these percentages cannot predict the end-to-end speedup. The capture has no NVTX ranges. Attribution uses the CUDA GPU Kernel Summary, stream, graph node, launch geometry and the temporal-first graph. Divide by 4,197 projection launches for approximate per-packet costs. Boundary counts vary by one packet.

| Priority | Work | Stream | Summed ms | µs/packet | Share |
|---|---|---:|---:|---:|---:|
| 1 | Symmetric eigensolver with layout conversions | 19 | 811.54 | 193.36 | 37.45% |
| 2 | Fresnel FFT, including fused callbacks | 15 | 379.82 | 90.50 | 17.53% |
| 2 | Flat-field forward and inverse FFTs | 14 | 101.56 | 24.20 | 4.69% |
| 3 | Uncentered Gram GEMM and split-K reduction | 18 | 263.64 | 62.82 | 12.17% |
| 3 | Shared U8 to FP32 conversion | 17 | 158.83 | 37.84 | 7.33% |
| | Projection GEMM | 15 | 221.32 | 52.73 | 10.21% |

The largest individual kernel is the projection GEMM. Grouping all 29 eigensolver kernels reveals the larger cost of tridiagonalization, eigenvector reconstruction and associated work. The baseline uses a padded batch of two for CUDA graph compatibility. The second input is zero-filled. The measurements do not isolate the cost of padding.

FFT kernels total 22.21%. The Fresnel row includes the fused lens and magnitude accumulation, excluding the callback binding kernel and subsequent shift. Earlier 16-plane cuFFTDx experiments used a mean reduction and did not beat the atomic cuFFT path. The current sum needs a fresh comparison if revisited. Gram formation alone costs 12.17%. The converted input also feeds projection, so eliminating the full 19.49% would require addressing both consumers.

## Original benchmark results

Run `20261213T231239Z`, RTX 3090, driver 621.47. All three tasks solve a single real FP32 32 × 32 lower-triangle input with ascending eigenvalues and column eigenvectors. Jacobi uses `cusolverDnSsyevjBatched` with batch size one, sorted output, default tolerance and at most 100 sweeps. The study checks the cuSolverDx kernel name in the graph and backend selection in every pipeline run.

| Solver | Kernels | Isolated µs | Setup ms | Graph compile ms | Packets/s | Frames/s | Gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| NumPy cuSOLVER | 29 | 140.43 | 24.1 | 206.7 | 2,918.3 | 93,387 | baseline |
| cuSolverDx | 3 | 97.24 | 87.1 | 273.3 | 3,309.8 | 105,914 | +13.41% |
| cuSOLVER Jacobi | 4 | 80.16 | 4.6 | 196.6 | 3,315.5 | 106,096 | +13.61% |

Isolated results are medians of seven interleaved CUDA event rounds replaying the first recorded Gram matrix from device memory. Timings include both layout conversions and output handling. Setup is a single observation including task creation and capture with a warm runtime compilation cache. Graph compilation is the median runner time. Neither cost is inside the steady-state interval.

The unprofiled full pipeline loops over 128 CPU-cached packets from `260108_test.holo`. Each packet contains 32 U8 frames of 320 × 512 pixels. The solver is the only substituted operation. The graph retains components [0,16), cooperative Fresnel propagation with an atomic magnitude sum, a 64-packet sliding mean, periodic flat-field correction, both host downloads and native discard sinks. Each of four rounds reverses the preceding order. Each run warms for 0.5 s and counts output packets for approximately 1 s using elapsed timer snapshots.

| Solver | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---:|---:|---:|---:|
| NumPy | 2,923.0 | 2,920.2 | 2,914.0 | 2,916.5 |
| cuSolverDx | 3,314.0 | 3,300.4 | 3,305.6 | 3,318.0 |
| Jacobi | 3,309.8 | 3,313.1 | 3,318.0 | 3,322.4 |

## Numerical checks

All solvers passed graph replay, finiteness, ascending order and both 1% norm limits on 128 recorded GPU Gram matrices plus zero, rank-four, clustered and separated synthetic cases. The last three have deliberately inconsistent upper triangles. Jacobi returned zero device status on all checks. The existing tasks expose eigenpairs without device status. The residual is ‖AV − VΛ‖F / max(‖A‖F, 1e−30) and orthogonality error is ‖VᵀV − I‖F / √32. Only these diagnostics use double precision.

| Solver | Worst residual | Worst orthogonality error |
|---|---:|---:|
| NumPy | 2.10e−6 | 6.46e−7 |
| cuSolverDx | 9.29e−7 | 1.26e−6 |
| Jacobi | 3.56e−6 | 3.50e−6 |

Finite runs compared 72 raw sums and nine full sliding windows with NumPy. Each cell gives relative L2 and maximum absolute difference. Close eigenvalues can change the weakest eigenvectors. A sum of magnitudes is sensitive to rotations of the selected basis even when eigenpair residuals are small. These comparisons measure differences from the current pipeline, without a higher-precision reference.

| Solver | Raw sum | Averaged | Flat-field corrected |
|---|---:|---:|---:|
| cuSolverDx | 5.187%, 3,143.29 | 0.942%, 437.67 | 0.911%, 0.04736 |
| Jacobi | 5.259%, 3,181.71 | 0.954%, 491.04 | 0.927%, 0.04953 |

## Reproduce

Use the Release build with `ENABLE_BENCHMARKS` and `ENABLE_PYTHON` enabled. Point the fast PCA profile at a recording with at least 128 full packets. The benchmark overrides timing and sink settings in memory.

```powershell
cmake --build --preset build-Release --target holoflow_python
example/HoloDoppler/.venv/Scripts/python.exe bench/fusion_v2/pca_eigh.py
```

The script prints the run directory under `%LOCALAPPDATA%/Holoflow/studies/v2/pca-eigh`. It stores the profile, source and binary hashes, kernel names, per-input checks, timing samples, image differences, logs, packet counts and recommendation. A Jacobi capture failure restricts it to ordinary standalone timing. Only validated graph paths enter the pipeline comparison.
