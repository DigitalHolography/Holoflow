# Fast PCA on the RTX 3090

The Gram matrix, Fresnel propagation and eigensolver accounted for **76.2% of summed CUDA kernel time**. Start with Fresnel output normalization and Gram formation. The current projection and flat-field kernels rank lower.

## Capture and attribution

This 2026-12-13 study used the Release build, driver 621.47, Nsight Systems 2026.5.1 and the first 128 complete packets of `260108_test.holo` in a continuous CPU cache. Each packet contained 32 U8 images of 320 × 512 pixels. The run used 16 PCA components, a 64-image sliding mean, periodic FFT correction at σ = 35 px and cooperative fusion. Both host downloads stayed active. Native sinks discarded the outputs. HDF5 and Perfetto were off.

The standard CUDA capture supplies timings. A second capture used NVTX graph construction ranges to identify the original task behind each instantiated graph node. Matches across captures required the same stream, graph slot and full kernel name. The asynchronous average has a distinct kernel name. The 48 launch positions accounted for all 231,895 launches across 41 kernel names. The compiled section diagnostics recorded zero pointer or tuple misses.

The CUDA GPU Time Utilization Heatmap averaged **95.1%** across 60 bins. It measures the time with at least one kernel running. Hardware resource saturation remains unverified. The longest kernel-free gap was 0.746 ms. The 3.014 s kernel timeline contained 6.248 s of summed kernel durations because streams overlap. The table divides by 4,831 projection launches, with slight boundary differences from packets in flight.

| Task | Kernel time | Share | µs/packet | Calls/packet |
| --- | ---: | ---: | ---: | ---: |
| PCA Gram matrix, node 18 | 1,996 ms | 31.95% | 413.2 | 3 |
| Fresnel propagation, node 14 | 1,693 ms | 27.10% | 350.4 | 4 |
| PCA eigensolver | 1,074 ms | 17.19% | 222.3 | 29 |
| Flat-field FFT, mask and division | 451 ms | 7.22% | 93.4 | 6 |
| FFT shift, node 26 | 361 ms | 5.78% | 74.8 | 1 |
| Projection, magnitude and sum, node 24 | 349 ms | 5.59% | 72.2 | 1 |
| Pack averaged outputs | 174 ms | 2.78% | 36.0 | 2 |
| Copy before averaging | 88 ms | 1.41% | 18.2 | 1 |
| Sliding average update | 62 ms | 1.00% | 12.9 | 1 |

Transfers were separate. Uploads accumulated 1.020 s, downloads 0.426 s and device copies 0.112 s. The trace also recorded 10.7 million host `cudaEventQuery` calls. Their 5.87 s across threads includes concurrent polling. A scheduling change needs a separate throughput comparison.

Nsight used CUDA 13.4 tracing libraries for the 13.5 driver API and disabled CPU context-switch tracing without administrator access. The standard and NVTX traces recorded approximately 1,603 and 1,616 projections/s, respectively. Separate unprofiled 3 s windows delivered 1,575 and 1,681 output packets/s. Run variation exceeds the apparent profiling difference.

## Short comparisons and priorities

The first comparison alternated order over four rounds with 0.4 s warm-up and 0.9 s timed windows. Correctness used a separate 72-packet recording with all three outputs. Each pixel had a tolerance of 2e-4 times its magnitude plus 1e-5 times its plane's absolute peak.

1. **Keep normalization after the FFT.** The standalone `scale_kernel` accumulated 534 ms, or 8.54% of kernel time. Moving the factor into the constant lens raised median throughput from 1,611 to 1,969 packets/s but failed validation. Relative L2 error was 1.99e-7 on the first complex field, 2.46% on PCA magnitude sums and 0.438% after correction. A second baseline reproduced all outputs exactly. Test a cuFFT store callback applying the same FP32 scale to the completed transform and validate downstream PCA before adoption.
2. **Benchmark Gram formation next.** `ampere_cgemm_32x32_cn` alone accumulated 1.825 s, with a 361 µs median. Compare cuBLAS choices and split-K reduction for the 32 × 163840 complex64 input. Include a Hermitian candidate if its triangle and layout match the eigensolver. Check downstream results and concurrent pipeline throughput. Use Nsight Compute for kernel-internal causes.
3. **Investigate the 32 × 32 eigensolver after Gram.** Its 29 launches per packet run on a separate stream. Compare solver choices with identical eigenvalue ordering and precision, including near-degenerate cases. Evaluate whether the solver delays projection before optimizing its individual kernels.
4. **Defer shift and copy changes.** Shift mean time was 74.8 µs but its median was 11.8 µs. A roll produced bitwise identical outputs. A first 3.8% median-rate gain disappeared in six paired repeats, with 1,694 packets/s for baseline and 1,687 for roll. Bypassing the copy failed graph compilation because the queue and average would both own storage 44. There is no timing claim for that variant.

## Reproduce from the repository root

Use the existing Release bindings and HoloDoppler environment. To reproduce these numbers use a copy of the configured fast PCA profile with a local input path and `pipeline.propagation.normalization: ortho`. The current `backward` profile already omits scaling and skips the lens comparison. Choose a fresh directory. The capture script writes independent YAML snapshots there and preserves the source profile. It uses the profile's timing settings, 2 s warm-up and 3 s capture in this run.

```powershell
$out = "build/hd-fusion-check/nsys-pca-3090"
$py = "example/HoloDoppler/.venv/Scripts/python.exe"
$bench = "bench/fusion_v2"
& $py "$bench/nsys_pca.py" $out --profile example/HoloDoppler/configs/profiles/fast_pca.yaml
& $py "$bench/nsys_pca_compare.py" $out --rounds 4
& $py "$bench/nsys_pca_compare.py" $out --rounds 6 --variants roll --label repeat
& $py "$bench/nsys_pca_report.py" $out --collect $nsysPython $skillCli
```

Set `NSYS_PATH` in the environment and `$nsysPython` to the CLI and interpreter returned by the installed Nsight Systems skill bootstrap. Set `$skillCli` to that skill's `scripts/nsys_skill_cli.py`. The report uses the bundled evidence commands and the installed CUDA GPU Time Utilization Heatmap recipe. Omit `--collect` and its values to render again from existing evidence. Open `index.html` in the study directory for expandable task rows, kernel distributions, transfer timings, comparisons, CSVs and links to both native reports.
