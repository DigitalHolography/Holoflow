# FP32 PCA transform order on the RTX 3090

Temporal-first PCA reached **2,902 packets/s**, up 44.85% from spatial-first for 32 camera frames and 16 retained components. The final corrected output differed by 0.61% relative L2. The fast PCA profile selects temporal-first. Use `pipeline.temporal_analysis.transform_order: spatial_first` to reproduce the earlier order.

## Why the order can change

Write the sensor packet as a real matrix X with pixels in rows and time in columns. The current spatial operator F applies a common unit-magnitude lens, a full spatial FFT, and an optional common unit-magnitude output phase. With no crop or mask, FᴴF = cI. The scalar c is the pixel count with backward normalization and 1 with ortho normalization.

Consequently, (FX)ᴴ(FX) = cXᵀX. The uncentered Gram matrices have the same eigenvectors in exact arithmetic up to a choice of basis. Given a fixed basis V, (FX)V = F(XV). Magnitudes must still be computed after propagation. A sum of magnitudes is invariant to individual signs or phases, but rotations within a group of closely spaced modes can change it. The weak modes used here are especially sensitive to FP32 roundoff. This study measures differences between implementations without designating one as ground truth.

Spatial-first propagates 32 planes, forms a complex Gram matrix, solves it and fuses projection through magnitude sum. Temporal-first converts U8 frames once to FP32, forms a real Gram matrix, solves it and computes only the selected real projections in component-major order. This reduces the 32-plane PCA input from 40 MiB complex to 20 MiB real. The 16 real projections occupy 10 MiB. All arithmetic uses float32 or complex64.

## Full recording pipeline

Run [pca_order.py](pca_order.py) with the HoloDoppler environment from the repository root. Supply a fresh output directory and a profile pointing to a recording with at least 128 complete packets. The comparison uses the profile's optical parameters, products and postprocessing.

```powershell
example/HoloDoppler/.venv/Scripts/python bench/fusion_v2/pca_order.py build/pca-order --profile example/HoloDoppler/configs/profiles/fast_pca.yaml
```

Four alternating rounds used a 0.5 s warm-up and 1 s unprofiled steady-state window per candidate, CPU-cached looping input, both downloads and discard sinks. The input was 32 × 320 × 512 U8, with components [0,16), 0.486 m propagation, backward normalization, output phase disabled, a 64-packet sliding mean and periodic flat-field correction. Graph compilation is the median runner measurement across the four timed runs, outside the throughput window.

| Order and reduction | Packets/s | Raw frames/s | Gain | Graph compilation |
| --- | ---: | ---: | ---: | ---: |
| Spatial first, generated matmul reduction | 2,003.4 | 64,109 | baseline | 178.9 ms |
| Temporal first, compact magnitudes then sum | 2,763.1 | 88,419 | 37.92% | 188.3 ms |
| Temporal first, atomic FFT store | 2,901.9 | 92,861 | 44.85% | 185.8 ms |

The atomic callback accumulates transformed FFT outputs into one float32 plane, cleared in the same stream before every replay. The FFT still has a complex work buffer. Atomic additions can round differently across replays. The compact path writes one magnitude plane per component and reduces those planes separately. The atomic path was 5.0% faster end to end than the compact path.

A separate finite run compared the same 72 packets and nine full sliding windows. The following differences use the spatial-first output as the denominator. The ranges are for the temporal-first atomic output.

| Product | Range | Relative L2 | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| `pca_sum` | 2,345.51–17,140.14 | 3.4171% | 3,010.83 |
| `pca_sum_avg` | 4,532.15–12,308.64 | 0.6132% | 276.94 |
| `pca_sum_ff` | 0.79155–1.30812 | 0.6105% | 0.03019 |

All outputs were finite and had matching shapes and dtypes. Atomic versus compact temporal-first relative L2 was below 9e-8 for all three products. The selection criteria were a minimum 5% throughput gain over spatial-first, correct component selection, finite output and functional validation. The image differences above are important for comparisons across runs.

## Resident GPU crossover

Run `.venv/Scripts/python bench/fusion_v2/pca_order_gpu.py` from the repository root with the Release study module built. The [resident study](pca_order_gpu.py) saves evidence and timings under `v2/pca-order` in the local archive. Run `20261213T224819Z` used synthetic U8 packets with seeds 17 and 18, a resident complex lens and the v2 CUDA Graph timer. All values are medians of seven interleaved round means in microseconds. The complete resident graph runs from the raw packet through the unshifted magnitude sum in one section. It excludes streaming, postprocessing, transfers and scheduler overlap.

| Retained | Cache | Spatial first | Temporal compact | Temporal atomic |
| ---: | --- | ---: | ---: | ---: |
| 4 | Same | 489.18 | 291.65 | 288.22 |
| 8 | Same | 489.05 | 321.21 | 312.48 |
| 16 | Same | 499.99 | 375.48 | 354.27 |
| 16 | Rotating | 495.91 | 367.60 | 347.66 |
| 16 | Evicted | 496.93 | 371.28 | 352.31 |
| 24 | Same | 500.46 | 422.54 | 388.53 |
| 32 | Same | 547.11 | 479.75 | 430.90 |

Temporal-first won at all tested widths. At 32 components the number of propagated planes is equal, so fewer FFTs explain only part of the improvement.

Isolated same-buffer medians were 86.08 µs for the real Gram matrix including conversion, 144.33 µs for real and 154.62 µs for complex eigendecomposition on the same real-valued matrix, and 43.02 µs for projection onto 16 components. With identical projected input, Fresnel plus sum took 104.31 µs compact and 83.39 µs atomic. Rotating times were 103.80 and 84.55 µs, and evicted times were 102.96 and 83.03 µs.
