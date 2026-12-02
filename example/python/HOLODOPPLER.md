# HoloDoppler operator audit

Frames and complex fields use `(time, y, x)`, pitches are `(y, x)`, and physical sampling rates are in Hz. Frame ranges are half-open. The audit compares the original Holoflow demo with the numerical products of [HoloDoppler `cleaning` at `75de9fd`](https://github.com/DigitalHolography/HoloDoppler/tree/75de9fd8e6871c7a7a64dcfafa495ee40c5ea2c5).

| Pipeline | High-level stages and Holoflow gaps |
| --- | --- |
| `fast` | Fresnel complex field → orthonormal temporal FFT and signed spectral moments, or ascending PCA magnitude sum → disjoint group mean → spatial shift → divisive Gaussian flat-field. The legacy demo projects real input before Fresnel, takes a component mean, and uses overlapping postprocessing averages. Fast also needs first-group autofocus and a fixed first-product registration reference. |
| `default` | Spatial filtering and optional wavefront correction → Fresnel, angular spectrum, or scalable angular spectrum → global or local SVD → FFT or Welch PSD → spectral maps, directions, bands, and diagnostics → optional translation and affine ECC. Holoflow has Fresnel and angular spectrum tasks, `origin/feat/svd-filter` has local PCA, and the production registration task uses a different preprocessing and smoothing contract. |
| `lsci` | Complete overlapping or gapped windows → joint space–time population moments → `STD`, `MEAN`, and a percentile-clipped `RATIO`. The `feat/contrast-pipeline` CUDA task provides contrast kernels with a different output and padding interface. `origin/feat/MESI-REMI` builds on those kernels. |
| `pca_accumulation` | Propagate each packet → PCA magnitude sum per packet → average complete packet groups → divisive flat-field and optional fixed-reference registration. The legacy PCA path projects unpropagated real samples. |
| `sliding_shack_hartmann` | Form subaperture PCA or spectral maps, sum the available rolling history, solve shifts and fit phase, then correct the current batch. The demo already composes a tiled sensor, graph-Laplacian slope recovery, and a Zernike solve, with its own averaging/discard, correlation, and geometry conventions. |
| `split_apertures` | Reconstruct the four pupil crops with phase-offset correction, evaluate cross-aperture products and PCA, and combine quadrant power into `QSum_moment0` and `J0_moment0`. Reuse FFT, slicing and phase operations, with dedicated quadrant geometry and output composition. |

## Array primitives

| Primitive | Reuse or extension |
| --- | --- |
| Temporal `fft` and `ifft` | Bind the existing axis-aware `holonp::FFTFactory`, including orthonormal scaling. |
| PCA and SVD rejection | Reuse complex matrix multiplication, conjugation, slicing, and projection. Extend the existing real-only `eigh` task to complex Hermitian matrices for propagated fields. |
| Spatial Gaussian and uniform filters | Compose separable kernels and add the needed boundary rules. The demo's subtractive flat-field uses different edge and large-sigma behavior. |
| Frequency masks, reductions, and statistics | Compose static bin indices with `take`, existing sum/mean, and broadcast arithmetic. Add cumulative sums, percentile, and missing unary math for spectral statistics. The LSCI graph uses axis-wise means and the native radix-sort clipping task for full-image percentiles. |
| Registration and resize | Reuse correlation and shift primitives where their reference and interpolation conventions agree. Add fixed reference state, subpixel and Fourier translation, bilinear affine warping, and affine ECC. |
| Scheduling and output | `BatchQueue` covers aligned windows. General scheduling needs arbitrary sample stride, output stride, and complete-group tail handling. Scientific output keeps native floating-point products and optional diagnostics. |

The traced moment calculation generates its weights from the FFT bins, sampling rate, and selected intervals. Gaussian flat-field correction shares one generated weight tensor across both axes when their settings match. Holoflow evaluates these constant subgraphs once per scheduler.

## Run a profile

```
uv run --group examples hf-demo example/python/profiles/fast_fft.yaml --input D:\recording.holo --preview
uv run --group examples hf-demo example/python/profiles/fast_fft.yaml --input D:\recording.holo --benchmark
```

`input.path` and `output.path` are relative to the YAML file. `--input` resolves relative to the current directory. Set the recording's optical parameters and `input.sampling_hz` explicitly. Most benchmark presets use the first 2,048 frames. `input.end_frame: null` uses the full recording, as in the Fast FFT export preset. Set an explicit end frame for a short performance measurement.

[`holography_doppler.yaml`](holography_doppler.yaml) shows the extended configuration with frequency bands, optical controls, SVD, Welch, wavefront processing, registration, and product selection.

`input.batch_size` tunes reads on aligned graphs. `time.window_frames` determines the number of frames in one processing window, `time.stride_frames` advances the window in recording frames, and `input.frame_step` specifies decimation within the window. `time.accumulation` is the number of complete packets per result for Fast and PCA accumulation. YAMLs without `pipeline` use the original demo.

Use `execution.backend: numpy` to run a host reference or `cuda` to require device tracing. The default `auto` selects a device graph for supported variants. Adaptive and local SVD, affine ECC, and some wavefront and diagnostic variants use host processing. Fixed-reference translation runs on CUDA in finite Fast and PCA-accumulation profiles. Looping registration uses the host path because the prequeued CUDA graph failed on extended playback of the test recording. The benchmark report identifies the selected backend. Scientific profile outputs are named arrays in Python when `output.collect` is enabled. `viewer.enabled` opens the profile's primary map.

```yaml
output:
  path: output.h5
  format: hdf5
  products: [moment0, moment1, moment2, moment0ff]
  compression: 0
  time_projections:
    moment0ff: [h5, png]
```

Install HDF5 support with `uv sync --inexact --group examples --group hdf5`. Use `format: numpy` and a `.npz` destination for a NumPy archive. HDF5 stores a dataset per product and file attributes for the profile, resolved configuration, and output cadence. Existing destinations are protected. The headless benchmark omits viewer collection and export.

`output.time_projections` averages rendered groups over the selected range. Set `registration.enabled: true` to align the groups before averaging. The example saves the numerical mean as `moment0ff_time_projection` in the archive and a grayscale preview as `output_moment0ff_time_projection.png` next to it.

Finite, uncompressed CUDA Fast exports compile one graph for the full selected frame range and stream its output to HDF5 in bounded batches, including fixed-reference translation registration. The direct export path applies when wavefront correction and viewing are disabled. A device queue sized by `queues.output_images` holds complete product groups before the device-to-host copy. The transfer and HDF5 writer can make progress while the GPU processes later groups. `input.load_kind: live` reads the recording as the graph needs it and fits a one-pass export. Use cached input for repeated compute benchmarks.

The fused Fast FFT path packs selected frequency bands in the cuFFT power store callback and applies the guarded flat-field divide in the second Gaussian pass. Registration uses a dot product for the ROI mean. Its cuFFT load callbacks center and mask the moving image, form the reference cross-spectrum, and multiply each map spectrum by one shared phase ramp. The inverse FFT store callbacks write normalized real or magnitude output. When cuFFT rejects a callback plan, separate CUDA kernels perform the same operations. Band packing and the registration dot product can change floating-point summation order. Use `--no-fusion` to compare with the full-spectrum reduction and the separate operations.

```
uv run --group examples --group hdf5 hf-demo example/python/holography_doppler.yaml --input D:\recording.holo
```

## Isolated performance measurements

- Start with `fast_fft`, `fast_pca`, and `lsci`. Use `fast_svd`, `fast_accumulation`, `fast_autofocus`, `fast_registration`, `welch`, and `sliding_shack_hartmann` to isolate the corresponding stages.
- Compare the same range and cache mode with the default fusion setting and `--no-fusion`. Collect five quiet repetitions in alternating order and report median and range. Use `execution.warmup_seconds: 0` for short finite cases and the default warm-up for steady looping measurements.
- Compare `cpu_cached` or `gpu_cached` compute with `live` reads over the same file region. Time a read-only pass over that byte range and record the page-cache state. Record export time independently of headless compute.
- Record CI runner activity and CPU, disk, and GPU activity during the measurements. Flag samples that overlap jobs and repeat during a quiet interval. Collect compiled graphs and Nsight Systems traces in separate diagnostics runs.

### RTX 5090 results

The paired runs looped over the first 2,048 frames of a 320 × 512 uint8 recording from the same CPU cache, with 0.75 seconds of warm-up and a two-second steady measurement. Each result is the median and range from five runs with no observed active CI worker. The rates count input frames per second.

| Case | Fusion off | Fusion on | Median change |
| --- | ---: | ---: | ---: |
| `fast_fft` | 98,770 (98,147–99,885) | 118,407 (115,480–118,509) | +19.9% |
| `fast_pca` | 51,327 (50,268–51,706) | 56,218 (55,573–56,569) | +9.5% |

The fused FFT profile reached 27,099 input frames/s in one quiet live-read run. A separate read-only probe over the same byte range reached a median of 25,856 input frames/s (3.95 GiB/s) over five warm Windows page-cache reads. The signed SVD and four-packet FFT accumulation profiles reached 34,103 and 152,482 input frames/s respectively in single quiet CPU-cached runs. LSCI reached a median of 66,168 input frames/s (65,667–66,866) in three quiet CPU-cached runs.

With axis-wise spectrum means, three quiet CPU-cached runs measured 81,064 input frames/s (80,866–82,832) for `default` and 63,148 (63,057–64,752) for `welch`. The initial implementation measured about 1,200 input frames/s in a quiet run of each case. The CI worker returned during the final registration measurements, so those rates are excluded.

On a full 25 GiB recording with 163,840 input frames, the staged HDF5 export took 41.5 seconds with CPU-cached input and 33.6 seconds with live input. The previous live exporter compiled 20 graphs and took 11.9 and 12.5 seconds in two runs. The current live exporter compiled one graph and took 7.0 and 10.2 seconds. CI and build activity varied across these runs. Each export produced 2,560 images per product and about 6.25 GiB across four float32 datasets.

With 256-frame windows on the same recording, adding the device queue lowered the median full live export time from 7.12 to 6.26 seconds across three paired runs. On a 65,536-frame CPU-cached slice, the median time from graph start through the final HDF5 write fell from 1.12 to 0.86 seconds, excluding preload. No CI worker was observed during these pairs.

Finite FFT traces captured 494 kernel executions and 335,545,156 host-to-device bytes in both configurations. The fused graph moved Fresnel preconditioning into the FFT callback and used cuFFT's runtime-compiled kernel on the 320-point axis. The trace recorded 1,517 CUDA runtime calls with fusion off and 1,466 with it on. The separate looping runs supply the throughput figures above.

The numerical checks compared all six profiles on fixtures against the pinned reference and compared the traced device paths against NumPy. Additional sensor tests matched subaperture intensity to within 1.3e-6 of the reference peak. On synthetic inputs with ambiguous correlation peaks, small intensity differences could change the fitted Shack–Hartmann phase substantially.
