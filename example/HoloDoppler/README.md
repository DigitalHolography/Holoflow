# HoloDoppler

HoloDoppler reconstructs Doppler images and [orthogonal OCT views](#reconstruct-oct-views) from hologram recordings. Start with [`build_pipeline` in pipeline.py](holodoppler/pipeline.py) to follow a packet of sensor frames `(time, y, x)` from a `.holo` file through GPU reconstruction to the output streams.

Each packet passes through full-frame spatial propagation once. Doppler profiles use Fresnel propagation and can also estimate [computational adaptive optics](#computational-adaptive-optics) from subaperture images. OCT supports angular spectrum and Fresnel propagation.

| Method | Before propagation | Propagated planes | After propagation | Data extraction |
|---|---|---|---|---|
| Temporal-first FFT | Optional SVD, temporal FFT and bin selection | Selected complex frequency planes | — | Moments of Doppler power |
| Spatial-first FFT | Background subtraction for unfiltered, DC-free bands | All frames | Optional SVD and temporal FFT | Moments over selected bins |
| Temporal-first PCA | Project sensor frames | Selected modes | — | Sum mode magnitudes |
| Spatial-first PCA | — | All frames | Project complex fields | Sum mode magnitudes |
| OCT | Temporal FFT | All frequency planes | — | Orthogonal mean magnitude cuts |

## From holograms to GPU execution

1. **Follow the physics.** [Fresnel propagation](holodoppler/computations/spatial_propagation/fresnel.py) multiplies each plane by the input chirp `Qin`, applies a spatial FFT and optionally applies the output phase `Qout`. [Fourier analysis](holodoppler/computations/temporal_analysis/fft.py) measures moments of the Doppler power spectrum at each pixel. [PCA](holodoppler/computations/temporal_analysis/pca.py) sums the magnitudes of selected modes. Projecting before propagation means only those modes need a spatial FFT.
2. **Follow one image.** In [pipeline.py](holodoppler/pipeline.py), `extract_data` produces one image per requested quantity. For example, `pca_sum` sums mode magnitudes within a packet. Then `postprocess` centers the images and can [average successive packets and correct the flat field](holodoppler/computations/postprocessing.py). With averaging enabled, `pca_sum_ff` corrects the averaged image. The `output` stage connects the original and averaged streams to their sinks.
3. **Read the array expressions.** `hnp` is short for `holoflow.numpy`. Holoflow traces `hnp.fft.fft2(samples * Qin, ...)` as two GPU operations, `numpy.multiply` followed by `numpy.fft.fft2`. Tensor operators and methods such as `@`, slicing and `.reshape()` use the same NumPy backend automatically. The [recording helpers](holodoppler/runtime/recording.py) manage transfers, queues and timing.
4. **Inspect the compiled graph.** The [runner](holodoppler/runtime/runner.py) calls `hf.trace(build_pipeline, config, end)` to build the graph, compiles it, then streams packets through it and optionally writes [HDF5](holodoppler/outputs/hdf5.py). [Export both graphs](#export-the-processing-graphs) to compare the array operations with the CUDA execution plan. Look for `Qin` to find the start of the diffraction calculation.

## Run from this directory

The `fast_fft` profile exports graphs and a runtime trace. It needs Graphviz (`dot` on PATH) and a Holoflow build with `ENABLE_PERFETTO=ON`. To run without these tools, set `outputs.export_graphs` and `outputs.export_perfetto` to `false`.

From `example/HoloDoppler`, generate the editor schema and eight reference profiles, then copy one for your recording.

```powershell
uv sync
uv run holodoppler generate
Copy-Item configs/profiles/fast_fft.yaml recording.yaml
```

Set `input.path` and the acquisition parameters in `recording.yaml`. For editor validation, change the first line of this copy to `# yaml-language-server: $schema=schemas/run.schema.json`. Run `uv run holodoppler run recording.yaml`.

The [reference definitions](holodoppler/config/profiles.py) produce `configs/profiles/*.yaml` and the models produce `schemas/run.schema.json`. Git ignores these outputs. Regenerating overwrites them, so keep local changes in a separate file.

The [recording configurations](configs/recordings) preserve the settings used for the fusion studies. They include local drive paths. The FFT and PCA recordings enable Nsight capture, and the OCT recording enables continuous playback. Generation leaves these files intact. Check input and output paths before using them.

The example pins Python 3.14 to match the native extension. The CLI uses the installed Holoflow bindings or discovers the repository's Release build. If the bindings have not been built yet, run these commands once from the repository root in an MSVC developer shell:

```powershell
cmake --preset msvc-multi -DENABLE_PYTHON=ON
cmake --build --preset build-Release
```

Use `uv run holodoppler validate recording.yaml` to validate configuration, `resolve` to print default-populated YAML, and `inspect` to print derived frequencies and cadence. Run `uv run pytest -q` for the tests and `uv run holodoppler generate --check` to verify the generated schema and profiles.

## Configuration

The Pydantic models in `holodoppler.config` define the interface and generate the editor schema and reference profiles. Copy a profile and supply the recording path, sampling frequency, pixel pitch, wavelength and propagation distance for your acquisition. Input format defaults to `auto` and also accepts `holo`. Unknown fields and duplicate YAML keys are rejected.

By default, `input.load_kind: live` reads the file on demand. Queues before and after the host-to-device upload allow disk reads, uploads, and GPU processing to overlap. With `input.load_kind: cpu_cached`, the source preloads the selected frames into host memory and feeds the upload directly.

Each complete packet produces one output after any CAO warmup. At 37 kHz, the 32-frame FFT profile produces 1,156.25 images/s per moment. A 64-frame packet gives 578.125 images/s. Enable `pipeline.propagation.apply_output_phase_offset` to request the unit-magnitude output phase factor. It defaults to false.

Both fast profiles set `pipeline.propagation.normalization: backward` to leave the forward Fresnel FFT unscaled. Compared with the default `ortho`, the field and PCA magnitude sum gain a factor of √(height × width). The FFT moments gain a factor of height × width because they use power.

The temporal FFT has its own normalization. `fast_fft` sets `pipeline.temporal_analysis.normalization: backward` to skip scaling the forward transform. With 32 frames, this multiplies M0, M1, M2 and their sliding means by 32 compared with `ortho`. Set `ortho` to reproduce the previous scale or omit the field to use that default. Adjust fixed display ranges accordingly. Flat-field correction cancels a constant gain in exact arithmetic.

| Profile | Temporal analysis | Available products |
|---|---|---|
| `fast_fft` | FFT with both signs of the 8–16 kHz band | `moment0`, `moment1`, `moment2`, `moment0_ff` |
| `fast_pca` | Magnitude sum over the selected ascending eigenvalue indices, initially [0, 16) | `pca_sum`, `pca_sum_ff` |
| `fast_fft_cao` | Temporal-first FFT with adaptive optics | FFT products and CAO diagnostics |
| `fast_pca_cao` | Temporal-first PCA with adaptive optics | PCA products and CAO diagnostics |
| `oct` | Full 512-frame temporal FFT in native order | `oct_xy`, `oct_xz`, `oct_yz` |
| `oct_cao` | Angular-spectrum OCT with selected-depth adaptive optics | OCT views and pupil diagnostics |
| `oct_cao_depth` | Angular-spectrum OCT with an independent fit per depth window | XY stacks, phase cubes and interactive report |
| `oct_cao_depth_8` | Same OCT scan in 64 independent 8-bin windows | Same products in a separate directory |

The generated `fast_pca` profile exports only `pca_sum`. The [PCA recording](configs/recordings/fast_pca.yaml) also enables sliding averaging and flat-field correction for `pca_sum_ff`.

Select the analysis through `pipeline.temporal_analysis.method`. Export products and scalar figure sources must be available from that analysis. The CLI checks cross-field constraints including packet bounds and product availability. The generated JSON Schema provides structural validation for editors.

## Computational adaptive optics

Copy `configs/profiles/fast_fft_cao.yaml` or `configs/profiles/fast_pca_cao.yaml` after [generation](#run-from-this-directory)
and supply the recording path and acquisition parameters. Both examples use 32-frame packets,
0.490 m propagation and a sliding window of 64 packets. To enable one correction pass on
another temporal-first FFT or PCA profile, add these settings under `pipeline`.

```yaml
cao:
  subapertures: 5
  slope_mode: single_reference
  zernike_modes: [4, 5, 6]
  skip_outside_pupil: true
```

Omit `cao` or set it to null to disable correction. Doppler CAO requires temporal-first
processing and positive Fresnel propagation distance. FFT can also use its optional SVD
filter. See [OCT adaptive optics](#oct-adaptive-optics) for angular-spectrum propagation.

The [sensor](holodoppler/computations/adaptive_optics/__init__.py) splits the selected
frequency planes or modes after spatial filtering into non-overlapping tiles with a
common Fresnel phase reference. Tile dimensions are the full height and width divided
by `subapertures`, rounded down, with at least two pixels along each axis. Only complete
tiles participate in the measurement. For 320 × 512 pixels, a 5 × 5 grid uses 64 × 102
tiles and leaves two columns outside the measurement. The correction covers all pixels.

Each tile image averages the magnitudes of its spatial FFTs over temporal planes.
The sensor then averages successive packets and centers each image. The
[slope fit](holodoppler/computations/adaptive_optics/slopes.py) uses tapered phase
correlation with periodic subpixel peak refinement. `single_reference` compares each
active tile with the center of an odd grid. `full_pairwise` compares every pair of
active tiles and solves for zero-mean slopes on the complete graph. It accepts even
grids. Each correlation FFT processes at most 256 pairs. The graph combines the
two-component displacements with a table of incident edges and their signs, whose
size grows quadratically with the active tile count. HoloVibes supplies the fixed pupil geometry
and regularized projection. Choose unique Noll indices 2 through 10. Tip and tilt
(2 and 3) are zero under the zero-mean convention.

The fitted phase multiplies each delayed plane by `exp(-1j * correction_gain * phase)` before full-frame
propagation. Sensor images receive no flat-field correction. The usual `_ff` correction
applies to reconstructed images only.

### CAO timing and diagnostics

Let W be `postprocessing.sliding_average.window_size`, or 1 when averaging is disabled.
The first complete estimate uses packets 0 through W−1 and corrects packet ⌊W/2⌋
(the later center for even W). Each new packet advances the estimate by one.
For N complete input packets there are max(0, N−W+1) corrected images.
Image averaging discards the first D corrected images according to `discard_first`,
then produces max(0, N−2W+2−D) complete means. With W = 64 and D = 0, 4,096 frames
give 128 packets, 65 corrected images and two means. The first corrected packet starts
1,024 frames after `input.first_frame`. The archive records the requested start and
each nonempty dataset records its own `first_frame`.

Select diagnostics through `outputs.products`. Both examples include all three.
They use float32 at the corrected packet cadence, without a second average.

| Product | Dimensions after time | Values |
|---|---|---|
| `cao_coefficients` | modes | Radians in archive `zernike_modes` order |
| `cao_phase` | height, width | Unwrapped phase in radians |
| `cao_shack_hartmann` | grid rows, grid columns, tile height, tile width | Centered sensor images |

Omit diagnostics to reduce transfers or use `uint8_ranges` in continuous playback.
Short recordings yield empty datasets for products without complete windows.

### Reconstruct OCT views

The [generated](#run-from-this-directory) OCT profile uses `D:\OCT_20201023_155140_8b.holo`, 50 kHz, 12 µm sensor pitch, 852 nm wavelength and +2 mm propagation. Run it from this directory.

```powershell
uv run holodoppler run configs/profiles/oct.yaml
```

The unscaled temporal FFT retains all bins, including DC and both frequency signs. Each packet yields a complex volume `(z, y, x)`. Here `z` indexes native FFT bins. Converting these bins to physical depth would require additional calibration. Angular spectrum preserves the sensor coordinates. Fresnel centers the two spatial axes before slicing.

Edit `pipeline.cuts` to choose the slabs and `outputs.products` to select any subset of the views. Following Holovibes 14.16.4, each interval includes both `start` and `start + width`. A width of zero selects one sample. The GPU averages magnitudes along the selected axis and downloads only the requested images.

| Product | Profile interval (inclusive) | HDF5 axes |
|---|---|---|
| `oct_xy` | z = 66…82 | (packet, y, x) |
| `oct_xz` | y = 155…171 | (packet, z, x) |
| `oct_yz` | x = 208…224 | (packet, y, z) |

With the example recording, 13,312 frames yield 26 complete volumes. The three float32 view datasets occupy 78 MiB in total before HDF5 metadata.

### OCT adaptive optics

```powershell
uv run holodoppler run configs/profiles/oct_cao.yaml
```

The generated `oct_cao.yaml` profile saves raw float32 views in
`<recording-stem>_oct_cao.h5`. Graph and Perfetto artifacts use a separate
`<recording-stem>_oct_cao` directory. Each complete volume yields one measurement with
no inter-volume averaging or delay. The [pupil estimator](holodoppler/computations/adaptive_optics/pupil.py)
centers the filtered angular-spectrum pupil and divides its central 511 x 511 samples
into 7 x 7 tiles. It averages inverse FFT magnitudes over the 17 bins in `cuts.z`,
then estimates a common phase for those bins. The phase uses the spatial-frequency
pitch and the center and radius of the covered grid. The inverse FFT reverses the
sign of the displacement-to-phase-gradient conversion relative to Fresnel CAO.
Only the selected bins receive the correction. Keep `postprocessing.contrast: null`
to compare other XZ and YZ depths without changes from percentile clipping.

These `pipeline.cao` controls are shared with Doppler.

* `correlation_roi.pattern` selects `cosine` (default) or `box`. The centered
  radius is relative to each tile axis. Cosine defaults to 0.9 and tapers less
  at larger radii. Box uses uniform weights within the ROI, covering the whole
  tile at 0.5. Both subtract the mean within the ROI.
* `slope_mode: full_pairwise` supports optional [TranSync](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9f53d83ec0691550f7d2507d57f4f5a2-Abstract.html).
  Set `transync.enabled: false` for ordinary least squares or before selecting
  `single_reference`. TranSync tests both coordinates together against a decreasing
  residual threshold, reconsiders every pair each iteration, and retains the last
  connected fit. The initial threshold is the largest residual in tile pixels.
  `c` controls decay, `min_threshold` the stopping threshold and `max_iterations`
  the number of traced updates.
* `correction_gain` sets the signed multiplier in `exp(-1j * correction_gain * phase)`.
  Use 0 for measurement only, 1 for the standard correction and -1 for reversed sign.
  The exported phase and coefficients are measured before the gain.

The archive records `cao_z_start` (inclusive), `cao_z_stop` (exclusive) and the resolved
configuration. `cao_phase` is in centered pupil order. `cao_shack_hartmann` stores
tile magnitudes in native spatial order. The extra OCT products use the same packet axis.

| Product | Dimensions after time | Values |
|---|---|---|
| `cao_coefficients_unfiltered` | modes | Radians before TranSync |
| `cao_shifts` | pairs, 2 | Measured (x, y) shifts in tile pixels |
| `cao_correlation_peaks` | pairs | Peak correlation values before subpixel refinement |
| `cao_pair_residuals` | pairs | Final Euclidean residual in tile pixels |
| `cao_pair_retained` | pairs | 1 for accepted pairs, 0 otherwise |

The static uint32 table `cao_pair_indices` maps each pair to moving and reference
tiles in row-major grid order. Center-reference mode includes the center self-pair.

#### Recording-specific calibration

A NumPy study on `OCT_20201023_155140_8b.holo` evaluated 144 combinations on volumes
0, 3, 6, 9, 12, 16, 20 and 25. It compared grids of 3, 5 and 7, box radii 0.4 and 0.5,
cosine radii 0.9 and 1.5, center, full and robust pairwise fits, and gains of both signs
at magnitudes 0.5 and 1. The score combined median XY contrast (standard deviation
divided by mean) and mean squared gradient energy ratios to the uncorrected views
by geometric mean, weighting the Gaussian-smoothed gradient twice (sigma 1.25 pixels).

The selected 7 x 7 full box with TranSync and gain -1 improved both gradient metrics
on all 18 held-out volumes. Median changes were +0.16% for contrast, +6.16% for gradient
energy and +4.49% for smoothed gradient energy. Ordinary pairwise fitting with the same
geometry and gain gave +0.77% and -0.99% for the two gradient metrics. TranSync retained
90.3% of pairs and reduced the median residual from 1.22 to 0.41 tile pixels.
This sign is specific to the experiment. Higher gradient energy can include noise,
so validate optical quality and gain on each recording.

### Estimate phase along depth

Run the generated `oct_cao_depth.yaml` from this directory.

```powershell
uv run holodoppler run configs/profiles/oct_cao_depth.yaml
```

The profile keeps the selected-cut experiment's pupil, TranSync and gain settings.
Its `pipeline.depth_scan` replaces `cuts` and uses the entire unshifted temporal FFT.

```yaml
depth_scan:
  start: 0
  stop: 512
  window_size: 16
  min_feature_fraction: 0.25
  min_retained_fraction: 0.5
  report_html: true
```

The half-open interval `[start, stop)` must contain whole windows. The GPU splits
each volume into consecutive groups of `window_size` bins (0–15, 16–31, …, 496–511)
and replays the same estimator on each group. It reassembles the results before
download, preserving the original volume and frame indices. Depth is in FFT bins.
Converting these to physical distances requires recording-specific calibration.

The archive `<recording-stem>_oct_cao_depth.h5` stores `cao_depth_windows` as
inclusive starts and exclusive stops. Each measured product gains a window axis
after the volume axis. The phase cube uses `[volume, window, y, x]` and coefficients
use `[volume, window, mode]` in the configured Noll order. Each XY image averages
the field magnitudes within one window. Use the single-cut profile for XZ and YZ.

#### Screen weak windows

Each scan always exports three values for every volume and depth window.

* `cao_feature_fraction` is the fraction of correlation peaks above
  `min(0.9, 4.5 / sqrt(tile_height * tile_width))`. The heuristic compares
  peaks with a random-phase noise scale and caps the cutoff for small tiles.
* `cao_retained_fraction` is the fraction of pairs retained by TranSync, or 1
  when it is off. Both fractions exclude any self-correlation.
* `cao_valid` is 1 when both fractions meet their configured minima. Setting
  either minimum to 0 disables that check.

For rejected windows `oct_xy` equals `oct_xy_raw`, and `cao_phase` and
`cao_coefficients` are zero. The archive preserves `cao_coefficients_measured`
before rejection and `cao_coefficients_unfiltered` before TranSync. Keep these
alongside the pair diagnostics when tuning the thresholds. Passing the screen
indicates consistent measurements and does not guarantee image improvement.

#### Inspect the report

Open `<recording-stem>_oct_cao_depth/comparison.html` locally. Keep its
`previews` directory alongside the HTML. Move the volume and depth sliders,
or click a coefficient curve to inspect the corresponding XY images and
centered pupil phase. Toggle modes, zoom near the selected depth or overlay
the per-depth median of accepted volumes. Amber intervals mark rejected
windows for the selected volume. XY previews share a scale for each comparison.

Automatic reporting requires finite HDF5 output with `oct_xy_raw`, `oct_xy`,
`cao_phase` and `cao_coefficients`. To regenerate the report without another GPU run,
pass the existing archive to `uv run holodoppler depth-report recording_oct_cao_depth.h5`.

### Compare window width, gain and defocus

The generated 8-bin profile `oct_cao_depth_8.yaml` halves the averaging
interval and keeps the full 512-bin scan. Run it on its own with
`uv run holodoppler run configs/profiles/oct_cao_depth_8.yaml`.
The [offline study](holodoppler/outputs/depth_study.py) compares both widths
on the 26 complete volumes of `D:\OCT_20201023_155140_8b.holo`.
From this directory, run the stages in order.

```powershell
uv run python -m holodoppler.outputs.depth_study acquire
uv run python -m holodoppler.outputs.depth_study train
uv run python -m holodoppler.outputs.depth_study evaluate
uv run python -m holodoppler.outputs.depth_study render
```

By default the study writes under
`D:\holoflow_holodoppler_out\OCT_20201023_155140_8b_oct_cao_depth_experiments`.
Pass the same `--root PATH` at each stage to change this directory. Only
`acquire` needs the Holoflow bindings and GPU. It runs the existing estimator
at 0, 1, 2, 3 and 4 mm, saving each archive under `w<bins>_d<mm>`. It reuses
compatible archives, including the original 16-bin reference one level up
when `w16_d2` is absent. Only the two nominal runs need XY and phase stacks.
Allow about 8 GB for all ten archives and additional space for previews.
The NumPy training and evaluation passes recompute many inverse FFTs and can
take substantially longer than acquisition. Rerunning these stages replaces
the corresponding study products. Use a fresh directory to preserve an earlier fit.

Open `study.html` beside `study_previews` and `summary.json`. The sliders select
volume, native depth interval and distance relative to 2 mm. All four XY panels
use a common linear scale from the nominal raw view for that volume and interval.
The previews average 2 × 2 pixels. Measurements use the full 512 × 512 images.
Amber gaps indicate failed reliability checks. The measured fits remain available
in `metrics.h5`, with zero correction and raw XY for rejected windows.

#### Compare the estimates

At each distance, compare two consecutive 8-bin fits to the corresponding
16-bin fit only where all three pass screening. Recombine the two corrected
mean magnitudes with equal weights **before** scoring. The matched table shows
the median paired percentage changes relative to raw and the direct change
from the wide view to the recombined view. Temporal stability is the median
across depths of the population standard deviation of each fitted mode over
accepted evaluation volumes, requiring two or more observations per depth.

#### Fit gains at 2 mm

Training uses only volumes 0, 3, 6, 9, 12, 16, 21 and 25. The other 18 are held
out of gain fitting. Volume 20, a duplicate of 19, contributed to the earlier
selected-cut choice of the 7 × 7 sensor and box ROI. This split measures gain
transfer within this recording. It cannot establish independent sensor selection
or transfer to new recordings. A second summary under `excluding_19_20` in
`summary.json` omits both duplicates from evaluation with the same frozen fit.

For each depth with at least three accepted training volumes, sweep gains from
−2 to +2 in steps of 0.25. The objective is the mean log ratio of smoothed
gradient energy to raw, with a penalty of 0.005 times the squared gain change
between adjacent supported depths. Dynamic programming stops at unsupported
depths. There is no interpolation across gaps.

* `raw` and `legacy` use gains 0 and −1.
* `scalar` learns one gain for all three modes.
* `split` first fits a Z4 gain with Z5 and Z6 disabled, then holds it fixed
  while fitting a shared Z5 and Z6 gain.
* `debiased` repeats that search after subtracting the projected **nominal**
  2 mm Z4 coefficient at every distance.
* `selected` chooses the best of the three learned candidates per depth using
  training scores. Every learned candidate falls back to raw without a positive
  training improvement or sufficient support.

`calibration.yaml` stores the gains separately from the measurements. In each
width table, rows follow native window order. `selected` indexes `policies`
and `gains_z4_z56` follows `candidates`. Evaluation freezes this calibration,
uses each current fit independently and embeds the calibration in `metrics.h5`.
The online pipeline and original archives remain unchanged.

#### Recover a known offset

The exact angular-spectrum phase per millimetre projects to about −1.33665 rad
of Z4 on the illuminated unit disk. The fit includes piston, tip, tilt, Z4,
Z5 and Z6, using the 511-sample pupil center and radius. The differential view
subtracts the measured change in all three modes with
`exp(-1j * phase(measured_d - measured_2mm))`. It needs both measurements
to pass. The independent calibrated view uses only the fit at the selected
distance. The nominal image is a reference for recovery of an injected offset.
Its own optical quality is unknown.

`summary.json` reports slopes through zero over paired offsets, median absolute
mode residuals, and XY error relative to nominal as the L2 norm of the
difference divided by the nominal L2 norm. Recovery is `1 - after / before`
when the initial error is positive. A separate exact inverse transfer checks
the reconstruction. Its error, nominal archive agreement and raw recombination
error must each stay below 1e-4.

The `w8` and `w16` groups in `metrics.h5` index scores by distance, volume,
window, policy and metric. The first three metrics are standard deviation
divided by mean, mean squared gradient magnitude, and the same gradient
after Gaussian smoothing (σ 1.25 pixels, radius 5). Differences and smoothing
use periodic boundaries. Two additional columns divide the gradient energies
by squared mean intensity. The summary includes paired median changes on
valid support and changes including raw fallbacks. A higher focus score may
also reflect noise.

### Adjust OCT contrast

The OCT profile clips the two side views for display and keeps XY raw. Edit the following block under `pipeline` to change the selection and limits.

```yaml
pipeline:
  postprocessing:
    contrast:
      method: percentile
      range: [0.5, 99.5]
      scope: whole_recording
      products: [oct_xz, oct_yz]
```

For each listed view present in `outputs.products`, HoloDoppler computes the two percentiles over all pixels and packets in that dataset. It clips values outside these limits and preserves the original float32 magnitude scale. Each affected dataset records the requested `percentiles` and the resulting `display_limits` as attributes.

Clipping runs once at the end of a finite HDF5 export, before the archive is published. It uses host memory for one view across the recording at a time. Continuous playback and runs without HDF5 skip this step. When any exported view uses contrast, the archive is named `<recording-stem>_display.h5`. Omit `contrast`, set it to `null` or select only unaffected views to save raw magnitudes in `<recording-stem>.h5`.

### Filter before propagation

Add `filter2d` under `pipeline` for either OCT or Doppler. Omit the field or use `null` to disable filtering.

```yaml
pipeline:
  filter2d: {inner_radius: 40, outer_radius: 362}
  propagation: {method: angular_spectrum, distance_m: 0.002}
```

The [radial mask](holodoppler/computations/spatial_propagation/filter2d.py) passes spatial FFT bins at radii `inner_radius ≤ r < outer_radius`. The [angular spectrum calculation](holodoppler/computations/spatial_propagation/angular_spectrum.py) multiplies the mask into its phase transfer function once, sharing one forward and one inverse spatial FFT per plane. As in Holovibes, the propagation phase clamps a negative square-root argument to zero. Evanescent bins inside the passband therefore have unit gain and zero phase.

With `method: fresnel`, filtering completes before the Fresnel chirp. Both SVD orders apply Filter2D to sensor frames after optional temporal centering, before spatial mean removal and covariance estimation. For PCA, temporal-first filters the selected modes while spatial-first filters each sensor frame. The mask can change the PCA basis, so those two results can differ.

### Select a Doppler band

```yaml
pipeline:
  temporal_analysis:
    method: fft
    transform_order: temporal_first
    normalization: backward
    frequency_selection:
      method: absolute_hz
      ranges: [[8000, 16000]]
```

`absolute_hz` selects bins with **8,000 ≤ |f| ≤ 16,000 Hz** in this example. Each range must lie between zero and Nyquist. Overlapping ranges count each bin once. Run `uv run holodoppler inspect recording.yaml` to see the selected indices and signed frequencies.

At 37 kHz with 32 frames, bins are 1,156.25 Hz apart. The band selects 14 bins with magnitudes from 8,093.75 to 15,031.25 Hz. The equivalent index selection is `{method: native_bins, ranges: [[7, 14], [19, 26]]}`. Native intervals exclude the upper endpoint and remain the default when the selection method is omitted.

Temporal-first FFT propagates those 14 complex planes. Spatial-first FFT (the default when `transform_order` is omitted) propagates all 32 frames. When the band excludes DC and SVD is disabled, spatial-first subtracts the first frame from every frame before propagation to reduce floating-point cancellation. This changes only the zero-frequency bin of the unfiltered FFT. It would also change the covariance used for SVD.

Both orders compute power **P = |field|²** after both transforms. The three moments are **M0 = ΣP**, **M1 = ΣfP** and **M2 = Σf²P** over the selected bins. In `fast_fft`, the 64-packet sliding mean feeds the periodic Gaussian flat-field correction for `moment0_ff`.

In [the moment calculation](holodoppler/computations/temporal_analysis/fft.py), `hnp.fft.fftfreq` builds the frequency grid for the original packet length. The same bin selection applies to the grid and the spectrum. The frequency weights retain their sign, including negative Nyquist for even lengths. Holoflow constructs the requested weights once and reuses them across packets. M0 alone needs no frequency weights.

### Reject clutter with SVD

In a copy of `fast_fft`, set `pipeline.temporal_analysis.svd` to reject temporal modes shared across the image. Omit it or use `null` to disable filtering. PCA has its own component selection and does not accept this option.

```yaml
pipeline:
  temporal_analysis:
    method: fft
    transform_order: temporal_first
    normalization: backward
    frequency_selection:
      method: absolute_hz
      ranges: [[8000, 16000]]
    svd:
      mode: number_of_values
      threshold: 4
      remove_dc: true
      remove_spatial_dc: true
      remove_nyquist_modes: true
      nyquist_width_bins: 5.0
      nyquist_energy_fraction: 0.5
```

This example removes the temporal mean at each pixel, then the spatial mean of each reconstructed frame. It rejects the four strongest modes and any additional modes with at least half their spectral power under a Gaussian centered at Nyquist. The Gaussian wraps across the frequency boundary. Its width is a standard deviation in bins. Rejection removes a whole mode, including its contributions inside the Doppler band.

The five [global modes](https://github.com/DigitalHolography/HoloDoppler/blob/a9a225d61b6da27369de0e82ecbddaa34dd25af5/holodoppler/core/filtering.py#L288-L460) default to `threshold: 0` with both mean removals and Nyquist rejection off. A negative threshold bypasses all three options and the mode rejection. The adaptive modes ignore a nonnegative threshold. For these modes, each probability p is a nonnegative covariance eigenvalue divided by the total nonnegative energy. Zero total energy gives an adaptive count of zero.

| Mode | Rejection rule |
|---|---|
| `number_of_values` | Remove the leading `int(threshold)` modes, up to the packet length. |
| `amplitude_threshold` | Remove eigenvalues strictly above `threshold` in the propagated field's covariance units. |
| `effective_rank` | Round up `effective_rank_multiplier × exp(−Σ p log p)` over positive p. The multiplier defaults to 1. |
| `participation_ratio` | Round up `participation_ratio_multiplier / Σ p²`. The multiplier defaults to 1. |
| `energy_fraction` | Remove the shortest leading prefix reaching `energy_fraction` (default 0.9), allowing for float32 rounding. |

For the [pinned fast filter](https://github.com/DigitalHolography/HoloDoppler/blob/9e63864c7f479426645af30f30ad92511ee40c36/holodoppler/pipelines/main_fast.py#L63-L105), replace the entire SVD block with `svd: {mode: signed_count, count: -4}`. This removes the four weakest modes. A positive count removes the strongest modes and zero disables filtering. The absolute count must be smaller than the packet length. This mode uses uncentered data and accepts no global options.

#### Why order matters

Both orders estimate the temporal basis from **all frames and all pixels** in each packet. Selecting a frequency band before estimating the basis can change the rejected modes. The temporal-first path can combine the projection with the selected Fourier rows once the basis is known.

Write the preprocessed packet as a time-by-pixel matrix `X`. The shared PCA convention forms `G = conj(X) @ X.T`. If `V` contains the rejected eigenvectors of `G`, the filtered packet is `X − conj(V) @ (V.T @ X)`. With `D` denoting the requested rows of the normalized or unscaled temporal DFT, the same frequency planes are

```text
(D − (D @ conj(V)) @ V.T) @ X
```

The expression inside parentheses has only 14 × 32 entries for this band. For real sensor data the seven negative-frequency planes are conjugates of the seven positive ones **before** the Fresnel chirp. Both signs still need spatial propagation to preserve the signed first moment.

The SVD filter returns a packet with the original shape. The same temporal FFT and `hnp.take` select frequencies with or without the filter. Look for `Fourier rows` in the compiled graph when the algebraic planner composes the FFT with preceding linear operations. The Fourier coefficients are constant across packets. Each packet supplies its own SVD basis.

With `algebraic_simplification: true`, temporal-first SVD can use [selected projection](../../bench/fusion/svd_projection.md) for centered, real packets of 32 or 64 frames when at most a quarter of the frequencies are needed after pairing conjugates. Wider selections and inputs where the planner cannot prove centering keep the FFT. Both orders subtract the requested temporal mean at the sensor to reduce cancellation from large stationary backgrounds.

The chirps have unit magnitude, so the spatial FFT changes the temporal Gram matrix only by a scale factor. With `backward` spatial normalization this factor is the number of pixels. This matters for `amplitude_threshold`. Spatial mean removal requires special handling at the sensor. With no output phase the constant field maps back to sensor sample `[0, 0]`. With output phase enabled the sensor projection removes the inverse-propagated constant field.

Float32 eigensolvers can select different subspaces when the rejection boundary splits nearly equal eigenvalues. The effect is especially visible with a strong stationary background or a threshold close to a mode's score. Compare signed moments as well as total power when evaluating a new cutoff.

### Follow the fused FFT graph

In the compiled graph for unfiltered `fast_fft`, look for the conversion to float32 beside the temporal FFT. The cuFFT load callback reads the integer samples directly. The spatial FFT multiplies by the Fresnel chirp on load and computes power on store. A single kernel then reads each power value once and accumulates the three moment images. The two weighted power cubes never need their own buffers.

Changing either compiler setting leaves the traced Python graph unchanged. Set both to `false` to execute its individual operations. The optional top-level `algebraic_simplification` defaults to the value of `cooperative_fusion` when omitted or set to `null`. Set it to `true` for algebraic rewrites even when fusion is off, or `false` to combine operations without the rewrites. The runner prints the selected [cooperative implementations](../../src/numpy/README.md#temporal-fft-and-weighted-sums) when fusion is enabled.

With `outputs.export_graphs: true`, open `compilation_success.svg`. Each cooperative region names the backend that was built. The nodes inside show the original operations. An `Exec` line describes how the backend implements that stage. For example, a cast handled by a load callback needs no separate conversion kernel.

For the 512-frame OCT profile, look for `cufft-hermitian-inverse`. The real temporal FFT produces 257 planes, so the forward spatial FFT runs 257 transforms. The inverse load callback reconstructs the missing frequencies and applies the complex transfer before all 512 inverse transforms. The store callback computes the magnitude. If cuFFT cannot install the callbacks, the graph shows `fft-hermitian-separate` and the separate kernels instead.

Inspect the reflection axes and logical and physical shapes to see where compact storage crosses task or region boundaries. Compatible branches can share the compact FFT even when another consumer needs all planes. Dense consumers receive an expanded value. Shared sparse selections can require earlier expansion. See [NumPy planning](../../src/numpy/README.md#algebraic-simplification) for the four combinations of compiler settings. The logical traffic estimate compares the differing stages of the original and optimized plans. It excludes PCIe transfers and cuFFT internals and is not a measurement of memory bandwidth.

## Output

For a performance run, set `prepare_cuda` at the top level and select the exports you want:

```yaml
prepare_cuda: true
cooperative_fusion: false
algebraic_simplification: null
outputs:
  products: [pca_sum]
  batch_size: 8
  export_hdf5: false
  export_graphs: false
  export_perfetto: false
```

Set `cooperative_fusion: true` to let the compiler combine compatible operations. The default `false` disables fusion. HoloDoppler disables specialized fusion passes in both modes. The runner reports graph compilation time and lists the backend and original nodes for each cooperative region when enabled. A fallback backend can still execute separate kernels. Use `export_graphs` to inspect the corresponding operations.

In the default compiled DOT view, each amber cluster represents one cooperative fusion task. Each operation shows its name, settings, kind, inputs and outputs. Values crossing the cluster boundary keep their tensor and storage IDs. Internal results use the producing operation's name. A `Virtual` shape inside a region describes the planned representation. For example, a callback can index selected bins directly in the temporal FFT buffer. `Physical` shapes on edges between tasks describe the tensors actually passed to their consumers. The DOT source retains the full fusion recipe in a comment.

The Fresnel chirp and periodic flat-field mask are computed once during initialization. Recurring kernels read the resulting tensors. With cooperative fusion, the compiler computes the gain for fixed display bounds once and embeds its float32 value in the generated CUDA source. The compiled graph keeps the constant producers and their edges visible and marks those evaluated during compilation. Automatic scaling still computes the finite minimum and maximum of each image.

### PCA transform order

The fast PCA profile selects `temporal_first`. Set the order explicitly in the PCA section to compare both paths. Omitting `transform_order` preserves `spatial_first` for existing configurations.

```yaml
pipeline:
  temporal_analysis:
    method: pca
    transform_order: temporal_first
    components: [0, 16]
```

- `temporal_first` forms the real Gram matrix and projects onto the selected eigenvectors. Only those component planes go through Fresnel propagation. With cooperative fusion enabled, the compiler recognizes the spatial FFT followed by a sum of magnitudes over modes. Multiplication by the optional output phase `Qout` interrupts this sequence. Without `Qout`, look for `cufft2-atomic-sum`. It applies the lens on load and sums magnitudes into a cleared output plane on store. Atomic accumulation can change the last bits. The `fft2-separate-sum` fallback runs when callbacks are unavailable.
- `spatial_first` propagates every frame. Look for `cufft2-load-callback`, `cublas-conjugate-output` and `cuda-matmul-transform-reduce` on the 32-frame profile. This path computes the complex Gram matrix and fuses projection through magnitude sum where supported.

Temporal-first PCA converts integer frames to float32 once before the shared `pca_input` queue. Both readers use the same converted packet. For aligned, contiguous 32 × 320 × 512 uint8 packets with 16 selected components, cooperative fusion can instead upload the bytes directly into that queue and let both matrix products read them. Look for `cuda-u8-gram` and `cuda-u8-projection` in the runner output. If either product is ineligible or fusion is off, the single shared conversion remains.

The direct path computes exact integer dot products and rounds once to float32 before `eigh`. The projection uses float32 coefficients and accumulation. Rounding can rotate weak eigenvectors. On one [RTX 3090 recording](../../bench/fusion/pca_u8.md), relative L2 differences from the shared conversion were 2.65% for raw images and 0.47% for both averaged and corrected images. Set `cooperative_fusion: false` to use the original Gram computation. This also disables other cooperative optimizations.

Both orders use the same ascending eigenvalue indices. The current unpadded Fresnel operator preserves the Gram matrix up to a common scale in exact arithmetic. The earlier [FP32 study](../../bench/fusion/pca_order.md) measured 44.85% higher throughput with temporal-first, with relative L2 differences of 3.42% on the raw sum and 0.61% after flat-field correction.

### CUDA preparation

With `prepare_cuda: true`, the runner allocates a four-byte device word before compilation. After compilation it writes to the word and synchronizes the device, then starts the recording. The CLI reports this preparation time separately from throughput and latency. This setting defaults to false and works with any combination of exports.

Each product stream delivers up to `outputs.batch_size` reconstructed time points per Python read, including all selected products. The same setting applies to sliding averages. Each stream delivers its final partial batch at the end of the recording. The default is 1.

Keep the same product selection as the recording you are comparing. The runner still reconstructs, transfers, and drains every selected image and sliding average, and reports throughput and latency. Each export is independent, so you can also enable Perfetto or graph export while HDF5 is disabled.

HDF5 export defaults to true for finite runs. The runner writes one float32 dataset per requested product in `<recording-stem>.h5` or `<recording-stem>_display.h5` with [OCT contrast](#adjust-oct-contrast). Doppler datasets have axes (packet, y, x), with the spatial origin centered. [OCT axes](#reconstruct-oct-views) depend on the selected view. Relative paths resolve from the working directory. The destination defaults to the recording directory. When the output archive exists, the CLI prompts before starting an HDF5 export. Enter y to replace it after a successful run, or press Enter to cancel. An incomplete final packet is discarded. Scalar figure rendering is deferred.


### Continuous playback and Nsight Systems

Both switches default to false. For a steady-state PCA trace, set these top-level fields in your copy of the profile.

```yaml
steady_state: true
nsight:
  enabled: true
  cuda_graph_trace: node
  cuda_trace: auto
  task_attribution: true
  warmup_seconds: 2.0
  capture_seconds: 5.0
```

`steady_state: true` automatically disables HDF5 writing. If `outputs.export_hdf5` is true or omitted, HoloDoppler warns on stderr and `resolve` shows `export_hdf5: false`. Set it to false explicitly to silence the warning. Existing HDF5 files stay untouched. Graph exports, Perfetto traces and Nsight captures remain available.

`steady_state` repeats the complete packets in the selected frame interval until the Nsight capture ends or you press Ctrl+C. With Nsight disabled, playback continues until Ctrl+C. Both `live` and `cpu_cached` work. Sliding averages span wraps and apply `discard_first` once. The graph still downloads all selected outputs to the host. Native sinks discard them before Python batch delivery.

During continuous temporal-first FFT and PCA, the sliding average uses a target capacity of five. One slot must stay empty, leaving room for two producer reservations while the consumer holds two packets. The averaging window stays unchanged. In this mode with averaging enabled, FFT keeps two packets in the device product queue. PCA reserves four packets in the covariance, eigenvector and device product queues. See the [PCA queue study](../../bench/fusion/README.md#pca-queue-capacity) for measured throughput, latency and memory costs.

`nsight.enabled: true` makes the CLI launch Nsight Systems automatically. Use the usual command.

```powershell
uv run holodoppler run recording.yaml
```

The CLI prints the report directory. Nsight saves `<recording-stem>_<method>_<number>.nsys-rep` in `outputs.directory`, defaulting to the recording directory. The number increments to preserve existing reports. At the end of the capture window, HoloDoppler stops processing automatically, finishes any graph and Perfetto exports, and exits. Wait for Nsight to print the generated path. A run that ends during warm-up produces no capture.

The CLI looks for the executable in `NSYS_PATH`, then on `PATH`, then in the latest standard Windows installation under `Program Files\NVIDIA Corporation`. Set `NSYS_PATH` to the full executable path to choose a specific version. When launched under an existing Nsight session, HoloDoppler issues the capture markers and leaves report naming to that session.

Warm-up starts after graph compilation, optional CUDA preparation and execution startup. It can be zero. Choose a positive capture duration and allow enough warm-up for any sliding window to fill. The runner reports elapsed time and rates from the change in probe counts during capture. Profiler shutdown time is separate and can be substantial on Windows. Start with a short capture such as 0.25 s to check trace size and overhead. If EOF or Ctrl+C arrives early, the runner reports an incomplete window.

For automatic launches, choose the CUDA graph detail and trace method independently.

- `nsight.cuda_graph_trace: node` (default) shows individual graph nodes. Set it to `graph` to see
  each graph launch as one timeline entry. Whole graphs have no individual kernels to label, so
  HoloDoppler warns and sets `task_attribution` to `false` in `resolve` when it is true or omitted.
  Set it to `false` explicitly to silence the warning.
- `nsight.cuda_trace: auto` (default) requests `--trace=cuda`. Nsight prefers hardware tracing on
  supported systems and can fall back to software. Set `software` to force `--trace=cuda-sw`.
  Check **Diagnostics Summary** in the report for the [CUDA trace method](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-trace-methods)
  actually used. Neither method enables GPU metrics.

With node tracing, `nsight.task_attribution` defaults to `true`. Look for workers named
`section-<id> | input -> output` and expand the GPU timeline to see projected ranges such as
`graph: node_24 (CooperativeFusion)`. Match each projected task with the CUDA kernel at the
same time on its stream. The **Cooperative regions** console output lists the original nodes in
each fused task. Use the Perfetto export for graph construction and instantiation timing.

Task attribution adds `nvtx` to the trace list and uses `--cuda-graph-trace=node:nvtx-precapture`
because graph construction precedes warm-up. For an external timed session, use
`--trace=cuda,nvtx` or `--trace=cuda-sw,nvtx` with that graph option.
[NVTX precapture](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-graph-trace)
is experimental and adds graph construction overhead and memory usage. Set
`nsight.task_attribution: false` for CUDA-only node tracing on older Nsight versions or to reduce
trace volume.

The automatic launcher flushes CUDA data at profiler stop. It sets `HOLOFLOW_NSYS_LIMIT_QUERIES=1` for the profiled child so idle workers wait at least 10 µs between unsuccessful CUDA event polls. This reduces trace volume. Queue acquisition and mandatory waits still run immediately. Use unprofiled runs to compare throughput.

If GPU rows are missing, check the report diagnostics for CUDA collection warnings. On Windows, close large reports before collecting a new one and check **Task Manager → Performance → Memory → Committed**. A full `cpu_cached` recording and the profiler buffers both need memory. For steady-state profiling with 320 × 512 U8 frames, setting `input.first_frame: 0` and `input.end_frame: 4096` loops 128 packets of 32 frames with a 640 MiB input cache. Set `input.end_frame` back to `null` to process the entire recording.

With `steady_state: false`, execution stops at EOF or the end of the capture, whichever comes first. If capture ends before EOF, HoloDoppler discards the partial HDF5 archive and preserves any previous file. Perfetto is independent and covers the entire run.

### Reduce PCIe traffic during continuous playback

Set `outputs.uint8_ranges` to `auto` to download one byte per pixel during continuous playback. For example, merge these settings into a PCA profile.

```yaml
steady_state: true
outputs:
  products: [pca_sum, pca_sum_ff]
  export_hdf5: false
  uint8_ranges: auto
```

The GPU maps each image's finite minimum and maximum to 0 and 255 independently. Constant images and nonfinite pixels become zero. Raw, averaged and flat-field corrected images each get their own range on every frame, so the same byte can represent different intensities over time. Only the pixels are downloaded. The steady-state sinks discard them after transfer.

With sliding averaging enabled, the raw download is converted before its device queue while the average still receives float32. The Python helpers in `computations/postprocessing.py` express zero-safe division with `where` and recording levels with standard NumPy arithmetic. Automatic levels use masked minimum and maximum reductions. Scaling stays in float32, so extreme bounds can overflow or underflow. The final uint8 cast remains a separate traced operation. With cooperative fusion enabled, look for `cuda-map` for fixed ranges and `extrema-grid` or `extrema-two-pass` for automatic ranges. The averaged and corrected bytes are concatenated for download.

For a fixed intensity scale, replace `auto` with a mapping. These bounds were tested with the 32-frame temporal-first PCA recording and a 64-packet sliding mean.

```yaml
outputs:
  products: [pca_sum, pca_sum_ff]
  export_hdf5: false
  uint8_ranges:
    pca_sum: [0, 20000]
    pca_sum_avg: [4000, 14000]
    pca_sum_ff: [0.7, 1.4]
```

Provide one increasing range per selected product. An averaged plane inherits its source range unless an `_avg` override is present. The GPU clips values outside each range, scales linearly and rounds to the nearest byte. Choose ranges for your own data. Changing the FFT normalization, propagation or selected components can change image intensities. Reconstruction, averaging and flat-field correction still use float32.

Set `uint8_ranges: {}` or omit it to download float32. Finite recording and HDF5 require this default. The [PCIe study](../../bench/fusion/README.md#pcie-transfers) compares transfer costs and quantization errors.

### Export the processing graphs

Set `export_graphs: true` in the YAML's existing `outputs` mapping to save both the traced descriptor graph and the compiled execution graph. For example, a PCA run can use:

```yaml
outputs:
  products: [pca_sum]
  export_graphs: true
```

The runner writes the latest graph files directly into `outputs.directory` beside the HDF5 output. Runs sharing an output directory refresh the same four graph files. Per-run diagnostics are also available under `<recording>_graphs/run-*/`. Open `descriptor.svg` for the declared nodes and connections or `compilation_success.svg` for the compiled graph. Each SVG has a matching DOT file. SVG export uses the Graphviz `dot` executable on PATH. Graph export defaults to false.

Set `outputs.export_perfetto: true` to capture Holoflow compilation and host-side execution during a run. Open `trace_events.perfetto-trace` in the output directory with Perfetto UI. Each successful capture refreshes that file. This option works independently of graph export and requires a Holoflow build with `ENABLE_PERFETTO=ON`.
`run` shows live input frames/s, output packets/s, and mean latency in interactive terminals. Its final table reports average throughput and packet latency from file-source emission through host readiness, before HDF5 writing. Each complete window counts as one output packet across all selected products.

### Sliding average

To save a full-window sliding mean alongside every selected image series, add
this section under the existing `pipeline` mapping:

```yaml
  postprocessing:
    sliding_average:
      window_size: 4
      discard_first: 0
```

For example, `pca_sum_avg[0]` averages `pca_sum[0:4]`, and the next image
averages `pca_sum[1:5]`. The window advances by one reconstructed image.
`discard_first` defaults to zero. Set it to one to exclude the first image
from the average and retain it in `pca_sum`. Runs shorter than a full window
write an empty averaged series. Its HDF5 attributes record the window size,
initial discard, and (when nonempty) the first contributing raw-frame index.

### Flat-field correction

Select `moment0_ff` for FFT or `pca_sum_ff` for PCA in `outputs.products`.
Each corrected image divides the primary intensity by its spatial Gaussian blur.
The default `method: spatial_reflect` reflects at image boundaries. Set
`method: fft_periodic` to apply the same finite Gaussian by real 2D FFT with
wraparound. Opposite edges contribute to one another within the filter radius
(140 pixels at σ = 35). Both methods return zero where the blur is zero.
The periodic graph builds the Gaussian weights and their two frequency responses
once per scheduler. Each image reuses the resulting mask.
With a sliding average, correction runs once per complete window on its mean image.
Otherwise it runs once per reconstruction. For example:

```yaml
pipeline:
  postprocessing:
    sliding_average:
      window_size: 64
    flatfield:
      sigma_px: 35.0
      method: fft_periodic
outputs:
  products: [pca_sum, pca_sum_ff]
```

This selection produces `pca_sum`, `pca_sum_avg` and `pca_sum_ff`.
Selecting only `pca_sum_ff` exports just the corrected series. Its HDF5 attributes
identify the source, `sigma_px` and `flatfield_method`, plus the window alignment when averaging is enabled.
The default sigma is 35 pixels. Selecting a corrected product also runs the filter
when `export_hdf5: false`.
