# HoloDoppler

Run finite recordings through the Holoflow CUDA implementation of fast FFT or PCA.

## Run from this directory

Copy a reference profile to `recording.yaml` and set `input.path` and your acquisition parameters. From `example/HoloDoppler`, run:

```powershell
uv sync
uv run holodoppler run recording.yaml
```

The example pins Python 3.14 to match the native extension. The CLI uses the installed Holoflow bindings or discovers the repository's Release build. If the bindings have not been built yet, run these commands once from the repository root in an MSVC developer shell:

```powershell
cmake --preset msvc-multi -DENABLE_PYTHON=ON
cmake --build --preset build-Release
```

Use `uv run holodoppler validate recording.yaml` to validate configuration, `resolve` to print default-populated YAML, and `inspect` to print derived frequencies and cadence. Run `uv run pytest -q` for the tests and `uv run holodoppler generate --check` to verify the generated schema and profiles.

## Where the pipeline lives

Start with [the packet pipeline](holodoppler/pipeline.py). It propagates one packet, selects the temporal analysis, and returns centered maps by product name.

- [Fresnel propagation](holodoppler/computations/spatial_propagation/fresnel.py) builds the input chirp `Qin`, applies the orthonormal spatial FFT, and multiplies by `Qout` when output phase is enabled. Both chirps appear by name in the exported descriptor graph when enabled.
- [FFT moments](holodoppler/computations/temporal_analysis/fft.py) and [PCA magnitude sum](holodoppler/computations/temporal_analysis/pca.py) operate on the reconstructed field.
- [Recording graph](holodoppler/runtime/recording.py) connects the packet pipeline to Holoflow's source, queue, and sink. [Recording execution](holodoppler/runtime/runner.py) drains the stream into [HDF5](holodoppler/outputs/hdf5.py) and optionally [exports graphs](holodoppler/outputs/graphs.py).

## Configuration

The Pydantic models in `holodoppler.config` define the interface and generate the editor schema and both reference profiles. Copy a profile and supply the recording path, sampling frequency, pixel pitch, wavelength and propagation distance for your acquisition. Input format defaults to `auto` and also accepts `holo`. Unknown fields and duplicate YAML keys are rejected.

By default, `input.load_kind: live` reads the file on demand. Two-packet queues before and after the host-to-device upload allow disk reads, uploads, and GPU processing to overlap. With `input.load_kind: cpu_cached`, the source preloads the selected frames into host memory and feeds the upload directly.

Each complete packet produces one output. Both profiles use 64 contiguous frames, giving 578.125 outputs/s at the example sampling frequency of 37 kHz. Fresnel propagation uses an orthonormal transform. Enable `pipeline.propagation.apply_output_phase_offset` to request the unit-magnitude output phase factor. It defaults to false.

| Profile | Temporal analysis | Available products |
|---|---|---|
| `fast_fft` | Unitary FFT with native-bin selection and signed-frequency moment sums | `moment0`, `moment1`, `moment2`, `moment0_ff` |
| `fast_pca` | Magnitude sum over the selected ascending eigenvalue indices, initially [0, 16) | `pca_sum`, `pca_sum_ff` |

Select the analysis through `pipeline.temporal_analysis.method`. Export products and scalar figure sources must be available from that analysis. The CLI checks cross-field constraints including packet bounds and product availability. The generated JSON Schema provides structural validation for editors.


## Output

For a performance run, set `prepare_cuda` at the top level and select the exports you want:

```yaml
prepare_cuda: true
outputs:
  products: [pca_sum]
  batch_size: 8
  export_hdf5: false
  export_graphs: false
  export_perfetto: false
```

With `prepare_cuda: true`, the runner allocates a four-byte device word before compilation. After compilation it writes to the word and synchronizes the device, then starts the recording. The CLI reports this preparation time separately from throughput and latency. This setting defaults to false and works with any combination of exports.

Each product stream delivers up to `outputs.batch_size` reconstructed time points per Python read, including all selected products. The same setting applies to sliding averages. Each stream delivers its final partial batch at the end of the recording. The default is 1.

Keep the same product selection as the recording you are comparing. The runner still reconstructs, transfers, and drains every selected image and sliding average, and reports throughput and latency. Each export is independent, so you can also enable Perfetto or graph export while HDF5 is disabled.

HDF5 export defaults to true. The runner writes one float32 dataset per requested product in `<recording-stem>.h5`. Each dataset has axes (packet, y, x), with the spatial origin centered. Relative paths resolve from the working directory. The destination defaults to the recording directory. When the output archive exists, the CLI prompts before starting an HDF5 export. Enter y to replace it after a successful run, or press Enter to cancel. An incomplete final packet is discarded. Scalar figure rendering is deferred.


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
The filter reflects at image boundaries and returns zero where the blur is zero.
With a sliding average, correction runs once per complete window on its mean image.
Otherwise it runs once per reconstruction. For example:

```yaml
pipeline:
  postprocessing:
    sliding_average:
      window_size: 64
    flatfield:
      sigma_px: 35.0
outputs:
  products: [pca_sum, pca_sum_ff]
```

This selection produces `pca_sum`, `pca_sum_avg` and `pca_sum_ff`.
Selecting only `pca_sum_ff` exports just the corrected series. Its HDF5 attributes
identify the source and sigma, plus the window alignment when averaging is enabled.
The default sigma is 35 pixels. Selecting a corrected product also runs the filter
when `export_hdf5: false`.
