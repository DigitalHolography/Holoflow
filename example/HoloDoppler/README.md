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
| `fast_fft` | Unitary FFT with native-bin selection and signed-frequency moment sums | `moment0`, `moment1`, `moment2` |
| `fast_pca` | Magnitude sum over the selected ascending eigenvalue indices, initially [0, 16) | `pca_sum` |

Select the analysis through `pipeline.temporal_analysis.method`. Export products and scalar figure sources must be available from that analysis. The CLI checks cross-field constraints including packet bounds and product availability. The generated JSON Schema provides structural validation for editors.


## Output

The runner writes one float32 dataset per requested product in `<recording-stem>.h5`. Each dataset has axes (packet, y, x), with the spatial origin centered. Relative paths resolve from the working directory. The destination defaults to the recording directory. When the output archive exists, the CLI prompts before starting. Enter y to replace it after a successful run, or press Enter to cancel. An incomplete final packet is discarded. Scalar figure rendering is deferred.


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
