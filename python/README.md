# Holoflow Python interface

The package traces a Python function into the existing native streaming graph.
Source operations return symbolic tensors. Collection sinks return symbolic
result handles; other sinks return `None`. Python runs once
during tracing. Task execution, storage, queues, and CUDA work remain native.

## Live scalar parameters

Use `hf.semi_constant` in a trace for each named scalar that can change between
packets. Multiple keys may share one graph and one ordered packet admission
point. References to the same key must agree on dtype, initial value and units.
Supported dtypes are `hf.uint8`, `hf.uint16`, `hf.uint32`, `hf.float16`,
`hf.float32` (default), `hf.complex32` and `hf.complex64`. A native propagation
distance uses host float32 in metres.

```python
def pipeline():
    frames = hf.sources.holofile(path, batch_size=8, loop=False).to("device")
    z = hf.semi_constant("z", 0.125, device="host", positive=True, units="m")
    image = hf.fresnel_diffraction(frames.astype(hf.float32), 850e-9, 8e-6, 4e-6,
                                   z, output_magnitude=True)
    return hf.sinks.numpy(hf.flatfield(image, 2.0, 1.5, z=z))

with hf.trace(pipeline).compile() as run:
    run.set_parameter("z", 0.25)
    run.start()
    result = run.result()
```

For a graph with two keys, use `run.set_parameters({"gain": 1.5, "offset": 4})`
to apply both edits atomically. Invalid values or unknown keys reject the whole
batch. Separate calls to `set_parameter` may take effect on different packets.
Pure expressions refresh only when a key they depend on changes.

Set parameters before starting finite runs. A looping graph also accepts edits
while running. The setter validates and publishes the latest request. Packets
already admitted keep their previous value. A one-to-one batch queue keeps the
parameter paired with the data, including on CUDA Graph replay.

Use the default device placement for NumPy expressions. For example, with
`factor = z * z`, a packet expression `frames * factor` reuses the computed
factor until the distance changes. Use host placement for native Fresnel,
short-time Fresnel and flatfield preparation. The optional `z` argument to
flatfield interprets both sigmas as pixel units at the initial distance.
Live 2D filters prepare both spatial and FFT implementations up front. Crossing
the algorithm threshold selects a cached variant for the current buffers.
Sections that exceed the CUDA Graph limit run directly. Neither path requires
recompilation for that switch. A one-dimensional filter remains spatial and
rejects edits beyond its reserved kernel capacity.

Fusion can combine frame operations that consume a prepared tensor. The
compiler preserves on-change expressions and native parameter ports.
On live graphs it accepts algebraic changes only when they preserve
parameter preparation and revision dependencies. Unsupported histories,
ambiguous joins and rebatching of parameter-dependent packets fail compilation.
Finite graphs also reject parameter-only transforms that cannot run on change. Fixed graphs keep
their existing optimizations.

## NumPy-style math

`hf.trace` selects the NumPy CUDA factories by default for supported array
operations. This applies to `hf.numpy` functions, their shared `hf` aliases and
operators on symbolic tensors, even when the first operation is a cast or a
slice. For example, this expression traces a cast, a multiplication and a spatial FFT.

```python
field = hf.numpy.fft.fft2(frames.astype(hf.float32) * chirp)
```

In the descriptor graph these nodes are `numpy.astype`, `numpy.multiply` and
`numpy.fft.fft2`. The compiler can fuse eligible nodes. Sources, transfers,
queues and sinks keep their Holoflow names. See the [HoloDoppler pipeline](../example/HoloDoppler/holodoppler/pipeline.py)
for a complete example.

Existing `with hf.numpy.target():` blocks remain valid. Code that inspects
graph types should use the [NumPy operation names and contracts](../src/numpy/README.md).
Variants outside these contracts keep their existing native factories. Examples
include host slices, arithmetic on raw unsigned frames, scaled casts, half
precision and batched linear algebra. Cast sensor samples to float32 before
arithmetic to use the NumPy factories.

Symbolic device tensors support `+` and `*` with another tensor or a Python
scalar on either side. Scalars become graph constants through `hf.asarray`.
Scalar addition uses float32 or complex64, and multiplication uses the native
dtype promotion rules.

`hf.fft.fft2(a, axes=(-2, -1), norm=None)` transforms the last two axes of a
device tensor and returns complex64. It supports `backward`, `forward`, and
`ortho` normalization. Transform resizing (`s`) and explicit output buffers
(`out`) are unsupported. `hf.fft.fftshift(x)` shifts all axes. Pass
`axes=(-2, -1)` to shift only the spatial axes of a batch. The top-level
`hf.fft2` and `hf.fftshift` retain their original calling conventions.

Ordinary `Graph.compile()` and `hf.benchmark()` calls request algebraic
simplification and cooperative fusion by default. To run individual
operations set `cooperative_fusion=False`. To keep just the algebra pass,
also pass `algebraic_simplification=True`. The two options accept
independent booleans. When omitted, the algebra option follows the
effective fusion setting. A live parameter can make a rewrite ineligible.

An ordered batch sum after a spatial FFT remains separate by default.
Set `allow_atomic_sum=True` on `hf.numpy.fft.fft2` to let a supported
cuFFT implementation sum magnitudes as it writes the output. Unordered
atomic addition can change rounding or overflow near the float32 limit.
See the [compiler controls and diagnostics](../src/numpy/README.md).

## Zernike phase

Pass both sensor pitches to the native phase synthesizer. For example, a sensor
with 8 micrometre columns and 4 micrometre rows uses

```python
phase = hf.zernike_phase(coefficients, modes, height, width, dx=8e-6, dy=4e-6)
```

Both values must be finite and positive. The physical pupil radius is half
the smaller of the sensor width and height in metres. Use the original
sensor pitches even if the Fresnel reconstruction has a different sampling
interval. Existing `ZernikePhase` graphs missing either pitch must be regenerated
or supplied with both fields before loading.

## Development build

For the uv workflow, benchmark API, and graph/Perfetto outputs, see
[Python development and performance](PERFORMANCE.md).

Use an x64 Visual Studio developer shell, the repository's Qt/CUDA prerequisites,
and standard 64-bit CPython 3.14 with development headers. Set `CUDA_PATH` to the
toolkit used by CMake's CUDA compiler; mixing toolkit headers is unsupported.

```powershell
uv sync --group examples
cmake --preset msvc-multi -DENABLE_PYTHON=ON -DPython3_EXECUTABLE="$PWD/.venv/Scripts/python.exe"
cmake --build --preset build-Release
uv run python tools/setup_python.py
uv run hf-demo --help
ctest --preset test-Release
```

Python support defaults to off. Enabling it acquires pinned pybind11 3.1.0 through
the existing FetchContent mechanism. With fetching disabled, supply that exact
pybind11 CMake package. The demo uses PyYAML, NumPy, and Matplotlib from the
`examples` dependency group. Use `uv sync --group examples` to install it.

## Native logs

Set `HOLOFLOW_LOG_FILE` before launching Holoflow. The demo keeps Python output
and live metrics in the terminal.

```powershell
$env:HOLOFLOW_LOG_FILE = "$PWD\logs\holoflow.log"
uv run hf-demo .\example\python\holography_demo.yaml
```

Once the file exists, follow it in a second Windows Terminal pane:

```powershell
Get-Content .\logs\holoflow.log -Tail 50 -Wait
```

Holoflow creates missing parent directories and appends to the file. Choose a new
filename for each run to keep separate histories. Graph diagnostics also write
their own `compiler.log` artifact. Clear the variable with
`Remove-Item Env:HOLOFLOW_LOG_FILE` to restore console logging. If Holoflow cannot
open the requested file, it reports the error and uses console logging.

## Local installation

```powershell
cmake --install build/msvc-multi --config Release --component python --prefix build/python-install
$env:PYTHONPATH = "$PWD/build/python-install/python"
python -c "import holoflow; print(holoflow.__version__)"
```

The install includes runtime DLLs and PCA runtime-compilation assets; the NVIDIA
driver and Visual C++/OpenMP runtime must be installed on the machine. This is a
local CMake package, not a wheel. The extension is specific to the interpreter ABI
and build configuration. Release is the initial supported configuration.

MathDx 26.10.0 includes CUTLASS 4.8.0 and resolves the CUDA 13.5 private-header
compilation failure. Small-depth PCA uses cuSolverDx, including from an installed
package. The conventional cuSOLVER singleton path is not capturable on CUDA 13.5;
PCA reserves a private zero-matrix scratch slot to use the capturable batched
path. Public tensor shapes and the real input's numerical results are unchanged.

## Tracing and execution

`hf.trace(fn, *args, **kwargs)` executes `fn` in a context-local graph builder.
Native factory inference validates each operation. File sources read metadata
during tracing, but tensor storage and task instances are created at compilation.
`tensor.shape`, `dtype`, `device`, byte `strides`, and `offset` are static metadata.
Tensor value extraction, truth conversion, and array conversion are unsupported.
Ordinary Python side effects run once. Nested traces and cross-trace tensors are
rejected. Call ordinary helper functions to compose a pipeline instead.

`graph.to_json()` returns a dictionary; `graph.to_dot()` returns Graphviz text.
`graph.compile()` creates an executable independently of the trace lifetime.
The first implementation exposes the operations used by the PCA Doppler demo.
Source defaults select the whole file and loop over complete acquisition batches;
use `loop=False` for finite playback with downstream draining.

Every operation accepts an optional `node_id`. Explicit IDs are unique and used
unchanged in graph inspection, metrics, and events; omitted IDs are generated.

Executable methods are generic: `start`, `stop`, `wait`, `close`, `metrics`,
`send_event`, and `receive_event`. Use a context manager for deterministic cleanup.
Compile a fresh executable to run again. Concurrent lifecycle mutations on one
executable are rejected; another thread can request `stop` while `wait` is blocked.

`send_event(node_id, data)` accepts a JSON object and returns whether the outgoing
queue accepted it, not whether the task handled it. Unknown IDs raise `ValueError`.
`receive_event()` is nonblocking and returns `Event(node_id, data)` or `None`.
Node event protocols are unchanged, including recording commands and completion.
Only send commands supported by the destination task.

Caught native worker errors surface as `hf.ExecutionError` from event polling or
`wait`; native assertions and unrecoverable driver/process failures remain fatal.
Polling and timeout handling belong in ordinary Python, as shown by the demo.

## Finite streams and NumPy results

NumPy is needed only when retrieving arrays or running the collection tests.
It is already available in this development environment; install it in other
Python environments before using `result()`.

```python
import holoflow as hf


def pipeline(path):
    frames = hf.sources.holofile(path, batch_size=32, loop=False)
    values = frames.to("device").astype(hf.float32)
    return hf.sinks.numpy(values, axis=0)


with hf.trace(pipeline, "input.holo").compile() as run:
    run.start()
    images = run.result()  # ndarray: (total_frames, height, width)
# images retains its allocation after run closes.
```

File playback still loops by default. Finite sources close after their selected
`[start_frame, end_frame)` range. EOF is an ordered runtime boundary: queues drain
all valid outputs before forwarding closure. Execution completes automatically
when all sections have drained, including unreturned side branches. `result()`
waits for that completion with the GIL released; `wait()` still returns `None`.
A failure raises `ExecutionError`; an explicit stop before completion makes
`result()` raise `CancelledError`. No partial arrays are returned.

Return a collector handle, or a tuple/list/dictionary with string keys containing
handles (and optional `None`), from the traced function. `result()` reconstructs
that structure with NumPy arrays. Returning symbolic tensors or arbitrary Python
values is an error. Repeated calls reuse the same array objects.

`hf.sinks.numpy(x, axis=0, length=None)` concatenates emissions along `axis`,
including negative axes. Other dimensions and dtype are preserved. `length` is
the final array's size along that axis, not the number of emissions. When omitted,
it is inferred from source and operator counts; if inference is unavailable,
provide it explicitly. Too much data fails immediately; too little fails at EOF.
Filling the allocation does not itself terminate the stream.

The collector allocates one contiguous final host buffer. Private contiguous host
producers can write into its slices directly. Device inputs are transferred to
host; shared producers and strided layouts copy into final slices. Conversion to
NumPy does not copy the completed buffer. Zero outputs produce a typed empty array.

Source and batch-queue incomplete tails default to `tail="error"`. Explicit
`tail="drop"` keeps only complete source batches or queue stride groups. Queue
stride skipping is intentional and does not count as an incomplete tail.
Sliding averages produce only complete windows: N accepted inputs with width W
produce `max(0, N-W+1)` outputs, after configured initial discards. They never pad
or manufacture final outputs. Multi-input operations pair changing streams in
order and reject unmatched data; constants remain reusable.

V1 collection requires finite changing sources throughout the graph and fixed
tensor descriptors. Finite execution supports the Python math/processing
operators, batch queues, sliding averages, dual-reader queues, void sinks, and
NumPy collectors. Operators without a finite closure contract (including the
command-driven HolofileWriter) are rejected before compilation. Looping
recording pipelines use the explicit recording-event workflow.

### Spatial filtering and flatfield

`hf.filter2d(x, r_inner, r_outer, s_inner=0, s_outer=1)` applies the native radial
spatial-frequency filter. Radii and smoothing widths are frequency bins. It
accepts contiguous float32 or complex64 device tensors and preserves native FFT
normalization. The current native complex mask stores its coefficient in both
real and imaginary components (an all-pass mask therefore also multiplies by
`1 + 1j`); the Python wrapper preserves this behavior. `hf.flatfield(x, sigma_y, sigma_x)` subtracts a Gaussian background
from contiguous float32 device tensors; sigmas are in pixels. Both accept
`node_id=` and preserve finite-stream emission counts.

See [YAML processing demo](PERFORMANCE.md#yaml-processing-demo) for the runnable Python demo.
