# CUDA NumPy target

Python traces use qualified NumPy factories by default for supported array operations. The library links to Holoflow core and curaii. Its registry contains standalone CUDA factories for packet math, constants and views. The recording source, transfer, queue and sink belong to the enclosing graph. The runtime records eligible compute sections into CUDA graphs and replays them for subsequent packets.

| Operation used by HoloDoppler | Contract |
|---|---|
| abs, conj | Float32 and complex64 inputs, including signed-stride views. Magnitude uses float32 hypot and returns positive zero at zero. Infinity dominates NaN for hypot. Conjugation negates the imaginary component, including signed zero. |
| arange | Generates a nonempty float32 device range with an exclusive stop. Bounds and step must be finite and the step nonzero. |
| isfinite, where | Finiteness returns a uint8 mask. Selection broadcasts its condition and both value arrays. Zero is false for float32 conditions. |
| greater | Broadcast two float32 operands and return a uint8 mask. The pointwise compiler can combine the comparison with phase-correlation normalization. |
| argmax | Last-axis reduction of a compact float32 matrix to uint32 indices. The first maximum wins, including ties across warp lanes. The first NaN wins when present. |
| take, take_along_axis | Select with uint32 indices from float32, complex64 or uint32 arrays. Take supports axis 0 and flattened input. Take-along-axis indexes columns of matrices with matching row counts. Out-of-range indices return zero. |
| subtract, clip, floor | Float32 arithmetic. Clip broadcasts the bounds and propagates NaNs. |
| divide | Float32 or complex64 numerators with float32 denominators. Division by zero follows CUDA floating-point arithmetic. |
| min, max | Float32 axis or global reductions. NaNs propagate. A broadcast uint8 mask requires an initial value, which participates in the reduction. |
| exp | Elementwise float32 or complex64 exponential. A purely imaginary input produces a unit-magnitude phasor to float32 precision. |
| square | Float32 or complex64 multiplication. Real inputs use multiplication with float32 output, including positive zero for either zero sign, positive infinity on overflow, and propagation of NaN. Strided inputs are supported. |
| add, multiply | Right-aligned singleton broadcasting on float32 and complex64 device tensors. Float32 and complex64 operands produce complex64 when either input is complex. CUDA floating-point arithmetic applies, including NaN for a real zero multiplied by infinity. |
| sum | Reduce float32 input along the specified axes, accumulating in float32. Parallel summation can differ in rounding from NumPy. NaNs propagate, as does NaN from combining opposite infinities. |
| pad | Pad float32 or complex64 arrays along each axis. Supported modes are `constant`, `edge`, `reflect`, `symmetric` and `wrap`. Reflection excludes the edge sample in `reflect` and includes it in `symmetric`. |
| fft.fft, fft.fft2 | The forward 1-D FFT accepts float32 or complex64 on a selected axis. Integer inputs are promoted to float32. The spatial FFT uses the last two axes. Both return the full complex64 spectrum with the configured normalization. Nonfinite inputs can contaminate an entire transform. |
| fft.rfft2, fft.irfft2 | Transform the final two axes between float32 images and complex64 spectra. A width of W gives W // 2 + 1 frequency columns. The inverse assumes an even width by default. Pass `s=(height, width)` to recover an odd width. Both operations support `backward`, `forward` and `ortho` normalization. |
| fft.fftshift | Circularly shift selected axes by half their extent rounded down, preserving dtype and values. |
| matmul, linalg.eigh | Matmul accepts two 2-D float32 or complex64 matrices of matching dtype, including transposed matrices and leading-dimension padding. The C++ node also accepts two 3-D float32 arrays with equal batch counts. Eigh consumes the selected triangle of a finite 2-D symmetric float32 or Hermitian complex64 matrix. It returns ascending float32 eigenvalues and eigenvector columns of the input dtype. CUDA and cuSOLVER API errors propagate. Per-matrix convergence status stays on the device, so nonconvergence does not raise an exception. Vector phases and bases in repeated eigenspaces are implementation dependent. |

Device arrays are nonempty. Holoflow represents a scalar, including a full reduction result, with shape (1,). No NumPy floating-point warning or `seterr` API is implemented. Device literals accept rectangular float32, uint8 and uint32 arrays and float32 or complex64 scalars. Casts support camera uint8/uint16/uint32 and floating-point inputs with float32 or complex64 output. Complex-to-real casting takes the real component. Arrays support up to twelve axes. Slice accepts integer indices and nonempty slices with nonzero steps. Reshape and transpose preserve storage where strides permit. Copy and concatenate materialize contiguous device outputs.

For contiguous 32 × 32 float32 inputs, `linalg.eigh` uses single-matrix cuSOLVER Jacobi for either stored triangle. Other sizes, strided views and complex64 inputs retain the padded cuSOLVER solver. The [RTX 3090 study](../../bench/fusion/pca_eigh.md) reports throughput and image differences for the 16 weakest PCA modes.

## Reversed device views

A slice such as `x[::-1, ::-2]` shares the original allocation and launches no CUDA work. Integer indices remove axes. Omitted bounds follow Python slicing rules, so `x[::-1]` includes element zero while `x[:-1:-1]` is empty and rejected. Further slices, transposes and compatible reshapes keep the same storage. A reshape with `copy=False` fails if it would need to materialize the result.

NumPy elementwise operations, including casts, broadcasting and conjugation, read signed strides directly. Copy and concatenate can also read a reversed source. Use an explicit copy before FFTs, reductions, linear algebra, queues, transfers, collectors or other operations without signed-stride support. Host arrays and legacy factories keep their previous slicing restrictions.

```python
import holoflow.numpy as hnp

mirrored = spectrum[::-1]
paired = hnp.concatenate((spectrum, hnp.conj(mirrored)))
transformed = hnp.fft.fft2(hnp.copy(mirrored))
```

Native clients must rebuild with the signed `TDesc::Strides` type. Strides are byte displacements of type `std::ptrdiff_t`. The nonnegative byte offset identifies the first logical element in the allocation. `TView::data()` already applies that offset. Use `logical_bytes()` for the element payload and `storage_end()` for the exclusive upper address relative to the allocation base. New factories must opt into signed strides and preserve signed arithmetic through indexing. Call `checked_infer` when dispatching native graph operations.

## Algebraic simplification

Ordinary `Graph.compile()` calls enable both passes by default. Algebraic simplification runs after type and constant inference, before cooperative fusion. The traced graph and public tensor shapes remain unchanged. An omitted or `None` value for `algebraic_simplification` follows the effective fusion setting. Use `cooperative_fusion=False` to turn both off, or combine it with `algebraic_simplification=True` to simplify without fusing. Explicit `fuse_tasks=False` still disables fusion. The private legacy operation adapter retains its historical behavior.

| Algebraic simplification | Cooperative fusion | Execution |
|---|---|---|
| Off | Off | Original primitives |
| On | Off | Simplified graph with explicit operations for compact storage and expansion |
| Off | On | Cooperative regions over the original expressions |
| On | On | Bounded selection among equivalent expressions after ordinary cooperative planning |

With both passes enabled, the shared compiler compares at most three distinct forms. It tries the algebraic heuristic, the original expression and, when available, a second canonical form. Each trial runs the same type checks and cooperative planner. Only the selected plan creates tasks and compiles kernels. A trial can keep an unfused operation, including a required copy or a shared output.

The planner scores estimated bytes moved plus 1 MiB per estimated launch. The launch weight is a tuning parameter. A library call can launch several kernels, so use capture measurements to compare actual work. With a log directory, `plan_selection.json` reports the forms, estimates, selection, rejected trials and compilation generation. An expression ID identifies the form entering fusion. A separate ID describes the graph after fusion. Compare both when investigating whether a different expression helped.

The pass tracks facts by producer and output port. It composes adjacent private transposes and cancels conjugations through declared operations. A conjugation that supplies a required dense copy or a storage boundary for an owning or writable consumer stays in the graph. The compiled DOT and SVG show the known reflection axes and logical and physical shapes for spectral values. Within a fused region, `Virtual` describes the planned intermediate shape, which can be implemented by direct indexing without a separate buffer. A dense result can still have proven symmetry.

### Rounding and branch cuts

The sign of a zero imaginary component distinguishes the two sides of the negative real axis. Conjugating both matrix inputs and the output can change that sign under floating-point arithmetic. The planner permits this alternative placement only when every reader is known to be invariant under conjugation. A direct complex export retains its sign. A backend can still absorb an existing conjugation without changing its placement.

An upstream change in rounding can move a value across a threshold, a wrapping cast or a phase boundary. The planner traces sensitive inputs backward from comparisons, phase operations, integer conversions, narrowing conversions, remainder and other decision points. Mark a new operation with this behavior using the factory metadata in [decision.hh](include/numpy/detail/decision.hh). The planner cannot infer a discontinuity from a float32 output type alone.

Holovibes allows rounding differences for a scaled F32-to-U8 XY preview.
The conversion factory must identify the conversion as preview-only, and
the planner must find a single path through read-only aliases or tensor
transports to the registered display sink. This lets a spatial FFT use
load and store callbacks even when its result eventually reaches the
display. Processed recording keeps the original guard, including when
the recording consumes a floating-point image before the preview
conversion. Other numerical decisions still protect their own inputs.

## Cooperative planning

The planner can absorb a cast of a dense U8 matrix `X` to float32 in
`X @ X.T` and `V @ X`. Here `V` is float32 and the transpose swaps the
last two axes. The direct kernels accept one matrix or a batch, up to 32
sample rows, partial column tiles and partial groups of 16 output rows.
Larger sample counts and unsuitable layouts retain the ordinary operations.
The Gram cost includes temporary integer sums for each tile.

The Gram kernel sums exact integer products in bounded tiles, combines
them in a 64-bit accumulator and rounds once to float32. The projection
kernel converts each sample in a register and accumulates with float32
FMA. A C++ graph can set `allow_u8_rounding` on an individual matrix
product to accept this order even before a sensitive operation such as
an eigensolver. This may change individual eigenvectors when eigenvalues
are close. The default retains source rounding for sensitive readers.
The Python tracer continues to use its existing batched Matmul factory.

The NumPy registry opts into additional offers with `numpy::optimizer`. A map can combine up to 64 stages, including shared expressions, transposes, and broadcast operands. It reuses intermediate values at the same coordinates and leaves externally observed values available to other consumers. A float32 to uint8 cast truncates finite values toward zero and wraps modulo 256. Nonfinite values become zero.

Cooperative fusion targets recurring work. Constant producers retain their original graph IDs, edges and other consumers. NumPy algebra maps can embed a constant float32 input with exactly one element, including a view or a reduction with retained axes. During compilation, Holoflow runs just the deterministic dependencies needed for those values on the section stream. Eligible operations include NumPy literals, array operations, elementwise math and reductions. An external source anywhere in the chain keeps the input as a buffer.

The generated CUDA source contains the exact float32 bits of each embedded input and any extrema initial values. The launch omits those input pointers. Compiled graph reports mark the producers evaluated during compilation. The scheduler reuses their device outputs and initializes remaining constants once. Changing an embedded value on recompilation selects a kernel for the new value.

Writable aliases and task-owned storage prevent early evaluation, even through views. A constant needs persistent storage. Connecting it directly to an input that acquires a new buffer each iteration, such as a batch queue, is unsupported.

Global minima and maxima with the same input and mask can share one reduction. The compiler generates the expressions before the reduction and after broadcasting the reduced values using ordinary scalar operations. The grid kernel retains samples across a grid synchronization for up to 262,144 pixels when cooperative launch and occupancy permit. Otherwise two kernels compute the extrema and then recompute the input expression while writing the result. Both paths support CUDA Graph capture.

For a compact, zero-offset uint8 stack with a power-of-two plane count from 2 through 64, `cuda-reduce-broadcast` can combine a float32 cast, a leading-axis sum or mean with `keepdims=True`, and a binary operation between the cast and the statistic in either operand order. Each thread retains one column of samples. The largest possible sum is 16,320, and division by the plane count is exact in float32. Neither intermediate can have another consumer. For a matching float32 subtraction outside this cast specialization, a `cuda-map` can specialize the broadcast indexing alone. See the [paired centering comparison](../../bench/fusion/svd_projection.md#paired-centering-comparison).

Python can express one uint8-to-float32 cast before a multi-reader batch queue. The cooperative planner tries a byte queue when a private upload feeds the cast and the queue preserves packet boundaries. Each reader may consume the result directly or through private, order-preserving views. The planner accepts the change only if the selected matrix products absorb every conversion. A shared upload, existing owner, contested view or unsupported product keeps the original shared cast. Queue placement, capacity and reader count stay as traced. This matters because the integer Gram implementation rounds after the entire dot product. See the [PCA comparison](../../bench/fusion/pca_u8.md).

Complex conjugation can cancel another conjugation, commute with declared equivariant operations and transposes, or disappear at an invariant operation such as magnitude. For complex matrix multiplication, toggling conjugation on both inputs and the output gives an equivalent computation. cuBLAS can absorb a conjugation on a transposed operand. The planner compares remaining reads and writes in bytes, then additional kernel launches. It keeps the original graph on ties. The recipe records both costs and the selected transform mask (bits 0 and 1 for the operands, bit 2 for the output). Common matrix multiplication traffic is excluded. These estimates do not model cache residency or cuBLAS algorithm selection.

For changes to the algebra and cost model, the CPU tests build independently of the CUDA targets.

```powershell
.\.codex-msvc.cmd cmake --build --preset build-Release --target numpy_optimizer_test
.\.codex-msvc.cmd ctest --preset test-Release -R numpy::optimizer
```

For generated kernels, build `_fusion_gpu` and run `ctest --preset test-Release -R '^FusionV2Compiler$'`. During graph compilation, NVRTC compiles each new scalar expression. Dense maps can reuse the compiled program across element counts. Changing an embedded literal changes the generated source and its cache key.

The separate `scipy` target registers `scipy.ndimage.correlate1d`. Python applications can compose these operators with NumPy nodes. HoloDoppler defines recording levels and zero-safe division in its [postprocessing helpers](../../example/HoloDoppler/holodoppler/computations/postprocessing.py).

With cooperative fusion enabled, a forward `numpy.fft.fft2` can combine with a leading-axis sum when the caller accepts an unordered accumulation. For example, `hnp.sum(hnp.abs(hnp.fft.fft2(planes, allow_atomic_sum=True)), axis=0)` may qualify for a contiguous stack of complex64 planes. The operations between the FFT and the sum must be supported unary operations ending in float32. Only the final sum can leave the fused region. A dependent calculation that needs the source reduction order keeps the ordinary sum.

The cuFFT store callback applies normalization before the unary operations, then adds each result atomically to its pixel. It uses float32 addition with atomic compare-and-swap to preserve subnormal contributions. The destination is cleared on each execution. Addition order can change rounding or overflow behavior, so both FFT2 factories require explicit opt-in. If callback setup fails, a separate kernel transforms and sums the planes.

### Hermitian symmetry

Algebraic simplification can keep a real input's temporal FFT in one-sided storage while preserving the public full shape. The optimizer accepts a contiguous float32 stack `[T,H,W]` on axis 0 or a single packet `[1,T,H,W]` on axis 1. Both layouts accept axis −3. A private uint8 or uint16 conversion can be absorbed on load. The optimizer tracks modular frequency reflections and conjugation separately. This path accepts lengths 3 through 65,536, up to `INT_MAX` elements, and native frequency order. It retains the original normalization at each transform.

The compiler maps requested bins to `min(k, (-k) % N)`, including a single representative for DC and for Nyquist at even lengths. Use `take` on axis 0 with a private vector of constant uint32 indices, or contiguous plane slices followed by a copy or concatenation. Unique in-range bins can appear in any order. Dynamic, repeated or out-of-range indices retain the ordinary gather semantics. The temporal R2C still produces all `N // 2 + 1` planes. Subsequent independent FFT2 operations can run on just the selected representatives.

For a spatial spectrum S of a real temporal input, `S[-k,q] = conj(S[k,-q])` where `-q` reverses both spatial frequencies modulo their dimensions. The inverse load callback uses this rule **before** multiplying by the requested plane's transfer. It works with asymmetric and complex transfers in either operand order. A proven real even transfer preserves the symmetry and allows a compact inverse too. The proof tracks signed unit frequency grids through singleton reshapes, recognizes both `square(k)` and `k * k`, and covers scalar broadcasts and combinations of even expressions by addition, subtraction, multiplication and clipping. An arbitrary real array gets the general inverse path.

A spatial multiplication *before* a forward FFT2 can break the symmetry. The compiler can reconstruct each sign on load or share the input and four real products in the preceding transform's store callback. Both signs then need separate transforms. The planner compares expanded producer writes with saved coefficient reads. On a tie after a compact inverse it favors fewer products. Standalone products use load callbacks by default. The cost estimate counts logical FFT and materialization payloads and breaks ties by launches. It does not predict DRAM traffic or cuFFT internals.

| Execution path | Operation |
|---|---|
| `cufft-r2c-load` / `fft-r2c-separate` | Read sensor samples through a callback or an explicit conversion and emit one-sided storage for downstream operations |
| `cufft-hermitian-compact` | Keep representatives through compatible transforms and expand at output |
| `cufft-hermitian-inverse` | Expand and multiply at inverse load |
| `cufft-hermitian-load` | Reconstruct signed input on forward load |
| `cufft-hermitian-paired` | Store both input products directly from the preceding transform |
| `cufft-hermitian-paired-store` | Read previously queued representatives, form paired products together and project at spatial FFT store |
| `fft-hermitian-separate` | Use explicit conversion, product and projection kernels if callbacks are unavailable |

Final conjugation, magnitude, squared magnitude and a materialized spatial-axis swap can be absorbed where supported. cuFFT algorithms can differ in float32 rounding.

Across a queue, [real_spectrum](include/numpy/detail/spectrum.hh) returns the one-based representative indices and a signed one-based lookup. A negative entry asks for conjugation. The lookup preserves output order and multiplicity. For example, the half-open ranges `[7,14)` and `[18,25)` at length 32 use eight representatives, bins 7 through 14. A spatial FFT additionally reflects both spatial axes when recovering the conjugate plane. The expansion and product kernels also support a leading batch of independent compact packets. The temporal FFT optimization itself requires a single packet.

Holovibes uses this representation for eligible FFT previews with both passes enabled. The angular spectrum task uses the lookup in the inverse load callback before applying its complex transfer. Fresnel's complex lens requires a spatial FFT for every requested signed plane. The default expands during FFT load. Setting `pair_products` on the private expansion lets a separate kernel share the input and coefficient across signs when each sign has at most one destination. The [Holovibes study](../../doc/agents/fusion-and-decomposition.md) includes the measured comparison.

A shared full-band spectrum can stay compact across multiple tasks and cooperative regions. The planner estimates the savings across compatible branches and charges one expansion per value needed in dense form. For example, an observer can collect all temporal bins while a downstream spatial FFT transforms only the representatives. A shared selection of sparse bands, unsupported layouts or an unfavorable estimate can leave the graph dense or require earlier expansion. Unsupported operations and public outputs always get all requested planes. The private tasks `numpy._r2c`, `numpy._representatives` and `numpy._expand` implement the same representation changes when fusion is disabled or a combined backend is unavailable.

See the [OCT](../../bench/fusion/oct_r2c.md) and [paired product](../../bench/fusion/bidirectional_fresnel.md) comparisons for the GPU validation procedures.

### Temporal FFT and weighted sums

For a centered real matrix `X`, the algebraic planner can compute selected Fourier rows after a chain of matrix products. It evaluates `B @ (A @ X)` in source order. The selected transform first adds or subtracts opposite samples, recursively grouping the sums for even frequencies. These operations preserve exact cancellations before multiplication by rounded Fourier coefficients. Real and imaginary rows share one real product. The output restores conjugate partners and the requested bin order.

The planner checks for leading-axis mean subtraction, default matrix arithmetic, private intermediates, 32 or 64 time samples and at most one quarter as many distinct conjugate representatives. Each factor has at most 64 rows and columns. To limit amplification, the planner tracks bounds on matrix norms through operations such as transpose and slicing. For literal matrices, all nonzero entries must have the same power-of-two magnitude. Absolute row and column sums must be at most one and at least one of those sums must equal one. This includes permutations and simple averaging maps. Eigenvector matrices and binary column masks provide another source of bounded maps.

For a residual `X - A @ X`, the planner keeps both source terms and the subtraction. The two terms must have identical shapes. Eligibility requires either an orthogonal projector with matching transposed factors or a chain with at least one factor whose spectral norm is bounded by `1 / sqrt(2)`. Even an orthogonal projection can have a perfectly cancelled frequency. A later operation that can amplify a residual blocks the selected-row rewrite. Independent FFT input fusion may still apply.

These bounds apply to individual matrices. Rounding can still accumulate in long chains or dominate a nearly empty frequency bin. Set `algebraic_simplification=False` to preserve the original order of operations. The compiled graph labels the generated constant `Fourier rows`. See the [linear examples](../../bench/fusion/README.md#shared-conversions-and-linear-maps) and the [SVD recording study](../../bench/fusion/svd_projection.md).

For a compact three-dimensional stack of uint8 or uint16 frames, the cooperative optimizer can absorb a real float32 cast into a forward, unscaled FFT along axis 0. The `cufft-sensor-load` callback converts each sample to a complex value with zero imaginary part. An unaligned packet stride or unavailable callback selects `fft-sensor-convert`, which converts into an aligned complex buffer before cuFFT. A shared cast stays visible to its other consumers.

For a compact float32 stack `P`, two to four leading-axis sums can share a single pass. At most one may be unweighted. Both `sum(P * A, axis=0)` and `sum(A * P, axis=0)` qualify when `A` is a constant float32 tensor of shape `(planes, 1, 1)`. The `cuda-weighted-sums` kernel returns separate images, preserving float32 product rounding and the eight partial sums of the ordinary plane reduction. The FFT2 store can still compute `P` as squared magnitude. If another consumer needs a weighted cube, the separate operations remain available. See the [operand-order experiments](../../bench/fusion/README.md#spectral-expressions).

## Reduction implementation

For compact time-major input, adjacent warp lanes read neighboring pixels while eight warps share the frequency loop. Short contiguous component rows use a warp per pixel. Full-array sums use block partials and a final reduction. Other axis combinations and views use their descriptor strides. The implementation uses the layout findings from the [absolute reduction study](../../bench/fusion/ABS_REDUCTION_PROFILE.md).

The standalone test links only the new node target. Pass `--measure` to `numpy_nodes_test` in the Release test build to time the individual sum node after warm-up.

One Release run on a GeForce RTX 5090 measured the following means over 100 standalone FP32 sums, using the same input buffer after one warm-up. Elapsed time includes host submission and final device synchronization. These are local measurements and will vary with clock and cache state.

| Input shape | Axis | Mean per sum |
|---|---:|---:|
| (32, 320, 512) | 0 | 16.09 µs |
| (64, 320, 512) | 0 | 13.58 µs |
| (163840, 16) | 1 | 15.98 µs |
| (2048, 1024) | 1 | 10.15 µs |
