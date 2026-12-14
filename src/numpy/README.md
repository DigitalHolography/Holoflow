# CUDA NumPy target

Use `with holoflow.numpy.target():` during tracing to select qualified native factories. The library links to Holoflow core and curaii. Its registry contains standalone CUDA factories for packet math, constants and views. The recording source, transfer, queue and sink belong to the enclosing graph. The runtime records eligible compute sections into CUDA graphs and replays them for subsequent packets.

| Operation used by HoloDoppler | Contract |
|---|---|
| abs, conj | Float32 and complex64 inputs, including positive-stride views. Magnitude uses float32 hypot and returns positive zero at zero. Infinity dominates NaN for hypot. Conjugation negates the imaginary component, including signed zero. |
| arange | Generates a nonempty float32 device range with an exclusive stop. Bounds and step must be finite and the step nonzero. |
| scale | Maps a contiguous float32 image to float32 levels in [0, 255], saturating and rounding half up. The default uses the finite extrema over the entire input. Constant auto-scaled images and nonfinite samples become zero. Supply `bounds=(low, high)` for a fixed range. |
| exp | Elementwise float32 or complex64 exponential. A purely imaginary input produces a unit-magnitude phasor to float32 precision. |
| square | Float32 or complex64 multiplication. Real inputs use multiplication with float32 output, including positive zero for either zero sign, positive infinity on overflow, and propagation of NaN. Strided inputs are supported. |
| add, multiply | Right-aligned singleton broadcasting on float32 and complex64 device tensors. Float32 and complex64 operands produce complex64 when either input is complex. CUDA floating-point arithmetic applies, including NaN for a real zero multiplied by infinity. |
| sum | Reduce float32 input along the specified axes, accumulating in float32. Parallel summation can differ in rounding from NumPy. NaNs propagate, as does NaN from combining opposite infinities. |
| fft.fft, fft.fft2 | The recording graph uses complex64 input and output with the configured normalization. The 1-D transform accepts a selected axis; the spatial transform uses the last two axes. Nonfinite inputs can contaminate an entire transform. |
| fft.fftshift | Circularly shift selected axes by half their extent rounded down, preserving dtype and values. |
| matmul, linalg.eigh | Matmul accepts two 2-D float32 or complex64 matrices of matching dtype, including transposed matrices and leading-dimension padding. Eigh consumes the selected triangle of a finite 2-D symmetric float32 or Hermitian complex64 matrix. It returns ascending float32 eigenvalues and eigenvector columns of the input dtype. CUDA and cuSOLVER API errors propagate. Per-matrix convergence status stays on the device, so nonconvergence does not raise an exception. Vector phases and bases in repeated eigenspaces are implementation dependent. |

Device arrays are nonempty. Holoflow represents a scalar, including a full reduction result, with shape (1,). No NumPy floating-point warning or `seterr` API is implemented. Device literals accept rectangular float32, uint8 and uint32 arrays and float32 or complex64 scalars. Casts support camera uint8/uint16/uint32 and floating-point inputs with float32 or complex64 output. Complex-to-real casting takes the real component. Arrays support up to twelve axes. Slice accepts integer indices and nonempty slices with positive steps. Reshape and transpose preserve storage where strides permit. Copy and concatenate materialize contiguous device outputs.

For contiguous 32 × 32 float32 inputs, `linalg.eigh` uses single-matrix cuSOLVER Jacobi for either stored triangle. Other sizes, strided views and complex64 inputs retain the padded cuSOLVER solver. The [RTX 3090 study](../../bench/fusion_v2/pca_eigh.md) reports throughput and image differences for the 16 weakest PCA modes.

Inside `numpy.target()`, `scale(x).astype(uint8)` traces two nodes. A float32 to uint8 cast alone truncates finite values toward zero and wraps modulo 256. Nonfinite values become zero. The cooperative planner can combine a scale and cast, optionally absorbing a preceding equal-shape `divide_or_zero`. It keeps them separate when the intermediate is also requested. The single-launch automatic kernel requires at most 262,144 pixels per image, cooperative launch support and enough resident blocks. Otherwise the fused task uses two passes. Both paths support CUDA Graph capture.

The standalone target also provides float32 spatial correlation for
`holoflow.scipy.ndimage.gaussian_filter` inside `holoflow.numpy.target()`.
The two spatial passes share one device weight vector. `divide_or_zero` masks
zero denominators for flat-field correction. Both operations support CUDA Graph capture.

With cooperative fusion enabled, forward `fft2(..., allow_atomic_sum=True)` can opt into a fused leading-axis float32 sum over a contiguous stack of spatial transforms. A unary chain converts the complex output to float32. The store callback applies normalization before this chain, then adds the result atomically to the corresponding pixel. The destination is cleared on each execution and floating-point addition order can vary. If callback setup fails, a separate kernel transforms and sums the planes.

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
