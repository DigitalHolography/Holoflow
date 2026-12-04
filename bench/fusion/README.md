# Fusion corpus

The corpus compares alternative implementations of an observable primitive graph. Generation needs Python's standard library. GPU evaluation uses the repository's Release build, CUDA toolkit and existing examples environment with NumPy. Run these commands from the repository root.

```powershell
cmake --preset msvc-multi
cmake --build --preset build-Release
uv run --group examples python bench/fusion/study.py generate
uv run --group examples python bench/fusion/study.py evaluate
uv run --group examples python bench/fusion/study.py report
```

All commands accept `--out`, `--family map|fft`, `--seed`, and `--case <id>`. Generate a larger corpus in a separate directory with `generate --extra 10 --seed 23 --out build/fusion-23`. Evaluation reads the generated manifest. Each evaluation creates a new run. Use `report --run <run-id>` to export one run. The build-tree Python benchmark module can be selected with `evaluate --binary-dir`.

## Files and records

Open `build/fusion/report.html` in a browser after running `report`. Each graph lists every size and shows the three buffer conditions side by side. Each cell gives a candidate's median time, speedup against the primitive in that condition and retention decision. Expand **Evidence** for individual timing rounds, paired wins, sweep costs and rejection reasons. Older single-condition runs retain their original presentation.

- `seeds.json` describes curated lineages and their provenance. The default corpus includes single-property mutations. Extra cases combine mutations, including insertion of pointwise operators. Every descendant of the LSCI seed stays in the held-out split.
- `cases.jsonl` contains one case per line. Its X contains named input ports with device tensor descriptors, input recipe and seed, primitive nodes with Holoflow type and settings, port-numbered edges, required outputs and numerical tolerances. An input port is a source outside the replacement region. Node names identify roles within a seed.
- Each candidate declares ordered replacement regions, incoming edges and exported values. Unlisted nodes execute as primitives. Removing a value used outside the region makes that replacement invalid. Candidate IDs include the X ID, backend, regions and implementation options. They are stable across targets. Generated IDs use canonical sorted-key JSON and a schema version. Changing input distribution semantics, graph semantics or the meaning of an implementation option requires a schema version bump.
- `runs/<run-id>.jsonl` holds target and revision information, verification outcomes, raw timing rounds and rankings. Each run references an immutable snapshot in `catalogs/`, so older runs remain reportable after regenerating the manifest.
- `xy.jsonl` exports the primitive `x` and candidate descriptions with their labels in `y.results[candidate_id]`. The `semantics` field holds the curated judgment and its reason. The sibling fields record availability, validation, actual backend and timings. `reference.jsonl` is a checked-in, portable sample of the input catalog. Run `python bench/fusion/test_corpus.py` to validate it.

## Execution and interpretation

The map runner emits one explicitly typed CUDA statement per primitive. The primitive schedule materializes each intermediate in a separate kernel. Each contiguous partition uses the same emitter. In corpus v2, the FP16 round-trip-and-square case compares implementations that preserve the casts with a candidate marked `elide_half` that keeps the intermediate in FP32. Both are eligible under a relative output tolerance of `2e-3`, with an absolute allowance of `2^-38` times the reference peak for squared values near zero. Every observable output must match its expected shape and dtype. Map cases also check the sign of zero.

FFT candidates use Holoflow task factories on device-resident buffers. The primitive schedule executes each graph operation separately. Individual FFT tasks retain their normal implementation, including callbacks for transform normalization when applicable. The alternatives move work across operation boundaries using generated magnitude/power maps, cuFFT callbacks, or the existing cuFFTDx Fresnel implementation. The supported DX fixture has 320 × 512 planes and a bounded-error output contract shared by all its candidates.

The separate compiler check traces the FFT graph once and compiles it with fusion disabled and enabled. A single finite zero frame drives its input literals. Its compiled markers describe the graph rewrite. Timed backend labels come from the resident runner's actual factory setup and fallback diagnostics.

The runner checks every observable output against NumPy and the primitive schedule. Semantic eligibility, runtime availability and numerical agreement have separate fields. A validated sample under an approximate contract still carries its original eligibility assessment. A setup or validation error is retained as evidence and makes the evaluation exit nonzero. A fallback is validated and measured under its observed implementation and excluded from the requested-backend ranking.

### Size and cache conditions

The default evaluation crosses every graph with four size tiers and three buffer conditions. To restrict a run, repeat `--size original|small|near|large` and/or `--mode same|rotating|evicted` on `evaluate`. For example:

```powershell
uv run --group examples python bench/fusion/study.py evaluate --family map --size original --size near --mode same --mode rotating
```

Tier targets apply to the logical bytes of the primary input. Small, near and large target 1/16, 1 and 4 times the device's reported L2 capacity. The runner rounds a batch or non-transform dimension to a legal extent, preserves odd map lengths, strides, scalar operands, lenses and transform geometry, and measures coincident shapes once. The catalog records the actual descriptor and links its content ID to the original case via `parent_id`. Physical storage, other operands, outputs and intermediates can make the working set larger than the primary input.

| Condition | Buffer behavior |
|---|---|
| Same buffers | Warm the graph, then replay with identical addresses. |
| Rotating buffers | Cycle through disjoint slots for every dynamic input and required output. The logical input/output footprint of the complete ring exceeds twice L2 with at least two slots. Constants, intermediate buffers and FFT plans are shared. Each slot has a captured CUDA graph and the cursor continues across rounds. Alternate slots use a second seeded input. Validate the second slot and slot zero after wraparound. |
| Same buffers + L2 sweep | Immediately before **each** replay, read a disjoint buffer four times the L2 size using coalesced cache-global loads. GPU timestamps exclude the sweep from graph time and record its duration separately. This models eviction by competing traffic. The report includes a half-L2 read probe, warm and after the sweep, to check its effect on the target. |

Graph time is GPU microseconds per resident replay. Every mode places identical one-thread timestamp kernels immediately before and after the workload inside the captured graph. The kernels read the device-wide nanosecond `%globaltimer`. The host collects timestamps after each batch. This avoids host submission gaps seen with CUDA events on WDDM. Capture, allocation, compilation, host transfers and correctness checks occur outside timing. Seven rounds interleave the available candidates and conditions. Each sample accumulates at least 20 ms of GPU work including any eviction. Raw records preserve graph time, sweep time, repetitions, ring geometry, probe measurements and minimal-work replay controls. The fixed-address minimal graph measures the timing floor, which matters for small workloads. Historical runs timed batches of uninterrupted graph replays and used a different timing protocol.

Rankings are independent for each size and mode. Compare speedups within a column. Absolute times across columns can also reflect clock state and memory scheduling after the sweep. The probe records each paired round and flags whether its post-sweep median exceeds its warm median. Medians within 2% of the fastest form a tied set. A slower median winning a paired round against the fastest makes the result inconclusive outside that tie band. One measured candidate yields `no comparison`. The separate production compiler check runs on original-size FFT fixtures.

## Existing fusion inventory

| Family | Primitive expression and current replacement | Decision and constraints |
|---|---|---|
| Fresnel FFT | Lens multiply, FFT2 and optional magnitude become cuFFT load/store callbacks. FP16 magnitude/mean and tiled variants use specialized paths. | [FFT lowering](../../src/python/fft_fusion.hh) checks axes, types, constant lens, strides and users. [cuFFTDx Fresnel](../../src/holotask/src/syncs/fresnel_diffraction/fused_f16.cc) has explicit shape and architecture gates. |
| Temporal power and inverse projection | FFT, magnitude and square, optional sliced bands, or inverse FFT2 followed by real/magnitude become FFT store callbacks. | [FFT lowering](../../src/python/fft_fusion.hh) checks layouts, sharing, axes and band structure. The [FFT factory](../../src/holonp/src/fft.cu) and [FFT2 factory](../../src/holonp/src/fft2.cu) have separate-kernel fallback paths. |
| Matmul and PCA | Casts, transposed Gram operands and sliced projection coefficients specialize to FusedMatmul. PCA also has coarse native implementations. | [Matmul lowering](../../src/holotask/src/syncs/matmul_lowering.cc) checks input identity, view geometry and replacement inference. [Production PCA](../../src/holotask/src/syncs/pca.cc) uses classic cuBLAS and cuSOLVER and has a cuSolverDx eigensolver path. The [PCA benchmark](../pca/README.md) uses CUTLASS for fused tile loads/GEMMs. It documents the current MSVC restriction for cuBLASDx. These backends are cataloged for future PCA cases. |
| Phase correction | Zernike phase synthesis, complex exponential and field multiply, with eligible FP16 conversions, become FusedPhaseCorrection. | [Phase matcher](../../src/python/phase_fusion.hh) validates coefficient slices, constants, ownership of intermediates and inferred output. |
| Spatial flat-field | Decomposed spatial correction becomes FusedSpatialFlatfield. A guarded positive divide can also move into the terminal Gaussian correlation. | [Flat-field matcher](../../src/python/spatial_flatfield_fusion.hh) checks exact scalar values, operand identity, axes and uses. |
| Shack–Hartmann, Zernike fit and Filter2D | Tagged primitive recipes become specialized tasks. | [Recipe matcher](../../src/python/slope_fusion.hh) reconstructs the recipe and verifies settings, edges and external consumers. |
| Fast registration | ROI centering, conjugate product and phase multiplication feed FFT callbacks. Registration also selects a dot product and phase-ramp task. | [Python graph construction](../../example/python/holography_demo/scientific.py) explicitly selects these variants before compilation. |

## Extending the corpus

Add a seed with a source and split. Its builder supplies a primitive graph and candidate regions. Introduce paired variations before combining them in seeded generation. Add the corresponding primitive semantics to the NumPy interpreter and execution path, then add a rejection or counterexample test. Backend-specific checks belong in the evaluator. GPU telemetry and timing results belong in run records. Keep example generation deterministic and runnable without importing NumPy or initializing CUDA.
