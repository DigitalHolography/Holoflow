# Fusion corpus

The corpus compares alternative implementations of an observable primitive graph. Generation needs Python's standard library. GPU evaluation uses the repository's Release build, CUDA toolkit and existing examples environment with NumPy. Run these commands from the repository root.

```powershell
cmake --preset msvc-multi
cmake --build --preset build-Release
uv run --group examples python bench/fusion/study.py generate
uv run --group examples python bench/fusion/study.py evaluate
uv run --group examples python bench/fusion/study.py report
```

All commands accept `--out`, `--family map|fft|reduction|matmul`, `--seed`, and `--case <id>`. Generate a larger corpus in a separate directory with `generate --extra 10 --seed 23 --out build/fusion-23`. Evaluation reads the generated manifest. Each evaluation creates a new run. Use `report --run <run-id>` to export one run. The build-tree Python benchmark module can be selected with `evaluate --binary-dir`.

To reproduce the [Python and C++ pipeline audit](PIPELINE_COVERAGE.md), generate the corpus, run `evaluate --pipeline-audit --size original`, then run `report`. The selection includes the five Fresnel input types. Search for a pipeline function or case name in the dashboard. Each audited case lists its source sites. Proposed implementations appear as **not implemented** alongside the timed primitive and any executable partial fusion. Their eligibility remains open and they receive no timing or rank.

## Cooperative host study

Python pipelines can opt in with `graph.compile(cooperative_fusion=True)`. The compiler asks registered factories for typed scalar contributions and host capabilities after type inference. It checks external input and output ports, selects compatible offers in descending order of absorbed node count, then reruns inference before assigning storage. `fuse_tasks=False` disables this pass as well. The executable's `cooperative_paths` dictionary records the implementation built for each replacement. Its `cooperative_stages` dictionary gives the original node names in evaluation order.

The CUDA map host supports contiguous unary chains and intermediate exports. The FFT host accepts forward one-axis CF32 transforms and a post-chain producing F32. Its single output is the transformed value. Its dual outputs are the normalized CF32 spectrum on port 0 and the transformed value on port 1. Callback setup can fall back to cuFFT followed by a generated map with the same ports. The Sum host accepts a unary chain over contiguous F32, one reduction axis, and `keepdims=False`. A separately observed intermediate can require splitting the chain.

The Mean host accepts a contiguous unary chain ending in F32, reduces one axis, and preserves the inferred output shape for either value of `keepdims`. It accumulates the transformed samples directly and exports the mean. This covers complex magnitude into the XY M0 mean and square into the second LSCI mean. The FFT2 host accepts forward and inverse transforms, including a complex trailing-shape load operand and a real-valued store chain. Its inverse path applies the requested normalization before the store chain. The registration acceptance test uses a shared phase ramp and the Real task's CF32-to-F32 contribution.

Every audited pipeline now runs through host discovery. At original size, **Compiler evidence** includes the selected production paths and absorbed node names with specialized FFT rewrites disabled, alongside the ordinary compiler result. A manually selected native task appears as a separate candidate.

To compare these offers, generate the corpus and run `study.py evaluate --hosts-only`, then `study.py report` using the command prefix above. This runs the production host factories against their primitive and split alternatives in every configured size and cache mode. Look for **cooperative pick** in the case matrix. Each host layout gives the absorbed chain in brackets and the mapping to physical output ports. **Evidence** records the actual execution path, including fallback. The compiler pick and the measured winner are independent.

## Files and records

Open `build/fusion/report.html` locally after running `report`. The offline dashboard embeds its data and opens on the latest included run. Use the run selector for historical timings. **Cases** opens the primitive graph and the side-by-side measurements. Expand **Evidence** for timing rounds, paired wins and validation details. A bracket in a map candidate's layout represents one workload kernel.

**Patterns** plots validated fusion speedups against the primitive for the same graph, shape and buffer mode. Select a point to see its measurement. The initial plot shows the original size and same buffers. Additional selections produce separate panels. Decision bars show the saved rankings, including when a filter hides a competitor.

**Exceptions** summarizes shadow-checker coverage, disagreements with expected labels and structural rejections. It counts each parent case and candidate once across sizes and buffer modes. Runtime issues retain their size and mode. The buffer-mode comparison shows where the retained set changes and where a decision becomes inconclusive.

Source and seed provenance describe the referenced fixture. Construction describes how a particular case was produced, so a seeded fuzz variation can also have a HoloDoppler source. Candidate fusion tags describe the replacement region. One FFT candidate can have both input and output fusion. An explicit `fusion_kinds` list on a candidate supports additional kinds when corresponding implementations are added.

- `seeds.json` describes curated lineages and their provenance. The default corpus includes single-property mutations. Extra cases combine mutations, including insertion of pointwise operators. Every descendant of the LSCI seed stays in the held-out split.
- `cases.jsonl` contains one case per line. Its X contains named input ports with device tensor descriptors, input recipe and seed, primitive nodes with Holoflow type and settings, port-numbered edges, required outputs and numerical tolerances. An input port is a source outside the replacement region. Node names identify roles within a seed.
- Each candidate declares ordered replacement regions, incoming edges and exported values. Unlisted nodes execute as primitives. Removing a value used outside the region makes that replacement invalid. Candidate IDs include the X ID, backend, regions and implementation options. They are stable across targets. Generated IDs use canonical sorted-key JSON and a schema version. Changing input distribution semantics, graph semantics or the meaning of an implementation option requires a schema version bump.
- `runs/<run-id>.jsonl` holds target and revision information, verification outcomes, raw timing rounds and rankings. Each run references an immutable snapshot in `catalogs/`, so older runs remain reportable after regenerating the manifest.
- `xy.jsonl` exports the primitive `x` and candidate descriptions with their labels in `y.results[candidate_id]`. The `semantics` field holds the curated judgment and its reason. The sibling fields record availability, validation, actual backend and timings. `reference.jsonl` is a checked-in, portable sample of the input catalog. Run `python bench/fusion/test_corpus.py` to validate it.

## Cooperative pointwise discovery

A synchronous factory can implement `ITaskFactory::pointwise(inputs, settings)` for a concrete signature. It returns a pure CUDA device function, its entry point and output dtype. Parameters are ordered by input port. A nonparticipating factory returns an empty optional. The CUDA map backend supplies scalar or flat strided loads, calls the functions, and stores each graph-visible value. For example, the complex magnitude from the Abs factory also serves its cuFFT store callback.

The function receives scalar arguments by value and returns one scalar. Each contribution compiles in its own namespace. Give the entry name and device source static storage because the hook returns string views. The [Square factory](../../src/holonp/include/holonp/square.hh) shows a unary contribution, and the [Conversion factory](../../src/holotask/include/holotask/syncs/conversion.hh) selects an implementation from the input dtype and settings.

Generation stays portable. During evaluation the study queries the Release registry, grows connected regions and rejects cyclic contractions. It measures each distinct schedule once per size and buffer condition. The immutable catalog saves the factory declarations, schedule membership and metadata ablations. The evaluator's separate numerical checks still cover every output against NumPy and the primitive schedule.

Open a case and scroll to **Policy comparison** for the measured winners under primitive only, single-output linear fusion, linear fusion with required exports, and full pointwise graph fusion. A linear region may have a consumer outside the region. Full graph fusion also admits internal forks and joins. The compiler can use task declarations independently of this study. Production pipelines continue to use their existing lowering paths.

**Task contributions and metadata ablations** shows what happens to discovery when one scalar function, input layout or value's external uses are withheld. Unknown external uses force a conservative export. A schedule already writing that value can survive. Additional conservative schedules are recorded separately and have no timings unless they coincide with a measured schedule. These results describe the information this planner relies on.

For a single-policy ablation, run `evaluate --policy primitive|linear|exports|graph`. A selected policy limits the schedules that execute. Omitting the option includes all four policies and the existing curated controls in a single measurement run.

The **Case eligibility** filter evaluates the complete graph's proposals before applying candidate filters. Select **Zero eligible candidates** for cases with no positive checker verdict. **Has unknown candidates** flags cases with outstanding obligations. The LSCI fork, two-tap chain and held-out diamond exercise internal branching, multiple exports and reconvergence.

## Paired contract experiments

The same graph can admit one implementation and rule out another. Use **Contract verdict** to filter predictions, then open a candidate's **Evidence** to see its input bindings, exports, traversal requirements and comparison with the expected label.

| Case | What changes | Independent check |
|---|---|---|
| `map-abs-power / shared` and `branch` | One map kernel computes `abs(x)` and its square. One proposal exports the square. A second exports both values. | Replay the bindings to find the missing graph output or branch input. With both exports, compare all graph outputs against the primitives and NumPy, including after rotating buffers. |
| `reduce-minmax` | Sibling min and max can share a traversal of one finite F32 input. In rank three, axes 0 and −3 coincide. Changing just the max axis to 1 preserves the output shape for this fixture. | Compare the single-traversal maximum with the maximum over the requested axis. The negative record includes the first differing element. |
| `reduce-square-mean` | The HoloDoppler LSCI second moment consumes squared samples inside a mean over axis 0. Its paired fixture also requests the full squared array. | Compare the mean with NumPy and the native primitive schedule. In the shared variant, replay the bindings to identify the missing squared array. |

`contracts.assess` consumes the primitive graph and proposed regions, backend and options. Its boundary checks cover required outputs, outside consumers and incoming ports. Declared traversal capabilities cover typed pointwise maps, sibling min/max and square followed by mean. A positive verdict concerns the proposed lowering and input domain. Eligibility, numerical validation and measured speedup are separate observations. The evaluator attaches the checker result after executing the existing evaluation protocol.

Each proposal has a `contract` record with a verdict and evidence. A paired fixture supplies an explicit expected label. Other labeled cases use their saved catalog judgment. Unknown covers unmodeled obligations, including FFT backend capabilities and FP16 elision. A missing required output can still reject such a proposal. Baselines are excluded from coverage. Historical runs show **Not assessed**. New paired negatives also store an independent `counterexample` in the candidate result.

## Execution and interpretation

### Fresnel diffraction

The `fresnel-diffraction` cases compute `abs(fft2(field * lens))` on 32 independent planes of 320 × 512 pixels. The quadratic phase lens uses 852 nm light, a 0.492 m propagation distance and 20 µm pixels. Each result is an unshifted F32 magnitude image. Input storage is U8, U16, F16, F32 or CF32. F16 samples are rounded before propagation, then widened for the same single-precision FFT and F32 output.

| Dashboard backend | Work inside the timed schedule |
|---|---|
| `primitive` | Widen U8, U16 and F16 inputs to F32, multiply by the lens, run FFT2, then take magnitude in separate tasks. |
| `host-FFT2` | The row marked **cooperative pick** folds widening (when required) and the lens multiply into the load callback, and magnitude into the store callback. The other bracket layouts measure partial offers. |
| `fresnel-compiled` | The specialized compiler rewrite folds the lens multiply into the cuFFT load callback and magnitude into its store callback. The load callback also widens U8 and U16. F16 uses a separate widening task. |
| `fresnel-manual` | Call the existing `FresnelDiffraction` task with its internal lens and magnitude output. U8, U16 and F16 use a separate conversion to F32. |

Deterministic camera samples drive each run. Input generation, lens construction, plan creation and transfers happen outside GPU timing. The compiler check separately reads a camera recording and runs the same decomposed Python trace with fusion disabled, cooperative FFT2 enabled alone, and specialized FFT fusion enabled. It also executes the manual task and checks all four outputs against NumPy. The [Python example](../../example/python/fresnel_fusion.py) exposes these four modes for a recording.

The Fresnel acceptance test disables specialized FFT rewrites. At the reference shape of 32 × 320 × 512 it checks which nodes the real compiler absorbed, that the running FFT2 task installed both callbacks, and that every output matches NumPy for all five input types. A smaller regression fixture changes the lens to a per-column operand, adds a square root after magnitude, and checks both callback execution and fallback with rotating field and operand buffers. The study measures competing schedules without a timing threshold in the test.

The original cooperative interface described a unary chain with a host at one end. `Multiply` already supplied complex multiplication through its specialized `fft_fusion()` hook. Cooperative discovery queried `pointwise()`, skipped nodes with two incoming edges, and could bind only one external input. The full candidate never reached selection.

FFT2 now accepts scalar contributions before and after the transform. `Multiply` exposes its typed two-argument function through `pointwise()`, `Conversion` supplies the exact widening operation, and each binary load stage binds its second graph input to a physical replacement port. The FFT2 backend accepts one contiguous side tensor whose dimensions match the trailing field dimensions. For a plane lens its element index is the field index modulo the plane size. The host exports the terminal result only. Publishing the product therefore keeps it materialized and still permits FFT2 to absorb magnitude. Callback setup failure uses the same scalar expressions in separate maps and is reported as a fallback.

To reproduce the reference shape across all three buffer conditions and update the dashboard, run

```powershell
uv run --group examples python bench/fusion/study.py generate
uv run --group examples python bench/fusion/study.py evaluate --lineage fresnel-diffraction --size original
uv run --group examples python bench/fusion/study.py report
```

Open `build/fusion/report.html` and search for `fresnel-diffraction`. Each input kind has its own comparison and compiler evidence.

### Other workloads

The map runner emits one explicitly typed CUDA statement per primitive. The primitive schedule materializes each intermediate in a separate kernel. Each contiguous partition uses the same emitter. In corpus v2, the FP16 round-trip-and-square case compares implementations that preserve the casts with a candidate marked `elide_half` that keeps the intermediate in FP32. Both are eligible under a relative output tolerance of `2e-3`, with an absolute allowance of `2^-38` times the reference peak for squared values near zero. Every observable output must match its expected shape and dtype. Map cases also check the sign of zero.

FFT candidates use Holoflow task factories on device-resident buffers. The primitive schedule executes each graph operation separately. Individual FFT tasks retain their normal implementation, including callbacks for transform normalization when applicable. The alternatives move work across operation boundaries using generated magnitude/power maps, cuFFT callbacks, or the existing cuFFTDx Fresnel implementation. The supported DX fixture has 320 × 512 planes and a bounded-error output contract shared by all its candidates.

Reduction primitives use the Holoflow task factories. Both fused reduction kernels assign one output coordinate per thread and walk the reduced axis. The min/max kernel updates two accumulators and writes both outputs. The transformed mean accumulates the squared values and writes only the mean. These measurements describe those specific kernels. The reduction fixtures start at `[16, 16, 256]` and scale the last independent dimension so the traversal length stays fixed at 16 in every size tier.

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
| Matmul and PCA | Casts, transposed Gram operands and sliced projection coefficients specialize to FusedMatmul. | `pca-gram` times the U8 Gram and verifies the enabled and disabled [compiler lowering](../../src/holotask/src/syncs/matmul_lowering.cc). The [PCA benchmark](../pca/README.md) covers the larger PCA workflow. |
| Phase correction | Zernike phase synthesis, complex exponential and field multiply, with eligible FP16 conversions, become FusedPhaseCorrection. | [Phase matcher](../../src/python/phase_fusion.hh) validates coefficient slices, constants, ownership of intermediates and inferred output. |
| Spatial flat-field | Decomposed spatial correction becomes FusedSpatialFlatfield. A guarded positive divide can also move into the terminal Gaussian correlation. | [Flat-field matcher](../../src/python/spatial_flatfield_fusion.hh) checks exact scalar values, operand identity, axes and uses. |
| Shack–Hartmann, Zernike fit and Filter2D | Tagged primitive recipes become specialized tasks. | [Recipe matcher](../../src/python/slope_fusion.hh) reconstructs the recipe and verifies settings, edges and external consumers. |
| Fast registration | ROI centering, conjugate product and phase multiplication feed FFT callbacks. Registration also selects a dot product and phase-ramp task. | [Python graph construction](../../example/python/holography_demo/scientific.py) explicitly selects these variants before compilation. |

## Extending the corpus

Add a seed with a source and split. Its builder supplies a primitive graph and candidate regions. Introduce paired variations before combining them in seeded generation. Add the corresponding primitive semantics to the NumPy interpreter and execution path, then add a rejection or counterexample test. Backend-specific checks belong in the evaluator. GPU telemetry and timing results belong in run records. Keep example generation deterministic and runnable without importing NumPy or initializing CUDA.
