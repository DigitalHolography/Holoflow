# Fusion corpus

For the kernel traces, hardware counters and tested schedules behind the absolute-reduction cases, see the [Nsight study of max(abs) and mean(abs)](ABS_REDUCTION_PROFILE.md).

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

Ordinary Python pipelines use algebraic simplification and cooperative fusion by default. The compiler asks registered factories for typed scalar contributions and host capabilities after type inference. It checks external input and output ports, considers alternative forms, selects compatible offers and reruns inference before assigning storage. See the [compiler playground](PLAYGROUND.md) for the current comparison protocol. The placement experiments below describe earlier measurements. `fuse_tasks=False` disables fusion. The executable's `cooperative_paths` dictionary records the implementation built for each replacement. Its `cooperative_stages` dictionary gives the original node names in evaluation order.

The CUDA map host supports contiguous unary chains and intermediate exports. The FFT host accepts forward one-axis CF32 transforms and a post-chain producing F32. Its single output is the transformed value. Its dual outputs are the normalized CF32 spectrum on port 0 and the transformed value on port 1. Callback setup can fall back to cuFFT followed by a generated map with the same ports.

The Sum and Mean hosts reduce one axis of F32 contributions with either value of `keepdims`. Unary operations can run on each input sample or on the completed result. An observed intermediate can require splitting the chain. For example, Doppler power fuses complex magnitude and square before the sum. The FFT2 host accepts forward and inverse transforms, including a complex trailing-shape load operand and a real-valued store chain. Its inverse path applies the requested normalization before the store chain.

Every audited pipeline now runs through host discovery. At original size, **Compiler evidence** includes the selected production paths and absorbed node names with specialized FFT rewrites disabled, alongside the ordinary compiler result. A manually selected native task appears as a separate candidate.

To compare these offers, generate the corpus and run `study.py evaluate --hosts-only`, then `study.py report` using the command prefix above. This runs the production host factories against their primitive and split alternatives in every configured size and cache mode. Look for **cooperative pick** in the case matrix. Each host layout gives the absorbed chain in brackets and the mapping to physical output ports. **Evidence** records the actual execution path, including fallback. The compiler pick and the measured winner are independent.

## Reduction and stencil study

### Production reduction factories

Min, Max, Argmin, Argmax, Sum, Mean, Var, Std and Norm use the private
[`ReduceTask`](../../src/holonp/src/reduce/task.hh). A policy defines its input, accumulator,
output, transform, merge and finalization. The task owns its launch plan, index metadata
and scratch across executions and CUDA Graph replays.

| Nodes | Accumulation and output |
|---|---|
| Min, Max | Scalar extrema, including lexicographic CF32 |
| Argmin, Argmax | Value and first logical index among ties |
| Sum, Mean | Real or complex sum, with output promotion and final division for Mean |
| Var, Std | FP64 sums of deviations and squared deviations from the first value of each output, population variance and optional square root |
| Norm | Magnitude, order-specific accumulator and final root |

Dense global extrema can call CUB DeviceReduce. Packed trailing extrema can call CUB
DeviceSegmentedReduce. Adjacent output lanes use a custom CUDA kernel. Single-block
and tiled reductions use custom CUDA kernels with CUB BlockReduce inside each block.
The tiled path writes partial accumulators and finishes them in a second launch.
Short packed rows can share a block, with one CUB WarpReduce per row.
Parallel F32 sums can round differently from a serial tap loop. The spatial flat-field
integration test checks both implementations against the F64 reference and bounds their
difference relative to each input frame's magnitude. The FFT comparison remains bitwise.
Median, Quantile and Percentile use order statistics. Histogram accumulates into bins.
Minimum and Maximum are elementwise binary operations.

To compare two factory revisions, build the same `_fusion_gpu` harness against both revisions
and save the previous module in its own directory before rebuilding. Run
`pwsh -File bench/fusion/measure_idle.ps1 -FactoryControl <previous-module-directory>`
from the repository root. Open `build/reduction-factories/factory-results.html` for the
per-operation comparison. Its raw file records both module hashes, the GPU, the accepted CI
window and every paired timing. Each build validates two input frames against NumPy.
Timings compare matched graph replays, or matched eager executions for Norm.
The matrix covers scalar reductions of 1, 31, 257 and 4,096 values, short and long
packed F32 segments, and every nonempty axis combination on the 16 × 37 × 67 fixture.
On the 32 × 320 × 512 fixture, whole-volume comparisons use Min and Max. The serial
controls of the other nodes are limited to 200,000 elements per output and Argmin's
U16 index to 65,535. Four physical view layouts exercise the factories that support them.

On the RTX 5090, all 542 matched fixtures passed both NumPy checks on 8 December 2026.
The CI guard accepted 18:15:57–18:18:11 UTC. In 515 fixtures the new factory used at
least 5% less median time and won at least six of seven rounds on both reused and swept
buffers. Of these, 391 also met those criteria at a neighboring size. The remaining
27 fixtures had mixed results or differences below threshold. None met the two-condition
threshold for a slowdown.

| F32 input and reduction | Reused, previous → new (µs) | After L2 sweep, previous → new (µs) |
|---|---:|---:|
| 32 × 320 × 512, global Min | 264.45 → 5.17 | 578.48 → 14.99 |
| 32 × 320 × 512, axis 0 Min | 255.01 → 4.38 | 328.46 → 14.05 |
| 16 × 37 × 67, global Mean | 16,422.50 → 2.88 | 17,395.94 → 4.22 |
| 32 × 320 × 512, axis 0 Var | 23.41 → 26.91 | 30.99 → 27.78 |
| 32 × 320 × 512, axis 0 Std | 23.42 → 28.45 | 30.96 → 29.21 |

### Single-operation Min scheduling benchmark

Build the Release benchmark with `cmake --build --preset build-Release --target _fusion_gpu`.
From the repository root, run `pwsh -File bench/fusion/measure_idle.ps1 -MinStudy`.
Open `build/min-study/report.html` for the camera-volume results, per-dtype plots, dispatch evidence,
and exceptional-value comparisons. The adjacent `min-results.jsonl` contains every timing round,
fixture descriptor, scratch size, target, binary digest, cache control and the accepted CI window.
To regenerate just the HTML, run `.venv/Scripts/python bench/fusion/min_report.py build/min-study/min-results.jsonl`.

The reference is the production Min factory on the actual tensor view. Each dtype runs 50 original
fixtures. The seven camera axis cases and 16 camera stride cases per dtype repeat with fresh allocations,
captures and timing order. The runner compares two distinct resident inputs with NumPy before timing.
Packing, allocation and validation are outside the timed graph. This study measures a single operation.

**Original Min factory, before the private reduction task.** Measured on RTX 5090 with
CUDA 13.4 on 8 December 2026. The CI guard accepted the run from
16:58:38 to 17:01:20 UTC. These are median GPU microseconds on the packed 32 × 320 × 512 F32
volume with rotating buffers. The final column tests the advantage over the factory in both reused
and swept conditions and again in a separate capture pass.

| Axes | Previous Min (µs) | Fastest measured schedule | Time (µs) | Speed vs previous | Confirmed |
|---|---:|---|---:|---:|---|
| 0 | 283.62 | Adjacent outputs | 14.86 | 19.08× | Yes |
| 1 | 53.56 | Adjacent outputs | 17.33 | 3.09× | Yes |
| 2 | 17.51 | CUB fixed segments | 13.94 | 1.26× | Yes |
| 0, 1 | 54.25 | Two-pass tiles | 48.26 | 1.12× | No |
| 0, 2 | 41.08 | Two-pass tiles | 28.68 | 1.43× | Yes |
| 1, 2 | 21.69 | CUB fixed segments | 14.74 | 1.47× | Yes |
| All | 581.38 | CUB DeviceReduce | 14.80 | 39.28× | Yes |

For a dense global minimum, a raw-pointer device reduction is the first dispatch region to carry
forward. On the camera volume its confirmed speedups were 80.23× for U8, 57.62× for U16,
39.28× for F32 and 248.54× for CF32. Adjacent output lanes won for axis 0 on all four types.
Packed trailing segments favored segmented CUB for the three real types. For CF32 on axis 2
the rotating medians were 27.62 and 26.82 µs, below the confirmation threshold.

Stride geometry also changes the implementation choice. After an L2 sweep, F32 global Min on
the padded camera view took 14,446 µs through the factory, 55.46 µs through an indexed CUB
iterator, and 29.03 µs using two-pass tiles. A dense dimension permutation could still use a raw
pointer for global Min and took 15.18 µs. For few long packed segments, the F32 result favored
fixed-size segmented CUB even at just two outputs of 524,288 values each (5.34 µs versus
59.83 µs for the factory after the sweep).

These results support sharing the scheduling code for integer Min and investigating the analogous
Max operations. Floating-point operators need a separate compatibility decision. On an all-NaN
F32 input the factory returned NaN and the device-wide candidate returned positive infinity.
For CF32, mixed signs of a zero real part could change which imaginary component won. The report
includes the exact bits for all 48 exceptional-value fixtures. Max and fused prologues need their
own measurements before adopting Min's crossover sizes.

### Stencil placement

Run the focused comparison on resident CUDA inputs from the repository root.

```powershell
uv run --group examples python bench/fusion/tile_study.py
```

The cooperative planner recognizes centered 3- and 5-tap constant-weight passes in vertical then horizontal order, with half-sample symmetric or zero-fill boundaries. It can stage two F32 temporal sums or means on a 32×16 output tile. An observed temporal result receives a materialized output. A whole-image sum or mean can consume the owned stencil outputs through one partial per block and a finishing launch. The `cooperative_paths` and `cooperative_stages` properties expose the actual implementations and absorbed graph nodes. Each 1-D spatial pass rounds its result to F32. Image-wide sums and means use a block reduction tree, so their F32 rounding can differ from sequential accumulation.

The clipped U8 fixture uses the in-bounds sample count for each spatial position and exports raw contrast. The shipping fixture traces `_lsci` from its resident F32 input through the global offset and percentile clipping, and validates all three products. The RMS probe runs with the residual image hidden and published. Each comparison checks an independent F64 reference before interleaving 41 warm, fixed-address CUDA graph replays per schedule. Reported times are GPU microseconds per map and include the finishing kernel. The study also records each schedule’s maximum absolute, 99th-percentile absolute, and maximum relative error. The relative-error denominator has a floor of `1e-6`.

On SM120 with 96 MiB of L2, the planner gives priority to materialized paired moments for 5×5 boxes of at least 262,144 pixels when the estimated working set fits in L2, or when the duplicated temporal halo loads exceed a write and read of both moment planes. The estimate uses the actual input and export descriptors. Smaller images and other GPU configurations retain the usual largest-compatible-region preference. Both schedules remain available to the resident study.

**RTX 5090 results, 8 December 2026.** Release build on checkout `64253acf` with these changes, CUDA runtime and driver API 13.4. Each cell gives the median and p95 in µs/map. The final column shows the compiler selection for that graph.

| Workload | Decomposed | Materialized | Tiled | Historical direct | Selected |
|---|---:|---:|---:|---:|---|
| Clipped 5×5×16, 1920×1080 | 576.93 / 588.45 | 22.98 / 23.07 | 30.53 / 30.88 | 391.49 / 393.44 | Materialized |
| Clipped 5×5×16, 3840×2160 | 2428.45 / 2713.18 | 244.80 / 246.50 | 176.32 / 177.47 | 1612.80 / 1964.51 | Tiled |
| Shipping 5×5×32, 1920×1080 | 2344.38 / 3991.52 | 1301.73 / 1887.07 | 1309.02 / 2147.14 | — | Materialized |
| Residual RMS, 1920×1080 | 756.74 / 765.82 | 18.59 / 18.66 | 15.97 / 16.06 | — | Tiled |
| Residual RMS with image export, 1920×1080 | 758.69 / 767.81 | 18.59 / 18.69 | 16.19 / 16.32 | — | Tiled |

The decomposed RMS computes the image mean by reducing rows and then columns in F32. All five workloads were interleaved with their decomposed schedule during the same CI-idle run. Reproduce these measurements using `./bench/fusion/measure_idle.ps1 -TileStudy`.

Maximum absolute contrast error against F64 was below `3e-7` on both clipped random U8 fixtures. For the shipping graph the corresponding maxima were below `1.5e-5` for standard deviation and mean, and `1.5e-7` for clipped ratio. RMS error was below `7e-8` for the decomposed reference and `8e-9` for both fused schedules. Separate correctness tests cover cancellation on near-constant U8 data with an absolute contrast tolerance of `4e-4`. These measurements cover resident GPU execution with fixed addresses.

## Files and records

Open `build/fusion/report.html` locally after running `report`. With a current catalog and multiple saved runs, the offline dashboard opens on **All catalog cases**. Each measured case appears once, with its sizes, candidates and buffer conditions from its latest saved run. The case detail names that run. Use the run selector for earlier measurements and run-specific evidence. **Cases** opens the primitive graph and the side-by-side measurements. Expand **Evidence** for timing rounds, paired wins and validation details. A bracket in a map candidate's layout represents one workload kernel.

**Patterns** opens first. Choose an operation family, search an operation such as `Mean`, or filter by compiler fusion. Mixed patterns appear under each applicable family and count once in the unfiltered index. The FFT operates along transform axes. Its input window multiply and output magnitude or square are elementwise stages. Each case opens its graph, candidate measurements and timing plots. The initial conditions are original size and same buffers.

The reduction matrix adds eight patterns with leading-axis, trailing-axis and whole-input variants. They cover minimum, maximum, mean, maximum absolute value, squared mean, combined minimum/maximum/mean, range, and mean centering with broadcasting. Whole-input minimum, maximum, mean and the combined statistics produce scalar outputs. The whole-input squared mean and range retain a 1×1×1 tensor because the production Square and Subtract factories allocate zero bytes for rank-zero outputs. The two percentile examples measure whole-image LSCI ratio clipping and ellipse-based clipping across display planes followed by scaled U8 conversion. The LSCI case links to full pipeline timings when the focused stencil study has been run.

**Compiler fusion** describes the measured shape. **Selected** identifies the verified compiler implementation. **Same region, different implementation** identifies a timed alternative covering the same operations with a different backend. **Available, unselected** records an accepted alternative. **No matching fusion** requires a completed compiler probe. **Unverified** covers missing evidence or a selected offer whose execution path could not be confirmed. Open **Cases** to see speedup and percentage change in median GPU time against the decomposed reference. The index initially uses original size and rotating buffers when available. Each case opens with executable Python showing the computation. Times measure resident GPU schedules implementing that computation. Paired wins compare rounds from the same size, mode and run.

The standalone clipping fixtures use seeded F32 planes with repeated values and signed corner outliers. The focused full LSCI measurement computes the ratio from a frame window before clipping it.

### Block-parallel and device-wide absolute maximum

`reduce-abs-max` computes `np.max(np.abs(x), axis=axes)` on a contiguous finite F32 input. C1 materializes the absolute values and runs production Max. C2 assigns one thread per output. C3 assigns one 256-thread block per output and reduces the per-thread maxima. For a whole-input reduction, C3 therefore uses one block.

The whole-input case also includes C4, `cub::DeviceReduce::TransformReduce` with absolute value, maximum and a zero initial value, and C5, `cub::DeviceReduce::Max` reading a Thrust absolute-value transform iterator. Both return one F32 scalar and avoid storing an array of magnitudes. The harness queries and allocates CUB temporary storage before graph capture and reuses it across replays. The displayed times include the entire device reduction.

Run `20261208T180447Z-558ecd9f` on the RTX 5090 measured the following medians in µs for 39,664 values. With the new production Max, C1 and C4 are within 2% on reused buffers. The decomposed path wins on rotating and swept buffers.

| Buffer mode | C1 decomposed | C2 one thread | C3 one block | C4 TransformReduce | C5 iterator + Max | C4 speedup vs C1 |
|---|---:|---:|---:|---:|---:|---:|
| Same buffers | 3.175 | 215.05 | 6.77 | 3.224 | 3.241 | 0.98× |
| Rotating buffers | 3.549 | 472.34 | 15.44 | 4.336 | 4.352 | 0.82× |
| After L2 sweep | 3.718 | 473.09 | 15.84 | 4.581 | 4.625 | 0.81× |

### Whole-input minimum, maximum and mean

The whole-input case also offers C5, a device-wide CUB `TransformReduce`. Each finite F32 input contributes its value to three accumulators. The reduction combines minima, maxima and F32 sums. A transform output iterator multiplies the final sum by `1/N` and writes the three scalar ports through a zip iterator. All CUB kernels are included in the timing. Workspace allocation happens before capture.

For `reduce-min-max-mean`, C4 uses one specialized kernel to produce minimum and maximum and a second kernel identical to C3's specialized mean. RTX 5090 run `20261208T180447Z-558ecd9f` compared all five schedules over seven paired rounds per buffer mode. Times below are medians. Speedup is C1 time divided by C5 time.

| Whole input, 16 × 37 × 67 F32 | C1 decomposed (µs) | C2 all fused (µs) | C3 all separate, specialized (µs) | C4 fused min/max + separate mean (µs) | C5 CUB (µs) | C5 speedup vs C1 |
|---|---:|---:|---:|---:|---:|---:|
| Same buffers | 6.948 | 385.05 | 637.86 | 469.11 | 2.689 | 2.58× |
| Rotating buffers | 7.669 | 810.46 | 726.84 | 812.25 | 3.724 | 2.06× |
| After L2 sweep | 8.306 | 945.49 | 895.36 | 835.38 | 3.964 | 2.10× |

C5 won in all three whole-input modes. C1 now distributes all three reductions across the GPU. C5 reads the input once and computes all three outputs together. The earlier rotating-buffer result of 4,372× used a C1 whose Mean traversed the entire input on one thread.

### F32-to-U8 percentile display

`pctclip-display` compares four schedules on identical finite F32 inputs and ellipse settings. The current production path runs `PctClip` followed by scaled U8 conversion. The decomposed reference gathers and sorts the ROI, reads both floor ranks, materializes the two clamps, reduces the clipped minimum and maximum, then scales and rounds to U8. The first fused schedule keeps the exact sort and combines rank lookup, clamping, scaling and the final stores. Both percentile ranks select observed samples, so they give the clipped minimum and maximum directly.

The second fused schedule gathers the ROI in blocks of 2,048 samples, sorts each block locally and retains enough of both tails to contain the two global order statistics. It sorts that smaller set and uses the same final kernel. Tied keys and a partial final block retain their multiplicities. Both fused schedules are benchmark candidates. The `base` case exports the clipped F32 image and display bytes. The `u8-only` and `1080p-u8` cases export only the display bytes. C2 is the decomposed timing reference for every display schedule, including the current production C1.

On a Windows machine shared with a GitHub Actions runner, generate the manifest, then run `./bench/fusion/measure_idle.ps1 -Lineage pctclip-display` from PowerShell 7. The wrapper waits for the local worker to exit, interrupts its own measurement if another job starts, and retries. The normal `report` command includes the observed UTC window in **Run evidence**. Set `-RunnerRoot` when the runner is installed outside `$env:USERPROFILE/actions-runner`.

The focused RTX 5090 run on 2026-12-08 measured these median GPU times for a resident 1920 × 1080 F32 frame with only U8 output. The ellipse contained 1,319,204 samples. For the 0.02 and 99.98 percentiles, the block-tail schedule retained 340,968 samples for its final sort. Each implementation produced identical display bytes.

| F32 → U8 schedule | Same buffers (µs) | Rotating buffers (µs) | After L2 sweep (µs) |
|---|---:|---:|---:|
| Decomposed | 285.6 | 289.2 | 294.2 |
| Current PctClip + scaled U8 | 79.6 | 82.7 | 84.4 |
| Full ROI sort + fused U8 | 65.7 | 69.1 | 70.0 |
| Block tails + fused U8 | 62.7 | 65.5 | 64.7 |

With rotating buffers, the block-tail schedule gave a 4.42× speedup over the decomposition (289.2 / 65.5). The same-buffer ranking was inconclusive across the seven paired rounds. The run ID is `20261208T133124Z-e8a38633`. The guard recorded no local CI worker overlap from 13:31:23 through 13:31:59 UTC.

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

## HoloDoppler reductions

The [source and correctness inventory](PIPELINE_COVERAGE.md#holodoppler-reduction-study) covers 13 upstream functions or pipeline fragments in 20 cases. Generate the dedicated manifest, measure and render it from the repository root in PowerShell 7.

```powershell
.venv/Scripts/python bench/fusion/study.py generate --doppler --out build/fusion/holodoppler
./bench/fusion/measure_idle.ps1 -Out build/fusion/holodoppler
.venv/Scripts/python bench/fusion/study.py report --out build/fusion/holodoppler
```

Open `build/fusion/holodoppler/report.html`. **C1** materializes stages or launches separate reductions on resident GPU inputs. **C2** combines stages or accumulators. The case table shows each schedule and timing condition. The measurement compares these two benchmark implementations. Production compiler selection and Python/CuPy end-to-end execution are outside its scope.

The spectral fixtures usually start with 32 frequency planes of 37 × 61 pixels and 100 Hz bin spacing. The Welch fixture starts with 37 complex frames and uses complete 16-frame windows at stride 8. Both schedules execute the same orthonormal FFT. The histogram fixture stretches each 128 × 128 frame independently, with 65,536 quantization bins and lower/upper CDF limits of 0.5 and 0.875. The Gaussian directional variant uses a separable filter with sigma 1 and replicated edges. The PCA rank fixture batches 1,024 independent 32-value spectra with a rank multiplier of 1 or an energy fraction of 0.8. The Nyquist fixture scores power spectra at the input to the weighted reduction. The peak fixture starts at the correlation maps, and the weighted-row fixture ends at the diagonal and two right-hand sides before the solve.

The numerical checks use the input and output types recorded in each case. The study keeps double-precision results for negentropy, Gaussian width, cumulative frequency, joint moments, Nyquist scores and weighted row sums. It checks rank counts and rejection masks exactly. Both schedules share input generation, cache conditioning and output contracts.

### RTX 5090 results

Run `20261208T144044Z-af169ff3` recorded seven paired rounds per condition on 2026-12-08. The CI guard observed no worker overlap from 14:40:42 to 14:41:13 UTC. The table gives median resident GPU time with rotating buffers. Speedup is decomposed time divided by fused time. The executable report also includes the same-buffer and L2-sweep measurements and the individual rounds.

| Workload | Variant | Decomposed (µs) | Fused (µs) | Speedup | Paired result |
|---|---|---:|---:|---:|---|
| Spectral negentropy | Base | 7.34 | 56.87 | 0.13× | Decomposed |
| Gaussian spectral width | Base | 23.85 | 23.23 | 1.03× | Fused |
| Cumulative frequency | Even | 8.03 | 7.13 | 1.13× | Fused |
| Cumulative frequency | Odd | 8.11 | 7.23 | 1.12× | Fused |
| Band-mean ratio | Base | 13.61 | 11.35 | 1.20× | Fused |
| Band-mean ratio | Empty band | 12.79 | 10.52 | 1.22× | Fused |
| Joint Doppler moments | Base | 11.39 | 12.58 | 0.91× | Decomposed |
| Welch averaging | Hann | 4.96 | 4.26 | 1.16× | Fused |
| Welch averaging | Rectangular | 4.96 | 4.27 | 1.16× | Fused |
| Histogram contrast stretch | Base | 42.70 | 78.33 | 0.55× | Decomposed |
| Directional flat-field | Base | 42.80 | 138.15 | 0.31× | Decomposed |
| Directional flat-field | Gaussian | 45.42 | 141.31 | 0.32× | Decomposed |
| Masked spatial mean | Base | 95.70 | 756.36 | 0.13× | Decomposed |
| Nyquist rejection | Even | 8.84 | 8.95 | 0.99× | Tied |
| Nyquist rejection | Odd | 9.00 | 9.11 | 0.99× | Tied |
| PCA rank selection | Effective rank | 57.61 | 75.96 | 0.76× | Decomposed |
| PCA rank selection | Participation ratio | 10.17 | 28.32 | 0.36× | Decomposed |
| PCA rank selection | Energy fraction | 10.59 | 15.79 | 0.67× | Decomposed |
| Correlation peak refinement | Base | 98.47 | 97.54 | 1.01× | Tied |
| Weighted row sums | Base | 48.34 | 71.03 | 0.68× | Decomposed |

With rotating buffers, C2 won 7 cases, C1 won 10, and 3 tied within the study's 2% band. After the L2 sweep, 4 favored C2, 10 favored C1, 3 tied and 3 were inconclusive. The fused masked-mean implementation assigns one thread per frequency plane to visit 2,257 spatial positions. The decomposed version can apply its mask across every pixel in parallel. The timings apply to these thread assignments and fixture sizes.

### Block-parallel masked mean

The `doppler-masked-mean / base` follow-up compares four schedules on the same 32 × 37 × 61 F32 input. C3 and C4 each assign one 256-thread block per frequency plane. Adjacent lanes read adjacent pixels, accumulate the sum in double precision and count valid pixels inside the ellipse. The block reduces both quantities in shared memory. C3 publishes one mean per plane and uses a separate pixel-parallel divide. C4 broadcasts the mean inside the block and its lanes normalize the entire plane in the same kernel, including pixels outside the ellipse.

To reproduce just this comparison, generate with `--lineage doppler-masked-mean --out build/fusion/masked-mean`, run `./bench/fusion/measure_idle.ps1 -Out build/fusion/masked-mean`, then run `study.py report --out build/fusion/masked-mean`.

The RTX 5090 run `20261208T151620Z-6e7d8b0c` measured all four schedules together. The CI guard recorded no worker overlap. Times below are medians of seven rounds, in microseconds per resident 32-plane stack.

| Schedule | Same buffers | Rotating buffers | After L2 sweep |
|---|---:|---:|---:|
| C1 · Decomposed | 95.70 | 95.47 | 95.50 |
| C2 · Serial fused mean | 377.45 | 750.24 | 863.79 |
| C3 · Block mean + separate divide | 6.16 | 6.94 | 6.83 |
| C4 · Block mean and divide in one kernel | 13.01 | 13.66 | 13.65 |

With rotating buffers, C3 and C4 delivered 13.76× and 6.99× speedups over the decomposed C1 respectively. C3 and C4 use the same parallel reduction. C3 gives the divide a grid spanning all 72,224 output pixels, while C4 performs the divide in the original 32 blocks.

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
