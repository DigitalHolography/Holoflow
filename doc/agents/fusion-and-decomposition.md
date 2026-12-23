# Fusion and decomposition study

**Recommendation for R31** — hold the merge. Both passes are enabled
in the working tree for integration and comparison. Automatic Holovibes
M2 passed the replacement checks at both recording sizes. The three
eligible HoloDoppler comparisons against the shipped recording settings
missed the throughput and host-latency thresholds in all seven rounds.
The fourth control failed the image check. See the [recording
results](#holodoppler-on-the-primary-recordings) before deciding on rollout.

## Objective and success criteria

Evaluate algebraic optimization and cooperative fusion on unfamiliar graphs.
Require correctness and production checks before releasing both defaults.
Use bounded joint selection when both passes run. Preserve independent
controls, including explicit opt-outs.

The research target for each reserved family is at least 95% of cases
within 5% of the fastest known correct implementation and no confirmed
gap above 15%. Show every miss and every missing comparison. Success on
the application paths governs rollout. The research target guides further
investigation.

## What changed

The [runtime selector](../../src/holoflow/include/holoflow/runtime/plan_selection.hh)
can try the algebra planner's preferred expression, the input graph and
one backend alternative. It drops duplicate expressions and runs the same
fusion search on each surviving form. The [NumPy planner](../../src/numpy/planner.cc)
prices memory traffic plus one MiB per launch. This is a ranking heuristic
for this experiment. Only paired execution establishes the faster choice.
The [playground](../../bench/fusion/PLAYGROUND.md) distinguishes a changed
form, changed fusion groups and an observed speedup.

Both passes default to enabled for ordinary traces and in Holovibes.
The switches remain independent. Passing `fuse_tasks=False` in Python
disables fusion. Explicitly set `algebraic_simplification=False` too
when requesting the source order. The ordinary compiler uses primitive
capabilities. Historical task-pattern rewrites are isolated behind the
private [legacy importer](../../src/python/legacy_fusion.hh) for old traces.
The independent handwritten schedules belong only to the experiments.

Holovibes supplies [C++ array operations](../../src/holovibes/src/pipeline/processing/arrays.hh)
and separate [Fresnel](../../src/holovibes/src/pipeline/processing/fresnel.hh)
and [moment](../../src/holovibes/src/pipeline/processing/moments.hh)
expressions. Its graph builder selects the deployed expression without
requiring the compiler to know the application. Automatic substitution
covers the unshifted complex XY second moment with a temporal FFT and
angular-spectrum propagation when both passes are enabled. Registration
and recording motion compensation keep the task implementation.
Fresnel selection now follows the processing precision and cooperative
fusion setting. See [F32 PCA with direct byte products](#f32-pca-with-direct-byte-products)
for the current policy and [FFT with signed temporal bands](#fft-with-signed-temporal-bands)
for the temporal FFT migration and propagation comparisons.

Inspect the logical graph first and use the compiled graph to locate
physical kernels. Stage metadata belongs to the application. The selected
forms, reasons for pruning and estimated costs are available separately in
`plan_selection.json` when compilation diagnostics are enabled.

## Baseline

Revision `2bfd091a` runs algebra before specialized passes and cooperative
fusion. [The shared FFT test](../../test/python/test_finite.py) illustrates
the tradeoff. A real transform can keep 9 of 16 planes. Other consumers
still need the full spectrum. Price all exports and any expansion.

The [study harness](../../bench/fusion/compiled_region.hh) initially coupled
both switches and observed one output. The [partition check](../../bench/fusion/test_corpus.py)
assumed connected regions. Include siblings that read a common input.
Check the execution path actually selected, including fallback.

## Approach

1. Freeze a graph inventory and its split before tuning. Exhaust the small
   set with one contiguous float32 vector, one to four live Abs, Square or
   Add nodes, and one or two ordered outputs. Preserve operand order, reuse
   and intermediate exports. Cross-check membership independently. Run GPU
   correctness on every member. Sample performance across shapes. Keep
   counts of generated, legal, unsupported, compiled, validated, timed and
   inconclusive cases distinct.
2. Expand to operation pairs, reductions, spectra, matrix products, views,
   broadcasts and shared branches. Reserve entire larger families. Keep
   related shapes and input seeds together. After using a result to tune
   the optimizer, use fresh families for the next generalization claim.
3. Compare neither pass, each alone and both. Freeze the strongest
   single-form heuristic on development graphs. Compare it to bounded
   selection among equivalent forms including the original. Count changed
   algebra choices separately from measured wins. Show timings, uncertainty,
   compile cost, backend, fallbacks and missed opportunities in the offline
   report. Retain the original graph and independent schedules as baselines.
4. Prefer general operator capabilities over application pattern matching.
   Consider vertical and horizontal fusion. Isolate slow kernels with a
   fixed plan before proposing replacements. Check each change at a shape
   that takes a different path.
5. Use the same C++ NumPy operations in converted Holovibes computations
   and Python traces. Separate computation by domain. Keep explicit native
   tasks where they have a meaningful advantage. Preserve a compact logical
   DOT overview and a detailed execution graph without constraining fusion.

## Counting small graphs

The boundary consists of one external, contiguous 16-element float32
vector and one or two distinct, ordered operation outputs. Visit the
outputs in order, then each operand from left to right. Number a node
when its operands are complete. This gives a unique record for a graph
up to renaming. Two identical expressions can be separate nodes or two
references to the same node. The traversal distinguishes these cases.
Every node must contribute to an output.

An independent count uses the number $F(p,b)$ of ways to construct an
operand with $p$ completed nodes and exactly $b$ new nodes. With no
new nodes, choose the input or a completed node. Otherwise choose a unary
operation or split the remaining nodes between the two operands of Add.
The right operand can reuse nodes completed on the left.

$$
F(p,0) = p+1, \qquad
F(p,b) = u F(p,b-1) +
\sum_{i=0}^{b-1} F(p,i) F(p+i,b-1-i) \quad (b > 0).
$$

Use $u=2$ for Abs and Square or $u=1$ for topology alone. For $n$
operations the first export uses at least one node. If it uses all
nodes, a second export may pick any of the other $n-1$ nodes. The
following expression counts both output arities.

$$
nF(0,n) + \sum_{i=1}^{n-1} F(0,i) F(i,n-i).
$$

| Operations | One output | Two outputs | Total graphs | Ordered topologies |
|---|---:|---:|---:|---:|
| 1 | 3 | 0 | 3 | 2 |
| 2 | 15 | 39 | 54 | 28 |
| 3 | 114 | 621 | 735 | 324 |
| 4 | 1,191 | 10,038 | 11,229 | 4,376 |
| **Total** | **1,323** | **10,698** | **12,021** | **4,730** |

The [generator](../../bench/fusion/inventory.py) also checks equality of
the graph sets obtained by constructing operations forward and expressions
backward. The [partition oracle](../../bench/fusion/test_corpus.py) checks
the structural fusion choices on every topology, with and without sibling
groups. These are separate checks from GPU execution. Five operations
alone would add 200,004 graphs and six would add 4,133,874. Claims of
exhaustiveness stop at four operations under the stated contract.

## Evaluation protocol

The [mixed suite](../../bench/fusion/families.py) varies five independent
binary choices per family. Assign all 32 variants, input resolutions and
seeds of a family to the same split. Check for duplicate case identifiers
and for shared structures or ordered topologies across splits.

| Purpose | Graph families |
|---|---|
| Development | Broadcast diamond, weighted reduction, projection, temporal then spatial FFT |
| Held out | Nested diamond, shared moments, masked broadcast, paired projection, shared spectrum |

The [larger DAG generator](../../bench/fusion/generated_graphs.py) varies
the number of live operations from 10 to 18. It reserves three- and
four-terminal graphs, with 32 topologies in each family. Development
uses the one- and two-terminal families. The number of terminals is
invariant under relabeling, so this split separates topologies. An
additional check compares the emitted topology keys across suites.

Use seeds 17 and 18 for the first input and the replay. Check small odd
and even shapes before timings. The primary timed sample is all 32
variants of each held-out family at 16 × 128 × 192, using rotating
resident buffers. Keep additional sizes and cache conditions separate.
Run the identical samples for both selection policies. Count a missing
or invalid result in the denominator. Preserve the manifest, binary
digest and actual per-round measurements. A split can test generalization
only while its timings have had no influence on the selection policy.

Compare seven finite positive round means per implementation under the
same conditions. Use the ratio of medians for the performance target.
Inspect paired round ratios and repeat borderline cases in a fresh run.
Show the best measured alternative and any cheaper untested proposal
separately. For the impact of form selection, pair the single-form and
joint policies on the same input with the same fusion search. For a
positive per-replay saving, divide the extra compile time by that saving
and round up to obtain the break-even replay count. If no timing is
available, leave the benefit unknown.

Freeze the following decision rule before opening the reserved results.
Compare the two policies in the same seven rounds. A directional win
requires every paired replay time to improve by more than 1%. A loss
requires the reverse in every round. A tie requires all seven ratios
in the interval [0.99, 1.01]. Other complete results are uncertain.
The 1% band is a convention for this diagnostic. It does not replace
the 5% family target. Always retain the ratios and absolute times so
the reader can apply another threshold. The seven paired rounds share
one process, GPU and clock state. They are not independent samples of
different devices. Treat the results as descriptive.

For the historical comparison, require the same target flags, inputs,
outputs, shapes, scripts, mode and hardware. Replays taken in separate
processes are matched by configuration. Do not mix their round numbers
into the paired win counts. Score the fastest correct measured median
for the case, then repeat prospective misses in fresh processes. Show
the first measurement as well as the confirmation. A task rejected by
its reference, or with a different measurement protocol, is ineligible.

### Frozen comparison

The inventory digest is
`1887cefecbf06308d067545737a65b20a724b25a60dd3f9374385ec312f865d7`.
It covers 14,101 cases, including 1,120 reserved configurations across
five shapes. The sensor stress cases are a separate development suite.
The [playground guide](../../bench/fusion/PLAYGROUND.md) describes the
commands, including the offline report and its two pins.

Before opening the reserved graphs, compare two single-form policies on
the six development families. Score one point per case within 5% of the
better policy's median. In a tie, keep the existing algebra planner.
On the RTX 3090, simplify then fuse scored 176/192. Sending the source
straight to fusion scored 170/192. The former lost 16 temporal and
spatial FFT cases. The latter lost 22 projection cases. This scoring
gives each case equal weight even when one policy is extremely slow.

The joint selector changed the chosen expression on 16/192 development
cases, or 16/48 cases with multiple expressions. All 16 changes chose the
source graph on temporal and spatial FFTs. All seven interleaved rounds
improved on each changed case. The median replay savings per case ranged
from 21.38% to 22.11%. This result depends on the distribution of graphs.

| Native Release binary | SHA-256 |
|---|---|
| Frozen research candidate (R27) | `e53e873c5f9dbc8e2afd0410038c887ec6d5b5ac4c50ca4843c121ce3992b146` |
| Original compiler with the study bindings | `323f1eadae4d29926a70df53c12f66863f69ce7fa17f83bbb294e3cc880444b0` |

Both use the same CUDA code generation settings for the measured targets.
The candidate and original each passed all 448 odd and even reserved cases
on the initial input and a changed input. The timed shape has its own
checks. Repeat all 224 reserved timing cases in fresh processes, reversing
the order of the process groups. For each family, require 31/32 or better
on the initial screen, all three comparison groups and a complete repeat.
Track every gap above 15% by control. Two such observations against the
same control confirm a tail. A later fast trial cannot erase the original
5% miss. A change of more than 5% between corresponding joint timings in
different processes leaves the family inconclusive unless a miss has
already been demonstrated. Keep the ratio against the fastest raw median
alongside the comparison using the joint reference in each process.

### Results on unseen families

The first screen covered the 224 reserved graphs at 16 × 128 × 192.
Against the compiler controls alone, 211 met the 5% threshold. All 13
misses used a shared spectrum. Adding the independent schedules reduced
the number within 5% to 96. This comparison uses each schedule's
same-process joint measurement. The raw medians gave the same 96 hits.
Performance depends strongly on the family.

| Family | Within 5% | Joint µs | Independent µs | Median joint / independent |
|---|---:|---:|---:|---:|
| Nested diamond | 32/32 | 9.45 | 9.35 | 1.00 |
| Shared moments | 0/32 | 12.60 | 5.25 | 2.43 |
| Masked broadcast | 0/32 | 18.62 | 6.19 | 2.93 |
| Paired projection | 0/32 | 37.08 | 17.77 | 2.10 |
| Shared spectrum | 0/32 | 43.08 | 33.60 | 1.28 |
| Three terminals | 32/32 | 9.46 | 9.40 | 1.01 |
| Four terminals | 32/32 | 11.42 | 11.33 | 1.00 |

Time columns give the median of the 32 case medians in each run. The
last column takes the median of ratios computed **per case** within
the independent run. Product commutation leaves just 16 distinct
handwritten plans in each of shared moments and shared spectrum.
These variants do not supply 32 independent estimates.

There were four genuine algebra choices, all in paired projection.
The joint selector changed two. One improved by 2.51% and cleared the
seven-round rule. The other improved by 1.45% at the median with
uncertain direction. This is one clear benefit in 224 graphs, one in
four with a choice and one in two changed. All three denominators
matter. The sixteen development wins cannot be extrapolated to these
families.

The repeat in reverse process order gave the same 96/224 within 5%
of all controls and 211/224 within 5% of the compiler controls.
Against the original compiler with both passes enabled, all 224 were
within 5% or faster in both runs. The largest slowdown against that
specific control was 1.40%. Across the 448 primary and repeat
comparisons, the same joint implementation in the independent process
ran at 0.987–1.011 times its primary median. No case crossed the 5%
drift limit. The repeat confirmed 122 gaps over 15%, all 32 each in
shared moments, masked broadcast and paired projection, plus 26 in
shared spectrum. Three of seven families met the research target.

All 896 paired replay ratios on the 128 misses exceeded 1.05. The
largest relative L2 error against FP64 for their handwritten tile
outputs was 3.45e−7. Masks matched exactly. The handwritten reductions
changed summation order. In masked broadcast all 192 non-mask output
checks had slightly higher error with the handwritten path. A faster
independent schedule establishes an opportunity under this test's
finite-input tolerance. It needs additional numerical checks before
deployment.

The most useful next experiments on **fresh** families are to share
plane reductions, taps and dependent broadcasts while preserving the
reduction tree, share basis loads across projections, and separate FFT
backend choice from branch ordering and normalization. In particular,
the independent shared-spectrum code uses a different cuFFT path. In
ten of the thirteen compiler-only misses, topological order changed
without changing the stage inventory. The structural equality test
can discard such variants before costing. The reserved scores have
already been inspected and cannot serve as new generalization evidence.

## Invariants

Compare all exported values with independent references and the original
graph using existing tolerances. Match precision, strides, port order and
shape. Check exceptional values, queue ownership, stream ordering and
changing data across captured replays. Compare updates against a fresh run.
Stop timing any semantically different candidate.

Measure the two primary 8-bit recordings in bounded windows starting at
256 frames. At 512 × 320 and 1024 × 800 this uses 40 and 200 MiB of raw
pixels respectively. Test multiple temporal depths, odd and aligned shapes,
and report generated and recorded inputs separately. Never cache an entire
recording. Do not copy identifying data into the repository.

An acquisition software bug duplicated adjacent 32-frame packets in
the primary 512 × 320 recording. In four checked windows beginning at
frames 0, 32768, 65536 and 111104, each sequence of eight packets
contained four identical adjacent pairs. Keep the stream unchanged
for throughput, latency and temporal behavior. Count distinct inputs
separately for coverage. Never infer frame loss from repeated pixels.
The second 512 × 320 recording has the same pattern in its first 256
frames. In total the five windows contain 20 distinct packets out of
40. The three windows of the 1024 × 800 recordings contain 24 out of
24. These counts establish byte diversity only. Both large captures
come from the same recording session. The second small file lacks a
sampling frequency, so its screen uses 37,037 Hz for matched normalized
bins. No physical acquisition rate can be inferred for that file.

Compare runs within each application. HoloDoppler's FFT profile sums
power and exports several moments. The Holovibes M0 preview uses mean
magnitude, different frequency ranges and a display conversion. The
latency endpoints are also different. HoloDoppler records host readiness
after download. Holovibes records the preview queue read. Neither covers
screen painting. Treat outstanding frames at shutdown separately from
confirmed drops. A looping file cannot establish a camera drop rate.

The original HoloDoppler configuration model defaulted to both passes
disabled when the user omitted the switches. Its shipped recording YAMLs
for fast FFT and fast PCA already requested cooperative fusion and let
algebra follow that setting. Compare the new default to **the original
with both passes enabled** for those profiles. Report both disabled
controls separately. Use the same application harness, four-packet moving
average, finite image comparisons and playback settings on each binding.
The bounded window replaces the profile's long recording and averaging
periods for these measurements.

## Development evidence

These are exploratory runs on one RTX 3090. The final protocol uses
separate graphs to measure generalization. Each replay comparison below
uses the median of seven interleaved rounds with rotating inputs and
outputs. Retain the timing distributions and implementation identities
when reproducing a comparison.

### Horizontal choices

Sharing a read can compete with a different fusion on each branch.
Consider the two outputs `sum(abs(x))` and `sum(square(x))`. The two
independent map and reduction groups each read a complete frame. A shared
map writes two intermediate frames, which the reductions read again.
Three separate runs per strategy gave the following medians in µs.

| Height × width | Shared map then two sums | Independent fused sums | Joint sums |
|---|---:|---:|---:|
| 320 × 512 | 14.094 | 12.663 | 8.418 |
| 800 × 1024 | 29.774 | 31.368 | 12.892 |

The first strategy recorded five kernels and the second four. Neither
kernel count nor logical traffic predicts both rankings. Joint sums use
two kernels. Each block reads the input once for all lanes and computes
separate partial sums. The final block combines them in the original
order. Verify that same tree with cancellation and odd tails.
Retain the [two-output control](../../bench/fusion/sibling_reductions.py)
when changing how the compiler ranks legal combinations. The corresponding
pixel-only graphs recorded one kernel in both runs.

### Sensitivity to rounding

On the 512 × 320 recording, replacing the float32 Gram matrix with an
integer accumulation and rounding only at the end changed entries in
every packet tested. Small entry differences rotate eigenvectors in
weakly separated eigenspaces. Summing the magnitudes of projected
components is sensitive to that rotation. A small Gram error alone cannot
establish equivalence of the final image. Validate the raw projection,
its running average and the flat-field output on identical packets.
Record the accumulation algorithm separately from the byte-input family.

### One-dimensional correlation

Holding the graph and tap order fixed isolated the cost of indexing and
loading the input for every term. The replacement stages a halo and
weights in shared memory. Contiguous lines can use two independent
accumulators per thread, still executing every tap in order.

| Workload, 281 taps | Scalar µs | Single output per thread µs | Two outputs on contiguous lines µs |
|---|---:|---:|---:|
| Horizontal 320 × 512 | 183.2 | 48.7 | 38.8 |
| Horizontal 800 × 1024 | 643.9 | 222.7 | 173.2 |
| Both axes and division 320 × 512 | 397.3 | 89.6 | 79.4 |

The new implementation matched the scalar output hashes on 92 results
from 23 cases including changed inputs and rotating bindings. The
[specialized spatial alternative](../../bench/fusion/numpy_flatfield.py)
measured 80.3 µs on the last row. It exploits symmetric coefficients
and combines pairs of samples before multiplication. The speed comparison
is useful but this alternative has different rounding.

### Shared temporal spectrum

One test exports the full temporal FFT, a copy and the power after
a spatial transform, scalar attenuation and inverse transform. A
development timing variant takes a U16 input and computes a positive
attenuation from the magnitude of a scalar. It compares all three
outputs with a complex128 reference before measuring replay.

| Planes × height × width | Full µs | Compact µs | Faster choice |
|---|---:|---:|---|
| 16 × 3 × 4 | 14.32 | 18.15 | Full |
| 32 × 3 × 4 | 14.95 | 18.69 | Full |
| 16 × 128 × 192 | 52.13 | 51.62 | Close |
| 32 × 128 × 192 | 102.55 | 85.34 | Compact |
| 16 × 320 × 512 | 353.31 | 313.91 | Compact |
| 32 × 320 × 512 | 690.42 | 583.15 | Compact |

The smallest cases reuse resident buffers. Other rows average two
independent seven-round medians with rotating bindings. A first
320 × 512 screen changed speed abruptly halfway through the rounds.
Both repeats used fresh processes. Counting only logical bytes picked
the full form at length 16 and the compact form at 32 for every size.
The predicted 240-byte advantage of the full form at 16 × 3 × 4
explains its ranking. The extra three launches explain why small
inputs are sensitive to fixed work.

An independent control used one, three and seven consecutive absolute
value kernels with both optimizations disabled. Each kernel reads and
writes one float32 vector. The slope between one and seven kernels
was 1.15–1.18 µs for 256–4,096 elements. Streaming 2–8 million
elements gave 803–837 GB/s of effective bandwidth. The product is
about 1 MiB per launch on this RTX 3090. It is an estimate for
ranking, with no promise of portability to other devices.

The revised prediction adds this launch cost to estimated traffic
and accounts for the transform axis. It selected the full form at
3 × 4 for lengths 15, 16, 31 and 32. It selected the compact form at
128 × 192 and 320 × 512 for those lengths. At 16 × 320 × 512, two
fresh runs gave 314.13 and 314.11 µs for the selected form versus
353.25 and 353.26 µs for the full form. One 32 × 320 × 512 repeat
had a much slower full-form median of 1,780 µs. Retain the individual
rounds and flag unstable comparisons. These sizes informed the score
and cannot serve as held-out evidence.

### Independent implementations

A 12-case development screen compared the joint policy with independent
CUDA schedules under the same rotating input and output contract. All
cases passed output checks, including 24 small odd and even cases.
Seven timed cases were within 5% of the fastest implementation. Five
were over 15% slower in all seven rounds. This check also separates
kernel quality from the number of kernels.

| Case | Joint µs | Independent µs | Captured launches |
|---|---:|---:|---|
| Weighted sum with another output | 10.79 | 8.84 | 3 vs 1 |
| Projection and reduction | 11.01 | 7.64 | 1 vs 1 |
| Projection with field export | 15.62 | 12.77 | 2 vs 1 |
| Temporal and spatial FFT | 41.73 | 26.47 | 7 vs 5 |
| Same family with spectrum export | 32.50 | 26.37 | 8 vs 5 |

These are joint and independent medians measured in the same process.
The projection case with a single launch on both sides motivates a
fixed-schedule kernel comparison. The FFT alternatives change more
than one implementation detail. Attribute a speed difference only
after testing the individual changes.

## Floating point decisions

Compare both implementations with an independent float64 or complex128
evaluation of the same inputs. Quantize sensor data, weights, scalar
parameters and other input values to their declared types first. Preserve
the operation definitions, normalization, mask, axis order and output
boundaries in the reference. For a stateful graph, start from the same
history and apply the same revisions. An intermediate capture can localize
an error. Confirm the result on the original graph because another export
can change fusion.

Keep exact checks for integer semantics, shape, dtype, ownership and
revision delivery. For real and complex values, record the error of each
implementation, including the worst absolute error and the relative L2
error. Also check near-zero values, bias, nonfinite classifications,
rounding at display thresholds and outliers. Compare a subspace or final
image when the sign or phase of an eigenvector is arbitrary. Keep the
existing tolerance tests. A small change in float32 rounding can improve
accuracy. Agreement between float32 paths can also hide cancellation,
especially ahead of an exponential or a division. Investigate these
cases against the higher precision result before interpreting timings.

### Decisions at rounding boundaries

The development probes compared the same quantized inputs before and
after the numerical safeguards. They deliberately put a decision at
the boundary between two nearby float32 values. For example, an FFT
magnitude can improve against float64 while also moving to the opposite
side of a modulo boundary. If the result becomes a divisor, the same
change can turn a finite quotient into a NaN.

| Probe | Before | After | What was counted |
|---|---:|---:|---|
| Real and complex residuals and overflow | 69 | 0 | Optimized cases failing the wide comparison |
| Complex residuals at half an ulp | 80 | 0 | Optimized cases failing the wide comparison |
| Complex products with mixed endpoints | 9 | 0 | Optimized cases failing the wide comparison |
| Conjugated matrix exports | 16 | 0 | Trials with changed zero signs out of 128 |
| Phase, square root and argument | 6 | 0 | Failing trials out of 16 |
| Remainder after FFT | 515 | 0 | Changes greater than half the divisor |
| Wrapping a byte after FFT | 1,517 | 0 | Changed output values |
| Wrapping phase after FFT | 1,505 | 0 | Jumps greater than π |
| Reciprocal of a spectral residual | 1,505 | 0 | Changes of finite classification |
| Dividing a residual by itself | 1,505 | 0 | Changes of finite classification |

The last two rows compare R29 with R30. The others compare the earlier
R28 snapshot with R30. The two division experiments use the same inputs.
These counts have different units and must be kept separate. Another
128 transposed matrix trials match the original zero signs on both
builds. In the decision probes, zero means agreement with the source
rounding rule. The independent wide reference can still disagree with
both float32 implementations. The report retains the original witnesses.

### Terminal projection limit

Four adversarial byte projections still fail the absolute FP64 test.
The unfused conversion followed by SGEMM and the direct F32 kernel give
the same values. For a constant packet of 128, the coefficients 0.5,
thirty copies of 2⁻²⁵ and −0.5 produce zero instead of 0.000114440918.
At 255 the two F32 implementations return 0.000228881836 against
0.000227987766. Both offsets, 0 and 7, reproduce this loss across all
2,621,440 outputs. Agreement with the primitive alone would hide it.

Two recorded packets with different contents gave relative L2 errors
around 1.4–1.6e−6. The direct projection took about 28 µs against
44–46 µs for SGEMM on preconverted samples. An experimental TwoSum
accumulator with the FMA product residual recovered both witnesses
and reduced the recorded errors to about 2.53e−8. It took 71–72 µs.
Double accumulation took 754–766 µs. A faster Kahan variant still failed
at 255. These are isolated, resident, same-buffer timings over seven
paired rounds on the passing inputs. No compensated kernel was deployed.

### PCA sensitivity

The reference recomputes the 32-frame Gram matrix, eigenvectors,
projection, propagation and image in double precision. To isolate
the basis error, use the same double precision downstream operations
and cast the final image to float32. The following development results
report relative L2 error for the raw sum of mode magnitudes. Each row
uses the same 256 unsigned 8-bit frames for all four columns.

| Dimensions and first frame | Captured SGEMM and float solver | Same Gram and double solver | Exact Gram rounded once and double solver | Exact Gram and double solver |
|---|---:|---:|---:|---:|
| 512 × 320, 0 | 0.02827 | 0.01644 | 0.001664 | 4.74e-7 |
| 512 × 320, 32768 | 0.02502 | 0.01454 | 0.001577 | 4.18e-7 |
| 1024 × 800, 0 | 0.006712 | 0.002658 | 0.000198 | 1.94e-7 |

These are 24 packet observations. The first two windows each contain
four distinct packets repeated in adjacent pairs. Check frame hashes
before assigning statistical weight. A second recording and synthetic
inputs give separate evidence.

The last column uses the GPU double Jacobi solver with eigenvectors
returned as float32. It is an accuracy reference. Including orientation
and type conversions, its seven-round median was 1.76–1.96 ms on this
RTX 3090. The float solver took 0.095–0.109 ms. The first packet timing
group had cold outliers in both paths. Even on the other groups, a
double solve alone exceeded the faster recording's 0.864 ms acquisition
interval. Keep solver and whole-application performance separate.

A mixed implementation brought the relative L2 error with an exact
Gram matrix to 2.43–3.15e-6. Its initial medians were 169–172 µs.
Folding the layout conversion into the solver reduced these to
149–152 µs, with all 72 output arrays unchanged from the first mixed
experiment. The remaining solve alone took 127–131 µs. This accuracy
improvement comes with extra cost on the timed path. The default retains
the original solver and preserves the accumulation order for sensitive
consumers.

## Development measurements

These are exploratory RTX 3090 measurements on the development split.
Re-run them when either compiler or measurement code changes. Keep them
out of the seven reserved family scores.

### Cycle checks and graph dumps

The selector can check all disjoint groups in one quotient graph.
Contracting vertices outside an existing contracted group cannot remove
a cycle through that group. Thus an acyclic final graph certifies every
prefix. If the combined proposal is cyclic, check the offers one by one
in the original priority order. Count parallel edges consistently when
computing indegrees and removing dependencies.

An isolated Release build of the R19 planner ran the physical contraction
and topological sort beside the new quotient check. Both received the
same objects and priorities. Compare the selected offer pointers **in
order**, so even a change between two equal-cost options is visible.
On two runs of each 30-iteration TranSync pipeline all 32 selections
matched. The table totals eight priorities per run. It excludes graph
construction, compilation and GPU execution. The quotient check ran
first each time.

| Pipeline | Operations | Selected groups | Physical contraction, ms | Quotient check, ms |
|---|---:|---:|---:|---:|
| FFT with adaptive optics | 1,891 | 252 | 3,172–3,188 | 61.7–64.1 |
| OCT with adaptive optics | 1,872 | 253 | 3,189–3,192 | 60.5–63.2 |

These are synthetic 25-frame U16 inputs with four-frame windows,
three subapertures, full pairwise slopes and no capture. Widths are
31 and 28 pixels respectively, both with 25 rows. Separate warm runs
of the regular Release bindings used three calls per export setting.
Export times exclude asynchronous file flushing and Graphviz.

| Pipeline | Compile, ms | Compile with export, ms | Overview nodes | Overview SVG, s | Execution SVG, s |
|---|---:|---:|---:|---:|---:|
| FFT | 198.7 | 231.7 | 11 | 0.338 | 6.97 |
| OCT | 262.6 | 284.6 | 8 | 0.298 | 9.07 |

Generating each overview DOT took under 0.8 ms, writing it took under
0.5 ms. On the FFT graph a single TranSync stage represents 1,640
operations. The execution view retains 1,899 nodes. A kernel spanning
adaptive optics and Fresnel has one physical instance and references
in both logical stages. The test compared the compiled paths with
export off and on and checked the original graph for mutation.
Timing the same trials matters here. An earlier build tried a different
set of algebraic forms before the decision guards changed.

### Cost of trying more forms

The `screen-r11a` sweep used 32 sensor graphs. Joint selection changed
eight choices. Their median replay savings ranged from 15.56% to 46.43%.
To isolate startup costs, `r11a-cost-control-b` repeated one graph in
three fresh processes per cache state and policy. Each process also
measured a second compilation. The graph `x-2a9215a05099694f110b` had
32 × 128 × 192 samples.

| Median | Single-form heuristic | Joint selection |
|---|---:|---:|
| Cold compilation, ms | 154.16 | 158.98 |
| Cold setup through first launch, ms | 155.19 | 159.67 |
| Primed compilation, ms | 49.98 | 47.62 |
| GPU replay, µs | 30.83 | 19.91 |

Using the unrounded medians, an extra 4.82 ms of cold compilation took
442 replays to recover. Including the first launch changed this estimate
to 411 replays. The primed process showed no extra median compile cost.
The fusion-only control used the same lowering as the joint choice and
took 19.82 µs. A throughput win on a long stream can still be a poor
trade for a short job.

### Holovibes Fresnel

The first paired comparison (`hvp1`) used 256 CPU-cached U8 frames,
32-frame packets, four-packet rolling previews and seven interleaved
rounds. Each round included 20 individual focus edits and 20 bursts.
Both implementations used the same compiler switches. The endpoint was
the preview queue read, before painting. Entries are medians across
rounds. The frame and update measurements are p95 in milliseconds.

| Input, height × width | Implementation | Input frames/s | Oldest | Newest | Individual edit | Last edit in burst |
|---|---|---:|---:|---:|---:|---:|
| 320 × 512 | Native | 96,211 | 2.204 | 1.207 | 1.891 | 2.110 |
| 320 × 512 | C++ NumPy | 93,689 | 2.491 | 1.468 | 2.109 | 2.230 |
| 800 × 1024 | Native | 19,176 | 13.546 | 8.551 | 9.786 | 9.779 |
| 800 × 1024 | C++ NumPy | 19,428 | 12.772 | 7.752 | 10.287 | 9.946 |

At 320 × 512 every pair missed the 5% threshold for newest age and
individual edits. The larger recording gave mixed results for edits.
In a separate instrumented 320 × 512 run, waiting for the preceding
spatial operation accounted for 72.27 µs of the 85.14 µs increase in
mean newest age. These host measurements include asynchronous work.
They cannot identify the cost of a particular kernel.

Compared with a common FP64 calculation, the pooled relative L2 errors
for native and C++ NumPy were 9.00e−7 and 8.74e−7 at 320 × 512, and
1.728e−6 and 1.809e−6 at 800 × 1024. The U8 displays differed by one
level at 512 of 4,915,200 and 4,925 of 22,937,600 pixels. Each difference
crossed a display threshold. The smaller acquisition repeats adjacent
32-frame packets. Preserve the recorded order for playback and count
distinct input packets separately when describing coverage.

After an indexing change, a second seven-round measurement at
320 × 512 (`hvp3`) gave 96,505 vs 94,746 input frames/s. The p95
latencies in milliseconds went from 2.186 to 2.408 for the oldest
frame, 1.186 to 1.377 for the newest, 1.898 to 2.146 for a single
focus edit and 2.001 to 2.208 for the final edit in a burst.
Matching 31 images against FP64 gave relative L2 errors of 8.85e−7
and 8.64e−7. The two paths crossed different display thresholds at
545 of 5,079,040 pixels. Both paths preserved their own images across
the compiler switches. The response time rules out automatic substitution.

The mixed-precision synthetic PCA comparison at 320 × 512 failed the
image gate. The original FP16 path and the decomposed propagation
gave relative L2 errors of 3.86e−4 and 1.72e−4 respectively against
FP64. Despite the smaller aggregate error, 685,818 of 3,932,160 U8
values differed by one level. No performance comparison followed.

### Other Holovibes operations

The R18 Filter2D screen uses 16 F32 planes arranged as four packets
of four modes. The application uses an unnormalized real inverse FFT.
The NumPy graph preserves that convention and the same filter weights.
All paths were checked against FP64 on two inputs, then on changing
buffers. The times are medians of seven interleaved rounds in µs.

| Height × width | Native | NumPy primitives | NumPy joint |
|---|---:|---:|---:|
| 128 × 192 | 23.90 | 35.19 | 35.24 |
| 256 × 256 | 41.36 | 64.74 | 64.64 |
| 320 × 512 | 127.88 | 194.71 | 195.00 |
| 800 × 1024 | 720.33 | 977.34 | 978.54 |

The measured native path launches four kernels and the array path
launches five. A separate multiplication and a protective copy before
the inverse transform increase memory traffic. Any implementation
that reuses the spectrum must prove the input is disposable.

The XY moment screen uses the application's signed frequency weights
and one packet of 14 planes. For the first moment at 320 × 512,
the CF32 path fell from 91.3 to 51.0 µs, while the F32 path grew
from 59.5 to 89.0 µs. A complex angular-spectrum result has a magnitude
operation to fuse with weighting. Fresnel already produces magnitudes.
These are isolated measurements. Deployment also needs the full
application, frame delivery and parameter-update measurements.

### Angular spectrum and the second moment

The original single-precision propagation phase produced relative L2
errors of 1.68% and 1.29% on the smaller and larger recordings. Computing
the frequency coordinates and phase in double precision before storing
the complex transfer in CF32 reduced these to 3.36e−7 and 2.77e−7.
Peak display differences fell from 22 and 18 levels to one. Tests use
an independent frequency grid, including odd lengths.

The XY second moment can share one traversal for magnitude, frequency
weighting and frequency reduction. Compare the explicit task path with
the C++ NumPy expression inside the same application. The following
R24 experiment explicitly selected each path with both passes enabled.
Each cell is a median across seven paired rounds. Latencies are p95
values in milliseconds measured before Qt painting.

| Height × width | Input frames/s | Oldest | Newest | Single focus edit | Final burst edit |
|---|---:|---:|---:|---:|---:|
| 320 × 512 | 60,084 → 72,018 | 4.832 → 3.996 | 3.208 → 2.651 | 19.360 → 19.105 | 20.324 → 19.715 |
| 800 × 1024 | 11,854 → 13,480 | 24.488 → 21.539 | 16.393 → 14.426 | 30.794 → 29.269 | 34.272 → 32.742 |

Both histories replayed exactly against fresh executions of the same
implementation. Between implementations, 161 and 207 pixels out of
3,932,160 at the smaller size and 774 out of 19,660,800 in each larger
history crossed a single display boundary. Both paths were checked
against FP64. Each individual round cleared the 5% performance limits.
The deployment check must also exercise the automatic graph builder.

**Scientific decision still open.** The existing Holovibes XY weights
for FFT bins 18 through 24 at length 32 correspond to −25 through −19
in bin units. The usual signed frequencies are −14 through −8. This
matters even after squaring. A separate FP64 calculation over eight
packets at each size kept the selected planes and optics fixed. The
historical convention multiplied the mean M2 by 2.587–2.588 and
2.597–2.601 respectively relative to signed-bin weights. After matching
the image means, the relative L2 differences were 8.12–8.15% and
8.55–9.03%. This optimization preserves the application's existing
weight convention. A change to the scientific definition needs a
separate decision and its own reference images.

## Integration results

### Compiler checks

R31 used Release binary
`f570ded8ad47abdc570adaa00ededcdc0a7d327e54cf0a4312b41ccfee7fff20`.
All 12,021 small graphs passed in 227.4 s after the kernel cache had been
populated. Each graph ran with neither pass, algebra alone, fusion alone,
the fixed algebra heuristic followed by fusion, and bounded joint
selection. Two input trials per setting exercise 60,105 compiled programs
and 227,190 individual export comparisons. The small grammar has no
algebraic choice. It checks correctness and coverage of the fusion search.

The same binary passed 832 mixed and larger graph configurations across
odd and even sizes, plus 64 sensor configurations. The ordered pair audit
covered 1,296 combinations. It validated 1,068, found 108 invalid and
120 unsupported, and observed 118 fused pairs. The rejection checks used
305 probes. An example per pair establishes neither every valid shape
nor every possible interaction with another operation.

The two independent sibling reductions take one shared input. The table
gives median GPU replay time in µs over seven rotating-buffer rounds.

| Height × width | Pixel exports, primitive → joint | Two sums, primitive → joint |
|---|---:|---:|
| 320 × 512 | 5.91 → 4.41 | 16.36 → 8.42 |
| 800 × 1024 | 18.81 → 13.89 | 34.64 → 12.90 |

### Packing a temporal transform

Selecting a few DFT rows can change the residual after cancellation.
When the following operations can amplify that residual or make a
zero-denominator decision, keep the full FFT and source arithmetic.
The [F32 pack and unpack](../../src/numpy/fft.cu) instead transpose
through padded shared-memory tiles. The in-place C2C plan, output
layout, scale and stream are unchanged. This works for a compact leading
axis independently of the application.

At 320 × 512, an isolated looping graph with fusion disabled needed
625.56 µs per packet at length 32 before this change and 411.55 µs
after it. These are reciprocals of whole-graph throughput, each the
median of three paired rounds. A single length-2 screen went from
37.68 to 53.93 µs. At length 8 it went from 116.45 to 118.14 µs.
At length 16 the three-pair medians were 219.55 and 211.46 µs.
R31 keeps the generic layout path when either dimension is below
half the tile width. This conservative cutoff is a tuning choice.
The experiment does not establish a universal crossover.
The [replay test](../../test/python/test_finite.py) compares complex
output bits against the original packing path and checks both
directions against complex128 on six changing packets.

With the final guards enabled, all 20 packet streams in the R30/R31
comparison matched bitwise and against complex128. Coverage included
flattened inner dimensions 15, 16 and 17 around the cutoff. At length
32 and 320 × 512 pixels, the median packet times were 624.59 and
410.18 µs over seven rotating process pairs. The median of paired
speedups was 1.519×. These isolated measurements disable fusion and
include packet movement through the looping graph.

### HoloDoppler on the primary recordings

The following comparisons use R31 and the original binding from
`2bfd091a` with the **same HoloDoppler application code**. Compare
the automatic controls in seven interleaved rounds. Each trial warms
for 0.5 s and measures 1 s. Use separate runs for uncapped throughput
and for latency at 3,200 input frames/s. The latter uses the same
88 packet ordinals across all arms in the cell. The p95 endpoint is
the original output group ready in host memory. The last two columns
give the medians of the paced trials. These are warm-cache compilation
times. The final column includes setup through the first observed
host output, an upper bound.

| Height × width | Profile | Uncapped input frames/s | Host p95, ms | Compile, ms | Through first output, ms |
|---|---|---:|---:|---:|---:|
| 320 × 512 | FFT | 75,507 → 37,932 | 1.188 → 1.777 | 112.0 → 54.7 | 190.9 → 127.9 |
| 800 × 1024 | FFT | 15,466 → 7,801 | 4.012 → 6.141 | 173.1 → 128.5 | 256.6 → 209.2 |
| 320 × 512 | PCA, prior off only | 83,036 → 82,725 | 1.280 → 1.173 | 39.7 → 42.8 | 114.1 → 121.9 |
| 800 × 1024 | PCA | 20,149 → 17,680 | 3.326 → 3.638 | 156.6 → 95.3 | 233.7 → 170.8 |

**Release concern.** The three eligible comparisons with the prior
automatic implementation missed both limits in all seven paired
rounds. For the larger FFT recording, uncapped inputs ranged from
7,728 to 7,838 frames/s. Every trial fell short of the recording's
8,000 Hz acquisition rate, even with cached input. The smaller FFT
ranged from 37,051 to 38,464 frames/s against a nominal 37,037 Hz.
These measurements leave little or no capacity for other work.
For PCA at 320 × 512 the prior automatic implementation failed the
image comparison, so the off comparison cannot clear that rollout.

Both automatic FFT plans fuse centering and the weighted outputs.
The protected plan materializes the full temporal FFT before selecting
bins and cannot absorb the same optical operations into the spatial
FFT. Disabling both passes in R31 reduced throughput further, to
27,694 and 5,649 frames/s. The slowdown against the earlier automatic
implementation remains even though the new passes improve on the
disabled control. Recovering a faster legal plan is the highest
priority before merging. Changes to the order of projected sums
need explicit checks on cancellation, branch and display boundaries.

The finite replay uses a separate FP64 calculation with complex128
transforms. For each pixel the reference diagnostic compares the
absolute error to 2e−4 times its FP64 magnitude plus 1e−5 times the
plane peak. The direct F32 comparison to the archived off control
remains separate. On the smaller FFT recording every product stayed
inside the FP64 diagnostic. The earlier automatic binding had a slightly
smaller relative L2 error for each product. At 800 × 1024, M1 had
159 diagnostic outliers for the original automatic path and 160 for
R31 out of 6,553,600 raw samples. Both had 37 in the averaged product.
The raw relative L2 errors were 2.3393e−5 and 2.3394e−5.

At 320 × 512 the prior automatic PCA path had 2.393% raw relative L2
error, compared with 2.827% for both the original off control and R31.
It also produced 2,922,681 outliers to that off control across the raw,
averaged and flat-field products. This difference is large enough to
keep the direct comparison failure visible even though the prior path
was closer to FP64 overall. At 800 × 1024 the raw PCA errors were about
0.671% in all four controls. All six compiler settings for each profile
are available in the detailed precision records.

### Precision on additional recordings

The smaller PCA profile shows why both comparisons are needed. Three
windows used identical U8 input bytes across implementations within
each window. The relative L2 columns refer to the raw PCA sum against
the double-precision calculation. The direct column counts differences
outside tolerance for the prior automatic implementation against prior
off, summed over raw, averaged and flat-field products.

| 320 × 512 window | Prior on vs off | Prior on vs FP64 | R31 on vs FP64 |
|---|---:|---:|---:|
| Primary, frame 0 | 2,922,681 | 2.393% | 2.827% |
| Primary, frame 32,768 | 2,922,256 | 2.393% | 2.502% |
| Other recording, frame 0 | 2,923,058 | 2.944% | 2.762% |

The implementation closer to FP64 changed with the recording. R31 had
no direct failures on those three windows. A lower aggregate error does
not certify preservation of individual pixel values. Keep both error
criteria visible and do not infer a general winner from the first file.

Across twelve recording runs each of the six controls produced
60 products including averages and flat fields. Every R31 control
passed all direct F32 comparisons. For every control, including
the original ones, 36 of the 60 products had no FP64 outliers at
the diagnostic tolerance. The 24 with outliers comprised all 18
PCA products and the six raw or averaged M1 products at 800 × 1024.
Raw M1 counts on the new automatic path were 160 and 215 on the
two primary windows and 1,371 on the second recording, each out of
6,553,600 values. Direct parity and agreement with the physical
calculation answer different questions.

### Generated frames

Ten independent finite runs compared four compiler settings on
identical generated U8 fringes with sensor noise. FFT covered
128 × 192 at depths 16, 32 and 64, plus 256 × 256, 319 × 511,
321 × 513 and 720 × 1280 at depth 32. PCA covered 128 × 192 at
depths 16 and 64 and 720 × 1280 at depth 32. The 30 pair records
include product-level FP64 errors and direct differences.

All ten passed the direct F32 comparisons. Six FFT runs also stayed
inside the FP64 diagnostic envelope for every output. The 720 × 1280
FFT had 253,832 outliers in 7,372,800 raw M1 samples on both R31
settings and 253,805 on the original automatic path. All three PCA
runs had FP64 outliers. The viewer marks these four cases inconclusive.
These images test sizes and depths. They do not measure diversity
across acquisitions.

Five of those FFT configurations also ran one uncapped playback
comparison each. These are exploratory rates in input frames/s with
the same generated data as the precision checks. Keep them separate
from the seven-round recording comparisons.

| Height × width | Depth | Prior off | Prior on | R31 off | R31 on |
|---|---:|---:|---:|---:|---:|
| 128 × 192 | 16 | 87,144 | 103,058 | 88,936 | 97,338 |
| 128 × 192 | 64 | 111,929 | 162,082 | 121,492 | 141,198 |
| 319 × 511 | 32 | 21,016 | 55,805 | 23,938 | 31,844 |
| 321 × 513 | 32 | 21,404 | 57,840 | 24,411 | 32,549 |
| 720 × 1280 | 32 | 3,972 | 13,942 | 5,079 | 7,017 |

### Holovibes automatic selection

R31 reran the shipped graph builder with the same propagation
implementation on each side. The control explicitly chose the
moment task. The automatic path emitted `cuda-map-plane-sum`.
These are same-build implementation comparisons. The earlier
R24 results above used explicit selection on both sides.

| Height × width | Input frames/s | Preview frames/s | Oldest | Newest | One edit | Burst end |
|---|---:|---:|---:|---:|---:|---:|
| 320 × 512 | 57,470 → 67,416 | 1,796 → 2,107 | 5.360 → 4.573 | 3.655 → 3.093 | 19.634 → 19.239 | 20.947 → 20.764 |
| 800 × 1024 | 11,518 → 13,028 | 360 → 407 | 25.674 → 22.759 | 17.171 → 15.295 | 31.673 → 30.421 | 35.368 → 33.616 |

Each entry is a median across seven paired rounds. Latencies are
p95 in milliseconds. Each pair at both sizes satisfied the input
throughput and all four latency thresholds. Of 700 submitted focus
edits per implementation per size, all 280 terminal edits settled.
At the smaller size each path coalesced 414 intermediate requests.
At the larger size the task coalesced 417 and the automatic path 412.
A settled preview requires all four contributing packets to carry
the requested revision. Timing ends before Qt painting.

Compile time changed from 230.82 to 208.75 ms and from 267.51 to
274.81 ms respectively. First preview after scheduler start changed
from 8.27 to 9.38 ms and from 21.76 to 20.50 ms. Observed peak process
working sets rose by 1.74 and 1.54 MB respectively. These startup
and memory observations are separate from steady performance.

The two smaller input histories produced 197 and 195 one-level
differences in 3,932,160 U8 samples each. The two larger histories
each produced 774 in 19,660,800. The conversion boundaries accounted
for every difference. The larger of the two aggregate relative L2
errors against the FP64 calculation was 3.589e−7 for the task and
3.591e−7 for automatic selection at 320 × 512. At 800 × 1024 it was
3.028e−7 for both. The worst individual images reached 3.917e−7 and
3.918e−7 on the smaller input, and 3.343e−7 on the larger one.
Both calculations used the application's weight convention.
FP64 agreement leaves the scientific choice of weights open.

### Small synthetic images

Two generated fringe and noise inputs check dimension parity. The
first odd-size probe stopped at its 64-packet diagnostic limit before
the focus transitions completed. A separate probe retained the same
1,174,405,120-byte budget per CF32 capture file as the original
320 × 512 case. It kept the inputs, focus updates, double-precision
checks, packet replay and production graph-builder objects unchanged.
After one screen per shape, seven fresh paired runs gave the medians
below. The frame rate is steady throughput before the edits. All
latencies are p95 in milliseconds.

| Height × width | Input frames/s | Oldest | Newest | One edit | Burst end |
|---|---:|---:|---:|---:|---:|
| 127 × 193 | 168,081 → 184,451 | 2.081 → 1.891 | 1.425 → 1.272 | 17.270 → 17.396 | 17.613 → 17.455 |
| 128 × 192 | 210,937 → 238,621 | 1.611 → 1.363 | 1.053 → 0.871 | 17.020 → 16.995 | 17.532 → 17.219 |

The even shape passed every paired limit. On the odd shape the
single-edit p95 rose by 5.24% in one pair and the burst-end p95 by
6.21% in a different pair. Each metric passed the other six pairs.
All 280 terminal edits settled per arm and shape. This is a missed
latency gate even though the medians passed. The working tree selects
M2 by operation and settings across image sizes. There is no measured
boundary supporting a dimension cutoff. Keep this as a rollout concern
alongside the HoloDoppler regressions.

On both recorded sizes and both small shapes, the sum of logged
compiler device buffer allocations fell by about 30.1% for M2.
This excludes library workspace, queues, task-owned allocations and
the CUDA context. It does not measure total peak GPU memory.

### Holovibes Fresnel and M0

The final production registry was used for the native and explicit
C++ NumPy versions of Fresnel. Both passes were enabled. The rows below
are single paired screens. They disqualify a replacement at this stage.
They cannot quantify long-run variation.

| Height × width | Input frames/s | Newest p95, ms | One edit p95, ms | Burst end p95, ms |
|---|---:|---:|---:|---:|
| 320 × 512 | 91,181 → 74,771 | 1.287 → 2.853 | 2.082 → 2.776 | 2.283 → 4.277 |
| 800 × 1024 | 18,365 → 15,519 | 9.438 → 12.653 | 10.028 → 12.183 | 10.130 → 12.178 |

Relative L2 against FP64 changed from 8.88e−7 to 8.63e−7 over 32
smaller images and 1.71e−6 to 1.79e−6 over 31 larger images. In 576
and 5,683 displayed pixels respectively, the two F32 computations
rounded to different bytes. The conversion boundaries accounted for
those changes. The implementation closer to FP64 depends on the input.

Seven separate pairs kept the native task. The archive used historical
lowering. Only the R31 arm had the two compiler switches, both enabled.
Each entry shows separate medians and the number of paired rounds
within the agreed limit. Latencies are p95 in milliseconds. Throughput
was stable across versions. Newest-frame p95 rose 6.89% and 6.49% by
ratio of medians. Taking the median of within-round changes instead
gives increases of 2.61% and 5.39%. At 320 × 512 the one-edit figures
also differ, 13.30% and 2.99%. The smaller recording therefore shows
variable latency with some missed rounds. It does not establish a
consistent regression of that magnitude.

| Height × width | Input frames/s | Oldest | Newest | One edit | Burst end |
|---|---:|---:|---:|---:|---:|
| 320 × 512 | 91,608 → 91,475 (7) | 2.457 → 2.508 (6) | 1.320 → 1.411 (5) | 2.161 → 2.448 (4) | 2.454 → 2.093 (6) |
| 800 × 1024 | 18,587 → 18,560 (7) | 14.641 → 15.007 (4) | 9.293 → 9.896 (3) | 10.161 → 10.349 (6) | 10.002 → 10.419 (5) |

Each trial issued twenty single focus edits and twenty four-edit
bursts after warmup. Burst timing starts at the last request. The M0
clock stops at the first matching XY revision. M2 requires that revision
on all four contributing packets. Compare the rows within each experiment.
In the M0 native version check R31 ran both passes with no proposals
and no cooperative nodes. These observations cannot attribute the latency
variation to fusion.

### Fresnel with a display-only conversion

The earlier screen treated the final U8 conversion as a numerical
decision. For a private, scaled F32-to-U8 XY preview the planner now
allows upstream rounding differences. The compiler selected cuFFT
callbacks for multiplication and magnitude in every decomposed trial.
Mean remained separate. Processed recording retains the original guard.

We repeated the FFT/M0 comparison on the RTX 3090 with both passes on,
using the first 256 frames of each recording. Each cell gives native
and decomposed medians across seven paired rounds. Latencies are p95
in milliseconds. Focus timing ends at the first matching XY revision
before painting. Burst timing begins at the fourth edit.

| Height × width | Input frames/s | Newest | One edit | Burst end | Graph compile, ms |
|---|---:|---:|---:|---:|---:|
| 320 × 512 | 91,438 → 90,728 | 1.796 → 2.024 | 2.300 → 2.297 | 2.733 → 2.648 | 230.4 → 239.2 |
| 800 × 1024 | 18,013 → 18,159 | 11.124 → 9.658 | 10.588 → 10.460 | 10.503 → 11.053 | 275.5 → 268.3 |

Both sizes met the 5% throughput limit in all rounds. Newest-frame
latency at 320 × 512 missed in all seven. At 800 × 1024 burst latency
rose 5.23% by ratio of medians and 4.31% by median paired change.
At this point the native task remained the production default.

Relative L2 against FP64 changed from 8.91e−7 to 8.69e−7 over 27 smaller
images and from 1.71e−6 to 1.80e−6 over 24 larger ones. The two paths
differed by one level at 448 of 4,423,680 and 4,473 of 19,660,800 pixels.
Every difference crossed a rounding boundary. This covers the sampled
previews. A nearly flat image can amplify rounding during scaling.

In isolated 14-plane tests, accumulating magnitudes atomically in the
cuFFT store callback and dividing separately beat a separate mean in
14 of 14 rounds at 320 × 512 and 12 of 14 at 800 × 1024. The two runs
saved 14.3% and 12.8% at the smaller size and 1.8% and 3.4% at the
larger size. Both passed FP64 checks. The atomic sum varied on replay.
One repeated small image changed by one level at one pixel after direct
U8 conversion. This experiment excluded rolling averages and live focus.
The atomic variant remains a benchmark candidate.

We also tested two synthetic point sources with amplitude ratios of
0.1, 0.0001 and 0.000001. Without atomic accumulation the callback
and separate primitives produced identical display bytes in all six
cases. At the smallest ratio, scaling an almost constant image stretched
F32 noise across many U8 levels. Both paths differed from FP64 by up
to 79 levels. Atomic accumulation changed up to 38 levels relative to
the separate primitives, despite relative L2 below 2e−7 before scaling.

### FFT with signed temporal bands

[Holovibes](../../src/holovibes/src/pipeline/processing/temporal.hh)
now uses C++ NumPy for temporal FFT, RFFT and band selection at ordinary
sizes. Beyond the NumPy element limit the legacy temporal transform
remains available. With both passes enabled, eligible FFT previews use
one-sided storage through the timing queue. Processed recording,
registration, autofocus, 3D cuts and a separate pre-propagation filter
retain the dense FFT. RFFT preserves its original one-sided semantics.

For an FFT of length N, choose a start Z and a positive width W with
Z + W ≤ floor(N / 2). Holovibes processes the half-open ranges
[Z, Z + W) and [N − Z − W, N − Z). This reflects the selected interval
without overlapping it. The endpoints need special care because the
conjugate of bin k is at (N − k) mod N. At length 32, choose Z = 0 for
the lowest seven bins or Z = 9 for the highest seven, with W = 7 in
both cases. Z = 0 and W = 16 covers all 32 bins. RFFT exposes all 17
one-sided coefficients directly, including Nyquist.
The Z controls retain invalid input and mark both fields in red until
the range is valid again, including after a window change or restart.

The GPU input queue assembles each temporal window and applies the
stride. FFT and RFFT read that window through a reshape view. Previously
a second queue copied one window per packet without combining windows.
The scheduler retains the input slot until the FFT finishes. The number
of iterations that can overlap depends on the available input slots.
For U8 frames at 320 × 512 and a 32-frame window, removing the extra
queue saves a 5 MiB copy per window and three such slots at the default
queue depth. The PCA paths still use their own processing queues.

For real input and length 32, bins 7 through 13 and 18 through 24
require eight distinct representatives. The second band maps to
conjugated bins 14 through 8 in that order. The temporal FFT emits 17
planes and the queue stores eight. The selected CF32 payload falls from
17.5 to 10 MiB per packet at 320 × 512 and from 87.5 to 50 MiB at
800 × 1024. This excludes scratch space and other queue slots.

Angular spectrum uses eight spatial forward transforms. Its inverse
load callback reflects both spatial axes and conjugates the negative
frequencies before applying the complex transfer. All 14 inverse
transforms remain. Keeping this callback in the angular task preserves
the double-precision phase grid and focus event handling. Fresnel's
complex lens still requires 14 spatial transforms. Horizontal fusion
can share the input and lens for both signs in one kernel, at the cost
of storing the products before the FFT.

The comparison used an RTX 3090 Release build, both passes on and F16
off. Each run looped the first 256 U8 frames from the CPU cache, with
32-frame windows and strides and a rolling average of four packets.
The smaller clip contains repeated packets. The original implementation
used a complex temporal transform with an integer load callback.
Figures are medians of seven interleaved rounds per implementation.
Each round used 500 ms of warmup, a one-second steady window and 20
individual and 20 four-edit focus requests. Focus timing ends when a
complete XY preview reflects the final request, before painting.

| Propagation | Height × width | Input frames/s | Gain | Newest p95, ms | Focus p95, ms | Burst p95, ms | Compile, ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Angular M2 | 320 × 512 | 69,012 → 80,959 | +17.3% | 3.262 → 2.822 | 19.334 → 18.563 | 20.197 → 19.944 | 202 → 204 |
| Angular M2 | 800 × 1024 | 12,601 → 15,722 | +24.8% | 15.909 → 13.215 | 30.747 → 28.100 | 32.408 → 29.936 | 270 → 258 |
| Fresnel M0 | 320 × 512 | 91,497 → 94,257 | +3.0% | 1.990 → 1.236 | 2.267 → 2.079 | 2.630 → 2.106 | 225 → 231 |
| Fresnel M0 | 800 × 1024 | 18,636 → 21,029 | +12.8% | 9.560 → 5.643 | 10.737 → 9.955 | 10.638 → 10.116 | 284 → 301 |

The automatic path was faster than the original in all seven rounds
of each comparison. Forcing paired Fresnel products yielded 93,754 and
19,901 frames/s. Expanding signed planes at FFT load won five rounds
at the smaller size and all seven at the larger size. Keep it as the
default. The forced comparison used the same application graph with
`pair_products` set on the signed expansion. Check the actual callback
labels in the [NumPy backend table](../../src/numpy/README.md#hermitian-symmetry).

The independent FP64 calculation uses the full temporal FFT, the exact
signed slices, an unnormalized spatial inverse for angular spectrum,
the original M2 weighting and fresh sums of four consecutive packets.
Across eight aligned output windows the new relative L2 errors were
0.331 and 0.267 parts per million for angular spectrum and 0.895 and
1.822 parts per million for Fresnel. Each arm reproduced its own raw
and display outputs on a second start. The automatic path also passed
the first fully updated XY comparison after a +10 mm focus edit at
both sizes with both propagation methods. The largest display error
against FP64 was one level in all these checks.

### F32 PCA with direct byte products

Holovibes exposes **Allow F16 computations**, **Cooperative fusion** and
**Algebraic optimization** independently in Preferences > Advanced.
With cooperative fusion enabled, eligible F32 and CF32 Fresnel inputs
use the array expression. A mixed-precision task can still be selected
when F16 is allowed and eligible. Disabling cooperative fusion selects
the native Fresnel task. The former implementation setting has been
retired and older files containing that flag are accepted.

With F16 disabled and fusion enabled, the application can queue U8
samples and request ordinary casts and matrix products. Both the Gram
and projection kernels must be eligible. The direct kernels cover up to
32 sample rows. The Gram cost also accounts for partial sums. A batch
of four 32-frame windows then occupies 20 instead of 80 MiB for a
320 × 512 input and 100 instead of 400 MiB for an 800 × 1024 input.
These are packet sizes, excluding outputs, workspaces and queue capacity.

The comparison used a Release RTX 3090 build, the first 256 U8 frames
of each recording, a CPU cache, 32-frame windows and strides, the first
16 eigenvectors, M0 and a four-packet rolling average. Both compiler
passes were on. Each entry shows original F32 → direct products with
array Fresnel. The table gives medians across seven interleaved rounds.
Latency is reported separately from the throughput decision. Focus
ends at the first matching XY revision before painting. Burst timing
starts at the final edit.

| Height × width | Frames/s | Newest p95, ms | Focus p95, ms | Burst p95, ms | Compile, ms |
|---|---:|---:|---:|---:|---:|
| 320 × 512 | 101,328 → 150,074 | 3.116 → 2.924 | 1.640 → 2.053 | 1.959 → 2.058 | 294.7 → 297.9 |
| 800 × 1024 | 22,300 → 30,414 | 15.538 → 9.915 | 8.651 → 7.855 | 8.563 → 7.962 | 406.1 → 356.2 |

Changing Fresnel alone moved throughput by +0.3% and −1.2%.
In a second seven-round comparison with direct U8 products in both
arms, native and decomposed Fresnel were within 0.3% of each other
on input throughput at both sizes.
The speedup came primarily from the matrix products and the byte queue.
The raw image relative L2 error against FP64 over eight aligned startup
windows fell from 1.082% to 0.600% and from 0.138% to 0.043%. Maximum
U8 errors against FP64 fell from 15 to 9 and from 3 to 1 levels.
The smaller recording repeats some packets. These observations cover
the two measured windows and do not guarantee a particular eigenbasis
for a nearly degenerate spectrum.

### Cancellation in byte projections

A further experiment split each F32 coefficient into a coarse value
on a power-of-two grid and its residual. With 32 terms, U8 inputs
and magnitudes up to 2,048 grid units, the high part accumulates
exactly when representable. A second sum accumulates the residuals.
The guarded variant uses an error bound to select individual
outputs for a fresh FP64 calculation.

On the two selected packets of the smaller recording and two column
offsets, all seven methods passed the FP64 criterion. The archived
coefficient grid bounds every dot prefix to fewer than 48 binary
digits. FP64 accumulation was exact here. The table gives median GPU
time in µs over seven interleaved rounds per offset on resident buffers.
SGEMM starts from previously converted F32 samples.

| Method | Offset 0 | Offset 7 |
|---|---:|---:|
| Primitive SGEMM | 46.12 | 45.84 |
| Direct F32 FMA | 28.30 | 28.44 |
| TwoSum with product residuals | 71.96 | 72.25 |
| Kahan with product correction | 37.56 | 37.54 |
| Direct with FP64 retry | 1,092.20 | 1,114.11 |
| Split coefficients | 40.32 | 40.56 |
| Split with FP64 retry | 42.86 | 43.11 |

The direct guard selected 99.84–99.99% of outputs and every retry
matched the rounded reference bitwise. The split guard selected none
on the recorded packets. The unguarded split reduced the worst
relative L2 from about 1.56e−6 to 2.54e−8 on these packets, but lost
small values on two additional synthetic families.

Each new challenge group uses two packets per offset with 256 synthetic
histories per packet tiled 640 times. In the dense low-rank case, the
unguarded split missed 2,560,000 of 5,242,880 outputs at each offset.
When the residual itself cancels, it missed all 5,242,880. The split
guard and TwoSum had zero misses on both groups. A separate mixed case
exercised both retry and bypass decisions in one packet. An extreme
constructed case put a term of 2⁻⁶² or 2⁻⁶¹ between opposing coefficients.
Ordered FP64 accumulation itself lost that term. Exact integer sums
exposed the loss. All comparisons in that group are ineligible.

Retain these as experiments. No compensation kernel is deployed.
The study viewer reports a failed pair when either arm fails and
retains separate per-arm counts. No time is reported for a failing
group. Arithmetic accuracy here does not validate PCA end to end.

### Final graph inspection

Both HoloDoppler examples used generated 25 × 31 frames. Seven
compilations of each trace had identical path and stage records with
export both enabled and disabled. After one warmup, the compilation
columns give medians of three trials per option in milliseconds.
Timing the separate snapshot and file write excludes Graphviz.
Each render is a single wall-clock sample including process startup.

| Pipeline | Source operations | Overview / execution nodes | Compile off / on, ms | Snapshot / write, ms | Overview / execution render, s |
|---|---:|---:|---:|---:|---:|
| PCA and Fresnel | 43 | 6 / 49 | 67.04 / 69.01 | 0.77 / 0.39 | 1.76 / 0.37 |
| FFT and full-pairwise TranSync | 1,891 | 11 / 1,899 | 220.07 / 248.60 | 0.63 / 0.54 | 0.34 / 7.28 |

The PCA example exposes a shared cuFFT kernel between Fresnel and
data extraction. The TranSync execution SVG spans 392,246 layout units
and uses reduced Graphviz ranking and routing work. It is useful for
local inspection at high zoom. Start with the eleven-stage overview.

The compiled C++ Holovibes examples use 128 × 192 synthetic frames and
a test display sink. They exercise graph inspection independently of
scheduler timing. PCA with explicit Fresnel arrays has 45 operations
and 44 compiled tasks, with 5 overview nodes and 52 execution nodes.
Temporal FFT with angular spectrum and automatic M2 has 30 operations
and 27 compiled tasks, with 5 and 35 displayed nodes. Execution diagrams
also show graph boundaries. Their node count differs from the task count.

### Final search cost

The R31 journals contain 13,365 graph and size combinations. The
12,021 small checks, 896 other correctness checks and 448 timed cases
took 1,036.3 s in eleven batches, the longest 256.6 s. The rotation
batches account for 764.9 s. These times exclude building, application
tests, fixture generation outside the journals and report generation.

Separate startup probes used three fresh process pairs per cache
state. Times below are medians, in milliseconds. “Primed” reuses the
disk cache across processes. A repeat within the same process is
recorded separately in the viewer.

| Development graph | Cold heuristic | Cold joint | Primed heuristic | Primed joint |
|---|---:|---:|---:|---:|
| Temporal and spatial FFT, index 1 | 230.66 | 373.86 | 53.65 | 87.55 |
| Projection, index 4 | 111.61 | 108.09 | 5.74 | 6.19 |

The FFT case chose the original expression and saved a median 7.16 µs
per replay over seven paired rounds. Including capture, the median
paired setup penalty was 130.27 ms cold and 33.49 ms primed. The
estimated break-even points were 18,200 and 4,679 replays. The
projection kept the heuristic expression. A startup measurement alone
cannot establish an advantage from selecting an alternative.

## Validation and budget

One implementation writer owns source and tests. The lead coordinates
one execution owner across builds, tests and GPU work. The benchmarker
checks matched comparisons. Obtain fresh independent review for behavior
changes. Use the [Release integration gate](../../AGENTS.md) after focused
checks. No CI changes, new dependencies or automatic merges.

| Check | Acceptance |
|---|---|
| Replay | All outputs correct on changing inputs and stable across updates |
| Performance | Paired resident GPU rounds, rotating buffers primary, other cache modes separate |
| Application | At least 95% of native throughput and at most 105% of native p95 frame and update latency at each required size |
| Diagnostics | Keep existing detailed graph and failure paths, check compact stage names and boundary edges |
| Cost | Track build, cold and warm compilation, first output, peak memory and measurement wall time |

Use a two-minute pilot and target ten-minute iterations. Monitor elapsed
time and throughput each minute. Split large grids into resumable batches.
Reserve time for review, Release testing and a handoff by 09:00 local on
23 December 2026. Preserve incomplete results as gaps.

### Final checks

R31 passed all 176 Release CTest entries in 171.70 s. This preset
excludes performance tests. Nine tests inside the entries were skipped.
Separate runs covered seven of those checks. Two hardware-specific
checks remain unexecuted on this RTX 3090, the SM120 FP16 Fresnel
comparison and a schedule crossover requiring 96 MiB of L2.

| Additional check | R31 outcome |
|---|---|
| HoloDoppler | 414 passed in 48.32 s |
| Focused Holovibes suite | 86 passed in 6.78 s |
| Angular spectrum | 11 passed in 0.75 s |
| Odd-rectangle Fresnel | Passed the GPU-labelled double-precision test |
| Holotask with optional FP16 checks | 249 passed in 48.56 s, including bounded recording playback |
| Installed runtime without CUDA_PATH | Three fresh compilations resolved the bundled include path. Small PCA passed in 44.21 s |
| Scientific exports | Three HDF5 and NumPy export tests passed in 4.13 s |
| Study archive | All 13 tests passed in the pinned isolated environment |
| Inputs to the build | 393 native source files, 13 scripts, three compiler binaries, installed and build-tree Python bindings and six frozen controls matched the recorded hashes |

These rows overlap with CTest. They are separate checks, so their
counts should not be added to 176. The installed-asset test confirms
that packaged headers resolve with the toolkit environment variable
removed. The host still has a toolkit installed.

## Final choices

Of 192 timed development graphs, 44 had multiple legal forms. Letting
fusion compare the alternatives changed 16 selections relative to the
algebraic heuristic. All 16 were clear replay wins in the temporal and
spatial family. Recovering the extra compilation and capture cost took
an estimated 2,275 to 5,114 replays. Seven broke even by replay 4,200.

On the 224 previously held-out graphs, the final numerical safeguards
left one legal form per graph. All 224 stayed within 5% of the final
single-form heuristic. Against the archived automatic compiler, 222 of
224 were within 5%. Two paired projection graphs missed. The independent
handwritten schedules were timed in the original blind run only. That
run put 96 of 224 within 5% of the fastest measured schedule including
handwritten alternatives. The corresponding final score is unknown.

A separate stress set deliberately varied sensor shapes to expose
competition between forms. The selector changed 26 of 32 decisions and
all 26 won clearly. This measures a specific opportunity. Its frequency
in production remains unknown.

## Risks and rollback

Keep the baseline accessible for comparisons. Fall back to the original
legal computation when a rewrite or a fusion cannot preserve the contract.
Keep an explicit native task if evidence for replacing it is inconclusive.
Do not silently enable a fallback detector for a named pipeline. Leave
the merge decision to the human.
