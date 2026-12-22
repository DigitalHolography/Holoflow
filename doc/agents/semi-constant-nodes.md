# Semi-constant tensors for live focus

**Status** · First implementation on `b9ed38d8` with the Holovibes pitch, CAO and recording changes. [Current scope](#current-scope) describes the delivered behavior. The remaining sections record the design goals and validation plan.

[Optical example](#worked-example) · [Tensor ports](#tensor-inputs-for-native-tasks) · [Compiler](#compiler-design) · [Queues](#scheduler-and-queue-contract) · [CUDA Graphs](#cuda-graph-execution) · [Validation](#delivery-and-validation)

## Decision

Use an ordinary tensor edge for each mathematical dependency. A **semi-constant** is a tensor whose value changes only when one of its declared inputs changes. The compiler schedules the pure part of that computation once per revision used by a section. A mixed operation, such as multiplying a changing field by a lens, still runs for every packet.

**Bind a parameter snapshot when a packet first enters the affected computation. Carry that snapshot with the packet across queues.** Each section computes its own lens or filter into stable, section-local storage on its own stream. This permits sections to be on different revisions simultaneously. There is no global stop, synchronous broadcast or requirement that queues become empty.

The deliberate trade-off is that old work already admitted can still appear after a slider move. Preserve FIFO order and show the distance of the displayed image. Do not silently drop queued scientific data to improve perceived latency.

## Current scope

- Holoflow accepts multiple named scalar parameters with the seven existing tensor dtypes. Repeated host and device references to a key share one logical value. A single edit or an atomic update of several keys publishes an immutable snapshot. The compiler tracks each node's dependencies. A history reset follows per-key admission generations, even when warm-up hides a whole revision.
- Packet-level fusion remains enabled where it preserves pure preparation and explicit parameter ports. Algebraic simplification stays disabled on live graphs. A prepared tensor can be an external input to a fused kernel.
- One ordered admission point assigns a revision. One-to-one batch queues preserve the value and revision through serial execution, reservation and replay. Unsupported joins, rebatching and histories without reset support fail compilation. Finite runs accept edits before start. See the [Python API and example](../../python/README.md#live-scalar-parameters).
- The scheduler validates each edit before publishing it. The setter returns on acceptance. Holovibes labels the delivered image with its distance. For a rolling preview a new request waits until the display section receives a complete window from the current revision. This acknowledgement does not measure Qt paint time. Request IDs and a general presentation event API remain future work.
- Processed Fresnel preview uses the same distance for native or decomposed propagation, Shack–Hartmann propagation, Zernike defocus and both flatfields. Native tasks read a host tensor when preparing the section. A decomposed lens reads a device tensor. Registration and history restart on a revision change. Preview latency sampling accounts for each suppressed window when the first completed image of a new revision reaches the display section.
- When recording is configured or spatial contrast, local PCA or 3D cuts are enabled, Holovibes retains the existing graph update path. Live 2D flatfields use [cached algorithm variants](flatfield-graph-variants.md) or direct execution when a section cannot be captured. Angular spectrum keeps its existing event path. Live recording transitions, broader queue types and performance measurements are outside this first implementation.

## Objective and success criteria

- In a compatible running preview, changing only propagation distance keeps acquisition, file position, scheduler, queues, FFT plans, tensor addresses and CUDA Graph executables alive. Neither retracing nor compiler invocation occurs.
- Every valid output has one coherent distance across every CAO pass, final propagation, flatfield, history and metadata. Results match a fresh fixed-distance reference on the same input sequence with the [specified history rules](#history-delay-and-warm-up).
- A decomposed expression and a monolithic kernel use the same input and scheduling contract. The manager knows the public parameter key. It never needs a list of consumers.
- At steady focus, no per-frame lens regeneration, graph capture, parameter upload, per-node polling, new GPU synchronization or per-frame heap allocation is required.
- Report input continuity, time to the first **valid displayed** new result, warm-up exclusions, memory and steady-state overhead. These criteria still need measurement.

### Existing evidence

| Today | Consequence for this design |
| --- | --- |
| [Focus handling](../../src/holovibes/src/ui/main_window.cc) selects a named event or a graph update. [Manager](../../src/holovibes/src/pipeline/manager.cc) stops and joins the scheduler before recompilation. | Reusing a compatible task during recompilation does not give live execution. Keep that path for incompatible changes. |
| [Graph builder](../../src/holovibes/src/pipeline/graph_builder.cc) puts a dual-reader queue before correction and an aberration correction queue after it. | A single shared mutable GPU scalar can give one frame two distances. |
| [Compiler](../../src/holoflow/src/runtime/compiler.cc) infers constants, evaluates some early and supplies scalar values for specialization. [NumPy map generation](../../src/numpy/map.cc) can embed those values. | Preserve parameter identity through tracing, lowering and fusion. Never specialize a changing value from its initial contents. |
| [Scheduler](../../src/holoflow/src/runtime/graph_exec.cc) supports ordinary, captured and prequeued work, partial checkpoints and FIFO retirement. | Attach the snapshot to the actual work and reservation, including retries. A callback before CUDA graph launch alone misses ordinary execution. |
| [HoloDoppler Fresnel](../../example/HoloDoppler/holodoppler/computations/spatial_propagation/fresnel.py) and [CAO](../../example/HoloDoppler/holodoppler/computations/adaptive_optics/__init__.py) derive separate phase factors. | Retain mathematical dependence through Python expressions even when there is no Fresnel task left. |

## Worked example

The boxes below describe logical stages. The compiler still chooses the actual section boundaries. A dotted arrow means a local tensor computed from the packet's immutable snapshot. Parameter references in different sections must not add cross-queue synchronous edges.

```mermaid
flowchart TD
    A["Acquisition → temporal FFT or PCA"] --> B["Dual reader · current and delayed field"]
    B --> C["Bind revision at first optical use"]
    C --> D["Subaperture Fresnel → sensor average"]
    C --> F["Correct the delayed field"]
    D --> E["Sensor flatfield → slopes → Zernike fit and phase"]
    E --> F
    E --> Z["Defocus estimate"]
    F --> G["Correction FIFO · field + revision"]
    G --> H["Final Fresnel → moment → image flatfield"]
    H --> I["Registration → averaging → preview or export"]
    P["z · scalar tensor in sensor section"] -.-> D
    P -.-> E
    P -.-> Z
    Q["Same revision · local z in propagation section"] -.-> H
```

A packet here is a logical correction/propagation item, usually a temporal window or mode group. It is not necessarily a camera frame, a CUDA launch or an entire queue write. If several items share one lens in a batched launch they must share a revision.

### Changing focus with work in flight

Example with accumulation one, revision 7 at 490 mm and revision 8 at 510 mm. Assume that the timed input queue contains fields independent of distance.

| Step | CAO section | Correction FIFO | Final propagation section |
| --- | --- | --- | --- |
| 1 | Packet 101 submitted with 7 | 100 at 7 | Finishing 99 at 7 |
| 2 | UI submits 510 mm. Packet 101 keeps 7. | 100 at 7 | Reserves 100 with 7 |
| 3 | Packet 102 binds 8. Queue the new sensor lens before computing 102. | 101 at 7 once committed | Runs 100 with 7 |
| 4 | Packet 103 also uses 8 | 102 at 8 after 101 is taken | Runs 101 with 7, even though the UI requests 8 |
| 5 | No further change | 103 at 8 | Takes 102, computes its local lens and flatfield for 8, then launches 102 |

An unprocessed field waiting **before** the boundary can use the new distance. A corrected field waiting **after** it cannot. If CAO is disabled, bind at final propagation. If distance is used earlier, for example by HoloDoppler's optional spatial DC projection before SVD, move the boundary before that operation. Reject the live plan if an intervening window operator cannot preserve a coherent revision. Never independently sample the slider at both ends of a queue.

## Public model

Example of the dependency structure of a decomposed lens, with coordinates and wavelength already defined. See the [Python guide](../../python/README.md#live-scalar-parameters) for a complete native task example.

```python
z = hf.semi_constant("propagation_distance_m", initial=0.490, nonzero=True, units="m")
r2 = hnp.square(y) + hnp.square(x)
qin = hnp.exp(r2 * ((1j * pi) / (wavelength * z)))
field = hnp.fft.fft2(samples * qin)

# After compilation, from the controller
executable.set_parameter("propagation_distance_m", 0.510)
```

- Declare one or more named scalar tensors. The optical distance is a finite F32 value in metres. Use the existing scalar tensor convention. Its descriptor, placement and key are immutable for the compilation. Repeated references share one logical definition. Reject conflicting declarations.
- Store key, descriptor, units, initial value and constraints in the graph specification. Current values and revision counters belong to the executable. A fresh compile starts from its explicit settings. A rebuild initiated by the controller must pass the latest accepted values explicitly.
- `set_parameter` validates one value. `set_parameters` validates a mapping and publishes all edits together, preserving unspecified keys. Reject unknown keys, invalid types, non-finite values, singular distances and invalid derived ranges. Fresnel supports signed nonzero distance where the selected implementation permits it. The current Shack–Hartmann path requires positive distance. Check the intersection of all consumers' constraints.
- Distinguish an invalid request from a valid request requiring reconfiguration. A structural change returns `requires_recompile` with a reason before admission. Do not unexpectedly stop acquisition inside a setter.
- A request ID identifies a UI edit. A revision identifies an admitted snapshot. Compare normalized values. For A → B → A before admission, cancel pending B and keep A. Once B is admitted, returning to A creates a new revision even if the numeric value is familiar. Never change the contents of an admitted revision. Serialize publishing and admission against the same snapshot handoff so an edit racing with admission belongs wholly to one side of the boundary.
- Expose requested, admitted and presented values separately. Report rejection, supersession, deferral, cancellation and terminal failure. A successful setter means accepted for processing. The first valid preview carrying that revision acknowledges presentation. Headless runs use a named output or completion instead.
- No new global notification router. Existing events remain appropriate for commands such as starting a recording. Retain the old focus path only for graphs that do not opt in. Never send both an event and a parameter edit for the same graph.

### Tensor inputs for native tasks

Require explicit tensor ports for live numerical values. A task may take the derived tensor it actually needs instead of the original scalar. Keep shape, axes, precision and algorithm choices in settings. Existing fixed settings may lower to constant tensor sources for compatibility. Reject ambiguous graphs supplying two authoritative distances.

| Consumer | Tensor input and behavior |
| --- | --- |
| Native Fresnel and short-time Fresnel | Prefer an explicit phase tensor computed on change. Where the implementation owns a specialized lens layout, take a scalar `z` port and run a declared on-change preparation step that fills its persistent lens. The per-packet FFT reads the prepared buffer. Preserve global versus local origins, batch strides, complex layout and the selected output-phase convention. |
| Decomposed Fresnel | Trace `z → coefficient → Qin` and optional `Qout`. Keep coordinate arrays separate. Apply the lens and evaluate the FFT per packet. |
| CAO sensor and correction | Recompute the tiled sensor lens for every affected pass. Slopes, coefficient fitting, phase synthesis and correction remain per packet. The current [slope conversion](../../src/holotask/src/syncs/shack_hartmann_slopes.cu) cancels distance algebraically. Do not regenerate those scale factors just because the settings used to include `z`. |
| Zernike phase and defocus | Phase uses the two **sensor** pitches and the current coefficients. Preserve mandatory `dx` and `dy`. The [defocus estimator](../../src/holotask/src/syncs/zernike_defocus_z_prop.cc) reads the matching `z_curr` host tensor when processing the coefficient packet in `try_push`. Copy the value before releasing the input if logging is deferred. |
| Flatfield | Accept fixed-layout weight tensors or a transfer function computed on change. A native implementation may prepare its private tables from sigma tensor inputs. Keep the image operation per packet. |
| Display and writer | Carry the packet revision and actual derived pitch to consumers. Never read a newer UI value when labelling an older result. |

Python arithmetic executed during tracing cannot observe a future edit. Replace calls such as Python `math.remainder` and `copysign` on changing operands with traced operations or a small pure coefficient producer. Keep the existing host precision for phase reduction and cast at the current boundary. Retain static branching on output options. If no equivalent lowering exists, reject that live plan rather than freezing its initial value.

The [native Fresnel factory](../../src/holotask/src/syncs/fresnel_diffraction.cu) can omit the internal lens when an external load supplies the input phase. Its complex output phase kernel still uses that internal allocation. The [existing fusion path](../../src/python/fft_fusion.hh) skips this phase. For complex output with phase enabled, bind a compatible output tensor explicitly, use a scalar-prepared internal implementation, or reject the combination. Preserve the requested phase convention in every case.

### Flatfield is two separate computations

For one-FFT Fresnel, with array axes `(y, x)`, in metres,

```text
dy_out = λ · |z| / (Ny · dy_sensor)
dx_out = λ · |z| / (Nx · dx_sensor)
sigma_y = 0.187 · cutoff_period_m / dy_out
sigma_x = 0.187 · cutoff_period_m / dx_out
```

Use subaperture dimensions for the Shack–Hartmann image and full transformed dimensions for the final image. Do not substitute sensor pitch in either case. Raw and unpropagated images keep the input geometry. Signed distance still affects the phase.

For example, at 852 nm, 512 × 320 pixels, `dx = 8 µm`, `dy = 4 µm`, and 1 mm cutoff, moving from 490 to 510 mm changes full-image pitch from approximately `(326.16, 101.92)` to `(339.47, 106.08)` µm in `(y, x)` order. Both sigmas decrease. With five subapertures per axis, the builder uses integer extents of 102 × 64. The sensor pitch after propagation scales by `320/64` in y and `512/102` in x relative to the final image. Its sigmas scale inversely.

The [flatfield factory](../../src/holotask/src/syncs/flatfield.cu) can switch between spatial and FFT implementations as sigma changes. Live 2D filters reserve spatial weights and FFT resources up front. Each section selects the algorithm from its own geometry and the packet's distance. The spatial kernels read radii from device `SpatialFilterInfo`. The task refreshes the active filter on the same stream before replay. Degenerate 1D inputs retain their spatial capacity checks.

## Compiler design

Build on [task inference](../../src/holoflow/include/holoflow/core/tasks.hh), [section planning](../../src/holoflow/src/runtime/compiler.cc) and [execution resources](../../src/holoflow/include/holoflow/runtime/graph_exec_types.hh). Keep two separate facts for each value.

1. **Evaluation frequency** tells the scheduler when to run a producer.
2. **Parameter dependencies** identify which parameter values must agree for a result. A dynamic corrected image still depends on `z`. This information must survive the FIFO even though the image changes every iteration.

| Inputs of a pure operation | Frequency |
| --- | --- |
| All constant | Once |
| Constant and/or on-change, with at least one on-change | On change of any actual dependency |
| Any per-packet input | Per packet |

Treat a named parameter as an explicit source. Ordinary sources, side effects, sinks, stateful operations and async queues continue running at their normal frequency. A zero-input source is not pure by default. Require an audited purity and repeatability contract before moving work to on-change execution. The current early-evaluation permission is useful evidence but does not prove repeatability. Preserve ownership, read-only view and alias checks. Materialize a safe copy or reject an unsupported dependency.

### Plan construction

1. Preserve named references and their dependency sets through tracing. Keep these separate from ordinary literal constants even if their initial values match. Mark them before algebraic simplification and specialization. Never evaluate them through the compiler's constant-scalar readback.
2. Partition the dynamic dataflow using the existing async boundaries. A logical parameter reference is **not a synchronous edge between sections**. Instantiate a local read in each consuming section and clone pure on-change expressions where necessary. Reuse shared ancestors within that section. Reject cycles and implicit duplication of stateful producers. HoloDoppler's local `svd_Qin` and `svd_Qout` make this separation especially important.
3. Identify the first dynamic consumer for each group of related outputs. For the first implementation require one ordered admission point dominating all affected branches. Require a common upstream stamp before a split that later rejoins. Reject an ambiguous multi-source join. Independent pipelines may each have their own admission point, without a simultaneity guarantee.
4. Form `const_sync_topo`, a new `on_change_topo`, and `sync_topo` per affected section. Precompute dependency masks and reset actions. Emit update work in topological order, with invalidation based on the input versions actually used. Do not mark the entire downstream frame graph for recomputation.
5. Keep update outputs and required invariant ancestors live across iterations. Allocate fixed, read-only storage for every crossing into the frame path. Exclude it from transient reuse, writable aliases, queue loans and in-place overwrites. An intermediate used only within one update can use update-local scratch. Include these lifetimes in the memory plan before capture.
6. Permit fusion within an evaluation frequency. Preserve materialization across the on-change/per-packet boundary unless a lowering explicitly proves equivalent refresh behavior. A fused FFT load callback may read a persistent lens. A fused kernel that embeds the initial focus or evaluates the lens exponential on every frame is unsuitable.
7. Verify the plan again after lowering. Emit the frequency, dependency keys, admission site, queue policy, reset policy, memory cost and exact incompatibility reason in graph diagnostics. Graphs without semi-constants keep today's path.

### Proposed runtime interfaces

The following C++ sketch separates plan data from per-iteration state. Names are provisional.

```cpp
enum class Frequency { Once, OnChange, PerPacket };

struct ValuePlan {
    Frequency frequency;
    ParameterMask dependencies;
};

struct PacketStamp {
    SnapshotHandle snapshot;  // Empty upstream of the admission point
    PacketRange range;        // Identifies data, independent of slider edits
    bool valid;
};

struct SectionIteration {
    PacketStamp stamp;
    PreparationPhase phase;
    size_t next_action;
};
```

- Keep `ConstInferenceState` for compile-time facts. Store `ValuePlan` alongside inference. Only `Once` can participate in literal specialization. The section plan holds its ordered update actions, their masks and the persistent tensors they produce. The section runtime tracks the last versions submitted on its stream.
- Expose a scalar or derived lens through the same indexed `inputs` views in `SyncCtx` and `CudaGraphCtx`. For example, `Fresnel(field, lens)` reads port 1 on every replay. If an opaque `Fresnel(field, z)` owns the lens, register a separate preparation action dependent on port 1. Its frame body only reads the persistent result. Expose host tensors through `AsyncPushCtx.inputs` from the retained snapshot. No task subscribes to an edit.
- Add per-port packet metadata to `AsyncPopCtx` and `AsyncPushCtx`. Store the selected `SectionIteration` in the serial checkpoint or the individual prequeue slot. Extend the producer reservation API with a bind step between `reserve_push` and `enqueue_push`. A reservation owns its stamp until commit or cancellation. Never let a queued operation read the next iteration's context.

## Scheduler and queue contract

### Snapshot lifetime and admission

The controller maintains an immutable pending snapshot with the complete accepted values. A single admission worker assigns monotonically increasing 64-bit revisions. During a run, a snapshot contains the revision, scalar payload and per-key change versions. A cheap handle references a bounded pool. Do not allocate a new GPU lens per pending revision.

Before consuming input irreversibly, ensure the next operation has a snapshot slot if a change is pending. Select and pin the snapshot at the last safe boundary after the necessary inputs and output capacity are available, before any parameter-dependent work. Publish admission once. A failed reservation that did no work can retry without consuming a pending edit. A started iteration retains its selection through retries, pause and completion. A multi-item invocation binds all its items together.

Bound the pool using outstanding queue elements, prequeued slots, retained histories, active consumers, checkpoints and publisher slots. Count fan-out references. A smaller pool can coalesce new requests while continuing with the active revision. Never wait for a free revision while holding a loan needed to retire one. Retain the active snapshot to make progress. Reclaim a revision only after the final ticket, reader, host job and pending transfer release it. Include a run identity in externally visible acknowledgements so late completions cannot relabel a new run.

### Queue semantics

Extend the async push/pop contexts and reservation records with a sidecar for packet metadata. Keep it separate from tensor contents, pointer identities and shape inference. A queue whose operation can group or split packets owns the mapping. A section-wide counter alone cannot recover it.

| Operation | Required behavior |
| --- | --- |
| Ordinary push and pop | Write the snapshot next to the payload before publishing availability. A pop acquires the same committed metadata. A retry sees the same pair. |
| Reserved push | Output slots may be reserved before input metadata is available. Reserve capacity first, attach the chosen snapshot before enqueue and publish data and metadata together at ordered commit. Cancel an unsubmitted reservation without publishing either. |
| Reserved pop | Return the committed stamp with the actual slot or logical range. Hold it in the prequeue slot and its checkpoint until release. Cancellation restores the read position. Submitted work retires in FIFO order. |
| Fan-out and multiple readers | Copy the handle, preserve the input identity or range, and release independently. Storage reuse waits for every reader. |
| Rebatching | Store metadata per logical item or contiguous run. Never label a batch from its first item alone. A fixed-size consumer must receive one version. Align admission to complete groups, or use a supported split with existing tail semantics. Reject unprovable alignment before starting. Never wait for an impossible homogeneous batch. |
| Join | Check both revision and agreed packet correspondence. Untagged, distance-independent data can inherit the other input's revision at the declared boundary. Reject inconsistent stamps as a runtime invariant failure. Never silently pick the latest or wait forever on a mismatch. |
| State and sinks | Forward the revision of the data actually emitted. Buffering, asynchronous logging and delayed display must retain their own copy. |

In [BatchQueue](../../src/holotask/src/asyncs/batch_queue.cc) and the [dual reader](../../src/holotask/src/asyncs/dual_reader_batch_queue.cc), cover both ordinary and reservation APIs. Tagging only `try_push` or `try_pop` misses the prequeued path. A queue entirely upstream of the first dependency needs no tag. Slots already occupied downstream retain the old version and drain normally under backpressure.

### History, delay and warm-up

Define the behavior of each stateful consumer at compile time. Independent state such as the camera cursor or a distance-independent temporal FFT continues unchanged. Reset distance-dependent history on the owning stream at its first packet of a **new local revision**. A reset touches private state only. Explicitly classify every stateful consumer or refuse live updates.

- In the current Holovibes layout, both dual-reader inputs are independent of distance. The current packet drives the sensor average. The delayed field receives the correction. Bind once for that pair. Do not retag an upstream field that already depended on another distance.
- Reset the [causal sensor average](../../src/holotask/src/syncs/causal_sliding_average.cu) on a distance change. For a window of `W`, the first `W − 1` corrections are provisional. Advance the sensor state, mark those results invalid and suppress publication at the correction FIFO input. Suppress invalid defocus reports and history samples too. Only complete corrections reach final propagation, registration and export. Remove the matching downstream startup discard from this plan to avoid discarding twice. Keep the existing constraint that `W > 1` permits only a single CAO pass.
- The [output sliding average](../../src/holotask/src/asyncs/slide_avg.cu) combines history and queued storage. Never clear that whole ring on a revision change. For the first supported implementation separate producer-private rolling state from committed output slots. Reset the private sum, history and count, accumulate valid new inputs, and publish the first complete window. Account for extra storage and any copy. Preserve the existing averaging order and normalization.
- For the first implementation use **serial submission in sections with conditional publication**. Other sections may remain prequeued. The current sliding average decides ring advancement at `reserve_push`, before input stamps are known. A late skip could invalidate a younger ticket. Use a private write target or the current uncommitted slot, leave the public cursor unchanged on a skip, finish the input exactly once and retry the same output position next iteration. Permit section replay when that pointer sequence is covered. Otherwise select ordinary execution. A future reserved implementation must represent a no-publish ticket through ordered retirement without changing any younger binding.
- **A suppressed push still owes its completion barrier.** Invoke the producer's no-publish completion path even if no value becomes visible. The scheduler can omit its own synchronization when a producer supplies it. Preserve the barriers in sliding average and defocus even when skipping. Complete submitted reserved work through its normal event before releasing input loans. A suppressed result is neither `NotReady` nor EOF.
- Reset registration references and accumulated correlation on the first valid new image. Segment plotted histories by revision. Clock and latency probes must account for suppressed outputs and retain the correct frame range. Keep the last valid preview visible with its original label during warm-up.

**Example with `W = 3`.** The dual-reader delay is one. Packet 102 is the first sensor input under revision 8. Sensor windows ending at 102 and 103 are incomplete. At 104 the three sensor inputs are 102–104 and the delayed field is 103. Corrections at 104, 105 and 106 provide the first complete three-image average at 106, representing corrected fields 103–105. The update costs four warm-up steps in this configuration, even if lens regeneration is instantaneous. Record these exclusions explicitly. The precise counts depend on the enabled stages.

This changes startup behavior for registration with CAO and `W > 1`. Today's fixed graph runs registration before discarding provisional frames. The live plan starts the registration reference at the first valid correction, including on initial startup. Obtain the numerical reference by replaying the same distance-independent fields and delayed indices at fixed focus, gating provisional frames **before** registration and starting each dependent history empty. Measure any difference from the legacy fixed graph separately. If legacy startup must be preserved exactly, exclude this combination from the first rollout.

Continuous edits faster than warm-up can starve the preview. In interactive mode keep only the latest unadmitted request and, by default, allow an admitted revision to yield one valid primary output before activating the next. Use a designated output publication acknowledgment, independent of GUI paint. Workers continue processing the current revision while waiting. Disable the gate for graphs without a designated preview. End it on detach, stop, failure or EOF. Never require consumers on hidden diagnostic branches to acknowledge. Deterministic finite runs instead use scheduled packet boundaries or reject live edits.

## CUDA Graph execution

Use one stable device copy of each required parameter and derived tensor **per section** initially. Keep each section's update work and all readers on its ordered stream. A CPU revision counter says which work has been enqueued. It never proves GPU completion.

```text
CAO stream          replay 101 / r7 → upload 8 → refresh sensor lens → reset → replay 102 / r8
Propagation stream  replay 100 / r7 → replay 101 / r7 → upload 8 → refresh image lens → replay 102 / r8
                                                        ↑
                                           packet 102 available after producer commit
```

Even with two outstanding launches, the stream executes the old reader before the overwrite and the new reader after it. The two streams do not share the overwritten lens. The queue's existing publication rules still establish readiness of the corrected frame. Scheduling a later revision does not require waiting for the entire device.

### Execution sequence

```text
if starting a new iteration
    acquire capacity and inputs, inspect inherited stamps and check joins
    bind candidate pointers and resolve the replay variant or ordinary path
    if rollback and retry are needed, release tentative reservations and retry now
    admit a snapshot once at the boundary, or retain the inherited one downstream
    bind the stamp to this iteration and its reserved outputs
else resume the checkpoint at its saved operation with the saved stamp
if local dependency versions differ and this iteration has not prepared them
    stage changed scalars in storage owned through transfer completion
    enqueue uploads and dirty producers in dependency order
    enqueue required history resets, preserving held queue outputs
    mark this iteration prepared and record the versions enqueued on this stream
run the ordinary body or prepare and launch the captured body
enqueue output work and record the usual completion boundary
retire in order, committing results with metadata and releasing old loans
```

- **Capture.** Allocate and bind final pointers before inspection or capture. Recording a variant cannot consume an edit, advance history or mutate live task state. Prepare the initial revision before first use, including a real warm-up run if required. The on-change work can initially use ordinary stream launches outside capture.
- **Replay.** Put preparation in a common scheduler path covering ordinary execution, tuple-miss fallback, ordinary graph replay and prequeued replay. Run before the existing per-launch hooks. Keep values out of the pointer-variant key. A kernel reading a changing scalar must dereference a stable tensor address or consume prepared storage. A value passed by value at capture stays stale. Inspect cuFFT callback data and specialized FP16 implementations as well.
- **Prequeue.** Distinguish reserved, prepared, submitted and retired work. The current prequeued variant miss rolls back all tentative reservations and retires older submissions before retrying. Perform that lookup before consuming a pending edit, writing staged data or resetting history. A newer edit may supersede the pending one during this retry. After admission, a serial retry such as `try_push → NotReady` must resume in place. Keep pinned host staging alive until the transfer event or slot retirement. Do not reuse one host variable for two asynchronous copies. Output metadata travels with the slot even when a later revision has already been submitted.
- **Other streams and CPU readers.** A stable address alone is insufficient. Prefer local recomputation. If a reader escapes to another stream, wait for update readiness before reading and for **every** prior reader's completion before overwriting. A host observer must use its copied snapshot or a synchronized result. Reject an untracked retained pointer.
- **Variants.** A value-only edit must not cause recapture. Resetting queue phase or changing validity can change reachable pointer tuples. Preserve the existing pointer schedule where possible. If the planned set is insufficient, select the supported ordinary fallback before launching and report the reason. Never launch a stale variant. A change outside the prepared layouts, workspaces, plans and algorithm combinations requires explicit reconfiguration.
- **Errors.** Validate all predictable constraints before publishing. If submission fails after a partial refresh, invalidate the local prepared state, fail the run through existing error handling, retire or cancel loans safely, and do not publish the affected packet. There is no promise of transactional rollback of previously completed GPU work.

### Pause, stop, recording and EOF

| Situation | Policy |
| --- | --- |
| Pause during acquisition, preparation or a partial frame | Checkpoint the selected snapshot, preparation phase and next operation alongside the existing port progress. Finish or safely retain already submitted work. Do not repeat a reset, advance a cursor twice or switch a half-complete packet on resume. |
| Edit while paused | Retain only the newest pending edit. Resume held work on its old snapshot. Bind the new revision at the next eligible boundary. |
| Stop, cancellation or failure | Stop admission. Follow the scheduler's existing cleanup ordering. Wait for in-flight readers before releasing pinned storage, event handles, prepared buffers and capture resources. Cancel outstanding requests explicitly. |
| EOF during warm-up | Respect the existing tail policy. Never emit a mixed or invented complete window. Report an admitted revision that produced no valid result. |
| Recording | For the first release, keep the current conservative deferral during acquisition and outstanding writes. A processed `.holo` file has one pitch in its footer. Freeze its revision for the recording, including the queued start. Start on a known valid revision and reject older buffered packets for that file before counting them. Supply the actual pitch when opening the writer. If a writer only accepts compile-time metadata, reconfigure it safely before opening. Never patch metadata mid-file. |
| Subsequent recording | When an edit is pending, wait for outstanding writers to close and the new valid revision to reach the recording branch. Keep overlapping unchanged recordings possible. Do not count acquisition completion as file closure. |

Serialize the recording-start decision with admission. For each file, take an immutable copy of the full configuration for its selected revision. The [settings serializer](../../src/holovibes/src/settings_loader.cc) includes propagation distance even for raw camera data. Extend the path-only raw start command to carry session metadata through to the [camera recorder](../../src/holocam/src/record/recorder.cc). Raw data keeps sensor pitches. Reconstructed data uses that revision's output pitches. Neither writer may reuse the initial compiled distance or consult the current UI on close. If per-session metadata cannot be supplied, disable live focus for that configuration until a safe rebuild.

## Alternatives and scope

| Option | Assessment |
| --- | --- |
| Notify every native task | Requires knowledge of graph internals and fails after decomposition or fusion. Keep notifications for commands. |
| Shared mutable scalar checked by each section | Cheap to implement but creates mixed-distance results with queues. Stream synchronization by itself cannot fix the logical mismatch. |
| Drain the affected region at every edit | Simpler for a linear stateless chain. Requires admission control, partial-window handling and a proof that every branch can drain under backpressure. Adds bubbles and can force camera input stalls. |
| Carry a small snapshot and materialize per section | Recommended. Allows overlap, avoids shared lens lifetime management and handles different queue latencies. Requires metadata and explicit state policies. |
| Retain GPU buffers for multiple revisions | Useful only if duplicated computation is costly. Requires bounded storage, reader tracking and pointer indirection or more capture variants. |
| Partial recompilation | Complementary fallback for topology, incompatible shapes or algorithm changes. Existing [recompilation](../mkdocs/docs/holoflow/runtime-internals/graph-compilation.md#recompilation-semantics) transfers ownership of resources and requires releasing the scheduler. A live section replacement protocol would be separate work. |

The initial scope excludes changing tensor dimensions, arbitrary Python control flow, mutable external buffers, unrelated graph surgery, multi-device shared parameter storage and changes to recording formats. Fixed graphs keep their current behavior. A plan must report unsupported cases up front. It must not advertise live updates and silently freeze the parameter.

## Delivery and validation

### Multiple parameters and fusion

The follow-up Release build passed. The `test-Release` preset passed 162 of 162 entries in 143.18 seconds, with the same three optional subtests skipped as in the initial run. The performance label is excluded. Four build invocations took about 444 seconds combined, including the library build used for the dispatch experiment. Focused runs covered six C++ cases and seven Python cases. The full suite also checked rejection of unsupported parameter-only transforms in finite streams.

Independent reviewers checked the scheduler and the fusion and binding changes. The fixes cover startup interleaving, queue revisions after the last parameter use, hidden revisions during warm-up, half-precision conversion, FFT shifts and NumPy scalar settings. A new test verifies that cooperative fusion combines frame operations while leaving the prepared multiplier outside the fused region. The subsequent [flatfield variant implementation](flatfield-graph-variants.md#validation) covers both algorithm thresholds, capture limits and rolling preview latency.

### First implementation results

The Release build succeeded. The `test-Release` preset passed 162 of 162 CTest entries in 139.61 seconds. This preset excludes performance tests. Three checks inside passing entries skipped because they require an opt-in F16 throughput study, a recording path or installed Python package assets.

- Runtime tests verified pure fan-out, initial preparation, queue backlog, pause and CUDA Graph fallback. The Python tests compared captured and ordinary execution and checked native optics against a fixed-distance reference.
- GPU tests compared updated full-frame and subaperture lenses and both spatial and FFT flatfield filters with fresh references. The Holovibes preview test exercised CAO and both flatfield stages at 100 → 200 → 100 mm. It checked the image bytes on return to 100 mm and against a separate run at 200 mm.
- Independent runtime and optics reviewers cleared the fixes on re-review. Preview tests substitute display and history sinks. Live camera continuity, the Qt pause and rejection callbacks, actual paint latency and throughput remain unverified.

### Delivery plan

The following plan includes targets beyond the first implementation. The changes span the compiler, scheduler, task interfaces, Python and Holovibes. Performance evaluation is a separate step after correctness validation.

| Stage | Change boundary | Required evidence before proceeding |
| --- | --- | --- |
| 1. Single section | Graph specification, compiler frequency and storage plan, scalar binding, scheduler preparation, C++ and Python interfaces | A decomposed single-section Fresnel graph and native lens consumer change distance without a restart. Static graphs are unaffected. |
| 2. Queued sections | Async metadata, checkpoints, reservation tickets and admission | Two sections with a forced backlog, pause and fallback pass sequence and generation checks. No GUI rollout yet. |
| 3. Optical pipeline | CAO, sensor and final flatfield, state resets, averaging, probes, UI and writer boundaries | Fresh-run equivalence, valid previews and preserved recordings on all supported paths. Enable live focus only for verified plans. |
| 4. Integration | Existing Release workflow and controlled comparisons | Independent review, end-to-end gate and measured responsiveness. Retain the old path behind explicit capability selection until then. |

### Discriminating tests

1. **Compiler.** Use two parameters with separate and shared descendants. Changing only one recomputes exactly the reachable pure nodes once per used local revision. Invariant grids run once. Check identical initial scalar values, fan-out, views, invalid shapes, ownership and fusion on/off. Confirm that generated code does not embed the focus value.
2. **Ordering.** Use uniquely numbered frames and a synthetic two-stage transform whose output identifies the distance used by **both** stages. Force the 100–103 example, asymmetric delays, full rings, wraparound, multiple readers, split batches, coalescing, a change back to an old value and cancellation after reservation. Assert order, exact counts, no leaked tickets and no mismatched revisions.
3. **CUDA.** Repeat with capture off/on, prequeue depth one and greater than one, a delayed stream and changed input on every replay. Force a pointer miss on the first edited slot with older work outstanding. Submit another edit during retry and verify one admission and one reset per affected history. Count section and task-local captures and replays separately. Check stable addresses, variant counts and actual selected backend. Delay a copy to catch pinned staging reuse. Exercise pause at each checkpoint stage and compare with uninterrupted execution.
4. **Optics.** Compare against independent analytic impulse/chirp references and fresh fixed-distance executions at 490 → 510 → 490 mm. Use rectangular arrays, unequal pitches, supported signed distances, native and decomposed paths, multi-pass CAO with accumulation one, the two distinct flatfields and supported FP16 paths. Compare complex output with output phase enabled, coefficients, corrected fields, sigma, exported pitch and defocus. Preserve existing tolerances. Test flatfield implementation thresholds just below and above the boundary.
5. **History and lifecycle.** Test single-pass CAO with accumulation three, invalid startup frames, no mixed averages, reset registration, hidden outputs, a burst longer than the warm-up interval and EOF one item short. Compare against the gated reference. Delay a GPU reader and immediately reuse a tiny ring after a suppressed output. Verify the input stays intact. Test paused edits and overlapping writes. Request B while recording A flushes, then inspect both footers for distance and both pitch axes on raw and processed paths. Confirm no implicit camera reopen or playback rewind.
6. **Prior evidence.** [Fresnel replay tests](../../test/holotask/fresnel_diffraction_test.cu), [prequeue tests](../../test/holotask/prequeue_test.cu), [graph construction tests](../../test/holovibes/graph_builder_timing_test.cc) and [Zernike tests](../../test/holotask/zernike_phase_test.cu) are starting points. They do not prove live cross-section coherence.

### Cost and observability

Record request, admission, first submission by section, first valid result and presentation timestamps. Report p50/p95 update latency, queue depth, warm-up exclusions, coalesced requests, steady throughput, memory delta, recaptures, unexpected ordinary fallbacks and source drops. Compare the same input, settings, backend, queue sizes and warmed caches against the current rebuild path and fixed-focus baseline. Separate time queued from refresh work. Do not use host launch duration as GPU execution time.

Budget each implementation stage for one batched incremental build and one focused pass. Diagnose a failure before expanding. At integration run one matching Release build and serialized Release suite. Use the repository Windows wrapper for every build and test. Measure performance separately after correctness passes. A design-only pass uses static checks and no GPU time.

### Pre-implementation design review

The independent review identified five risks. The revised design preserves completion barriers on suppressed pushes, resolves replay fallback before admission, specifies a gated registration reference, freezes raw and processed recording metadata per session and requires a valid complex output phase binding. Focused re-review found no remaining design blockers.

Static checks covered local links, heading anchors, Markdown structure and the two pitch calculations. No builds, runtime tests or GPU work were performed for this proposal. Queue progress under real backpressure, live camera continuity, capture reuse and the cost of serial submission during conditional publication remain to be demonstrated.

### Rollback and design decisions

Keep capability selection at compilation. Disabling the live plan returns to the existing settings route on the next safe start. Do not revert a partially submitted update by overwriting buffers in flight.

The accepted design uses the following principles.

- Carry small immutable snapshots through queues, with one admission point per affected pipeline and local materialization on section streams.
- Use tensor ports for native tasks and explicit traced dependencies for decomposition. Keep compatible fixed-value graphs via constant lowering.
- Preserve FIFO results, suppress incomplete history and coalesce interactive edits to protect preview progress. Defer changes that would alter an active recording.
- Limit the first implementation to scalar values and fixed layouts. Return a clear reconfiguration requirement for unsupported plans.
