# CUDA Graph selection for live flatfield

**Implemented** · This extends [semi-constant tensors](semi-constant-nodes.md#current-scope) with bounded algorithm selection per section.

## Decision

Prepare both spatial and FFT implementations of a live 2D flatfield. Capture one executable per reachable **buffer address tuple and algorithm combination** in each eligible section. Choose on the host from the packet's immutable snapshot. The value of `z`, its revision and the slider position never appear in the cache key.

Success means that moving back and forth over the threshold during compatible preview causes zero scheduler restarts, compiler invocations, plan creation or recaptures after startup. Every delivered packet must agree with the corresponding fresh fixed-distance run. Both serial submission and two outstanding reservations must preserve FIFO order.

## Algorithm threshold

Previously, [flatfield validation](../../src/holotask/src/syncs/flatfield.cu) rejected a change of algorithm with `std::out_of_range`. [Manager](../../src/holovibes/src/pipeline/manager.cc) handled that exception by updating the entire pipeline. Both algorithms are now available throughout the lifetime of a live 2D task.

The spatial filter uses clamped boundaries and a finite Gaussian kernel. The FFT filter uses an analytic frequency response. Pinning one algorithm at every distance would change results. Each filter uses its own extent and computes the same kernel sizes as its fixed-distance factory.

For the saved 512 × 320 sensor, 20 µm pitches, 851 nm wavelength and 1.87 mm physical sigma, a 5 × 5 Shack–Hartmann grid has 102 × 64 windows. On the wider axis, `sigma_px = sigma_m × 102 × dx / (lambda × abs(z))`. The current filter selects FFT for a maximum kernel length of at least 65 when both dimensions exceed one. Kernel length is `2 × ceil(3 × sigma_px) + 1`.

| Distance | Sensor filter | Full-frame filter |
| --- | --- | --- |
| 433 mm | 65 taps, FFT | FFT |
| 434 mm | 63 taps, spatial | FFT |
| 435 mm | Spatial, reuses the 434 mm executable for the same addresses | FFT |
| 433 mm again | FFT, same executable for the same addresses | FFT |

For one live 2D filter and one fixed set of addresses, an entire slider sweep uses at most two executables. With four rotating address tuples, the section prepares at most eight. Changing kernel radius within the spatial range updates the device filter descriptor and weights. It never adds an executable.

A separate source of visible delay remains. With accumulation 32, CAO discards 31 provisional corrections, then output averaging discards 31 provisional previews. The first complete result takes 63 input packets. The existing display acknowledgement coalesces edits until a full window is ready. This design keeps the scientific warm-up policy.

## Task contract

The [task interface](../../src/holoflow/include/holoflow/core/tasks.hh) exposes the mode domain during capture and the selected mode during replay.

| API | Contract |
| --- | --- |
| `ISyncTask::cuda_graph_mode_count() const noexcept` | Immutable, positive, default 1. Only a task whose capture topology changes opts in. |
| `CudaGraphCtx::mode` | Zero-based **local** mode to record. Capture must leave live task state unchanged. |
| `ISyncTask::cuda_graph_mode() const noexcept` | Zero-based mode selected by the most recent ordered preparation. Default 0. No GPU read, allocation or global setting lookup. |

Flatfield maps 0 to spatial and 1 to FFT for live 2D inputs. Single-mode tasks record their normal algorithm at index 0. Degenerate 1D inputs keep their existing capacity checks. Fresnel, Zernike and ordinary arithmetic stay single-mode when an edit only changes buffer contents.

The live task owns both workspaces, the weight buffers and the cuFFT plans for its lifetime. Reserve the complete spatial tap capacity. Use a valid small initial spatial filter when the initial algorithm is FFT. Never allocate a spatial kernel proportional to an arbitrarily large FFT sigma. Recording uses the requested mode explicitly and skips task-local capture. Ordinary live 2D execution must call the direct enqueue path with the prepared mode. Bypass the current task-local spatial capture and 128-entry FFT cache, including on disabled graphs, an over-budget section and pointer misses. Those helpers capture on first use and can recapture after eviction. The same geometry function drives validation, selection and weight updates.

## Scheduler selection

Both [reserved and serial execution](../../src/holoflow/src/runtime/graph_exec.cc) resolve an address group before preparing parameters and select an executable within that group after preparation.

1. Acquire inputs and reserve outputs. Resolve the pointer tuple to a complete group of executables. On an unexpected address in the reserved path, roll back and retire older slots before retrying under the existing fallback policy. No new revision has been admitted yet.
2. At the single admission point, bind the latest eligible snapshot. Downstream sections use the snapshot from their queue ticket. A racing edit can only affect a later admission.
3. On a new local revision, prepare affected tasks in dependency order. Flatfield computes its own mode and enqueues coefficient uploads to stable buffers on that section's stream. Record the combined mode index once per section revision. Reuse it for unchanged packets.
4. Save the selected index with the checkpoint or in-flight slot. Launch exactly one executable on the same stream. A paused or retried slot retains its original choice. The ordinary path calls the same prepared task directly.
5. Commit the queue ticket with its original snapshot and retain the existing completion barriers. Retire in FIFO order. Each section owns its own mode state, so two sections may simultaneously process different revisions.

```text
group = cache.lookup_addresses(bound_storages)       # handle address misses first
snapshot = input_ticket.snapshot or admit_once()     # one choice per packet
prepare_if_changed(section, snapshot)               # stream-ordered
slot.mode = section.prepared_mode
launch(group[slot.mode], section.stream)
```

For example, packet A at 433 mm selects sensor FFT while B at 434 mm selects sensor spatial. The final section can still be processing A when the sensor launches B. When B reaches the final section it uses B's snapshot and still selects full-frame FFT. No section reads the controller's latest requested value during replay. Stable buffers can be rewritten for the next packet because the previous graph and next upload are ordered on the same stream.

## Cache and limits

Keep address planning and reachability pruning in [section_cuda_graph.cc](../../src/holoflow/src/runtime/section_cuda_graph.cc). Group executables by address tuple. Within a group, encode mode digits in section topological order using `index = index × count + local_mode`, starting from zero. Use the same ordered list to decode capture requests. Check every digit and reject an out-of-range value before launch. A single-mode section retains its current lookup cost.

The per-section bound is `reachable_address_tuples × product(mode_counts)`. Check multiplication by division before allocating or recording. With 225 address tuples in the saved non-CAO flatfield section, two modes would yield 450 executables under the recorded 4,096 limit. The actual CAO section needs its own count. Two filters in different sections scale independently. Multiple selectors in one section conservatively use the full product.

- If the bound exceeds the configured limit, or graph recording fails, mark that section for ordinary execution at startup. Both algorithms remain usable. No partial group can be published. If a required workspace or plan cannot be created, fail initialization with a clear error.
- Keep existing pointer-miss diagnostics separate from invalid mode errors. An invalid mode is a task contract violation. Never silently substitute another mode.
- Reuse an executable group only if its addresses, ordered mode domains, task execution identities and resources are still valid. Recreate task references for each compilation. Invalidate the whole group on a topology change. Both exact cache hits and partial transfers must compare the ordered task and mode domains. Equal products alone are insufficient. Recreate flatfield whenever either the previous or new task is live, including a live FFT to fixed FFT transition with identical sigma and dimensions. Destroy executable handles before the buffers and plans they reference.
- Report address count, modes per address, total variants, creation and reuse counts, fallback reason and per-mode launches. Avoid per-frame logging. A focus-only edit should change launch counts without changing compilation generation.

## Comparison

An isolated Release experiment on the local RTX 5090, CUDA 13.5, driver 621.47 used the existing spatial and FFT tasks on 25 × 64 × 102 FP32 inputs. Both implementations matched uncaptured results exactly across 979,200 values per path on six changing inputs, checked twice. CUDA IF-ELSE successfully captured both bodies, including the cuFFT callback. One kernel read the device selector and a pinned byte upload changed it when needed.

| Resident replay, median µs (range) | Two cached executables | One conditional graph |
| --- | --- | --- |
| Spatial | 12.43 (11.65–13.48) | 81.31 (76.04–85.06) |
| FFT | 19.02 (17.45–20.08) | 90.32 (85.47–92.92) |
| Alternating each launch | 13.42 (13.34–13.55) | 86.53 (82.23–89.20) |

Seven paired rounds per case alternated execution order. Each timed 256 launches after 32 warm-ups with CUDA events. Cached variants won all 21 pairs. Warm capture and instantiation took a median 54.9 µs for both cached executables together and 65.8 µs for the conditional graph. The shared factory setup took 182.5 ms in one cold observation. The graph memory difference was below the resolution of the free-memory measurement.

The screen reused the same addresses and excluded coefficient refresh, rotating buffers, the rest of the section, acquisition and GUI. It supports the dispatch choice on this machine. It cannot predict end-to-end slider latency or the memory cost at hundreds of address variants. The local harness and samples live in ignored `build/focus-compare/`, run `20261222-175354-local`.

## Independent design review

The reviewer confirmed the two-stage selection order. The review identified three required safeguards now included here. Direct ordinary execution avoids task-local capture on fallback. Switching from a live to a fixed task invalidates its mode domain even at identical sigma. Separate tests check Manager rebuild counts, scheduler mode counters and fixed numerical references.

## Preview latency

The latency probe already knows the initial window length. After a focus edit, a rolling average with window size `W` suppresses `W − 1` outputs. A focus-dependent CAO fit adds a second such gap. The [warm-up observer](../../src/holovibes/src/pipeline/preview_latency.hh) advances the input timestamp cursor just before the first completed preview of a new revision. Old frames in the display queue keep their original timestamps. Edits coalesced before admission have no effect on the cursor. Pausing preserves its position and excludes windows spanning the pause.

## Validation

- [Section cache tests](../../test/holoflow/unit/runtime/section_cuda_graph_test.cu) cover rotating addresses, mixed mode counts, limits, failure during capture and invalidation when the ordered mode domains change.
- [Queued execution tests](../../test/holotask/prequeue_test.cu) encode the chosen mode in the result and check FIFO delivery across backlog, pause and pointer misses.
- [Flatfield tests](../../test/holotask/flatfield_test.cu) compare captured and ordinary execution with fresh fixed tasks around the 65 → 63 → 65 tap transition. Switching back to a fixed task invalidates both executables.
- [Holovibes tests](../../test/holovibes/graph_builder_timing_test.cc) sweep 100 → 200 → 500 → 200 → 100 mm on a 48 × 48 fixture with unequal pitches. The sensor threshold is near 135 mm and the final one near 405 mm. Both sections must launch both modes. The tests compare the returned image bytes with earlier previews and fresh runs, and use distinct synthetic timestamps to check the warm-up correction.
- The offscreen Qt test counts Manager updates and starts with CAO off and on, including a change during pause. It checks delivered focus values and live latency samples. Separate runs with `HOLOFLOW_MAX_SECTION_CUDA_GRAPHS` set to zero and one exercise ordinary fallback.

Both workspaces and the eligible executables are created up front. The full pipeline's startup cost and peak memory, live camera continuity and on-screen paint latency remain unmeasured. Structural changes and preview configurations outside the live path still use the existing reconfiguration route.
