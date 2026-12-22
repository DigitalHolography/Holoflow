# Semi-constant parameters

A **semi-constant parameter** is a named scalar tensor whose value can change between packets.
Use one when a computation keeps the same structure but a numerical input changes occasionally.
For example, the propagation distance `z` determines a Fresnel lens, the Shack–Hartmann sensor
images used for computational adaptive optics (CAO), and the flatfield filters.

**Every section processing the same packet must use the same distance.** This guarantee matters
when the sensor is already processing a new focus setting while the final image queue still
contains work from the previous one.

## What runs when?

| Computation | Example | When it runs |
| --- | --- | --- |
| Constant | A coordinate grid with fixed shape and pitch | Once for a compatible compiled configuration |
| Semi-constant | A Fresnel lens derived from the grid and `z` | On first use in a section and when a parameter it reads changes |
| Per packet | Multiplying each incoming field by the prepared lens | For every packet |

During [graph compilation](graph-compilation.md), Holoflow tracks which keys each operation
reads. A pure synchronous operation on constants and semi-constants can run on change if it
declares `supports_on_change` and satisfies the storage rules. The derived result can be a
whole image. Only the editable source is restricted to a scalar.

A monolithic task can declare a tensor input in `requires_semi_constant_inputs` and refresh
its internal buffers in `prepare_parameters()`. A decomposed pipeline can express the same
calculation as separate tensor operations. Both approaches keep the dependency visible to the
compiler as the pipeline evolves.

## Follow an edit through a queue

The scheduler **admits** a packet when it first enters the parameter-dependent computation.
At this point it binds an immutable snapshot of all parameter values and a revision number.
The queue carries that snapshot with the packet. Each section prepares its own buffers on its
own stream, so sections can safely work on different revisions at the same time.

Consider a geometry where the sensor flatfield switches from FFT to spatial filtering between
433 and 434 mm. The full-frame filter still uses FFT at both distances.

| Step | Sensor section | Final image section |
| --- | --- | --- |
| 1 | Admits A at 433 mm and uses FFT | Finishes an earlier packet |
| 2 | The UI publishes 434 mm after A enters the queue | Takes A and uses 433 mm |
| 3 | Admits B at 434 mm and uses the spatial filter | Finishes A with the 433 mm FFT filter |
| 4 | Continues at 434 mm | Takes B and refreshes the FFT response for 434 mm |

`set_parameter(key, value)` returns when the scheduler accepts the request. Multiple edits
before the next eligible admission can collapse into one update. Use `set_parameters({...})`
when several keys must change together. Validation rejects the entire batch if any edit is
invalid. Separate calls can affect different packets.

## Current limits

### Values and updates

| Requirement | Current behavior |
| --- | --- |
| Multiple named parameters | Supported. References to one key must agree on dtype, initial value, and units. Host and device references can share a key. |
| Editable values | One scalar per key. Supported types are `U8`, `U16`, `U32`, `F16`, `F32`, `CF16`, and `CF32`. An editable mask or coefficient array needs a different mechanism. |
| Native task validation | The `validate_parameter` hook accepts one directly connected F32 source. It cannot validate a derived tensor or a constraint involving several keys. Native propagation distance uses a host F32 tensor of shape `[1]` in metres. |
| Finite runs | Set values before starting. A running or paused finite graph rejects updates. Looping graphs accept live edits. |
| Structural changes | Changing shapes, dtypes, connections, or operations outside the prepared modes requires recompilation. |
| Update tracking | The scheduler supports one optional acknowledgement point. There is no general per-request API for tracking admission, completion, and presentation. |

### Queues and history

All parameter-dependent paths must share **one ordered admission point**. Branches may fan
out after admission. A downstream section can receive a snapshot from only one incoming
parameter-carrying queue. The compiler rejects independent admission points, ambiguous joins,
and cycles in the parameter path.

The supported queue is a [BatchQueue](../../holovibes/tasks/asyncs/batch_queue.md) that
preserves packet boundaries. Its output size and stride must both equal the input batch size.
Rebatching or overlapping windows can combine different revisions. Stateful tasks downstream
of a parameter need explicit handling for history resets.

!!! example "Placing a temporal window in HoloDoppler"
    Suppose the pipeline applies Fresnel propagation, collects 32 propagated frames, then
    computes a temporal FFT and Doppler moments. A focus edit after frame 16 would leave two
    distances in one window. Holoflow cannot choose whether to finish, discard, or split
    that window on the application's behalf. If the mathematics permits, place the window
    before the first focus-dependent operation. Otherwise the window needs explicit handling
    for revisions before this path can support live edits.

### Compilation and fusion

Each consuming section gets its own copy of a shared semi-constant expression and its storage.
This isolation can duplicate preparation work and GPU memory. Tasks that take ownership of
buffers or write through in-place aliases cannot serve as on-change producers. Finite graphs
also reject unsupported parameter-only transforms whose outputs feed later tasks.

Per-packet fusion can consume prepared tensors if it preserves on-change computations and
explicit parameter inputs. Algebraic simplification is currently disabled for the entire
graph when it contains a semi-constant.

### CUDA graph capacity

The [section CUDA graph cache](section-cuda-graphs.md) groups executables by buffer addresses.
After preparing a packet's parameters, the scheduler selects an executable from that group
using the tasks' algorithm modes. **A new distance does not create a new cache entry.**

The executable count is the number of reachable address tuples multiplied by the product of
the mode counts in that section. With 225 tuples, one live 2D flatfield needs 450 executables.
Four independent two-mode tasks need 3,600. Five need 7,200, exceeding the default limit of
4,096 per section. Tasks in separate sections have separate budgets.

When the count exceeds the limit, the whole section uses ordinary execution. A live 2D
flatfield can still switch algorithms. Preparing both workspaces and the eligible executables
up front costs memory and startup time. A one-dimensional flatfield remains spatial and
rejects edits beyond its reserved kernel capacity.

## Holovibes preview

Live focus is available in processed Fresnel preview, including native and decomposed
propagation, CAO, registration, and both flatfields. Configuring recording, spatial contrast,
local PCA, or 3D cuts keeps Fresnel focus changes on the graph update path. Angular spectrum
uses the existing event path where supported.

Old packets retain their queue position. After a focus change, preview averaging suppresses
the first `W − 1` incomplete outputs for an accumulation window of size `W`. A focus-dependent
CAO fit adds a second warm-up of the same length. At `W = 32`, the first complete result
therefore needs **63 input packets** at the new distance. A graph rebuild is unnecessary,
but this delay remains visible.

With rolling accumulation, the display section acknowledges a revision when it receives
the first complete preview. Until then, newer requests can coalesce. The latency probe
accounts for skipped windows at that boundary, keeping older queued images paired with
their original timestamps. The acknowledgement measures delivery to the display section.
Qt may paint the image later.
