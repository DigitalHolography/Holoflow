---
name: cuda-correctness
description: Check Holoflow CUDA tasks, tensor operations, graph updates and fused kernels for numerical equivalence, memory safety, ordering and repeatable replay.
---

# Verify CUDA behavior

Select checks for the changed path. State the expected contract and the
first observation that would disprove it before choosing GPU execution.

## Trace the data

- Follow input and output descriptors through the caller, lowering and
  launch. Check dtype, element versus byte strides, axes, keepdims, complex
  layout, batch size, offsets and supported aliasing. Include all exported
  values when a fused intermediate has another consumer.
- Derive the last valid address and participating threads. Check index
  width, alignment of vector loads at each plane offset, tail predicates,
  warp masks, shared memory initialization and barrier participation.
  Test a boundary that actually changes the selected path.
- Follow ownership across uploads, events, streams, graph capture, replay
  and downloads. Check allocation lifetime through asynchronous completion,
  stale bindings after updates, scratch reset and safe teardown. A successful
  first launch cannot establish replay correctness.

## Choose the reference

Use the existing task oracle when available, for example the
[Holonp Python reference](../../../test/holonp/python/oracle.py). For fusion,
compare the independent mathematical reference and the original graph.
Confirm which implementation the compiler selected and whether any fallback
changes what is being tested.

Require nonempty results of the expected shape and dtype for nonempty
workloads. Keep the existing absolute and relative tolerances. Preserve
exact behavior where required. For reductions check accumulation precision,
initialization, exceptional values and order sensitivity when relevant.
The [absolute reduction study](../../../bench/fusion/ABS_REDUCTION_PROFILE.md)
documents different all-NaN results across otherwise similar schedules.
Resolve ambiguous semantics with the lead before declaring equivalence.

## Spend the smallest useful execution budget

Use `$holoflow-development` for target selection. Prefer an existing focused
oracle over a full suite. For changed replay paths vary the input between
replays so stale data is visible. Compare an updated object to fresh
execution when state reuse matters. Check odd and aligned sizes when they
dispatch differently. Preserve the runner's synchronization and error checks.

Report the exact path, inputs, reference, error or mismatch, tolerance,
replay coverage and remaining gaps. On failure retain the smallest failing
case and localize the first divergence. Stop performance evaluation until
the compared paths satisfy the same contract.
