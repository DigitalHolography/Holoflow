---
name: holoflow-code-review
description: Independently review a Holoflow diff, proposed refactor or performance conclusion. Identify concrete regressions, missing evidence and the smallest discriminating checks.
---

# Independent review

## Receive a clean brief

The lead supplies the human objective, constraints, base revision, patch or
study inputs and permitted evidence. Start a fresh context without the
author's diagnosis or proposed verdict. If context is shared, disclose that
limitation. In a blind skill replay follow the packet restrictions instead
of exploring the checkout.

Review read-only. Request a missing check from the execution owner. Do not
patch the change or repeat the author's build, test or benchmark runs.

## Derive failure cases first

1. Identify observable outputs and invariants from the caller, existing
   tests and prior behavior. Check the actual diff including staged, unstaged
   and new task files. Keep unrelated user changes outside the review.
2. Trace one normal path and the most plausible failing path. For example,
   trace a changed tensor descriptor through graph compilation, execution
   and download. For Qt and asynchronous code check object ownership,
   cancellation, thread affinity and shutdown with work outstanding.
3. For CUDA use `$cuda-correctness`. Check whether a cached plan or captured
   graph still observes the intended buffers after input replacement.
4. Inspect the validation evidence after forming an initial assessment.
   Verify the tested revision, build flags, selected backend, actual case
   count and oracle. Look for silent fallbacks, narrowed shape coverage,
   relaxed tolerances and assertions that compare equivalent code paths.
5. For performance claims use `$cuda-benchmarking`. Recompute the comparison
   against the strongest applicable baseline. Challenge extrapolation from
   a single device, shape or cache condition.

## Report to the lead

Lead with findings ordered by user impact. For each, cite a file and line
or evidence row, trigger, observed or predicted consequence, and a minimal
way to verify it. Distinguish reproduced failures from reasoned risks.
Identify blockers separately from optional simplifications. Avoid speculative
findings unsupported by the code or workload.

If no actionable defect is found, state coverage and remaining uncertainty.
For a follow-up review inspect the corrected path and its callers against the
original trigger. The human decides whether to merge.
