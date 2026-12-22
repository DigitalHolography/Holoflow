---
name: cuda-benchmarking
description: Audit archived Holoflow GPU measurements or run bounded CUDA performance comparisons using existing fusion, PCA and Fresnel harnesses. Check equivalence, provenance and variability.
---

# Measure an explicit comparison

## Inspect before running

State the decision, metric, input distribution, candidate, strongest
applicable baseline and budget. Distinguish kernel duration, resident graph
replay time and end-to-end throughput. Include compilation, transfers or
queueing only as required by that metric. Record setup time separately.

Start with the study README and existing artifacts. For fusion experiments inspect
`manifest.json` and the matching `cells/*.jsonl` under
`%LOCALAPPDATA%/Holoflow/studies/v2/runs/<run-id>` on Windows. Use the
original run ID. Avoid regenerating reports just to inspect data.

- Check revision, dirty paths, source and binary hashes, GPU, CUDA versions
  and run conditions. A dirty run can answer a historical question. State
  its limits for reproduction against the current tree.
- Match full shape, layout, dtype, graph, mode and work performed within a
  run. Check validation status, errors, CI overlap and actual lowering
  evidence. Verify any claimed cooperative selection. Exclude inequivalent
  semantics from rankings.
- Compare the original decomposition, automatic compiler and applicable
  local candidate. Keep same-buffer, rotating and evicted observations
  separate. Do not select the best cache condition after seeing the results.

## Escalate only if the decision needs fresh evidence

As execution owner, coordinate exclusive access with the lead. Check
`$cuda-correctness` first. Preserve existing locks, warm-up, sampling order
and CI guards. If busy, defer. Bound waits and retries to the agreed budget.

- For [fusion experiments](../../../bench/fusion/README.md#check-one-edit) reuse
  the Release `_fusion_gpu` module with matching sources and configuration.
  Python-defined kernels use NVRTC. Native edits may need one serialized
  `cmake -P bench/fusion/build_native.cmake` when builds are in scope.
- Select a supported candidate and shape in the experiment definition.
  `run.py check` validates the candidate. Adding `--compare --mode rotating`
  validates and times that candidate, reference and compiler together.
  Skip a duplicate correctness-only call on the same input.
- The [runner](../../../bench/fusion/run.py) prints medians for this
  screen. It does not retain per-round samples or prove the chosen backend
  in console output. Preserve those limits when reporting results.
- For other workloads use the owning [benchmark](../../../bench/) and
  its timing contract. Full grids, profiling and additional rounds require
  a reason tied to the decision and a reassessed budget.

## Interpret and report

For v2 archives require seven finite positive round means per path. Report
the median and available spread, such as min to max. Inspect matched rounds
for reversals. Distinguish time saved (`1 - candidate / baseline`) from
speedup (`baseline / candidate`). A small or inconsistent gap warrants an
inconclusive result when uncertainty could change the decision.

Provide run ID or exact commands, environment, compared paths, validation,
sample count, measured scope, execution cost, limitations and recommendation.
Keep unprofiled measurements separate from diagnostic profiler captures.
