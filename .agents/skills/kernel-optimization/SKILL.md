---
name: kernel-optimization
description: Decide whether a Holoflow CUDA schedule or fusion is worth pursuing. Form a bottleneck hypothesis, check fusion legality and compare against existing compiler and kernel paths.
---

# Evaluate one optimization hypothesis

1. **Define the decision.** Identify the real workload, metric and meaningful
   gain before selecting a candidate. Trace the graph from its inputs to
   every consumed output. Check existing [fusion cases](../../../bench/fusion/README.md)
   and [v2 experiments](../../../bench/fusion_v2/README.md) for a matching
   study before proposing new code.
2. **Establish the baseline.** Inspect the decomposed graph and actual
   compiler lowering, including [cooperative operations](../../../src/holonp/src/cooperative.cc)
   where relevant. Identify intermediate reuse, library calls and fallbacks.
   Compare a manual schedule with the best equivalent available path.
3. **Check legality.** Apply `$cuda-correctness`. Preserve externally used
   intermediates, output order, axis semantics, rounding requirements,
   aliasing and stream dependencies. A fork that exports the intermediate
   may still require materialization.
4. **Predict the effect.** Estimate bytes read and written, temporary storage,
   launch count and synchronization before and after the change. Logical
   bytes alone cannot establish DRAM traffic. Name the expected limiting
   resource and a result that would disprove the hypothesis. Consider extra
   registers, shared memory, lost parallelism and recomputation.
5. **Isolate one variable.** Reuse an existing candidate where possible.
   When explicitly assigned implementation, prefer a study-local experiment
   over production changes. Choose one representative shape and a boundary
   that exercises a different path. Check for hidden compilation or transfer
   costs. Give the benchmarker the comparison and budget.
6. **Decide.** Stop on a semantic difference, a disproved hypothesis or an
   exhausted budget. If the result is marginal or shape-specific, report
   the limitation and the cheapest useful follow-up. Expand only when the
   evidence could change the decision. Keep deployment and architecture
   decisions with the human.

Return a recommendation with the predicted mechanism, measured effect,
coverage limits and maintenance tradeoff. Use `$skill-improvement` for an
expensive lesson that may generalize beyond this kernel.
