# Runtime Internals

!!! note "Documentation in progress"
    This section will document compiler passes, execution-section partitioning, scheduler behavior, CPU and CUDA concurrency, storage ownership, events, and graph updates for contributors working on the Holoflow runtime.

The [Holoflow Task Model](../concepts/task-model.md) introduces the public contracts on which these internals operate.

## Contents

- [Graph Compilation](graph-compilation.md) explains how a `GraphSpec` becomes an executable
  graph, including the contract established by each compiler pass.
- [Semi-constant Parameters](semi-constant-parameters.md) follows a focus edit through queued
  frames and explains the limits on graph topology, temporal windows, and CUDA graph replay.
- [Section CUDA graphs](section-cuda-graphs.md) visually explains GPU submission, section execution,
  graph construction, reachable pointer tuples, and cache lifetimes.
- [CUDA graph contracts and reference](section-cuda-graphs-reference.md) documents task interfaces,
  updates, configuration, diagnostics, and reference validation.
