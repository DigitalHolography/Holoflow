# Holoflow development policy

Holoflow is a C++/CUDA/Qt digital holography project with Python bindings.
The human owns objectives, architecture, engineering standards and merge decisions.
Agents implement, debug, test, review and simplify code within the agreed boundaries.

## Coordinate by risk

- The main Codex session states the objective, acceptance criteria, scope and
  execution budget. For substantial work use the [design template](doc/agents/design-template.md).
  Return changes to architecture or public contracts to the human for design approval.
- Handle small documentation and mechanical tasks directly. For code changes,
  assign one writer (`implementer`). Parallelize independent read-only work when useful.
- For behavioral changes request a fresh `independent-reviewer`. Share the
  objective, constraints, base revision, relevant files and diff. Withhold the
  author's conclusions until the reviewer has formed an assessment.
- For performance questions use `benchmarker`. Start with existing evidence.
  Assign one execution owner at a time across builds, tests and GPU work.
- The main session resolves findings with the writer, requests focused re-review
  when needed and reports residual risks. If independent review is unavailable,
  disclose the gap. A self-review does not satisfy this gate.
- Reviewer instructions are read-only. Custom agents inherit session permissions.
  Use an isolated session when the task requires enforced separation.
- End with the outcome, evidence, execution cost, skipped checks and open decisions.
  Leave merging to the human.

## Choose a workflow

Use the relevant [repository skills](.agents/skills/) on demand.

- `$holoflow-development` selects changes, debugging steps and validation gates.
- `$holoflow-code-review` guides independent review and finding verification.
- `$cuda-correctness` covers numerical, memory, stream and replay invariants.
- `$cuda-benchmarking` covers measurements and their limits.
- `$kernel-optimization` guides hypotheses and comparisons with existing alternatives.
- `$skill-improvement` records costly lessons and tests them on historical cases.
  Keep proposed lessons out of active skills until blind evaluation and human approval.

## Keep validation proportional

Inspect existing evidence first. Batch edits, then default to one incremental
build and one focused validation pass. Reassess before expanding. Serialize
access to the shared build tree and GPU. Never weaken a check to make it pass.
Treat missing, stale, empty or skipped checks as gaps.

The [development skill](.agents/skills/holoflow-development/SKILL.md) maps risk
to presets. Documentation and agent definitions need static checks only.
From the repository root, prefix each Windows build or test command with
`.\.codex-msvc.cmd`. It reuses an active x64 developer shell or locates Visual
Studio or Build Tools with `vswhere` and activates MSVC for that command.
Use `--target` and focused tests during iteration. For integration use the
Release workflow below, configuring only when needed.

```powershell
.\.codex-msvc.cmd cmake --preset msvc-multi
.\.codex-msvc.cmd cmake --build --preset build-Release
.\.codex-msvc.cmd ctest --preset test-Release
```

Before using `nsys` read
`C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.6.1\skills\nsight-systems\SKILL.md`.

## Preserve project conventions

- Inspect the local code and working tree first. Protect unrelated user edits.
- Keep patches small. Match nearby structure and naming. Update relevant
  documentation and explain non-obvious behavior. Simplify related code only
  when behavior is preserved and verified. Propose broader work separately.
- Give non-obvious numeric values descriptive names with `constexpr` where
  appropriate, or express them through a domain type or configuration value.
- If work requires a new dependency, CI edit or large refactor without explicit
  authorization, stop that part and explain why. Leave `CHANGELOG.md` generation
  to `cz bump`. Use Conventional Commits when committing.
- Use short section titles and these existing main and sub-banner styles.

```cpp
// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

// ---- StreamModule: per-grabber DMA engine -------------------------------------------------------
```
