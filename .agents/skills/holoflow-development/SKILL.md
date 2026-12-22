---
name: holoflow-development
description: Plan, implement, debug and simplify a bounded Holoflow change. Select the least expensive sufficient CMake, CTest or GoogleTest checks for its risk.
---

# Develop one change

## Establish the contract

1. Read the objective and `git status --short`. Identify the owning target,
   callers, existing tests and user edits. Trace the behavior from its entry
   point to the result. Name an observable failure and its expected result.
2. Agree on the allowed files, risk, execution owner and budget with the lead.
   Use the [design template](../../../doc/agents/design-template.md) for a
   substantial change. Keep small fixes in the conversation.
3. Reuse an existing test, real configuration or recorded failure. Add a
   regression case only when it covers a missing behavior. Prefer a reference
   independent of the changed implementation.

## Choose a gate

Classify by potential impact, including callers of changed headers. Choose
the highest relevant row. Avoid running overlapping gates.

| Risk | Examples | Evidence required |
| --- | --- | --- |
| R0 | Documentation, agent definitions and skills | Inspect the diff, parse metadata, check links and examples. No CMake or GPU work. |
| R1 | Local host logic | Build affected Release targets and run matching `test-fast` cases. |
| R2 | Isolated kernels, task behavior or bindings | Build affected targets as needed. Run the relevant oracle or binding test via filtered `test-iteration` or an individual GoogleTest. |
| R3 | Shared runtime, scheduler, lifetime, capture or cross-module changes | Target the affected integration paths during development. Require independent review and one matching Release build and `test-Release` pass at integration. |

For a performance claim add `$cuda-benchmarking` after correctness. Require
independent review for behavioral changes at any risk. A change to observable
behavior is never R0 solely because it lives in a script.

## Execute only the selected checks

From the repository root, use [`.codex-msvc.cmd`](../../../.codex-msvc.cmd)
for each command, including from the Codex app. It sets up MSVC and returns
the command's exit code. Reuse `build/msvc-multi` and check its cached options.
Run `.\.codex-msvc.cmd cmake --preset msvc-multi` only for initial configuration
or changed settings. Pass the affected targets after `--target` during iteration.

Examples below are independent. Substitute the affected target and actual
registered test name. Check [CTest registration](../../../cmake/Testing.cmake)
and [presets](../../../CMakePresets.json) before broadening a filter.
PowerShell's `--%` preserves the quotes around regexes so `cmd.exe` passes
the leading `^` to CTest.

```powershell
.\.codex-msvc.cmd cmake --build --preset build-Release --target holonp_test
.\.codex-msvc.cmd --% ctest --preset test-fast -R "^FusionV2Archive$" --no-tests=error
.\.codex-msvc.cmd --% ctest --preset test-iteration -R "^holonp_test$" --no-tests=error
.\.codex-msvc.cmd .\build\msvc-multi\Release\holonp_test.exe --gtest_filter=FFTOracleTest.F32Axis1ForwardNorm
```

- `holonp_test`, regular `holotask_test` and `holoflow_runtime_test` normally
  run in batches. Use the executable filter to isolate one case. Confirm
  that the expected case ran. Direct invocations bypass CTest resource locks.
- `test-iteration` excludes performance and benchmark validation. Use filtered
  `test-gpu` for affected GPU validators. `test-Release` excludes performance.
  Run the [Release workflow](../../../AGENTS.md) once at integration when
  required. Reuse matching CI evidence for exactly the paths it covered.
- Fusion tests require testing, benchmarks and Python enabled. Check
  `ENABLE_TESTING`, `ENABLE_BENCHMARKS` and `ENABLE_PYTHON` before relying on
  them. The current testing workflow disables benchmarks.
- Check selected, passed, failed and skipped counts. A zero exit code alone
  cannot establish coverage. Record unavailable hardware or missing tests.

## Debug and simplify

Batch related edits. Start with one incremental build and one focused
validation pass. Reuse evidence only for matching inputs, relevant source
and binary, options and environment. Coordinate the shared build tree and
GPU with the lead, including any external benchmark process.

On failure, retain the first useful diagnostic. Separate configuration or
binary mismatches from behavior. Predict what a single discriminating check
would show before retrying. Reassess the budget with the lead before
widening coverage. Leave an explicit gap if a required gate is out of budget.

Once behavior is established, remove redundant branches or temporary
instrumentation introduced by the change. Verify the resulting diff with
the affected checks and return any material changes for review. Report
commands, counts, elapsed execution time and uncovered risks. Record costly
discoveries through `$skill-improvement`.
