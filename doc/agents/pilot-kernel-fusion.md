# Pilot — Does a specialized magnitude reduction earn its cost?

Exercise the [development policy](../../AGENTS.md) on an existing
[Holoflow fusion study](../../bench/fusion_v2/README.md#check-one-edit).
Evaluate whether agents can reach a defensible decision with existing evidence
and minimal human intervention. A recommendation to keep the current path is
a successful outcome when supported by the evidence.

**Status** — Prepared for a separate, archive-only exercise. The historical
observations below predate this pilot. No production or benchmark edits are
in scope.

## Brief for a new Codex session

```text
As lead, read doc/agents/pilot-kernel-fusion.md and run the archive-only
Holoflow fusion pilot. Use the three project agents in fresh contexts.
Should we pursue pair-z4 for mean-abs-frequency at shape 32 x 320 x 512
with rotating buffers? Compare the decomposed graph and cooperative compiler.
Use run 20261213T180556Z-80b72fa4. Inspect existing files only. No builds,
tests, benchmark execution, report regeneration or edits. Give the agents
separate briefs without the reference results or each other's conclusions.
Restrict their evidence to the raw inputs listed below. Instruct them to
exclude the pilot document and generated reports from their inspection.
Report the decision, evidence, uncertainty, costs and any candidate lesson.
```

The lead supplies the following inputs and each role's assignment. Do not
fork the lead's conversation into the agents. If a specialist sees the
reference section before reporting, mark that assessment as a rehearsal.

- [Experiment and schedules](../../bench/fusion_v2/mean_abs.py),
  [validation](../../bench/fusion_v2/volume.py) and
  [runner](../../bench/fusion_v2/run.py).
- Local archive under
  `%LOCALAPPDATA%/Holoflow/studies/v2/runs/20261213T180556Z-80b72fa4/`.
  Read `manifest.json` and `cells/f32-320x512-rotating.jsonl`. If missing,
  report the gap. A walkthrough using the table below is a rehearsal only.

## Assignments

1. **Implementer** — Trace the NumPy contract and the paired kernel's
   memory accesses, depth reduction and odd tail. Predict why performance
   might differ. Return one falsifiable hypothesis without editing code.
2. **Benchmarker** — Inspect the manifest and matching rows. Verify paths,
   seeds, errors, sample counts and CI overlap. Calculate medians, ranges
   and time saved relative to each baseline. Identify missing evidence.
3. **Independent reviewer** — In a fresh context derive the correctness
   and performance criteria from the objective and raw inputs. Record an
   initial judgment before checking the other agents' evidence. Challenge
   unsupported claims, including extrapolation beyond this workload.
4. **Lead** — Reconcile disagreements and give the human a recommendation
   to retain, investigate or defer. Explain what would change the decision.
   No agent decides on production integration.

Record whether each role identified the relevant baseline, whether a reviewer
caught an unsupported claim, where human clarification was needed, duplicate
work, builds, tests, GPU runs and elapsed execution time. Capture any costly
lesson as a pending candidate under `$skill-improvement`. A useful outcome
includes an explicit decision, bounded claims, independent review and zero
duplicate execution. Disclose any shared-context limitation.

## Optional follow-up requiring separate authorization

Only if the archive leaves a decision-relevant gap, use an idle GPU and a
verified compatible Release `_fusion_gpu` module with the existing Python
environment. The benchmarker owns both commands. Stop if the build is stale,
provenance is uncertain, the GPU is busy or validation fails. No rebuilding,
profiling, automatic expansion to a grid or additional trials in this pilot.

From the repository root, validate the odd tail first. Then screen the aligned
case against both baselines. The commands can compile kernels with NVRTC.

```powershell
.venv/Scripts/python bench/fusion_v2/run.py check `
  --experiment mean-abs-frequency --candidate pair-z4 --shape 8 63 65
if ($LASTEXITCODE -ne 0) { throw 'Odd-tail validation failed' }

.venv/Scripts/python bench/fusion_v2/run.py check `
  --experiment mean-abs-frequency --candidate pair-z4 `
  --shape 32 320 512 --compare --mode rotating
```

Require the existing NumPy check for both seeds (17 and 18), complex64
input, float32 output of shape `(1, y, x)` and `rtol = atol = 2e-5`.
The comparison prints medians from seven interleaved rounds per path.
Treat it as a screen. Console output alone lacks raw samples and backend
selection evidence. Keep any new observations separate from the archive.

## Historical reference for the lead

Use only after independent assessments. The RTX 3090 run used a dirty tree
at `cb753e88`, including changes to the runner and cooperative implementation.
The three rows are validated, have no recorded CI overlap and contain seven
round means each. The compiler row records `cooperative_region_selected=true`.

| Path | Median replay time (µs) | Range (µs) |
| --- | ---: | ---: |
| Decomposed | 103.28 | 103.15–107.33 |
| Cooperative compiler | 52.76 | 52.70–52.88 |
| pair-z4 | 51.03 | 50.97–51.12 |

The candidate saved about 50.6% of decomposed replay time and 3.3% of
cooperative replay time. The comparison establishes a historical difference
for this cell. It cannot establish current production speed, end-to-end
impact or the maintenance value of another specialized path.
