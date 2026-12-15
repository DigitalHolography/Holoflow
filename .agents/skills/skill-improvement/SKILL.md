---
name: skill-improvement
description: Collect costly Holoflow development lessons and validate proposed skill edits by blind comparison on historical Git cases before human promotion.
---

# Evaluate a candidate skill edit

Adapt the blind replay procedure in [WeaveLayer, Appendix A](https://arxiv.org/html/2612.03253v1).
A task report can capture a lesson cheaply. Evaluation is a separate task.

## Collect without changing live instructions

After a human correction, costly debugging detour, missed defect or misleading
measurement, append one compact record to the task report. Discard one-off
machine details and rules already covered by the baseline.

| Field | Record |
| --- | --- |
| Observation | Trigger, mistake, consequence and avoidable execution cost |
| Candidate | Target skill and smallest proposed wording change |
| Evidence | Source revision, relevant artifacts and how the issue was resolved |
| Expected benefit | Observable decision or action that should improve |
| Evaluation | Derivation case, independently selected held-out case and scoring criteria |
| Decision | Pending, rejected or accepted, with evidence and human decision |

Keep the proposed diff in the report. Never teach the held-out answer or
change active skills as part of the task that generated the lesson.

## Freeze the cases

The lead curates the packets. Keep the answer key hidden from trial solvers.
Give it only to the independent scorer after answers are frozen.

1. Find a resolved issue with `git log -- <path>`. Inspect the fix with
   `git show <fix>` and verify its parent. For merges select the actual
   pre-fix parent. Pin full IDs for code, baseline skill and proposed diff.
2. Extract only pre-solution inputs with `git show <parent>:<path>`. Include
   the original objective, relevant callers, configuration and available
   pre-fix logs. Avoid checking out revisions over the user's working tree.
   Strip later hints from both skill variants, filenames and instructions.
3. Freeze the proposed lesson from the derivation case. Choose a different
   case that did not inform it. Reserve the fix, regression tests and
   measured outcome for the answer key. Include corrected code as a separate
   negative control to reveal false alarms.
4. Set a rubric before viewing outputs. Define the expected diagnosis,
   acceptable alternatives, material errors, decision-changing improvement
   and maximum effort. For numeric estimates preregister the error measure
   and use held-out measurements.

## Run and score

- Use two matched conditions, the current skill and that skill plus the
  candidate. Hold model, reasoning effort, task, tools, inputs and budget
  constant. Use fresh contexts, memory off and read-only access limited
  to the packet. Exclude repository history, live skills, web, outside files
  and prior answers. Check transcripts for leakage.
- Custom agent instructions alone cannot isolate a session. Use a restricted
  parent session outside the live checkout for true blind replay. If isolation
  cannot be established, label the exercise a rehearsal and keep it pending.
- Default to analysis of recorded evidence with zero builds or GPU runs.
  Use at least two independent trials per condition on held-out material
  before promotion. An inexpensive first pair may reject a weak candidate.
- Shuffle and anonymize outputs. Give an independent reviewer the rubric,
  hidden key and anonymous answers. Withhold variant identity until scores
  are fixed. Score diagnosis, actionable verification and correctness against
  the rubric. Record false positives, execution cost and whether the skill
  was actually used. Discard contaminated trials.
- Require a clear, repeatable held-out gain without new material errors,
  false alarms on the control or an unexplained cost increase. Reject harmful
  changes. Keep ties and noisy results pending. A case used for tuning is
  no longer held out.

Return the proposed diff, case IDs, anonymized scores, costs, limitations
and recommendation to the human. Only promote an accepted edit after human
approval in its own reviewable change. Recheck skill metadata and references.

## Example for the curator only

Derive a lesson on compatible resource updates from `bc8c7a83` to `07a2a358`
in PCA. Reserve `07a2a358` to `6d3c9a11` in Fresnel for transfer if still
unseen by the candidate author. The regression cases are
`PcaPipeline.ReplacementDrainsUnpoppedGroupsAndDiscardsPartialInput` and
`FresnelF16Production.DistanceUpdatesReuseTaskAndOuterGraph`. Keep this
section and the fixes out of the replay packets. If either answer influenced
the lesson, select a fresh held-out case.
