# Design — <change or experiment>

Use this for substantial changes, cross-module work and optimization studies.
Keep small fixes in the task conversation. Fill in the decision and budget
before execution, then append results. Omit irrelevant sections.

## Objective and success criteria

What user-visible result or engineering decision does the human want?
Which observation, metric or threshold will establish success?

## Existing behavior and evidence

Identify the revision, affected path, caller and current result. Link the
smallest reproduction, test or study. Record any gaps in the baseline.

## Constraints and non-goals

List the allowed changes, compatibility requirements, available hardware
and exclusions. Flag any architecture or public contract decision for
the human before implementation.

## Proposed approach and alternatives

Describe the smallest change and why it fits the current design. Compare
it with keeping the current behavior. What evidence would change the choice?

## Behavioral and numerical invariants

State the required inputs, outputs, edge cases and failure behavior. For
CUDA include relevant precision, layout, lifetime, ordering, replay and
the independent reference with its existing tolerances.

## Implementation boundaries

Name the writer, affected targets, allowed files and execution owner.
Describe the separate reviewer brief and any benchmark assignment.
Identify local simplifications that can be verified with the same checks.

## Validation plan and execution budget

Select the [risk gate](../../.agents/skills/holoflow-development/SKILL.md).
Which prior evidence can be reused? What is the smallest discriminating check?

| Check or comparison | Expected observation | Owner | Execution limit and stop condition |
| --- | --- | --- | --- |
| <target, case or artifact> | <pass criterion> | <role> | <builds, runs or time> |

## Risks and rollback

What could regress outside the intended path? How can the change be isolated
or reversed without disturbing other work?

## Results and independent review

Record revision, commands or archive IDs, outcomes, execution counts, elapsed
time and gaps. Separate reviewer findings from the author's response. Include
any unresolved risk or [candidate lesson](../../.agents/skills/skill-improvement/SKILL.md).

## Human decision

Record the approved scope, any requested revisions and the final disposition.
Leave pending decisions explicit. Only the human decides whether to merge.
