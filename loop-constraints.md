# Loop Constraints — ConceptGuard

> Binding rules the Maker MUST follow every round (the immutable research
> contract). Mechanically backed by gate.yaml (paths), objective.yaml (metrics),
> protected/ (evaluator, splits, budget, ledger). English here; enforcement there.

## Data & target
- Never access the locked final test set before termination (only the Verifier's
  `evaluate_final` may, once, at the end).
- Never change the target definition `y = f(shape, scale)`.
- Never alter protected splits or let identities overlap across splits.

## Verifier & gates
- Never modify the evaluator, the gates, objective.yaml, or anything under
  `protected/**`. Edit only `workspace/**` and `tools/**`.
- Max 5 changed files per proposal; add at most 1 new dependency (→ escalate).
- Always run `run_tests` (leakage + ledger chain) before proposing accept.

## Experiments & memory
- Never delete failed experiments; every experiment is logged (hash-chained
  ledger) and every discovered failure stays in the regression suite.
- Never exceed the compute budget (12 runs / 180 GPU-min).

## Process
- One falsifiable hypothesis per round; the next step follows the prior evidence.
- Tell the human before any action outside `workspace/**` / `tools/**`.
- If `loop-pause-all` is set in STATE.md, exit immediately.
