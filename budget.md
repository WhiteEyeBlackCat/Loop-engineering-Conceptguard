# budget.md — compute budget & spend (ConceptGuard loop)

Human-readable view of the hard budget. The source of truth and enforcement is
[`protected/budget_tracker.py`](protected/budget_tracker.py); live spend is in
`ledger/budget_state.json` and every charge is appended to
`ledger/budget_log.jsonl` (append-only). The budget **cannot be exceeded** —
`charge()` raises `BudgetExceeded` rather than overrun.

## Hard limits

| Resource        | Limit | Rationale                                        |
|-----------------|-------|--------------------------------------------------|
| Training runs   | 12    | MVP: 10–12 full candidate trainings              |
| GPU minutes     | 180   | wall-clock GPU across the whole loop (A30)       |

A "training run" = one candidate model trained end-to-end (charged 1 experiment
slot). Diagnostics/evaluations that don't train a model are not charged an
experiment slot but their GPU time still counts toward GPU minutes.

## Token budget (LLM Maker/Checker)

The Maker and Checker are real LLM sub-agents. Their token spend is governed by
the host session; keep per-round Maker context lean (STATE + latest evidence,
not full history) — this is the loop-engineering "stateful memory + circuit
breaker" discipline. The circuit breaker: if a round makes no accepted progress
for `no_improve_stop_rounds` (gate.yaml), the loop stops rather than burn budget.

## Current spend

See `ledger/budget_state.json`. Reset to zero at loop start (round 0).
