# Loop Budget — ConceptGuard

> Primary loop: **ConceptGuard model-repair loop** (autonomous, L2 assisted).

## Hard limits (compute — enforced by protected/budget_tracker.py)

| Resource      | Limit | Enforcement |
|---------------|-------|-------------|
| Training runs | 12    | `budget_tracker.charge()` raises `BudgetExceeded` |
| GPU minutes   | 180   | same |

State: `ledger/budget_state.json`; append-only log: `ledger/budget_log.jsonl`.

## Token budget (LLM Maker/Checker sub-agents)

| Loop | Max runs | Max sub-agent spawns/round |
|------|----------|----------------------------|
| ConceptGuard | 12 rounds | 1 Maker + 1 Checker |

Estimate token spend: `npx loop-cost --pattern daily-triage` (proxy).

## On budget exceed

1. Stop scheduling further rounds (the `/loop` self-pacer stops).
2. Append the terminal event to `loop-run-log.md`.
3. Set the High-Priority flag in `STATE.md` and unlock the final test set once
   (Verifier `evaluate_final`) for the honest closing measurement.

## Kill switch

- Flag `loop-pause-all` in `STATE.md` High Priority → the loop exits at the next
  round boundary. Resume only after a human clears it.

## Circuit breaker

`loop-context --check` on `ledger/loop-ledger.json` stops the loop after
`no_improve_stop_rounds` (objective.yaml) with no accepted improvement.
