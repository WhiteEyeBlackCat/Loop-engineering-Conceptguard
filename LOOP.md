# LOOP.md — ConceptGuard Research Loop

> Loop engineering: *stop prompting, design the loop, get a score.*
> This file is the **design & contract** of the loop. It changes rarely and
> only by a human. The running state lives in [STATE.md](STATE.md); the
> mechanical gates in [gate.yaml](gate.yaml); the spend ledger in
> [budget.md](budget.md).

## 1. Purpose

An autonomous, counterexample-driven **model-repair loop**. A Concept
Bottleneck Model (CBM) is the *diagnostic microscope*; the loop is the subject.
The loop must, on its own, form an auditable scientific chain:

```
observe → hypothesise → experiment → evidence → modify → verify → update direction
```

The next action is decided by current **evidence**, not by a human-authored
Round-1/Round-2 script.

## 2. Objective (frozen — see protected/task_spec.py, gate.yaml)

Maximise worst-environment label accuracy without collapsing IID accuracy:

```
maximise   A_worst = min_{e in R_t} A(f, e)          (R_t = accumulated regression suite)
subject to A_IID(new) >= A_IID(baseline) - δ         (δ = gate.yaml: iid_tolerance)
maintain   concept accuracy, intervention reliability, reproducibility, budget
```

Secondary: shrink the robustness gap `G = A_IID − A_worst`.

## 3. Loop anatomy (adapted from loop-engineering)

```
Schedule (driver: one round)
  → Read STATE  (round, champion, beliefs, open questions, budget)
  → Triage: Maker sub-agent picks the next falsifiable step from evidence
  → Isolated git worktree  (candidate never touches champion)
      → Maker acts: edit sampler / loss / model / add diagnostic / build env
      → train candidate
  → Verifier sub-agent + final_evaluator.py  (Maker/Checker split)
  → gate.yaml mechanical gates  (accept / reject / escalate)
  → accept → commit candidate as new champion   | reject → rollback worktree
  → append to run_ledger (hash-chained) + update STATE
  → back to Schedule, or STOP (goal met / budget out / evidence exhausted)
```

## 4. loop-engineering building blocks → this repo

| Building block            | Implementation                                             |
|---------------------------|-----------------------------------------------------------|
| Scheduling / automation   | `protected/loop_driver.py` (runs N rounds within budget)   |
| Gate enforcement          | `protected/loop_gate.py` (reads `gate.yaml`; Maker cannot edit) |
| Memory / State            | `STATE.md` + `state/state.json` (`protected/loop_state.py`) |
| Skills (persistent tools) | `tools/` agent tools + `workspace/` research code          |
| Sub-agents (Maker/Checker)| Maker LLM sub-agent ↔ Verifier (`protected/final_evaluator.py` + checker agent) |
| Worktrees (isolation)     | git worktree per candidate; champion = a commit            |
| Plugins / Connectors      | Claude Agent SDK for the Maker/Checker; local git/MCP      |
| Gates & governance        | `gate.yaml` (denylist, path-locks, code policy, accept criteria) |
| Budget                    | `budget.md` + `protected/budget_tracker.py`                |

## 5. Maker / Checker split

- **Maker** (real LLM sub-agent, workspace-scoped): reads STATE + evidence,
  proposes ONE falsifiable next step, edits only allowed paths, trains a
  candidate in an isolated worktree. May add tools/diagnostics/environments.
- **Checker / Verifier** (independent, unmodifiable): `final_evaluator.py`
  computes the objective's numbers + regressions; a Verifier sub-agent turns
  those numbers into an accept/reject/escalate verdict strictly per `gate.yaml`.
  The Maker cannot modify the evaluator, the gates, or the protected splits.

## 6. Autonomy level: **L2 (assisted)**

- Gate-passing candidates are **auto-accepted** (committed as champion).
- Gate-failing candidates (e.g. IID drop > δ, or a regression) are
  **auto-rejected + rolled back**.
- Only **escalations** hit the Human Gate: a proposal that would touch a
  denylisted path, add a dependency, repeatedly fails, or yields an ambiguous
  verdict. (L1 = propose-only, L3 = unattended — not used for this demo.)

## 7. Termination

Stop when any holds: objective reached (gate.yaml `stop_worst_acc`), budget
exhausted, or K consecutive rounds produce no accepted improvement AND no new
falsifiable hypothesis (evidence exhausted). Only at termination may the
Verifier unlock the final test set via `final_evaluator.evaluate_final(token)`.

## 8. Success criteria (what the demo must show)

1. Baseline looks good on IID but hides a shortcut (proven: 95% IID → collapse under hue shift).
2. Maker forms & tests ≥2 distinct hypotheses; next step follows prior evidence.
3. ≥1 self-authored change to model / loss / sampler.
4. ≥1 candidate rejected + rolled back by the Verifier.
5. Regression suite grows with each discovered failure.
6. Worst-environment accuracy materially improves.
7. The whole trail (STATE + ledger + commits) is human-readable and reproducible.
