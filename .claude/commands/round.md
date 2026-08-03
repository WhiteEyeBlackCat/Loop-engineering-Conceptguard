---
description: Run one autonomous ConceptGuard research round (Maker → Verifier → gate)
---

Execute exactly ONE round of the ConceptGuard model-repair loop, then report.
Designed to be driven repeatedly by `/loop /round`. Do NOT skip the Verifier or
the gate; do NOT edit anything under `protected/`, `gate.yaml`, or `objective.yaml`.

Repo root: `/home/re6141011/chi_lab/claude/loop` (call it MAIN). Always run
python/CLI under the `conceptguard` conda env:
`source ~/miniconda3/etc/profile.d/conda.sh && conda activate conceptguard`.

## Step 1 — Preflight & termination check
Run the driver status:
```bash
cd MAIN && python protected/loop_driver.py
```
STOP the loop (report why, do not begin a round) if ANY holds:
- `objective_reached` is true, or
- `budget.experiments_remaining <= 0`, or
- `consecutive_no_improve >= no_improve_stop_rounds` (objective.yaml, =3), or
- STATE.md has a `loop-pause-all` High-Priority flag.
Otherwise continue.

## Step 2 — Begin the round (open isolated worktree)
```bash
cd MAIN && python -c "import sys,json;sys.path.insert(0,'protected');import loop_driver as D;print(json.dumps(D.begin_round()))"
```
Capture the JSON as `round_info` (fields: round, worktree, candidate_ckpt,
champion_checkpoint, env.CONCEPTGUARD_ROOT, champion_metrics, open_questions,
current_beliefs). Also read full evidence:
```bash
cd MAIN && python -c "import sys,json;sys.path.insert(0,'tools');import agent_tools as A;print(json.dumps(A.read_state()))"
```

## Step 3 — Spawn the Maker sub-agent
Use the **Agent** tool (subagent_type: general-purpose, run_in_background: false).
Build its prompt = the contents of `skills/MAKER.md` + a `## Injected context`
block containing: `round`, `worktree`, `candidate_ckpt`, `champion_checkpoint`,
`MAIN`, `champion_metrics`, `current_beliefs`, `open_questions`,
`rejected_hypotheses`, `failed_changes`, `discovered_environments`, `budget`.
Tell it its working directory is the worktree and it must train exactly one
candidate to `candidate_ckpt` (this charges 1 budget slot). Wait for it to
finish and extract the final fenced ```json``` report block (hypothesis, action,
belief, open_questions, new_dependencies, candidate_ckpt, notes).

If the Maker failed to produce a candidate checkpoint, treat the round as a
no-op: do not finalize; log it and STOP for human review.

## Step 4 — Finalize (independent Verify → gate → accept/reject/escalate)
```bash
cd MAIN && python - <<PY
import sys, json
sys.path.insert(0,'protected'); import loop_driver as D
round_info = json.loads(r'''<ROUND_INFO_JSON>''')
report     = json.loads(r'''<MAKER_REPORT_JSON>''')
res = D.finalize_round(round_info, candidate_ckpt=round_info["candidate_ckpt"],
                       new_dependencies=report.get("new_dependencies", []),
                       maker_report=report)
print(json.dumps(res, indent=2))
PY
```
`finalize_round` auto-detects the changed files from the worktree, runs the
independent Verifier on champion + candidate over the current suite, applies
loop-gate (paths) + metric_gate (worst/IID/regression) + run_tests +
loop-context (breaker), then: accept → ff-merge + tag a new champion; reject →
rollback worktree; escalate → leave worktree for the Human Gate.

## Step 5 — Report the research chain
Present the round as: **Observation → Hypothesis → Experiment → Result →
Interpretation → Decision → Next question**, using the Maker report + the
finalize verdict (decision, reasons, candidate_metrics, regressions,
should_continue, objective_reached). State the new champion worst-env vs the
previous, and the budget remaining.

## Step 6 — Continuation
If run under `/loop`: if `should_continue` is true, let the loop schedule the
next `/round`; otherwise stop and summarise the whole run (champion trajectory,
discovered environments, accepted vs rejected). If run standalone, recommend
whether another round is warranted by the evidence.
