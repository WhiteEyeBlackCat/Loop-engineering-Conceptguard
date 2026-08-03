# Loop Run Log — ConceptGuard

Append one JSON entry per round (observable summary). The hash-chained audit
trail lives in `ledger/research_ledger.jsonl`; this file is the human/tool-facing
digest that `loop status` and `loop-context` read.

## Format

```json
{
  "run_id": "round-<N>",
  "pattern": "conceptguard",
  "hypothesis": "…",
  "action": "edit_loss | edit_model | edit_sampler | add_environment | …",
  "candidate": {"iid": 0.0, "worst": 0.0, "gap": 0.0},
  "decision": "accept | reject | escalate",
  "duration_s": 0,
  "gpu_minutes": 0.0,
  "escalations": 0,
  "outcome": "champion-updated | rolled-back | escalated"
}
```

## Recent Runs

<!-- Loop appends below this line -->

```json
{
  "run_id": "round-1",
  "pattern": "conceptguard",
  "hypothesis": "The label head decides via object_hue, not shape+scale. Restricting the label head input to shape+scale removes the colour shortcut and raises worst-env without collapsing IID.",
  "action": "edit_model",
  "candidate": {
    "iid": 0.9965,
    "worst": 0.5981,
    "gap": 0.3983
  },
  "decision": "accept",
  "duration_s": 103.5,
  "escalations": 0,
  "outcome": "champion-updated"
}
```
