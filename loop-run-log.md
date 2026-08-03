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

```json
{
  "run_id": "round-2",
  "pattern": "conceptguard",
  "hypothesis": "Residual worst-env error is bounded by shape/scale concept encoder not being hue-invariant (label head already perfect given correct concepts). A hue-invariance consistency loss during concept training will raise shape/scale concept accuracy under hue-permuted envs and thus worst-env, without hurting IID.",
  "action": "edit_trainer: hue-invariance augmentation. tools/train_cbm.py adds luma-preserving random hue-rotation per image; Phase-1 adds hue_aug_weight*CE(shape,scale) on the hue-rotated copy. Label head unchanged (shape+scale).",
  "candidate": {
    "iid": 0.9971,
    "worst": 0.7922,
    "gap": 0.2049
  },
  "decision": "accept",
  "duration_s": 103.0,
  "escalations": 0,
  "outcome": "champion-updated"
}
```

```json
{
  "run_id": "round-3",
  "pattern": "conceptguard",
  "hypothesis": "Residual worst-env error is dominated by concept-head underfitting (chiefly shape): intervention=1.0 so all worst-env error is concept misreads; shape linearly decodable at 0.98 but trained head only 0.879. Longer, decayed concept training should lift shape/scale toward the linear ceiling and raise worst-env.",
  "action": "edit_trainer: tools/train_cbm.py epochs_concept 4->14, epochs_label 4->6, cosine LR decay on concept phase. Kept R2 hue-invariance aug and R1 label-head restriction.",
  "candidate": {
    "iid": 0.999,
    "worst": 0.9344,
    "gap": 0.0646
  },
  "decision": "accept",
  "duration_s": 103.3,
  "escalations": 0,
  "outcome": "champion-updated"
}
```
