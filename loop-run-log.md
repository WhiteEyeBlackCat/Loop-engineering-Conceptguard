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

```json
{
  "run_id": "v2round-1",
  "pattern": "conceptguard-v2",
  "hypothesis": "The v2 label is a lookup g(shape,scale) needing full 8-way scale. Champion fails OOD because (1) label head sees all 6 concepts and leans on object_hue (~89% train-predictive), and (2) the encoder scale head reads colour and collapses on rebalanced data. Removing colour from the label head + hue-randomization + scale rebalancing should restore causal accuracy and drive nuisance dependence to ~0.",
  "action": "edit_trainer: tools/train_cbm_v2.py \u2014 implemented hue_aug (per-image HSV hue rotation p=0.7, geometry concepts always supervised, hue-concept losses masked on rotated imgs); cfg label_concepts=['shape','scale'], sample_weights=inverse scale-frequency, epochs 20/10.",
  "candidate": {
    "protected_worst": 0.9,
    "iid": 0.9953,
    "worst_class": 0.8924,
    "nuis": 0.0
  },
  "decision": "accept",
  "duration_s": 53.7
}
```

```json
{
  "run_id": "v2round-1",
  "pattern": "conceptguard-v2",
  "hypothesis": "label head leans on object_hue shortcut; restrict to shape+scale (causal).",
  "action": "edit_trainer: label_concepts=['shape','scale']",
  "candidate": {
    "protected_worst": 0.5389,
    "iid": 0.9736,
    "worst_causal_group": 0.5925,
    "nuis": 0.0
  },
  "decision": "reject",
  "duration_s": 54.1
}
```

```json
{
  "run_id": "v2round-1",
  "pattern": "conceptguard-v2",
  "hypothesis": "protected_worst is capped by (1) a label-head object_hue shortcut and (2) an underfit scale concept. Removing the shortcut now would regress iid (shape+scale ceiling only 0.947<0.97). The regression-safe lever is to strengthen the underfit scale/shape concept first, unblocking shortcut removal later.",
  "action": "edit_trainer (1 file, 1 lever): tools/train_cbm_v2.py epochs_concept 12->28 + cosine LR on the concept phase. Label head untouched.",
  "candidate": {
    "protected_worst": 0.4792,
    "iid": 0.9896,
    "worst_causal_group": 0.4025,
    "nuis": 0.2331
  },
  "decision": "accept",
  "duration_s": 53.6
}
```

```json
{
  "run_id": "v2round-2",
  "pattern": "conceptguard-v2",
  "hypothesis": "protected_worst is capped by the underfit scale concept (0.89 vs 0.97 ceiling); y=f(shape,scale) so closing the scale gap lifts causal/compound envs without removing any cue.",
  "action": "edit_trainer (1 file, 1 lever): tools/train_cbm_v2.py add concept_loss_weights, scale weighted 3.0. Label head/epochs/lr unchanged.",
  "candidate": {
    "protected_worst": 0.4792,
    "iid": 0.9915,
    "worst_causal_group": 0.45,
    "nuis": 0.2356
  },
  "decision": "reject",
  "duration_s": 53.9
}
```

```json
{
  "run_id": "v2round-3",
  "pattern": "conceptguard-v2",
  "hypothesis": "protected_worst/worst_causal_group pinned by an under-represented subgroup: large-scale (idx 4-7) cells of shapes 2 and 3 (~300 samples vs ~1200 elsewhere). y=g(shape,scale) needs exact scale so the scale head underfits these scarce cells.",
  "action": "edit_trainer (1 file, 1 lever): rebalance_cells default in tools/train_cbm_v2.py \u2014 inverse-frequency up-weight of scarce (shape,scale) cells (~3-3.7x on shape2/3 large-scale), boost-only.",
  "candidate": {
    "protected_worst": 0.6333,
    "iid": 0.9887,
    "worst_causal_group": 0.6125,
    "nuis": 0.2166
  },
  "decision": "accept",
  "duration_s": 53.7
}
```

```json
{
  "run_id": "v2round-4",
  "pattern": "conceptguard-v2",
  "hypothesis": "The worst hidden env is hue-shifted; its errors come from the causal scale concept being underfit AND hue-sensitive (~45% of scale reads flip under hue change). Making shape+scale hue-invariant lifts accuracy in the hue-shifted worst env without removing any cue.",
  "action": "edit_trainer (1 file, 1 lever): implemented hue_aug in tools/train_cbm_v2.py \u2014 per phase-1 batch fetch exact hue-shifted counterfactual (full factorial), add supervised CE + KL invariance on shape+scale; enabled in DEFAULT_CFG. Label head untouched.",
  "candidate": {
    "protected_worst": 0.7333,
    "iid": 0.9915,
    "worst_causal_group": 0.7475,
    "nuis": 0.2128
  },
  "decision": "accept",
  "duration_s": 53.9
}
```

```json
{
  "run_id": "v2round-5",
  "pattern": "conceptguard-v2",
  "hypothesis": "Now that shape+scale are near-perfect and hue-invariant, the shape+scale-only label-head ceiling clears 0.97, so restricting the label head to the causal concepts is finally safe: it collapses nuisance_intervention to ~0 and lifts protected_worst / worst_causal_group / compound_shift on the shifted environments without failing iid.",
  "action": "edit_trainer (1 file, 1 lever): tools/train_cbm_v2.py DEFAULT_CFG label_concepts -> ['shape','scale'] (was all six). All prior levers (longer concept phase, cell rebalance, hue-invariance) inherited.",
  "candidate": {
    "protected_worst": 1.0,
    "iid": 1.0,
    "worst_causal_group": 1.0,
    "nuis": 0.0
  },
  "decision": "accept",
  "duration_s": 53.6
}
```
