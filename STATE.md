# STATE.md — ConceptGuard Loop (rendered; do not hand-edit)

> Source of truth: `state/state.json`, written by `protected/loop_state.py`. Denylisted for the Maker in `gate.yaml`.

- **round:** 0
- **champion_commit:** 5efaa60e19b07dd1ffbdb77f0d19ca442176afb0
- **champion_checkpoint:** /home/re6141011/chi_lab/claude/loop/checkpoints/round0_champion.pt
- **updated:** 2026-08-03T12:40:57

## Champion metrics
- iid_biased_acc: 0.9927
- balanced_acc: 0.4625
- worst_env_acc: 0.445
- robustness_gap: 0.5477
- baseline_iid_biased_acc (δ reference): 0.9927

## Current beliefs
- Baseline reaches IID biased acc 0.9927 but worst-env acc is only 0.445 (gap 0.5477) — a hidden shortcut is likely.

## Open questions
- Does the label head rely on nuisance factors (e.g. object_hue) instead of shape+scale?
- Is the failure in the concept encoder or the label head?

## Discovered environments (regression suite)
- env_001_obj_hue_permute
- env_002_obj_hue_shuffle
- env_003_obj_hue_reverse

## Rejected hypotheses
- (none yet)

## Failed / rolled-back changes
- (none yet)

## Round history
- r0: baseline champion: IID 0.9927, worst 0.445, gap 0.5477
