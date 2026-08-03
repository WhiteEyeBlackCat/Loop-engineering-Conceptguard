"""
PROTECTED Verifier engine. Independent, unmodifiable measurement of any model.

Reports the objective's quantities:
  * iid_biased_acc      label accuracy on the fixed biased IID val set
  * balanced_acc        label accuracy on the balanced (shortcut-free) val set
  * env_accs            label accuracy on every environment in the regression suite
  * worst_env_acc       min over the regression suite  (== A_worst)
  * robustness_gap      iid_biased_acc - worst_env_acc  (== G)
  * concept_acc         per-factor concept accuracy on balanced val (if supported)
  * intervention_acc    label accuracy when the label head is fed GROUND-TRUTH
                        concepts (concept->label reliability, if supported)

Model contract (duck-typed; concept metrics skipped if not present):
  required:  predict_labels(imgs_tensor) -> np.ndarray[int]  (N,)
  optional:  predict_concepts(imgs_tensor) -> {factor_name: np.ndarray[int]}
  optional:  predict_labels_from_concepts({factor: np.ndarray[int]}) -> np.ndarray[int]

The LOCKED final test set is reachable ONLY through evaluate_final(), which
requires the explicit unlock token and records the access to the ledger. This
enforces the immutable rule: no final-test access before termination.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_spec as T
import data_access as D
import environments as ENV
import run_ledger as L
from _runtime import runtime_root

ROOT = runtime_root()
FINAL_UNLOCK_TOKEN = "RELEASE_FINAL_TEST"
CONCEPT_FACTORS = T.FACTOR_NAMES        # all 6 factors are concepts in the CBM


@torch.no_grad()
def _label_acc(model, idx, device, batch=1024):
    correct = tot = 0
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        x = D.images_tensor(b, device=device)
        pred = np.asarray(model.predict_labels(x)).reshape(-1)
        correct += int((pred == D.labels_of(b)).sum())
        tot += len(b)
    return correct / max(tot, 1)


@torch.no_grad()
def _concept_metrics(model, idx, device, batch=1024):
    """per-factor concept accuracy + concept->label intervention accuracy."""
    if not hasattr(model, "predict_concepts"):
        return None, None
    fac_correct = {f: 0 for f in CONCEPT_FACTORS}
    tot = 0
    interv_correct = None
    has_c2l = hasattr(model, "predict_labels_from_concepts")
    if has_c2l:
        interv_correct = 0
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        x = D.images_tensor(b, device=device)
        fac = D.factors_of(b)
        cpred = model.predict_concepts(x)
        for f in CONCEPT_FACTORS:
            if f in cpred:
                col = T.FACTOR_INDEX[f]
                fac_correct[f] += int((np.asarray(cpred[f]).reshape(-1) == fac[:, col]).sum())
        if has_c2l:
            gt = {f: fac[:, T.FACTOR_INDEX[f]] for f in CONCEPT_FACTORS}
            lab_pred = np.asarray(model.predict_labels_from_concepts(gt)).reshape(-1)
            interv_correct += int((lab_pred == D.labels_of(b)).sum())
        tot += len(b)
    concept_acc = {f: fac_correct[f] / max(tot, 1) for f in CONCEPT_FACTORS}
    interv_acc = (interv_correct / max(tot, 1)) if has_c2l else None
    return concept_acc, interv_acc


def evaluate(model, device="cuda", envs=None, include_concepts=True):
    """Full non-final evaluation. `envs`=None uses the whole regression suite."""
    ev = D.load_eval_sets()
    iid = _label_acc(model, ev["val_iid_biased"], device)
    bal = _label_acc(model, ev["val_balanced"], device)

    specs = ENV.load_suite() if envs is None else envs
    env_accs = {}
    for spec in specs:
        idx = ENV.materialize(spec)
        env_accs[spec.name] = _label_acc(model, idx, device)

    worst = min(env_accs.values()) if env_accs else None
    gap = (iid - worst) if worst is not None else None

    out = {
        "iid_biased_acc": round(iid, 4),
        "balanced_acc": round(bal, 4),
        "env_accs": {k: round(v, 4) for k, v in env_accs.items()},
        "worst_env_acc": round(worst, 4) if worst is not None else None,
        "robustness_gap": round(gap, 4) if gap is not None else None,
        "n_environments": len(env_accs),
    }
    if include_concepts:
        cacc, iacc = _concept_metrics(model, ev["val_balanced"], device)
        if cacc is not None:
            out["concept_acc"] = {k: round(v, 4) for k, v in cacc.items()}
        if iacc is not None:
            out["intervention_acc"] = round(iacc, 4)
    return out


def check_regressions(prev_env_accs, new_env_accs, tol=0.02):
    """Flag environments where a candidate regressed vs the champion."""
    regressions = {}
    for name, prev in (prev_env_accs or {}).items():
        if name in new_env_accs and new_env_accs[name] < prev - tol:
            regressions[name] = {"prev": prev, "new": new_env_accs[name],
                                 "drop": round(prev - new_env_accs[name], 4)}
    return regressions


# ---- LOCKED final test — gated single access at termination -----------------
def _test_final_environments(seed=12345, n_per_label=800):
    """Held-out battery materialised from the LOCKED test_final pool. Balanced +
    a spread of shifts, so the final number can't be gamed by one easy env."""
    S = np.load(ROOT / "protected" / "splits.npz")
    pool = S["test_final"]
    y = np.load(ROOT / "data" / "labels_y.npy")
    fi = D.factors_of(np.arange(T.N_IMAGES))
    rng = np.random.default_rng(seed)
    batteries = {}

    # balanced (shortcut-free)
    bal = []
    for lab in range(T.N_CLASSES):
        in_lab = pool[y[pool] == lab]
        bal.append(rng.choice(in_lab, size=min(n_per_label, len(in_lab)), replace=False))
    batteries["final_balanced"] = np.sort(np.concatenate(bal))

    # object-hue permutation and reverse (held-out shifts)
    obj = fi[:, T.FACTOR_INDEX["object_hue"]]
    for tag, pref_of in [
        ("final_obj_permute", {lab: int(p) for lab, p in
                               zip(range(T.N_CLASSES), rng.permutation(10)[:T.N_CLASSES])}),
        ("final_obj_reverse", {lab: (9 - lab) for lab in range(T.N_CLASSES)}),
    ]:
        pick = []
        for lab in range(T.N_CLASSES):
            in_lab = pool[y[pool] == lab]
            cell = in_lab[obj[in_lab] == pref_of[lab]]
            off = in_lab[obj[in_lab] != pref_of[lab]]
            npref = int(round(min(n_per_label, len(cell) / 0.95) * 0.95))
            npref = min(npref, len(cell))
            noff = min(n_per_label - npref, len(off))
            pick.append(np.concatenate([rng.choice(cell, npref, replace=False),
                                        rng.choice(off, noff, replace=False)]))
        batteries[tag] = np.sort(np.concatenate(pick))
    return batteries


def evaluate_final(model, unlock_token, device="cuda"):
    """Access the LOCKED test set. Only valid at termination."""
    if unlock_token != FINAL_UNLOCK_TOKEN:
        raise PermissionError("final test set is LOCKED; correct unlock token required")
    batteries = _test_final_environments()
    accs = {name: _label_acc(model, idx, device) for name, idx in batteries.items()}
    result = {
        "final_accs": {k: round(v, 4) for k, v in accs.items()},
        "final_worst_acc": round(min(accs.values()), 4),
        "final_balanced_acc": round(accs["final_balanced"], 4),
    }
    L.append("verification", {"event": "FINAL_TEST_UNLOCKED", "result": result})
    return result


if __name__ == "__main__":
    # smoke test with a trivial dummy model (predicts constant class 0)
    class Dummy:
        def predict_labels(self, x):
            return np.zeros(x.shape[0], dtype=np.int64)
    print("evaluate(dummy):", evaluate(Dummy(), device="cpu", include_concepts=False))
