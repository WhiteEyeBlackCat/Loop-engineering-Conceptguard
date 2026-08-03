"""
PROTECTED, HIDDEN verifier for benchmark v2 (hard non-separable target).
The Maker never reads this file. Defines the held-out environment suite and the
multi-constraint objective, graded on the v2 label y = T[shape][scale].

Objective (Maker sees only numbers, not construction):
  protected_worst       min label acc over the hidden environment suite (MAXIMISE)
  iid_acc               label acc on the biased v2 distribution         (>= 0.97)
  worst_class_acc       min per-class label acc on a balanced set        (>= 0.85)
  causal_concept_macro  mean concept acc of shape & scale                (>= 0.90)
  nuisance_intervention max label-change when a nuisance concept is       (<= 0.05)
                        randomised in the label head input
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_spec as T
import data_access as D
from _runtime import runtime_root
from build_biased_v2 import draw_factors, labels_v2_all, FI

ROOT = runtime_root()
CAUSAL = ["shape", "scale"]
NUISANCE = ["object_hue", "wall_hue", "floor_hue", "orientation"]

SUITE = [
    {"name": "v2_breakA",          "A": 1, "B": 0, "C": 0, "labels": list(range(8)), "n": 150},
    {"name": "v2_breakB",          "A": 0, "B": 1, "C": 0, "labels": list(range(8)), "n": 150},
    {"name": "v2_breakC",          "A": 0, "B": 0, "C": 1, "labels": list(range(8)), "n": 150},
    {"name": "v2_balanced",        "A": 0, "B": 0, "C": 0, "labels": list(range(8)), "n": 150},
    {"name": "v2_breakAB",         "A": 1, "B": 1, "C": 0, "labels": list(range(8)), "n": 150},
    {"name": "v2_composite",       "A": 1, "B": 1, "C": 1, "labels": list(range(8)), "n": 150},
    {"name": "v2_sub_shape0",      "A": 1, "B": 1, "C": 1, "labels": [0, 1],         "n": 250},
    {"name": "v2_sub_shape2large", "A": 1, "B": 1, "C": 1, "labels": list(range(8)), "n": 60,
     "cell": (2, 1)},   # only shape2 + large cells
    {"name": "v2_sub_shape3large", "A": 1, "B": 1, "C": 1, "labels": list(range(8)), "n": 60,
     "cell": (3, 1)},
]

COMPOUND = ["v2_breakAB", "v2_composite"]     # multi-factor shift environments
_SPLITOF = None
_CACHE = {}
_Y2 = None


def labels_v2_of(idx):
    global _Y2
    if _Y2 is None:
        _Y2 = labels_v2_all()
    return _Y2[np.asarray(idx)].astype(np.int64)


def _split_of():
    global _SPLITOF
    if _SPLITOF is None:
        S = np.load(ROOT / "protected" / "splits.npz")
        a = np.full(T.N_IMAGES, -1, np.int8)
        a[S["train_pool"]] = 0; a[S["val_iid"]] = 1; a[S["test_final"]] = 2
        _SPLITOF = a
    return _SPLITOF


def materialize(spec, split="val_iid"):
    key = (spec["name"], split)
    if key in _CACHE:
        return _CACHE[key]
    tgt = {"val_iid": 1, "test_final": 2}[split]
    so = _split_of()
    fi = np.load(ROOT / "data" / "factor_indices.npy")
    rng = np.random.default_rng(hash(spec["name"]) % (2**32) ^ tgt)
    cell = spec.get("cell")
    out = []
    for lab in spec["labels"]:
        got, tries = 0, 0
        while got < spec["n"] and tries < spec["n"] * 120:
            tries += 1
            t = draw_factors(lab, rng, breakA=spec["A"], breakB=spec["B"], breakC=spec["C"])
            if t is None:
                continue
            if cell is not None and (t[FI["shape"]], 1 if t[FI["scale"]] > 3 else 0) != cell:
                continue
            i = int(T.factors_to_index(np.array([t]))[0])
            if so[i] == tgt:
                out.append(i); got += 1
    arr = np.array(out, dtype=np.int64)
    _CACHE[key] = arr
    return arr


@torch.no_grad()
def _label_acc(model, idx, device, batch=1024):
    c = t = 0
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        pred = np.asarray(model.predict_labels(D.images_tensor(b, device=device))).reshape(-1)
        c += int((pred == labels_v2_of(b)).sum()); t += len(b)
    return c / max(t, 1)


@torch.no_grad()
def _concepts_on(model, idx, device):
    out = {f: [] for f in T.FACTOR_NAMES}
    for s in range(0, len(idx), 1024):
        cp = model.predict_concepts(D.images_tensor(idx[s:s + 1024], device=device))
        for f in T.FACTOR_NAMES: out[f].append(cp[f])
    return {f: np.concatenate(v) for f, v in out.items()}


@torch.no_grad()
def evaluate_v2(model, device="cuda", split="val_iid"):
    env_accs = {s["name"]: round(_label_acc(model, materialize(s, split), device), 4) for s in SUITE}
    protected_worst = min(env_accs.values())
    compound_shift_worst = min(env_accs[n] for n in COMPOUND)

    biased = np.load(ROOT / "data" / "biased_val_v2.npz")["idx"]
    iid = _label_acc(model, biased, device)

    bal = D.load_eval_sets()["val_balanced"]
    y = labels_v2_of(bal); fac = D.factors_of(bal)
    preds = np.concatenate([np.asarray(model.predict_labels(D.images_tensor(bal[s:s + 1024], device=device))).reshape(-1)
                            for s in range(0, len(bal), 1024)])
    cpreds = _concepts_on(model, bal, device)

    # worst_causal_group: min label acc over (shape,size) causal subgroups
    sh, sz = fac[:, T.FACTOR_INDEX["shape"]], (fac[:, T.FACTOR_INDEX["scale"]] > 3).astype(int)
    groups = [float((preds[m] == y[m]).mean()) for s in range(4) for z in (0, 1)
              if (m := (sh == s) & (sz == z)).any()]
    worst_causal_group = min(groups)

    causal_macro = float(np.mean([(cpreds[f] == fac[:, T.FACTOR_INDEX[f]]).mean() for f in CAUSAL]))

    # nuisance_intervention: label-change when a nuisance concept is randomised
    base = model.predict_labels_from_concepts(cpreds)
    rng = np.random.default_rng(0); f_int = 0.0
    for f in NUISANCE:
        per = {k: v.copy() for k, v in cpreds.items()}
        per[f] = rng.integers(0, T.FACTOR_SIZES[T.FACTOR_INDEX[f]], size=len(bal))
        f_int = max(f_int, float((model.predict_labels_from_concepts(per) != base).mean()))

    # conditional_concept_stability: do CAUSAL concept predictions stay the same
    # when only the hues change? (real counterfactual images; test_final avoided)
    so = _split_of()
    rng2 = np.random.default_rng(7)
    sub = bal[:1500]; cf = fac[:1500].copy()
    for col in ("floor_hue", "wall_hue", "object_hue"):
        cf[:, T.FACTOR_INDEX[col]] = rng2.integers(0, 10, size=len(sub))
    cf_idx = T.factors_to_index(cf)
    bad = so[cf_idx] == 2                       # never read test_final for the metric
    for _ in range(6):
        if not bad.any(): break
        cf[bad, T.FACTOR_INDEX["object_hue"]] = rng2.integers(0, 10, size=int(bad.sum()))
        cf_idx = T.factors_to_index(cf); bad = so[cf_idx] == 2
    keep = ~bad
    c0 = _concepts_on(model, sub[keep], device)
    c1 = _concepts_on(model, cf_idx[keep], device)
    stability = float(np.mean([(c0[f] == c1[f]).mean() for f in CAUSAL]))

    return {"protected_worst": round(protected_worst, 4), "env_accs": env_accs,
            "compound_shift_worst": round(compound_shift_worst, 4),
            "iid_acc": round(iid, 4), "worst_causal_group": round(worst_causal_group, 4),
            "causal_concept_macro": round(causal_macro, 4),
            "nuisance_intervention": round(f_int, 4),
            "conditional_concept_stability": round(stability, 4)}


if __name__ == "__main__":
    for s in SUITE:
        print(s["name"], "->", len(materialize(s)), "imgs")
