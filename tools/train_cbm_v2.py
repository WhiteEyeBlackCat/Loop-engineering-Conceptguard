"""
NAIVE v2 trainer (benchmark v2). The Maker edits THIS (and cbm.py) to fix the
model. Naive start: the label head sees ALL six concepts (so it CAN take the
easy nuisance shortcuts) and there is no augmentation. Trains to predict the v2
label y = data/labels_y_v2.npy (a hard non-separable shape-scale composition —
the Maker is not told the rule, only given the labels).
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "protected"))
sys.path.insert(0, str(ROOT / "workspace" / "models"))
import task_spec as T
import data_access as D
from cbm import SequentialCBM, CBMHandle, CONCEPT_ORDER

Y2 = np.load(ROOT / "data" / "labels_y_v2.npy")     # v2 training labels (accessible)

DEFAULT_CFG = {
    "feat_dim": 256, "label_hidden": 128,
    "label_concepts": list(CONCEPT_ORDER),          # NAIVE: all six concepts -> label head
    "epochs_concept": 28, "epochs_label": 6,        # LEVER: longer concept phase (was 12)
    "batch_size": 256, "lr": 1e-3, "seed": 0,
    "hue_aug": False, "sample_weights": None,
    "rebalance_cells": True,   # LEVER R3: inverse-freq up-weight scarce (shape,scale) cells
}


def _batches(idx, bs, device, rng, weights=None):
    if weights is not None:
        p = weights / weights.sum()
        idx = rng.choice(idx, size=len(idx), replace=True, p=p)
    order = rng.permutation(len(idx))
    for s in range(0, len(idx), bs):
        b = idx[order[s:s + bs]]
        x = D.images_tensor(b, device=device)
        fac = torch.from_numpy(D.factors_of(b).astype(np.int64)).to(device)
        y = torch.from_numpy(Y2[b].astype(np.int64)).to(device)
        yield x, fac, y


def train_v2(train_idx, cfg=None, out_ckpt=None, device="cuda", log=print):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    rng = np.random.default_rng(cfg["seed"]); torch.manual_seed(cfg["seed"])
    train_idx = np.asarray(train_idx)
    model = SequentialCBM(feat_dim=cfg["feat_dim"], label_hidden=cfg["label_hidden"],
                          label_concepts=cfg["label_concepts"]).to(device)
    ce = nn.CrossEntropyLoss()
    weights = None
    if cfg.get("sample_weights") is not None:
        weights = np.asarray(cfg["sample_weights"], dtype=np.float64)
    elif cfg.get("rebalance_cells"):
        fac = D.factors_of(train_idx)
        cell = fac[:, T.FACTOR_INDEX["shape"]] * 8 + fac[:, T.FACTOR_INDEX["scale"]]
        cnt = np.bincount(cell, minlength=32).astype(float)
        weights = np.maximum(1.0, cnt[cnt > 0].mean() / np.clip(cnt[cell], 1, None))

    # phase 1: image -> concepts
    # LEVER (one file, one hypothesis): the scale concept head is UNDERFIT
    # (linearly decodable from the encoder at ~0.958 but the trained head only
    # reaches ~0.84, dragging causal_concept_macro / worst_causal_group down).
    # A longer, cosine-decayed concept phase drives the underfit scale (and
    # shape) heads toward their linear ceiling. This only makes the concept
    # predictions MORE accurate -- it removes no cue the label head relies on,
    # so it cannot regress any environment; the label phase below is untouched.
    opt = torch.optim.Adam(list(model.encoder.parameters()) +
                           list(model.concept_heads.parameters()), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["epochs_concept"], eta_min=cfg["lr"] * 0.02)
    for ep in range(cfg["epochs_concept"]):
        for x, fac, _ in _batches(train_idx, cfg["batch_size"], device, rng, weights):
            lg = model.concept_logits(x)
            loss = sum(ce(lg[n], fac[:, T.FACTOR_INDEX[n]]) for n in CONCEPT_ORDER)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    # phase 2: concepts -> label
    for p in model.encoder.parameters(): p.requires_grad_(False)
    for p in model.concept_heads.parameters(): p.requires_grad_(False)
    opt = torch.optim.Adam(model.label_head.parameters(), lr=cfg["lr"])
    acc = 0.0
    for ep in range(cfg["epochs_label"]):
        c = n = 0
        for x, _, y in _batches(train_idx, cfg["batch_size"], device, rng, weights):
            with torch.no_grad():
                vec = model.label_concept_vec(model.concept_logits(x))
            out = model.label_from_concept_vec(vec)
            loss = ce(out, y); opt.zero_grad(); loss.backward(); opt.step()
            c += int((out.argmax(1) == y).sum()); n += len(y)
        acc = c / n
    handle = CBMHandle(model, device=device)
    if out_ckpt:
        Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True); handle.save(out_ckpt)
    return handle, {"train_acc": round(acc, 4), "cfg": cfg, "checkpoint": str(out_ckpt)}


def train_candidate_v2(train_spec, out_ckpt, device="cuda", charge_budget=True):
    """Train one v2 candidate (charges an experiment slot)."""
    import budget_tracker as B
    f = train_spec.get("train_idx_file", str(ROOT / "data" / "biased_train_v2.npz"))
    d = np.load(f); train_idx = d["idx"] if "idx" in d else d[d.files[0]]
    cfg = train_spec.get("cfg", {})
    exp = train_spec.get("id", f"v2_cand_{int(time.time())}")

    def _run():
        return train_v2(train_idx, cfg=cfg, out_ckpt=out_ckpt, device=device, log=lambda *a: None)
    if charge_budget:
        with B.track(exp, note=train_spec.get("note", "v2 candidate")):
            h, s = _run()
    else:
        h, s = _run()
    s["experiment_id"] = exp
    return s


if __name__ == "__main__":
    idx = np.load(ROOT / "data" / "biased_train_v2.npz")["idx"][:2000]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    h, s = train_v2(idx, cfg={"epochs_concept": 1, "epochs_label": 1}, device=dev)
    print("smoke:", s["train_acc"])
