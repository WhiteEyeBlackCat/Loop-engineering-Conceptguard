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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "protected"))
sys.path.insert(0, str(ROOT / "workspace" / "models"))
import task_spec as T
import data_access as D
from cbm import SequentialCBM, CBMHandle, CONCEPT_ORDER

Y2 = np.load(ROOT / "data" / "labels_y_v2.npy")     # v2 training labels (accessible)

DEFAULT_CFG = {
    "feat_dim": 256, "label_hidden": 128,
    # LEVER R5 (this round, persisted): restrict the label head to the CAUSAL
    # concepts (shape+scale) only. Diagnosis: y is a deterministic function of
    # (shape,scale) -> a shape+scale-only label head has a 1.0000 ceiling on both
    # biased_train and biased_val, so the iid gate (>=0.97) is safe now that the
    # causal-concept reads are perfect + hue-invariant (macro 1.0, stability 1.0).
    # The champion (all six -> label head) leaked object_hue: a pure object_hue
    # intervention flipped the label by up to 0.197 (mean 0.110), which is the
    # whole of nuisance_intervention_flip and caps protected_worst / worst_causal
    # / compound_shift on the hue-shifted environments. Dropping the four nuisance
    # concepts (object/floor/wall hue + orientation) from the label head removes
    # that shortcut STRUCTURALLY: the label can no longer depend on colour, so
    # nuisance_intervention_flip collapses toward 0 and the worst hue-shifted
    # environments rise, without touching iid (ceiling still 1.0).
    "label_concepts": ["shape", "scale"],           # was list(CONCEPT_ORDER)
    "epochs_concept": 28, "epochs_label": 6,        # LEVER: longer concept phase (was 12)
    "batch_size": 256, "lr": 1e-3, "seed": 0,
    # LEVER R4 (this round): hue-invariance consistency on the CAUSAL concepts.
    # 3D-Shapes is a full factorial, so for every training image we fetch its
    # EXACT hue-shifted counterfactual (randomise floor/wall/object_hue, keep
    # shape+scale+orientation) and (a) supervise shape+scale on that copy and
    # (b) pull its shape+scale distribution back onto the un-shifted copy. This
    # makes the encoder's causal-concept reads invariant to hue. It removes no
    # cue the label head uses (label_concepts is unchanged), so it cannot
    # regress any environment; it only makes shape/scale correct+stable in the
    # hue-shifted environments where the worst case lives.
    "hue_aug": {"weight": 1.0, "consistency": 1.0, "concepts": ["scale", "shape"]},
    "sample_weights": None,
    "rebalance_cells": True,   # LEVER R3: inverse-freq up-weight scarce (shape,scale) cells
}


def _hue_cf_indices(fac_np, rng):
    """Exact hue-shifted counterfactuals: randomise the three hue factors,
    keep shape/scale/orientation, map back to image indices (full factorial)."""
    cf = np.asarray(fac_np).copy()
    for hn in ("floor_hue", "wall_hue", "object_hue"):
        j = T.FACTOR_INDEX[hn]
        cf[:, j] = rng.integers(0, T.FACTOR_SIZES[j], size=len(cf))
    return np.asarray(T.factors_to_index(cf)).reshape(-1).astype(np.int64)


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
    hc = cfg.get("hue_aug")
    if hc:
        hc = {} if hc is True else dict(hc)
        hue_w = float(hc.get("weight", 1.0))
        hue_cons = float(hc.get("consistency", 1.0))
        hue_concepts = list(hc.get("concepts", ["scale", "shape"]))
    for ep in range(cfg["epochs_concept"]):
        for x, fac, _ in _batches(train_idx, cfg["batch_size"], device, rng, weights):
            lg = model.concept_logits(x)
            loss = sum(ce(lg[n], fac[:, T.FACTOR_INDEX[n]]) for n in CONCEPT_ORDER)
            if hc:
                # Exact hue-shifted counterfactual of THIS batch; shape+scale
                # ground truth is unchanged by a hue shift.
                cf_ii = _hue_cf_indices(fac.detach().cpu().numpy(), rng)
                xcf = D.images_tensor(cf_ii, device=device)
                lgcf = model.concept_logits(xcf)
                for n in hue_concepts:
                    # (a) supervise the causal concept under the shifted hue
                    loss = loss + hue_w * ce(lgcf[n], fac[:, T.FACTOR_INDEX[n]])
                    # (b) invariance: shifted read must match the un-shifted read
                    if hue_cons > 0:
                        loss = loss + hue_cons * F.kl_div(
                            F.log_softmax(lgcf[n], dim=1),
                            F.softmax(lg[n], dim=1).detach(),
                            reduction="batchmean")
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
