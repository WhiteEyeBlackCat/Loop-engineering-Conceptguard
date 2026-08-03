"""
Sequential-CBM trainer (a research tool / 'Skill' the Maker can reuse & extend).

train_sequential_cbm(train_idx, cfg, out_ckpt) trains:
  Phase 1  image -> concepts  (encoder + 6 concept heads, multi-task CE)
  Phase 2  concepts -> label  (freeze concept model, train label head on the
           frozen model's concept probabilities)  <- classic sequential CBM.

Returns training stats. Charges nothing itself; the caller wraps it in
budget_tracker.track() so a training run consumes one experiment slot.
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

DEFAULT_CFG = {
    "feat_dim": 256, "label_hidden": 128,
    "epochs_concept": 4, "epochs_label": 4,
    "batch_size": 256, "lr": 1e-3, "seed": 0,
}


def _batches(idx, bs, device, rng):
    order = rng.permutation(len(idx))
    for s in range(0, len(idx), bs):
        b = idx[order[s:s + bs]]
        x = D.images_tensor(b, device=device)
        fac = torch.from_numpy(D.factors_of(b).astype(np.int64)).to(device)  # (n,6)
        y = torch.from_numpy(D.labels_of(b)).to(device)
        yield x, fac, y


def train_sequential_cbm(train_idx, cfg=None, out_ckpt=None, device="cuda", log=print):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    train_idx = np.asarray(train_idx)
    model = SequentialCBM(feat_dim=cfg["feat_dim"], label_hidden=cfg["label_hidden"]).to(device)
    ce = nn.CrossEntropyLoss()
    stats = {"cfg": cfg, "n_train": int(len(train_idx))}

    # ---- Phase 1: image -> concepts ----------------------------------------
    opt = torch.optim.Adam(list(model.encoder.parameters()) +
                           list(model.concept_heads.parameters()), lr=cfg["lr"])
    for ep in range(cfg["epochs_concept"]):
        model.train(); tot = 0.0; nb = 0
        for x, fac, _ in _batches(train_idx, cfg["batch_size"], device, rng):
            logits = model.concept_logits(x)
            loss = sum(ce(logits[n], fac[:, T.FACTOR_INDEX[n]]) for n in CONCEPT_ORDER)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        log(f"[concept] epoch {ep+1}/{cfg['epochs_concept']} loss {tot/nb:.4f}")
    stats["concept_final_loss"] = tot / nb

    # ---- Phase 2: concepts -> label (freeze concept model) -----------------
    for p in model.encoder.parameters(): p.requires_grad_(False)
    for p in model.concept_heads.parameters(): p.requires_grad_(False)
    opt = torch.optim.Adam(model.label_head.parameters(), lr=cfg["lr"])
    for ep in range(cfg["epochs_label"]):
        model.train(); tot = 0.0; nb = 0; correct = 0; seen = 0
        for x, _, y in _batches(train_idx, cfg["batch_size"], device, rng):
            with torch.no_grad():
                # Feed ONLY task-relevant concept probs (shape, scale) to the
                # label head so it cannot latch onto the object_hue shortcut.
                vec = model.label_concept_vec(model.concept_logits(x))
            out = model.label_from_concept_vec(vec)
            loss = ce(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
            correct += int((out.argmax(1) == y).sum()); seen += len(y)
        log(f"[label]   epoch {ep+1}/{cfg['epochs_label']} loss {tot/nb:.4f} "
            f"train_acc {correct/seen:.4f}")
    stats["label_final_loss"] = tot / nb
    stats["train_acc"] = correct / seen

    handle = CBMHandle(model, device=device)
    if out_ckpt is not None:
        Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
        handle.save(out_ckpt)
        stats["checkpoint"] = str(out_ckpt)
    return handle, stats


if __name__ == "__main__":
    # tiny smoke run on a 2k slice, cpu-safe
    idx = np.load(ROOT / "data" / "biased_train_v0.npz")["idx"][:2000]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    h, s = train_sequential_cbm(idx, cfg={"epochs_concept": 1, "epochs_label": 1},
                                device=dev)
    print("smoke stats:", {k: v for k, v in s.items() if k != "cfg"},
          f"({time.time()-t0:.1f}s on {dev})")
