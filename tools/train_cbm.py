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
    # --- Round 3: close the concept-head UNDERFIT gap ---
    # Diagnosis: intervention_acc=1.0 (label head perfect on true concepts), so
    # all worst-env error is shape/scale MISREADS. worst-env label acc
    # (~0.792) ~= shape_acc(0.845) * scale_bin_acc(0.939): shape is the
    # bottleneck. A linear probe decodes shape from the FROZEN encoder features
    # at 0.98 and scale at 0.95, yet the trained (linear) shape head reaches
    # only 0.879 on balanced (~10pt underfit gap) while the hue-shift drop is
    # only ~3pt (0.879->0.845). So the residual is dominated by concept-head
    # underfitting, NOT hue entanglement. Fix: train the concept phase much
    # longer with a cosine LR decay so the shape/scale heads actually reach the
    # linearly-available ceiling, keeping the R2 hue-invariance term on so the
    # extra capacity does not re-latch onto the (95%-correlated) object_hue.
    "epochs_concept": 14, "epochs_label": 6,
    "lr_schedule": "cosine",   # cosine-anneal the concept-phase LR to ~0
    "batch_size": 256, "lr": 1e-3, "seed": 0,
    # --- Round 2: hue-invariance for the task-relevant concepts ---
    # Diagnosis: label head is perfect given correct concepts (intervention=1.0);
    # residual worst-env error is dominated by shape (~0.75) / scale (~0.68)
    # concept accuracy collapsing under hue-permuted environments, while
    # object_hue is ~perfectly linearly decodable from the encoder features
    # (probe 0.99). The encoder's shape/scale mapping is entangled with colour.
    # Fix: during concept training, also predict shape+scale on a randomly
    # hue-rotated copy of each image against the SAME shape/scale labels. A
    # luminance-preserving hue rotation changes all three hue factors while
    # leaving shape/scale/orientation geometry untouched, so this directly
    # penalises hue-dependence of the shape/scale concepts (invariance loss).
    "hue_aug": True,            # enable the hue-invariance consistency loss
    "hue_aug_weight": 1.0,      # weight of the shape+scale invariance term
    "hue_aug_concepts": ["shape", "scale"],  # task-relevant concepts to make hue-invariant
}


def _hue_rotation(x, rng):
    """Apply an independent luminance-preserving hue rotation to each image.

    x: (N,3,H,W) float in [0,1]. Returns a hue-rotated copy in [0,1]. Uses the
    standard NTSC-luma hue-rotation matrix (Buzz), which rotates chroma about
    the grey axis by a random angle per image -> colour changes, geometry does
    not. This is exactly the nuisance the worst-env (hue-permute) test applies.
    """
    n = x.shape[0]
    theta = torch.as_tensor(rng.uniform(0.0, 2.0 * np.pi, size=n),
                            dtype=x.dtype, device=x.device)
    U = torch.cos(theta); W = torch.sin(theta); one = torch.ones_like(U)
    r0 = torch.stack([0.299 + 0.701 * U + 0.168 * W,
                      0.587 - 0.587 * U + 0.330 * W,
                      0.114 - 0.114 * U - 0.497 * W], dim=1)
    r1 = torch.stack([0.299 - 0.299 * U - 0.328 * W,
                      0.587 + 0.413 * U + 0.035 * W,
                      0.114 - 0.114 * U + 0.292 * W], dim=1)
    r2 = torch.stack([0.299 - 0.300 * U + 1.250 * W,
                      0.587 - 0.588 * U - 1.050 * W,
                      0.114 + 0.886 * U - 0.203 * W], dim=1)
    M = torch.stack([r0, r1, r2], dim=1) * one[:, None, None]   # (N,3,3)
    out = torch.einsum("nij,njhw->nihw", M, x)
    return out.clamp(0.0, 1.0)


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
    sched = None
    if cfg.get("lr_schedule") == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, cfg["epochs_concept"]))
    hue_aug = bool(cfg.get("hue_aug", False))
    hue_w = float(cfg.get("hue_aug_weight", 1.0))
    inv_concepts = list(cfg.get("hue_aug_concepts", ["shape", "scale"]))
    for ep in range(cfg["epochs_concept"]):
        model.train(); tot = 0.0; inv_tot = 0.0; nb = 0
        for x, fac, _ in _batches(train_idx, cfg["batch_size"], device, rng):
            logits = model.concept_logits(x)
            # Standard multi-task concept loss on the original (colour-correct) image.
            loss = sum(ce(logits[n], fac[:, T.FACTOR_INDEX[n]]) for n in CONCEPT_ORDER)
            if hue_aug:
                # Hue-invariance: predict the task-relevant concepts on a randomly
                # hue-rotated copy against the SAME labels. Geometry (shape/scale)
                # is unchanged by the rotation, so this term is minimised only when
                # the shape/scale concepts are invariant to object/floor/wall hue.
                x_aug = _hue_rotation(x, rng)
                logits_aug = model.concept_logits(x_aug)
                inv = sum(ce(logits_aug[n], fac[:, T.FACTOR_INDEX[n]]) for n in inv_concepts)
                loss = loss + hue_w * inv
                inv_tot += float(inv)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        if sched is not None:
            sched.step()
        log(f"[concept] epoch {ep+1}/{cfg['epochs_concept']} loss {tot/nb:.4f} "
            f"inv {inv_tot/nb:.4f}")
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
