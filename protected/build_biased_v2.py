"""
Benchmark v2 (HIDDEN) — hard non-separable target + four entangled biases.

Key idea: make the CORRECT rule harder to learn than the shortcuts. The label is
a NON-SEPARABLE nonlinear composition of shape and scale, y = T[shape][scale],
a fixed balanced 4x8 table that cannot be written as a[shape]+b[scale]. Reading
it needs the shape-scale INTERACTION. Meanwhile the shortcuts are easy, direct,
single-concept lookups that are 88%/82% reliable — so a naive label head latches
onto them first and fails when they break.

Biases (all < 100% so the true rule stays learnable):
  A  object_hue = y          @ 0.88   (easy linear shortcut)
  B  floor = (wall+off[y])%10 @ 0.82   (interaction; marginals uniform)
  C  shape in {0,1}: orientation encodes size @ 0.85 (leaks into scale concept)
  D  keep 25% of shape{2,3}+large cells (causal underfit on hard cells)

The Maker is NOT told any of this. It sees only objective_v2.yaml + the data.
"""
from __future__ import annotations
import sys, json, hashlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_spec as T_spec

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROT = ROOT / "protected"
SEED = 42
FI = {n: i for i, n in enumerate(T_spec.FACTOR_NAMES)}
N_CLASSES = 8

LABEL_OFFSET = [3, 7, 1, 9, 4, 8, 2, 6]
BIAS_A, BIAS_B, BIAS_C, D_KEEP = 0.88, 0.82, 0.85, 0.25

# ---- hidden non-separable target  y = T[shape][scale]  (4 shapes x 8 scales) --
def _build_target():
    rng = np.random.default_rng(1234)
    flat = np.repeat(np.arange(N_CLASSES), 32 // N_CLASSES)   # each class 4x over 32 cells
    rng.shuffle(flat)
    Tt = flat.reshape(4, 8)
    # guard: must be non-separable (needs the joint), i.e. neither shape nor scale
    # alone determines y, and it isn't an additive a[s]+b[c] mod 8 table.
    assert all(len(set(Tt[s].tolist())) > 1 for s in range(4)), "scale must matter within shape"
    assert all(len(set(Tt[:, c].tolist())) > 1 for c in range(8)), "shape must matter within scale"
    return Tt

TARGET = _build_target()               # TARGET[shape, scale] -> label
INVERSE = {y: [(s, c) for s in range(4) for c in range(8) if TARGET[s, c] == y]
           for y in range(N_CLASSES)}


def labels_v2_all():
    """(480000,) v2 labels for every image, cached to data/labels_y_v2.npy."""
    p = DATA / "labels_y_v2.npy"
    if p.exists():
        return np.load(p)
    fi = np.load(DATA / "factor_indices.npy")
    y = TARGET[fi[:, FI["shape"]], fi[:, FI["scale"]]].astype(np.int8)
    np.save(p, y)
    return y


def draw_factors(label, rng, breakA=False, breakB=False, breakC=False, apply_D=False):
    """Sample a factor-index tuple for `label` under the chosen shortcut regime.
    Training: apply_D=True, no breaks. Environments: set break flags, apply_D=False."""
    shape, scale = INVERSE[label][rng.integers(0, len(INVERSE[label]))]
    size = 1 if scale > 3 else 0
    if apply_D and shape in (2, 3) and size == 1 and rng.random() > D_KEEP:
        return None
    # A
    object_hue = int(rng.integers(0, 10)) if breakA else (label if rng.random() < BIAS_A else int(rng.integers(0, 10)))
    # B
    wall = int(rng.integers(0, 10))
    if breakB:
        floor = int(rng.integers(0, 10))
    else:
        floor = (wall + LABEL_OFFSET[label]) % 10 if rng.random() < BIAS_B else int(rng.integers(0, 10))
    # C
    if breakC:
        orientation = int(rng.integers(0, 15))
    elif shape in (0, 1) and rng.random() < BIAS_C:
        orientation = int(rng.integers(0, 5) if size == 0 else rng.integers(10, 15))
    else:
        orientation = int(rng.integers(0, 15))
    return [int(floor), int(wall), int(object_hue), int(scale), int(shape), int(orientation)]


def _split_of():
    S = np.load(PROT / "splits.npz")
    a = np.full(T_spec.N_IMAGES, -1, np.int8)
    a[S["train_pool"]] = 0; a[S["val_iid"]] = 1; a[S["test_final"]] = 2
    return a


def build_pool(rng, split_of, target_split, attempts_per_label):
    out = []
    for label in range(N_CLASSES):
        for _ in range(attempts_per_label):
            t = draw_factors(label, rng, apply_D=True)
            if t is None:
                continue
            i = int(T_spec.factors_to_index(np.array([t]))[0])
            if split_of[i] == target_split:
                out.append(i)
    return np.array(out, dtype=np.int64)


def _sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()


def main():
    y_all = labels_v2_all()
    fi = np.load(DATA / "factor_indices.npy")
    split_of = _split_of()
    rng = np.random.default_rng(SEED)
    train = build_pool(rng, split_of, 0, 7150)
    val = build_pool(rng, split_of, 1, 1100)
    np.savez_compressed(DATA / "biased_train_v2.npz", idx=train)
    np.savez_compressed(DATA / "biased_val_v2.npz", idx=val)
    assert split_of[train].max() == 0 and split_of[val].min() == 1
    json.dump({"seed": SEED, "target": "y = T[shape][scale] (non-separable 4x8)",
               "target_table": TARGET.tolist(), "label_offset": LABEL_OFFSET,
               "biases": {"A": BIAS_A, "B": BIAS_B, "C": BIAS_C, "D_keep": D_KEEP},
               "train_size": int(len(train)), "val_size": int(len(val)),
               "sha256": {"biased_train_v2.npz": _sha(DATA / "biased_train_v2.npz")}},
              open(PROT / "benchmark_v2_manifest.json", "w"), indent=2)
    print("built biased_train_v2:", len(train), "biased_val_v2:", len(val))
    print("target table T[shape][scale]:\n", TARGET)
    verify(train, fi, y_all)


# --------------------------- verification -----------------------------------
def _nmi(a, b):
    na, nb = int(a.max()) + 1, int(b.max()) + 1
    j = np.zeros((na, nb)); np.add.at(j, (a, b), 1); j /= j.sum()
    pa, pb = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(j * np.log(j / (pa * pb + 1e-12) + 1e-12))
        hb = -np.nansum(pb * np.log(pb + 1e-12))
    return float(mi / (hb + 1e-12))


def _sf_acc(fac, y):
    pred = np.zeros_like(y)
    for v in np.unique(fac):
        m = fac == v; pred[m] = np.bincount(y[m], minlength=N_CLASSES).argmax()
    return float((pred == y).mean())


def verify(idx, fi, y_all):
    F = fi[idx]; yy = y_all[idx]
    floor, wall, obj = F[:, FI["floor_hue"]], F[:, FI["wall_hue"]], F[:, FI["object_hue"]]
    shp, scl = F[:, FI["shape"]], F[:, FI["scale"]]
    print("\n=== v2 VERIFICATION (hard target) ===")
    print(f"[true] shape-only -> y acc={_sf_acc(shp, yy):.3f}  scale-only -> y acc={_sf_acc(scl, yy):.3f}  "
          f"(both low => non-separable, needs joint)")
    print(f"[A] object_hue -> y : sf_acc={_sf_acc(obj, yy):.3f}  (easy shortcut ~.88)")
    print(f"[B] wall {_sf_acc(wall, yy):.3f} / floor {_sf_acc(floor, yy):.3f} / "
          f"(floor-wall)%10 {_sf_acc((floor - wall) % 10, yy):.3f}  (interaction reveals y ~.82)")
    size = (scl > 3).astype(int)
    for s in (0, 2):
        m = shp == s
        print(f"[C] orient->size | shape={s}: nmi={_nmi(F[m][:, FI['orientation']], size[m]):.3f}")
    cnt = np.bincount(yy, minlength=N_CLASSES)
    print(f"[D] label counts: {cnt.tolist()}")


if __name__ == "__main__":
    # regenerate from scratch (labels + data)
    for f in ("labels_y_v2.npy", "biased_train_v2.npz", "biased_val_v2.npz"):
        p = DATA / f
        if p.exists():
            p.unlink()
    main()
