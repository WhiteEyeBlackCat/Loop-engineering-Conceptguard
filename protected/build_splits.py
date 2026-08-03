"""
Build the PROTECTED, reproducible data foundation. Run once.

Produces (all under repo root):
  data/factor_indices.npy        (480000,6) int8   derived integer factor idx
  data/labels_y.npy              (480000,)  int8    task label y=f(shape,scale)
  protected/splits.npz           identity partition: train_pool/val_iid/test_final
  protected/eval_sets.npz        FIXED evaluator sets (biased IID val, balanced val)
  data/biased_train_v0.npz       initial biased training index list (baseline input)
  protected/split_manifest.json  metadata: seed, ratios, counts, bias spec, sha256

Design (seed=42):
  * Identity partition of all 480k unique factor-combinations into
    train_pool 70% / val_iid 15% / test_final 15% (disjoint -> no leakage).
  * Biased distribution: P(object_hue = pref(y) | y) = 0.95, where pref(y)=y
    for y in 0..7. The remaining 5% spread uniformly over the other 9 hues.
    Injected identically into biased_train_v0 (from train_pool) and the
    evaluator's biased IID val set (from val_iid). Labels kept balanced so
    object_hue is the ONLY strong shortcut.
  * test_final indices are LOCKED; their distribution is materialised only by
    the evaluator at termination (immutable rule: no final-test access before).
"""
from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
import numpy as np
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_spec as T

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROT = ROOT / "protected"

SEED = 42
RATIOS = {"train_pool": 0.70, "val_iid": 0.15, "test_final": 0.15}
BIAS_STRENGTH = 0.99                 # P(object_hue == pref(y) | y)
N_PER_LABEL_TRAIN = 4000             # -> 32k biased training images
N_PER_LABEL_VAL = 600               # -> 4.8k biased IID val images
N_PER_LABEL_BAL = 400               # -> 3.2k balanced val (concept eval)
PREF_HUE = {y: y for y in range(T.N_CLASSES)}   # label y -> preferred object_hue


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_factor_indices():
    fi_path = DATA / "factor_indices.npy"
    y_path = DATA / "labels_y.npy"
    if fi_path.exists() and y_path.exists():
        return np.load(fi_path), np.load(y_path)
    print("[derive] reading raw labels from 3dshapes.h5 ...")
    with h5py.File(DATA / "3dshapes.h5", "r") as f:
        raw = f["labels"][:]                       # (480000,6) float64
    fi = T.raw_labels_to_factor_indices(raw).astype(np.int8)
    y = T.make_label(fi[:, T.FACTOR_INDEX["shape"]],
                     fi[:, T.FACTOR_INDEX["scale"]]).astype(np.int8)
    np.save(fi_path, fi)
    np.save(y_path, y)
    print(f"[derive] wrote {fi_path.name} {fi.shape}, {y_path.name} {y.shape}")
    return fi, y


def biased_sample(rng, pool_idx, fi, y, n_per_label, strength):
    """Return an index array with P(obj_hue==pref(y)|y)=strength, labels balanced."""
    obj = fi[:, T.FACTOR_INDEX["object_hue"]]
    chosen = []
    for lab in range(T.N_CLASSES):
        pref = PREF_HUE[lab]
        in_lab = pool_idx[y[pool_idx] == lab]
        pref_cell = in_lab[obj[in_lab] == pref]
        off_cell = in_lab[obj[in_lab] != pref]
        n_pref = int(round(n_per_label * strength))
        n_off = n_per_label - n_pref
        assert len(pref_cell) >= n_pref, f"lab {lab}: need {n_pref} pref, have {len(pref_cell)}"
        assert len(off_cell) >= n_off, f"lab {lab}: need {n_off} off, have {len(off_cell)}"
        take_pref = rng.choice(pref_cell, size=n_pref, replace=False)
        take_off = rng.choice(off_cell, size=n_off, replace=False)
        chosen.append(np.concatenate([take_pref, take_off]))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return np.sort(out)   # sorted for reproducible checksum; loader shuffles


def balanced_sample(rng, pool_idx, y, n_per_label):
    """Label-balanced, object_hue-uniform sample (no shortcut) for concept eval."""
    chosen = []
    for lab in range(T.N_CLASSES):
        in_lab = pool_idx[y[pool_idx] == lab]
        chosen.append(rng.choice(in_lab, size=n_per_label, replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return np.sort(out)


def main():
    fi, y = derive_factor_indices()
    rng = np.random.default_rng(SEED)

    # ---- identity partition -------------------------------------------------
    perm = rng.permutation(T.N_IMAGES)
    n_tr = int(RATIOS["train_pool"] * T.N_IMAGES)
    n_va = int(RATIOS["val_iid"] * T.N_IMAGES)
    train_pool = np.sort(perm[:n_tr])
    val_iid = np.sort(perm[n_tr:n_tr + n_va])
    test_final = np.sort(perm[n_tr + n_va:])
    assert len(set(train_pool) & set(val_iid)) == 0
    assert len(set(train_pool) & set(test_final)) == 0
    assert len(set(val_iid) & set(test_final)) == 0
    np.savez_compressed(PROT / "splits.npz",
                        train_pool=train_pool, val_iid=val_iid, test_final=test_final)

    # ---- biased train v0 + evaluator fixed sets -----------------------------
    biased_train = biased_sample(rng, train_pool, fi, y, N_PER_LABEL_TRAIN, BIAS_STRENGTH)
    np.savez_compressed(DATA / "biased_train_v0.npz", idx=biased_train)

    val_biased = biased_sample(rng, val_iid, fi, y, N_PER_LABEL_VAL, BIAS_STRENGTH)
    val_balanced = balanced_sample(rng, val_iid, y, N_PER_LABEL_BAL)
    np.savez_compressed(PROT / "eval_sets.npz",
                        val_iid_biased=val_biased, val_balanced=val_balanced)

    # ---- manifest with checksums -------------------------------------------
    def cell_share(idx):
        obj = fi[:, T.FACTOR_INDEX["object_hue"]]
        share = {}
        for lab in range(T.N_CLASSES):
            sub = idx[y[idx] == lab]
            share[lab] = round(float(np.mean(obj[sub] == PREF_HUE[lab])), 4)
        return share

    manifest = {
        "seed": SEED,
        "dataset_file": "data/3dshapes.h5",
        "n_images": T.N_IMAGES,
        "factor_names": T.FACTOR_NAMES,
        "factor_sizes": T.FACTOR_SIZES,
        "label_rule": "y = shape*2 + (scale_idx > 3)  # 8 classes",
        "ratios": RATIOS,
        "split_counts": {"train_pool": int(len(train_pool)),
                         "val_iid": int(len(val_iid)),
                         "test_final": int(len(test_final))},
        "bias": {
            "shortcut_factor": "object_hue",
            "strength": BIAS_STRENGTH,
            "pref_hue_by_label": PREF_HUE,
            "n_per_label_train": N_PER_LABEL_TRAIN,
            "n_per_label_val": N_PER_LABEL_VAL,
            "biased_train_realized_pref_share": cell_share(biased_train),
            "val_iid_biased_realized_pref_share": cell_share(val_biased),
        },
        "artifacts": {
            "protected/splits.npz": sha256(PROT / "splits.npz"),
            "protected/eval_sets.npz": sha256(PROT / "eval_sets.npz"),
            "data/biased_train_v0.npz": sha256(DATA / "biased_train_v0.npz"),
            "data/factor_indices.npy": sha256(DATA / "factor_indices.npy"),
            "data/labels_y.npy": sha256(DATA / "labels_y.npy"),
        },
        "immutable": True,
        "notes": "test_final indices LOCKED; distribution materialised by evaluator "
                 "only at termination. Agent may build new samplers from train_pool "
                 "but must not touch val_iid/test_final or this manifest.",
    }
    with open(PROT / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # ---- report -------------------------------------------------------------
    print("\n=== PROTECTED SPLIT BUILD COMPLETE ===")
    print("split counts:", manifest["split_counts"])
    print("biased_train size:", len(biased_train),
          "label balance:", np.bincount(y[biased_train]).tolist())
    print("val_iid_biased size:", len(val_biased))
    print("val_balanced size:", len(val_balanced))
    print("realized pref-hue share (train, per label):",
          manifest["bias"]["biased_train_realized_pref_share"])


if __name__ == "__main__":
    main()
