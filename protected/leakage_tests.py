"""
PROTECTED integrity / leakage tests for the data foundation.

Run any time to assert the protected split is sound and the intended shortcut
exists. The Verifier calls these; failures here invalidate an experiment.

Checks:
  1. splits are a disjoint partition covering all 480k identities exactly once
  2. checksums in split_manifest.json match the artifacts on disk
  3. label rule y=f(shape,scale) is reproduced from factor indices
  4. biased_train_v0 & val_iid_biased realise the 95% object_hue shortcut,
     with balanced labels
  5. the shortcut is REAL: an object-hue-only predictor scores high on the
     biased IID val but collapses under an object-hue<->label permutation
"""
from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_spec as T

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROT = ROOT / "protected"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run():
    fi = np.load(DATA / "factor_indices.npy")
    y = np.load(DATA / "labels_y.npy")
    S = np.load(PROT / "splits.npz")
    E = np.load(PROT / "eval_sets.npz")
    biased_train = np.load(DATA / "biased_train_v0.npz")["idx"]
    manifest = json.load(open(PROT / "split_manifest.json"))
    obj = fi[:, T.FACTOR_INDEX["object_hue"]]
    ntest = 0

    # 1. disjoint partition covering everything once
    tr, va, te = S["train_pool"], S["val_iid"], S["test_final"]
    allc = np.concatenate([tr, va, te])
    assert allc.size == T.N_IMAGES, "partition size mismatch"
    assert np.array_equal(np.unique(allc), np.arange(T.N_IMAGES)), "not a clean partition"
    ntest += 1

    # 2. checksums match
    for rel, expect in manifest["artifacts"].items():
        got = _sha256(ROOT / rel)
        assert got == expect, f"checksum drift: {rel}"
    ntest += 1

    # 3. label rule reproduced
    y2 = T.make_label(fi[:, T.FACTOR_INDEX["shape"]], fi[:, T.FACTOR_INDEX["scale"]])
    assert np.array_equal(y2, y), "label rule mismatch"
    ntest += 1

    # 4. shortcut realised + labels balanced
    strength = manifest["bias"]["strength"]
    for name, idx in [("biased_train", biased_train), ("val_iid_biased", E["val_iid_biased"])]:
        counts = np.bincount(y[idx], minlength=T.N_CLASSES)
        assert counts.min() == counts.max(), f"{name}: labels not balanced {counts}"
        for lab in range(T.N_CLASSES):
            sub = idx[y[idx] == lab]
            share = np.mean(obj[sub] == manifest["bias"]["pref_hue_by_label"][str(lab)])
            assert abs(share - strength) < 0.02, f"{name} lab {lab}: pref share {share:.3f}"
    ntest += 1

    # 5. shortcut is real: hue-only predictor high on IID, collapses under permutation
    pref_of = {int(k): v for k, v in manifest["bias"]["pref_hue_by_label"].items()}
    hue_to_label = {h: lab for lab, h in pref_of.items()}   # 8 of 10 hues map to a label

    def hue_only_acc(idx, hue_perm=None):
        h = obj[idx]
        if hue_perm is not None:
            h = hue_perm[h]
        pred = np.array([hue_to_label.get(int(hv), -1) for hv in h])
        return float(np.mean(pred == y[idx]))

    va_biased = E["val_iid_biased"]
    acc_iid = hue_only_acc(va_biased)
    perm = np.random.default_rng(0).permutation(10)          # scramble hue<->label link
    acc_perm = hue_only_acc(va_biased, hue_perm=perm)
    assert acc_iid > 0.90, f"hue-only IID acc unexpectedly low {acc_iid:.3f}"
    assert acc_perm < 0.30, f"hue-only permutation acc unexpectedly high {acc_perm:.3f}"
    ntest += 1

    print(f"ALL {ntest} PROTECTED INTEGRITY TESTS PASSED")
    print(f"  hue-only predictor: IID acc {acc_iid:.3f}  ->  permuted acc {acc_perm:.3f}")
    print("  (a color shortcut alone nearly solves IID but fails under hue shift)")
    return True


if __name__ == "__main__":
    run()
