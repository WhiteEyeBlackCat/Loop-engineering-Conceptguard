"""
PROTECTED shared data access. Single source of truth for reading images by
index. Loads the full 3dshapes image array into RAM once per process (fits
easily: ~5.9 GB) so environment/evaluation index gathers are fast.

Neither training nor evaluation code should open the h5 directly — go through
here so image normalisation and index semantics stay consistent.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import h5py
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_spec as T
from _runtime import runtime_root

ROOT = runtime_root()
DATA = ROOT / "data"
PROT = ROOT / "protected"

_IMAGES = None          # (480000,64,64,3) uint8, cached
_FACTORS = None         # (480000,6) int8
_Y = None               # (480000,) int8


def _ensure_loaded():
    global _IMAGES, _FACTORS, _Y
    if _IMAGES is None:
        with h5py.File(DATA / "3dshapes.h5", "r") as f:
            _IMAGES = f["images"][:]                 # ~5.9GB into RAM
        _FACTORS = np.load(DATA / "factor_indices.npy")
        _Y = np.load(DATA / "labels_y.npy")


def factors_of(idx):
    _ensure_loaded()
    return _FACTORS[np.asarray(idx)]


def labels_of(idx):
    _ensure_loaded()
    return _Y[np.asarray(idx)].astype(np.int64)


def images_uint8(idx):
    """(N,64,64,3) uint8 for the given indices."""
    _ensure_loaded()
    return _IMAGES[np.asarray(idx)]


def images_tensor(idx, device=None):
    """(N,3,64,64) float32 in [0,1] on `device`."""
    x = images_uint8(idx).astype(np.float32) / 255.0
    t = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
    return t.to(device) if device is not None else t


def load_splits():
    S = np.load(PROT / "splits.npz")
    return {k: S[k] for k in S.files}


def load_eval_sets():
    E = np.load(PROT / "eval_sets.npz")
    return {k: E[k] for k in E.files}


def iter_batches(idx, batch_size=512, device=None, shuffle=False, seed=0):
    """Yield (images_tensor, y_tensor, orig_idx) batches for the given indices."""
    idx = np.asarray(idx)
    if shuffle:
        idx = np.random.default_rng(seed).permutation(idx)
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        x = images_tensor(b, device=device)
        y = torch.from_numpy(labels_of(b)).to(device) if device is not None \
            else torch.from_numpy(labels_of(b))
        yield x, y, b


if __name__ == "__main__":
    _ensure_loaded()
    print("images cached:", _IMAGES.shape, _IMAGES.dtype)
    sp = load_splits(); ev = load_eval_sets()
    print("splits:", {k: len(v) for k, v in sp.items()})
    print("eval_sets:", {k: len(v) for k, v in ev.items()})
    x = images_tensor(ev["val_balanced"][:4])
    print("sample batch tensor:", x.shape, x.dtype, float(x.min()), float(x.max()))
