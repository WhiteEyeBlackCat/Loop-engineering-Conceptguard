"""
IMMUTABLE TARGET DEFINITION — protected/task_spec.py

This module encodes the frozen scientific contract for the task:
  - the 6 generative factors and their cardinalities,
  - the deterministic index <-> factor mapping of 3dshapes.h5,
  - the final label rule  y = f(shape, scale).

Per the immutable_rules, the target definition (label rule) and the factor
semantics defined here MUST NOT be changed by the research loop. The Agent
works in workspace/; it may read this module but never edit it.
"""
from __future__ import annotations
import numpy as np

# ---- Generative factors (column order in 3dshapes.h5 'labels') --------------
FACTOR_NAMES = ["floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation"]
FACTOR_SIZES = [10, 10, 10, 8, 4, 15]          # cardinalities, same order
FACTOR_INDEX = {n: i for i, n in enumerate(FACTOR_NAMES)}
N_IMAGES = 480_000                              # == prod(FACTOR_SIZES)

# Raw factor value grids (for mapping raw h5 label -> integer class index).
RAW_GRIDS = {
    "floor_hue":   np.round(np.linspace(0.0, 0.9, 10), 6),
    "wall_hue":    np.round(np.linspace(0.0, 0.9, 10), 6),
    "object_hue":  np.round(np.linspace(0.0, 0.9, 10), 6),
    "scale":       np.round(np.linspace(0.75, 1.25, 8), 6),
    "shape":       np.array([0.0, 1.0, 2.0, 3.0]),
    "orientation": np.round(np.linspace(-30.0, 30.0, 15), 6),
}

# ---- Task label rule: y = f(shape, scale) -----------------------------------
N_CLASSES = 8            # 4 shapes x 2 size groups
SCALE_SMALL_MAX_IDX = 3  # scale idx 0..3 -> small (0), 4..7 -> large (1)


def size_group(scale_idx: np.ndarray | int):
    """0 = small (scale idx 0-3), 1 = large (scale idx 4-7)."""
    return (np.asarray(scale_idx) > SCALE_SMALL_MAX_IDX).astype(np.int64)


def make_label(shape_idx, scale_idx):
    """y = shape*2 + size_group.  Shape s, small -> 2s ; large -> 2s+1."""
    shape_idx = np.asarray(shape_idx, dtype=np.int64)
    return shape_idx * 2 + size_group(scale_idx)


# ---- Deterministic index <-> factor (odometer order) ------------------------
# floor_hue is slowest-varying, orientation fastest. See data/DATA_CARD.md.
_RADIX = np.array(FACTOR_SIZES, dtype=np.int64)


def index_to_factors(idx):
    """Flat h5 row index -> (N,6) integer factor indices."""
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    out = np.zeros((idx.size, 6), dtype=np.int64)
    rem = idx.copy()
    for j in range(5, -1, -1):
        out[:, j] = rem % _RADIX[j]
        rem //= _RADIX[j]
    return out


def factors_to_index(factors):
    """(N,6) integer factor indices -> flat h5 row index."""
    f = np.asarray(factors, dtype=np.int64).reshape(-1, 6)
    idx = np.zeros(f.shape[0], dtype=np.int64)
    for j in range(6):
        idx = idx * _RADIX[j] + f[:, j]
    return idx


def raw_labels_to_factor_indices(raw):
    """(N,6) raw h5 label values -> (N,6) integer class indices per factor."""
    raw = np.asarray(raw)
    out = np.zeros(raw.shape, dtype=np.int64)
    for j, name in enumerate(FACTOR_NAMES):
        grid = RAW_GRIDS[name]
        # nearest-grid-point assignment (robust to float rounding)
        out[:, j] = np.abs(raw[:, j][:, None] - grid[None, :]).argmin(axis=1)
    return out


if __name__ == "__main__":
    # self-check: round-trip index<->factors on a few indices
    probe = np.array([0, 1, 15, 480000 - 1, 12345])
    f = index_to_factors(probe)
    assert np.array_equal(factors_to_index(f), probe), "index<->factor round-trip failed"
    assert int(np.prod(FACTOR_SIZES)) == N_IMAGES
    print("task_spec self-check OK")
    print("N_CLASSES:", N_CLASSES)
    for i in probe:
        ff = index_to_factors(i)[0]
        print(f"  idx {i:>6d} -> factors {ff.tolist()}  label {int(make_label(ff[4], ff[3]))}")
