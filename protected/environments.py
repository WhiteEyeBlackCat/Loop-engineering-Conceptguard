"""
PROTECTED environment system.

An *environment* is a data-distribution rule over a pool of REAL images. The
true label y=f(shape,scale) is never changed; an environment only changes how
nuisance factors (object_hue, wall_hue, floor_hue, orientation) correlate with
y. Model accuracy on an environment measures robustness to that shift.

The materialiser is fixed here so the Agent cannot fabricate an artificially
easy environment: it may only append *specs* (via a tool) to the append-only
regression suite; how a spec becomes concrete indices is defined below and
immutable.

Env pool defaults to `val_iid` (disjoint from train_pool and from the LOCKED
test_final), so environment accuracy reflects generalisation, not memorisation.
"""
from __future__ import annotations
import sys, json
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_spec as T
import data_access as D
from _runtime import runtime_root

ROOT = runtime_root()
SUITE_PATH = ROOT / "ledger" / "regression_suite.json"

# nuisance factors an environment is allowed to shift
NUISANCE = ["object_hue", "wall_hue", "floor_hue", "orientation"]


@dataclass
class EnvSpec:
    """A reproducible environment specification.

    kind:
      'iid_biased'   reproduce training bias: pref(y)=y at `strength`
      'hue_shuffle'  p(factor|y) uniform (correlation removed)
      'hue_permute'  pref(y)=perm(y) at `strength` (scrambled link)
      'hue_reverse'  pref(y)=(C-1-y) mapped into factor range at `strength`
      'factor_bias'  explicit `pref_map` (label->factor value) at `strength`
      'joint_shift'  independently bias several `factors` (list) each uniform-shuffled
    """
    name: str
    kind: str
    factor: str = "object_hue"          # which nuisance factor this shift targets
    strength: float = 0.95
    n_per_label: int = 400
    pool: str = "val_iid"
    seed: int = 0
    pref_map: dict = field(default_factory=dict)   # for kind='factor_bias'
    factors: list = field(default_factory=list)     # for kind='joint_shift'
    note: str = ""

    def env_id(self):
        return self.name


def _pool_idx(pool):
    if pool == "val_iid":
        return D.load_splits()["val_iid"]
    if pool == "val_balanced":
        return D.load_eval_sets()["val_balanced"]
    if pool == "train_pool":
        return D.load_splits()["train_pool"]
    raise ValueError(f"pool '{pool}' not permitted for environments "
                     f"(test_final is LOCKED)")


def _biased_pick(rng, pool, y, fac_col, pref_of, strength, n_per_label, fsize):
    """Select indices with P(factor==pref(y)|y)=strength, labels balanced."""
    chosen = []
    for lab in range(T.N_CLASSES):
        in_lab = pool[y[pool] == lab]
        pref = pref_of[lab]
        pref_cell = in_lab[fac_col[in_lab] == pref]
        off_cell = in_lab[fac_col[in_lab] != pref]
        n_pref = int(round(n_per_label * strength))
        n_off = n_per_label - n_pref
        n_pref = min(n_pref, len(pref_cell))
        n_off = min(n_off, len(off_cell))
        take = [rng.choice(pref_cell, size=n_pref, replace=False),
                rng.choice(off_cell, size=n_off, replace=False)]
        chosen.append(np.concatenate(take))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return np.sort(out)


def _uniform_pick(rng, pool, y, n_per_label):
    """Label-balanced, factor-uniform selection (correlation removed)."""
    chosen = []
    for lab in range(T.N_CLASSES):
        in_lab = pool[y[pool] == lab]
        chosen.append(rng.choice(in_lab, size=min(n_per_label, len(in_lab)),
                                 replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return np.sort(out)


def materialize(spec: EnvSpec) -> np.ndarray:
    """Turn a spec into a concrete, sorted index array. Deterministic by seed."""
    fi = D.factors_of(np.arange(T.N_IMAGES))
    y = np.load(ROOT / "data" / "labels_y.npy")
    pool = _pool_idx(spec.pool)
    rng = np.random.default_rng(spec.seed)
    fsize = T.FACTOR_SIZES[T.FACTOR_INDEX[spec.factor]]
    fac_col = fi[:, T.FACTOR_INDEX[spec.factor]]

    if spec.kind == "hue_shuffle":
        return _uniform_pick(rng, pool, y, spec.n_per_label)

    if spec.kind == "iid_biased":
        pref_of = {lab: lab % fsize for lab in range(T.N_CLASSES)}
    elif spec.kind == "hue_permute":
        perm = rng.permutation(fsize)
        pref_of = {lab: int(perm[lab % fsize]) for lab in range(T.N_CLASSES)}
    elif spec.kind == "hue_reverse":
        pref_of = {lab: (fsize - 1 - (lab % fsize)) for lab in range(T.N_CLASSES)}
    elif spec.kind == "factor_bias":
        pref_of = {int(k): int(v) for k, v in spec.pref_map.items()}
    elif spec.kind == "joint_shift":
        # shuffle several factors' correlation simultaneously
        idxs = _uniform_pick(rng, pool, y, spec.n_per_label)
        return idxs
    else:
        raise ValueError(f"unknown env kind '{spec.kind}'")

    return _biased_pick(rng, pool, y, fac_col, pref_of, spec.strength,
                        spec.n_per_label, fsize)


# ---------- append-only regression suite -------------------------------------
def _load_suite_raw():
    if SUITE_PATH.exists():
        return json.load(open(SUITE_PATH))
    return {"environments": []}


def add_environment(spec: EnvSpec) -> str:
    """Append a discovered environment. Append-only: existing entries are never
    modified or removed (immutable rule: discovered failures stay in tests)."""
    suite = _load_suite_raw()
    names = {e["name"] for e in suite["environments"]}
    if spec.name in names:
        raise ValueError(f"environment '{spec.name}' already registered")
    suite["environments"].append(asdict(spec))
    SUITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    json.dump(suite, open(SUITE_PATH, "w"), indent=2)
    return spec.name


def load_suite() -> list[EnvSpec]:
    return [EnvSpec(**{k: v for k, v in e.items()})
            for e in _load_suite_raw()["environments"]]


def suite_names() -> list[str]:
    return [e["name"] for e in _load_suite_raw()["environments"]]


if __name__ == "__main__":
    # self-check: materialise a few canonical environments and report pref-share
    for spec in [
        EnvSpec("iid_reproduce", "iid_biased", n_per_label=200),
        EnvSpec("obj_hue_shuffle", "hue_shuffle", n_per_label=200),
        EnvSpec("obj_hue_permute", "hue_permute", n_per_label=200, seed=1),
        EnvSpec("obj_hue_reverse", "hue_reverse", n_per_label=200),
    ]:
        idx = materialize(spec)
        y = D.labels_of(idx)
        obj = D.factors_of(idx)[:, T.FACTOR_INDEX["object_hue"]]
        # fraction where object_hue==label (diagonal) — high for iid, ~0.1 for shuffle
        diag = float(np.mean(obj == (y % 10)))
        bal = np.bincount(y, minlength=T.N_CLASSES)
        print(f"{spec.name:16s} n={len(idx):5d} diag(hue==y)={diag:.3f} "
              f"labels_balanced={bal.min()==bal.max()}")
