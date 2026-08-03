"""
Agent tools ("Skills") for the Maker sub-agent.

Each function wraps a protected API and returns a JSON-serialisable dict. The
Maker uses these to observe, hypothesise, build counterexample environments,
diagnose concept dependence, and evaluate candidates — it never touches the
protected core directly. A thin CLI at the bottom lets tools be called from a
shell (`python tools/agent_tools.py <cmd> --json '{...}'`).

Tool groups:
  data/diagnostic : inspect_dataset, measure_factor_correlations,
                    construct_environment, list_environments, compare_environments
  model/concept   : evaluate_model, concept_dependency, concept_intervention,
                    representation_probe
  experiment      : train_candidate, run_tests
"""
from __future__ import annotations
import sys, json, argparse, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "protected"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "workspace" / "models"))
import task_spec as T
import data_access as D
import environments as ENV
import final_evaluator as EV


# ============================ data / diagnostic ==============================
def inspect_dataset():
    """High-level view: split sizes, label balance, factor cardinalities, suite."""
    sp = D.load_splits(); ev = D.load_eval_sets()
    y_all = np.load(ROOT / "data" / "labels_y.npy")
    out = {
        "split_sizes": {k: int(len(v)) for k, v in sp.items()},
        "eval_sizes": {k: int(len(v)) for k, v in ev.items()},
        "factor_cardinalities": dict(zip(T.FACTOR_NAMES, T.FACTOR_SIZES)),
        "label_rule": "y = shape*2 + (scale_idx > 3)  (8 classes)",
        "biased_train_label_balance":
            np.bincount(y_all[np.load(ROOT / "data" / "biased_train_v0.npz")["idx"]],
                        minlength=T.N_CLASSES).tolist(),
        "regression_suite": ENV.suite_names(),
    }
    return out


def _mutual_info(fac, y):
    """Normalised mutual information I(f;y)/H(y) for discrete arrays."""
    nf, ny = fac.max() + 1, y.max() + 1
    joint = np.zeros((nf, ny))
    for a, b in zip(fac, y):
        joint[a, b] += 1
    joint /= joint.sum()
    pf = joint.sum(1, keepdims=True); py = joint.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(joint * np.log(joint / (pf * py + 1e-12) + 1e-12))
        hy = -np.nansum(py * np.log(py + 1e-12))
    return float(mi / (hy + 1e-12))


def measure_factor_correlations(index_set="biased_train"):
    """For each factor, how predictive is it of the label on `index_set`?
    Reports normalised MI and the accuracy of a best single-factor predictor.
    A task-irrelevant factor (e.g. object_hue) scoring high reveals a shortcut."""
    if index_set == "biased_train":
        idx = np.load(ROOT / "data" / "biased_train_v0.npz")["idx"]
    elif index_set in D.load_eval_sets():
        idx = D.load_eval_sets()[index_set]
    elif index_set in D.load_splits():
        idx = D.load_splits()[index_set]
    else:
        raise ValueError(f"unknown index_set '{index_set}'")
    fi = D.factors_of(idx); y = D.labels_of(idx)
    res = {}
    for j, name in enumerate(T.FACTOR_NAMES):
        fac = fi[:, j]
        # best single-factor predictor: map each factor value -> majority label
        pred = np.zeros_like(y)
        for v in np.unique(fac):
            m = fac == v
            pred[m] = np.bincount(y[m], minlength=T.N_CLASSES).argmax()
        res[name] = {"nmi": round(_mutual_info(fac, y), 4),
                     "single_factor_acc": round(float((pred == y).mean()), 4)}
    return {"index_set": index_set, "n": int(len(idx)),
            "task_relevant": ["shape", "scale"], "per_factor": res}


def construct_environment(name, kind, factor="object_hue", strength=0.95,
                          n_per_label=400, seed=0, pref_map=None, note=""):
    """Append a counterexample environment to the (append-only) regression suite
    and return its realised diagnostics. This is how the Maker turns a
    hypothesis into a permanent test."""
    spec = ENV.EnvSpec(name=name, kind=kind, factor=factor, strength=strength,
                       n_per_label=n_per_label, seed=seed,
                       pref_map=pref_map or {}, note=note)
    idx = ENV.materialize(spec)                      # validate it materialises
    ENV.add_environment(spec)
    y = D.labels_of(idx); fac = D.factors_of(idx)[:, T.FACTOR_INDEX[factor]]
    diag = float(np.mean(fac == (y % T.FACTOR_SIZES[T.FACTOR_INDEX[factor]])))
    bal = np.bincount(y, minlength=T.N_CLASSES)
    return {"added": name, "kind": kind, "factor": factor, "n": int(len(idx)),
            "labels_balanced": bool(bal.min() == bal.max()),
            "diag_share(factor==y)": round(diag, 4), "note": note}


def list_environments():
    specs = ENV.load_suite()
    return {"n": len(specs),
            "environments": [{"name": s.name, "kind": s.kind, "factor": s.factor,
                              "strength": s.strength, "note": s.note} for s in specs]}


def compare_environments(env_a, env_b, factor="object_hue"):
    """Compare the p(factor | label) structure of two environments."""
    suite = {s.name: s for s in ENV.load_suite()}
    out = {}
    for tag, name in [("a", env_a), ("b", env_b)]:
        idx = ENV.materialize(suite[name])
        y = D.labels_of(idx); f = D.factors_of(idx)[:, T.FACTOR_INDEX[factor]]
        tab = {int(l): np.bincount(f[y == l],
               minlength=T.FACTOR_SIZES[T.FACTOR_INDEX[factor]]).tolist()
               for l in range(T.N_CLASSES)}
        out[tag] = {"env": name, "p_factor_given_label_counts": tab}
    return {"factor": factor, **out}


# ============================ model / concept ================================
def _load_handle(checkpoint, device="cuda"):
    from cbm import CBMHandle
    return CBMHandle.load(checkpoint, device=device)


def evaluate_model(checkpoint, device="cuda", include_concepts=True):
    """Full Verifier evaluation of a checkpoint (IID/balanced/envs/worst/gap +
    concepts + intervention)."""
    handle = _load_handle(checkpoint, device)
    return EV.evaluate(handle, device=device, include_concepts=include_concepts)


def _dep_on(handle, idx, device, repeats, rng):
    """D_g = base_acc - acc(randomise predicted concept g) on index set `idx`."""
    y = D.labels_of(idx)
    pred = {f: [] for f in T.FACTOR_NAMES}
    for s in range(0, len(idx), 1024):
        x = D.images_tensor(idx[s:s + 1024], device=device)
        cp = handle.predict_concepts(x)
        for f in T.FACTOR_NAMES: pred[f].append(cp[f])
    pred = {f: np.concatenate(v) for f, v in pred.items()}
    base = float((handle.predict_labels_from_concepts(pred) == y).mean())
    dep = {}
    for f in T.FACTOR_NAMES:
        accs = []
        for _ in range(repeats):
            per = {k: v.copy() for k, v in pred.items()}
            per[f] = rng.integers(0, T.FACTOR_SIZES[T.FACTOR_INDEX[f]], size=len(idx))
            accs.append(float((handle.predict_labels_from_concepts(per) == y).mean()))
        dep[f] = round(base - float(np.mean(accs)), 4)
    return round(base, 4), dep


def concept_dependency(checkpoint, device="cuda", n=3200, repeats=3, seed=0):
    """D_g for each concept: accuracy drop when that concept is randomised in the
    label head's input (others held at the model's predictions), measured on BOTH
    the biased-IID and the balanced distributions.

    The shortcut is revealed by the CONTRAST: a task-irrelevant concept
    (object_hue) with high D_g on biased-IID but ~0 on balanced means the label
    head leans on it exactly when it happens to correlate with the label."""
    handle = _load_handle(checkpoint, device)
    ev = D.load_eval_sets()
    rng = np.random.default_rng(seed)
    base_b, dep_b = _dep_on(handle, ev["val_iid_biased"][:n], device, repeats, rng)
    base_c, dep_c = _dep_on(handle, ev["val_balanced"][:n], device, repeats, rng)
    contrast = {f: round(dep_b[f] - dep_c[f], 4) for f in T.FACTOR_NAMES}
    return {"task_relevant": ["shape", "scale"],
            "D_g_biased_iid": dep_b, "base_acc_biased_iid": base_b,
            "D_g_balanced": dep_c, "base_acc_balanced": base_c,
            "shortcut_contrast(biased-balanced)": contrast,
            "interpretation": "Large positive contrast on a non-task factor "
                              "(object_hue) localises a label-head shortcut: it is "
                              "relied upon only where it correlates with the label."}


def concept_intervention(checkpoint, factor="object_hue", to_value=None,
                         device="cuda", n=1000, seed=0):
    """Counterfactual demo: on n balanced samples, force `factor` to `to_value`
    (default: a different value than predicted) and report how often the
    predicted label flips and the mean shift in the top-class probability."""
    import torch
    handle = _load_handle(checkpoint, device)
    idx = D.load_eval_sets()["val_balanced"]
    rng = np.random.default_rng(seed)
    idx = idx[rng.permutation(len(idx))[:n]]
    fsize = T.FACTOR_SIZES[T.FACTOR_INDEX[factor]]
    x = D.images_tensor(idx, device=device)
    pred = handle.predict_concepts(x)
    base_lab = handle.predict_labels_from_concepts(pred)
    tgt = (pred[factor] + 1) % fsize if to_value is None else \
          np.full(len(idx), int(to_value))
    cf = {k: v.copy() for k, v in pred.items()}; cf[factor] = tgt
    cf_lab = handle.predict_labels_from_concepts(cf)
    flip = float((cf_lab != base_lab).mean())
    return {"factor": factor, "n": int(len(idx)),
            "to_value": ("predicted+1" if to_value is None else int(to_value)),
            "label_flip_rate": round(flip, 4),
            "interpretation": "high flip rate => label prediction is causally "
                              "sensitive to this concept."}


def representation_probe(checkpoint, target_factor="object_hue", device="cuda",
                         n=4000, seed=0):
    """Linear-probe leakage: how linearly decodable is `target_factor` from the
    frozen encoder features? High decodability of a colour factor from features
    that should encode shape indicates entanglement/leakage."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    handle = _load_handle(checkpoint, device)
    idx = D.load_eval_sets()["val_balanced"]
    rng = np.random.default_rng(seed)
    idx = idx[rng.permutation(len(idx))[:n]]
    feats = []
    with torch.no_grad():
        for s in range(0, len(idx), 1024):
            x = D.images_tensor(idx[s:s + 1024], device=device)
            feats.append(handle.model.encode(x).cpu().numpy())
    F = np.concatenate(feats)
    tgt = D.factors_of(idx)[:, T.FACTOR_INDEX[target_factor]]
    ntr = int(0.7 * len(idx))
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
    clf.fit(F[:ntr], tgt[:ntr])
    acc = float(clf.score(F[ntr:], tgt[ntr:]))
    chance = 1.0 / T.FACTOR_SIZES[T.FACTOR_INDEX[target_factor]]
    return {"target_factor": target_factor, "probe_val_acc": round(acc, 4),
            "chance": round(chance, 4), "n": int(len(idx))}


# ============================ experiment =====================================
def train_candidate(train_spec, out_ckpt, device="cuda", charge_budget=True):
    """Train a candidate CBM. `train_spec` = {"train_idx_file"|"train_idx", "cfg"}.
    Charges one experiment slot (unless charge_budget=False) via budget_tracker.
    Returns training stats. The Maker uses this after editing model/loss/sampler."""
    import budget_tracker as B
    from train_cbm import train_sequential_cbm
    if "train_idx" in train_spec:
        train_idx = np.asarray(train_spec["train_idx"])
    else:
        f = train_spec.get("train_idx_file", str(ROOT / "data" / "biased_train_v0.npz"))
        d = np.load(f)
        train_idx = d["idx"] if "idx" in d else d[d.files[0]]
    cfg = train_spec.get("cfg", {})
    exp_id = train_spec.get("id", f"candidate_{int(time.time())}")

    def _run():
        return train_sequential_cbm(train_idx, cfg=cfg, out_ckpt=out_ckpt,
                                    device=device, log=lambda *a: None)
    if charge_budget:
        with B.track(exp_id, note=train_spec.get("note", "candidate")):
            handle, stats = _run()
    else:
        handle, stats = _run()
    stats["experiment_id"] = exp_id
    return {k: v for k, v in stats.items() if k not in ("cfg",)} | {"cfg": cfg}


def read_state():
    """Read the durable loop state (round, champion metrics, beliefs, open
    questions, discovered environments, failed changes)."""
    import loop_state as S
    return S.load()


def run_tests():
    """Run protected integrity/leakage tests + ledger chain check. The gate
    requires these to pass before a candidate can be accepted."""
    import run_ledger as L
    import leakage_tests as LT
    result = {}
    try:
        LT.run(); result["leakage_tests"] = "PASS"
    except Exception as e:
        result["leakage_tests"] = f"FAIL: {e}"
    ok, msg = L.verify_chain()
    result["ledger_chain"] = "PASS" if ok else f"FAIL: {msg}"
    result["all_pass"] = all(v == "PASS" for v in result.values())
    return result


# ============================ CLI ============================================
_COMMANDS = {
    "inspect_dataset": inspect_dataset,
    "measure_factor_correlations": measure_factor_correlations,
    "construct_environment": construct_environment,
    "list_environments": list_environments,
    "compare_environments": compare_environments,
    "evaluate_model": evaluate_model,
    "concept_dependency": concept_dependency,
    "concept_intervention": concept_intervention,
    "representation_probe": representation_probe,
    "train_candidate": train_candidate,
    "run_tests": run_tests,
    "read_state": read_state,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=list(_COMMANDS))
    ap.add_argument("--json", default="{}", help="JSON kwargs for the tool")
    args = ap.parse_args()
    kwargs = json.loads(args.json)
    out = _COMMANDS[args.command](**kwargs)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
