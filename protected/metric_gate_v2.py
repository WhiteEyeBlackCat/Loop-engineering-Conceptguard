"""
PROTECTED v2 metric gate. Reads objective_v2.yaml. Maximise protected_worst
subject to four constraints. A candidate is accepted only if it improves
protected_worst AND does not break any constraint the champion already holds
(nor worsen a still-broken one), with no per-environment regression.
"""
from __future__ import annotations
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runtime import runtime_root

ROOT = runtime_root()
OBJ = ROOT / "objective_v2.yaml"

# map metric key -> (direction, gate name in objective_v2.yaml)  +1 higher / -1 lower better
CONSTRAINTS = [
    ("iid_acc", +1, "iid_accuracy"),
    ("worst_causal_group", +1, "worst_causal_group"),
    ("causal_concept_macro", +1, "causal_concept_macro"),
    ("nuisance_intervention", -1, "nuisance_intervention_flip"),
    ("conditional_concept_stability", +1, "conditional_concept_stability"),
    ("compound_shift_worst", +1, "compound_shift_worst"),
]


def load_objective():
    return yaml.safe_load(open(OBJ))


def _thr(obj, gate, direction):
    g = obj["gates"][gate]
    return g["minimum"] if direction > 0 else g["maximum"]


def _passes(direction, thr, val):
    return val >= thr if direction > 0 else val <= thr


def constraints_status(m, obj=None):
    obj = obj or load_objective()
    return {name: _passes(d, _thr(obj, g, d), m[name]) for name, d, g in CONSTRAINTS}


def objective_reached(m, obj=None):
    obj = obj or load_objective()
    return (m["protected_worst"] >= obj["gates"]["protected_worst"]["minimum"]
            and all(constraints_status(m, obj).values()))


def metric_verdict_v2(candidate, champion, regressions, obj=None):
    obj = obj or load_objective()
    acc = obj["accept"]; tol = acc["regression_tol"]
    reasons, checks = [], {}

    improved = candidate["protected_worst"] >= champion["protected_worst"] + acc["min_worst_improvement"]
    checks["protected_worst_improved"] = improved
    if not improved:
        reasons.append(f"protected_worst {champion['protected_worst']}->{candidate['protected_worst']} "
                       f"(need +{acc['min_worst_improvement']})")

    for name, d, g in CONSTRAINTS:
        thr, cand, champ = _thr(obj, g, d), candidate[name], champion[name]
        # ok if candidate passes the threshold, or is no worse than champion within tol
        ok = _passes(d, thr, cand) or (d > 0 and cand >= champ - tol) or (d < 0 and cand <= champ + tol)
        checks[f"constraint_{name}"] = ok
        if not ok:
            reasons.append(f"{name} regressed to {cand} (thr {thr}, champ {champ})")

    reg_ok = len(regressions) == 0
    checks["no_env_regression"] = reg_ok
    if not reg_ok:
        reasons.append(f"env regressions: {regressions}")

    decision = "accept" if all(checks.values()) else "reject"
    if decision == "accept":
        reasons = ["protected_worst improved, no constraint broken, no regression"]
    return {"decision": decision, "reasons": reasons, "checks": checks}


if __name__ == "__main__":
    keys = ("protected_worst", "iid_acc", "worst_causal_group", "causal_concept_macro",
            "nuisance_intervention", "conditional_concept_stability", "compound_shift_worst")
    champ = dict(zip(keys, (0.294, 0.978, 0.369, 0.851, 0.261, 0.60, 0.55)))
    cand = dict(zip(keys, (0.45, 0.975, 0.55, 0.88, 0.12, 0.70, 0.60)))
    print("verdict:", metric_verdict_v2(cand, champ, {})["decision"])
    print("objective_reached(cand):", objective_reached(cand))
    print("constraints(cand):", constraints_status(cand))
