"""
PROTECTED metric gate — the DOMAIN half of the decision.

Static path/file policy is delegated to loop-gate (@cobusgreyling/loop-gate,
reads gate.yaml); the loop circuit breaker to loop-context. This module only
judges the ML metrics that those generic tools cannot understand: did the
candidate improve worst-environment accuracy without breaking IID or regressing
a suite environment? Thresholds live in objective.yaml (denylisted; the Maker
cannot weaken them).
"""
from __future__ import annotations
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runtime import runtime_root

ROOT = runtime_root()
OBJECTIVE = ROOT / "objective.yaml"


def load_objective():
    return yaml.safe_load(open(OBJECTIVE))


def metric_verdict(candidate_metrics, champion_metrics, regressions, obj=None):
    """Return {"decision": accept|reject, "reasons": [...], "checks": {...}}.
    (escalate is decided by loop-gate/loop-context, not here.)"""
    obj = obj or load_objective()
    acc = obj["accept"]
    reasons, checks = [], {}

    champ_iid = champion_metrics.get("iid_biased_acc")
    cand_iid = candidate_metrics.get("iid_biased_acc")
    champ_worst = champion_metrics.get("worst_env_acc")
    cand_worst = candidate_metrics.get("worst_env_acc")

    iid_ok = (champ_iid is None) or (cand_iid >= champ_iid - acc["iid_tolerance"])
    checks["iid_within_tolerance"] = iid_ok
    if not iid_ok:
        reasons.append(f"IID dropped {champ_iid - cand_iid:.4f} > δ={acc['iid_tolerance']}")

    reg_ok = (not acc["no_new_regressions"]) or (len(regressions) == 0)
    checks["no_new_regressions"] = reg_ok
    if not reg_ok:
        reasons.append(f"regressions: {regressions}")

    if champ_worst is None:
        worst_ok = True
    else:
        worst_ok = cand_worst >= champ_worst + acc["min_worst_improvement"]
    checks["worst_improved"] = worst_ok
    if not worst_ok and champ_worst is not None:
        reasons.append(f"worst_env_acc did not improve by ≥ {acc['min_worst_improvement']} "
                       f"({champ_worst} → {cand_worst})")

    decision = "accept" if all(checks.values()) else "reject"
    if decision == "accept":
        reasons = ["all metric conditions satisfied"]
    return {"decision": decision, "reasons": reasons, "checks": checks}


def is_objective_reached(worst_env_acc, obj=None):
    obj = obj or load_objective()
    return worst_env_acc is not None and worst_env_acc >= obj["termination"]["stop_worst_acc"]


if __name__ == "__main__":
    v = metric_verdict({"iid_biased_acc": 0.99, "worst_env_acc": 0.62},
                       {"iid_biased_acc": 0.99, "worst_env_acc": 0.44}, {})
    print("improve-case:", v["decision"], v["reasons"])
    v = metric_verdict({"iid_biased_acc": 0.80, "worst_env_acc": 0.75},
                       {"iid_biased_acc": 0.99, "worst_env_acc": 0.44}, {})
    print("iid-drop-case:", v["decision"], v["reasons"])
