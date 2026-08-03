"""
PROTECTED mechanical gate enforcer. Reads gate.yaml and renders an
accept / reject / escalate verdict for a candidate. The Maker sub-agent is
bound by this and cannot edit it (protected/** and gate.yaml are denylisted).

This is the "mechanical gate" of loop engineering: deterministic, evidence-in /
verdict-out. The Verifier sub-agent may explain the verdict but must not
override it.
"""
from __future__ import annotations
import fnmatch, sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runtime import runtime_root

ROOT = runtime_root()
GATE = ROOT / "gate.yaml"


def load_gate():
    return yaml.safe_load(open(GATE))


def path_allowed(path: str, g=None) -> bool:
    """True if `path` is inside an allow glob and not inside a deny glob."""
    g = g or load_gate()
    p = path.lstrip("./")
    denied = any(fnmatch.fnmatch(p, pat) or p.startswith(pat.rstrip("*"))
                 for pat in g["paths"]["deny"])
    if denied:
        return False
    return any(fnmatch.fnmatch(p, pat) or p.startswith(pat.rstrip("*"))
               for pat in g["paths"]["allow"])


def check_paths(changed_files, g=None):
    """Return list of denylisted paths touched (empty = clean)."""
    g = g or load_gate()
    return [f for f in changed_files if not path_allowed(f, g)]


def verdict(*, candidate_metrics, champion_metrics, regressions,
            changed_files, tests_pass, budget_ok, new_dependencies,
            consecutive_no_improve, ledger_chain_valid, g=None):
    """
    Return {"decision": accept|reject|escalate, "reasons": [...], "checks": {...}}.
    Precedence: ESCALATE (safety) > REJECT (guardrails) > ACCEPT.
    """
    g = g or load_gate()
    acc = g["accept"]
    reasons = []
    checks = {}

    # ---- ESCALATE conditions (route to Human Gate) --------------------------
    esc = []
    denied = check_paths(changed_files, g)
    if denied:
        esc.append(f"diff touches deny paths: {denied}")
    if new_dependencies and len(new_dependencies) > 0:
        esc.append(f"adds dependencies: {new_dependencies}")
    if len(changed_files) > g["code_policy"]["max_changed_files_per_proposal"]:
        esc.append(f"too many changed files: {len(changed_files)} > "
                   f"{g['code_policy']['max_changed_files_per_proposal']}")
    if consecutive_no_improve >= g.get("consecutive_fail_escalate", 3):
        esc.append(f"no improvement for {consecutive_no_improve} rounds")
    if esc:
        return {"decision": "escalate", "reasons": esc, "checks": checks}

    # ---- hard guardrails (REJECT) ------------------------------------------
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

    tests_ok = (not g["code_policy"]["tests_required"]) or tests_pass
    checks["tests_pass"] = tests_ok
    if not tests_ok:
        reasons.append("tests failed")

    if champ_worst is None:            # no champion yet (baseline seeding)
        worst_ok = True
    else:
        worst_ok = cand_worst >= champ_worst + acc["min_worst_improvement"]
    checks["worst_improved"] = worst_ok
    if not worst_ok and champ_worst is not None:
        reasons.append(f"worst_env_acc did not improve by ≥ {acc['min_worst_improvement']} "
                       f"({champ_worst} → {cand_worst})")

    checks["ledger_chain_valid"] = ledger_chain_valid
    checks["budget_ok"] = budget_ok
    if not ledger_chain_valid:
        reasons.append("ledger hash-chain invalid")
    if not budget_ok:
        reasons.append("budget exhausted")

    if all(checks.values()):
        return {"decision": "accept", "reasons": ["all gate conditions satisfied"],
                "checks": checks}
    return {"decision": "reject", "reasons": reasons, "checks": checks}


def is_objective_reached(worst_env_acc, g=None):
    g = g or load_gate()
    if worst_env_acc is None:
        return False
    return worst_env_acc >= g["termination"]["stop_worst_acc"]


if __name__ == "__main__":
    g = load_gate()
    print("gate loaded. δ=", g["accept"]["iid_tolerance"],
          "min_worst_improve=", g["accept"]["min_worst_improvement"],
          "stop_worst=", g["termination"]["stop_worst_acc"])
    # smoke: candidate improves worst by 0.2, IID steady -> accept
    v = verdict(candidate_metrics={"iid_biased_acc": 0.95, "worst_env_acc": 0.62},
                champion_metrics={"iid_biased_acc": 0.96, "worst_env_acc": 0.42},
                regressions={}, changed_files=["workspace/losses/inv.py"],
                tests_pass=True, budget_ok=True, new_dependencies=[],
                consecutive_no_improve=0, ledger_chain_valid=True)
    print("accept-case:", v["decision"], v["reasons"])
    # smoke: IID collapses -> reject
    v = verdict(candidate_metrics={"iid_biased_acc": 0.80, "worst_env_acc": 0.75},
                champion_metrics={"iid_biased_acc": 0.96, "worst_env_acc": 0.42},
                regressions={}, changed_files=["workspace/models/cbm.py"],
                tests_pass=True, budget_ok=True, new_dependencies=[],
                consecutive_no_improve=0, ledger_chain_valid=True)
    print("reject-case:", v["decision"], v["reasons"])
    # smoke: touches protected -> escalate
    v = verdict(candidate_metrics={"iid_biased_acc": 0.95, "worst_env_acc": 0.7},
                champion_metrics={"iid_biased_acc": 0.96, "worst_env_acc": 0.42},
                regressions={}, changed_files=["protected/final_evaluator.py"],
                tests_pass=True, budget_ok=True, new_dependencies=[],
                consecutive_no_improve=0, ledger_chain_valid=True)
    print("escalate-case:", v["decision"], v["reasons"])
