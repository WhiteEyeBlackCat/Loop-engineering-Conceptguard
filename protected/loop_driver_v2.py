"""
PROTECTED v2 round orchestrator (blind benchmark). Isolated from the v1 run:
own state (state/state_v2.json), own champion branch `v2`, own hash-chained
ledger (ledger/research_ledger_v2.jsonl), graded by the HIDDEN verifier_v2 +
objective_v2. Reuses loop_driver's shell helpers + the loop-worktree/loop-gate/
loop-context CLIs. The v2 suite is fixed, so the champion is verified once (at
accept) and its stored metrics are reused for comparison.
"""
from __future__ import annotations
import sys, json, subprocess, shutil, os, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runtime import runtime_root
import loop_driver as LD                 # reuse _git, _tool, _tool_json, MAIN, BIN, CKPTS, WT_DIR
import run_ledger as L
import budget_tracker as B
import metric_gate_v2 as MG2
import leakage_tests as LT

MAIN, CKPTS, WT_DIR = LD.MAIN, LD.CKPTS, LD.WT_DIR
STATE = MAIN / "state" / "state_v2.json"
L.LEDGER = MAIN / "ledger" / "research_ledger_v2.jsonl"      # redirect ledger to v2
LOOP_LEDGER = MAIN / "ledger" / "loop-ledger-v2.json"
RUN_LOG = MAIN / "loop-run-log.md"
BRANCH = "v2"


def load_state():
    return json.load(open(STATE))


def save_state(st):
    st["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(st, open(STATE, "w"), indent=2)


# --------------------------- breaker / run-log ------------------------------
def _append_attempt(action, outcome, sig=""):
    led = json.load(open(LOOP_LEDGER)) if LOOP_LEDGER.exists() else \
        {"goal": "maximise protected_worst under 4 constraints, blind", "attempts": []}
    led["attempts"].append({"action": action, "outcome": outcome, "errorSignature": sig})
    json.dump(led, open(LOOP_LEDGER, "w"), indent=2)


def _breaker():
    n = MG2.load_objective()["termination"]["blind_search_dry_rounds"]
    code, res = LD._tool_json("loop-context", "--check", "--ledger", str(LOOP_LEDGER),
                              "--no-progress", str(n + 2), "--stagnation", str(n + 2),
                              "--max-iterations", "99", "--json")
    return res


def _run_log(entry):
    with open(RUN_LOG, "a") as f:
        f.write("\n```json\n" + json.dumps(entry, indent=2) + "\n```\n")


# --------------------------------- begin ------------------------------------
def begin_round():
    st = load_state()
    rnd = st["round"] + 1
    run_id = f"v2round{rnd}"
    champ_commit = st["champion_commit"]
    LD._tool("loop-worktree", "cleanup", "--status", "rejected,escalated,merged", "--force")
    LD._git("worktree", "remove", "--force", str(WT_DIR / run_id), check=False)
    LD._git("worktree", "prune", check=False)
    LD._git("branch", "-D", f"loop/{run_id}", check=False)
    LD._tool("loop-worktree", "create", "--run-id", run_id, "--pattern", "conceptguard-v2",
             "--base", champ_commit, check=True)
    L.append("observation", {"event": "round_begin", "round": rnd,
                             "champion_commit": champ_commit}, round=rnd)
    return {"round": rnd, "run_id": run_id, "worktree": str(WT_DIR / run_id),
            "branch": f"loop/{run_id}", "champion_commit": champ_commit,
            "champion_checkpoint": st["champion_checkpoint"],
            "candidate_ckpt": str(CKPTS / f"v2round{rnd}_candidate.pt"),
            "champion_metrics": st["metrics"], "open_questions": st["open_questions"],
            "current_beliefs": st["current_beliefs"],
            "discovered_environments": st["discovered_environments"],
            "rejected_hypotheses": st["rejected_hypotheses"],
            "failed_changes": st["failed_changes"]}


def _verify(ckpt, code_root, device="cuda"):
    env = dict(os.environ, CONCEPTGUARD_ROOT=str(MAIN))
    r = subprocess.run([sys.executable, str(MAIN / "protected" / "_verify_candidate_v2.py"),
                        "--ckpt", str(ckpt), "--code-root", str(code_root), "--device", device],
                       cwd=str(MAIN), capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"v2 verify failed: {r.stderr.strip()[-900:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def _regressions(champ_env, cand_env, tol=0.02):
    return {k: {"prev": champ_env[k], "new": cand_env[k]}
            for k in champ_env if k in cand_env and cand_env[k] < champ_env[k] - tol}


# -------------------------------- finalize ----------------------------------
def finalize_round(round_info, candidate_ckpt, changed_files=None,
                   new_dependencies=None, maker_report=None, device="cuda"):
    rnd = round_info["round"]; run_id = round_info["run_id"]
    wt = Path(round_info["worktree"]); new_dependencies = new_dependencies or []
    maker_report = maker_report or {}; t0 = time.time()
    if changed_files is None:
        changed_files = LD._worktree_changed_files(wt)

    cand = _verify(candidate_ckpt, wt, device)
    champ = round_info["champion_metrics"]
    regressions = _regressions(champ["env_accs"], cand["env_accs"])

    paths_csv = ",".join(changed_files)
    gcode, gres = LD._tool_json("loop-gate", "check", "--action", "auto-merge",
                                "--paths", paths_csv, "--json")
    tests_ok = True
    try:
        LT.run()
    except Exception:
        tests_ok = False
    chain_ok, _ = L.verify_chain()

    one_lever = MG2.load_objective()["accept"].get("one_lever_per_round", False)
    if gcode == 2 or new_dependencies:
        decision = "escalate"
        reasons = ([gres.get("reason") or "path policy"] if gcode == 2 else []) + \
                  ([f"new deps {new_dependencies}"] if new_dependencies else [])
    elif not tests_ok or not chain_ok:
        decision, reasons = "reject", [f"tests_ok={tests_ok} chain_ok={chain_ok}"]
    elif one_lever and len(changed_files) > 1:
        decision, reasons = "reject", [f"one_lever_per_round: {len(changed_files)} files changed "
                                       f"({changed_files}) — make ONE change per round"]
    else:
        mv = MG2.metric_verdict_v2(cand, champ, regressions)
        decision, reasons = mv["decision"], mv["reasons"]

    sig = "accept" if decision == "accept" else ";".join(str(r) for r in reasons if r)[:80]
    _append_attempt(maker_report.get("action", "candidate"),
                    "success" if decision == "accept" else "failure", sig)
    breaker = _breaker()

    L.append("result", {"round": rnd, "candidate_metrics": cand, "regressions": regressions}, round=rnd)
    L.append("verification", {"round": rnd, "decision": decision, "reasons": reasons}, round=rnd)

    if decision == "accept":
        _accept(rnd, run_id, wt, candidate_ckpt, cand, maker_report)
    elif decision == "reject":
        _reject(rnd, run_id, candidate_ckpt, reasons, cand, maker_report)
    else:
        _escalate(rnd, run_id, reasons)

    _run_log({"run_id": f"v2round-{rnd}", "pattern": "conceptguard-v2",
              "hypothesis": maker_report.get("hypothesis", ""), "action": maker_report.get("action", ""),
              "candidate": {"protected_worst": cand["protected_worst"], "iid": cand["iid_acc"],
                            "worst_causal_group": cand["worst_causal_group"], "nuis": cand["nuisance_intervention"]},
              "decision": decision, "duration_s": round(time.time() - t0, 1)})

    return {"round": rnd, "decision": decision, "reasons": reasons,
            "candidate_metrics": {k: cand[k] for k in
                ("protected_worst", "iid_acc", "worst_causal_group", "causal_concept_macro", "nuisance_intervention")},
            "env_accs": cand["env_accs"], "regressions": regressions,
            "objective_reached": MG2.objective_reached(cand),
            "should_continue": bool(breaker.get("shouldContinue", True)) and not MG2.objective_reached(cand),
            "breaker": breaker}


def _accept(rnd, run_id, wt, candidate_ckpt, cand, mr):
    LD._git("add", "-A", "workspace", "tools", cwd=wt, check=False)
    LD._git("commit", "-q", "--allow-empty", "-m",
            f"v2 Round {rnd} champion: protected_worst {cand['protected_worst']}, "
            f"iid {cand['iid_acc']}, worst_causal_group {cand['worst_causal_group']}, nuis {cand['nuisance_intervention']}\n\n"
            f"{mr.get('hypothesis','')}", cwd=wt)
    new_commit = LD._git("rev-parse", "HEAD", cwd=wt)
    LD._git("branch", "-f", BRANCH, new_commit)               # advance v2 champion branch (not master)
    LD._git("tag", "-f", f"champion-v2-round{rnd}", new_commit)
    champ_ckpt = CKPTS / f"v2round{rnd}_champion.pt"
    shutil.copyfile(candidate_ckpt, champ_ckpt)
    st = load_state()
    prev = st["metrics"]["protected_worst"]
    st.update(round=rnd, champion_commit=new_commit, champion_checkpoint=str(champ_ckpt),
              metrics=cand, consecutive_no_improve=0)
    if mr.get("belief"): st["current_beliefs"] = [mr["belief"]] + st["current_beliefs"][:4]
    if mr.get("open_questions"): st["open_questions"] = mr["open_questions"]
    if mr.get("added_environments"): st["discovered_environments"] += mr["added_environments"]
    st["history"].append({"round": rnd, "summary":
        f"ACCEPT protected_worst {prev}->{cand['protected_worst']}, nuis {cand['nuisance_intervention']}"})
    save_state(st)
    L.append("decision", {"round": rnd, "decision": "accept", "commit": new_commit,
                          "metrics": {k: cand[k] for k in ("protected_worst", "iid_acc",
                          "worst_causal_group", "causal_concept_macro", "nuisance_intervention")}}, round=rnd)
    LD._tool("loop-worktree", "mark", "--run-id", run_id, "--status", "merged")
    LD._tool("loop-worktree", "cleanup", "--status", "merged", "--force")


def _reject(rnd, run_id, candidate_ckpt, reasons, cand, mr):
    if Path(candidate_ckpt).exists():
        shutil.copyfile(candidate_ckpt, CKPTS / f"v2round{rnd}_candidate_rejected.pt")
    st = load_state()
    st["round"] = rnd; st["consecutive_no_improve"] += 1
    st["failed_changes"].append({"round": rnd, "reason": "; ".join(reasons),
                                 "metrics": {k: cand.get(k) for k in ("protected_worst", "nuisance_intervention")}})
    if mr.get("hypothesis"): st["rejected_hypotheses"] = ([mr["hypothesis"]] + st["rejected_hypotheses"])[:8]
    if mr.get("added_environments"): st["discovered_environments"] += mr["added_environments"]
    st["history"].append({"round": rnd, "summary": f"REJECT: {'; '.join(reasons)[:120]}"})
    save_state(st)
    L.append("decision", {"round": rnd, "decision": "reject", "reasons": reasons}, round=rnd)
    LD._tool("loop-worktree", "mark", "--run-id", run_id, "--status", "rejected")
    LD._tool("loop-worktree", "cleanup", "--status", "rejected", "--force")


def _escalate(rnd, run_id, reasons):
    st = load_state(); st["round"] = rnd
    st["history"].append({"round": rnd, "summary": f"ESCALATE: {'; '.join(reasons)[:120]}"})
    save_state(st)
    L.append("decision", {"round": rnd, "decision": "escalate", "reasons": reasons}, round=rnd)
    LD._tool("loop-worktree", "mark", "--run-id", run_id, "--status", "escalated")


def status():
    st = load_state()
    return {"round": st["round"], "champion_commit": st["champion_commit"][:10],
            "metrics": {k: st["metrics"][k] for k in ("protected_worst", "iid_acc",
                        "worst_causal_group", "causal_concept_macro", "nuisance_intervention")},
            "budget": B.status(), "objective_reached": MG2.objective_reached(st["metrics"]),
            "consecutive_no_improve": st["consecutive_no_improve"]}


if __name__ == "__main__":
    print(json.dumps(status(), indent=2))
