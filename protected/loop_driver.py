"""
PROTECTED round orchestrator for the ConceptGuard loop, driven by `/loop`.

Thin: it wires together the loop-engineering CLIs + the domain Verifier. It does
NOT re-implement worktrees, path policy, or the circuit breaker.

  worktree isolation  -> loop-worktree   (@cobusgreyling/loop-worktree)
  static path policy  -> loop-gate       (gate.yaml)
  circuit breaker     -> loop-context    (ledger/loop-ledger.json)
  metric decision     -> protected/metric_gate.py   (objective.yaml)  [domain]
  independent verify  -> protected/_verify_candidate.py (final_evaluator) [domain]
  compute budget      -> protected/budget_tracker.py               [domain]
  audit ledger/state  -> run_ledger (hash-chained) + loop_state (STATE.md)

Per round:
  begin_round()  -> loop-worktree create at champion commit; Maker acts inside.
  finalize_round -> verify champion & candidate; loop-gate(paths) + metric_gate
                    + tests + loop-context(breaker) -> accept/reject/escalate;
                    accept ff-merges + tags a new champion; reject/escalate mark
                    the worktree; STATE + ledger + loop-run-log.md updated.
"""
from __future__ import annotations
import sys, json, subprocess, shutil, os, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runtime import runtime_root
import loop_state as S
import run_ledger as L
import budget_tracker as B
import environments as ENV
import metric_gate as MG
import final_evaluator as EV

MAIN = runtime_root()
BIN = MAIN / "node_modules" / ".bin"
CKPTS = MAIN / "checkpoints"
WT_DIR = MAIN / ".loop-worktrees"
LOOP_LEDGER = MAIN / "ledger" / "loop-ledger.json"
RUN_LOG = MAIN / "loop-run-log.md"


# ------------------------------ shell helpers -------------------------------
def _git(*args, cwd=MAIN, check=True):
    r = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def _tool(name, *args, check=False):
    """Run a loop-engineering CLI from node_modules/.bin. Returns (code, stdout)."""
    r = subprocess.run([str(BIN / name), *args], cwd=str(MAIN),
                       capture_output=True, text=True)
    if check and r.returncode not in (0,):
        raise RuntimeError(f"{name} {' '.join(args)} -> {r.returncode}: {r.stderr.strip()}")
    return r.returncode, r.stdout.strip()


def _tool_json(name, *args):
    code, out = _tool(name, *args)
    if not out:
        return code, {}
    try:                                  # tools may pretty-print multi-line JSON
        return code, json.loads(out)
    except json.JSONDecodeError:
        try:
            return code, json.loads(out.splitlines()[-1])
        except json.JSONDecodeError:
            return code, {"raw": out}


# ------------------------------ loop-ledger ---------------------------------
def _append_attempt(action, outcome, signature=""):
    if LOOP_LEDGER.exists():
        led = json.load(open(LOOP_LEDGER))
    else:
        led = {"goal": "maximise worst-environment accuracy without collapsing IID",
               "startedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ"), "attempts": []}
    led["attempts"].append({"action": action, "outcome": outcome,
                            "errorSignature": signature})
    json.dump(led, open(LOOP_LEDGER, "w"), indent=2)


def _breaker():
    """loop-context circuit breaker over the loop ledger."""
    obj = MG.load_objective()
    npro = obj["termination"]["no_improve_stop_rounds"]
    code, res = _tool_json("loop-context", "--check", "--ledger", str(LOOP_LEDGER),
                           "--no-progress", str(npro), "--stagnation", str(npro),
                           "--max-iterations", "99", "--json")
    return res  # {shouldContinue, escalate, trigger, reason}


def _run_log(entry):
    with open(RUN_LOG, "a") as f:
        f.write("\n```json\n" + json.dumps(entry, indent=2) + "\n```\n")


# ------------------------------- begin round --------------------------------
def begin_round():
    st = S.load()
    rnd = st["round"] + 1
    run_id = f"round{rnd}"
    champion_commit = st["champion_commit"]
    _tool("loop-worktree", "cleanup", "--status", "rejected,escalated,merged", "--force")
    # clear any stale worktree/branch for this run id (e.g. from an aborted round)
    _git("worktree", "remove", "--force", str(WT_DIR / run_id), check=False)
    _git("worktree", "prune", check=False)
    _git("branch", "-D", f"loop/{run_id}", check=False)
    _tool("loop-worktree", "create", "--run-id", run_id, "--pattern", "conceptguard",
          "--base", champion_commit, check=True)
    wt = WT_DIR / run_id
    L.append("observation", {"event": "round_begin", "round": rnd,
                             "champion_commit": champion_commit,
                             "worktree": str(wt)}, round=rnd)
    return {"round": rnd, "run_id": run_id, "worktree": str(wt),
            "branch": f"loop/{run_id}", "champion_commit": champion_commit,
            "champion_checkpoint": st["champion_checkpoint"],
            "candidate_ckpt": str(CKPTS / f"round{rnd}_candidate.pt"),
            "env": {"CONCEPTGUARD_ROOT": str(MAIN)},
            "open_questions": st["open_questions"],
            "current_beliefs": st["current_beliefs"],
            "champion_metrics": st["metrics"]}


# --------------------------------- verify -----------------------------------
def _verify(ckpt, code_root, device="cuda", include_concepts=True):
    env = dict(os.environ, CONCEPTGUARD_ROOT=str(MAIN))
    cmd = [sys.executable, str(MAIN / "protected" / "_verify_candidate.py"),
           "--ckpt", str(ckpt), "--code-root", str(code_root), "--device", device]
    if not include_concepts:
        cmd.append("--no-concepts")
    r = subprocess.run(cmd, cwd=str(MAIN), capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"verify failed for {ckpt}: {r.stderr.strip()[-800:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


# -------------------------------- finalize ----------------------------------
def _worktree_changed_files(wt):
    """Authoritative list of changed paths in the worktree (don't trust the
    Maker's self-report for the gate). Covers modified + untracked."""
    porcelain = _git("status", "--porcelain", cwd=wt, check=False)
    files = []
    for line in porcelain.splitlines():
        line = line.strip()                     # tolerate stripped leading col
        if not line:
            continue
        parts = line.split(None, 1)             # <status> <path> (column-independent)
        if len(parts) < 2:
            continue
        p = parts[1].strip().strip('"')
        if " -> " in p:                         # rename: take the destination
            p = p.split(" -> ", 1)[1]
        files.append(p)
    return files


def finalize_round(round_info, candidate_ckpt, changed_files=None,
                   new_dependencies=None, maker_report=None, device="cuda"):
    rnd = round_info["round"]
    run_id = round_info["run_id"]
    wt = Path(round_info["worktree"])
    new_dependencies = new_dependencies or []
    maker_report = maker_report or {}
    t0 = time.time()
    if changed_files is None:                      # authoritative from git
        changed_files = _worktree_changed_files(wt)

    # 1. independent verification on the CURRENT suite (may include added envs)
    champ = _verify(round_info["champion_checkpoint"], MAIN, device)
    cand = _verify(candidate_ckpt, wt, device)
    regressions = EV.check_regressions(champ["env_accs"], cand["env_accs"])

    # 2. static path policy (loop-gate) + dependency check
    paths_csv = ",".join(changed_files) if changed_files else ""
    gate_code, gate_res = _tool_json("loop-gate", "check", "--action", "auto-merge",
                                     "--paths", paths_csv, "--json")
    path_escalate = (gate_code == 2)
    dep_escalate = len(new_dependencies) > 0

    # 3. tests + ledger integrity
    sys.path.insert(0, str(MAIN / "tools"))
    import agent_tools as A
    tests = A.run_tests()
    ok_chain, _ = L.verify_chain()

    # 4. decide
    if path_escalate or dep_escalate:
        decision = "escalate"
        reasons = ([gate_res.get("reason") or "path policy escalation"] if path_escalate else []) + \
                  ([f"adds dependencies {new_dependencies}"] if dep_escalate else [])
    elif not tests["all_pass"] or not ok_chain:
        decision = "reject"
        reasons = [f"tests={tests}", f"ledger_chain_ok={ok_chain}"]
    else:
        mv = MG.metric_verdict(cand, champ, regressions)
        decision, reasons = mv["decision"], mv["reasons"]

    # 5. record attempt + run circuit breaker
    sig = "accept" if decision == "accept" else ";".join(str(r) for r in reasons if r)[:80]
    _append_attempt(maker_report.get("action", "candidate"),
                    "success" if decision == "accept" else "failure", sig)
    breaker = _breaker()

    L.append("result", {"round": rnd, "candidate_metrics": cand,
                        "champion_on_current_suite": champ,
                        "regressions": regressions}, round=rnd)
    L.append("verification", {"round": rnd, "decision": decision, "reasons": reasons,
                              "loop_gate": gate_res, "breaker": breaker}, round=rnd)

    # 6. apply
    if decision == "accept":
        _accept(rnd, run_id, wt, candidate_ckpt, cand, maker_report)
    elif decision == "reject":
        _reject(rnd, run_id, candidate_ckpt, reasons, cand, maker_report)
    else:
        _escalate(rnd, run_id, reasons, maker_report)

    _run_log({"run_id": f"round-{rnd}", "pattern": "conceptguard",
              "hypothesis": maker_report.get("hypothesis", ""),
              "action": maker_report.get("action", ""),
              "candidate": {"iid": cand.get("iid_biased_acc"),
                            "worst": cand.get("worst_env_acc"),
                            "gap": cand.get("robustness_gap")},
              "decision": decision, "duration_s": round(time.time() - t0, 1),
              "escalations": 1 if decision == "escalate" else 0,
              "outcome": {"accept": "champion-updated", "reject": "rolled-back",
                          "escalate": "escalated"}[decision]})

    return {"round": rnd, "decision": decision, "reasons": reasons,
            "candidate_metrics": {k: cand.get(k) for k in
                ("iid_biased_acc", "balanced_acc", "worst_env_acc", "robustness_gap")},
            "regressions": regressions,
            "should_continue": bool(breaker.get("shouldContinue", True)) and
                               not MG.is_objective_reached(cand.get("worst_env_acc")),
            "breaker": breaker,
            "objective_reached": MG.is_objective_reached(cand.get("worst_env_acc"))}


def _accept(rnd, run_id, wt, candidate_ckpt, cand, maker_report):
    _git("add", "-A", "workspace", "tools", cwd=wt, check=False)
    msg = (f"Round {rnd} champion (ACCEPT): worst {cand['worst_env_acc']}, "
           f"IID {cand['iid_biased_acc']}, gap {cand['robustness_gap']}\n\n"
           f"{maker_report.get('hypothesis','')}\n\n"
           "Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>")
    _git("commit", "-q", "--allow-empty", "-m", msg, cwd=wt)
    new_commit = _git("rev-parse", "HEAD", cwd=wt)
    _git("merge", "--ff-only", f"loop/{run_id}")
    _git("tag", "-f", f"champion-round{rnd}", new_commit)
    champ_ckpt = CKPTS / f"round{rnd}_champion.pt"
    shutil.copyfile(candidate_ckpt, champ_ckpt)

    st = S.load()
    prev_worst = st["metrics"].get("worst_env_acc")
    st["round"] = rnd
    st["champion_commit"] = new_commit
    st["champion_checkpoint"] = str(champ_ckpt)
    st["metrics"] = {k: cand[k] for k in
                     ("iid_biased_acc", "balanced_acc", "worst_env_acc", "robustness_gap")}
    st["discovered_environments"] = ENV.suite_names()
    st["consecutive_no_improve"] = 0
    if maker_report.get("belief"):
        st["current_beliefs"] = [maker_report["belief"]] + st["current_beliefs"][:4]
    if maker_report.get("open_questions"):
        st["open_questions"] = maker_report["open_questions"]
    st["history"].append({"round": rnd, "summary":
        f"ACCEPT: worst {cand['worst_env_acc']} (was {prev_worst}), IID {cand['iid_biased_acc']}"})
    S.save(st)
    L.append("decision", {"round": rnd, "decision": "accept",
                          "new_champion_commit": new_commit, "metrics": st["metrics"]}, round=rnd)
    _tool("loop-worktree", "mark", "--run-id", run_id, "--status", "merged")
    _tool("loop-worktree", "cleanup", "--status", "merged", "--force")


def _reject(rnd, run_id, candidate_ckpt, reasons, cand, maker_report):
    if Path(candidate_ckpt).exists():
        shutil.copyfile(candidate_ckpt, CKPTS / f"round{rnd}_candidate_rejected.pt")
    st = S.load()
    st["round"] = rnd
    st["consecutive_no_improve"] += 1
    st["failed_changes"].append({"round": rnd, "reason": "; ".join(reasons),
                                 "candidate_metrics": {k: cand.get(k) for k in
                                 ("iid_biased_acc", "worst_env_acc")}})
    if maker_report.get("hypothesis"):
        st["rejected_hypotheses"] = ([maker_report["hypothesis"]] + st["rejected_hypotheses"])[:8]
    st["discovered_environments"] = ENV.suite_names()
    st["history"].append({"round": rnd, "summary": f"REJECT: {'; '.join(reasons)[:120]}"})
    S.save(st)
    L.append("decision", {"round": rnd, "decision": "reject", "reasons": reasons}, round=rnd)
    _tool("loop-worktree", "mark", "--run-id", run_id, "--status", "rejected")
    _tool("loop-worktree", "cleanup", "--status", "rejected", "--force")


def _escalate(rnd, run_id, reasons, maker_report):
    st = S.load()
    st["round"] = rnd
    st["history"].append({"round": rnd, "summary": f"ESCALATE: {'; '.join(reasons)[:120]}"})
    S.save(st)
    L.append("decision", {"round": rnd, "decision": "escalate", "reasons": reasons}, round=rnd)
    _tool("loop-worktree", "mark", "--run-id", run_id, "--status", "escalated")
    # worktree intentionally left in place for the Human Gate


def status():
    st = S.load()
    return {"round": st["round"], "champion_commit": st["champion_commit"],
            "metrics": st["metrics"], "budget": B.status(),
            "consecutive_no_improve": st["consecutive_no_improve"],
            "n_environments": len(ENV.suite_names()),
            "objective_reached": MG.is_objective_reached(st["metrics"].get("worst_env_acc"))}


if __name__ == "__main__":
    print(json.dumps(status(), indent=2))
