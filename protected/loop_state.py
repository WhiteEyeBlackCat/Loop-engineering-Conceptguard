"""
PROTECTED durable loop state (loop-engineering "Memory / State" spine).

Source of truth: state/state.json (machine-readable). STATE.md is a rendered
human view kept in sync by render_state_md(). The Maker sub-agent never writes
state directly (STATE.md and state/** are denylisted in gate.yaml); only the
driver/Verifier advance it via the helpers here.

State is more than "best score": it carries beliefs, open questions, discovered
environments, rejected hypotheses and failed changes, so the NEXT round's
decision is grounded in accumulated evidence.
"""
from __future__ import annotations
import json, time, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runtime import runtime_root

ROOT = runtime_root()
STATE_JSON = ROOT / "state" / "state.json"
STATE_MD = ROOT / "STATE.md"

INITIAL = {
    "round": 0,
    "champion_commit": None,
    "champion_checkpoint": None,
    "metrics": {                      # champion metrics (filled by baseline)
        "iid_biased_acc": None,
        "balanced_acc": None,
        "worst_env_acc": None,
        "robustness_gap": None,
    },
    "baseline_iid_biased_acc": None,  # frozen reference for the δ constraint
    "current_beliefs": [],
    "open_questions": [],
    "discovered_environments": [],    # names present in the regression suite
    "rejected_hypotheses": [],
    "failed_changes": [],             # [{commit/candidate, reason}]
    "consecutive_no_improve": 0,
    "history": [],                    # per-round summary log
    "updated_ts": None,
}


def load():
    if STATE_JSON.exists():
        return json.load(open(STATE_JSON))
    return json.loads(json.dumps(INITIAL))


def save(state):
    state["updated_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    STATE_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(state, open(STATE_JSON, "w"), indent=2)
    render_state_md(state)
    return state


def init_state(force=False):
    if STATE_JSON.exists() and not force:
        return load()
    return save(json.loads(json.dumps(INITIAL)))


def set_champion(state, commit, checkpoint, metrics, is_baseline=False):
    state["champion_commit"] = commit
    state["champion_checkpoint"] = checkpoint
    state["metrics"] = metrics
    if is_baseline:
        state["baseline_iid_biased_acc"] = metrics.get("iid_biased_acc")
    return state


def _fmt(v):
    return "—" if v is None else v


def render_state_md(state):
    m = state["metrics"]
    lines = [
        "# STATE.md — ConceptGuard Loop (rendered; do not hand-edit)",
        "",
        "> Source of truth: `state/state.json`, written by "
        "`protected/loop_state.py`. Denylisted for the Maker in `gate.yaml`.",
        "",
        f"- **round:** {state['round']}",
        f"- **champion_commit:** {_fmt(state['champion_commit'])}",
        f"- **champion_checkpoint:** {_fmt(state['champion_checkpoint'])}",
        f"- **updated:** {_fmt(state['updated_ts'])}",
        "",
        "## Champion metrics",
        f"- iid_biased_acc: {_fmt(m['iid_biased_acc'])}",
        f"- balanced_acc: {_fmt(m['balanced_acc'])}",
        f"- worst_env_acc: {_fmt(m['worst_env_acc'])}",
        f"- robustness_gap: {_fmt(m['robustness_gap'])}",
        f"- baseline_iid_biased_acc (δ reference): {_fmt(state['baseline_iid_biased_acc'])}",
        "",
        "## Current beliefs",
        *([f"- {b}" for b in state["current_beliefs"]] or ["- (none yet)"]),
        "",
        "## Open questions",
        *([f"- {q}" for q in state["open_questions"]] or ["- (none yet)"]),
        "",
        "## Discovered environments (regression suite)",
        *([f"- {e}" for e in state["discovered_environments"]] or ["- (none yet)"]),
        "",
        "## Rejected hypotheses",
        *([f"- {h}" for h in state["rejected_hypotheses"]] or ["- (none yet)"]),
        "",
        "## Failed / rolled-back changes",
        *([f"- {c}" for c in state["failed_changes"]] or ["- (none yet)"]),
        "",
        "## Round history",
        *([f"- r{h.get('round')}: {h.get('summary')}" for h in state["history"]]
          or ["- (none yet)"]),
        "",
    ]
    STATE_MD.write_text("\n".join(lines))


if __name__ == "__main__":
    s = init_state(force=True)
    print("initialised state at round", s["round"])
    print("STATE.md written:", STATE_MD.exists())
