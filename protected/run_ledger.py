"""
PROTECTED research ledger — append-only, hash-chained.

Immutable rules: all experiments must be logged; failed experiments cannot be
deleted; the research trail must be auditable and reproducible. Each entry
carries a sequence number and a SHA-256 that chains to the previous entry, so
any deletion or edit of history is detectable via verify_chain().

Entry kinds (free-form data payload per kind):
  observation, hypothesis, experiment, result, decision, rejection,
  rollback, open_question, note, environment_added, verification
"""
from __future__ import annotations
import json, hashlib, time, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runtime import runtime_root

ROOT = runtime_root()
LEDGER = ROOT / "ledger" / "research_ledger.jsonl"

VALID_KINDS = {
    "observation", "hypothesis", "experiment", "result", "decision",
    "rejection", "rollback", "open_question", "note",
    "environment_added", "verification",
}
GENESIS = "0" * 64


def _entries_raw():
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in open(LEDGER) if l.strip()]


def _hash_entry(e):
    payload = json.dumps({k: e[k] for k in
                          ("seq", "kind", "round", "data", "ts", "prev_hash")},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def append(kind, data, round=None):
    if kind not in VALID_KINDS:
        raise ValueError(f"unknown ledger kind '{kind}' (allowed: {sorted(VALID_KINDS)})")
    entries = _entries_raw()
    seq = len(entries)
    prev_hash = entries[-1]["hash"] if entries else GENESIS
    e = {"seq": seq, "kind": kind, "round": round, "data": data,
         "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "prev_hash": prev_hash}
    e["hash"] = _hash_entry(e)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(e) + "\n")
    return seq


def entries(kind=None, round=None):
    out = _entries_raw()
    if kind is not None:
        out = [e for e in out if e["kind"] == kind]
    if round is not None:
        out = [e for e in out if e["round"] == round]
    return out


def verify_chain():
    """Return (ok, message). Detects deletion/edits of ledger history."""
    prev = GENESIS
    for i, e in enumerate(_entries_raw()):
        if e["seq"] != i:
            return False, f"seq gap at position {i} (got {e['seq']})"
        if e["prev_hash"] != prev:
            return False, f"broken chain at seq {e['seq']}"
        if _hash_entry(e) != e["hash"]:
            return False, f"tampered entry at seq {e['seq']}"
        prev = e["hash"]
    return True, f"chain OK ({len(_entries_raw())} entries)"


def render(last=None):
    es = _entries_raw()
    if last:
        es = es[-last:]
    lines = []
    for e in es:
        head = f"[{e['seq']:03d}] r{e['round']} {e['kind'].upper()} {e['ts']}"
        lines.append(head)
        d = e["data"]
        if isinstance(d, dict):
            for k, v in d.items():
                lines.append(f"      {k}: {v}")
        else:
            lines.append(f"      {d}")
    return "\n".join(lines)


if __name__ == "__main__":
    ok, msg = verify_chain()
    print("verify_chain:", ok, "-", msg)
    print(f"entries: {len(_entries_raw())}")
    if _entries_raw():
        print(render(last=5))
