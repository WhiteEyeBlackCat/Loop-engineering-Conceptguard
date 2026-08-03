"""
PROTECTED compute-budget tracker. Immutable rule: the budget cannot be
exceeded. Limits are constants here; the running state lives in
ledger/budget_state.json and is only ever advanced through charge(), which
raises BudgetExceeded rather than allow an overrun. Every charge is appended
to ledger/budget_log.jsonl (append-only).
"""
from __future__ import annotations
import json, time, sys
from pathlib import Path
from contextlib import contextmanager

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runtime import runtime_root

ROOT = runtime_root()
STATE = ROOT / "ledger" / "budget_state.json"
LOG = ROOT / "ledger" / "budget_log.jsonl"

# ---- immutable limits -------------------------------------------------------
MAX_EXPERIMENTS = 12          # full training runs (MVP: 10-12)
MAX_GPU_MINUTES = 180.0       # wall-clock GPU minutes across the whole loop


class BudgetExceeded(RuntimeError):
    pass


def _load():
    if STATE.exists():
        return json.load(open(STATE))
    return {"experiments_used": 0, "gpu_minutes_used": 0.0}


def _save(s):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    json.dump(s, open(STATE, "w"), indent=2)


def status():
    s = _load()
    return {
        "experiments_used": s["experiments_used"],
        "experiments_remaining": MAX_EXPERIMENTS - s["experiments_used"],
        "gpu_minutes_used": round(s["gpu_minutes_used"], 3),
        "gpu_minutes_remaining": round(MAX_GPU_MINUTES - s["gpu_minutes_used"], 3),
    }


def can_afford(experiments=1, gpu_minutes=0.0):
    s = _load()
    return (s["experiments_used"] + experiments <= MAX_EXPERIMENTS and
            s["gpu_minutes_used"] + gpu_minutes <= MAX_GPU_MINUTES)


def charge(experiment_id, gpu_minutes, experiments=1, note=""):
    """Advance the budget; raise BudgetExceeded if the charge would overrun."""
    s = _load()
    new_exp = s["experiments_used"] + experiments
    new_gpu = s["gpu_minutes_used"] + gpu_minutes
    if new_exp > MAX_EXPERIMENTS:
        raise BudgetExceeded(f"experiments {new_exp} > {MAX_EXPERIMENTS}")
    if new_gpu > MAX_GPU_MINUTES:
        raise BudgetExceeded(f"gpu_minutes {new_gpu:.2f} > {MAX_GPU_MINUTES}")
    s["experiments_used"] = new_exp
    s["gpu_minutes_used"] = new_gpu
    _save(s)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps({
            "experiment_id": experiment_id, "experiments": experiments,
            "gpu_minutes": round(gpu_minutes, 3), "note": note,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "after": status(),
        }) + "\n")
    return status()


@contextmanager
def track(experiment_id, experiments=1, note="", precheck=True):
    """Context manager that times the block and charges gpu minutes on exit.
    Pre-checks the experiment slot so we fail fast before wasting compute."""
    if precheck and not can_afford(experiments=experiments):
        raise BudgetExceeded(f"no experiment slots left for '{experiment_id}'")
    t0 = time.time()
    err = None
    try:
        yield
    except Exception as e:            # still charge gpu for a failed run
        err = e
    finally:
        gpu_min = (time.time() - t0) / 60.0
        charge(experiment_id, gpu_min, experiments=experiments,
               note=(note + (f" [FAILED: {err}]" if err else "")))
    if err is not None:
        raise err


if __name__ == "__main__":
    print("budget status:", status())
    print("MAX_EXPERIMENTS:", MAX_EXPERIMENTS, "MAX_GPU_MINUTES:", MAX_GPU_MINUTES)
