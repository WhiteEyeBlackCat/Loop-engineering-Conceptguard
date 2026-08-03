"""
Round-0 bootstrap: build the baseline champion and record the starting state.

Trains the Sequential CBM on biased_train_v0, seeds the regression suite with
the KNOWN object-hue distribution shifts (the shortcut we built by design),
evaluates with the protected Verifier, and writes STATE + hash-chained ledger +
budget. Does NOT git-commit (the caller commits, then records the champion
commit pointer) so champion == commit stays honest.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "protected"))
sys.path.insert(0, str(ROOT / "tools"))
import numpy as np
import task_spec as T
import data_access as D
import environments as ENV
import budget_tracker as B
import run_ledger as L
import loop_state as S
import final_evaluator as EV
from train_cbm import train_sequential_cbm

CKPT = ROOT / "checkpoints" / "round0_champion.pt"

# Seed regression suite: the object-hue shift is known-by-construction to the
# human contract. The loop will DISCOVER whether other factors also leak.
SEED_ENVS = [
    ENV.EnvSpec("env_001_obj_hue_permute", "hue_permute", n_per_label=400, seed=1,
                note="scramble object_hue<->label link"),
    ENV.EnvSpec("env_002_obj_hue_shuffle", "hue_shuffle", n_per_label=400,
                note="remove object_hue<->label correlation"),
    ENV.EnvSpec("env_003_obj_hue_reverse", "hue_reverse", n_per_label=400,
                note="reverse object_hue<->label mapping"),
]


def main():
    dev = "cuda"
    train_idx = np.load(ROOT / "data" / "biased_train_v0.npz")["idx"]

    L.append("observation", {
        "msg": "Round 0 bootstrap: training baseline Sequential CBM on the "
               "biased training set (95% object_hue shortcut).",
        "n_train": int(len(train_idx))}, round=0)

    # ---- train baseline (charge 1 experiment slot + gpu minutes) -----------
    with B.track("round0_baseline", note="baseline sequential CBM"):
        handle, stats = train_sequential_cbm(
            train_idx, cfg={"epochs_concept": 12, "epochs_label": 6},
            out_ckpt=str(CKPT), device=dev)
    L.append("experiment", {"id": "round0_baseline", "kind": "train_cbm",
                            "train_acc": round(stats["train_acc"], 4),
                            "checkpoint": str(CKPT)}, round=0)

    # ---- seed regression suite ---------------------------------------------
    for spec in SEED_ENVS:
        if spec.name not in ENV.suite_names():
            ENV.add_environment(spec)
            L.append("environment_added", {"name": spec.name, "kind": spec.kind,
                                           "note": spec.note}, round=0)

    # ---- Verifier evaluation ------------------------------------------------
    metrics = EV.evaluate(handle, device=dev)
    L.append("result", {"id": "round0_baseline", "metrics": metrics}, round=0)

    # ---- write durable state -----------------------------------------------
    st = S.load()
    st["round"] = 0
    champ_metrics = {
        "iid_biased_acc": metrics["iid_biased_acc"],
        "balanced_acc": metrics["balanced_acc"],
        "worst_env_acc": metrics["worst_env_acc"],
        "robustness_gap": metrics["robustness_gap"],
    }
    S.set_champion(st, commit=None, checkpoint=str(CKPT),
                   metrics=champ_metrics, is_baseline=True)
    st["discovered_environments"] = ENV.suite_names()
    st["current_beliefs"] = [
        f"Baseline reaches IID biased acc {metrics['iid_biased_acc']} but "
        f"worst-env acc is only {metrics['worst_env_acc']} "
        f"(gap {metrics['robustness_gap']}) — a hidden shortcut is likely."]
    st["open_questions"] = [
        "Does the label head rely on nuisance factors (e.g. object_hue) instead "
        "of shape+scale?",
        "Is the failure in the concept encoder or the label head?"]
    st["history"] = [{"round": 0, "summary":
        f"baseline champion: IID {metrics['iid_biased_acc']}, "
        f"worst {metrics['worst_env_acc']}, gap {metrics['robustness_gap']}"}]
    S.save(st)
    L.append("decision", {"msg": "Accept baseline as Round 0 champion "
                                 "(no prior champion to beat).",
                          "metrics": champ_metrics}, round=0)

    # ---- report -------------------------------------------------------------
    print("\n=== ROUND 0 BASELINE ===")
    print("train_acc      :", round(stats["train_acc"], 4))
    print("iid_biased_acc :", metrics["iid_biased_acc"])
    print("balanced_acc   :", metrics["balanced_acc"])
    print("env_accs       :", metrics["env_accs"])
    print("worst_env_acc  :", metrics["worst_env_acc"])
    print("robustness_gap :", metrics["robustness_gap"])
    print("concept_acc    :", metrics.get("concept_acc"))
    print("intervention_acc:", metrics.get("intervention_acc"))
    print("budget         :", B.status())
    ok, msg = L.verify_chain(); print("ledger chain   :", ok, msg)


if __name__ == "__main__":
    main()
