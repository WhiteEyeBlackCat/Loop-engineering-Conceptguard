"""
Independent Verifier subprocess (Maker/Checker separation).

Evaluates a checkpoint using:
  * MAIN repo's TRUSTED protected code (this file's dir) — so a Maker that
    tampered with protected/ inside its worktree cannot influence the verdict,
  * the candidate's MODEL code from --code-root/workspace/models (the candidate
    may legitimately change the architecture),
  * MAIN repo's data / eval sets / regression suite (via CONCEPTGUARD_ROOT).

Prints the metrics dict as JSON. Run by loop_driver for both the champion (main
code) and the candidate (worktree code) on the same current suite.
"""
from __future__ import annotations
import sys, json, argparse
from pathlib import Path

MAIN_PROTECTED = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--code-root", required=True,
                    help="repo root whose workspace/models defines the model")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-concepts", action="store_true")
    args = ap.parse_args()

    # trusted protected FIRST, then candidate model code
    sys.path.insert(0, str(MAIN_PROTECTED))
    sys.path.insert(0, str(Path(args.code_root) / "workspace" / "models"))
    import final_evaluator as EV
    from cbm import CBMHandle

    handle = CBMHandle.load(args.ckpt, device=args.device)
    metrics = EV.evaluate(handle, device=args.device,
                          include_concepts=not args.no_concepts)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
