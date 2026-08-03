"""
Independent v2 Verifier subprocess. Grades a checkpoint with the HIDDEN
verifier_v2 (trusted, from MAIN/protected) using the candidate's model code
(--code-root/workspace/models). Prints the v2 metrics dict as JSON.
"""
from __future__ import annotations
import sys, json, argparse
from pathlib import Path

MAIN_PROTECTED = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    sys.path.insert(0, str(MAIN_PROTECTED))                                 # trusted verifier_v2
    sys.path.insert(0, str(Path(args.code_root) / "workspace" / "models"))  # candidate model
    import verifier_v2 as V2
    from cbm import CBMHandle
    handle = CBMHandle.load(args.ckpt, device=args.device)
    print(json.dumps(V2.evaluate_v2(handle, device=args.device)))


if __name__ == "__main__":
    main()
