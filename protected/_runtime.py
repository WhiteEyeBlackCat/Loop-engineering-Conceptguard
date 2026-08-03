"""
Shared runtime root resolver.

Per-round candidates run inside an isolated git worktree, but the append-only
runtime state — ledger, budget, regression suite, loop state, checkpoints — and
the raw data must be SHARED and always live in the MAIN repo. Otherwise a
rejected worktree, when removed, would take the record of its failed experiment
with it (violating the immutable rule that failed experiments are never
deleted), and the gitignored dataset wouldn't exist inside the worktree.

The driver sets CONCEPTGUARD_ROOT to the main repo path before running anything
in a worktree. When unset (normal operation from the main tree), it defaults to
the repo root (parent of protected/).
"""
from __future__ import annotations
import os
from pathlib import Path


def runtime_root() -> Path:
    env = os.environ.get("CONCEPTGUARD_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parent.parent
