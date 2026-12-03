"""The git revision of the code that ran, recorded best-effort: ``None`` where git cannot say, never an error.

Both the parity report and the audit manifest record it, so a result can be tied to a commit and to whether the tree was dirty."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

_COMMIT = re.compile(r"[0-9a-f]{40}")


def code_revision() -> dict:
    """``{"git_commit": 40 hex digits or None, "git_dirty": bool or None}`` for the repository this module lives in."""
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=10,
                                  check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return None

    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    commit = commit.strip() if commit else None
    return {"git_commit": commit if commit and _COMMIT.fullmatch(commit) else None,
            "git_dirty": None if status is None else bool(status.strip())}


def is_code_revision(value) -> bool:
    """Whether ``value`` has exactly the shape :func:`code_revision` writes."""
    return (isinstance(value, dict) and set(value) == {"git_commit", "git_dirty"}
            and (value["git_commit"] is None or (isinstance(value["git_commit"], str) and _COMMIT.fullmatch(value["git_commit"]) is not None))
            and (value["git_dirty"] is None or type(value["git_dirty"]) is bool))
