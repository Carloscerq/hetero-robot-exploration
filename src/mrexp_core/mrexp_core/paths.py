"""Locating configs/ from either tier. Resolution order:

1. ``$MREXP_CONFIG_DIR``
2. the repo root, found by walking up from this file
3. ``$COLCON_PREFIX_PATH``/../configs
"""

from __future__ import annotations

import os
from pathlib import Path

_MARKERS = ("configs", "docs", ".git")


def repo_root() -> Path:
    """Walk up from this file until a directory looks like the repo root."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if all((parent / m).exists() for m in _MARKERS[:2]):
            return parent
        if (parent / ".git").exists() and (parent / "configs").exists():
            return parent
    # Fall back to <workspace>/src/mrexp_core/mrexp_core/paths.py -> workspace
    return here.parents[3]


def config_dir() -> Path:
    """Directory holding fleet/ and worlds/."""
    env = os.environ.get("MREXP_CONFIG_DIR")
    if env:
        path = Path(env).expanduser().resolve()
        if path.is_dir():
            return path
        raise FileNotFoundError(f"MREXP_CONFIG_DIR={env} is not a directory")

    candidate = repo_root() / "configs"
    if candidate.is_dir():
        return candidate

    for prefix in os.environ.get("COLCON_PREFIX_PATH", "").split(os.pathsep):
        if not prefix:
            continue
        candidate = Path(prefix).parent / "configs"
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        "configs/ not found. Set MREXP_CONFIG_DIR to the directory holding "
        "fleet/ and worlds/."
    )


def fleet_dir() -> Path:
    return config_dir() / "fleet"


def worlds_dir() -> Path:
    return config_dir() / "worlds"
