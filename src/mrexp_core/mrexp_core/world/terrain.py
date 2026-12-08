"""Terrain tags: the a_rh accessibility mask.

A robot may occupy a cell iff its tag is in the robot's ``terrain:`` list.
"""

from __future__ import annotations

FLAT = "flat"
NARROW = "narrow"
ROUGH = "rough"

#: Tag -> code stored in Grid.terrain (uint8).
TERRAIN_CODES: dict[str, int] = {FLAT: 0, NARROW: 1, ROUGH: 2}
_NAMES: dict[int, str] = {v: k for k, v in TERRAIN_CODES.items()}


def terrain_code(tag: str) -> int:
    try:
        return TERRAIN_CODES[tag]
    except KeyError:
        raise ValueError(
            f"unknown terrain tag {tag!r}; known tags: {sorted(TERRAIN_CODES)}"
        ) from None


def terrain_name(code: int) -> str:
    try:
        return _NAMES[int(code)]
    except KeyError:
        raise ValueError(f"unknown terrain code {code!r}") from None
