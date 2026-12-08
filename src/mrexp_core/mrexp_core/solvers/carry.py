from __future__ import annotations

from typing import Mapping, Sequence

from mrexp_core.instance import Instance
from mrexp_core.solution import Solution
from mrexp_core.solvers import greedy

__all__ = ["carry_over", "previous_owner"]


def carry_over(
    instance: Instance,
    previous: Mapping[str, Sequence[int]],
    *,
    fill: bool = True,
) -> Solution:
    """``previous`` (robot -> subarea ids, in route order) on ``instance``."""
    position = {sub.id: h for h, sub in enumerate(instance.subareas)}
    solution = Solution(instance)
    for rid in instance.robots:
        for sid in previous.get(rid, ()):
            h = position.get(int(sid))
            if h is not None and solution.can_insert(rid, h):
                solution.insert(rid, h)
    if fill:
        greedy._fill(solution)
    return solution


def previous_owner(
    instance: Instance, previous: Mapping[str, Sequence[int]]
) -> dict[int, str]:
    """Subarea position -> robot, for the subareas ``previous`` assigned that
    ``instance`` still holds."""
    position = {sub.id: h for h, sub in enumerate(instance.subareas)}
    out: dict[int, str] = {}
    for rid, sids in previous.items():
        if rid not in instance.robots:
            continue
        for sid in sids:
            h = position.get(int(sid))
            if h is not None:
                out[h] = rid
    return out
