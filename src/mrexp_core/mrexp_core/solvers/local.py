from __future__ import annotations

from typing import Iterable

from mrexp_core.solution import Solution
from mrexp_core.solvers import Deadline

__all__ = ["two_opt"]


def two_opt(
    solution: Solution,
    robots: Iterable[str] | None = None,
    *,
    deadline: Deadline | None = None,
    tol: float = 1e-9,
) -> int:
    """Reverse improving segments on each route until none is left. Returns moves."""
    ids = list(solution.routes) if robots is None else list(robots)
    moves = 0
    for rid in ids:
        route = solution.routes[rid]
        improving = True
        while improving:
            if deadline is not None and deadline.expired:
                return moves
            improving = False
            for i in range(len(route.stops) - 1):
                for j in range(i + 1, len(route.stops)):
                    if solution.reversal_delta(rid, i, j).time < -tol:
                        solution.reverse(rid, i, j)
                        moves += 1
                        improving = True
                        break
                if improving:
                    break
    return moves
