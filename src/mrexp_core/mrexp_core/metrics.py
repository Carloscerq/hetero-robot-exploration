"""The objective, its normalization and the reported metrics.

```
min  α · (T / T_ref)  +  (1 − α) · (E_total / E_ref)  +  M · Σ_h (u_h / Σ u_h) z_h
```

``T_ref`` and ``E_ref`` come from the greedy plan of the same instance. The
ALNS searches on a smoothed surrogate (:func:`search_cost`) and reports
:func:`objective`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from mrexp_core.solution import Solution

__all__ = [
    "References",
    "objective",
    "surrogate",
    "search_cost",
    "reassignment",
    "epsilon_feasible",
    "plan_churn",
    "summary",
]

DEFAULT_ALPHA = 0.5
DEFAULT_BIG_M = 10.0
DEFAULT_BETA = 0.1


@dataclass(frozen=True)
class References:
    """``T_ref`` / ``E_ref``: the greedy plan's makespan and energy."""

    time: float
    energy: float
    source: str = "greedy"

    @classmethod
    def from_solution(cls, solution: Solution, source: str = "greedy") -> "References":
        return cls(solution.makespan, solution.total_energy, source)

    @property
    def safe_time(self) -> float:
        """Avoid zero references (``H = ∅``), which would make the objective ``nan``."""
        return self.time if self.time > 0 else 1.0

    @property
    def safe_energy(self) -> float:
        return self.energy if self.energy > 0 else 1.0


def objective(
    solution: Solution,
    refs: References,
    *,
    alpha: float = DEFAULT_ALPHA,
    big_m: float = DEFAULT_BIG_M,
) -> float:
    """The scalarized bi-objective. Lower is better.

    ``alpha = 1`` minimizes makespan, ``alpha = 0`` energy. The postponement term
    is the fraction of unexplored area left undone.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return (
        alpha * solution.makespan / refs.safe_time
        + (1.0 - alpha) * solution.total_energy / refs.safe_energy
        + big_m * postponed_fraction(solution)
    )


def surrogate(solution: Solution, *, beta: float = DEFAULT_BETA) -> float:
    """``max_r c_r + β · Σ_r c_r``: the min-max term with a gradient for local search."""
    times = [r.time for r in solution.routes.values()]
    return (max(times) if times else 0.0) + beta * sum(times)


def reassignment(
    solution: Solution,
    prev_owner: Mapping[int, str],
    free: frozenset[str] | set[str] = frozenset(),
) -> float:
    """Fraction of the current plan's assignments this solution changes.

    ``prev_owner`` maps subarea positions to their current robot; new subareas
    cost nothing and postponing counts as a change. Work moved to a ``free``
    robot (one with nothing left to do) is not counted.
    """
    if not prev_owner:
        return 0.0
    moved = sum(
        1
        for h, rid in prev_owner.items()
        if (owner := solution.owner(h)) != rid and owner not in free
    )
    return moved / len(prev_owner)


def search_cost(
    solution: Solution,
    refs: References,
    *,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    big_m: float = DEFAULT_BIG_M,
) -> float:
    """What a search minimizes: :func:`objective` with the max term smoothed.

    ```
    alpha · (max_r c_r + beta · Sum_r c_r) / T_ref
      + (1 - alpha) · E_total / E_ref
      + M · Sum_h (u_h / Sum u_h) z_h
    ```

    Equal to :func:`objective` at ``beta = 0``. The energy and postponement terms
    must stay, or the search drifts to makespan-only or empty solutions.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return (
        alpha * surrogate(solution, beta=beta) / refs.safe_time
        + (1.0 - alpha) * solution.total_energy / refs.safe_energy
        + big_m * postponed_fraction(solution)
    )


def postponed_fraction(solution: Solution) -> float:
    """Share of the instance's unexplored area left for a later horizon."""
    subareas = solution.instance.subareas
    total = sum(h.unknown_area for h in subareas)
    if total <= 0:
        return 0.0
    left = sum(subareas[h].unknown_area for h in solution.postponed)
    return left / total


def epsilon_feasible(solution: Solution, t_max: float, *, tol: float = 1e-6) -> bool:
    """The ε-constraint: ``T ≤ T_max``."""
    return solution.makespan <= t_max + tol


def plan_churn(previous: Solution, current: Solution) -> float:
    """Fraction of assignments that changed between horizons, compared by subarea id."""
    before = {
        previous.instance.subareas[h].id: rid for h, rid in previous.assignment.items()
    }
    after = {
        current.instance.subareas[h].id: rid for h, rid in current.assignment.items()
    }
    shared = set(before) | set(after)
    if not shared:
        return 0.0
    changed = sum(1 for hid in shared if before.get(hid) != after.get(hid))
    return changed / len(shared)


def summary(
    solution: Solution,
    refs: References | None = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    big_m: float = DEFAULT_BIG_M,
) -> dict[str, object]:
    """One row of metrics."""
    out: dict[str, object] = {
        "makespan_s": round(solution.makespan, 3),
        "energy_wh": round(solution.total_energy, 3),
        "idle_energy_wh": round(solution.idle_energy, 3),
        "distance_m": round(solution.total_distance, 3),
        "served": len(solution.assignment),
        "postponed": len(solution.postponed),
        "postponed_area_fraction": round(postponed_fraction(solution), 4),
        "surrogate": round(surrogate(solution), 3),
        "route_times_s": {
            rid: round(r.time, 3) for rid, r in solution.routes.items()
        },
        "route_energy_wh": {
            rid: round(r.energy, 3) for rid, r in solution.routes.items()
        },
    }
    if refs is not None:
        out["objective"] = round(objective(solution, refs, alpha=alpha, big_m=big_m), 6)
        out["alpha"] = alpha
        out["t_ref_s"] = round(refs.time, 3)
        out["e_ref_wh"] = round(refs.energy, 3)
    return out
