from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from mrexp_core.instance import Instance, derive_budgets
from mrexp_core.metrics import References, objective
from mrexp_core.solution import Solution
from mrexp_core.solvers import Result, SolveStats
from mrexp_core.solvers.local import two_opt as _improve

__all__ = ["solve", "mission_energy", "solo_mission_energy", "calibrate"]


def solve(
    instance: Instance,
    *,
    refs: References | None = None,
    two_opt: bool = True,
) -> Result:
    """Build a feasible plan, assigning each subarea to whoever finishes it first."""
    started = time.perf_counter()
    solution = Solution(instance)
    iterations = 0

    # Fill, then improve, then fill again.
    while True:
        assigned = _fill(solution)
        improved = _improve(solution) if two_opt else 0
        iterations += assigned + improved
        if not assigned and not improved:
            break

    value = objective(solution, refs) if refs is not None else None
    return Result(
        solution,
        SolveStats(
            solver="greedy",
            wall_s=time.perf_counter() - started,
            status="feasible",
            iterations=iterations,
            objective=value,
            extra={
                "served": len(solution.assignment),
                "postponed": len(solution.postponed),
            },
        ),
    )


def _fill(solution: Solution) -> int:
    """Assign subareas, cheapest finisher first, until nothing more fits."""
    instance = solution.instance
    budget = instance.budget
    assigned = 0

    while True:
        best: tuple[float, int, str, int, int | None] | None = None
        for r, rid in enumerate(instance.robots):
            route = solution.routes[rid]
            for h in sorted(solution.postponed):
                if not instance.a[r, h]:
                    continue
                delta = solution.insertion_delta(rid, h)
                position: int | None = None
                if not delta.is_finite or route.energy + delta.energy > budget[r] + 1e-9:
                    found = solution.cheapest_insertion(rid, h)
                    if found is None:
                        continue
                    position, delta = found
                finish = route.time + delta.time
                key = (finish, instance.subareas[h].id, rid, h, position)
                if best is None or key < best:
                    best = key
        if best is None:
            return assigned
        _, _, rid, h, position = best
        solution.insert(rid, h, position)
        assigned += 1


def mission_energy(solution: Solution) -> dict[str, float]:
    return {rid: route.energy for rid, route in solution.routes.items()}


def solo_mission_energy(instance: Instance) -> dict[str, float]:
    out: dict[str, float] = {}
    for index, rid in enumerate(instance.robots):
        alone = np.zeros_like(instance.a)
        alone[index] = instance.a[index]
        solution = solve(replace(instance, a=alone), two_opt=True).solution
        out[rid] = solution.routes[rid].energy
    return out


def calibrate(
    instance: Instance, *, factor: float = 1.3, scale: str = "solo"
) -> tuple[Instance, Result, References]:
    if scale == "solo":
        energies = solo_mission_energy(instance)
    elif scale == "plan":
        energies = mission_energy(solve(instance).solution)
    else:
        raise ValueError(f"scale must be 'solo' or 'plan', got {scale!r}")

    budgeted = derive_budgets(instance, energies, factor=factor)
    baseline = solve(budgeted)
    refs = References.from_solution(baseline.solution)
    return budgeted, baseline, refs
