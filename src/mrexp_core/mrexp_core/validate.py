"""Is this solution legal? One predicate per constraint, independent of the solvers.

:func:`costs_consistent` also compares cached costs against a recompute.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

from mrexp_core.solution import Solution

__all__ = [
    "Violation",
    "Report",
    "validate",
    "PREDICATES",
    "assignment",
    "accessibility",
    "arcs_match_assignment",
    "route_structure",
    "connectivity",
    "makespan",
    "energy",
    "costs_consistent",
]

TOL = 1e-6


@dataclass(frozen=True)
class Violation:
    """One broken constraint, named so a test can assert on the name."""

    code: str
    detail: str
    robot: str | None = None
    subarea: int | None = None
    """Subarea **id**, not position: it is what survives a re-partition."""

    def __str__(self) -> str:  # pragma: no cover
        where = f" [{self.robot}]" if self.robot else ""
        what = f" h={self.subarea}" if self.subarea is not None else ""
        return f"{self.code}{where}{what}: {self.detail}"


@dataclass(frozen=True)
class Report:
    violations: tuple[Violation, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.violations

    def __bool__(self) -> bool:
        return self.ok

    @property
    def codes(self) -> set[str]:
        return {v.code for v in self.violations}

    def raise_if_invalid(self) -> None:
        if self.violations:
            raise ValueError(
                "invalid solution: " + "; ".join(str(v) for v in self.violations)
            )

    def __str__(self) -> str:  # pragma: no cover
        return "valid" if self.ok else "\n".join(str(v) for v in self.violations)


def assignment(solution: Solution, tol: float = TOL) -> Iterator[Violation]:
    """C1: ``Σ_r y_rh + z_h = 1``: served exactly once, or postponed."""
    counts: dict[int, list[str]] = {}
    for rid, route in solution.routes.items():
        for h in route.stops:
            counts.setdefault(h, []).append(rid)

    inst = solution.instance
    for h, holders in counts.items():
        if len(holders) > 1:
            yield Violation(
                "assignment",
                f"served by {len(holders)} robots ({', '.join(holders)})",
                subarea=inst.subareas[h].id,
            )
    accounted = set(counts) | solution.postponed
    missing = set(range(inst.n_subareas)) - accounted
    for h in sorted(missing):
        yield Violation(
            "assignment", "neither served nor postponed", subarea=inst.subareas[h].id
        )


def accessibility(solution: Solution, tol: float = TOL) -> Iterator[Violation]:
    """C2: ``y_rh ≤ a_rh``: the terrain mask and reachability."""
    inst = solution.instance
    for rid, route in solution.routes.items():
        for h in route.stops:
            if not inst.a[route.index, h]:
                sub = inst.subareas[h]
                yield Violation(
                    "accessibility",
                    f"{rid} cannot serve a {sub.tag!r} subarea here "
                    f"(tag allowed: {inst.spec(rid).can_enter(sub.tag)})",
                    robot=rid,
                    subarea=sub.id,
                )


def arcs_match_assignment(solution: Solution, tol: float = TOL) -> Iterator[Violation]:
    """C3: every arc a route uses is in ``A_r``, and no stop repeats."""
    inst = solution.instance
    for rid, route in solution.routes.items():
        seen: set[int] = set()
        for h in route.stops:
            if h in seen:
                yield Violation(
                    "arcs_match_assignment",
                    "visited twice on the same route",
                    robot=rid,
                    subarea=inst.subareas[h].id,
                )
            seen.add(h)

        nodes = [inst.origin_node[rid], *(inst.node_of_subarea[inst.subareas[h].id] for h in route.stops), inst.base_node]
        for i, j in zip(nodes, nodes[1:]):
            if not np.isfinite(inst.d[route.index, i, j]):
                yield Violation(
                    "arcs_match_assignment",
                    f"arc {i} -> {j} is not in A_r (d = inf)",
                    robot=rid,
                )


def route_structure(solution: Solution, tol: float = TOL) -> Iterator[Violation]:
    """C4: one route per robot, starting at its own pose, ending at the base."""
    inst = solution.instance
    expected = set(inst.robots)
    present = set(solution.routes)
    for rid in sorted(present - expected):
        yield Violation("route_structure", "not a robot of this instance", robot=rid)
    for rid in sorted(expected - present):
        yield Violation("route_structure", "has no route", robot=rid)

    for rid in sorted(present & expected):
        for h in solution.routes[rid].stops:
            if not 0 <= h < inst.n_subareas:
                yield Violation(
                    "route_structure", f"stop {h} is not a subarea of this instance", robot=rid
                )


def connectivity(solution: Solution, tol: float = TOL) -> Iterator[Violation]:
    """C5: one connected path per robot, no subtours (checks for repeated nodes)."""
    inst = solution.instance
    for rid, route in solution.routes.items():
        nodes = [inst.node_of_subarea[inst.subareas[h].id] for h in route.stops]
        if len(set(nodes)) != len(nodes):
            yield Violation("connectivity", "a node appears twice in one route", robot=rid)


def makespan(solution: Solution, tol: float = TOL) -> Iterator[Violation]:
    """C6: ``T ≥ c_r`` for every robot, and ``T`` is the tightest such bound.
    Only checked when a solver reported a ``T``.
    """
    claimed = solution.reported_makespan
    if claimed is None:
        return
    worst = max((r.time for r in solution.routes.values()), default=0.0)
    if claimed + tol < worst:
        yield Violation(
            "makespan", f"T = {claimed:.6f} s is below the slowest route ({worst:.6f} s)"
        )
    if claimed > worst + tol:
        yield Violation(
            "makespan", f"T = {claimed:.6f} s exceeds every route ({worst:.6f} s)"
        )


def energy(solution: Solution, tol: float = TOL) -> Iterator[Violation]:
    """C7: ``g_r ≤ E_r^rem − σ_r`` (the reserve is inside ``budget``)."""
    inst = solution.instance
    for rid, route in solution.routes.items():
        limit = float(inst.budget[route.index])
        if route.energy > limit + tol:
            yield Violation(
                "energy",
                f"route needs {route.energy:.3f} Wh of a {limit:.3f} Wh budget",
                robot=rid,
            )


def costs_consistent(solution: Solution, tol: float = 1e-6) -> Iterator[Violation]:
    """Cached costs equal a from-scratch recompute."""
    for rid, route in solution.routes.items():
        exact = solution.route_cost(rid)
        for name, cached, recomputed in (
            ("time", route.time, exact.time),
            ("energy", route.energy, exact.energy),
            ("distance", route.distance, exact.distance),
        ):
            if abs(cached - recomputed) > tol:
                yield Violation(
                    "costs_consistent",
                    f"cached {name} {cached:.9f} != recomputed {recomputed:.9f}",
                    robot=rid,
                )


#: Every predicate.
PREDICATES: tuple[Callable[[Solution, float], Iterator[Violation]], ...] = (
    assignment,
    accessibility,
    arcs_match_assignment,
    route_structure,
    connectivity,
    makespan,
    energy,
    costs_consistent,
)


def validate(solution: Solution, *, tol: float = TOL) -> Report:
    """Run every predicate. Cheap enough to call on every solver's output."""
    violations: list[Violation] = []
    for predicate in PREDICATES:
        violations.extend(predicate(solution, tol))
    return Report(tuple(violations))
