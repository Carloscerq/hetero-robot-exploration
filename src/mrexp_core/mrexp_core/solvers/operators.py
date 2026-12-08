"""The destroy and repair operators"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

from mrexp_core.solution import Solution
from mrexp_core.solvers import Deadline

__all__ = [
    "Move",
    "Scorer",
    "DESTROY",
    "REPAIR",
    "random_removal",
    "route_removal",
    "shaw_removal",
    "worst_removal",
    "cheapest_insertion",
    "regret_2",
]

BIAS = 3.0
"""Exponent of the rank-biased sample: 1 is uniform, large is strict-best."""

NOISE = 0.15
"""Relative noise on an insertion's apparent cost.

Without it a greedy repair rebuilds the same plan every iteration and the
search stalls. Only the choice is perturbed, never a cached value, so the delta
algebra and `search_cost` stay exact.
"""


@dataclass(frozen=True)
class Scorer:
    """The exact change an insertion makes to `metrics.search_cost`, in O(|R|)."""

    t_ref: float
    e_ref: float
    alpha: float
    beta: float
    big_m: float
    total_unknown: float
    stickiness: float = 0.0
    prev_owner: Mapping[int, str] = field(default_factory=dict)
    """Subarea *position* -> its robot in the plan in force."""
    free_robots: frozenset[str] = frozenset()
    """Robots that take reassigned work for nothing (``metrics.reassignment``)."""
    idle_w: Mapping[str, float] = field(default_factory=dict)

    @classmethod
    def from_refs(
        cls,
        instance,
        refs,
        *,
        alpha: float = 0.5,
        beta: float = 0.1,
        big_m: float = 10.0,
        stickiness: float = 0.0,
        prev_owner: Mapping[int, str] | None = None,
        free_robots=frozenset(),
    ) -> "Scorer":
        return cls(
            t_ref=refs.safe_time,
            e_ref=refs.safe_energy,
            alpha=alpha,
            beta=beta,
            big_m=big_m,
            total_unknown=float(sum(h.unknown_area for h in instance.subareas)),
            stickiness=stickiness,
            prev_owner=dict(prev_owner or {}),
            free_robots=frozenset(free_robots),
            idle_w=(
                {rid: instance.spec(rid).idle_power for rid in instance.robots}
                if getattr(instance, "idle_to_makespan", True)
                else {}
            ),
        )

    def insertion(self, solution: Solution, rid: str, h: int, delta) -> float:
        """Signed change in `metrics.search_cost` if ``delta`` were applied."""
        route = solution.routes[rid]
        others = [r.time for name, r in solution.routes.items() if name != rid]
        before = max([route.time, *others], default=0.0)
        after = max([route.time + delta.time, *others], default=0.0)
        credit = 0.0
        if self.total_unknown > 0:
            area = solution.instance.subareas[h].unknown_area
            credit = self.big_m * area / self.total_unknown
        # Inserting h anywhere but on its old robot is a reassignment the
        # incumbent did not have: removal never charged it, so insertion must.
        sticky = 0.0
        if (
            self.stickiness
            and self.prev_owner.get(h, rid) != rid
            and rid not in self.free_robots
        ):
            sticky = self.stickiness / len(self.prev_owner)
        energy = delta.energy
        if self.idle_w:
            total_w = sum(self.idle_w.get(name, 0.0) for name in solution.routes)
            energy += (
                total_w * (after - before) - self.idle_w.get(rid, 0.0) * delta.time
            ) / 3600.0
        return (
            self.alpha * ((after - before) + self.beta * delta.time) / self.t_ref
            + (1.0 - self.alpha) * energy / self.e_ref
            - credit
            + sticky
        )


@dataclass(frozen=True)
class Move:
    """One destroy + repair application, as the weights and stats see it."""

    destroy: str
    repair: str
    removed: int
    repaired: int

    @property
    def stranded(self) -> int:
        """Removed and not placed again -- newly postponed by this move."""
        return self.removed - self.repaired


def random_removal(solution: Solution, rng: np.random.Generator, k: int) -> list[int]:
    """``k`` assigned subareas, uniformly. The operator that keeps the others honest."""
    assigned = sorted(solution.assignment)
    if not assigned:
        return []
    k = min(k, len(assigned))
    chosen = rng.choice(len(assigned), size=k, replace=False)
    removed = [assigned[int(i)] for i in chosen]
    for h in removed:
        solution.remove(h)
    return removed


def route_removal(solution: Solution, rng: np.random.Generator, k: int) -> list[int]:
    """A contiguous run of up to ``k`` stops off one route, usually the slowest."""
    routes = [r for r in solution.routes.values() if r.stops]
    if not routes:
        return []
    weights = np.array([r.time for r in routes], dtype=float)
    weights = weights / weights.sum() if weights.sum() > 0 else None
    route = routes[int(rng.choice(len(routes), p=weights))]

    k = min(k, len(route.stops))
    start = int(rng.integers(0, len(route.stops) - k + 1))
    removed = route.stops[start : start + k]
    for h in list(removed):
        solution.remove(h)
    return list(removed)


def shaw_removal(solution: Solution, rng: np.random.Generator, k: int) -> list[int]:
    assigned = sorted(solution.assignment)
    if not assigned:
        return []
    k = min(k, len(assigned))
    inst = solution.instance

    seed = assigned[int(rng.integers(0, len(assigned)))]
    r_seed = solution.routes[solution.assignment[seed]].index
    d_row = inst.d[r_seed, solution.node_of(seed)]
    others = [h for h in assigned if h != seed]

    dist = np.array([d_row[solution.node_of(h)] for h in others], dtype=float)
    dist[~np.isfinite(dist)] = np.nanmax(dist[np.isfinite(dist)], initial=0.0) + 1.0
    serve = np.array([inst.tau[r_seed, h] for h in others], dtype=float)
    same = np.array(
        [solution.assignment[h] == solution.assignment[seed] for h in others], dtype=float
    )
    relatedness = _unit(dist) + _unit(serve) - same

    order = [others[int(i)] for i in np.argsort(relatedness, kind="stable")]
    removed = [seed] + _sample_ranked(order, rng, k - 1)
    for h in removed:
        solution.remove(h)
    return removed


def worst_removal(solution: Solution, rng: np.random.Generator, k: int) -> list[int]:
    assigned = sorted(solution.assignment)
    if not assigned:
        return []
    k = min(k, len(assigned))

    scores: list[tuple[float, int]] = []
    for h in assigned:
        rid = solution.assignment[h]
        gain = -solution.removal_delta(rid, solution.routes[rid].stops.index(h)).time
        area = max(solution.instance.subareas[h].unknown_area, 1e-9)
        scores.append((gain / area, h))
    order = [h for _, h in sorted(scores, key=lambda s: -s[0])]

    removed = _sample_ranked(order, rng, k)
    for h in removed:
        solution.remove(h)
    return removed


def cheapest_insertion(
    solution: Solution,
    rng: np.random.Generator,
    deadline: Deadline | None = None,
    *,
    scorer: Scorer | None = None,
    noise: float = NOISE,
) -> int:
    pending = sorted(solution.postponed)
    rng.shuffle(pending)
    placed = 0
    for h in pending:
        if deadline is not None and deadline.expired:
            break
        best = _best_placement(solution, h, scorer, rng, noise)
        if best is None:
            continue
        _, rid, pos = best
        solution.insert(rid, h, pos)
        placed += 1
    return placed


def regret_2(
    solution: Solution,
    rng: np.random.Generator,
    deadline: Deadline | None = None,
    *,
    scorer: Scorer | None = None,
    noise: float = NOISE,
) -> int:
    placed = 0
    while True:
        if deadline is not None and deadline.expired:
            return placed
        pending = sorted(solution.postponed)
        if not pending:
            return placed
        choice: tuple[float, float, str, int, int, int] | None = None
        for h in pending:
            if deadline is not None and deadline.expired:
                return placed
            finishes = _placements(solution, h, scorer, rng, noise)
            if not finishes:
                continue
            score, rid, pos = finishes[0]
            second = finishes[1][0] if len(finishes) > 1 else _BIG
            # Largest regret first; ties broken by the cheaper placement, then
            # by subarea id, so the operator is reproducible.
            key = (
                -(second - score),
                score,
                rid,
                solution.instance.subareas[h].id,
                h,
                pos,
            )
            if choice is None or key < choice:
                choice = key
        if choice is None:
            return placed
        _, _, rid, _, h, pos = choice
        solution.insert(rid, h, pos)
        placed += 1


DESTROY: dict[str, Callable[[Solution, np.random.Generator, int], list[int]]] = {
    "random": random_removal,
    "route": route_removal,
    "shaw": shaw_removal,
    "worst": worst_removal,
}

REPAIR: dict[str, Callable[..., int]] = {
    "cheapest": cheapest_insertion,
    "regret2": regret_2,
}


_BIG = float("inf")


def _placements(
    solution: Solution,
    h: int,
    scorer: Scorer | None = None,
    rng: np.random.Generator | None = None,
    noise: float = 0.0,
) -> list[tuple[float, str, int]]:
    inst = solution.instance
    out: list[tuple[float, str, int]] = []
    for rid, route in solution.routes.items():
        if not inst.affordable[route.index, h]:
            continue
        found = solution.cheapest_insertion(rid, h, feasible_only=True)
        if found is None:
            continue
        pos, delta = found
        value = (
            scorer.insertion(solution, rid, h, delta)
            if scorer is not None
            else route.time + delta.time
        )
        if rng is not None and noise > 0.0:
            value *= 1.0 + float(rng.uniform(-noise, noise))
        out.append((value, rid, pos))
    return sorted(out)


def _best_placement(
    solution: Solution,
    h: int,
    scorer: Scorer | None = None,
    rng: np.random.Generator | None = None,
    noise: float = 0.0,
) -> tuple[float, str, int] | None:
    found = _placements(solution, h, scorer, rng, noise)
    return found[0] if found else None


def _unit(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi - lo <= 0:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def _sample_ranked(order: Sequence[int], rng: np.random.Generator, k: int) -> list[int]:
    """``k`` items from a ranked list, biased toward the front by ``y**BIAS``."""
    pool = list(order)
    out: list[int] = []
    for _ in range(min(k, len(pool))):
        index = int(rng.random() ** BIAS * len(pool))
        out.append(pool.pop(min(index, len(pool) - 1)))
    return out
