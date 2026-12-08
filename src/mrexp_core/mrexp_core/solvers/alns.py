"""adaptive large neighbourhood search.."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from typing import Mapping

import numpy as np

from mrexp_core.instance import Instance
from mrexp_core.metrics import (
    DEFAULT_ALPHA,
    DEFAULT_BIG_M,
    References,
    objective,
    reassignment,
    search_cost,
)
from mrexp_core.solution import Solution
from mrexp_core.solvers import Deadline, Result, SolveStats
from mrexp_core.solvers import greedy
from mrexp_core.solvers.local import two_opt
from mrexp_core.solvers.operators import DESTROY, REPAIR, Move, Scorer

__all__ = ["ALNSConfig", "solve"]


@dataclass(frozen=True)
class ALNSConfig:
    """Search parameters, with the reasoning for the unobvious ones."""

    beta: float = 0.1
    """The surrogate's tail weight."""

    big_m: float = DEFAULT_BIG_M
    alpha: float = DEFAULT_ALPHA

    min_removal: int = 2
    max_removal_fraction: float = 0.35

    segment: int = 25
    """Iterations between weight updates. Short, because a 250 ms budget may
    only afford a few hundred iterations in total"""

    reward_best: float = 33.0
    reward_better: float = 9.0
    reward_accepted: float = 13.0
    decay: float = 0.8
    """Ropke--Pisinger scores and smoothing: ``w <- decay·w + (1−decay)·score``."""

    start_gap: float = 0.05
    end_gap: float = 0.0005

    local_search: bool = True
    """2-opt on the routes a repair touched. Restricted to those: re-scanning
    the untouched routes is pure deadline spend."""

    stickiness: float = 0.0

    resync_every: int = 200


def solve(
    instance: Instance,
    *,
    refs: References | None = None,
    deadline_s: float | None = 0.25,
    warm_start: Solution | None = None,
    seed: int | None = None,
    config: ALNSConfig = ALNSConfig(),
    max_iterations: int | None = None,
    cancel=None,
    prev_owner: Mapping[int, str] | None = None,
    free_robots=frozenset(),
) -> Result:
    """Search for a better plan until the deadline, the iteration cap or a cancel."""
    started = time.perf_counter()
    deadline = Deadline(budget_s=deadline_s, cancel=cancel)
    rng = np.random.default_rng(seed)

    # The cold start counts against the deadline, deliberately
    if warm_start is not None:
        current = warm_start.copy()
        baseline = None
    else:
        baseline = greedy.solve(instance)
        current = baseline.solution
    construct_s = time.perf_counter() - started
    if refs is None:
        refs = References.from_solution(
            baseline.solution if baseline is not None else current
        )

    owners = dict(prev_owner or {}) if config.stickiness > 0 else {}
    free = frozenset(free_robots)

    def cost(solution: Solution) -> float:
        value = search_cost(
            solution,
            refs,
            alpha=config.alpha,
            beta=config.beta,
            big_m=config.big_m,
        )
        if owners:
            value += config.stickiness * reassignment(solution, owners, free)
        return value

    def true_cost(solution: Solution) -> float:
        # The objective the result is judged on, plus the same stickiness the
        # search carries
        value = objective(solution, refs, alpha=config.alpha, big_m=config.big_m)
        if owners:
            value += config.stickiness * reassignment(solution, owners, free)
        return value

    current.resync()
    best, best_cost = current.copy(), cost(current)
    current_cost = best_cost
    start_cost = best_cost
    best_true, best_true_cost = current.copy(), true_cost(current)
    start_true_cost = best_true_cost
    best_true_iteration = 0

    scorer = Scorer.from_refs(
        instance,
        refs,
        alpha=config.alpha,
        beta=config.beta,
        big_m=config.big_m,
        stickiness=config.stickiness if owners else 0.0,
        prev_owner=owners,
        free_robots=free,
    )
    names_d, names_r = sorted(DESTROY), sorted(REPAIR)
    weights_d = np.ones(len(names_d))
    weights_r = np.ones(len(names_r))
    scores_d, scores_r = np.zeros(len(names_d)), np.zeros(len(names_r))
    counts_d, counts_r = np.zeros(len(names_d), dtype=int), np.zeros(len(names_r), dtype=int)
    calls: dict[str, int] = {}

    iterations = 0
    accepted = 0
    rejected = 0
    best_iteration = 0
    time_to_best = 0.0
    deadline_hit = False

    # A plan with nothing to move around has nothing to search: the loop below
    # would spin on empty destroys until the deadline for no reason.
    searchable = instance.n_subareas > 0 and instance.n_robots > 0

    while searchable:
        if max_iterations is not None and iterations >= max_iterations:
            break
        if deadline.expired:
            deadline_hit = deadline.remaining() <= 0.0
            break

        i_d = _roulette(weights_d, rng)
        i_r = _roulette(weights_r, rng)
        counts_d[i_d] += 1
        counts_r[i_r] += 1

        candidate = current.copy()
        k = _removal_size(candidate, rng, config)
        removed = DESTROY[names_d[i_d]](candidate, rng, k)
        touched = set(candidate.routes) if not removed else _owners(current, removed)
        placed = REPAIR[names_r[i_r]](candidate, rng, deadline, scorer=scorer)
        if config.local_search:
            two_opt(candidate, touched | _owners(candidate, removed), deadline=deadline)

        move = Move(names_d[i_d], names_r[i_r], len(removed), placed)
        calls[f"{move.destroy}+{move.repair}"] = (
            calls.get(f"{move.destroy}+{move.repair}", 0) + 1
        )

        candidate_cost = cost(candidate)
        candidate_true = true_cost(candidate)
        iterations += 1
        reward = 0.0
        new_best = candidate_cost < best_cost - 1e-12
        new_true = candidate_true < best_true_cost - 1e-12
        if new_best or new_true:
            candidate.resync()
        if new_best:
            best_cost = cost(candidate)
            best = candidate.copy()
            best_iteration = iterations
            time_to_best = time.perf_counter() - started
            reward = config.reward_best
        elif candidate_cost < current_cost - 1e-12:
            reward = config.reward_better
        if new_true:
            # Re-checked after the resync: delta drift must not let a plan in
            # on a last-bit "improvement" that the exact value does not show.
            exact = true_cost(candidate)
            if exact < best_true_cost - 1e-12:
                best_true, best_true_cost = candidate.copy(), exact
                best_true_iteration = iterations

        if candidate_cost < current_cost or _accept(
            candidate_cost, current_cost, start_cost, deadline, config, rng
        ):
            if reward == 0.0:
                reward = config.reward_accepted
            current, current_cost = candidate, candidate_cost
            accepted += 1
        else:
            rejected += 1

        scores_d[i_d] += reward
        scores_r[i_r] += reward
        if iterations % config.segment == 0:
            _update(weights_d, scores_d, counts_d, config.decay)
            _update(weights_r, scores_r, counts_r, config.decay)
            scores_d[:], scores_r[:] = 0.0, 0.0
            counts_d[:], counts_r[:] = 0, 0
        if iterations % config.resync_every == 0:
            current.resync()
            current_cost = cost(current)

    if max_iterations is None and deadline.budget_s is not None and not deadline_hit:
        deadline_hit = deadline.remaining() <= 0.0

    best.resync()
    best_true.resync()
    search_true = true_cost(best)
    best_true_cost = true_cost(best_true)
    returned = "search"
    if best_true_cost < search_true - 1e-12:
        best, returned = best_true, "true"
    best_cost = cost(best)
    status = "feasible"
    if deadline.cancelled:
        status = "cancelled"
    elif deadline_hit:
        status = "time_limit"
    elif max_iterations is not None and iterations >= max_iterations:
        status = "ok"

    return Result(
        best,
        SolveStats(
            solver="alns",
            wall_s=time.perf_counter() - started,
            status=status,
            iterations=iterations,
            objective=objective(best, refs, alpha=config.alpha, big_m=config.big_m),
            extra={
                "accepted": accepted,
                "rejected": rejected,
                "best_iteration": best_iteration,
                "time_to_best_s": round(time_to_best, 6),
                "deadline_hit": deadline_hit,
                "search_cost": round(best_cost, 6),
                "start_search_cost": round(start_cost, 6),
                "returned": returned,
                "search_best_true_cost": round(search_true, 6),
                "true_best_cost": round(best_true_cost, 6),
                "true_best_iteration": best_true_iteration,
                "start_true_cost": round(start_true_cost, 6),
                "warm_started": warm_start is not None,
                "reassignment": round(reassignment(best, owners, free), 4) if owners else 0.0,
                "construct_s": round(construct_s, 6),
                "served": len(best.assignment),
                "postponed": len(best.postponed),
                "weights_destroy": {
                    n: round(float(w), 3) for n, w in zip(names_d, weights_d)
                },
                "weights_repair": {
                    n: round(float(w), 3) for n, w in zip(names_r, weights_r)
                },
                "operator_calls": calls,
            },
        ),
    )


def _owners(solution: Solution, positions: list[int]) -> set[str]:
    """Which routes held these subareas -- the ones 2-opt needs to re-scan."""
    out = {solution.owner(h) for h in positions}
    return {rid for rid in out if rid is not None}


def _removal_size(solution: Solution, rng: np.random.Generator, config: ALNSConfig) -> int:
    assigned = len(solution.assignment)
    if assigned == 0:
        return 0
    high = max(config.min_removal, int(config.max_removal_fraction * assigned))
    return int(rng.integers(config.min_removal, high + 1))


def _roulette(weights: np.ndarray, rng: np.random.Generator) -> int:
    total = float(weights.sum())
    if total <= 0:
        return int(rng.integers(0, len(weights)))
    return int(rng.choice(len(weights), p=weights / total))


def _update(weights: np.ndarray, scores: np.ndarray, counts: np.ndarray, decay: float) -> None:
    """``w <- decay·w + (1-decay)·(score / calls)``, leaving unused operators alone."""
    used = counts > 0
    if not used.any():
        return
    weights[used] = decay * weights[used] + (1.0 - decay) * (
        scores[used] / counts[used]
    )
    weights[used] = np.maximum(weights[used], 1e-6)


def _accept(
    candidate: float,
    current: float,
    start: float,
    deadline: Deadline,
    config: ALNSConfig,
    rng: np.random.Generator,
) -> bool:
    temperature = _temperature(start, deadline, config)
    if temperature <= 0.0:
        return False
    return bool(rng.random() < math.exp(-(candidate - current) / temperature))


def _temperature(start: float, deadline: Deadline, config: ALNSConfig) -> float:
    scale = abs(start) if start != 0 else 1.0
    gap = config.start_gap
    if deadline.budget_s is not None:
        gap = config.start_gap * (config.end_gap / config.start_gap) ** deadline.fraction
    return gap * scale / math.log(2.0)
