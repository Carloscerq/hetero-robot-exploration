"""The anytime solver: delta costs match a recompute, deadlines are respected,
cancel and tight budgets never yield invalid routes, output is validate-clean
and never beats the MILP optimum.

Only the deadline tests touch the clock; the rest stop on ``max_iterations``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from mrexp_core import metrics as M
from mrexp_core.solution import Solution
from mrexp_core.solvers import alns, greedy
from mrexp_core.solvers.operators import DESTROY, REPAIR
from mrexp_core.validate import validate

from conftest import build_tiny

SEEDS = (0, 1, 2, 3, 7, 11)


@pytest.fixture(scope="module")
def calibrated():
    """A calibrated tiny instance, its baseline plan and its references."""
    instance, baseline, refs = greedy.calibrate(build_tiny())
    return instance, baseline.solution, refs


@pytest.mark.parametrize("destroy", sorted(DESTROY))
@pytest.mark.parametrize("repair", sorted(REPAIR))
def test_no_operator_pair_ever_breaks_the_delta_algebra(calibrated, destroy, repair) -> None:
    """The cached costs stay equal to a full recompute, after each half of a move."""
    instance, baseline, _ = calibrated
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        solution = baseline.copy()
        for _ in range(20):
            DESTROY[destroy](solution, rng, 3)
            assert solution.drift() < 1e-6
            REPAIR[repair](solution, rng, None)
            assert solution.drift() < 1e-6
            assert validate(solution).ok


@pytest.mark.parametrize("destroy", sorted(DESTROY))
def test_destroy_returns_what_it_removed(calibrated, destroy) -> None:
    instance, baseline, _ = calibrated
    solution = baseline.copy()
    before = set(solution.assignment)
    removed = DESTROY[destroy](solution, np.random.default_rng(5), 3)

    assert removed
    assert len(removed) == len(set(removed)) <= 3
    assert set(removed) <= before
    assert set(solution.assignment) == before - set(removed)
    assert set(removed) <= solution.postponed


@pytest.mark.parametrize("repair", sorted(REPAIR))
def test_repair_places_what_it_can_and_postpones_the_rest(calibrated, repair) -> None:
    instance, baseline, _ = calibrated
    solution = Solution(instance)
    placed = REPAIR[repair](solution, np.random.default_rng(5), None)

    assert placed == len(solution.assignment) > 0
    assert validate(solution).ok


def test_an_operator_on_an_empty_plan_does_nothing(calibrated) -> None:
    """The degenerate state the search starts from on a brand-new map."""
    instance, _, _ = calibrated
    empty = Solution(instance)
    rng = np.random.default_rng(0)
    for name, destroy in DESTROY.items():
        assert destroy(empty, rng, 3) == [], name


@pytest.mark.parametrize("seed", SEEDS)
def test_the_result_is_always_validate_clean_and_inside_the_budget(calibrated, seed) -> None:
    instance, _, refs = calibrated
    result = alns.solve(
        instance, refs=refs, deadline_s=None, max_iterations=120, seed=seed
    )

    assert validate(result.solution).ok
    for rid, route in result.solution.routes.items():
        assert route.energy <= instance.budget[route.index] + 1e-9
    assert result.solution.drift() < 1e-6


@pytest.mark.parametrize("seed", SEEDS)
def test_a_tight_budget_postpones_rather_than_breaking(seed) -> None:
    """Postpone (``z_h``), never return an infeasible route."""
    instance, baseline, refs = greedy.calibrate(build_tiny(), factor=0.5)
    result = alns.solve(
        instance, refs=refs, deadline_s=None, max_iterations=120, seed=seed
    )

    assert validate(result.solution).ok
    assert result.solution.postponed
    for route in result.solution.routes.values():
        assert route.energy <= instance.budget[route.index] + 1e-9


def test_the_search_never_returns_something_worse_than_its_warm_start(calibrated) -> None:
    """Elitism: never worse than the warm start, on the true objective."""
    instance, baseline, refs = calibrated
    before = M.objective(baseline, refs)
    for seed in SEEDS:
        result = alns.solve(
            instance,
            refs=refs,
            deadline_s=None,
            max_iterations=60,
            seed=seed,
            warm_start=baseline,
        )
        assert M.objective(result.solution, refs) <= before + 1e-9


def test_a_misleading_search_cost_cannot_drag_the_result_below_its_start(
    calibrated, monkeypatch
) -> None:
    """The result is never worse than the start on the objective, even when the
    search cost disagrees with it completely (here: the negated objective).
    """
    instance, baseline, refs = calibrated

    def misleading(solution, refs, **kw):
        kw.pop("beta", None)
        return -M.objective(solution, refs, **kw)

    monkeypatch.setattr(alns, "search_cost", misleading)
    before = M.objective(baseline, refs)
    diverged = 0
    for seed in range(5):
        result = alns.solve(
            instance, refs=refs, deadline_s=None, max_iterations=60, seed=seed,
            warm_start=baseline,
        )
        extra = result.stats.extra
        assert M.objective(result.solution, refs) <= before + 1e-9
        assert M.objective(result.solution, refs) == pytest.approx(
            min(extra["search_best_true_cost"], extra["true_best_cost"]), abs=1e-6
        )
        diverged += extra["search_best_true_cost"] > before + 1e-9
    assert diverged > 0


def test_the_true_incumbent_keeps_the_stickiness_penalty(calibrated) -> None:
    """With a plan in force, "never worse than the start" includes the
    reassignment price the search pays.
    """
    instance, baseline, refs = calibrated
    owners = dict(baseline.assignment)
    lam = 0.5
    config = alns.ALNSConfig(beta=3.0, stickiness=lam)

    def true_cost(sol: Solution) -> float:
        return M.objective(sol, refs) + lam * M.reassignment(sol, owners)

    before = true_cost(baseline)
    for seed in range(10):
        result = alns.solve(
            instance, refs=refs, deadline_s=None, max_iterations=80, seed=seed,
            warm_start=baseline, config=config, prev_owner=owners,
        )
        assert true_cost(result.solution) <= before + 1e-9
        assert result.stats.extra["start_true_cost"] == pytest.approx(before, abs=1e-6)


def test_a_fixed_seed_and_iteration_cap_is_reproducible(calibrated) -> None:
    instance, _, refs = calibrated
    runs = [
        alns.solve(instance, refs=refs, deadline_s=None, max_iterations=80, seed=4)
        for _ in range(2)
    ]

    assert runs[0].solution.route_ids() == runs[1].solution.route_ids()
    assert runs[0].stats.objective == runs[1].stats.objective
    assert runs[0].stats.iterations == runs[1].stats.iterations == 80


def test_the_stats_carry_what_plan_stats_needs(calibrated) -> None:
    """Every solve is timed and logged."""
    instance, _, refs = calibrated
    stats = alns.solve(
        instance, refs=refs, deadline_s=None, max_iterations=50, seed=0
    ).stats

    assert stats.solver == "alns"
    assert stats.status == "ok"
    assert stats.iterations == 50
    assert stats.objective is not None
    extra = stats.extra
    assert extra["accepted"] + extra["rejected"] == 50
    assert 0 <= extra["best_iteration"] <= 50
    assert extra["deadline_hit"] is False
    assert set(extra["weights_destroy"]) == set(DESTROY)
    assert set(extra["weights_repair"]) == set(REPAIR)
    # The CSV row flattens `extra` under an `x_` prefix.
    assert stats.as_dict()["x_served"] == extra["served"]


def test_a_degenerate_instance_does_not_spin(calibrated) -> None:
    """No subareas: there is nothing to search, and the loop must say so at once."""
    from dataclasses import replace

    instance, _, refs = calibrated
    nothing = replace(instance, subareas=())
    started = time.perf_counter()
    result = alns.solve(nothing, refs=refs, deadline_s=1.0, seed=0)

    assert result.stats.iterations == 0
    assert time.perf_counter() - started < 0.5
    assert validate(result.solution).ok


@pytest.mark.parametrize("budget", (0.05, 0.25))
def test_the_deadline_is_respected(calibrated, budget) -> None:
    instance, baseline, refs = calibrated
    result = alns.solve(
        instance, refs=refs, deadline_s=budget, seed=0, warm_start=baseline
    )

    assert result.stats.wall_s <= budget + 0.05
    assert result.stats.status == "time_limit"
    assert result.stats.extra["deadline_hit"] is True
    assert validate(result.solution).ok


def test_a_cancel_returns_the_incumbent_not_a_wreck(calibrated) -> None:
    """On cancel, return a drivable plan, never a half-repaired one."""
    instance, baseline, refs = calibrated
    calls = {"n": 0}

    def cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 5

    result = alns.solve(
        instance, refs=refs, deadline_s=10.0, seed=0, warm_start=baseline, cancel=cancel
    )

    assert result.stats.status == "cancelled"
    assert result.stats.wall_s < 1.0
    assert validate(result.solution).ok
    assert M.objective(result.solution, refs) <= M.objective(baseline, refs) + 1e-9


def test_an_immediate_cancel_returns_the_warm_start_untouched(calibrated) -> None:
    instance, baseline, refs = calibrated
    result = alns.solve(
        instance, refs=refs, deadline_s=1.0, seed=0, warm_start=baseline,
        cancel=lambda: True,
    )

    assert result.stats.iterations == 0
    assert result.solution.route_ids() == baseline.route_ids()


def test_the_search_never_beats_the_optimum(five) -> None:
    """Output is validate-clean and never beats the known optimum."""
    pytest.importorskip("pulp", reason="the MILP reference is an offline extra")
    from mrexp_core.solvers import milp

    refs = M.References.from_solution(greedy.solve(five).solution)
    exact = milp.solve(five, refs=refs, time_limit=60.0)
    assert exact.stats.status == "optimal"

    for seed in SEEDS:
        result = alns.solve(
            five, refs=refs, deadline_s=None, max_iterations=200, seed=seed
        )
        assert validate(result.solution).ok
        assert result.stats.objective >= exact.stats.objective - 1e-6


def test_the_search_closes_the_five_subarea_instance(five) -> None:
    """And it does not merely fail to beat the optimum -- it finds it."""
    pytest.importorskip("pulp", reason="the MILP reference is an offline extra")
    from mrexp_core.solvers import milp

    refs = M.References.from_solution(greedy.solve(five).solution)
    exact = milp.solve(five, refs=refs, time_limit=60.0)
    best = min(
        alns.solve(five, refs=refs, deadline_s=None, max_iterations=400, seed=s)
        .stats.objective
        for s in SEEDS
    )

    assert best == pytest.approx(exact.stats.objective, abs=1e-6)


def test_a_budget_tight_enough_to_assign_one_subarea_does_not_crash():
    """Regression: shaw_removal when only one subarea is affordable fleet-wide
    (used to raise on a zero-size array).
    """
    from mrexp_core.solvers.operators import _unit

    assert _unit(np.array([], dtype=float)).size == 0

    instance = build_tiny()
    budgeted, baseline, refs = greedy.calibrate(instance, factor=0.05)

    # Build a solution holding exactly one stop, the shape that broke it.
    affordable = [
        (rid, h)
        for rid in budgeted.robots
        for h in range(budgeted.n_subareas)
        if budgeted.affordable[budgeted.robot_index(rid), h]
    ]
    if affordable:
        rid, h = affordable[0]
        single = Solution(budgeted)
        single.insert(rid, h)
        assert len(single.assignment) == 1
        rng = np.random.default_rng(7)
        removed = DESTROY["shaw_removal"](single.copy(), rng, 3)
        assert removed == [h]

    # And end to end: the solver must return a valid plan, not raise.
    result = alns.solve(budgeted, refs=refs, seed=7, max_iterations=120)
    assert validate(result.solution).ok
