"""The greedy baseline every normalized objective is measured against."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mrexp_core import metrics as M
from mrexp_core.solution import Solution
from mrexp_core.solvers import greedy
from mrexp_core.validate import validate


def test_the_baseline_is_valid_and_serves_everything_it_can(tiny) -> None:
    result = greedy.solve(tiny)

    assert validate(result.solution).ok
    assert not result.solution.postponed  # ample budget on this instance
    assert result.stats.solver == "greedy"
    assert result.stats.status == "feasible"
    assert result.stats.extra["served"] == tiny.n_subareas


def test_it_balances_the_fleet_instead_of_filling_one_route(tiny) -> None:
    """The rule is 'whoever finishes it soonest', not plain nearest."""
    balanced = greedy.solve(tiny).solution

    naive = Solution(tiny)
    for h in range(tiny.n_subareas):
        for rid in tiny.robots:
            if naive.can_insert(rid, h):
                naive.insert(rid, h)
                break

    assert validate(naive).ok
    assert balanced.makespan < naive.makespan
    assert len(balanced.assignment) == len(naive.assignment)


def test_two_opt_only_ever_helps(tiny) -> None:
    with_opt = greedy.solve(tiny, two_opt=True).solution
    without = greedy.solve(tiny, two_opt=False).solution

    assert with_opt.makespan <= without.makespan + 1e-9
    assert with_opt.drift() < 1e-9
    assert validate(with_opt).ok


def test_an_unaffordable_subarea_is_postponed_not_dropped(tiny) -> None:
    """A tight budget degrades, it does not go infeasible."""
    # Just above the mandatory trip home, so empty routes stay legal (C7) but
    # almost no sweeping fits. Energy only binds near that floor on this
    # instance -- 9 subareas cost ~1 Wh against a 480 Wh battery.
    tight = replace(tiny, budget=tiny.homeward_energy * 1.05)

    result = greedy.solve(tight)

    assert validate(result.solution).ok
    assert result.solution.postponed
    assert len(result.solution.assignment) + len(result.solution.postponed) == tiny.n_subareas
    assert all(
        route.energy <= tight.budget[route.index] + 1e-9
        for route in result.solution.routes.values()
    )


def test_a_subarea_the_budget_rejects_at_the_end_is_not_postponed(tiny) -> None:
    """Insertion is not append-only, and postponing costs a ``big_m``."""
    budget = tiny.homeward_energy.copy()
    full = greedy.solve(tiny).solution
    for i, rid in enumerate(tiny.robots):
        budget[i] = max(full.routes[rid].energy * 0.85, tiny.homeward_energy[i] * 1.01)
    squeezed = replace(tiny, budget=budget)

    result = greedy.solve(squeezed)

    assert validate(result.solution).ok
    assert all(
        route.energy <= squeezed.budget[route.index] + 1e-9
        for route in result.solution.routes.values()
    )
    # Every served subarea had to fit somewhere; none was dropped for being
    # awkward to append.
    for h in result.solution.postponed:
        for r, rid in enumerate(squeezed.robots):
            assert result.solution.cheapest_insertion(rid, h) is None


def test_an_inaccessible_subarea_goes_to_the_robot_that_can_reach_it(tiny) -> None:
    blocked = tiny.a.copy()
    blocked[tiny.robot_index("husky"), :] = False
    result = greedy.solve(replace(tiny, a=blocked))

    assert result.solution.routes["husky"].is_empty
    assert set(result.solution.assignment.values()) == {"turtlebot"}
    assert validate(result.solution).ok


def test_nothing_accessible_is_a_valid_empty_plan(tiny) -> None:
    blocked = np.zeros_like(tiny.a)
    result = greedy.solve(replace(tiny, a=blocked))

    assert result.solution.postponed == set(range(tiny.n_subareas))
    assert validate(result.solution).ok
    assert M.postponed_fraction(result.solution) == pytest.approx(1.0)


def test_the_baseline_is_deterministic(tiny) -> None:
    """A reference that moves between runs makes every α incomparable."""
    first = greedy.solve(tiny).solution
    second = greedy.solve(tiny).solution
    assert first.route_ids() == second.route_ids()
    assert first.makespan == pytest.approx(second.makespan)


def test_mission_energy_is_the_per_robot_route_energy(tiny) -> None:
    solution = greedy.solve(tiny).solution
    energies = greedy.mission_energy(solution)

    assert set(energies) == set(tiny.robots)
    # route energy, not E_total (which includes idling).
    assert sum(energies.values()) == pytest.approx(solution.route_energy)


def test_calibrate_derives_budgets_from_the_solo_mission(tiny) -> None:
    budgeted, baseline, refs = greedy.calibrate(tiny, factor=1.3)

    for rid, energy in greedy.solo_mission_energy(tiny).items():
        assert budgeted.budget[budgeted.robot_index(rid)] == pytest.approx(1.3 * energy)

    assert validate(baseline.solution).ok
    assert refs.time == pytest.approx(baseline.solution.makespan)
    assert refs.energy == pytest.approx(baseline.solution.total_energy)
    with pytest.raises(ValueError, match="solo"):
        greedy.calibrate(tiny, scale="nonsense")


def test_the_solo_scale_does_not_depend_on_a_plans_split(tiny) -> None:
    """Why the default is ``solo``: scaling a battery by one plan's route freezes
    that plan's split.
    """
    plan_scale = greedy.mission_energy(greedy.solve(tiny).solution)
    solo_scale = greedy.solo_mission_energy(tiny)

    # Doing the whole job alone costs at least as much as doing a share of it.
    for rid in tiny.robots:
        assert solo_scale[rid] >= plan_scale[rid] - 1e-9
    # ...and strictly more for whoever the plan under-used.
    assert any(solo_scale[rid] > plan_scale[rid] + 1e-9 for rid in tiny.robots)


def test_the_plan_scale_is_still_available(tiny) -> None:
    budgeted, _, _ = greedy.calibrate(tiny, factor=1.3, scale="plan")
    first = greedy.solve(tiny).solution

    for rid, energy in greedy.mission_energy(first).items():
        assert budgeted.budget[budgeted.robot_index(rid)] == pytest.approx(
            max(1.3 * energy, budgeted.homeward_energy[budgeted.robot_index(rid)])
        )


def test_the_baseline_scores_one_against_its_own_references(tiny) -> None:
    _, baseline, refs = greedy.calibrate(tiny)
    served = M.objective(baseline.solution, refs, big_m=0.0)
    assert served == pytest.approx(1.0)


def test_a_tight_factor_postpones_rather_than_breaking(tiny) -> None:
    """The tight-battery regime, reached by changing one number."""
    generous, lenient, _ = greedy.calibrate(tiny, factor=1.3)
    tightened, tight, _ = greedy.calibrate(tiny, factor=0.5)

    assert not lenient.solution.postponed
    assert tight.solution.postponed
    assert validate(tight.solution).ok
    assert (tightened.budget < generous.budget).all()


def test_calibrate_reports_the_objective_when_given_references(tiny) -> None:
    _, baseline, refs = greedy.calibrate(tiny)
    scored = greedy.solve(baseline.solution.instance, refs=refs)

    assert scored.stats.objective == pytest.approx(
        M.objective(scored.solution, refs)
    )
