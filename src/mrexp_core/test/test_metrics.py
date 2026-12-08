"""The objective, its normalization, the min-max surrogate and churn."""

from __future__ import annotations

import pytest

from mrexp_core import metrics as M
from mrexp_core.solution import Solution
from mrexp_core.world.grid import FREE, Grid, GridGeometry

from conftest import build_tiny


def test_references_come_from_the_baseline_solution(tiny) -> None:
    greedy = Solution(tiny, {"husky": [0, 1], "turtlebot": [5]})
    refs = M.References.from_solution(greedy)

    assert refs.time == pytest.approx(greedy.makespan)
    assert refs.energy == pytest.approx(greedy.total_energy)
    assert refs.source == "greedy"


def test_the_baseline_scores_one_against_itself(tiny) -> None:
    """What normalizing *for* -- α means the same thing on every instance."""
    greedy = Solution(tiny, {"husky": [0, 1, 2], "turtlebot": [4, 5, 6]})
    refs = M.References.from_solution(greedy)

    for alpha in (0.0, 0.25, 0.5, 1.0):
        bare = M.objective(greedy, refs, alpha=alpha, big_m=0.0)
        assert bare == pytest.approx(1.0)


def test_the_alpha_corners_are_pure_makespan_and_pure_energy(tiny) -> None:
    sol = Solution(tiny, {"husky": [0, 1], "turtlebot": [5]})
    refs = M.References(time=100.0, energy=10.0)

    assert M.objective(sol, refs, alpha=1.0, big_m=0.0) == pytest.approx(
        sol.makespan / 100.0
    )
    assert M.objective(sol, refs, alpha=0.0, big_m=0.0) == pytest.approx(
        sol.total_energy / 10.0
    )
    with pytest.raises(ValueError):
        M.objective(sol, refs, alpha=1.5)


def test_postponing_work_costs_big_m_times_the_area_left(tiny) -> None:
    refs = M.References(time=100.0, energy=10.0)
    served = Solution(tiny, {"husky": list(range(tiny.n_subareas))})
    assert M.postponed_fraction(served) == pytest.approx(0.0)

    half = Solution(tiny, {"husky": [0, 1, 2, 3]})
    fraction = M.postponed_fraction(half)
    assert 0.0 < fraction < 1.0
    assert M.objective(half, refs, big_m=10.0) - M.objective(
        half, refs, big_m=0.0
    ) == pytest.approx(10.0 * fraction)

    empty = Solution(tiny)
    assert M.postponed_fraction(empty) == pytest.approx(1.0)


def test_an_instance_with_no_tasks_does_not_divide_by_zero(tiny) -> None:
    """``H = ∅`` makes a reference zero; a nan would poison a whole sweep."""
    refs = M.References(time=0.0, energy=0.0)
    sol = Solution(tiny)
    value = M.objective(sol, refs, big_m=0.0)

    assert value == value  # not nan
    assert refs.safe_time == 1.0 and refs.safe_energy == 1.0


def test_the_surrogate_sees_what_the_makespan_cannot(tiny) -> None:
    """Min-max is flat; the surrogate separates solutions with the same makespan."""
    lean = Solution(tiny, {"husky": [0]})
    busy = Solution(tiny, {"husky": [0, 1, 2, 3]})

    # The idle TurtleBot's drive home is the makespan in both, so loading the
    # Husky up changes the true objective's makespan term not at all.
    assert busy.makespan == pytest.approx(lean.makespan)
    assert M.surrogate(busy) > M.surrogate(lean)
    assert M.surrogate(lean, beta=0.0) == pytest.approx(lean.makespan)


def test_epsilon_constraint_feasibility(tiny) -> None:
    sol = Solution(tiny, {"husky": [0, 1]})
    assert M.epsilon_feasible(sol, sol.makespan)
    assert M.epsilon_feasible(sol, sol.makespan * 2)
    assert not M.epsilon_feasible(sol, sol.makespan * 0.5)


def test_plan_churn_is_zero_when_nothing_moves(tiny) -> None:
    a = Solution(tiny, {"husky": [0, 1], "turtlebot": [5]})
    b = Solution(tiny, {"husky": [1, 0], "turtlebot": [5]})
    assert M.plan_churn(a, b) == pytest.approx(0.0)  # order is not assignment


def test_plan_churn_counts_reassignments_and_drops(tiny) -> None:
    a = Solution(tiny, {"husky": [0, 1]})
    moved = Solution(tiny, {"turtlebot": [0, 1]})
    assert M.plan_churn(a, moved) == pytest.approx(1.0)

    partial = Solution(tiny, {"husky": [0], "turtlebot": [1]})
    assert M.plan_churn(a, partial) == pytest.approx(0.5)

    dropped = Solution(tiny, {"husky": [0]})
    assert M.plan_churn(a, dropped) == pytest.approx(0.5)  # 1 is postponed now
    assert M.plan_churn(Solution(tiny), Solution(tiny)) == pytest.approx(0.0)


def test_plan_churn_survives_a_re_partition(tiny) -> None:
    """Compared by subarea id, so a shifting frontier is not reported as churn."""
    explored = Grid.unknown(GridGeometry(60, 60, 0.1))
    explored.set_rect(0.0, 0.0, 2.0, 2.0, value=FREE)  # block 0 is done
    later = build_tiny(explored)

    assert later.n_subareas == tiny.n_subareas - 1
    keep_id = tiny.subareas[1].id
    assert keep_id in {h.id for h in later.subareas}

    before = Solution(tiny, {"husky": [1]})
    after = Solution(later, {"husky": [later.subarea_index(keep_id)]})
    assert M.plan_churn(before, after) == pytest.approx(0.0)


def test_summary_carries_the_csv_row(tiny) -> None:
    sol = Solution(tiny, {"husky": [0, 1], "turtlebot": [5]})
    refs = M.References.from_solution(sol)
    row = M.summary(sol, refs, alpha=0.5)

    assert row["served"] == 3
    assert row["postponed"] == tiny.n_subareas - 3
    assert row["objective"] == pytest.approx(1.0 + 10.0 * M.postponed_fraction(sol))
    assert set(row["route_times_s"]) == set(tiny.robots)
    assert "objective" not in M.summary(sol)


def test_the_search_cost_penalizes_postponement(tiny) -> None:
    """The degeneracy `search_cost` exists for: removing work always *helps*
    the surrogate, so a search that scored on it alone would empty the fleet."""
    plan = Solution(tiny, {"husky": [0, 1, 2], "turtlebot": [4, 5, 6]})
    refs = M.References.from_solution(plan)
    empty = Solution(tiny)

    assert M.surrogate(empty) < M.surrogate(plan)
    assert M.search_cost(empty, refs) > M.search_cost(plan, refs)


def test_the_search_cost_is_the_surrogate_on_the_objective_scale(tiny) -> None:
    plan = Solution(tiny, {"husky": [0, 1], "turtlebot": [5]})
    refs = M.References(time=100.0, energy=10.0)

    assert M.search_cost(plan, refs, alpha=1.0, big_m=0.0) == pytest.approx(
        M.surrogate(plan) / 100.0
    )
    assert M.search_cost(plan, refs, alpha=1.0, beta=0.0, big_m=0.0) == pytest.approx(
        plan.makespan / 100.0
    )
    # beta = 0 is exactly the reported objective: the surrogate is a smoothing
    # of `objective`, not a different objective.
    for alpha in (0.0, 0.5, 1.0):
        assert M.search_cost(plan, refs, alpha=alpha, beta=0.0) == pytest.approx(
            M.objective(plan, refs, alpha=alpha)
        )
    # Same big_m, same meaning as in `objective`: the fraction of unexplored
    # area left undone, times M.
    gap = M.search_cost(plan, refs, big_m=10.0) - M.search_cost(plan, refs, big_m=0.0)
    assert gap == pytest.approx(10.0 * M.postponed_fraction(plan))
