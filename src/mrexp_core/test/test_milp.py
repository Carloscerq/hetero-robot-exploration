"""The exact reference: brute-force equality, validate-clean output, both
subtour formulations and both objective forms.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from mrexp_core import metrics as M
from mrexp_core.solution import Solution
from mrexp_core.solvers import greedy
from mrexp_core.validate import validate

pytest.importorskip("pulp", reason="the MILP reference is an offline extra")
from mrexp_core.solvers import milp  # noqa: E402


@pytest.fixture(scope="module")
def five_refs(five):
    return M.References.from_solution(greedy.solve(five).solution)


def brute_force(instance, refs, *, alpha=0.5, big_m=M.DEFAULT_BIG_M):
    """Every legal plan, enumerated. Shares no code with the MILP by design."""
    robots = list(instance.robots)
    best: tuple[float, dict[str, tuple[int, ...]]] | None = None

    positions = range(instance.n_subareas)
    for labels in itertools.product([*robots, None], repeat=instance.n_subareas):
        groups = {rid: [h for h, owner in zip(positions, labels) if owner == rid] for rid in robots}
        for orders in itertools.product(*(itertools.permutations(groups[rid]) for rid in robots)):
            routes = dict(zip(robots, orders))
            candidate = Solution(instance)
            legal = True
            for rid, stops in routes.items():
                for h in stops:
                    if not instance.a[candidate.routes[rid].index, h]:
                        legal = False
                        break
                    candidate.insert(rid, h)
                if not legal:
                    break
            if not legal or not validate(candidate).ok:
                continue
            value = M.objective(candidate, refs, alpha=alpha, big_m=big_m)
            if best is None or value < best[0] - 1e-12:
                best = (value, {rid: tuple(stops) for rid, stops in routes.items()})
    assert best is not None
    return best


def test_the_milp_optimum_equals_brute_force(five, five_refs) -> None:
    """Equality with brute force on the 5-subarea instance."""
    enumerated, routes = brute_force(five, five_refs)
    result = milp.solve(five, refs=five_refs, time_limit=120)

    assert result.stats.status == "optimal"
    assert validate(result.solution).ok
    assert result.stats.objective == pytest.approx(enumerated, rel=1e-6)
    assert M.objective(result.solution, five_refs) == pytest.approx(enumerated, rel=1e-6)
    assert sum(len(v) for v in routes.values()) == len(result.solution.assignment)


def test_the_milp_objective_is_the_one_metrics_computes(five, five_refs) -> None:
    """Otherwise 'never beats the optimum' compares two different functions."""
    for alpha in (0.0, 0.5, 1.0):
        result = milp.solve(five, refs=five_refs, alpha=alpha, time_limit=120)
        assert result.stats.objective == pytest.approx(
            M.objective(result.solution, five_refs, alpha=alpha), rel=1e-6
        )


def test_no_solver_beats_the_optimum(five, five_refs) -> None:
    optimum = milp.solve(five, refs=five_refs, time_limit=120)
    baseline = greedy.solve(five, refs=five_refs)

    assert validate(baseline.solution).ok
    assert baseline.stats.objective >= optimum.stats.objective - 1e-9


def test_both_subtour_formulations_find_the_same_optimum(five, five_refs) -> None:
    mtz = milp.solve(five, refs=five_refs, formulation="mtz", time_limit=120)
    scf = milp.solve(five, refs=five_refs, formulation="scf", time_limit=120)

    assert mtz.stats.status == scf.stats.status == "optimal"
    assert mtz.stats.objective == pytest.approx(scf.stats.objective, rel=1e-6)
    assert validate(mtz.solution).ok and validate(scf.solution).ok
    with pytest.raises(ValueError, match="mtz"):
        milp.solve(five, formulation="nope")


def test_the_flow_relaxation_is_at_least_as_tight_as_mtz(five, five_refs) -> None:
    """The single-commodity flow bound must not be below MTZ's."""
    optimum = milp.solve(five, refs=five_refs, time_limit=120).stats.objective
    mtz = milp.lp_bound(five, refs=five_refs, formulation="mtz")
    scf = milp.lp_bound(five, refs=five_refs, formulation="scf")

    assert mtz <= scf + 1e-9
    assert scf <= optimum + 1e-9


def test_alpha_corners_trade_makespan_against_energy(five, five_refs) -> None:
    fastest = milp.solve(five, refs=five_refs, alpha=1.0, time_limit=120).solution
    cheapest = milp.solve(five, refs=five_refs, alpha=0.0, time_limit=120).solution

    assert fastest.makespan <= cheapest.makespan + 1e-6
    assert cheapest.total_energy <= fastest.total_energy + 1e-6


def test_the_epsilon_constraint_form_respects_its_cap(five, five_refs) -> None:
    """The ε-constraint form."""
    weighted = milp.solve(five, refs=five_refs, alpha=0.5, time_limit=120).solution
    cap = weighted.makespan * 1.5

    constrained = milp.solve(five, refs=five_refs, t_max=cap, time_limit=120)

    assert constrained.stats.status == "optimal"
    assert validate(constrained.solution).ok
    assert M.epsilon_feasible(constrained.solution, cap)
    assert constrained.solution.total_energy <= weighted.total_energy + 1e-6


def test_an_impossible_cap_postpones_rather_than_failing(five, five_refs) -> None:
    """``z_h`` is the escape valve in the exact solver too."""
    result = milp.solve(five, refs=five_refs, t_max=1e-3, time_limit=120)

    assert result.stats.status in ("optimal", "infeasible")
    if result.stats.status == "optimal":
        assert result.solution.postponed
        assert validate(result.solution).ok


def test_t_is_only_claimed_when_the_objective_drives_it(five, five_refs) -> None:
    """At ``alpha = 0`` HiGHS may leave ``T`` slack; claiming it would be a lie
    that ``validate.makespan`` rightly rejects."""
    driven = milp.solve(five, refs=five_refs, alpha=1.0, time_limit=120).solution
    assert driven.reported_makespan is not None
    assert driven.reported_makespan == pytest.approx(driven.makespan, abs=1e-6)
    assert validate(driven).ok

    slack = milp.solve(five, refs=five_refs, alpha=0.0, time_limit=120).solution
    assert slack.reported_makespan is None
    assert validate(slack).ok


def test_a_tight_budget_postpones_subareas(five, five_refs) -> None:
    """A tight E_r postpones subareas instead of making the model infeasible."""
    tight = replace(five, budget=five.homeward_energy * 1.05)
    result = milp.solve(tight, refs=five_refs, time_limit=120)

    assert result.stats.status == "optimal"
    assert result.solution.postponed
    assert validate(result.solution).ok


def test_an_inaccessible_subarea_is_never_assigned(five, five_refs) -> None:
    blocked = five.a.copy()
    blocked[five.robot_index("husky"), :] = False
    result = milp.solve(replace(five, a=blocked), refs=five_refs, time_limit=120)

    assert result.solution.routes["husky"].is_empty
    assert validate(result.solution).ok


def test_an_empty_task_set_solves_trivially(five, five_refs) -> None:
    """``H = ∅`` is a real runtime state (a fully explored map), and the exact
    solver has to return the empty-but-legal plan rather than fall over."""
    from dataclasses import replace

    import numpy as np

    empty = replace(
        five,
        subareas=(),
        tau=np.zeros((five.n_robots, 0)),
        eps=np.zeros((five.n_robots, 0)),
        a=np.zeros((five.n_robots, 0), dtype=bool),
        affordable=np.zeros((five.n_robots, 0), dtype=bool),
        node_of_subarea={},
    )
    result = milp.solve(empty, refs=five_refs, time_limit=30)

    assert result.stats.status == "optimal"
    assert validate(result.solution).ok
    assert all(route.is_empty for route in result.solution.routes.values())


def test_the_stats_carry_the_gap_and_the_model_size(five, five_refs) -> None:
    """Every solve is timed and logged, and reports whether it closed the instance."""
    result = milp.solve(five, refs=five_refs, time_limit=120)
    extra = result.stats.extra

    assert result.stats.status == "optimal"
    assert extra["mip_gap"] == pytest.approx(0.0, abs=1e-6)
    assert extra["variables"] > 0 and extra["constraints"] > 0
    assert extra["formulation"] == "scf"
    assert result.stats.wall_s > 0
    assert "solver" in result.stats.as_dict()


def test_a_truncated_search_never_returns_worse_than_the_baseline(five, five_refs) -> None:
    """A truncated MILP never returns worse than the greedy baseline."""
    baseline = greedy.solve(five, refs=five_refs)
    squeezed = milp.solve(five, refs=five_refs, time_limit=0.0)

    assert squeezed.stats.status != "optimal"
    assert squeezed.stats.objective <= baseline.stats.objective + 1e-9
    assert validate(squeezed.solution).ok


def test_the_floor_can_be_turned_off(five, five_refs) -> None:
    """Because "what would it have returned?" is a question about the method."""
    unguarded = milp.solve(five, refs=five_refs, time_limit=0.0, floor=False)

    assert unguarded.stats.extra["returned"] == "milp"


def test_a_proven_optimum_is_never_second_guessed(five, five_refs) -> None:
    exact = milp.solve(five, refs=five_refs, time_limit=60.0)

    assert exact.stats.status == "optimal"
    assert exact.stats.extra["returned"] == "milp"
    assert exact.stats.objective <= greedy.solve(five, refs=five_refs).stats.objective


def test_the_warm_start_is_handed_over_and_recorded(five, five_refs) -> None:
    plan = greedy.solve(five, refs=five_refs).solution
    seeded = milp.solve(five, refs=five_refs, warm_start=plan, time_limit=30.0)

    assert seeded.stats.extra["warm_started"] is True
    assert seeded.stats.status == "optimal"
    assert validate(seeded.solution).ok
