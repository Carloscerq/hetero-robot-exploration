"""``E_total`` charges each robot's idle draw until the makespan.

``E_total = Σ_r g_r + Σ_r p_idle,r · (T − c_r) / 3600``; budgets still see ``g_r``.
The tests pin the formula, the off switch, the ALNS scorer and the MILP.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from mrexp_core import metrics as M
from mrexp_core.solution import Solution
from mrexp_core.solvers import greedy, milp
from mrexp_core.solvers.operators import Scorer


@pytest.fixture(scope="module")
def five_refs(five):
    return M.References.from_solution(greedy.solve(five).solution)


def test_idle_energy_is_each_robot_idling_until_the_makespan(tiny) -> None:
    sol = Solution(tiny, {"husky": [0, 1, 2, 3]})
    t = sol.makespan
    want = sum(
        tiny.spec(rid).idle_power * (t - r.time) / 3600.0
        for rid, r in sol.routes.items()
    )
    assert want > 0, "the fixture should leave someone idling"
    assert sol.idle_energy == pytest.approx(want)
    assert sol.route_energy == pytest.approx(sum(r.energy for r in sol.routes.values()))
    assert sol.total_energy == pytest.approx(sol.route_energy + sol.idle_energy)
    # The slowest robot never idles.
    slowest = max(sol.routes.values(), key=lambda r: r.time)
    assert t - slowest.time == pytest.approx(0.0)


def test_switching_it_off_restores_the_pre_s66_objective(tiny) -> None:
    old = replace(tiny, idle_to_makespan=False)
    sol = Solution(old, {"husky": [0, 1, 2, 3]})
    assert sol.idle_energy == 0.0
    assert sol.total_energy == pytest.approx(sol.route_energy)


def test_budgets_still_see_route_energy_only(tiny) -> None:
    """C7 is about the battery a route drains; idling at base after the route
    is not on that budget (the robot can charge there)."""
    sol = greedy.solve(tiny).solution
    for rid, route in sol.routes.items():
        assert greedy.mission_energy(sol)[rid] == pytest.approx(route.energy)


@pytest.mark.parametrize("alpha", (0.0, 0.5, 1.0))
@pytest.mark.parametrize("idle", (True, False))
def test_the_scorer_is_the_exact_change_in_search_cost(five, five_refs, alpha, idle):
    """Scorer's docstring promises the exact delta of ``metrics.search_cost``;
    with the idle term that delta depends on every robot (through T)."""
    instance = replace(five, idle_to_makespan=idle)
    base = greedy.solve(instance).solution
    assigned = sorted(base.assignment)
    for h in assigned[:2]:
        base.remove(h)
    scorer = Scorer.from_refs(instance, five_refs, alpha=alpha)
    before = M.search_cost(base, five_refs, alpha=alpha, beta=scorer.beta,
                           big_m=scorer.big_m)
    checked = 0
    for rid in instance.robots:
        r = instance.robot_index(rid)
        for h in sorted(base.postponed):
            if not instance.a[r, h]:
                continue
            route = base.routes[rid]
            for pos in range(len(route.stops) + 1):
                delta = base.insertion_delta(rid, h, pos)
                if not delta.is_finite:
                    continue
                trial = base.copy()
                trial.insert(rid, h, pos)
                after = M.search_cost(trial, five_refs, alpha=alpha, beta=scorer.beta,
                                      big_m=scorer.big_m)
                assert scorer.insertion(base, rid, h, delta) == pytest.approx(
                    after - before, abs=1e-9
                )
                checked += 1
    assert checked


@pytest.mark.parametrize("idle", (True, False))
def test_the_milp_optimizes_the_same_e_total(five, five_refs, idle) -> None:
    instance = replace(five, idle_to_makespan=idle)
    result = milp.solve(instance, refs=five_refs, alpha=0.0, time_limit=120)
    assert result.stats.objective == pytest.approx(
        M.objective(result.solution, five_refs, alpha=0.0), rel=1e-6
    )


def test_at_alpha_zero_parking_a_robot_is_no_longer_free(five, five_refs) -> None:
    """With idling priced, the α = 0 optimum is never worse on makespan than the
    old one.
    """
    new = milp.solve(five, refs=five_refs, alpha=0.0, time_limit=120).solution
    old_inst = replace(five, idle_to_makespan=False)
    old = milp.solve(old_inst, refs=five_refs, alpha=0.0, time_limit=120).solution
    assert new.makespan <= old.makespan + 1e-6
