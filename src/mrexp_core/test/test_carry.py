"""Churn control in the solver: carry-over and stickiness.

Every test stops on ``max_iterations``.
"""

from __future__ import annotations

import pytest

from mrexp_core import metrics as M
from mrexp_core.solution import Solution
from mrexp_core.solvers import alns, carry, greedy
from mrexp_core.solvers.operators import Scorer
from mrexp_core.validate import validate

from conftest import build_tiny


@pytest.fixture(scope="module")
def calibrated():
    instance, baseline, refs = greedy.calibrate(build_tiny())
    return instance, baseline.solution, refs


def _ids(instance, solution):
    return {rid: [instance.subareas[h].id for h in r.stops] for rid, r in solution.routes.items()}


def test_carrying_a_plan_onto_its_own_instance_reproduces_it(calibrated):
    instance, baseline, _ = calibrated
    carried = carry.carry_over(instance, _ids(instance, baseline))
    assert carried.route_ids() == baseline.route_ids()
    assert validate(carried).ok


def test_vanished_subareas_are_dropped_and_new_ones_filled(calibrated):
    instance, baseline, _ = calibrated
    previous = _ids(instance, baseline)
    rid = max(previous, key=lambda r: len(previous[r]))
    gone = previous[rid][0]
    new = previous[rid][-1]
    previous[rid] = [s for s in previous[rid] if s != new] + [99_999]   # 99999 vanished
    carried = carry.carry_over(instance, previous)
    every = [i for ids in carried.route_ids().values() for i in ids]
    assert 99_999 not in every
    assert new in every                       # not in the old plan: filled in
    assert carried.route_ids()[rid][0] == gone  # order kept
    unfilled = carry.carry_over(instance, previous, fill=False)
    assert new not in [i for ids in unfilled.route_ids().values() for i in ids]


def test_a_carried_stop_that_no_longer_fits_is_dropped_not_forced(calibrated):
    instance, baseline, _ = calibrated
    # Exactly the trip home: the empty route fits, no subarea does.
    poor = instance.with_budgets(
        {rid: float(instance.homeward_energy[r]) + 1e-6 for r, rid in enumerate(instance.robots)}
    )
    carried = carry.carry_over(poor, _ids(instance, baseline), fill=False)
    assert validate(carried).ok
    assert all(not r.stops for r in carried.routes.values())


def test_previous_owner_is_by_position_and_skips_unknown_ids(calibrated):
    instance, baseline, _ = calibrated
    previous = _ids(instance, baseline)
    previous.setdefault(instance.robots[0], []).append(99_999)
    owners = carry.previous_owner(instance, previous)
    assert owners == dict(baseline.assignment)


def test_reassignment_counts_moved_and_postponed_subareas(calibrated):
    instance, baseline, _ = calibrated
    owners = dict(baseline.assignment)
    assert M.reassignment(baseline, owners) == 0.0
    moved = baseline.copy()
    h = next(iter(owners))
    moved.remove(h)
    assert M.reassignment(moved, owners) == pytest.approx(1 / len(owners))
    assert M.reassignment(baseline, {}) == 0.0


def test_the_scorer_charges_insertion_off_the_old_robot(calibrated):
    instance, baseline, refs = calibrated
    owners = dict(baseline.assignment)
    h, old = next(iter(owners.items()))
    other = next(r for r in instance.robots if r != old)
    sol = baseline.copy()
    sol.remove(h)
    plain = Scorer.from_refs(instance, refs)
    sticky = Scorer.from_refs(instance, refs, stickiness=0.5, prev_owner=owners)
    if instance.a[instance.robot_index(other), h]:
        d = sol.insertion_delta(other, h)
        assert sticky.insertion(sol, other, h, d) == pytest.approx(
            plain.insertion(sol, other, h, d) + 0.5 / len(owners)
        )
    d = sol.insertion_delta(old, h)
    assert sticky.insertion(sol, old, h, d) == pytest.approx(plain.insertion(sol, old, h, d))


def test_stickiness_never_increases_reassignment_and_keeps_plans_valid(calibrated):
    instance, baseline, refs = calibrated
    # A "plan in force" deliberately different from what the search likes:
    # every subarea on the robot greedy did not pick, where allowed.
    owners_plan: dict[str, list[int]] = {rid: [] for rid in instance.robots}
    for h, rid in baseline.assignment.items():
        alt = next((r for r in instance.robots if r != rid and instance.a[instance.robot_index(r), h]), rid)
        owners_plan[alt].append(instance.subareas[h].id)
    carried = carry.carry_over(instance, owners_plan)
    owners = carry.previous_owner(instance, owners_plan)

    def run(lam):
        res = alns.solve(
            instance, refs=refs, deadline_s=None, max_iterations=150, seed=3,
            warm_start=carried, config=alns.ALNSConfig(stickiness=lam),
            prev_owner=owners,
        )
        assert validate(res.solution).ok
        return M.reassignment(res.solution, owners), res

    loose, _ = run(0.0)
    tight, res = run(5.0)
    assert tight <= loose
    assert res.stats.extra["reassignment"] == pytest.approx(tight, abs=1e-4)


def test_zero_stickiness_is_the_old_search(calibrated):
    instance, baseline, refs = calibrated
    kw = dict(refs=refs, deadline_s=None, max_iterations=80, seed=4)
    a = alns.solve(instance, **kw)
    b = alns.solve(instance, **kw, prev_owner=dict(baseline.assignment))
    assert a.solution.route_ids() == b.solution.route_ids()


def test_handing_work_to_a_free_robot_is_not_reassignment(calibrated):
    instance, baseline, refs = calibrated
    owners = dict(baseline.assignment)
    h, old = next(iter(owners.items()))
    other = next(r for r in instance.robots if r != old)
    moved = baseline.copy()
    moved.remove(h)
    if moved.can_insert(other, h):
        moved.insert(other, h)
        assert M.reassignment(moved, owners) == pytest.approx(1 / len(owners))
        assert M.reassignment(moved, owners, frozenset({other})) == 0.0
    sticky = Scorer.from_refs(instance, refs, stickiness=0.5, prev_owner=owners,
                              free_robots={other})
    plain = Scorer.from_refs(instance, refs)
    sol = baseline.copy()
    sol.remove(h)
    d = sol.insertion_delta(other, h)
    assert sticky.insertion(sol, other, h, d) == pytest.approx(plain.insertion(sol, other, h, d))
