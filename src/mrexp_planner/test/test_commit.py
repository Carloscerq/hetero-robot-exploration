"""The commit horizon, planner half.

A pinned robot's target leaves ``H``, its route starts at that subarea's
representative with the leg's energy spent, and the published route puts the
pin back as leg 0.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from mrexp_core.fleet import Fleet
from mrexp_core.observation import RobotMode, RobotObs, SimState
from mrexp_core.world.world_spec import WorldSpec
from mrexp_planner import conversions as cv
from mrexp_planner.planner_node import SolveInputs, build_grid, pin_state, solve_once

WORLD = "world_a"


@pytest.fixture(scope="module")
def setting():
    world = WorldSpec.load(WORLD)
    fleet = Fleet.load("hetero")
    truth, grid = build_grid(world, map_source="truth", merged=None)
    robots = {
        rid: RobotObs(
            id=rid,
            spec_name=fleet.spec(rid).name,
            pose=world.spawn_pose(fleet.spec(rid).name),
            energy_remaining=fleet.spec(rid).energy_capacity,
            mode=RobotMode.ROUTE_ACTIVE,
        )
        for rid in fleet.ids
    }
    state = SimState(time=0.0, robots=robots, coverage=0.0, known_cells=0)
    inputs = SolveInputs(
        grid=grid, truth=truth, fleet=fleet, base=tuple(world.base), state=state,
        clearance_m=max(fleet.spec(r).body.inscribed_radius for r in fleet.ids),
        deadline_s=0.1, seed=0,
    )
    first = solve_once(inputs)
    assert first.ok
    return inputs, first


def _busiest(out) -> str:
    return max(out.paths, key=lambda rid: len(out.paths[rid].subarea_ids))


def test_a_pinned_target_is_leg_zero_and_out_of_the_instance(setting):
    inputs, first = setting
    rid = _busiest(first)
    sid = first.paths[rid].subarea_ids[0]

    out = solve_once(replace(inputs, pins={rid: sid}))
    assert out.ok
    assert out.paths[rid].subarea_ids[0] == sid
    assert out.paths[rid].legs[0].start_node == -1   # from the robot's own pose
    assert sid not in out.instance.node_of_subarea
    assert sid in {s.id for s in out.subareas}
    assert set(out.pins) == {rid}

    # Nobody else is sent to it, and it appears exactly once.
    every = [i for p in out.paths.values() for i in p.subarea_ids]
    assert every.count(sid) == 1

    # The route the solver priced starts at the pin's representative.
    sub = out.pins[rid].subarea
    assert out.instance.nodes[out.instance.origin_node[rid]] == sub.rep_cell


def test_the_published_route_carries_the_pin_and_its_cost(setting):
    inputs, first = setting
    rid = _busiest(first)
    sid = first.paths[rid].subarea_ids[0]
    out = solve_once(replace(inputs, pins={rid: sid}))

    pin = out.pins[rid]
    msg = cv.route_plan_msg(
        out.instance, out.solution, rid, out.paths[rid], plan_id=2, pinned=pin
    )
    assert list(msg.subarea_ids)[0] == sid
    assert len(msg.leg_start) == len(msg.subarea_ids) + 1
    route = out.solution.routes[rid]
    assert msg.route_energy_wh == pytest.approx(route.energy + pin.energy_wh)
    assert msg.route_distance_m == pytest.approx(route.distance + pin.leg.distance)
    assert msg.budget_wh == pytest.approx(out.instance.budget[out.instance.robot_index(rid)] + pin.energy_wh)
    legs = cv.planned_legs(msg)
    assert legs[0].subarea_id == sid and legs[-1].is_homeward


def test_pinning_spends_the_leg_s_energy_before_the_solve(setting):
    inputs, first = setting
    rid = _busiest(first)
    sub = next(s for s in first.subareas if s.id == first.paths[rid].subarea_ids[0])
    before = inputs.state.robots[rid]
    after = pin_state(
        inputs.state, {rid: sub}, inputs.fleet, inputs.grid.resolution, inputs.grid.geom
    ).robots[rid]
    assert after.energy_remaining < before.energy_remaining
    x, y = inputs.grid.geom.cell_to_world(*sub.rep_cell)
    assert after.pose[:2] == pytest.approx((x, y))
    # Only the pinned robot moves.
    other = next(r for r in inputs.state.robots if r != rid)
    assert pin_state(
        inputs.state, {rid: sub}, inputs.fleet, inputs.grid.resolution, inputs.grid.geom
    ).robots[other] == inputs.state.robots[other]


def test_pinned_work_is_still_work(setting):
    """If the only subareas left are pinned, the mission is not over."""
    inputs, first = setting
    pins = {rid: p.subarea_ids[0] for rid, p in first.paths.items() if p.subarea_ids}
    others = frozenset(s.id for s in first.subareas) - frozenset(pins.values())
    out = solve_once(replace(inputs, pins=pins, exclude_subareas=others))
    assert out.ok
    assert out.instance.n_subareas == 0
    assert out.reachable == len(pins) > 0
    for rid, sid in pins.items():
        assert out.paths[rid].subarea_ids == (sid,)


def test_a_pin_on_a_finished_or_unknown_subarea_is_ignored(setting):
    inputs, first = setting
    rid = _busiest(first)
    sid = first.paths[rid].subarea_ids[0]
    out = solve_once(replace(inputs, pins={rid: sid}, exclude_subareas=frozenset({sid})))
    assert out.ok and out.pins == {}
    assert sid not in {i for p in out.paths.values() for i in p.subarea_ids}
    out = solve_once(replace(inputs, pins={rid: 10_000}))
    assert out.ok and out.pins == {}


def _previous(out):
    return {rid: tuple(p.subarea_ids) for rid, p in out.paths.items()}


def test_an_unchanged_situation_keeps_the_plan_in_force(setting):
    """Hysteresis: resolving the same instance must not reshuffle the plan."""
    inputs, first = setting
    again = solve_once(replace(
        inputs, previous=_previous(first), stickiness=0.1, hysteresis=0.02, seed=7,
    ))
    assert again.ok
    extra = again.stats.extra
    assert extra["warm_start"] == "carried"
    assert extra["hysteresis_gain"] <= 0.02 + 1e-9 or not extra["hysteresis_kept"]
    if extra["hysteresis_kept"]:
        assert _previous(again) == _previous(first)
    assert extra["reassignment"] == 0.0 or not extra["hysteresis_kept"]


def test_a_finished_subarea_drops_out_of_the_carried_plan(setting):
    inputs, first = setting
    rid = max(first.paths, key=lambda r: len(first.paths[r].subarea_ids))
    done = first.paths[rid].subarea_ids[0]
    out = solve_once(replace(
        inputs, previous=_previous(first), exclude_subareas=frozenset({done}),
        stickiness=0.1, hysteresis=1.0,   # δ = 100 %: always keep the carried plan
    ))
    assert out.ok and out.stats.extra["hysteresis_kept"]
    expect = {r: tuple(i for i in ids if i != done) for r, ids in _previous(first).items()}
    assert _previous(out) == expect


def test_a_cold_start_has_no_hysteresis(setting):
    _, first = setting
    assert "hysteresis_gain" not in first.stats.extra
    assert first.stats.extra["warm_start"] == "greedy"


def test_a_robot_with_nothing_left_is_free_to_take_work(setting):
    """The 5.5 repeat runs' TurtleBot: parked at base while the Husky held
    everything. Stickiness must not price handing it work."""
    inputs, first = setting
    every = tuple(i for p in first.paths.values() for i in p.subarea_ids)
    lopsided = {"husky": every, "turtlebot": ()}
    out = solve_once(replace(inputs, previous=lopsided, stickiness=0.1, hysteresis=0.02))
    assert out.ok
    assert out.stats.extra["free_robots"] == "turtlebot"
    assert out.paths["turtlebot"].subarea_ids, "the free robot was left idle"
