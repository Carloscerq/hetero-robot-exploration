"""A battery small enough to bind.

* ``Fleet.with_capacities`` / ``parse_capacities``: one ``battery_wh`` string
  for every node.
* ``RobotSpec.travel_energy_per_m``: travel legs include idle power.
* ``instance.build``: a CHARGING (or DEPLETED) robot takes no work; budgets
  floor at the trip home.
* ``RouteExecution.on_charger``: idle at base = on the charger.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from mrexp_core import instance as inst
from mrexp_core.execution import RouteExecution
from mrexp_core.fleet import Fleet, parse_capacities
from mrexp_core.observation import RobotMode
from mrexp_core.solvers import greedy
from mrexp_core.world.grid import Grid, GridGeometry
from mrexp_core.world.partition import PartitionConfig

from conftest import BASE, build_tiny, robot_obs


def test_parse_capacities_reads_the_launch_format() -> None:
    assert parse_capacities("husky=2.6, turtlebot=0.21") == {"husky": 2.6, "turtlebot": 0.21}
    assert parse_capacities("") == {}
    with pytest.raises(ValueError):
        parse_capacities("husky:2.6")


def test_with_capacities_moves_capacity_and_reserve_together() -> None:
    fleet = Fleet.load("hetero").with_capacities({"husky": 2.6})
    husky = fleet.spec("husky")
    assert husky.energy_capacity == 2.6
    assert husky.reserve == pytest.approx(2.6 * husky.reserve_fraction)
    # The other robot is untouched.
    assert fleet.spec("turtlebot") == Fleet.load("hetero").spec("turtlebot")


def test_with_capacities_refuses_unknown_ids_and_non_positive_values() -> None:
    with pytest.raises(KeyError):
        Fleet.load("hetero").with_capacities({"drone": 1.0})
    with pytest.raises(ValueError):
        Fleet.load("hetero").with_capacities({"husky": 0.0})


@pytest.mark.parametrize("rid", ["husky", "turtlebot"])
def test_travel_energy_includes_the_idle_draw_while_driving(rid) -> None:
    spec = Fleet.load("hetero").spec(rid)
    d = 10.0
    # d metres take d / model_speed seconds, during which idle power is drawn too.
    assert spec.travel_energy_per_m * d == pytest.approx(spec.energy_for(d, d / spec.model_speed))


def test_the_planner_prices_travel_with_it() -> None:
    i = build_tiny()
    r = 0
    spec = i.spec(i.robots[r])
    j = i.node_of_subarea[i.subareas[0].id]
    assert i.travel_energy(r, i.base_node, j) == pytest.approx(
        float(i.d[r, i.base_node, j]) * spec.travel_energy_per_m
    )


def _with_mode(rid, mode, energy=None):
    return replace(robot_obs(rid, energy), mode=mode)


def _build(states):
    """build_tiny's world, with these states."""
    return inst.build(
        Grid.unknown(GridGeometry(60, 60, 0.1)), Fleet.load("hetero"), states, BASE,
        config=inst.InstanceConfig(partition=PartitionConfig(block_m=2.0, clearance_m=0.335)),
    )


@pytest.mark.parametrize("mode", [RobotMode.CHARGING, RobotMode.DEPLETED])
def test_a_resting_robot_takes_no_work(mode) -> None:
    states = {"husky": _with_mode("husky", mode), "turtlebot": robot_obs("turtlebot")}
    i = build_tiny()  # sanity: the default instance gives the Husky work
    assert i.a[i.robots.index("husky")].any()

    j = _build(states)
    h = j.robots.index("husky")
    assert not j.a[h].any()
    assert not j.affordable[h].any()
    plan = greedy.solve(j).solution
    assert not plan.routes["husky"].stops
    assert plan.routes["turtlebot"].stops  # the work goes to the other robot


@pytest.mark.parametrize("mode", [RobotMode.RETURNING, RobotMode.ROUTE_ACTIVE, RobotMode.IDLE])
def test_only_resting_modes_are_excluded(mode) -> None:
    states = {"husky": _with_mode("husky", mode), "turtlebot": robot_obs("turtlebot")}
    j = _build(states)
    assert j.a[j.robots.index("husky")].any()


def test_a_drained_robot_keeps_the_instance_feasible() -> None:
    """Remaining at the reserve: budget floors at the trip home, the empty
    route is feasible and nothing is affordable."""
    i = build_tiny(husky=Fleet.load("hetero").spec("husky").reserve)
    h = i.robots.index("husky")
    assert i.budget[h] == pytest.approx(i.homeward_energy[h])
    assert i.can_reach_base.all()
    assert not i.affordable[h].any()
    i.self_check()


def _exe() -> RouteExecution:
    spec = Fleet.load("hetero").with_capacities({"husky": 2.6}).spec("husky")
    return RouteExecution(
        "husky", capacity_wh=spec.energy_capacity, reserve_wh=spec.reserve,
        energy_per_m=spec.travel_energy_per_m, charge_time_s=30.0,
    )


def test_idle_at_base_is_on_the_charger() -> None:
    exe = _exe()
    assert exe.on_charger(BASE, BASE)
    assert exe.on_charger((BASE[0] + 0.5, BASE[1], 0.0), BASE)
    assert not exe.on_charger((BASE[0] + 3.0, BASE[1], 0.0), BASE)


@pytest.mark.parametrize("mode", [RobotMode.ROUTE_ACTIVE, RobotMode.RETURNING, RobotMode.BLOCKED])
def test_a_moving_robot_is_not_on_the_charger(mode) -> None:
    exe = _exe()
    exe.mode = mode
    assert not exe.on_charger(BASE, BASE)


def test_a_small_battery_turns_for_home_with_the_idle_draw_counted() -> None:
    """At 2.6 Wh the go-home margin must price the drive's idle draw: 10 m of
    Husky is ~0.8 Wh with it, ~0.6 Wh without."""
    exe = _exe()
    exe.mode = RobotMode.ROUTE_ACTIVE
    spec = Fleet.load("hetero").spec("husky")
    far = (BASE[0] + 10.0, BASE[1], 0.0)
    need = spec.travel_energy_per_m * 10.0 * exe.homeward_detour_factor
    assert exe.homeward_energy(far, BASE) == pytest.approx(need)
    assert need > spec.energy_per_m * 10.0 * exe.homeward_detour_factor
    step = exe.tick(now=1.0, pose=far, remaining_wh=exe.reserve_wh + 0.9 * need, base=BASE)
    assert step.mode is RobotMode.RETURNING
    assert "reserve_hit:husky" in step.events


def test_model_speed_is_what_the_model_plans_with_and_nav2_keeps_speed() -> None:
    husky = Fleet.load("hetero").spec("husky")
    assert husky.model_speed_mps is not None and husky.model_speed < husky.speed
    i = build_tiny()
    r = i.robots.index("husky")
    j = i.node_of_subarea[i.subareas[0].id]
    assert i.travel_time(r, i.base_node, j) == pytest.approx(
        float(i.d[r, i.base_node, j]) / husky.model_speed
    )
    assert husky.travel_energy_per_m == pytest.approx(
        husky.energy_per_m + husky.idle_power / (3600.0 * husky.model_speed)
    )


def test_model_speed_falls_back_to_speed() -> None:
    husky = replace(Fleet.load("hetero").spec("husky"), model_speed_mps=None)
    assert husky.model_speed == husky.speed


def test_a_plan_that_only_sends_a_returning_robot_home_keeps_the_goal() -> None:
    from mrexp_core.execution import CommandKind, PlannedLeg, Trigger

    far = (BASE[0] + 8.0, BASE[1], 0.0)
    home = PlannedLeg(poses=(BASE,), subarea_id=None, distance=8.0)
    exe = _exe()
    exe.tick(now=0.0, pose=far, remaining_wh=2.6, base=BASE)
    first = exe.accept_plan([home], plan_id=1, now=0.0)
    assert first.command.kind is CommandKind.NAVIGATE
    assert exe.mode is RobotMode.RETURNING

    again = exe.accept_plan([home], plan_id=2, now=1.0)
    assert again.command.kind is CommandKind.NONE  # no cancel, no resend
    assert exe.mode is RobotMode.RETURNING and exe.current_leg.is_homeward

    done = exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=20.0)
    assert "docked:husky" in done.events


def test_a_plan_with_work_still_turns_a_returning_robot_round() -> None:
    from mrexp_core.execution import CommandKind, PlannedLeg

    far = (BASE[0] + 8.0, BASE[1], 0.0)
    home = PlannedLeg(poses=(BASE,), subarea_id=None, distance=8.0)
    work = PlannedLeg(poses=((4.0, 4.0, 0.0),), subarea_id=3, distance=5.0)
    exe = _exe()
    exe.tick(now=0.0, pose=far, remaining_wh=2.6, base=BASE)
    exe.accept_plan([home], plan_id=1, now=0.0)
    step = exe.accept_plan([work, home], plan_id=2, now=1.0)
    assert step.command.kind is CommandKind.NAVIGATE
    assert step.command.subarea_id == 3


def test_redirect_home_ends_homeward_legs_at_the_robots_dock() -> None:
    from mrexp_core.execution import PlannedLeg, redirect_home

    dock = (3.0, 1.5, 0.0)
    work = PlannedLeg(poses=((5.0, 5.0, 0.0),), subarea_id=4, distance=6.0)
    home = PlannedLeg(poses=((2.5, 2.5, 0.0), BASE), subarea_id=None, distance=5.0)
    out = redirect_home([work, home], dock)
    assert out[0] == work  # subarea legs untouched
    assert out[1].poses == ((2.5, 2.5, 0.0), dock)  # approach kept, end moved
    assert out[1].is_homeward and out[1].distance == 5.0
