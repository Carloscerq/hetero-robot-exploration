"""The message conversions: ids stay ids, unknown stays -1, extras survive.

Skipped on the host, where ``mrexp_msgs`` is not built.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mrexp_msgs", reason="needs a colcon build of mrexp_msgs")

from mrexp_msgs.msg import PlanStats, RobotState, RoutePlan  # noqa: E402

from mrexp_core import routes  # noqa: E402
from mrexp_core.execution import PlannedLeg  # noqa: E402
from mrexp_core.fleet import Fleet  # noqa: E402
from mrexp_core.observation import RobotMode, RobotObs  # noqa: E402
from mrexp_core.solvers import greedy  # noqa: E402
from mrexp_core.solvers.alns import solve as alns_solve  # noqa: E402
from mrexp_core.world.grid import OCCUPIED, UNKNOWN, Grid, GridGeometry  # noqa: E402
from mrexp_core.world.world_spec import WorldSpec  # noqa: E402
from mrexp_planner import conversions as cv  # noqa: E402


@pytest.fixture(scope="module")
def instance():
    """A real instance: world_a's walls known, its interior unknown."""
    from mrexp_core import instance as inst_mod
    from mrexp_core.instance import InstanceConfig
    from mrexp_core.observation import SimState
    from mrexp_core.world.partition import PartitionConfig

    world = WorldSpec.load("world_a")
    truth = world.to_grid()
    grid = truth.blank_like()
    grid.occupancy[truth.occupied_mask()] = OCCUPIED

    fleet = Fleet.load("hetero")
    robots = {
        rid: RobotObs(
            id=rid,
            spec_name=fleet.spec(rid).name,
            pose=world.spawn_pose(fleet.spec(rid).name),
            energy_remaining=fleet.spec(rid).energy_capacity,
        )
        for rid in fleet.ids
    }
    state = SimState(time=12.5, robots=robots, coverage=0.0, known_cells=0)
    return inst_mod.from_observation(
        grid,
        fleet,
        world.base,
        state,
        config=InstanceConfig(partition=PartitionConfig(block_m=4.0)),
    )


@pytest.fixture(scope="module")
def solved(instance):
    budgeted, baseline, refs = greedy.calibrate(instance, factor=1.3)
    result = alns_solve(budgeted, refs=refs, seed=7, max_iterations=60)
    return budgeted, result


@pytest.mark.parametrize("yaw", [0.0, 0.5, -1.25, math.pi / 2, 3.0, -3.0])
def test_yaw_round_trips_through_the_quaternion(yaw):
    assert cv.yaw_of(cv.quaternion_of(yaw)) == pytest.approx(yaw, abs=1e-9)


def test_pose_round_trips():
    pose = (1.5, -2.25, 1.5708)
    back = cv.pose_tuple(cv.pose_msg(pose))
    assert back[0] == pytest.approx(pose[0])
    assert back[1] == pytest.approx(pose[1])
    assert back[2] == pytest.approx(pose[2])


def test_a_two_tuple_waypoint_gets_zero_yaw():
    assert cv.pose_tuple(cv.pose_msg((3.0, 4.0)))[2] == pytest.approx(0.0)


def test_robot_state_round_trips_and_keeps_remaining_energy():
    """Remaining energy, never capacity."""
    obs = RobotObs(
        id="husky",
        spec_name="husky",
        pose=(3.0, 1.5, 0.25),
        energy_remaining=123.75,
        energy_used=56.25,
        distance=42.0,
        mode=RobotMode.RETURNING,
        waypoints_remaining=4,
        current_goal=(9.0, 8.0),
        recharge_trips=2,
        idle_time=7.5,
    )
    back = cv.robot_obs(cv.robot_state_msg(obs))

    assert back.id == obs.id
    assert back.energy_remaining == pytest.approx(123.75)
    assert back.energy_used == pytest.approx(56.25)
    assert back.distance == pytest.approx(42.0)
    assert back.mode is RobotMode.RETURNING
    assert back.waypoints_remaining == 4
    assert back.current_goal == pytest.approx(obs.current_goal)
    assert back.recharge_trips == 2
    assert back.idle_time == pytest.approx(7.5)
    assert back.pose[0] == pytest.approx(3.0)
    assert back.pose[2] == pytest.approx(0.25)


def test_no_goal_survives_as_none_not_as_the_origin():
    obs = RobotObs(id="h", spec_name="husky", pose=(0, 0, 0), energy_remaining=1.0)
    assert cv.robot_obs(cv.robot_state_msg(obs)).current_goal is None


def test_every_robot_mode_crosses_the_wire():
    """The msg constants and the enum must not drift apart."""
    for mode in RobotMode:
        obs = RobotObs(
            id="h", spec_name="husky", pose=(0, 0, 0), energy_remaining=1.0, mode=mode
        )
        assert cv.robot_obs(cv.robot_state_msg(obs)).mode is mode


def test_an_empty_mode_string_reads_as_idle():
    """A default-constructed RobotState must not blow up RobotMode()."""
    msg = RobotState()
    msg.robot_id = "husky"
    assert cv.robot_obs(msg).mode is RobotMode.IDLE


def test_sim_state_names_the_robots_that_never_reported():
    """The readiness-gate diagnostic, instead of a KeyError inside the builder."""
    msg = RobotState()
    msg.robot_id = "husky"
    with pytest.raises(KeyError) as excinfo:
        cv.sim_state(
            {"husky": msg},
            time=1.0,
            coverage=0.0,
            known_cells=0,
            require=["husky", "turtlebot"],
        )
    assert "turtlebot" in str(excinfo.value)
    assert "husky" not in str(excinfo.value)


def test_sim_state_carries_events_through():
    msg = RobotState()
    msg.robot_id = "husky"
    state = cv.sim_state(
        {"husky": msg},
        time=3.0,
        coverage=0.5,
        known_cells=9,
        events=["map_delta", "subarea_done:17"],
    )
    assert state.events == ("map_delta", "subarea_done:17")
    assert state.time == pytest.approx(3.0)


def test_subareas_cross_as_ids_with_their_tags(instance):
    msg = cv.subarea_array_msg(
        instance.subareas,
        plan_id=1,
        map_revision=0,
        sim_time_s=instance.time,
        block_m=4.0,
        blocks_x=5,
        blocks_y=5,
        map_source="truth",
        coverage=0.0,
        known_cells=0,
    )
    assert len(msg.subareas) == len(instance.subareas)
    assert [s.id for s in msg.subareas] == [s.id for s in instance.subareas]

    for sent, sub in zip(msg.subareas, instance.subareas):
        assert sent.unknown_cells == sub.unknown_cells
        assert sent.tag == sub.tag
        assert set(sent.tags) == set(sub.tags)
        assert sent.unknown_area_m2 == pytest.approx(sub.unknown_area)
        assert sent.rep.x == pytest.approx(sub.rep_pose[0])

    # The headline property: every subarea has work left, so H is non-empty and
    # the "walls known, interior unknown" map source did what it claims.
    assert all(s.unknown_cells > 0 for s in msg.subareas)


def test_route_plan_carries_ids_and_slices_back_into_the_same_legs(solved):
    instance, result = solved
    solution = result.solution
    paths = routes.fleet_paths(instance, solution)

    for rid, path in paths.items():
        msg = cv.route_plan_msg(instance, solution, rid, path, plan_id=3)

        expected_ids = [instance.subareas[h].id for h in solution.routes[rid].stops]
        assert list(msg.subarea_ids) == expected_ids
        assert len(msg.leg_start) == len(msg.subarea_ids) + 1
        assert list(msg.leg_start) == sorted(msg.leg_start)
        assert len(msg.pose_subarea_id) == len(msg.poses)

        legs = cv.planned_legs(msg)
        assert len(legs) == len(path.legs)
        assert [l.subarea_id for l in legs] == [l.subarea_id for l in path.legs]
        assert legs[-1].is_homeward
        for got, want in zip(legs, path.legs):
            assert len(got.poses) == len(want.waypoints)
            assert got.distance == pytest.approx(want.distance)


def test_pose_subarea_ids_are_ids_and_match_their_leg(solved):
    """ids, not indices into subarea_ids: an event string needs no lookup."""
    instance, result = solved
    solution = result.solution

    for rid, path in routes.fleet_paths(instance, solution).items():
        msg = cv.route_plan_msg(instance, solution, rid, path, plan_id=1)
        bounds = list(msg.leg_start) + [len(msg.poses)]
        for n, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            want = -1 if n == len(msg.subarea_ids) else msg.subarea_ids[n]
            assert set(msg.pose_subarea_id[lo:hi]) in ({want}, set())
        for sid in msg.pose_subarea_id:
            assert sid == -1 or sid in instance.node_of_subarea


def test_route_plan_carries_the_energy_numbers_the_executor_guards_on(solved):
    instance, result = solved
    solution = result.solution

    for rid, path in routes.fleet_paths(instance, solution).items():
        msg = cv.route_plan_msg(instance, solution, rid, path, plan_id=1)
        r = instance.robot_index(rid)
        assert msg.reserve_wh == pytest.approx(instance.spec(rid).reserve)
        assert msg.budget_wh == pytest.approx(instance.budget[r])
        assert msg.homeward_energy_wh == pytest.approx(instance.homeward_energy[r])
        assert msg.route_energy_wh == pytest.approx(solution.routes[rid].energy)
        # The route must fit the budget: C7, as the plan ships it.
        assert msg.route_energy_wh <= msg.budget_wh + 1e-6


def test_the_homeward_leg_can_be_given_the_dock_heading(solved):
    instance, result = solved
    rid = instance.robots[0]
    path = routes.route_path(instance, rid, result.solution.routes[rid])
    msg = cv.route_plan_msg(
        instance, result.solution, rid, path, plan_id=1, final_yaw=1.5708
    )
    assert cv.pose_tuple(msg.poses[-1].pose)[2] == pytest.approx(1.5708)


def test_plan_stats_promotes_the_reported_extras(solved):
    _, result = solved
    msg = cv.plan_stats_msg(result.stats)

    assert msg.solver == result.stats.solver
    assert msg.status == result.stats.status
    assert msg.iterations == result.stats.iterations
    assert msg.wall_s == pytest.approx(result.stats.wall_s)
    assert msg.accepted_moves == result.stats.extra["accepted"]
    assert msg.rejected_moves == result.stats.extra["rejected"]
    assert msg.best_iteration == result.stats.extra["best_iteration"]
    assert msg.time_to_best_s == pytest.approx(result.stats.extra["time_to_best_s"])
    assert msg.deadline_hit == bool(result.stats.extra["deadline_hit"])
    assert msg.warm_started == bool(result.stats.extra["warm_started"])

    # Promoted keys must not also appear in `extra`, or a CSV double-counts them.
    keys = {kv.key for kv in msg.extra}
    assert "accepted" not in keys and "deadline_hit" not in keys
    # The diagnostics do stay there.
    assert "weights_destroy" in keys and "operator_calls" in keys


def test_an_unknown_extra_key_survives_untouched():
    """Unknown extras survive, so new metrics need no .msg edit."""
    from mrexp_core.solvers import SolveStats

    stats = SolveStats(
        solver="alns",
        wall_s=0.25,
        status="ok",
        iterations=7,
        objective=1.5,
        extra={"accepted": 3, "a_brand_new_s5_metric": [1, 2, 3]},
    )
    msg = cv.plan_stats_msg(stats)
    found = {kv.key: kv.value for kv in msg.extra}
    assert found["a_brand_new_s5_metric"] == repr([1, 2, 3])
    assert msg.accepted_moves == 3


def test_extra_fields_can_be_set_positionally():
    from mrexp_core.solvers import SolveStats

    stats = SolveStats(solver="greedy", wall_s=0.01, status="ok")
    msg = cv.plan_stats_msg(
        stats, plan_id=4, n_subareas=17, coverage_truth=0.5, valid=True
    )
    assert (msg.plan_id, msg.n_subareas, msg.valid) == (4, 17, True)
    assert msg.coverage_truth == pytest.approx(0.5)


def test_plan_stats_tolerates_a_none_objective():
    from mrexp_core.solvers import SolveStats

    msg = cv.plan_stats_msg(SolveStats(solver="g", wall_s=0.0, objective=None))
    assert msg.objective == pytest.approx(0.0)


def test_unknown_stays_minus_one_through_the_occupancy_grid():
    """255 would read as 'lethal' in a costmap and as 'known' in coverage."""
    geom = GridGeometry(20, 12, 0.1, origin_x=1.0, origin_y=-2.0)
    grid = Grid.unknown(geom)
    grid.occupancy[3, 4] = OCCUPIED
    grid.occupancy[5, 6] = 0

    msg = cv.grid_msg(grid)
    assert msg.info.width == 20 and msg.info.height == 12
    assert msg.info.resolution == pytest.approx(0.1)
    assert msg.info.origin.position.x == pytest.approx(1.0)
    assert msg.info.origin.position.y == pytest.approx(-2.0)
    assert min(msg.data) == UNKNOWN == -1

    back = cv.grid_from_msg(msg, terrain=grid.terrain)
    assert np.array_equal(back.occupancy, grid.occupancy)
    assert np.array_equal(back.terrain, grid.terrain)
    assert back.geom.origin_x == pytest.approx(1.0)


def test_terrain_must_be_carried_or_every_cell_becomes_flat():
    """OccupancyGrid has no second channel: this is why the sidecar exists."""
    world = WorldSpec.load("world_a")
    truth = world.to_grid()
    msg = cv.grid_msg(truth)

    without = cv.grid_from_msg(msg)
    assert len(set(np.unique(without.terrain))) == 1, "expected an all-flat grid"

    with_sidecar = cv.grid_from_msg(msg, terrain=truth.terrain)
    assert np.array_equal(with_sidecar.terrain, truth.terrain)
    assert len(set(np.unique(with_sidecar.terrain))) > 1, (
        "world_a has narrow and rough zones; losing them loses a_rh"
    )


@pytest.mark.parametrize(
    "token,kind,robot,subarea",
    [
        ("map_delta", "map_delta", "", -1),
        ("subarea_done:17", "subarea_done", "", 17),
        ("route_complete:husky", "route_complete", "husky", -1),
        ("reserve_hit:turtlebot", "reserve_hit", "turtlebot", -1),
        ("charged:husky", "charged", "husky", -1),
        ("depleted:husky", "depleted", "husky", -1),
    ],
)
def test_event_tokens_parse_into_their_fields(token, kind, robot, subarea):
    msg = cv.event_msg(token, sim_time_s=2.5, seq=3)
    assert msg.event == token
    assert msg.robot_id == robot
    assert msg.subarea_id == subarea
    assert cv.parse_event(msg)[0] == kind
    assert msg.sim_time_s == pytest.approx(2.5)


def test_subarea_done_keeps_the_robot_id_when_given_one():
    msg = cv.event_msg("subarea_done:17", robot_id="husky")
    assert (msg.robot_id, msg.subarea_id) == ("husky", 17)
