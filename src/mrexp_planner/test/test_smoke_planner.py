"""The planner publishes a plan for a canned map. No Gazebo; robots are faked.

* The plan is latched: a late subscriber still receives all three topics.
* A tight budget yields postponed subareas and a valid plan, not a failure.

Needs a built workspace, so it skips on the host.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time

import pytest

pytest.importorskip("rclpy", reason="needs ROS 2")
pytest.importorskip("mrexp_msgs", reason="needs a colcon build of mrexp_msgs")

if not shutil.which("ros2"):  # pragma: no cover
    pytest.skip("needs the ros2 CLI on PATH", allow_module_level=True)

import rclpy  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import (  # noqa: E402
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)

from mrexp_core.fleet import Fleet  # noqa: E402
from mrexp_core.world.world_spec import WorldSpec  # noqa: E402
from mrexp_msgs.msg import PlanStats, RobotState, RoutePlan, SubareaArray  # noqa: E402
from mrexp_planner import conversions as cv  # noqa: E402

FLEET = "hetero"
WORLD = "world_a"
LATCHED = QoSProfile(
    depth=1,
    history=QoSHistoryPolicy.KEEP_LAST,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)
_DOMAIN = [int(os.environ.get("MREXP_TEST_DOMAIN_ID", "140"))]


@pytest.fixture
def ros_context():
    _DOMAIN[0] += 1
    os.environ["ROS_DOMAIN_ID"] = str(_DOMAIN[0])
    rclpy.init()
    yield
    rclpy.try_shutdown()


class FakeFleet(Node):
    """Two robots that exist only on the wire, plus a recorder."""

    def __init__(self) -> None:
        super().__init__("fake_fleet")
        self.fleet = Fleet.load(FLEET)
        self.world = WorldSpec.load(WORLD)

        self.plans: dict[str, RoutePlan] = {}
        self.stats: list[PlanStats] = []
        self.subareas: list[SubareaArray] = []
        self.target: dict[str, int] = {}
        """robot -> the subarea its RobotState names (default -1)."""

        self._pubs = {
            rid: self.create_publisher(RobotState, f"/{rid}/robot_state", 10)
            for rid in self.fleet.ids
        }
        for rid in self.fleet.ids:
            self.create_subscription(
                RoutePlan,
                f"/{rid}/route_plan",
                lambda msg, r=rid: self.plans.__setitem__(r, msg),
                LATCHED,
            )
        self.create_subscription(
            PlanStats, "/mrexp/plan_stats", self.stats.append, LATCHED
        )
        self.create_subscription(
            SubareaArray, "/mrexp/subareas", self.subareas.append, LATCHED
        )
        self.create_timer(0.1, self._publish)

    def _publish(self) -> None:
        for rid in self.fleet.ids:
            spec = self.fleet.spec(rid)
            msg = RobotState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "map"
            msg.robot_id = rid
            msg.spec_name = spec.name
            msg.pose = cv.pose_msg(self.world.spawn_pose(spec.name))
            msg.pose_valid = True
            msg.energy_valid = True
            msg.energy_remaining_wh = spec.energy_capacity
            msg.energy_capacity_wh = spec.energy_capacity
            msg.reserve_wh = spec.reserve
            msg.mode = RobotState.MODE_IDLE
            msg.current_subarea_id = self.target.get(rid, -1)
            msg.nav_ready = True
            msg.nav_status = "ready"
            self._pubs[rid].publish(msg)

    def wait(self, predicate, timeout: float = 120.0, what: str = "") -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return
            time.sleep(0.1)
        raise AssertionError(
            f"timed out waiting for {what}; plans={sorted(self.plans)} "
            f"stats={[(s.status, s.accepted) for s in self.stats]}"
        )


class Runner:
    def __init__(self, **params: object):
        argv = ["ros2", "run", "mrexp_planner", "planner_node", "--ros-args"]
        for key, value in params.items():
            argv += ["-p", f"{key}:={value}"]
        self.log: list[str] = []
        self.proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        threading.Thread(
            target=lambda: [self.log.append(line) for line in self.proc.stdout],
            daemon=True,
        ).start()

    def alive(self) -> bool:
        return self.proc.poll() is None

    def tail(self, n: int = 40) -> str:
        return "".join(self.log[-n:])

    def stop(self) -> None:
        import signal

        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
        except ProcessLookupError:  # pragma: no cover
            return
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            self.proc.wait(timeout=5)
        time.sleep(0.5)


class Spun:
    def __init__(self, node: Node):
        self.node = node
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def stop(self) -> None:
        self.executor.shutdown(timeout_sec=2.0)
        self.node.destroy_node()


PARAMS = {
    "world": WORLD,
    "fleet": FLEET,
    "map_source": "truth",
    "block_m": 4.0,
    "seed": 7,
    "readiness_grace_s": 1.0,
    "readiness_period": 0.5,
    "use_sim_time": "false",
}


def _run(harness: FakeFleet, **overrides):
    runner = Runner(**{**PARAMS, **overrides})
    harness.wait(
        lambda: harness.stats or not runner.alive(),
        what="PlanStats from the planner",
    )
    assert runner.alive(), f"planner died:\n{runner.tail()}"
    return runner


def test_the_planner_publishes_a_validated_plan_for_every_robot(ros_context):
    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    try:
        runner = _run(harness)
        harness.wait(
            lambda: len(harness.plans) == len(harness.fleet.ids),
            what="a RoutePlan per robot",
        )

        stats = harness.stats[-1]
        assert stats.valid, f"codes={list(stats.violation_codes)}"
        assert list(stats.violation_codes) == []
        assert stats.accepted
        assert stats.status in ("ok", "feasible", "optimal", "time_limit"), stats.status
        assert stats.solver == "alns"
        assert stats.n_robots == len(harness.fleet.ids)
        assert stats.n_subareas > 0
        assert stats.plan_id == 1

        subareas = harness.subareas[-1]
        assert len(subareas.subareas) == stats.n_subareas
        assert subareas.map_source == "truth"
        assert subareas.plan_id == stats.plan_id
        # The map source's own claim, across the wire: every subarea has work
        # left, and coverage is measured against the ground truth.
        assert all(s.unknown_cells > 0 for s in subareas.subareas)
        assert subareas.coverage == pytest.approx(0.0), (
            "coverage must use the ground-truth denominator; the no-denominator "
            "form counts the known walls and reads as 5% progress on world_a"
        )

        known_ids = {s.id for s in subareas.subareas}
        routed: list[int] = []
        for rid, plan in harness.plans.items():
            assert plan.plan_id == stats.plan_id
            assert plan.valid
            assert plan.robot_id == rid
            assert set(plan.subarea_ids) <= known_ids
            assert len(plan.leg_start) == len(plan.subarea_ids) + 1
            assert len(plan.pose_subarea_id) == len(plan.poses)
            if plan.subarea_ids:
                assert plan.poses, "a route with stops but no geometry"
            # C7 as shipped: the route fits the budget it was planned against.
            assert plan.route_energy_wh <= plan.budget_wh + 1e-6
            assert plan.reserve_wh > 0
            routed += list(plan.subarea_ids)

        # C1 across the wire: each subarea is served once or postponed, never
        # both and never neither.
        assert len(routed) == len(set(routed)), "a subarea was routed twice"
        assert set(routed).isdisjoint(set(stats.postponed_ids))
        assert len(routed) + len(stats.postponed_ids) == stats.n_subareas
        assert stats.served == len(routed)

        # Stages are reported separately, so a slow cycle is attributable.
        assert stats.partition_s > 0.0
        assert stats.distance_s > 0.0
        assert stats.wall_s >= stats.distance_s

        # The map was priced by the background worker; the solve priced only poses.
        extra = {kv.key: kv.value for kv in stats.extra}
        assert extra.get("pricing_revision") == "1", extra
        assert extra.get("pricing_failures") == "0", extra
        assert int(extra["pricing_fields"]) > 0
        assert stats.distance_s < 0.5, "the solve rebuilt the matrix itself"
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()


def test_the_plan_is_latched_for_a_late_subscriber(ros_context):
    """An executor that starts late must still get the plan in force."""
    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    late = None
    try:
        runner = _run(harness)
        harness.wait(
            lambda: len(harness.plans) == len(harness.fleet.ids),
            what="a RoutePlan per robot",
        )

        # A brand-new node, subscribing only now.
        late = FakeFleet()
        late_spun = Spun(late)
        try:
            late.wait(
                lambda: len(late.plans) == len(late.fleet.ids)
                and late.stats
                and late.subareas,
                timeout=20.0,
                what="the latched plan, stats and subareas",
            )
            assert late.plans["husky"].plan_id == harness.plans["husky"].plan_id
        finally:
            late_spun.stop()
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()


def test_a_tight_budget_postpones_instead_of_failing(ros_context):
    """A tiny budget postpones subareas instead of failing."""
    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    try:
        runner = _run(harness, budget_factor=0.05)
        harness.wait(
            lambda: len(harness.plans) == len(harness.fleet.ids),
            what="a RoutePlan per robot",
        )

        stats = harness.stats[-1]
        assert stats.valid, f"a tight budget made the model invalid: "
        assert stats.accepted
        assert stats.postponed > 0, "a 0.05x budget served everything"
        assert stats.postponed_ids
        for plan in harness.plans.values():
            assert plan.route_energy_wh <= plan.budget_wh + 1e-6
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()


def test_an_impossible_deadline_still_yields_a_valid_plan(ros_context):
    """With a 1 ms deadline, a complete validate-clean plan is still published."""
    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    try:
        runner = _run(harness, deadline_s=0.001)
        harness.wait(
            lambda: len(harness.plans) == len(harness.fleet.ids),
            what="a RoutePlan per robot",
        )

        stats = harness.stats[-1]
        assert stats.valid and stats.accepted
        assert list(stats.violation_codes) == []
        assert stats.deadline_s == pytest.approx(0.001)
        # The invariant, stated both ways: accepted implies plans, and a refusal
        # would imply none at all.
        assert (stats.accepted and harness.plans) or (
            not stats.accepted and not harness.plans
        )
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()


def _replan(node: Node, timeout: float = 5.0):
    """Call /mrexp/replan; return (response, seconds it took to answer)."""
    from std_srvs.srv import Trigger

    client = node.create_client(Trigger, "/mrexp/replan")
    assert client.wait_for_service(timeout_sec=10.0), "no /mrexp/replan"
    t0 = time.time()
    future = client.call_async(Trigger.Request())
    while not future.done() and time.time() - t0 < timeout:
        time.sleep(0.01)
    assert future.done(), "the planner did not answer /mrexp/replan"
    return future.result(), time.time() - t0


def test_a_replan_supersedes_the_plan_in_force_within_the_cycle_deadline(ros_context):
    """The loop's happy path: plan 2 replaces plan 1, inside the cycle deadline."""
    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    try:
        runner = _run(harness)
        harness.wait(lambda: len(harness.plans) == 2, what="plan 1")
        response, answered_in = _replan(harness)
        assert response.success, response.message
        assert answered_in < 1.0, "the service waited for the solve"

        harness.wait(
            lambda: any(s.plan_id == 2 and s.accepted for s in harness.stats),
            what="plan 2",
        )
        stats = next(s for s in harness.stats if s.plan_id == 2)
        assert stats.superseded_plan_id == 1
        assert stats.deadline_misses == 0
        extra = {kv.key: kv.value for kv in stats.extra}
        assert extra["trigger"] == "'service'"
        print(
            f"\nreplan cycle {float(extra['cycle_wall_s']) * 1e3:.0f} ms: partition "
            f"{stats.partition_s * 1e3:.0f}, distances {stats.distance_s * 1e3:.0f}, "
            f"calibrate {stats.build_s * 1e3:.0f}, validate {stats.validate_s * 1e3:.0f} "
            f"ms; the rest is the {stats.deadline_s * 1e3:.0f} ms search and route geometry"
        )
        assert float(extra["cycle_wall_s"]) < 0.5, extra["cycle_wall_s"]
        harness.wait(
            lambda: all(p.plan_id == 2 for p in harness.plans.values()),
            what="every RoutePlan at plan 2",
        )
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()


def test_a_slow_solver_misses_its_deadline_and_the_previous_plan_stays(ros_context):
    """A slow solver causes a deadline miss and the previous plan stays in force,
    while the node keeps answering.
    """
    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    try:
        runner = _run(harness, debug_solve_delay_s=2.0, cycle_deadline_s=0.5)
        harness.wait(lambda: len(harness.plans) == 2, what="plan 1 (not delayed)")
        assert all(p.plan_id == 1 for p in harness.plans.values())

        time.sleep(0.6)  # past the rate limit (2 Hz) since plan 1 started
        response, _ = _replan(harness)
        assert response.success and "started" in response.message, response.message

        # During the slow solve the executor is free: a second request is
        # answered at once, and queued rather than run in parallel.
        time.sleep(0.2)
        response, answered_in = _replan(harness)
        assert answered_in < 1.0
        assert "queued" in response.message, response.message

        harness.wait(
            lambda: any(s.reject_reason == "deadline_miss" for s in harness.stats),
            timeout=10.0,
            what="the deadline-miss PlanStats",
        )
        miss = next(s for s in harness.stats if s.reject_reason == "deadline_miss")
        assert not miss.accepted and miss.status == "deadline_miss"
        assert miss.plan_id == 1, "the miss must name the plan that stays in force"
        assert miss.deadline_misses == 1

        # Let the late result arrive and be discarded, and the queued replan
        # (also slow) miss in turn: still no new RoutePlan, ever.
        time.sleep(5.0)
        assert runner.alive(), runner.tail()
        assert all(p.plan_id == 1 for p in harness.plans.values()), {
            r: p.plan_id for r, p in harness.plans.items()
        }
        assert not any(s.accepted and s.plan_id > 1 for s in harness.stats)
        assert "discarded" in "".join(runner.log)
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()


def _emit(node: Node, *tokens: str, sim_time: float = 0.0) -> None:
    from mrexp_msgs.msg import Event

    if not hasattr(node, "_event_pub"):
        node._event_pub = node.create_publisher(Event, "/mrexp/events", 50)
        time.sleep(1.0)  # let discovery match the planner's subscription
    for n, token in enumerate(tokens):
        robot = token.split(":", 1)[1] if token.split(":", 1)[0] != "subarea_done" else ""
        node._event_pub.publish(
            cv.event_msg(token, robot_id=robot, sim_time_s=sim_time, seq=n)
        )


def _extra(stats) -> dict[str, str]:
    return {kv.key: kv.value for kv in stats.extra}


def _accepted(harness, plan_id: int):
    return next(
        (s for s in harness.stats if s.accepted and s.plan_id == plan_id), None
    )


def test_events_drive_replans_and_finished_subareas_are_retired(ros_context):
    """5.4 end to end on the truth map, where nothing but events can change
    the plan: subarea_done retires work without replanning, route_complete
    replans without it, and retiring everything ends the mission."""
    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    try:
        # subarea_done is a default trigger since 5.5; dropped here so the
        # test can show retirement and replanning are separate.
        runner = _run(
            harness, solve_once="false", replan_period_s=0.0,
            replan_triggers="[route_complete,docked]",
        )
        harness.wait(lambda: _accepted(harness, 1) is not None, what="plan 1")
        first = _accepted(harness, 1)
        all_ids = [s.id for s in harness.subareas[-1].subareas]
        husky_ids = list(harness.plans["husky"].subarea_ids)
        assert husky_ids, "the husky got no work; the test needs some"

        # subarea_done alone: retired, but not a trigger.
        _emit(harness, *(f"subarea_done:{i}" for i in husky_ids), sim_time=10.0)
        time.sleep(2.0)
        assert _accepted(harness, 2) is None, "subarea_done replanned"

        _emit(harness, "route_complete:husky", sim_time=11.0)
        harness.wait(lambda: _accepted(harness, 2) is not None, what="plan 2")
        second = _accepted(harness, 2)
        extra = _extra(second)
        assert extra["trigger"] == "'route_complete:husky'"
        assert int(extra["retired"]) == len(husky_ids)
        assert float(extra["trigger_latency_s"]) < 2.0
        assert second.n_subareas == first.n_subareas - len(husky_ids)
        harness.wait(
            lambda: all(p.plan_id == 2 for p in harness.plans.values()),
            what="RoutePlans at plan 2",
        )
        replanned = {i for p in harness.plans.values() for i in p.subarea_ids}
        assert replanned.isdisjoint(husky_ids), "a finished subarea was handed out again"
        assert second.coverage_truth > first.coverage_truth

        # Retire everything: the mission ends with an empty plan.
        _emit(harness, *(f"subarea_done:{i}" for i in all_ids), sim_time=20.0)
        _emit(harness, "route_complete:turtlebot", sim_time=20.5)
        harness.wait(
            lambda: any(s.accepted and s.n_subareas == 0 for s in harness.stats),
            what="the final, empty plan",
        )
        final = next(s for s in harness.stats if s.accepted and s.n_subareas == 0)
        assert final.coverage_truth > 0.9, final.coverage_truth
        harness.wait(lambda: "mission complete" in "".join(runner.log), what="log")
        for plan in harness.plans.values():
            assert list(plan.subarea_ids) == []
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()


def test_the_fallback_period_replans_without_any_event(ros_context):
    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    try:
        runner = _run(harness, solve_once="false", replan_period_s=2.0)
        harness.wait(lambda: _accepted(harness, 2) is not None, timeout=30.0,
                     what="a periodic plan 2")
        assert _extra(_accepted(harness, 2))["trigger"] == "'periodic'"
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()


def test_a_map_delta_replans_on_the_slam_map(ros_context):
    """map_source=slam end to end: /map is priced, solved on, and a large
    enough change to it -- once priced -- raises map_delta."""
    from nav_msgs.msg import OccupancyGrid

    from mrexp_planner.planner_node import build_grid

    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    try:
        map_pub = harness.create_publisher(OccupancyGrid, "/map", LATCHED)
        truth, walls = build_grid(harness.world, map_source="truth")
        map_pub.publish(cv.grid_msg(walls))

        # The gate also waits for every robot's own SLAM map (5.6: a
        # slam_toolbox that never activated). Hold one back for a while.
        own = {
            rid: harness.create_publisher(OccupancyGrid, f"/{rid}/map", LATCHED)
            for rid in harness.fleet.ids
        }
        first_id, *rest = harness.fleet.ids
        for rid in rest:
            own[rid].publish(cv.grid_msg(walls))
        hold_s = 8.0
        release = threading.Timer(hold_s, lambda: own[first_id].publish(cv.grid_msg(walls)))
        started = time.monotonic()
        release.start()

        runner = _run(
            harness, map_source="slam", solve_once="false", replan_period_s=0.0,
            map_delta_cells=200,
        )
        assert time.monotonic() - started >= hold_s, "solved without every robot's map"
        harness.wait(lambda: _accepted(harness, 1) is not None, what="plan 1 on /map")
        assert harness.subareas[-1].map_source == "slam"
        first = _accepted(harness, 1)

        # A small change: below the threshold, no replan.
        small = walls.copy()
        small.occupancy[100:105, 100:105] = truth.occupancy[100:105, 100:105]
        map_pub.publish(cv.grid_msg(small))
        time.sleep(2.0)
        assert _accepted(harness, 2) is None, "25 cells replanned"

        # A large one: 40 x 40 cells explored.
        big = small.copy()
        big.occupancy[60:100, 60:100] = truth.occupancy[60:100, 60:100]
        map_pub.publish(cv.grid_msg(big))
        harness.wait(lambda: _accepted(harness, 2) is not None, what="plan 2")
        second = _accepted(harness, 2)
        extra = _extra(second)
        assert extra["trigger"].startswith("'map_delta:"), extra["trigger"]
        assert second.coverage_slam > first.coverage_slam
        assert extra["pricing_revision"] != _extra(first)["pricing_revision"]
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()


def test_a_subarea_blocked_three_times_is_abandoned(ros_context):
    """5.6 (s58_navslam_2): a leg Nav2 can never complete must not be handed
    out forever. Three route_blocked on the same subarea abandon it: gone from
    later plans, and not counted as retired (explored)."""
    harness = FakeFleet()
    spun = Spun(harness)
    runner = None
    try:
        runner = _run(harness, solve_once="false", replan_period_s=0.0,
                      replan_min_interval_s=0.2, t_commit_s=0.0)
        harness.wait(lambda: _accepted(harness, 1) is not None, what="plan 1")
        robot = next(r for r, p in harness.plans.items() if p.subarea_ids)
        sid = int(harness.plans[robot].subarea_ids[0])
        harness.target[robot] = sid
        time.sleep(1.0)  # the planner sees the robot driving to `sid`

        for k in range(3):
            _emit(harness, f"route_blocked:{robot}", sim_time=10.0 + k)
            time.sleep(1.5)
        harness.wait(
            lambda: any(s.accepted and _extra(s).get("abandoned") == "1"
                        for s in harness.stats),
            what="a plan with one abandoned subarea",
        )
        last = [s for s in harness.stats if s.accepted][-1]
        assert _extra(last)["retired"] == "0"
        harness.wait(
            lambda: all(p.plan_id == last.plan_id for p in harness.plans.values()),
            what="RoutePlans at the last plan",
        )
        handed = {i for p in harness.plans.values() for i in p.subarea_ids}
        assert sid not in handed, "an abandoned subarea was handed out again"
        assert f"subarea {sid} abandoned" in "".join(runner.log)
    finally:
        if runner is not None:
            runner.stop()
        spun.stop()
