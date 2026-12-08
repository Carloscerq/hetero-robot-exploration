"""The executor reaches a Nav2 goal, against a stub Nav2.

* ``nav_ready`` stays false while ``bt_navigator`` is not ACTIVE.
* One ``NavigateThroughPoses`` goal per leg, with the plan's own poses.
* The forced-drain path runs with the real ``energy_node``.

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
from action_msgs.msg import GoalStatus  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from lifecycle_msgs.msg import State  # noqa: E402
from lifecycle_msgs.srv import GetState  # noqa: E402
from nav2_msgs.action import NavigateThroughPoses  # noqa: E402
from rclpy.action import ActionServer, CancelResponse, GoalResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import (  # noqa: E402
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)

from mrexp_msgs.msg import EnergyState, Event, RobotState, RoutePlan  # noqa: E402
from mrexp_msgs.srv import ForceDrain  # noqa: E402
from mrexp_planner import conversions as cv  # noqa: E402

NS = "husky"
TIMEOUT = 40.0

LATCHED = QoSProfile(
    depth=1,
    history=QoSHistoryPolicy.KEEP_LAST,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)
#: The ground-truth publisher's QoS. A RELIABLE subscriber receives nothing.
SENSOR = QoSProfile(
    depth=1,
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
)

LEGS = [
    [(2.0, 1.5), (3.0, 1.5)],
    [(3.0, 1.5), (6.0, 2.5)],
    [(6.0, 2.5), (1.5, 1.5)],
]
SUBAREA_IDS = [3, 7]


class Harness(Node):
    """Stub Nav2 plus the topics the executor consumes, and a recorder."""

    def __init__(self, *, goal_seconds: float = 0.15, publish_energy: bool = True):
        super().__init__("smoke_harness", namespace=NS)
        group = ReentrantCallbackGroup()
        self.active = False
        self.goal_seconds = goal_seconds
        self.publish_energy = publish_energy
        self.goals: list[list[tuple[float, float]]] = []
        self.modes: list[str] = []
        self.events: list[str] = []
        self.nav_status: list[str] = []
        self.states: list[RobotState] = []
        self.at = (2.0, 1.5)
        self.teleport = True

        # Keep a reference, or the ActionServer is garbage-collected.
        self._server = ActionServer(
            self,
            NavigateThroughPoses,
            "navigate_through_poses",
            execute_callback=self._execute,
            goal_callback=lambda _g: GoalResponse.ACCEPT,
            cancel_callback=lambda _g: CancelResponse.ACCEPT,
            callback_group=group,
        )
        self.create_service(
            GetState, "bt_navigator/get_state", self._get_state, callback_group=group
        )

        self._pose_pub = self.create_publisher(PoseStamped, "pose_ground_truth", SENSOR)
        self._energy_pub = self.create_publisher(EnergyState, "energy", 10)
        self._plan_pub = self.create_publisher(RoutePlan, "route_plan", LATCHED)

        self.create_subscription(
            RobotState, "robot_state", self._on_state, 10, callback_group=group
        )
        self.create_subscription(
            Event, "/mrexp/events", self._on_event, 50, callback_group=group
        )
        self.create_timer(0.05, self._publish, callback_group=group)

    def _get_state(self, _request, response):
        response.current_state = State()
        response.current_state.id = (
            State.PRIMARY_STATE_ACTIVE if self.active else State.PRIMARY_STATE_INACTIVE
        )
        response.current_state.label = "active" if self.active else "inactive"
        return response

    def _execute(self, handle):
        poses = [(p.pose.position.x, p.pose.position.y) for p in handle.request.poses]
        self.goals.append(poses)

        feedback = NavigateThroughPoses.Feedback()
        feedback.number_of_poses_remaining = len(poses)
        deadline = time.time() + self.goal_seconds
        while time.time() < deadline:
            if handle.is_cancel_requested:
                handle.canceled()
                return NavigateThroughPoses.Result()
            handle.publish_feedback(feedback)
            time.sleep(0.05)

        if self.teleport:
            self.at = poses[-1]
        feedback.number_of_poses_remaining = 0
        handle.publish_feedback(feedback)
        handle.succeed()
        return NavigateThroughPoses.Result()

    def _on_state(self, msg: RobotState) -> None:
        self.states.append(msg)
        if not self.modes or self.modes[-1] != msg.mode:
            self.modes.append(msg.mode)
        if not self.nav_status or self.nav_status[-1] != msg.nav_status:
            self.nav_status.append(msg.nav_status)

    def _on_event(self, msg: Event) -> None:
        self.events.append(msg.event)

    def _publish(self) -> None:
        stamp = self.get_clock().now().to_msg()
        ps = PoseStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = "map"
        ps.pose = cv.pose_msg((self.at[0], self.at[1], 0.0))
        self._pose_pub.publish(ps)

        if not self.publish_energy:
            return
        energy = EnergyState()
        energy.header.stamp = stamp
        energy.robot_id = NS
        energy.remaining_wh = 480.0
        energy.capacity_wh = 480.0
        energy.reserve_wh = 48.0
        self._energy_pub.publish(energy)

    def send_plan(self, plan_id: int = 1) -> None:
        msg = RoutePlan()
        msg.header.frame_id = "map"
        msg.plan_id = plan_id
        msg.robot_id = NS
        msg.subarea_ids = SUBAREA_IDS

        poses, pose_sid, leg_start = [], [], []
        for n, leg in enumerate(LEGS):
            leg_start.append(len(poses))
            for x, y in leg:
                ps = PoseStamped()
                ps.header.frame_id = "map"
                ps.pose = cv.pose_msg((x, y, 0.0))
                poses.append(ps)
                pose_sid.append(SUBAREA_IDS[n] if n < len(SUBAREA_IDS) else -1)
        msg.poses = poses
        msg.pose_subarea_id = pose_sid
        msg.leg_start = leg_start
        msg.leg_distance_m = [1.0, 3.2, 5.1]
        msg.route_distance_m = 9.3
        msg.reserve_wh = 48.0
        msg.budget_wh = 400.0
        msg.base_pose = cv.pose_msg((1.5, 1.5, 0.0))
        msg.valid = True
        self._plan_pub.publish(msg)

    def wait(self, predicate, timeout: float = TIMEOUT, what: str = "") -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError(
            f"timed out waiting for {what or 'condition'}; "
            f"modes={self.modes} events={self.events} status={self.nav_status}"
        )


class Runner:
    """A node as its real console_script, with its log captured."""

    def __init__(self, executable: str, params: dict[str, object]):
        argv = ["ros2", "run", "mrexp_planner", executable, "--ros-args",
                "-r", f"__ns:=/{NS}"]
        for key, value in params.items():
            argv += ["-p", f"{key}:={value}"]
        self.log: list[str] = []
        # Own session, so stop() can signal the node behind the `ros2 run` wrapper.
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

    def tail(self, n: int = 30) -> str:
        return "".join(self.log[-n:])

    def stop(self) -> None:
        import signal

        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
        except ProcessLookupError:  # pragma: no cover - already gone
            return
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            self.proc.wait(timeout=5)
        # Let DDS notice the node is gone before the next test's harness
        # starts discovering, or a stale publisher is still matched.
        time.sleep(0.5)


#: Each test gets its own ROS domain, so old action servers aren't discovered.
_DOMAIN = [int(os.environ.get("MREXP_TEST_DOMAIN_ID", "92"))]


@pytest.fixture
def ros_context():
    _DOMAIN[0] += 1
    os.environ["ROS_DOMAIN_ID"] = str(_DOMAIN[0])
    rclpy.init()
    yield
    rclpy.try_shutdown()


class Spun:
    """A node spinning on its own executor, torn down in order."""

    def __init__(self, node: Node):
        self.node = node
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.executor.shutdown(timeout_sec=2.0)
        self.node.destroy_node()


def _spin(node: Node) -> Spun:
    return Spun(node)


EXEC_PARAMS = {
    "robot_id": NS,
    "fleet": "hetero",
    "world": "world_a",
    "state_period": 0.05,
    "tick_period": 0.05,
    "readiness_period": 0.2,
    "use_sim_time": "false",
}


def test_the_executor_holds_until_bt_navigator_is_active(ros_context):
    """A wait_for_server-only gate would pass here. That is the point."""
    harness = Harness()
    spun = _spin(harness)
    runner = Runner("route_executor", {**EXEC_PARAMS, "charge_policy": "never"})
    try:
        harness.wait(lambda: len(harness.states) > 5, what="the first RobotState")
        assert runner.alive(), f"executor died:\n{runner.tail()}"

        # The server is up from construction; only the lifecycle check holds it.
        assert "ready" not in harness.nav_status, (
            f"nav_ready went true while inactive: {harness.nav_status}"
        )
        assert any("bt_navigator state" in s for s in harness.nav_status), (
            f"the status never named the lifecycle state: {harness.nav_status}"
        )
        assert all(not s.nav_ready for s in harness.states)

        # A plan arriving before Nav2 is ready must be held, not dropped.
        harness.send_plan()
        time.sleep(1.0)
        assert harness.goals == [], "a goal was sent before bt_navigator was active"

        harness.active = True
        harness.wait(lambda: "ready" in harness.nav_status, what="nav_ready")
    finally:
        runner.stop()
        spun.stop()


def test_the_executor_sends_one_goal_per_leg_and_returns_to_base(ros_context):
    harness = Harness()
    harness.active = True
    spun = _spin(harness)
    runner = Runner("route_executor", {**EXEC_PARAMS, "charge_policy": "never"})
    try:
        harness.wait(lambda: "ready" in harness.nav_status, what="nav_ready")
        harness.send_plan()
        harness.wait(
            lambda: len(harness.goals) >= 3 and harness.modes[-1] == "idle",
            what="three legs and a return to idle",
        )
        assert runner.alive(), f"executor died:\n{runner.tail()}"

        # One goal per leg, carrying the plan's own poses: this is what proves
        # the per-leg decision and the leg_start slicing, against the bytes.
        assert len(harness.goals) == 3, harness.goals
        for got, want in zip(harness.goals, LEGS):
            assert [(round(x, 3), round(y, 3)) for x, y in got] == want

        assert harness.modes == ["idle", "route_active", "returning", "idle"]
        assert harness.events == [
            f"subarea_done:{SUBAREA_IDS[0]}",
            f"subarea_done:{SUBAREA_IDS[1]}",
            f"route_complete:{NS}",
            f"docked:{NS}",
        ]
        last = harness.states[-1]
        assert last.plan_id == 1
        assert last.stops_remaining == 0
        assert last.recharge_trips == 0
    finally:
        runner.stop()
        spun.stop()


def test_feedback_never_moves_the_state_machine(ros_context):
    """The BT prunes passed goals by proximity, so feedback is telemetry only."""
    harness = Harness(goal_seconds=1.2)
    harness.active = True
    spun = _spin(harness)
    runner = Runner("route_executor", {**EXEC_PARAMS, "charge_policy": "never"})
    try:
        harness.wait(lambda: "ready" in harness.nav_status, what="nav_ready")
        harness.send_plan()
        # While leg 0 is in flight the stub reports poses_remaining = 2, then 0
        # at the end. The mode must not advance on the count alone.
        harness.wait(lambda: len(harness.goals) >= 1, what="the first goal")
        time.sleep(0.6)
        mid = [s for s in harness.states if s.plan_id == 1][-1]
        assert mid.mode == "route_active"
        assert mid.current_subarea_id == SUBAREA_IDS[0]
        assert f"subarea_done:{SUBAREA_IDS[0]}" not in harness.events, (
            "subarea_done fired from feedback rather than from the goal result"
        )
    finally:
        runner.stop()
        spun.stop()


def test_a_forced_drain_drives_returning_charging_available(ros_context):
    """A forced drain, with the real energy_node doing the integration."""
    harness = Harness(goal_seconds=3.0, publish_energy=False)
    harness.active = True
    harness.teleport = False  # stay put, so the drain happens mid-route
    spun = _spin(harness)

    energy = Runner(
        "energy_node",
        {
            "robot_id": NS,
            "fleet": "hetero",
            "publish_period": 0.1,
            "tick_period": 0.05,
            # Fill fast, so "full or t_charge" exits on full within the test.
            "charge_rate_wh_s": 2000.0,
            "use_sim_time": "false",
        },
    )
    runner = Runner(
        "route_executor",
        {**EXEC_PARAMS, "charge_policy": "on_reserve", "charge_time_s": 3.0},
    )
    drain = None
    try:
        harness.wait(lambda: "ready" in harness.nav_status, what="nav_ready")
        harness.wait(
            lambda: any(s.energy_valid for s in harness.states),
            what="EnergyState from energy_node",
        )
        harness.send_plan()
        harness.wait(lambda: len(harness.goals) >= 1, what="the first goal")

        # Mid-route, drop below the reserve. 40 Wh against a 48 Wh reserve.
        drain = harness.create_client(ForceDrain, "force_drain")
        assert drain.wait_for_service(timeout_sec=10.0), "force_drain never appeared"
        request = ForceDrain.Request()
        request.remaining_wh = 40.0
        request.fraction = -1.0
        request.recharge = False
        future = drain.call_async(request)
        harness.wait(lambda: future.done(), timeout=10.0, what="the drain response")
        assert future.result().ok, future.result().message

        # Let it drive home: the executor cancels the leg and goals to base.
        harness.wait(
            lambda: harness.modes[-1] == "returning", what="the turn for home"
        )
        harness.at = (1.5, 1.5)  # arrive
        harness.wait(
            lambda: "idle" in harness.modes[2:],
            what="charging to finish and the robot to become available",
        )

        assert runner.alive(), f"executor died:\n{runner.tail()}"
        assert energy.alive(), f"energy_node died:\n{energy.tail()}"

        # The expected mode sequence, with "available" as IDLE.
        assert harness.modes[:4] == ["idle", "route_active", "returning", "charging"], (
            harness.modes
        )
        assert harness.modes[4] == "idle", harness.modes
        assert f"reserve_hit:{NS}" in harness.events
        assert f"docked:{NS}" in harness.events
        assert f"charged:{NS}" in harness.events
        # No subarea was completed, so no subarea_done and no route_complete.
        assert not any(e.startswith("subarea_done") for e in harness.events)

        final = harness.states[-1]
        assert final.recharge_trips == 1, harness.events
        assert final.mode == "idle"
        assert final.energy_remaining_wh > final.reserve_wh
    finally:
        if drain is not None:
            harness.destroy_client(drain)
        runner.stop()
        energy.stop()
        spun.stop()
