"""Two-sided exclusion in Nav2's terms: NavFn plans the TurtleBot through
world_a's 0.6 m doorway and refuses the Husky.

Runs `planner_server` on the generated parameters with world_a's ground-truth
grid as `/map`, and asks `ComputePathToPose` for a path into the chamber.

Needs a built workspace and the ros2 CLI, so it skips on the host.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time

import pytest

pytest.importorskip("rclpy", reason="needs ROS 2")
pytest.importorskip("nav2_msgs", reason="needs Nav2")

if not shutil.which("ros2"):  # pragma: no cover
    pytest.skip("needs the ros2 CLI on PATH", allow_module_level=True)

import rclpy  # noqa: E402
from geometry_msgs.msg import PoseStamped, TransformStamped  # noqa: E402
from lifecycle_msgs.msg import Transition  # noqa: E402
from lifecycle_msgs.srv import ChangeState  # noqa: E402
from nav2_msgs.action import ComputePathToPose  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import (  # noqa: E402
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from tf2_ros import StaticTransformBroadcaster  # noqa: E402

from mrexp_core.fleet import Fleet  # noqa: E402
from mrexp_core.world.world_spec import WorldSpec  # noqa: E402
from mrexp_sim import nav2_params  # noqa: E402

WORLD = "world_a"
FLEET = "hetero"

#: Just south of the doorway, in the corridor between the chamber's south wall
#: and the main passage. Both robots can stand here.
START = (2.15, 11.0)
#: Subarea 15's representative, inside the NW chamber (behind a 0.6 m opening
#: at x in [2.0, 2.6]).
CHAMBER = (2.15, 14.05)

LATCHED = QoSProfile(
    depth=1,
    history=QoSHistoryPolicy.KEEP_LAST,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)
_DOMAIN = [int(os.environ.get("MREXP_TEST_DOMAIN_ID", "160"))]


@pytest.fixture
def ros_context():
    _DOMAIN[0] += 1
    os.environ["ROS_DOMAIN_ID"] = str(_DOMAIN[0])
    rclpy.init()
    yield
    rclpy.try_shutdown()


class Fixture(Node):
    """`/map`, TF, and a client for one robot's planner."""

    def __init__(self, robot_id: str) -> None:
        super().__init__("doorway_fixture", namespace=robot_id)
        self.robot_id = robot_id
        group = ReentrantCallbackGroup()

        world = WorldSpec.load(WORLD)
        truth = world.to_grid()

        # The ground-truth grid: this is a question about geometry, not about
        # mapping, so the costmap gets the walls exactly as the world has them.
        self._map_pub = self.create_publisher(OccupancyGrid, "/map", LATCHED)
        self._map = _grid_msg(truth, self.get_clock().now().to_msg())
        self._map_pub.publish(self._map)
        self.create_timer(1.0, lambda: self._map_pub.publish(self._map),
                          callback_group=group)

        # map -> <id>/odom -> <id>/base_link, so the costmap can locate the
        # robot. The robot sits at START; the goal is the chamber.
        self._tf = StaticTransformBroadcaster(self)
        self._tf.sendTransform([
            _tf_msg("map", f"{robot_id}/odom", 0.0, 0.0),
            _tf_msg(f"{robot_id}/odom", f"{robot_id}/base_link", *START),
        ])

        self._change_state = self.create_client(
            ChangeState, "planner_server/change_state", callback_group=group
        )
        self._planner = ActionClient(
            self, ComputePathToPose, "compute_path_to_pose",
            callback_group=group,
        )

    def bring_up(self, timeout: float = 40.0) -> None:
        assert self._change_state.wait_for_service(timeout_sec=timeout), (
            "planner_server/change_state never appeared"
        )
        for transition, label in (
            (Transition.TRANSITION_CONFIGURE, "configure"),
            (Transition.TRANSITION_ACTIVATE, "activate"),
        ):
            request = ChangeState.Request()
            request.transition.id = transition
            future = self._change_state.call_async(request)
            deadline = time.time() + timeout
            while not future.done() and time.time() < deadline:
                time.sleep(0.05)
            assert future.done(), f"{label} never answered"
            assert future.result().success, f"{label} failed"

    def plan(self, goal_xy: tuple[float, float], timeout: float = 40.0):
        """`(status, error_code)` for a plan from START to `goal_xy`."""
        assert self._planner.wait_for_server(timeout_sec=timeout), (
            "compute_path_to_pose never appeared"
        )
        goal = ComputePathToPose.Goal()
        goal.use_start = True
        goal.start = _pose(*START)
        goal.goal = _pose(*goal_xy)
        goal.planner_id = "GridBased"

        send = self._planner.send_goal_async(goal)
        deadline = time.time() + timeout
        while not send.done() and time.time() < deadline:
            time.sleep(0.05)
        assert send.done(), "the planner never answered the goal"
        handle = send.result()
        assert handle.accepted, "the planner rejected the goal"

        result_future = handle.get_result_async()
        while not result_future.done() and time.time() < deadline:
            time.sleep(0.05)
        assert result_future.done(), "the planner never returned a result"
        wrapped = result_future.result()
        return wrapped.status, wrapped.result.error_code, wrapped.result.path


def _grid_msg(grid, stamp) -> OccupancyGrid:
    msg = OccupancyGrid()
    msg.header.frame_id = "map"
    msg.header.stamp = stamp
    msg.info.resolution = float(grid.resolution)
    msg.info.width = int(grid.width)
    msg.info.height = int(grid.height)
    msg.info.origin.position.x = float(grid.geom.origin_x)
    msg.info.origin.position.y = float(grid.geom.origin_y)
    msg.info.origin.orientation.w = 1.0
    msg.data = [int(v) for v in grid.to_ros_data()]
    return msg


def _tf_msg(parent: str, child: str, x: float, y: float) -> TransformStamped:
    t = TransformStamped()
    t.header.frame_id = parent
    t.child_frame_id = child
    t.transform.translation.x = float(x)
    t.transform.translation.y = float(y)
    t.transform.rotation.w = 1.0
    return t


def _pose(x: float, y: float) -> PoseStamped:
    p = PoseStamped()
    p.header.frame_id = "map"
    p.pose.position.x = float(x)
    p.pose.position.y = float(y)
    p.pose.orientation.w = 1.0
    return p


class Server:
    """`planner_server` on the generated parameters for one robot."""

    def __init__(self, robot_id: str, params_dir: str):
        self.log: list[str] = []
        self.proc = subprocess.Popen(
            [
                "ros2", "run", "nav2_planner", "planner_server",
                "--ros-args",
                "-r", f"__ns:=/{robot_id}",
                "-r", "__node:=planner_server",
                "--params-file", os.path.join(params_dir, f"nav2_{robot_id}.yaml"),
            ],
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
        except ProcessLookupError:  # pragma: no cover
            return
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            self.proc.wait(timeout=5)
        time.sleep(0.5)


@pytest.fixture
def params_dir(tmp_path):
    """The real generated parameters, not a hand-written stand-in."""
    nav2_params.write(Fleet.load(FLEET), WorldSpec.load(WORLD), tmp_path)
    return str(tmp_path)


def _attempt(robot_id: str, params_dir: str, goal_xy):
    fixture = Fixture(robot_id)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(fixture)
    threading.Thread(target=executor.spin, daemon=True).start()
    server = Server(robot_id, params_dir)
    try:
        time.sleep(2.0)
        assert server.alive(), f"planner_server died:\n{server.tail()}"
        fixture.bring_up()
        return fixture.plan(goal_xy), server.tail()
    finally:
        server.stop()
        executor.shutdown(timeout_sec=2.0)
        fixture.destroy_node()


def test_the_turtlebot_can_be_planned_through_the_doorway(ros_context, params_dir):
    """The TurtleBot gets a path into the chamber."""
    from action_msgs.msg import GoalStatus

    (status, error_code, path), log = _attempt("turtlebot", params_dir, CHAMBER)

    assert status == GoalStatus.STATUS_SUCCEEDED, (
        f"NavFn refused the chamber: error_code {error_code} "
        f"({'NO_VALID_PATH' if error_code == 308 else 'see ComputePathToPose'})"
        f"\n--- planner_server ---\n{log}"
    )
    assert error_code == ComputePathToPose.Result.NONE
    assert len(path.poses) > 2, "a path through a doorway is not two poses"

    # It must actually go through the opening rather than around: the chamber
    # has no other entrance, so any valid path crosses y = 13.0 inside
    # x in [2.0, 2.6].
    crossing = [
        p for p in path.poses
        if 12.8 <= p.pose.position.y <= 13.2
    ]
    assert crossing, "the path never crossed the chamber's south wall"
    assert all(1.9 <= p.pose.position.x <= 2.7 for p in crossing), (
        "the path crossed the wall somewhere other than the doorway"
    )


def test_the_husky_is_still_refused_the_doorway(ros_context, params_dir):
    """The Husky gets no path through the 0.6 m doorway."""
    from action_msgs.msg import GoalStatus

    (status, error_code, _path), log = _attempt("husky", params_dir, CHAMBER)

    assert status != GoalStatus.STATUS_SUCCEEDED, (
        "NavFn planned the 0.67 m Husky through a 0.6 m doorway; world_a's "
        f"two-sided exclusion is broken\n--- planner_server ---\n{log}"
    )


def test_both_robots_can_be_planned_somewhere_they_do_fit(ros_context, params_dir):
    """A control: the Husky's refusal must be about the doorway, not setup."""
    from action_msgs.msg import GoalStatus

    # Straight up the corridor, well clear of any wall, for both robots.
    open_goal = (2.15, 8.0)
    for robot_id in Fleet.load(FLEET).ids:
        (status, error_code, path), log = _attempt(robot_id, params_dir, open_goal)
        assert status == GoalStatus.STATUS_SUCCEEDED, (
            f"{robot_id} could not be planned to open floor: error_code "
            f"{error_code}; the fixture itself is broken, so the doorway "
            f"results mean nothing\n--- planner_server ---\n{log}"
        )
        assert path.poses
