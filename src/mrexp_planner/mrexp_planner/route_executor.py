"""One robot's route, driven through Nav2.

A thin ROS adapter over :class:`mrexp_core.execution.RouteExecution`, which
makes every decision.

* One process per robot, namespaced.
* One ``NavigateThroughPoses`` goal per leg, so failures map to a subarea.
* The goal result drives transitions; feedback is telemetry only.
* ``nav_ready`` needs the action server and ``bt_navigator`` ACTIVE;
  ``nav_status`` says which is missing.
* Never block in a callback: everything is async.
"""

from __future__ import annotations

__all__ = ["main"]

#: ``lifecycle_msgs/msg/State.PRIMARY_STATE_ACTIVE``. Inlined so the constant is
#: visible next to the check it gates.
LIFECYCLE_ACTIVE = 3


def main(argv: list[str] | None = None) -> None:
    import rclpy
    from action_msgs.msg import GoalStatus
    from geometry_msgs.msg import Point, PoseStamped
    from lifecycle_msgs.srv import GetState
    from nav2_msgs.action import NavigateThroughPoses
    from rclpy.action import ActionClient
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from std_msgs.msg import String

    from mrexp_core.execution import CommandKind, RouteExecution, Trigger, redirect_home
    from mrexp_core.fleet import Fleet, parse_capacities
    from mrexp_core.world.world_spec import WorldSpec
    from mrexp_msgs.msg import EnergyState, Event, RobotState, RoutePlan
    from mrexp_msgs.srv import ForceDrain
    from mrexp_planner import conversions as cv

    class RouteExecutor(Node):
        """``RoutePlan`` in, ``NavigateThroughPoses`` out, ``RobotState`` back."""

        def __init__(self) -> None:
            super().__init__("route_executor")

            self.declare_parameter("robot_id", "")
            self.declare_parameter("fleet", "hetero")
            self.declare_parameter("world", "world_a")
            self.declare_parameter("nav_action", "navigate_through_poses")
            self.declare_parameter("lifecycle_node", "bt_navigator")
            self.declare_parameter("goal_frame", "map")
            self.declare_parameter("behavior_tree", "")
            self.declare_parameter("state_period", 0.2)
            self.declare_parameter("tick_period", 0.2)
            self.declare_parameter("readiness_period", 1.0)
            # Must stay below bt_navigator's action_server_result_timeout (900 s,
            # simulated), so our own timeout fires first and logs a reason
            # instead of the server silently dropping the goal handle.
            self.declare_parameter("leg_timeout_s", 600.0)
            self.declare_parameter("leg_retries", 1)
            # No-progress watchdog, see RouteExecution.stall_window_s.
            self.declare_parameter("stall_window_s", 90.0)
            self.declare_parameter("stall_radius_m", 0.5)
            self.declare_parameter("charge_time_s", 30.0)
            self.declare_parameter("charge_policy", "on_reserve")
            self.declare_parameter("dock_radius_m", 1.0)
            self.declare_parameter("homeward_detour_factor", 1.3)
            self.declare_parameter("skip_blocked_legs", False)
            self.declare_parameter("require_nav_ready", True)
            self.declare_parameter("battery_wh", "")  # see Fleet.with_capacities
            self.declare_parameter("dock_at_spawn", False)  # own dock per robot

            robot_id = str(self.get_parameter("robot_id").value)
            if not robot_id:
                raise SystemExit("route_executor: parameter 'robot_id' is required")
            self.robot_id = robot_id

            fleet = Fleet.load(str(self.get_parameter("fleet").value)).with_capacities(
                parse_capacities(str(self.get_parameter("battery_wh").value))
            )
            if robot_id not in fleet.ids:
                raise SystemExit(
                    f"route_executor: robot_id {robot_id!r} is not in fleet "
                    f"{fleet.name!r}: {', '.join(fleet.ids)}"
                )
            self.spec = fleet.spec(robot_id)
            self.goal_frame = str(self.get_parameter("goal_frame").value)
            self.behavior_tree = str(self.get_parameter("behavior_tree").value)
            self.leg_timeout_s = float(self.get_parameter("leg_timeout_s").value)
            self.require_nav_ready = bool(
                self.get_parameter("require_nav_ready").value
            )

            world = WorldSpec.load(str(self.get_parameter("world").value))
            self.base_pose = tuple(world.base)
            # Dock (and charge) at this robot's own spawn pose instead of the shared
            # base.
            self.dock_at_spawn = bool(self.get_parameter("dock_at_spawn").value)
            if self.dock_at_spawn:
                if self.spec.name not in world.spawns:
                    raise SystemExit(
                        f"route_executor: dock_at_spawn but world has no spawn "
                        f"for {self.spec.name!r}"
                    )
                self.base_pose = tuple(world.spawns[self.spec.name])

            self.exe = RouteExecution(
                robot_id,
                capacity_wh=self.spec.energy_capacity,
                reserve_wh=self.spec.reserve,
                # Travel cost incl. idle draw while driving.
                energy_per_m=self.spec.travel_energy_per_m,
                charge_time_s=float(self.get_parameter("charge_time_s").value),
                charge_policy=str(self.get_parameter("charge_policy").value),
                dock_radius_m=float(self.get_parameter("dock_radius_m").value),
                homeward_detour_factor=float(
                    self.get_parameter("homeward_detour_factor").value
                ),
                leg_retries=int(self.get_parameter("leg_retries").value),
                skip_blocked_legs=bool(
                    self.get_parameter("skip_blocked_legs").value
                ),
                stall_window_s=float(self.get_parameter("stall_window_s").value),
                stall_radius_m=float(self.get_parameter("stall_radius_m").value),
            )

            self.pose: tuple[float, float, float] | None = None
            self.pose_valid = False
            self.energy: EnergyState | None = None
            self.plan: RoutePlan | None = None
            self.nav_ready = False
            self.nav_status = "starting"
            self.nav_recoveries = 0
            self._seq = 0
            self._goal_seq = 0
            self._goal_handle = None
            self._goal_sent_at: float | None = None
            self._lifecycle_pending = False

            # The ground-truth pose is BEST_EFFORT and VOLATILE; a RELIABLE
            # subscriber would receive nothing.
            sensor_qos = QoSProfile(
                depth=1,
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            # The plan is latched, so an executor that starts late -- or is
            # restarted mid-run -- still receives the plan in force.
            latched = QoSProfile(
                depth=1,
                history=QoSHistoryPolicy.KEEP_LAST,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            )

            self.create_subscription(
                PoseStamped, "pose_ground_truth", self._on_pose, sensor_qos
            )
            self.create_subscription(EnergyState, "energy", self._on_energy, 10)
            self.create_subscription(RoutePlan, "route_plan", self._on_plan, latched)

            self._state_pub = self.create_publisher(RobotState, "robot_state", 10)
            self._event_pub = self.create_publisher(Event, "/mrexp/events", 50)
            self._note_pub = self.create_publisher(String, "executor_note", 10)

            self._nav = ActionClient(
                self, NavigateThroughPoses, str(self.get_parameter("nav_action").value)
            )
            self._lifecycle = self.create_client(
                GetState,
                f"{str(self.get_parameter('lifecycle_node').value)}/get_state",
            )
            self._drain = self.create_client(ForceDrain, "force_drain")
            self._docked = False

            self.create_timer(
                float(self.get_parameter("readiness_period").value), self._probe_ready
            )
            self.create_timer(float(self.get_parameter("tick_period").value), self._tick)
            self.create_timer(
                float(self.get_parameter("state_period").value), self._publish_state
            )

            self.get_logger().info(
                f"route_executor {robot_id}: base {self.base_pose}, "
                f"reserve {self.spec.reserve:.1f} Wh, "
                f"charge_policy {self.exe.charge_policy}"
            )

        def _now(self) -> float:
            return self.get_clock().now().nanoseconds / 1e9

        def _note(self, text: str) -> None:
            if not text:
                return
            self.get_logger().info(text)
            self._note_pub.publish(String(data=text))

        def _raise(self, token: str) -> None:
            msg = cv.event_msg(
                token, robot_id=self.robot_id, sim_time_s=self._now(), seq=self._seq
            )
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.goal_frame
            self._seq += 1
            self._event_pub.publish(msg)
            self.get_logger().info(f"event: {token}")

        def _probe_ready(self) -> None:
            """Server present *and* ``bt_navigator`` ACTIVE. Never blocks."""
            if not self._nav.server_is_ready():
                self._set_ready(False, "waiting for the navigate action server")
                return
            if not self._lifecycle.service_is_ready():
                self._set_ready(False, "waiting for bt_navigator/get_state")
                return
            if self._lifecycle_pending:
                return

            self._lifecycle_pending = True
            future = self._lifecycle.call_async(GetState.Request())
            future.add_done_callback(self._on_lifecycle)

        def _on_lifecycle(self, future) -> None:
            self._lifecycle_pending = False
            try:
                state = future.result().current_state
            except Exception as exc:  # pragma: no cover - transport failure
                self._set_ready(False, f"bt_navigator/get_state failed: {exc}")
                return
            if state.id == LIFECYCLE_ACTIVE:
                self._set_ready(True, "ready")
            else:
                self._set_ready(False, f"bt_navigator state: {state.label}")

        def _set_ready(self, ready: bool, status: str) -> None:
            if ready != self.nav_ready or status != self.nav_status:
                # Two call sites on purpose: rclpy refuses to change a call site's
                # severity.
                if ready:
                    self.get_logger().info(f"nav_ready: {status}")
                else:
                    self.get_logger().warning(f"not nav_ready: {status}")
            self.nav_ready = ready
            self.nav_status = status

        def _on_pose(self, msg: PoseStamped) -> None:
            self.pose = cv.pose_tuple(msg.pose)
            # Latches true on the first sample and never goes back: the TB4's
            # publisher is change-triggered, so silence at rest is normal and
            # must not read as a lost pose.
            self.pose_valid = True

        def _on_energy(self, msg: EnergyState) -> None:
            self.energy = msg

        def _on_plan(self, msg: RoutePlan) -> None:
            if msg.robot_id and msg.robot_id != self.robot_id:
                return
            if self.plan is not None and msg.plan_id <= self.plan.plan_id:
                self._note(f"ignoring plan {msg.plan_id}: not newer")
                return
            if not msg.valid:
                self._note(f"refusing plan {msg.plan_id}: planner marked it invalid")
                return

            self.plan = msg
            legs = cv.planned_legs(msg)
            if self.dock_at_spawn:
                legs = list(redirect_home(legs, self.base_pose))
            self._note(
                f"plan {msg.plan_id}: {len(msg.subarea_ids)} subareas, "
                f"{len(msg.poses)} poses, {msg.route_distance_m:.1f} m predicted"
            )
            self._apply(self.exe.accept_plan(legs, msg.plan_id, now=self._now()))

        def _tick(self) -> None:
            if self.pose is None or self.energy is None:
                return

            self._apply(
                self.exe.tick(
                    now=self._now(),
                    pose=self.pose,
                    remaining_wh=self.energy.remaining_wh,
                    base=self.base_pose,
                )
            )
            self._sync_dock()

            # Our own leg timeout, below the server's result timeout so the log
            # says which leg and why rather than the goal silently expiring.
            if (
                self._goal_handle is not None
                and self._goal_sent_at is not None
                and self._now() - self._goal_sent_at > self.leg_timeout_s
            ):
                self._note(
                    f"leg {self.exe.leg_index} exceeded leg_timeout_s "
                    f"{self.leg_timeout_s:.0f} s"
                )
                self._cancel()
                self._apply(
                    self.exe.on_leg_result(
                        Trigger.LEG_TIMEOUT, now=self._now(), detail="leg_timeout_s"
                    )
                )

        def _apply(self, step) -> None:
            if step.events:
                # Publish state before events, so a replan sees the new mode.
                self._publish_state()
            for token in step.events:
                self._raise(token)
            self._note(step.note)

            kind = step.command.kind
            if kind is CommandKind.NAVIGATE:
                self._send(step.command)
            elif kind is CommandKind.CANCEL:
                self._cancel()
            elif kind is CommandKind.CHARGE:
                self._cancel()
                self._request_recharge()

        def _send(self, command) -> None:
            if self.require_nav_ready and not self.nav_ready:
                self._note(f"holding leg {command.leg_index}: {self.nav_status}")
                return
            if not command.poses:
                self._note(f"leg {command.leg_index} has no poses; completing it")
                self._apply(
                    self.exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=self._now())
                )
                return

            # Cancel the goal in flight first, then send; the stale result is dropped
            # by the goal-sequence check.
            if self._goal_handle is not None:
                self._cancel()

            goal = NavigateThroughPoses.Goal()
            if self.behavior_tree:
                goal.behavior_tree = self.behavior_tree
            stamp = self.get_clock().now().to_msg()
            poses = []
            for x, y, yaw in command.poses:
                ps = PoseStamped()
                ps.header.stamp = stamp
                ps.header.frame_id = self.goal_frame
                ps.pose = cv.pose_msg((x, y, yaw))
                poses.append(ps)
            goal.poses = poses

            self._goal_seq += 1
            seq = self._goal_seq
            self._goal_sent_at = self._now()
            future = self._nav.send_goal_async(
                goal, feedback_callback=self._on_feedback
            )
            future.add_done_callback(lambda f, s=seq: self._on_goal_response(f, s))
            self._note(
                f"goal {seq}: leg {command.leg_index} -> "
                f"{'base' if command.subarea_id is None else command.subarea_id}, "
                f"{len(poses)} poses"
            )

        def _on_goal_response(self, future, seq: int) -> None:
            if seq != self._goal_seq:
                return  # superseded before the server answered
            try:
                handle = future.result()
            except Exception as exc:  # pragma: no cover - transport failure
                self._apply(
                    self.exe.on_leg_result(
                        Trigger.LEG_REJECTED, now=self._now(), detail=str(exc)
                    )
                )
                return

            if not handle.accepted:
                # The usual cause is bt_navigator not yet ACTIVE, which the
                # readiness probe exists to prevent.
                self._apply(
                    self.exe.on_leg_result(
                        Trigger.LEG_REJECTED,
                        now=self._now(),
                        detail=f"server rejected the goal ({self.nav_status})",
                    )
                )
                return

            self._goal_handle = handle
            handle.get_result_async().add_done_callback(
                lambda f, s=seq: self._on_result(f, s)
            )

        def _on_feedback(self, feedback) -> None:
            """Telemetry only. See the module docstring."""
            fb = feedback.feedback
            self.exe.on_feedback(fb.number_of_poses_remaining)
            self.nav_recoveries = max(
                self.nav_recoveries, int(fb.number_of_recoveries)
            )

        def _on_result(self, future, seq: int) -> None:
            if seq != self._goal_seq:
                return
            self._goal_handle = None
            self._goal_sent_at = None

            try:
                result = future.result()
            except Exception as exc:  # pragma: no cover - transport failure
                self._apply(
                    self.exe.on_leg_result(
                        Trigger.LEG_ABORTED, now=self._now(), detail=str(exc)
                    )
                )
                return

            status = result.status
            detail = getattr(result.result, "error_msg", "") or (
                f"error_code {getattr(result.result, 'error_code', 0)}"
            )
            trigger = {
                GoalStatus.STATUS_SUCCEEDED: Trigger.LEG_SUCCEEDED,
                GoalStatus.STATUS_CANCELED: Trigger.LEG_CANCELED,
                GoalStatus.STATUS_ABORTED: Trigger.LEG_ABORTED,
            }.get(status, Trigger.LEG_ABORTED)

            self._apply(
                self.exe.on_leg_result(trigger, now=self._now(), detail=detail)
            )

        def _cancel(self) -> None:
            handle, self._goal_handle = self._goal_handle, None
            self._goal_sent_at = None
            if handle is not None:
                handle.cancel_goal_async()

        def _sync_dock(self) -> None:
            """Tell energy_node when the robot sits on / leaves its charger."""
            want = self.exe.on_charger(self.pose, self.base_pose)
            if want == self._docked or not self._drain.service_is_ready():
                return
            request = ForceDrain.Request()
            request.remaining_wh = -1.0
            request.fraction = -1.0
            request.recharge = False
            request.dock = 1 if want else 2
            self._drain.call_async(request)
            self._docked = want
            self._note("on charger" if want else "left charger")

        def _request_recharge(self) -> None:
            if not self._drain.service_is_ready():
                self._note("force_drain unavailable: charging on the model clock only")
                return
            request = ForceDrain.Request()
            request.remaining_wh = -1.0
            request.fraction = -1.0
            request.recharge = True
            self._drain.call_async(request)

        def _publish_state(self) -> None:
            exe = self.exe
            msg = RobotState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.goal_frame
            msg.robot_id = self.robot_id
            msg.spec_name = self.spec.name

            if self.pose is not None:
                msg.pose = cv.pose_msg(self.pose)
            msg.pose_valid = self.pose_valid

            if self.energy is not None:
                msg.energy_remaining_wh = self.energy.remaining_wh
                msg.energy_used_wh = self.energy.used_wh
                msg.distance_m = self.energy.distance_m
                msg.energy_valid = True
            msg.energy_capacity_wh = self.spec.energy_capacity
            msg.reserve_wh = self.spec.reserve

            msg.mode = exe.mode.value
            msg.waypoints_remaining = exe.waypoints_remaining
            msg.stops_remaining = exe.stops_remaining
            msg.current_subarea_id = exe.current_subarea_id
            msg.recharge_trips = exe.recharge_trips
            msg.idle_time_s = exe.idle_time
            msg.plan_id = exe.plan_id
            msg.nav_ready = self.nav_ready
            msg.nav_status = self.nav_status
            msg.nav_aborts = exe.nav_aborts
            msg.nav_recoveries = self.nav_recoveries
            msg.event_seq = self._seq

            leg = exe.current_leg
            if leg is not None and leg.poses:
                msg.has_goal = True
                msg.current_goal = Point(
                    x=float(leg.poses[-1][0]), y=float(leg.poses[-1][1]), z=0.0
                )
            self._state_pub.publish(msg)

    rclpy.init(args=argv)
    node = RouteExecutor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # pragma: no cover
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
