"""Ground-truth-pose mode: publish ``map -> <robot>/odom`` from Gazebo's truth.

Only the first link of ``map -> odom -> base_link`` is replaced, so Nav2 and
TF behave exactly as they do under SLAM.
"""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

#: Seconds between "this robot has never reported a pose" warnings.
POSE_WAIT_WARN = 15.0


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]):
    """Hamilton product, ``(x, y, z, w)`` order as ROS stores it."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_conj(q: tuple[float, float, float, float]):
    x, y, z, w = q
    return (-x, -y, -z, w)


def _rotate(q: tuple[float, float, float, float], v: tuple[float, float, float]):
    qv = (v[0], v[1], v[2], 0.0)
    x, y, z, _ = _quat_mul(_quat_mul(q, qv), _quat_conj(q))
    return (x, y, z)


class GroundTruthTf(Node):
    """``map -> <id>/odom`` for each robot, from Gazebo's model pose."""

    def __init__(self) -> None:
        super().__init__("ground_truth_tf")
        self.declare_parameter("robot_ids", [""])
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("publish_rate", 20.0)

        ids = [r for r in self.get_parameter("robot_ids").value if r]
        if not ids:
            raise SystemExit("ground_truth_tf: parameter 'robot_ids' is required")
        self.map_frame = self.get_parameter("map_frame").value
        self._ids = ids

        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self._latest: dict[str, PoseStamped] = {}
        self._warned: set[str] = set()

        # Gazebo's pose stream is best-effort and high-rate; the bridge forwards
        # it as volatile. Matching that here avoids a silent QoS mismatch, which
        # looks exactly like "the node is not running".
        qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        for robot_id in ids:
            self.create_subscription(
                PoseStamped,
                f"/{robot_id}/pose_ground_truth",
                lambda msg, rid=robot_id: self._on_pose(rid, msg),
                qos,
            )
        period = 1.0 / max(float(self.get_parameter("publish_rate").value), 1.0)
        self.create_timer(period, self._publish)
        # A robot that never published a pose has no map->odom. The TurtleBot's
        # pose publisher is change-triggered, so a robot that hasn't moved stays
        # unlocalized; warn about it.
        self._waiting_timer = self.create_timer(POSE_WAIT_WARN, self._warn_unseen)
        self.get_logger().info(
            f"ground-truth localization active for {ids} "
            f"(map frame {self.map_frame!r}); SLAM must NOT also publish map->odom"
        )

    def _on_pose(self, robot_id: str, msg: PoseStamped) -> None:
        self._latest[robot_id] = msg

    def _warn_unseen(self) -> None:
        """Name the robots whose ground truth has never arrived (repeated warning)."""
        missing = [r for r in self._ids if r not in self._latest]
        if not missing:
            # Everyone has reported at least once. The poses are latched from
            # here on, so there is nothing left for this timer to find.
            self._waiting_timer.cancel()
            return
        self.get_logger().warn(
            f"no ground-truth pose yet for {missing} -- nothing is publishing "
            f"map -> <id>/odom for them, so their TF tree is split in two. "
            "On a TurtleBot this is usually the vendor PosePublisher being "
            "change-triggered: it is silent until the robot moves. Drive it "
            "once (tools/drive-check.py) and the pose appears. If it does not, "
            "check mrexp_sim.pose_relay's log for a model-name mismatch."
        )

    def _publish(self) -> None:
        for robot_id, pose in self._latest.items():
            odom_frame = f"{robot_id}/odom"
            base_frame = f"{robot_id}/base_link"
            try:
                odom_to_base = self.buffer.lookup_transform(
                    odom_frame, base_frame, rclpy.time.Time()
                )
            except Exception as exc:  # TF not up yet, or no odom published
                if robot_id not in self._warned:
                    self._warned.add(robot_id)
                    self.get_logger().warn(
                        f"{robot_id}: waiting for {odom_frame} -> {base_frame} ({exc})"
                    )
                continue

            # map->odom = (map->base) * (odom->base)^-1
            t = odom_to_base.transform
            q_ob = (t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w)
            p_ob = (t.translation.x, t.translation.y, t.translation.z)
            q_bo = _quat_conj(q_ob)
            p_bo = tuple(-c for c in _rotate(q_bo, p_ob))

            q_mb = (
                pose.pose.orientation.x,
                pose.pose.orientation.y,
                pose.pose.orientation.z,
                pose.pose.orientation.w,
            )
            p_mb = (pose.pose.position.x, pose.pose.position.y, pose.pose.position.z)
            q_mo = _quat_mul(q_mb, q_bo)
            r_mb_p_bo = _rotate(q_mb, p_bo)
            p_mo = tuple(p_mb[i] + r_mb_p_bo[i] for i in range(3))

            msg = TransformStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.map_frame
            msg.child_frame_id = odom_frame
            msg.transform.translation.x = float(p_mo[0])
            msg.transform.translation.y = float(p_mo[1])
            msg.transform.translation.z = float(p_mo[2])
            norm = math.sqrt(sum(c * c for c in q_mo)) or 1.0
            msg.transform.rotation.x = float(q_mo[0] / norm)
            msg.transform.rotation.y = float(q_mo[1] / norm)
            msg.transform.rotation.z = float(q_mo[2] / norm)
            msg.transform.rotation.w = float(q_mo[3] / norm)
            self.broadcaster.sendTransform(msg)


def main(argv: list[str] | None = None) -> None:
    rclpy.init(args=argv)
    node = GroundTruthTf()
    try:
        rclpy.spin(node)
    # rclpy raises ExternalShutdownException on launch SIGINT; exit cleanly.
    except (KeyboardInterrupt, ExternalShutdownException):  # pragma: no cover
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
