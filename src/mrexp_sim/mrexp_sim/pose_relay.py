"""One ``Pose_V`` entry -> one ``PoseStamped``: the TurtleBot 4's ground truth.

The Create 3 description already loads a ``PosePublisher`` that publishes a
``gz.msgs.Pose_V`` on ``/model/<ns>/turtlebot4/pose`` (change-triggered, so
silent at rest). ``ros_gz_bridge`` can't map ``Pose_V`` to ``PoseStamped``, so
it is bridged as ``tf2_msgs/msg/TFMessage`` and this node republishes the entry
whose ``child_frame_id`` is the model itself on ``/<id>/pose_ground_truth``.
"""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from tf2_msgs.msg import TFMessage


class PoseVectorRelay(Node):
    """Republish one ``TFMessage`` entry as a ``PoseStamped``.

    Parameters
    ----------
    model_name
        The Gazebo model whose pose is the robot's, e.g. ``turtlebot/turtlebot4``.
        Matched against ``child_frame_id``; ``a/b`` and the last ``::`` segment
        are both accepted.
    world_frame
        ``frame_id`` for the output: the world's name.
    """

    def __init__(self) -> None:
        super().__init__("pose_relay")
        self.declare_parameter("model_name", "")
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("input_topic", "pose_v")
        self.declare_parameter("output_topic", "pose_ground_truth")

        self._model = self.get_parameter("model_name").value
        self._world = self.get_parameter("world_frame").value
        if not self._model:
            raise RuntimeError(
                "pose_relay: model_name is required -- without it the relay "
                "cannot tell the robot's own pose from its links'."
            )

        out = self.get_parameter("output_topic").value
        self._pub = self.create_publisher(PoseStamped, out, 10)
        # The pose vector is a sensor-like stream: best effort, keep the last.
        self._sub = self.create_subscription(
            TFMessage,
            self.get_parameter("input_topic").value,
            self._on_vector,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self._warned = False
        self._seen = 0

    def _matches(self, child: str) -> bool:
        if child == self._model:
            return True
        # Gazebo scopes nested entities with `::`; the model's own entry can
        # arrive either fully scoped or as the trailing segment.
        return child.split("::")[-1] == self._model.split("/")[-1]

    def _on_vector(self, msg: TFMessage) -> None:
        for tf in msg.transforms:
            if not self._matches(tf.child_frame_id):
                continue
            out = PoseStamped()
            out.header.stamp = tf.header.stamp
            out.header.frame_id = self._world
            out.pose.position.x = tf.transform.translation.x
            out.pose.position.y = tf.transform.translation.y
            out.pose.position.z = tf.transform.translation.z
            out.pose.orientation = tf.transform.rotation
            self._pub.publish(out)
            self._seen += 1
            return
        if not self._warned and msg.transforms:
            # Loud once, not every message: a wrong model_name is a silent
            # ground truth otherwise, and that reads as total wheel slip.
            self._warned = True
            self.get_logger().warning(
                f"pose_relay: no entry with child_frame_id {self._model!r} in a "
                f"vector of {len(msg.transforms)} transforms "
                f"(saw {[t.child_frame_id for t in msg.transforms[:5]]}...). "
                "The model name and the spawned entity disagree -- check "
                "PLATFORMS[...].model_name against `gz model --list`."
            )


def main(argv: list[str] | None = None) -> None:
    rclpy.init(args=argv)
    node = PoseVectorRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
