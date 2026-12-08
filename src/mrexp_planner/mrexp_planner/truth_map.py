"""Publish the world's true occupancy grid as Nav2's static map.

The merged SLAM map is only as big as the explored area, has thickened walls
and contains the other robots, so Nav2 can use this instead (``nav_map``).
Unlike the planner's truth grid, the free space is not blanked.

Latched (RELIABLE, TRANSIENT_LOCAL, depth 1) and republished every
``publish_period`` seconds.
"""

from __future__ import annotations

__all__ = ["main", "shifted_truth"]

SUPERSAMPLE = 10


def shifted_truth(spec, shift: float):
    """The truth grid with its cells moved by ``shift`` metres in x and y.

    A half-cell shift centres doorway jambs in cells, giving NavFn a path down
    the middle. A cell is OCCUPIED if any part overlaps a wall (supersampled).
    The grid grows one cell in x and y.
    """
    import dataclasses

    import numpy as np

    from mrexp_core.world.grid import FREE, OCCUPIED, Grid, GridGeometry

    res = spec.resolution
    fine = dataclasses.replace(spec, resolution=res / SUPERSAMPLE).to_grid()
    k = int(round(shift / res * SUPERSAMPLE)) % SUPERSAMPLE
    if k == 0:
        return spec.to_grid()
    occ = fine.occupancy == OCCUPIED
    fh, fw = occ.shape
    # Coarse cell i covers fine columns [i*S - (S-k), (i+1)*S - (S-k)), i.e.
    # origin = -(S-k) fine cells; pad so every coarse cell is complete.
    pad = SUPERSAMPLE - k
    w = (fw + pad) // SUPERSAMPLE + 1
    h = (fh + pad) // SUPERSAMPLE + 1
    big = np.ones((h * SUPERSAMPLE, w * SUPERSAMPLE), dtype=bool)  # outside = wall
    big[pad:pad + fh, pad:pad + fw] = occ
    coarse = big.reshape(h, SUPERSAMPLE, w, SUPERSAMPLE).any(axis=(1, 3))
    origin = -pad * res / SUPERSAMPLE
    grid = Grid.unknown(GridGeometry(width=w, height=h, resolution=res,
                                     origin_x=origin, origin_y=origin))
    grid.occupancy[:] = np.where(coarse, OCCUPIED, FREE)
    return grid


def main(argv=None) -> None:
    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )

    from mrexp_core.world.grid import OCCUPIED, UNKNOWN
    from mrexp_core.world.world_spec import WorldSpec
    from mrexp_planner import conversions

    class TruthMap(Node):
        def __init__(self) -> None:
            super().__init__("truth_map")
            self.declare_parameter("world", "world_a")
            self.declare_parameter("topic", "/map_truth")
            self.declare_parameter("frame_id", "map")
            self.declare_parameter("publish_period", 5.0)
            self.declare_parameter("cell_shift", 0.0)

            world = str(self.get_parameter("world").value)
            topic = str(self.get_parameter("topic").value)
            frame = str(self.get_parameter("frame_id").value)
            period = float(self.get_parameter("publish_period").value)

            shift = float(self.get_parameter("cell_shift").value)
            spec = WorldSpec.load(world)
            grid = shifted_truth(spec, shift) if shift else spec.to_grid()
            self._msg = conversions.grid_msg(grid, frame_id=frame)

            latched = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
            )
            self._pub = self.create_publisher(OccupancyGrid, topic, latched)
            self._publish()
            if period > 0.0:
                self.create_timer(period, self._publish)

            # Both numbers, because "fully known" is the whole claim this node
            # makes and an unknown cell in it would silently reintroduce the
            # NO_INFORMATION border that `track_unknown_space` exists to avoid.
            unknown = int((grid.occupancy == UNKNOWN).sum())
            walls = int((grid.occupancy == OCCUPIED).sum())
            self.get_logger().info(
                f"truth_map: {world} as {grid.width}x{grid.height} cells at "
                f"{grid.resolution} m on {topic} (frame {frame!r}, origin "
                f"{grid.geom.origin_x:+.3f}), "
                f"{walls} occupied, {unknown} unknown (expected 0), "
                f"republished every {period} s"
            )
            if unknown:
                self.get_logger().warning(
                    f"truth_map: {unknown} cells are UNKNOWN in a grid that is "
                    "meant to be the ground truth -- the costmap will carry a "
                    "NO_INFORMATION region Nav2 may refuse to plan through"
                )

        def _publish(self) -> None:
            self._msg.header.stamp = self.get_clock().now().to_msg()
            self._pub.publish(self._msg)

    rclpy.init(args=argv)
    node = TruthMap()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:  # pragma: no cover - Ctrl-C / SIGINT
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
