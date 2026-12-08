"""Merge the fleet's per-robot SLAM maps into one ``/map``.

A kinematic merge: each robot has its own ``<id>/map`` frame, the launch
publishes the static ``map -> <id>/map`` from its spawn pose, and this node
warps each grid through that transform (rotation included) before compositing.

* Merge rule: known beats unknown, occupied beats free.
* Carving (``carve_radii``): occupied cells inside a robot's inscribed radius
  at any pose it has been at are published free. Unknown stays unknown.
  Requires a fixed ``extent``.
* With an :class:`Extent` every published map has the world's origin, size and
  cells; without one the output is the union of the maps plus a pad.

    ros2 run mrexp_sim map_merge --ros-args -p robot_ids:="[husky,turtlebot]"         -p extent:="[0.0, 0.0, 200.0, 200.0, 0.1]"
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mrexp_core.world.swept import stamp_segment

UNKNOWN = -1
"""``nav_msgs/OccupancyGrid`` unknown. Occupancy is 0-100; -1 is "no data"."""


#: Tolerance, in cells, for snapping a transformed corner onto the lattice
#: (``cos(pi/2)`` is not exactly 0).
_CELL_EPS = 1e-9

#: "Same resolution", allowing for ``MapMetaData.resolution`` being a float32.
_RES_REL_TOL = 1e-6


def _floor_cell(value: float, res: float) -> int:
    return int(math.floor(value / res + _CELL_EPS))


def _ceil_cell(value: float, res: float) -> int:
    return int(math.ceil(value / res - _CELL_EPS))


@dataclass(frozen=True)
class Extent:
    """A fixed output lattice: the world's ``GridGeometry``. ``origin_*`` is cell
    ``(0, 0)``'s lower-left corner.
    """

    origin_x: float
    origin_y: float
    width: int
    height: int
    resolution: float

    @classmethod
    def from_param(cls, values) -> "Extent | None":
        """``[origin_x, origin_y, width, height, resolution]``, or ``None``.
        Non-positive width, height or resolution means no extent.
        """
        vals = [float(v) for v in values]
        if len(vals) != 5:
            raise ValueError(
                f"extent: expected [origin_x, origin_y, width, height, resolution], "
                f"got {vals}"
            )
        ox, oy, w, h, res = vals
        if w <= 0 or h <= 0 or res <= 0:
            return None
        if w != int(w) or h != int(h):
            raise ValueError(f"extent: width and height are cell counts, got {w} x {h}")
        return cls(ox, oy, int(w), int(h), res)


@dataclass(frozen=True)
class GridView:
    """The part of an ``OccupancyGrid`` the merge needs, free of ROS types.

    ``data`` is row-major with row 0 at ``(origin_x, origin_y)``. ``pose`` is
    where this grid's frame sits in the output frame, as ``(x, y, yaw)``.
    """

    resolution: float
    origin_x: float
    origin_y: float
    width: int
    height: int
    data: np.ndarray  # int8, shape (height, width)
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def max_x(self) -> float:
        return self.origin_x + self.width * self.resolution

    @property
    def max_y(self) -> float:
        return self.origin_y + self.height * self.resolution

    def corners(self) -> np.ndarray:
        """The grid's four corners in the **output** frame, shape (4, 2)."""
        local = np.array(
            [
                [self.origin_x, self.origin_y],
                [self.max_x, self.origin_y],
                [self.origin_x, self.max_y],
                [self.max_x, self.max_y],
            ]
        )
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        return local @ rot.T + np.array([x, y])


def merge(
    views: list[GridView], pad_cells: int = 0, extent: Extent | None = None
) -> GridView | None:
    """Composite ``views`` into one grid in the output frame.

    With ``extent`` the output is exactly that lattice (``pad_cells`` ignored);
    without it, the union of the views plus ``pad_cells``. Nearest-neighbour
    sampling. Returns ``None`` for an empty input; raises :class:`ValueError` on
    a resolution mismatch.
    """
    views = [v for v in views if v.width > 0 and v.height > 0]
    if not views:
        return None

    res = extent.resolution if extent is not None else views[0].resolution
    for v in views:
        # 1e-6: OccupancyGrid's resolution is float32.
        if not math.isclose(v.resolution, res, rel_tol=_RES_REL_TOL):
            raise ValueError(
                f"map resolutions disagree ({v.resolution} vs {res}); every "
                "slam_toolbox instance should have the world YAML's resolution "
                "(mrexp_sim.nav2_params) -- regenerate the params"
            )

    if extent is not None:
        out = np.full((extent.height, extent.width), UNKNOWN, dtype=np.int8)
        for v in views:
            _blend(out, v, extent.origin_x, extent.origin_y, res)
        return GridView(
            resolution=res,
            origin_x=extent.origin_x,
            origin_y=extent.origin_y,
            width=extent.width,
            height=extent.height,
            data=out,
        )

    # Anchor the lattice on the output frame's origin so cells never shift.
    corners = np.concatenate([v.corners() for v in views], axis=0)
    min_ix = _floor_cell(corners[:, 0].min(), res) - pad_cells
    min_iy = _floor_cell(corners[:, 1].min(), res) - pad_cells
    max_ix = _ceil_cell(corners[:, 0].max(), res) + pad_cells
    max_iy = _ceil_cell(corners[:, 1].max(), res) + pad_cells

    width = max(max_ix - min_ix, 1)
    height = max(max_iy - min_iy, 1)
    out = np.full((height, width), UNKNOWN, dtype=np.int8)

    for v in views:
        _blend(out, v, min_ix * res, min_iy * res, res)

    return GridView(
        resolution=res,
        origin_x=min_ix * res,
        origin_y=min_iy * res,
        width=width,
        height=height,
        data=out,
    )


def _blend(
    out: np.ndarray, view: GridView, out_x: float, out_y: float, res: float
) -> None:
    """Warp one source into ``out``, whose cell ``(0, 0)`` starts at ``(out_x, out_y)``.
    Known beats unknown, occupied beats free.
    """
    height, width = out.shape

    # Only the output cells this source can possibly cover, so a robot that has
    # mapped one corner of a 20 m world does not cost a full-map resample.
    corners = view.corners()
    lo_x = max(_floor_cell(corners[:, 0].min() - out_x, res), 0)
    hi_x = min(_ceil_cell(corners[:, 0].max() - out_x, res), width)
    lo_y = max(_floor_cell(corners[:, 1].min() - out_y, res), 0)
    hi_y = min(_ceil_cell(corners[:, 1].max() - out_y, res), height)
    if lo_x >= hi_x or lo_y >= hi_y:
        return

    # Output cell centres, in the output frame.
    xs = out_x + (np.arange(lo_x, hi_x) + 0.5) * res
    ys = out_y + (np.arange(lo_y, hi_y) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)

    # Into the source's frame: the inverse of (rotate by yaw, then translate).
    tx, ty, yaw = view.pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = gx - tx, gy - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy

    # And into its cell indices.
    col = np.floor((lx - view.origin_x) / res + _CELL_EPS).astype(np.int64)
    row = np.floor((ly - view.origin_y) / res + _CELL_EPS).astype(np.int64)
    inside = (col >= 0) & (col < view.width) & (row >= 0) & (row < view.height)
    if not inside.any():
        return

    src = np.full(gx.shape, UNKNOWN, dtype=np.int8)
    src[inside] = view.data[row[inside], col[inside]]

    patch = out[lo_y:hi_y, lo_x:hi_x]
    known = src != UNKNOWN
    # where both are known, the larger occupancy wins; where only the source is,
    # it fills the cell in
    np.copyto(patch, np.maximum(patch, src), where=known & (patch != UNKNOWN))
    np.copyto(patch, src, where=known & (patch == UNKNOWN))


def carve(merged: GridView, swept: np.ndarray) -> int:
    """Set, in place, every occupied cell of ``merged`` that ``swept`` marks
    to free (0). Unknown cells are left alone. ``swept`` is on ``merged``'s
    lattice. Returns how many cells changed."""
    if swept.shape != merged.data.shape:
        raise ValueError(f"swept {swept.shape} vs map {merged.data.shape}")
    hit = swept & (merged.data > 0)
    merged.data[hit] = 0
    return int(hit.sum())


def yaw_of(x: float, y: float, z: float, w: float) -> float:
    """Yaw from a quaternion. The maps are planar, so yaw is all there is."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _view_of(msg, pose: tuple[float, float, float]) -> GridView:
    """``OccupancyGrid`` + its frame's pose in the output frame -> a view.
    ``info.origin``'s rotation is folded into ``pose``.
    """
    info = msg.info
    data = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
    q = info.origin.orientation
    grid_yaw = yaw_of(q.x, q.y, q.z, q.w)
    px, py = float(info.origin.position.x), float(info.origin.position.y)

    tx, ty, tyaw = pose
    if abs(grid_yaw) > 1e-9:
        # Fold the grid's own rotation in: the grid becomes origin-at-zero in a
        # frame that is `pose` composed with the grid's rotation about its
        # origin point.
        c, s = math.cos(tyaw), math.sin(tyaw)
        pose = (tx + c * px - s * py, ty + s * px + c * py, tyaw + grid_yaw)
        px = py = 0.0

    return GridView(
        resolution=float(info.resolution),
        origin_x=px,
        origin_y=py,
        width=int(info.width),
        height=int(info.height),
        data=data,
        pose=pose,
    )


def main(argv: list[str] | None = None) -> None:
    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from tf2_ros import Buffer, TransformListener

    # Latched, like every ROS 2 map topic.
    map_qos = QoSProfile(
        depth=1,
        history=QoSHistoryPolicy.KEEP_LAST,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    )

    class MapMerge(Node):
        """``/<id>/map`` x N -> ``/map``."""

        def __init__(self) -> None:
            super().__init__("map_merge")
            self.declare_parameter("robot_ids", [""])
            self.declare_parameter("map_frame", "map")
            self.declare_parameter("publish_period", 1.0)
            self.declare_parameter("output_topic", "/map")
            # A ring of unknown cells around the union, so frontiers on the edge are
            # still plannable.
            self.declare_parameter("pad_cells", 10)
            # [origin_x, origin_y, width, height, resolution] of the fixed output
            # lattice. Zeros: the union instead.
            self.declare_parameter("extent", [0.0, 0.0, 0.0, 0.0, 0.0])
            # Per robot, parallel to robot_ids: the inscribed radius carved
            # free along its track. Empty (or all <= 0): no carving.
            self.declare_parameter("carve_radii", [0.0])
            self.declare_parameter("carve_period", 0.1)
            self.declare_parameter("base_frame_suffix", "base_link")

            ids = [r for r in self.get_parameter("robot_ids").value if r]
            if not ids:
                raise SystemExit("map_merge: parameter 'robot_ids' is required")
            self.map_frame = self.get_parameter("map_frame").value
            self.pad_cells = int(self.get_parameter("pad_cells").value)
            self.extent = Extent.from_param(self.get_parameter("extent").value)
            radii = [float(r) for r in self.get_parameter("carve_radii").value]
            if any(r > 0 for r in radii) and len(radii) != len(ids):
                raise SystemExit(
                    f"map_merge: carve_radii {radii} must have one entry per "
                    f"robot in {ids}"
                )
            self._carve_radii = (
                dict(zip(ids, radii))
                if self.extent is not None and any(r > 0 for r in radii)
                else {}
            )
            self._swept = (
                np.zeros((self.extent.height, self.extent.width), dtype=bool)
                if self._carve_radii
                else None
            )
            self._last_xy: dict[str, tuple[float, float]] = {}
            self._base_suffix = str(self.get_parameter("base_frame_suffix").value)

            # Keep raw messages; resolve the map -> <id>/map transform at publish
            # time.
            self._maps: dict[str, OccupancyGrid] = {}
            self._waiting: set[str] = set()
            self._pub = self.create_publisher(
                OccupancyGrid, self.get_parameter("output_topic").value, map_qos
            )
            for robot_id in ids:
                self.create_subscription(
                    OccupancyGrid,
                    f"/{robot_id}/map",
                    lambda msg, rid=robot_id: self._on_map(rid, msg),
                    map_qos,
                )
            self._tf = Buffer()
            self._tf_listener = TransformListener(self._tf, self)
            period = max(float(self.get_parameter("publish_period").value), 0.05)
            self.create_timer(period, self._publish)
            if self._swept is not None:
                self.create_timer(
                    max(float(self.get_parameter("carve_period").value), 0.02),
                    self._sample_poses,
                )
            self.get_logger().info(
                f"merging maps from {ids} into "
                f"{self.get_parameter('output_topic').value!r} "
                f"(frame {self.map_frame!r}, every {period:g} s, "
                + (
                    f"fixed {self.extent.width} x {self.extent.height} cells at "
                    f"({self.extent.origin_x:g}, {self.extent.origin_y:g}))"
                    if self.extent is not None
                    else f"union of the maps + {self.pad_cells} cells)"
                )
            )

        def _on_map(self, robot_id: str, msg) -> None:
            self._maps[robot_id] = msg

        def _pose_of(self, robot_id: str, frame: str) -> tuple[float, float, float] | None:
            """Where ``frame`` sits in the output frame, from TF, or ``None`` (the map is
            skipped this cycle, never placed at the identity).
            """
            if frame in ("", self.map_frame):
                return (0.0, 0.0, 0.0)
            try:
                tf = self._tf.lookup_transform(
                    self.map_frame, frame, rclpy.time.Time()
                )
            except Exception as exc:
                if robot_id not in self._waiting:
                    self._waiting.add(robot_id)
                    self.get_logger().warn(
                        f"{robot_id}: no transform {self.map_frame} -> {frame} yet "
                        f"({exc}); its map is left out of the merge until there is "
                        "one, rather than being stacked on the origin"
                    )
                return None
            self._waiting.discard(robot_id)
            t, q = tf.transform.translation, tf.transform.rotation
            return (float(t.x), float(t.y), yaw_of(q.x, q.y, q.z, q.w))

        def _sample_poses(self) -> None:
            """Stamp each robot's track since the last sample into the mask."""
            ext = self.extent
            for robot_id, radius in self._carve_radii.items():
                if radius <= 0:
                    continue
                try:
                    tf = self._tf.lookup_transform(
                        self.map_frame, f"{robot_id}/{self._base_suffix}",
                        rclpy.time.Time(),
                    )
                except Exception:
                    continue  # not up yet; the next sample tries again
                xy = (float(tf.transform.translation.x), float(tf.transform.translation.y))
                last = self._last_xy.get(robot_id, xy)
                # A jump longer than a robot can drive in a few samples is a
                # TF reset (a respawn, a localisation jump), not a track.
                if math.hypot(xy[0] - last[0], xy[1] - last[1]) > 2.0:
                    last = xy
                stamp_segment(
                    self._swept, ext.origin_x, ext.origin_y, ext.resolution,
                    last, xy, radius,
                )
                self._last_xy[robot_id] = xy

        def _publish(self) -> None:
            views: list[GridView] = []
            for robot_id, msg in self._maps.items():
                pose = self._pose_of(robot_id, msg.header.frame_id)
                if pose is not None:
                    views.append(_view_of(msg, pose))
            merged = merge(views, self.pad_cells, self.extent)
            if merged is None:
                return
            if self._swept is not None:
                carve(merged, self._swept)
            msg = OccupancyGrid()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.map_frame
            msg.info.resolution = merged.resolution
            msg.info.width = merged.width
            msg.info.height = merged.height
            msg.info.origin.position.x = merged.origin_x
            msg.info.origin.position.y = merged.origin_y
            msg.info.origin.position.z = 0.0
            msg.info.origin.orientation.w = 1.0
            msg.data = merged.data.reshape(-1).tolist()
            self._pub.publish(msg)

    rclpy.init(args=argv)
    node = MapMerge()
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
