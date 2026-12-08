"""Translation between ``mrexp_core`` dataclasses and ``mrexp_msgs`` messages.

Imports only message types, no rclpy, so it is unit-testable on its own.

* Subarea ids on the wire, never positions.
* Units in the field name: ``_wh``, ``_m``, ``_s``.
* Planar poses: ``(x, y, yaw)``; quaternions are yaw-only.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import numpy as np
from diagnostic_msgs.msg import KeyValue
from geometry_msgs.msg import Point, Pose as PoseMsg, PoseStamped, Quaternion
from nav_msgs.msg import OccupancyGrid

from mrexp_core import routes
from mrexp_core.observation import Pose, RobotMode, RobotObs, SimState
from mrexp_core.world.grid import Grid
from mrexp_core.world.partition import Subarea
from mrexp_msgs.msg import EnergyState, Event, PlanStats, RobotState, RoutePlan
from mrexp_msgs.msg import Subarea as SubareaMsg
from mrexp_msgs.msg import SubareaArray

__all__ = [
    "yaw_of",
    "quaternion_of",
    "pose_msg",
    "pose_tuple",
    "subarea_msg",
    "subarea_array_msg",
    "robot_obs",
    "robot_state_msg",
    "sim_state",
    "route_plan_msg",
    "planned_legs",
    "plan_stats_msg",
    "grid_msg",
    "grid_from_msg",
    "event_msg",
    "parse_event",
]


def yaw_of(q: Quaternion) -> float:
    """Yaw from a quaternion, planar only."""
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def quaternion_of(yaw: float) -> Quaternion:
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))


def pose_msg(pose: Pose | tuple[float, float]) -> PoseMsg:
    yaw = pose[2] if len(pose) > 2 else 0.0
    return PoseMsg(
        position=Point(x=float(pose[0]), y=float(pose[1]), z=0.0),
        orientation=quaternion_of(float(yaw)),
    )


def pose_tuple(msg: PoseMsg) -> Pose:
    return (msg.position.x, msg.position.y, yaw_of(msg.orientation))


def subarea_msg(sub: Subarea) -> SubareaMsg:
    xmin, ymin, xmax, ymax = sub.bounds_m
    return SubareaMsg(
        id=int(sub.id),
        block_x=int(sub.block[0]),
        block_y=int(sub.block[1]),
        rep=Point(x=float(sub.rep_pose[0]), y=float(sub.rep_pose[1]), z=0.0),
        bounds_m=[float(xmin), float(ymin), float(xmax), float(ymax)],
        cells=int(
            (sub.cells[2] - sub.cells[0] + 1) * (sub.cells[3] - sub.cells[1] + 1)
        ),
        unknown_cells=int(sub.unknown_cells),
        standable_cells=int(sub.standable_cells),
        unknown_area_m2=float(sub.unknown_area),
        resolution=float(sub.resolution),
        tag=str(sub.tag),
        tags=sorted(str(t) for t in sub.tags),
    )


def subarea_array_msg(
    subareas: Sequence[Subarea],
    *,
    plan_id: int,
    map_revision: int,
    sim_time_s: float,
    block_m: float,
    blocks_x: int,
    blocks_y: int,
    map_source: str,
    coverage: float,
    known_cells: int,
) -> SubareaArray:
    msg = SubareaArray()
    msg.plan_id = int(plan_id)
    msg.map_revision = int(map_revision)
    msg.sim_time_s = float(sim_time_s)
    msg.block_m = float(block_m)
    msg.blocks_x = int(blocks_x)
    msg.blocks_y = int(blocks_y)
    msg.map_source = str(map_source)
    msg.coverage = float(coverage)
    msg.known_cells = int(known_cells)
    msg.subareas = [subarea_msg(s) for s in subareas]
    return msg


def robot_obs(msg: RobotState) -> RobotObs:
    """``RobotState`` to ``RobotObs``. ``energy_remaining`` is taken as given,
    never replaced by capacity.
    """
    return RobotObs(
        id=msg.robot_id,
        spec_name=msg.spec_name,
        pose=pose_tuple(msg.pose),
        energy_remaining=float(msg.energy_remaining_wh),
        energy_used=float(msg.energy_used_wh),
        distance=float(msg.distance_m),
        mode=RobotMode(msg.mode) if msg.mode else RobotMode.IDLE,
        waypoints_remaining=int(msg.waypoints_remaining),
        current_goal=(
            (msg.current_goal.x, msg.current_goal.y) if msg.has_goal else None
        ),
        recharge_trips=int(msg.recharge_trips),
        idle_time=float(msg.idle_time_s),
    )


def robot_state_msg(obs: RobotObs, **extra) -> RobotState:
    """``RobotObs`` to ``RobotState``. ``extra`` sets the ROS-only fields."""
    msg = RobotState()
    msg.robot_id = obs.id
    msg.spec_name = obs.spec_name
    msg.pose = pose_msg(obs.pose)
    msg.energy_remaining_wh = float(obs.energy_remaining)
    msg.energy_used_wh = float(obs.energy_used)
    msg.distance_m = float(obs.distance)
    msg.mode = obs.mode.value
    msg.waypoints_remaining = int(obs.waypoints_remaining)
    msg.has_goal = obs.current_goal is not None
    if obs.current_goal is not None:
        msg.current_goal = Point(
            x=float(obs.current_goal[0]), y=float(obs.current_goal[1]), z=0.0
        )
    msg.recharge_trips = int(obs.recharge_trips)
    msg.idle_time_s = float(obs.idle_time)
    msg.pose_valid = True
    msg.energy_valid = True
    for key, value in extra.items():
        setattr(msg, key, value)
    return msg


def sim_state(
    states: Mapping[str, RobotState],
    *,
    time: float,
    coverage: float,
    known_cells: int,
    newly_known: int = 0,
    events: Sequence[str] = (),
    require: Iterable[str] | None = None,
) -> SimState:
    """Assemble the fleet snapshot ``instance.from_observation`` consumes.

    ``require`` is the fleet's robot ids; missing robots raise a clear error here.
    """
    if require is not None:
        missing = [rid for rid in require if rid not in states]
        if missing:
            raise KeyError(
                "no RobotState from: " + ", ".join(sorted(missing))
            )
    return SimState(
        time=float(time),
        robots={rid: robot_obs(msg) for rid, msg in states.items()},
        coverage=float(coverage),
        known_cells=int(known_cells),
        newly_known=int(newly_known),
    ).with_events(tuple(events))


def route_plan_msg(
    instance,
    solution,
    robot: str,
    path: routes.RoutePath,
    *,
    plan_id: int,
    frame_id: str = "map",
    valid: bool = True,
    final_yaw: float | None = None,
    pinned=None,
) -> RoutePlan:
    """One robot's route, geometry included (the robot's own A* corners).

    ``pinned`` is the committed :class:`~mrexp_planner.planner_node.PinnedLeg`,
    already leg 0 of ``path``; its cost is added here.
    """
    route = solution.routes[robot]
    r = instance.robot_index(robot)

    msg = RoutePlan()
    msg.plan_id = int(plan_id)
    msg.robot_id = robot
    msg.sim_time_s = float(instance.time)
    # From the geometry, not route.stops: a pinned first stop is in the path
    # and not in the solution. Without a pin the two are the same list.
    msg.subarea_ids = [int(i) for i in path.subarea_ids]

    poses: list[PoseStamped] = []
    pose_subarea_id: list[int] = []
    leg_start: list[int] = []
    leg_distance: list[float] = []

    for leg in path.legs:
        leg_start.append(len(poses))
        leg_distance.append(float(leg.distance))
        yaw = final_yaw if leg.kind == "to_base" else None
        for x, y, theta in routes.waypoint_poses(leg.waypoints, final_yaw=yaw):
            ps = PoseStamped()
            ps.header.frame_id = frame_id
            ps.pose = pose_msg((x, y, theta))
            poses.append(ps)
            pose_subarea_id.append(
                -1 if leg.subarea_id is None else int(leg.subarea_id)
            )

    msg.poses = poses
    msg.pose_subarea_id = pose_subarea_id
    msg.leg_start = leg_start
    msg.leg_distance_m = leg_distance

    msg.route_time_s = float(route.time)
    msg.route_energy_wh = float(route.energy)
    msg.route_distance_m = float(route.distance)
    if pinned is not None:
        msg.route_time_s += float(pinned.time_s)
        msg.route_energy_wh += float(pinned.energy_wh)
        if math.isfinite(pinned.leg.distance):
            msg.route_distance_m += float(pinned.leg.distance)
    # The instance's budget is what is left *after* the pin (pin_state spent
    # it), so the pin's energy goes back on both sides; otherwise a pinned
    # route reads as over budget ("1.0/0.7 Wh" in the first 5.5 run).
    msg.homeward_energy_wh = float(instance.homeward_energy[r])
    msg.reserve_wh = float(instance.spec(robot).reserve)
    msg.budget_wh = float(instance.budget[r])
    if pinned is not None:
        msg.budget_wh += float(pinned.energy_wh)
    msg.returns_to_base = True
    msg.base_pose = pose_msg(instance.base_pose)
    msg.valid = bool(valid)
    return msg


def planned_legs(msg: RoutePlan):
    """``RoutePlan`` back to the ``PlannedLeg``\\ s the state machine takes, sliced
    by ``leg_start``.
    """
    from mrexp_core.execution import PlannedLeg

    legs = []
    bounds = list(msg.leg_start) + [len(msg.poses)]
    for n, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        sid = msg.subarea_ids[n] if n < len(msg.subarea_ids) else None
        legs.append(
            PlannedLeg(
                poses=tuple(pose_tuple(p.pose) for p in msg.poses[lo:hi]),
                subarea_id=None if sid is None else int(sid),
                distance=(
                    float(msg.leg_distance_m[n])
                    if n < len(msg.leg_distance_m)
                    else 0.0
                ),
            )
        )
    return legs


#: ``SolveStats.extra`` keys promoted to typed fields; the rest go to ``extra``.
_PROMOTED = {
    "accepted": "accepted_moves",
    "rejected": "rejected_moves",
    "best_iteration": "best_iteration",
    "time_to_best_s": "time_to_best_s",
    "warm_started": "warm_started",
    "search_cost": "search_cost",
    "start_search_cost": "start_search_cost",
    "construct_s": "construct_s",
    "deadline_hit": "deadline_hit",
}


def plan_stats_msg(stats, **fields) -> PlanStats:
    """``SolveStats`` to ``PlanStats``, with the solution and instance shape.
    Unpromoted extras are stringified into ``extra``.
    """
    msg = PlanStats()
    msg.solver = str(stats.solver)
    msg.status = str(stats.status)
    msg.wall_s = float(stats.wall_s)
    msg.iterations = int(stats.iterations)
    if stats.objective is not None:
        msg.objective = float(stats.objective)

    extra = dict(stats.extra)
    for key, target in _PROMOTED.items():
        if key not in extra:
            continue
        value = extra.pop(key)
        current = getattr(msg, target)
        if isinstance(current, bool):
            setattr(msg, target, bool(value))
        elif isinstance(current, int):
            setattr(msg, target, int(value))
        else:
            setattr(msg, target, float(value))

    msg.extra = [KeyValue(key=str(k), value=repr(v)) for k, v in sorted(extra.items())]

    for key, value in fields.items():
        setattr(msg, key, value)
    return msg


def grid_msg(
    grid: Grid, *, frame_id: str = "map", stamp=None
) -> OccupancyGrid:
    """``Grid`` to ``OccupancyGrid``. ``UNKNOWN`` stays ``-1``, not ``255``."""
    msg = OccupancyGrid()
    msg.header.frame_id = frame_id
    if stamp is not None:
        msg.header.stamp = stamp
    msg.info.resolution = float(grid.resolution)
    msg.info.width = int(grid.width)
    msg.info.height = int(grid.height)
    msg.info.origin = pose_msg((grid.geom.origin_x, grid.geom.origin_y, 0.0))
    msg.data = [int(v) for v in grid.to_ros_data()]
    return msg


def grid_from_msg(msg: OccupancyGrid, *, terrain: np.ndarray | None = None) -> Grid:
    """``OccupancyGrid`` to ``Grid``. ``terrain`` must be supplied: the message has
    no terrain channel.
    """
    return Grid.from_ros_data(
        list(msg.data),
        int(msg.info.width),
        int(msg.info.height),
        float(msg.info.resolution),
        origin_x=float(msg.info.origin.position.x),
        origin_y=float(msg.info.origin.position.y),
        terrain=terrain,
    )


def event_msg(
    token: str, *, robot_id: str = "", sim_time_s: float = 0.0, seq: int = 0,
    detail: str = "",
) -> Event:
    """A trigger token as a message, with its id parsed out."""
    msg = Event()
    msg.event = token
    msg.sim_time_s = float(sim_time_s)
    msg.seq = int(seq)
    msg.detail = detail
    kind, _, suffix = token.partition(":")
    msg.subarea_id = -1
    if kind == "subarea_done" and suffix.isdigit():
        msg.subarea_id = int(suffix)
        msg.robot_id = robot_id
    else:
        msg.robot_id = robot_id or suffix
    return msg


def parse_event(msg: Event) -> tuple[str, str | None]:
    """``(kind, suffix)``: ``"subarea_done:17"`` to ``("subarea_done", "17")``."""
    kind, sep, suffix = msg.event.partition(":")
    return kind, (suffix if sep else None)
