"""A route as geometry: the path a robot would actually drive.

Used by both ``viz`` and the route executor, so the figure matches the path
sent to Nav2. A leg's polyline length equals ``Instance.d[r, i, j]``, so the
path is rebuilt on the same mask the distances were priced on.

* Use ``Instance.node_cells[robot]``, never ``Instance.nodes``: the base and
  origins are snapped per robot.
* Never use ``Subarea.rep_pose`` as a goal: it may sit inside a wide robot's
  inflated band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np

from mrexp_core.world import graph

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mrexp_core.instance import Instance
    from mrexp_core.solution import Route, Solution

__all__ = [
    "nav2_lethal_radius",
    "nav_goal_mask",
    "nav_safe_goals",
    "Leg",
    "RoutePath",
    "robot_mask",
    "safe_mask",
    "CornerRepair",
    "repair_corners",
    "route_nodes",
    "leg_path",
    "route_path",
    "fleet_paths",
    "waypoint_poses",
    "route_polyline",
]

Cell = tuple[int, int]
Waypoint = tuple[float, float]
Pose = tuple[float, float, float]

#: Legs shorter than this are already at their goal.
MIN_LEG_M = 0.2

#: Extra clearance, in cells, an intermediate waypoint needs beyond the
#: inscribed radius, so NavFn can start from it. Applied to waypoints only,
#: not to the mask: widening the mask closes narrow doorways.
NAV_MARGIN_CELLS = 1

#: How far :func:`repair_corners` looks for a replacement corner.
REPAIR_RADIUS_CELLS = 3


@dataclass(frozen=True)
class Leg:
    """One hop of a route: origin to a subarea, subarea to subarea, or home."""

    robot: str
    kind: str
    """``"to_subarea"`` or ``"to_base"``."""

    subarea_id: int | None
    """The subarea this leg serves (an id), or ``None`` on the homeward leg."""

    start_node: int
    goal_node: int
    start_cell: Cell
    goal_cell: Cell
    """Both from ``node_cells[robot]``."""

    cells: tuple[Cell, ...]
    waypoints: tuple[Waypoint, ...]
    distance: float
    """Metres along :attr:`cells`. Equals ``Instance.d[r, start, goal]`` when reachable."""

    reachable: bool
    """``False`` when A* found no path; the waypoints are then a straight line."""

    repair: "CornerRepair | None" = None
    """What :func:`repair_corners` did to this leg, or ``None`` when off.
    ``repair.unsafe > 0`` means a corner Nav2 may refuse to start from.
    """

    resolution: float = 0.1
    """The grid resolution :attr:`cells` are counted in."""

    def __len__(self) -> int:
        return len(self.waypoints)

    @property
    def polyline_distance(self) -> float:
        """Metres along :attr:`waypoints`, slightly different from :attr:`distance`
        after corner repair.
        """
        return graph.path_length(self.cells, self.resolution)

    @property
    def is_trivial(self) -> bool:
        """Already there: nothing to drive."""
        return self.distance < MIN_LEG_M


@dataclass(frozen=True)
class RoutePath:
    """One robot's whole route as geometry."""

    robot: str
    legs: tuple[Leg, ...]

    @property
    def subarea_ids(self) -> tuple[int, ...]:
        return tuple(leg.subarea_id for leg in self.legs if leg.subarea_id is not None)

    @property
    def distance(self) -> float:
        return float(sum(leg.distance for leg in self.legs))

    @property
    def reachable(self) -> bool:
        return all(leg.reachable for leg in self.legs)

    @property
    def repair(self) -> CornerRepair:
        """Every leg's :class:`CornerRepair`, summed."""
        legs = [leg.repair for leg in self.legs if leg.repair is not None]
        return CornerRepair(
            moved=sum(r.moved for r in legs),
            dropped=sum(r.dropped for r in legs),
            unsafe=sum(r.unsafe for r in legs),
            examined=sum(r.examined for r in legs),
        )

    @property
    def waypoints(self) -> tuple[Waypoint, ...]:
        """Every leg concatenated, without repeating the shared endpoints."""
        out: list[Waypoint] = []
        for leg in self.legs:
            for wp in leg.waypoints:
                if out and _close(out[-1], wp):
                    continue
                out.append(wp)
        return tuple(out)

    def polyline(self) -> tuple[list[float], list[float]]:
        """``(xs, ys)``, the shape matplotlib wants."""
        pts = self.waypoints
        return [p[0] for p in pts], [p[1] for p in pts]


def _close(a: Waypoint, b: Waypoint, tol: float = 1e-9) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


def _clearance(instance: "Instance", spec) -> float:
    """The inflation :attr:`Instance.d` was priced under, slack included."""
    from mrexp_core.instance import mask_clearance

    return mask_clearance(
        spec.body.inscribed_radius, getattr(instance, "clearance_slack_m", 0.0)
    )


def robot_mask(instance: "Instance", robot: str) -> np.ndarray:
    """The traversable mask ``instance.d``'s row for ``robot`` was built on."""
    spec = instance.spec(robot)
    return graph.traversable(
        instance.grid,
        spec.terrain,
        _clearance(instance, spec),
        optimistic=instance.optimistic_unknown,
    )


def safe_mask(
    instance: "Instance", robot: str, *, margin_cells: int = NAV_MARGIN_CELLS
) -> np.ndarray:
    """:func:`robot_mask` with :data:`NAV_MARGIN_CELLS` of extra clearance.
    Only used to judge waypoints.
    """
    spec = instance.spec(robot)
    # Never below the full inscribed radius, the edge of Nav2's lethal band.
    clearance = max(
        _clearance(instance, spec) + margin_cells * instance.resolution,
        spec.body.inscribed_radius,
    )
    return graph.traversable(
        instance.grid,
        spec.terrain,
        clearance,
        optimistic=instance.optimistic_unknown,
    )


@dataclass(frozen=True)
class CornerRepair:
    """What :func:`repair_corners` did, as three counts and the worst case."""

    moved: int = 0
    """Corners nudged onto a cell with the full margin."""

    dropped: int = 0
    """Corners removed because the segment past them was already clear."""

    unsafe: int = 0
    """Corners left inside the lethal band because nothing could be done."""

    examined: int = 0
    """Interior corners looked at, repaired or not."""

    @property
    def clean(self) -> bool:
        return self.unsafe == 0

    @property
    def touched(self) -> int:
        return self.moved + self.dropped


def repair_corners(
    cells: Sequence[Cell],
    mask: np.ndarray,
    safe: np.ndarray,
    *,
    radius_cells: int = REPAIR_RADIUS_CELLS,
) -> tuple[list[Cell], CornerRepair]:
    """Move A* corners out of Nav2's lethal band without changing the corridor.

    Endpoints are never touched. For each interior corner ``safe`` rejects:

    1. Move it to the nearest ``safe`` cell within ``radius_cells`` that both
       neighbours can see on ``mask``.
    2. Otherwise drop it, if the neighbours can see each other.
    3. Otherwise keep it and count it in :attr:`CornerRepair.unsafe`.
    """
    pts = list(cells)
    if len(pts) < 3:
        return pts, CornerRepair()

    out: list[Cell] = [pts[0]]
    moved = dropped = unsafe = examined = 0
    for n in range(1, len(pts) - 1):
        cur, nxt = pts[n], pts[n + 1]
        if safe[cur[1], cur[0]]:
            out.append(cur)
            continue
        examined += 1
        prev = out[-1]
        candidate = _nearest_visible(
            mask, safe, cur, prev, nxt, radius_cells=radius_cells
        )
        if candidate is not None:
            out.append(candidate)
            moved += 1
        elif graph.line_of_sight(mask, prev, nxt):
            dropped += 1
        else:
            out.append(cur)
            unsafe += 1
    out.append(pts[-1])

    # Drop duplicate consecutive corners (zero-length segments have no heading).
    deduped: list[Cell] = []
    for cell in out:
        if deduped and deduped[-1] == cell:
            continue
        deduped.append(cell)
    if len(deduped) == 1:
        deduped = [deduped[0], deduped[0]]

    return deduped, CornerRepair(
        moved=moved, dropped=dropped, unsafe=unsafe, examined=examined
    )


def _nearest_visible(
    mask: np.ndarray,
    safe: np.ndarray,
    cell: Cell,
    prev: Cell,
    nxt: Cell,
    *,
    radius_cells: int,
) -> Cell | None:
    """Closest ``safe`` cell to ``cell`` that both neighbours can still see."""
    ix, iy = cell
    h, w = safe.shape
    for r in range(1, radius_cells + 1):
        best: tuple[int, Cell] | None = None
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                nx, ny = ix + dx, iy + dy
                if not (0 <= nx < w and 0 <= ny < h) or not safe[ny, nx]:
                    continue
                cost = dx * dx + dy * dy
                if best is not None and cost >= best[0]:
                    continue
                if graph.line_of_sight(mask, prev, (nx, ny)) and graph.line_of_sight(
                    mask, (nx, ny), nxt
                ):
                    best = (cost, (nx, ny))
        if best is not None:
            return best[1]
    return None


def route_nodes(instance: "Instance", robot: str, stops: Sequence[int]) -> list[int]:
    """``[own origin, *subarea representatives, base]``.

    ``stops`` are subarea positions.
    """
    return [
        instance.origin_node[robot],
        *(
            instance.node_of_subarea[instance.subareas[h].id]
            for h in stops
        ),
        instance.base_node,
    ]


def leg_path(
    instance: "Instance",
    robot: str,
    start_node: int,
    goal_node: int,
    *,
    subarea_id: int | None = None,
    kind: str = "to_subarea",
    mask: np.ndarray | None = None,
    simplify: bool = True,
    repair: bool = True,
    safe: np.ndarray | None = None,
) -> Leg:
    """A* one leg on the robot's own mask and return it as a :class:`Leg`.

    ``repair`` runs :func:`repair_corners`; :attr:`Leg.distance` is unchanged.
    """
    cells = instance.node_cells[robot]
    return leg_between(
        instance,
        robot,
        cells[start_node],
        cells[goal_node],
        start_node=start_node,
        goal_node=goal_node,
        subarea_id=subarea_id,
        kind=kind,
        mask=mask,
        simplify=simplify,
        repair=repair,
        safe=safe,
    )


def leg_between(
    instance: "Instance",
    robot: str,
    start: Cell,
    goal: Cell,
    *,
    start_node: int = -1,
    goal_node: int = -1,
    subarea_id: int | None = None,
    kind: str = "to_subarea",
    mask: np.ndarray | None = None,
    simplify: bool = True,
    repair: bool = True,
    safe: np.ndarray | None = None,
) -> Leg:
    """:func:`leg_path` between two cells that may be outside the node set (``-1``)."""
    if mask is None:
        mask = robot_mask(instance, robot)

    path, cost = graph.astar(mask, start, goal, instance.resolution)
    reachable = bool(path)
    if not reachable:
        # Straight line between the endpoints, marked unreachable.
        path, cost = [start, goal], float("inf")

    kept = graph.simplify(path) if simplify else list(path)
    if len(kept) == 1:
        kept = [kept[0], kept[0]]

    # No corridor to preserve on an unreachable leg.
    fixes: CornerRepair | None = None
    if repair and reachable:
        if safe is None:
            safe = safe_mask(instance, robot)
        kept, fixes = repair_corners(kept, mask, safe)

    geom = instance.grid.geom
    waypoints = tuple(geom.cell_to_world(ix, iy) for ix, iy in kept)

    return Leg(
        robot=robot,
        kind=kind,
        subarea_id=subarea_id,
        start_node=start_node,
        goal_node=goal_node,
        start_cell=start,
        goal_cell=goal,
        cells=tuple(kept),
        waypoints=waypoints,
        distance=float(cost),
        reachable=reachable,
        repair=fixes,
        resolution=instance.resolution,
    )


def route_path(
    instance: "Instance",
    robot: str,
    route_or_stops: "Route | Sequence[int]",
    *,
    include_base: bool = True,
    simplify: bool = True,
    mask: np.ndarray | None = None,
    repair: bool = True,
    safe: np.ndarray | None = None,
) -> RoutePath:
    """The whole route as :class:`Leg`\\ s.

    ``route_or_stops`` is a :class:`~mrexp_core.solution.Route` or a sequence of
    subarea positions. One mask is shared across legs.
    """
    stops = getattr(route_or_stops, "stops", route_or_stops)
    nodes = route_nodes(instance, robot, stops)
    if not include_base:
        nodes = nodes[:-1]
    if mask is None:
        mask = robot_mask(instance, robot)
    if repair and safe is None:
        safe = safe_mask(instance, robot)

    legs: list[Leg] = []
    for n, (i, j) in enumerate(zip(nodes, nodes[1:])):
        homeward = include_base and n == len(nodes) - 2
        legs.append(
            leg_path(
                instance,
                robot,
                i,
                j,
                subarea_id=None if homeward else instance.subareas[stops[n]].id,
                kind="to_base" if homeward else "to_subarea",
                mask=mask,
                simplify=simplify,
                repair=repair,
                safe=safe,
            )
        )
    return RoutePath(robot=robot, legs=tuple(legs))


#: How far :func:`nav_safe_goals` may move a leg's end point, in cells.
NAV_GOAL_RADIUS_CELLS = 8


def nav2_lethal_radius(spec) -> float:
    """The radius of the band Nav2 will not plan into, for this robot.

    Mirrors ``mrexp_sim.nav2_params._footprint_params``: inscribed radius for round
    or polygon footprints, circumscribed radius otherwise.
    """
    from mrexp_core.world.terrain import NARROW

    round_body = abs(spec.body.length - spec.body.width) < 1e-9
    if round_body or NARROW in spec.terrain:
        return spec.body.inscribed_radius
    return spec.body.radius


#: The arena's perimeter wall thickness; goals stay off it even before it is mapped.
PERIMETER_WALL_M = 0.2


def nav_goal_mask(
    instance: "Instance", robot: str, *, margin_cells: int = NAV_MARGIN_CELLS
) -> np.ndarray:
    """Cells a Nav2 goal can sit on: :func:`safe_mask` at Nav2's lethal radius
    and clear of the perimeter wall.
    """
    spec = instance.spec(robot)
    res = instance.resolution
    clearance = max(
        _clearance(instance, spec) + margin_cells * res,
        nav2_lethal_radius(spec) + margin_cells * res,
    )
    out = graph.traversable(
        instance.grid,
        spec.terrain,
        clearance,
        optimistic=instance.optimistic_unknown,
    )
    h, w = out.shape
    edge = PERIMETER_WALL_M + clearance
    xs = (np.arange(w) + 0.5) * res
    ys = (np.arange(h) + 0.5) * res
    ok_x = (xs >= edge) & (w * res - xs >= edge)
    ok_y = (ys >= edge) & (h * res - ys >= edge)
    return out & ok_y[:, None] & ok_x[None, :]


def _nearest_connected(
    mask: np.ndarray, target: np.ndarray, cell: Cell, radius_cells: int
) -> Cell | None:
    """Nearest cell in ``target`` reachable from ``cell`` through ``mask`` within
    a ``radius_cells`` box, so a goal never moves through a wall.
    """
    h, w = mask.shape
    ix, iy = cell
    if not (0 <= ix < w and 0 <= iy < h):
        return None
    if target[iy, ix]:
        return cell
    seen = {cell}
    frontier = [cell]
    best: tuple[int, Cell] | None = None
    while frontier:
        nxt = []
        for cx, cy in frontier:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if (nx, ny) in seen or not (0 <= nx < w and 0 <= ny < h):
                    continue
                if max(abs(nx - ix), abs(ny - iy)) > radius_cells or not mask[ny, nx]:
                    continue
                seen.add((nx, ny))
                nxt.append((nx, ny))
                if target[ny, nx]:
                    d = (nx - ix) ** 2 + (ny - iy) ** 2
                    if best is None or d < best[0]:
                        best = (d, (nx, ny))
        frontier = nxt
    return None if best is None else best[1]


def nav_safe_goals(
    instance: "Instance",
    path: RoutePath,
    *,
    mask: np.ndarray | None = None,
    goal_mask: np.ndarray | None = None,
    radius_cells: int = NAV_GOAL_RADIUS_CELLS,
) -> tuple[RoutePath, int]:
    """Move each leg's end point off Nav2's lethal band; ``(path, moved)``.

    The next leg's start moves with it. Leg 0's start never moves, and
    :attr:`Leg.distance` is not touched.
    """
    if mask is None:
        mask = robot_mask(instance, path.robot)
    if goal_mask is None:
        goal_mask = nav_goal_mask(instance, path.robot)
    geom = instance.grid.geom
    legs = list(path.legs)
    moved = 0
    for n, leg in enumerate(legs):
        if not leg.reachable or len(leg.cells) < 2:
            continue
        end = leg.cells[-1]
        new = _nearest_connected(mask, goal_mask, end, radius_cells)
        if new is None or new == end:
            continue
        moved += 1
        cells = (*leg.cells[:-1], new)
        wps = (*leg.waypoints[:-1], geom.cell_to_world(*new))
        legs[n] = replace(leg, cells=cells, waypoints=wps)
        if n + 1 < len(legs) and legs[n + 1].cells and legs[n + 1].cells[0] == end:
            nl = legs[n + 1]
            legs[n + 1] = replace(
                nl,
                cells=(new, *nl.cells[1:]),
                waypoints=(geom.cell_to_world(*new), *nl.waypoints[1:]),
            )
    return RoutePath(robot=path.robot, legs=tuple(legs)), moved


def fleet_paths(
    instance: "Instance", solution: "Solution", **kwargs
) -> dict[str, RoutePath]:
    """:func:`route_path` for every robot in the solution."""
    return {
        rid: route_path(instance, rid, route, **kwargs)
        for rid, route in solution.routes.items()
    }


def waypoint_poses(
    waypoints: Iterable[Waypoint], *, final_yaw: float | None = None
) -> list[Pose]:
    """``(x, y)`` waypoints as ``(x, y, yaw)`` poses.

    Intermediate poses face the outgoing segment, the final one the incoming
    segment (so the robot doesn't spin at the goal), unless ``final_yaw`` is given.
    """
    pts = list(waypoints)
    if not pts:
        return []
    if len(pts) == 1:
        return [(pts[0][0], pts[0][1], final_yaw or 0.0)]

    poses: list[Pose] = []
    for n, (x, y) in enumerate(pts):
        if n < len(pts) - 1:
            nxt = pts[n + 1]
            yaw = math.atan2(nxt[1] - y, nxt[0] - x)
        else:
            prv = pts[n - 1]
            yaw = math.atan2(y - prv[1], x - prv[0])
        poses.append((x, y, yaw))

    if final_yaw is not None:
        x, y, _ = poses[-1]
        poses[-1] = (x, y, final_yaw)
    return poses


def route_polyline(
    instance: "Instance", robot: str, nodes: Sequence[int]
) -> tuple[list[float], list[float]]:
    """``(xs, ys)`` through an explicit node sequence, for ``viz``."""
    mask = robot_mask(instance, robot)
    safe = safe_mask(instance, robot)
    xs: list[float] = []
    ys: list[float] = []
    for i, j in zip(nodes, nodes[1:]):
        leg = leg_path(instance, robot, i, j, mask=mask, safe=safe)
        for x, y in leg.waypoints:
            xs.append(x)
            ys.append(y)
    return xs, ys
