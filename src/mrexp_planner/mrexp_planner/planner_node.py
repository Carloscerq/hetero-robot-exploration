"""The planner node.

* The solve (:func:`solve_once`) is a free function with no rclpy, run on a
  :class:`~mrexp_planner.solve_worker.SolveWorker` thread. A 50 ms tick
  collects the result, enforces ``cycle_deadline_s`` and polls the background
  distance pricer. Triggers arriving during a solve are queued, latest wins.
* With ``map_source="truth"`` the grid is walls-known, interior-unknown (see
  :func:`build_grid`); with ``"slam"`` it is the merged ``/map``.
* Nothing invalid or late is published: a failing solution publishes
  ``PlanStats`` with ``accepted = false`` and no ``RoutePlan``; a deadline miss
  keeps the previous plan. The cold start has no deadline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, Sequence

import numpy as np

from mrexp_core import instance as instance_mod
from mrexp_core import metrics, routes, validate
from mrexp_core.fleet import Fleet, parse_capacities
from mrexp_core.instance import InstanceConfig
from mrexp_core.observation import SimState
from mrexp_core.world import graph
from mrexp_core.solvers import alns, carry, greedy
from mrexp_core.world.distance_worker import BackgroundPricer, PricedMap
from mrexp_planner.replan_policy import (
    DEFAULT_TRIGGERS,
    Pending,
    ReplanPolicy,
    map_delta_cells,
)
from mrexp_planner.solve_worker import Completed, SolveWorker
from mrexp_core.world.distances import DistanceCache
from mrexp_core.world.grid import FREE, OCCUPIED, Grid, GridGeometry
from mrexp_core.world.partition import PartitionConfig, Subarea, partition
from mrexp_core.world.swept import stamp_disk
from mrexp_core.world.world_spec import WorldSpec

__all__ = [
    "SolveInputs",
    "SolveOutputs",
    "PinnedLeg",
    "pin_state",
    "build_grid",
    "instance_config",
    "pricing_extras",
    "solve_once",
    "main",
]

#: Smallest block size allowed; smaller ones make distance pricing too slow.
MIN_BLOCK_M = 2.0

#: Path length over straight line, for a pinned leg's energy before any A* has
#: run. The executor's homeward test uses the same allowance.
PIN_DETOUR = 1.3


def build_grid(
    world: WorldSpec,
    *,
    map_source: str = "truth",
    merged: Grid | None = None,
    swept: np.ndarray | None = None,
) -> tuple[Grid, Grid]:
    """``(truth, planner_grid)`` for the given map source.

    ``truth`` is always the ground-truth grid, used to measure coverage.
    ``map_source="truth"`` keeps the walls and blanks the free space.
    ``map_source="slam"`` reprojects the merged grid onto the world's lattice and
    injects the ground-truth terrain.

    ``swept`` (slam only) marks cells a robot's body has occupied; they are set
    ``FREE`` whatever the map says.
    """
    truth = world.to_grid()

    if map_source == "truth":
        grid = truth.blank_like()
        grid.occupancy[truth.occupied_mask()] = OCCUPIED
        return truth, grid

    if map_source == "slam":
        if merged is None:
            raise ValueError("map_source='slam' needs the merged grid")
        grid = merged.reprojected(truth.geom)
        grid.terrain = truth.terrain.copy()
        if swept is not None:
            grid.occupancy[swept] = FREE
        return truth, grid

    raise ValueError(f"map_source: {map_source!r} (expected 'truth' or 'slam')")


def stamp_swept(
    swept: np.ndarray, geom: GridGeometry, x: float, y: float, radius_m: float
) -> int:
    """Mark, in place, every cell whose centre lies within ``radius_m`` of
    ``(x, y)`` (at least the robot's own cell). Returns how many were newly marked.
    Use the inscribed radius.
    """
    return stamp_disk(
        swept, geom.origin_x, geom.origin_y, geom.resolution, x, y, radius_m
    )


@dataclass(frozen=True)
class SolveInputs:
    """Everything one solve needs. No ROS types."""

    grid: Grid
    truth: Grid
    fleet: Fleet
    base: tuple[float, float, float]
    state: SimState
    block_m: float = 4.0
    min_unknown_cells: int = 1
    clearance_m: float = 0.0
    require_frontier: bool = False
    k_sweep: float = 1.0
    optimistic_unknown: bool = True
    clearance_slack_m: float = 0.0
    """:attr:`InstanceConfig.clearance_slack_m`; the node sets one cell in slam
    mode (``slam_clearance_slack_cells``) and zero on the truth grid."""
    snap_radius_cells: int = 40
    solver: str = "alns"
    deadline_s: float = 0.25
    seed: int = 0
    alpha: float = metrics.DEFAULT_ALPHA
    big_m: float = metrics.DEFAULT_BIG_M
    budget_factor: float = 1.3
    budget_scale: str = "solo"
    caches: Mapping[str, DistanceCache] | None = None
    cancel: Callable[[], bool] | None = None
    """Cancel flag polled by the ALNS once per iteration; set on a deadline miss."""
    debug_delay_s: float = 0.0
    """Test hook: sleep this long after solving, ignoring ``cancel``."""
    exclude_subareas: frozenset[int] = frozenset()
    """Subarea ids the fleet already finished (``subarea_done``), left out of
    ``H``. Ids are block indices, stable across partitions of one lattice."""
    pins: Mapping[str, int] = field(default_factory=dict)
    """Commit horizon: robot -> the subarea it is driving to and must keep."""
    previous: Mapping[str, Sequence[int]] = field(default_factory=dict)
    """The plan in force, robot -> subarea ids in route order. Empty on the
    cold start. Carried onto the new instance (:mod:`mrexp_core.solvers.carry`)
    as the warm start, the stickiness reference and the hysteresis baseline."""
    stickiness: float = 0.0
    """λ, in search-cost units per fraction of subareas reassigned."""
    hysteresis: float = 0.0
    """δ, relative: a new plan replaces the carried one only if it lowers the
    objective by more than this fraction.
    """


@dataclass
class SolveOutputs:
    """The solve's result plus the numbers ``PlanStats`` reports."""

    instance: object
    solution: object
    stats: object
    refs: object
    report: validate.Report
    paths: dict[str, routes.RoutePath]
    subareas: Sequence[object]
    partition_s: float = 0.0
    distance_s: float = 0.0
    build_s: float = 0.0
    solve_s: float = 0.0
    validate_s: float = 0.0
    blocks: tuple[int, int] = (0, 0)
    timings: dict[str, float] = field(default_factory=dict)
    pins: dict[str, "PinnedLeg"] = field(default_factory=dict)
    """The committed legs, already prepended to :attr:`paths`. Their subareas
    are in :attr:`subareas` but not in the instance."""

    @property
    def reachable(self) -> int:
        """Subareas some robot can still get to, the pinned ones included --
        those are being driven to right now. Zero is how the mission ends."""
        held = int(self.instance.a.any(axis=0).sum()) if self.instance.n_subareas else 0
        return held + len(self.pins)

    @property
    def ok(self) -> bool:
        return self.report.ok


def dump_solve(out: SolveOutputs, path: str) -> None:
    """Save what a solve saw, for diagnosing a partition after the run.

    ``occupancy``/``terrain`` are the planner's grid; ``a`` is ``a_rh`` over
    ``subarea_ids``; ``nodes`` and ``d`` are the instance's; ``served`` lists each
    robot's route.
    """
    import os

    inst = out.instance
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(
        path,
        occupancy=inst.grid.occupancy,
        terrain=inst.grid.terrain,
        robots=np.array(inst.robots),
        subarea_ids=np.array([s.id for s in inst.subareas], dtype=int),
        subarea_cells=np.array([s.cells for s in inst.subareas], dtype=int).reshape(-1, 4),
        unknown_cells=np.array([s.unknown_cells for s in inst.subareas], dtype=int),
        a=inst.a,
        nodes=np.array(inst.nodes, dtype=int).reshape(-1, 2),
        d=inst.d,
        valid=np.array(out.report.ok),
        served=np.array(
            [",".join(str(i) for i in p.subarea_ids) for p in out.paths.values()]
        ),
    )


def instance_config(
    *,
    block_m: float,
    min_unknown_cells: int,
    clearance_m: float,
    require_frontier: bool,
    k_sweep: float,
    optimistic_unknown: bool,
    snap_radius_cells: int,
    clearance_slack_m: float = 0.0,
) -> InstanceConfig:
    """The partition and instance config, shared by :func:`solve_once` and the
    pricer so they derive the same nodes and masks.
    """
    return InstanceConfig(
        k_sweep=k_sweep,
        optimistic_unknown=optimistic_unknown,
        snap_radius_cells=snap_radius_cells,
        clearance_slack_m=clearance_slack_m,
        partition=PartitionConfig(
            block_m=block_m,
            min_unknown_cells=min_unknown_cells,
            clearance_m=clearance_m,
            require_frontier=require_frontier,
        ),
    )


def pricing_extras(
    snap: PricedMap | None, pricer: BackgroundPricer | None
) -> dict[str, float | int | bool]:
    """What ``PlanStats.extra`` reports about the map the solve used.
    ``pricing_lag_s`` is how much older the solved map is than the newest one.
    """
    if snap is None or pricer is None:
        return {"pricing": "inline"}
    return {
        "pricing_revision": snap.revision,
        "pricing_lag_s": round(snap.lag_s(pricer.newest_submitted_at), 4),
        "pricing_stale": bool(pricer.stale),
        "pricing_compute_s": round(snap.compute_s, 4),
        "pricing_fields": snap.fields_computed,
        "pricing_coalesced": pricer.stats.coalesced,
        "pricing_failures": pricer.stats.failures,
    }


@dataclass(frozen=True)
class PinnedLeg:
    """A committed first stop: the leg in flight, and what it still costs."""

    subarea: Subarea
    leg: routes.Leg
    time_s: float
    """Drive the rest of the leg, plus ``τ_rh``."""
    energy_wh: float


def pin_state(
    state: SimState,
    pins: Mapping[str, Subarea],
    fleet: Fleet,
    resolution: float,
    geom,
    k_sweep: float = 1.0,
) -> SimState:
    """The fleet as it will be once each pinned robot has served its pin.

    The pinned subarea leaves ``H`` and the robot's route starts at its
    representative, with the energy for that leg already spent. Remaining time
    is not carried.
    """
    robots = dict(state.robots)
    for rid, sub in pins.items():
        obs = robots[rid]
        spec = fleet.spec(rid)
        x, y = geom.cell_to_world(*sub.rep_cell)
        straight = float(np.hypot(x - obs.pose[0], y - obs.pose[1]))
        tau = spec.sweep_time(sub.unknown_cells, resolution, k_sweep)
        spent = (
            spec.travel_energy_per_m * straight * PIN_DETOUR
            + spec.energy_for(spec.model_speed * tau, tau)
        )
        robots[rid] = replace(
            obs,
            pose=(x, y, obs.pose[2]),
            energy_remaining=max(0.0, obs.energy_remaining - spent),
        )
    return replace(state, robots=robots)


def _pinned_leg(instance, robot: str, pose, sub: Subarea, snap_radius: int) -> PinnedLeg:
    mask = routes.robot_mask(instance, robot)
    start = instance.grid.geom.world_to_cell(pose[0], pose[1])
    start = graph.nearest_allowed(mask, start, snap_radius) or start
    leg = routes.leg_between(
        instance, robot, start, sub.rep_cell, subarea_id=sub.id, mask=mask
    )
    spec = instance.spec(robot)
    tau = spec.sweep_time(sub.unknown_cells, instance.resolution, instance.k_sweep)
    dist = leg.distance if np.isfinite(leg.distance) else 0.0
    return PinnedLeg(
        subarea=sub,
        leg=leg,
        time_s=dist / spec.model_speed + tau,
        energy_wh=spec.travel_energy_per_m * dist + spec.energy_for(spec.model_speed * tau, tau),
    )


def solve_once(inputs: SolveInputs) -> SolveOutputs:
    """Partition, build the instance, derive budgets, solve, validate, resolve
    geometry. Pure: no ``self``, no ``rclpy``, no clock but ``time.perf_counter``.
    """
    if inputs.block_m < MIN_BLOCK_M:
        raise ValueError(
            f"block_m {inputs.block_m} is below MIN_BLOCK_M {MIN_BLOCK_M}: on a "
            "200x200 grid that is ~9 s per robot of distance building, which "
            "looks like a hang rather than a parameter choice"
        )

    config = instance_config(
        block_m=inputs.block_m,
        min_unknown_cells=inputs.min_unknown_cells,
        clearance_m=inputs.clearance_m,
        require_frontier=inputs.require_frontier,
        k_sweep=inputs.k_sweep,
        optimistic_unknown=inputs.optimistic_unknown,
        clearance_slack_m=inputs.clearance_slack_m,
        snap_radius_cells=inputs.snap_radius_cells,
    )

    t0 = time.perf_counter()
    subareas = [
        s for s in partition(inputs.grid, config.partition)
        if s.id not in inputs.exclude_subareas
    ]
    by_id = {s.id: s for s in subareas}
    pins = {
        rid: by_id[sid]
        for rid, sid in inputs.pins.items()
        if sid in by_id and rid in inputs.state.robots
    }
    pinned_ids = {sub.id for sub in pins.values()}
    open_subareas = [s for s in subareas if s.id not in pinned_ids]
    state = pin_state(
        inputs.state,
        pins,
        inputs.fleet,
        inputs.grid.resolution,
        inputs.grid.geom,
        inputs.k_sweep,
    )
    partition_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    instance = instance_mod.from_observation(
        inputs.grid,
        inputs.fleet,
        inputs.base,
        state,
        subareas=open_subareas,
        config=config,
        caches=inputs.caches,
    )
    distance_s = time.perf_counter() - t0

    # Budgets are derived from the greedy plan's mission energy, not the YAML
    # capacity.
    t0 = time.perf_counter()
    if inputs.budget_factor > 0:
        instance, baseline, refs = greedy.calibrate(
            instance, factor=inputs.budget_factor, scale=inputs.budget_scale
        )
    else:
        baseline = greedy.solve(instance)
        refs = metrics.References.from_solution(baseline.solution)
    build_s = time.perf_counter() - t0

    # The plan in force, costed on this instance with these references.
    carried = owners = None
    free: frozenset[str] = frozenset()
    if inputs.previous:
        carried = carry.carry_over(instance, inputs.previous)
        owners = carry.previous_owner(instance, inputs.previous)
        # Robots with nothing left in the plan in force (and no pin): handing
        # them work is the rebalancing stickiness must not price.
        free = frozenset(
            rid for rid in instance.robots
            if rid not in pins and not any(r == rid for r in owners.values())
        )
    config_alns = alns.ALNSConfig(
        alpha=inputs.alpha, big_m=inputs.big_m, stickiness=inputs.stickiness
    )

    def scored(sol) -> float:
        value = metrics.search_cost(
            sol, refs, alpha=config_alns.alpha, beta=config_alns.beta,
            big_m=config_alns.big_m,
        )
        if owners and config_alns.stickiness > 0:
            value += config_alns.stickiness * metrics.reassignment(sol, owners, free)
        return value

    warm = baseline.solution
    if carried is not None and scored(carried) <= scored(baseline.solution):
        warm = carried

    t0 = time.perf_counter()
    if inputs.solver == "greedy":
        result = baseline
    else:
        result = alns.solve(
            instance,
            refs=refs,
            deadline_s=inputs.deadline_s,
            seed=inputs.seed,
            warm_start=warm,
            cancel=inputs.cancel,
            config=config_alns,
            prev_owner=owners,
            free_robots=free,
        )
    if inputs.debug_delay_s > 0:
        time.sleep(inputs.debug_delay_s)
    solve_s = time.perf_counter() - t0

    # Hysteresis: the new plan must beat the carried one by more than δ.
    solution = result.solution
    extra = result.stats.extra
    extra["warm_start"] = "carried" if warm is carried and carried is not None else "greedy"
    if carried is not None:
        new_obj = metrics.objective(solution, refs, alpha=inputs.alpha, big_m=inputs.big_m)
        old_obj = metrics.objective(carried, refs, alpha=inputs.alpha, big_m=inputs.big_m)
        gain = (old_obj - new_obj) / old_obj if old_obj > 0 else 0.0
        extra["hysteresis_gain"] = round(gain, 5)
        extra["carried_objective"] = round(old_obj, 6)
        kept = solution is not carried and gain <= inputs.hysteresis
        if kept:
            solution = carried
        extra["hysteresis_kept"] = bool(kept or solution is carried)
        extra["reassignment"] = round(metrics.reassignment(solution, owners, free), 4)
        extra["free_robots"] = ",".join(sorted(free))

    t0 = time.perf_counter()
    report = validate.validate(solution)
    validate_s = time.perf_counter() - t0

    paths = (
        routes.fleet_paths(instance, solution) if report.ok else {}
    )
    pinned: dict[str, PinnedLeg] = {}
    if report.ok:
        for rid, sub in pins.items():
            pinned[rid] = _pinned_leg(
                instance,
                rid,
                inputs.state.robots[rid].pose,
                sub,
                inputs.snap_radius_cells,
            )
            paths[rid] = routes.RoutePath(
                robot=rid, legs=(pinned[rid].leg, *paths[rid].legs)
            )
    # No leg may end inside Nav2's lethal band.
    goals_moved = 0
    for rid in list(paths):
        paths[rid], k = routes.nav_safe_goals(instance, paths[rid])
        goals_moved += k
    extra["nav_goals_moved"] = goals_moved

    blocks = (0, 0)
    if subareas:
        blocks = (
            max(s.block[0] for s in subareas) + 1,
            max(s.block[1] for s in subareas) + 1,
        )

    return SolveOutputs(
        instance=instance,
        solution=solution,
        stats=result.stats,
        refs=refs,
        report=report,
        paths=paths,
        subareas=subareas,
        partition_s=partition_s,
        distance_s=distance_s,
        build_s=build_s,
        solve_s=solve_s,
        validate_s=validate_s,
        blocks=blocks,
        pins=pinned,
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
    from std_srvs.srv import Trigger

    from diagnostic_msgs.msg import KeyValue
    from mrexp_msgs.msg import Event, PlanStats, RobotState, RoutePlan, SubareaArray
    from mrexp_planner import conversions as cv

    class PlannerNode(Node):
        """One per fleet: the objective is a min-max over robots."""

        def __init__(self) -> None:
            super().__init__("planner_node")

            self.declare_parameter("world", "world_a")
            self.declare_parameter("fleet", "hetero")
            self.declare_parameter("map_source", "truth")
            self.declare_parameter("block_m", 4.0)
            self.declare_parameter("min_unknown_cells", 1)
            # Clearance representatives are chosen for. < 0: the fleet's largest
            # inscribed radius. 0 puts representatives against walls.
            self.declare_parameter("clearance_m", -1.0)
            self.declare_parameter("require_frontier", False)
            self.declare_parameter("k_sweep", 1.0)
            self.declare_parameter("optimistic_unknown", True)
            # Cells of inflation forgiven on a SLAM grid (walls map thicker).
            # Ignored at map_source=truth.
            self.declare_parameter("slam_clearance_slack_cells", 2)
            # 5.6: cells a robot's body has occupied are free on the planner's
            # SLAM grid (build_grid's `swept`). Ignored at map_source=truth.
            self.declare_parameter("carve_swept", True)
            self.declare_parameter("snap_radius_cells", 40)
            self.declare_parameter("solver", "alns")
            self.declare_parameter("deadline_s", 0.25)
            self.declare_parameter("seed", 0)
            self.declare_parameter("alpha", metrics.DEFAULT_ALPHA)
            self.declare_parameter("budget_factor", 1.3)
            self.declare_parameter("budget_scale", "solo")
            self.declare_parameter("solve_once", True)
            self.declare_parameter("replan_on_reserve", False)
            self.declare_parameter("require_nav_ready", True)
            # map_source=slam: also wait for every robot's own SLAM map (/<id>/map).
            self.declare_parameter("require_robot_maps", True)
            self.declare_parameter("readiness_timeout_s", 180.0)
            self.declare_parameter("readiness_grace_s", 5.0)
            self.declare_parameter("readiness_period", 1.0)
            self.declare_parameter("state_stale_s", 10.0)
            self.declare_parameter("exit_on_timeout", False)
            self.declare_parameter("dock_yaw", True)
            # Price new maps in a worker process; the solve uses the last priced one.
            # False: distances are built inside the solve.
            self.declare_parameter("background_pricing", True)
            # The solve runs on a worker thread; this timer collects it, polls the
            # pricer and enforces the cycle deadline.
            self.declare_parameter("tick_period", 0.05)
            # Deadline for the whole replan; the ALNS budget `deadline_s` is inside
            # it.
            self.declare_parameter("cycle_deadline_s", 0.5)
            # Test hook: every solve after the first sleeps this long, uncancellably.
            self.declare_parameter("debug_solve_delay_s", 0.0)
            # Non-empty: every completed solve's grid, subareas and a_rh go to
            # <dir>/solve_<seq>.npz (dump_solve). The recorder keeps no maps, and
            # a SLAM-mode partition cannot be reconstructed after the run.
            self.declare_parameter("debug_dump_dir", "")
            # 5.4, event-triggered replanning; active when solve_once is false.
            self.declare_parameter("replan_triggers", list(DEFAULT_TRIGGERS))
            self.declare_parameter("replan_min_interval_s", 0.5)
            # A safety net for a lost event, not the loop: 15 s replanned so
            # often in the first hetero run that it preempted more legs than
            # every event put together.
            self.declare_parameter("replan_period_s", 60.0)
            self.declare_parameter("pricing_wait_s", 1.0)
            # map_source=slam: a priced map differing from the last solved one
            # by at least this many cells raises map_delta (2 m^2 at 0.1 m).
            self.declare_parameter("map_delta_cells", 200)
            # Commit horizon: a robot keeps the subarea it is driving to for this long
            # after starting the leg, or until done. 0 disables pinning.
            self.declare_parameter("t_commit_s", 30.0)
            # λ prices reassigning subareas inside the search; δ is the relative
            # improvement a new plan needs over the carried one.
            self.declare_parameter("stickiness", 0.1)
            self.declare_parameter("hysteresis", 0.02)
            # Abandon a subarea after this many route_blocked legs. 0: no cap.
            self.declare_parameter("max_blocked_attempts", 3)
            # Per-robot battery override, "husky=2.6,turtlebot=0.21" (Wh).
            self.declare_parameter("battery_wh", "")

            self.world = WorldSpec.load(str(self.get_parameter("world").value))
            self.fleet = Fleet.load(str(self.get_parameter("fleet").value)).with_capacities(
                parse_capacities(str(self.get_parameter("battery_wh").value))
            )
            clearance = float(self.get_parameter("clearance_m").value)
            self.clearance_m = (
                clearance
                if clearance >= 0
                else max(self.fleet.spec(r).body.inscribed_radius for r in self.fleet.ids)
            )
            # Import scipy's csgraph now so the first solve doesn't pay for it.
            from mrexp_core.world import graph as _graph

            _graph.have_csgraph()
            self.map_source = str(self.get_parameter("map_source").value)
            self.swept: np.ndarray | None = (
                np.zeros(self.world.geometry.shape, dtype=bool)
                if self.map_source == "slam"
                and bool(self.get_parameter("carve_swept").value)
                else None
            )
            self.clearance_slack_m = (
                int(self.get_parameter("slam_clearance_slack_cells").value)
                * self.world.geometry.resolution
                if self.map_source == "slam"
                else 0.0
            )
            self.require_nav_ready = bool(
                self.get_parameter("require_nav_ready").value
            )
            self.state_stale_s = float(self.get_parameter("state_stale_s").value)
            self.require_robot_maps = self.map_source == "slam" and bool(
                self.get_parameter("require_robot_maps").value
            )
            self.robot_maps_seen: set[str] = set()
            self.readiness_timeout_s = float(
                self.get_parameter("readiness_timeout_s").value
            )
            self.readiness_grace_s = float(
                self.get_parameter("readiness_grace_s").value
            )
            self.solve_once_only = bool(self.get_parameter("solve_once").value)
            self.replan_on_reserve = bool(
                self.get_parameter("replan_on_reserve").value
            )

            block_m = float(self.get_parameter("block_m").value)
            if block_m < MIN_BLOCK_M:
                raise SystemExit(
                    f"planner_node: block_m {block_m} is below {MIN_BLOCK_M}; see "
                    "docs/model.md on the distance-matrix cost"
                )

            self.states: dict[str, RobotState] = {}
            self.state_at: dict[str, float] = {}
            self._target_since: dict[str, tuple[int, float]] = {}
            self._routes_in_force: dict[str, tuple[int, ...]] = {}
            """The plan in force as robot -> subarea ids, for carry-over."""
            """Per robot, ``(subarea id, sim time it became the target)``."""
            self.events: list[str] = []
            self.merged: Grid | None = None
            self._warned_merged_geom = False
            self.plan_id = 0
            self.replans = 0
            self.solved = False
            self.plan_in_force = 0
            """The id of the last accepted plan; 0 before the first. A
            deadline miss or a refusal leaves it -- and the plan -- in force."""
            self.deadline_misses = 0
            self.worker = SolveWorker(solve_once)
            get = self.get_parameter
            self.policy = ReplanPolicy(
                triggers=[t for t in get("replan_triggers").value if t],
                min_interval_s=float(get("replan_min_interval_s").value),
                period_s=(
                    0.0 if self.solve_once_only else float(get("replan_period_s").value)
                ),
                pricing_wait_s=float(get("pricing_wait_s").value),
            )
            self.map_delta_threshold = int(get("map_delta_cells").value)
            self._gate_open = False
            self.retired: set[int] = set()
            """Subareas the executors reported done; left out of every later solve."""
            self.blocked_counts: dict[int, int] = {}
            self.abandoned: set[int] = set()
            """Subareas given up after ``max_blocked_attempts`` blocked legs.
            Excluded like :attr:`retired`, but kept apart from it: truth-mode
            coverage reveals retired subareas, and these were never seen."""
            self.max_blocked = int(self.get_parameter("max_blocked_attempts").value)
            self._subarea_cells: dict[int, tuple[int, int, int, int]] = {}
            self.mission_complete = False
            self._solved_occ = None  # occupancy of the grid the last solve used
            self._checked_revision = 0
            self._first_clock: float | None = None
            self._clock_moved = False
            self._ready_since: float | None = None
            self._started = time.monotonic()
            self._caches = {
                rid: DistanceCache(self.world.geometry.resolution)
                for rid in self.fleet.ids
            }
            self.pricer: BackgroundPricer | None = None
            self._snap: PricedMap | None = None
            if bool(self.get_parameter("background_pricing").value):
                get = self.get_parameter
                self.pricer = BackgroundPricer(
                    self.fleet,
                    tuple(self.world.base),
                    instance_config(
                        block_m=block_m,
                        min_unknown_cells=int(get("min_unknown_cells").value),
                        clearance_m=self.clearance_m,
                        require_frontier=bool(get("require_frontier").value),
                        k_sweep=float(get("k_sweep").value),
                        optimistic_unknown=bool(get("optimistic_unknown").value),
                        snap_radius_cells=int(get("snap_radius_cells").value),
                        clearance_slack_m=self.clearance_slack_m,
                    ),
                    self.world.geometry.resolution,
                    mode="process",
                )
                if self.map_source == "truth":
                    # The truth map never changes: price it once, now.
                    self.pricer.submit(build_grid(self.world, map_source="truth")[1])

            latched = QoSProfile(
                depth=1,
                history=QoSHistoryPolicy.KEEP_LAST,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            )
            self._plan_pubs = {
                rid: self.create_publisher(RoutePlan, f"/{rid}/route_plan", latched)
                for rid in self.fleet.ids
            }
            self._subarea_pub = self.create_publisher(
                SubareaArray, "/mrexp/subareas", latched
            )
            self._stats_pub = self.create_publisher(
                PlanStats, "/mrexp/plan_stats", latched
            )

            for rid in self.fleet.ids:
                self.create_subscription(
                    RobotState,
                    f"/{rid}/robot_state",
                    lambda msg, r=rid: self._on_state(r, msg),
                    10,
                )
            self.create_subscription(Event, "/mrexp/events", self._on_event, 50)
            # map_merge publishes latched; a VOLATILE subscriber connects but
            # misses the map already published, which looks like a dead merger.
            self.create_subscription(OccupancyGrid, "/map", self._on_map, latched)
            if self.require_robot_maps:
                for rid in self.fleet.ids:
                    self.create_subscription(
                        OccupancyGrid,
                        f"/{rid}/map",
                        lambda _msg, r=rid: self.robot_maps_seen.add(r),
                        latched,
                    )

            self.create_service(Trigger, "/mrexp/replan", self._on_replan)
            self.create_timer(float(self.get_parameter("tick_period").value), self._tick)
            self.create_timer(
                float(self.get_parameter("readiness_period").value), self._check_ready
            )

            self.get_logger().info(
                f"planner_node: world {self.world.name}, fleet {self.fleet.name} "
                f"({', '.join(self.fleet.ids)}), map_source {self.map_source}, "
                f"block_m {block_m}, solver "
                f"{self.get_parameter('solver').value}, deadline "
                f"{self.get_parameter('deadline_s').value} s"
            )

        def _now(self) -> float:
            return self.get_clock().now().nanoseconds / 1e9

        def _poll_pricer(self) -> None:
            if self.pricer.poll():
                snap = self.pricer.snapshot()
                self.get_logger().debug(
                    f"priced map revision {snap.revision}: {snap.fields_computed} "
                    f"fields in {snap.compute_s * 1e3:.0f} ms"
                )
            if self.pricer.stats.failures and not getattr(self, "_warned_pricing", False):
                self._warned_pricing = True
                self.get_logger().error(
                    f"background pricing failed: {self.pricer.stats.last_error}; "
                    "solving on the last priced map"
                )

        def _inputs(self, state: SimState) -> SolveInputs | None:
            """Inputs for one solve, or ``None`` if no map is priced yet.

            Everything handed over belongs to the worker thread: grids are fresh or
            immutable, and the caches are forks of the pricer's.
            """
            truth, grid = build_grid(
                self.world, map_source=self.map_source, merged=self.merged,
                swept=self._swept_copy(),
            )
            caches = self._caches
            self._snap = None
            if self.pricer is not None:
                # The last *priced* map, not the newest: its distances are
                # complete, so the solve builds no field but the robots' own.
                snap = self.pricer.snapshot()
                if snap is None:
                    return None  # the caller queues; never block the executor
                grid, self._snap = snap.grid, snap
                caches = {rid: c.fork() for rid, c in snap.caches.items()}
            get = self.get_parameter
            return SolveInputs(
                grid=grid,
                truth=truth,
                fleet=self.fleet,
                base=tuple(self.world.base),
                state=state,
                block_m=float(get("block_m").value),
                min_unknown_cells=int(get("min_unknown_cells").value),
                clearance_m=self.clearance_m,
                require_frontier=bool(get("require_frontier").value),
                k_sweep=float(get("k_sweep").value),
                optimistic_unknown=bool(get("optimistic_unknown").value),
                clearance_slack_m=self.clearance_slack_m,
                snap_radius_cells=int(get("snap_radius_cells").value),
                solver=str(get("solver").value),
                deadline_s=float(get("deadline_s").value),
                seed=int(get("seed").value),
                alpha=float(get("alpha").value),
                budget_factor=float(get("budget_factor").value),
                budget_scale=str(get("budget_scale").value),
                caches=caches,
                debug_delay_s=(
                    float(get("debug_solve_delay_s").value) if self.solved else 0.0
                ),
            )

        def _on_state(self, robot_id: str, msg: RobotState) -> None:
            self.states[robot_id] = msg
            self.state_at[robot_id] = self._now()
            if self.swept is not None and msg.pose_valid and robot_id in self.fleet.ids:
                stamp_swept(
                    self.swept, self.world.geometry,
                    msg.pose.position.x, msg.pose.position.y,
                    self.fleet.spec(robot_id).body.inscribed_radius,
                )
            sid = int(msg.current_subarea_id)
            if self._target_since.get(robot_id, (None,))[0] != sid:
                self._target_since[robot_id] = (sid, self._now())

        def _pins(self) -> dict[str, int]:
            """Robot -> the subarea it must keep as its first stop.

            Pinned while driving a subarea leg started less than ``t_commit_s``
            ago that nobody has finished yet.
            """
            t_commit = float(self.get_parameter("t_commit_s").value)
            if t_commit <= 0:
                return {}
            now = self._now()
            pins: dict[str, int] = {}
            for rid, msg in self.states.items():
                sid = int(msg.current_subarea_id)
                if (
                    msg.mode != RobotState.MODE_ROUTE_ACTIVE
                    or not msg.has_goal
                    or sid < 0
                    or sid in self.retired
                    or sid in self.abandoned
                ):
                    continue
                since = self._target_since.get(rid, (sid, now))[1]
                if now - since <= t_commit:
                    pins[rid] = sid
            return pins

        def _on_event(self, msg: Event) -> None:
            token = msg.event
            self.events.append(token)
            if token.startswith("subarea_done:"):
                self._retire(token)
            elif token.startswith("route_blocked:"):
                self._note_blocked(token)
            if self.solve_once_only:
                # One solve, plus the opt-in reserve replan.
                if token.startswith("reserve_hit:") and self.replan_on_reserve:
                    self.get_logger().warning(f"{token}: replanning")
                    self._trigger(token, sim_time=msg.sim_time_s)
                return
            if self.policy.on_event(token, sim_time=msg.sim_time_s):
                self.get_logger().info(f"trigger: {token}")
                self._maybe_start()

        def _retire(self, token: str) -> None:
            try:
                sid = int(token.split(":", 1)[1])
            except (IndexError, ValueError):
                self.get_logger().warning(f"malformed {token!r}")
                return
            if sid not in self.retired:
                self.retired.add(sid)
                self.get_logger().info(
                    f"subarea {sid} done; {len(self.retired)} retired"
                )

        def _note_blocked(self, token: str) -> None:
            """Count a blocked leg against the subarea the robot was driving to.
            A blocked homeward leg (-1) is not counted.
            """
            if self.max_blocked <= 0:
                return
            robot = token.split(":", 1)[1] if ":" in token else ""
            msg = self.states.get(robot)
            sid = -1 if msg is None else int(msg.current_subarea_id)
            if sid < 0 or sid in self.retired or sid in self.abandoned:
                return
            n = self.blocked_counts.get(sid, 0) + 1
            self.blocked_counts[sid] = n
            if n >= self.max_blocked:
                self.abandoned.add(sid)
                self.get_logger().warning(
                    f"subarea {sid} abandoned: {n} blocked legs (last {robot}); "
                    "it is left out of later plans and not counted as explored"
                )
            else:
                self.get_logger().info(
                    f"subarea {sid}: blocked leg {n}/{self.max_blocked} ({robot})"
                )

        def _progress_grid(self, grid: Grid, truth: Grid) -> Grid:
            """Truth mode's record of what has been explored: retired subareas revealed
            from the ground truth. In slam mode returns the map unchanged.
            """
            if self.map_source != "truth" or not self.retired:
                return grid
            out = grid.copy()
            for sid in self.retired:
                cells = self._subarea_cells.get(sid)
                if cells is None:
                    continue
                ix0, iy0, ix1, iy1 = cells
                out.occupancy[iy0:iy1 + 1, ix0:ix1 + 1] = truth.occupancy[
                    iy0:iy1 + 1, ix0:ix1 + 1
                ]
            return out

        def _on_map(self, msg: OccupancyGrid) -> None:
            """Keep the merged map, reprojected onto the world's lattice if needed."""
            try:
                received = cv.grid_from_msg(msg)
                world = self.world.geometry
                if not received.geom.same_lattice(world) and not self._warned_merged_geom:
                    self._warned_merged_geom = True
                    self.get_logger().warning(
                        f"/map arrives as {received.geom.shape} at "
                        f"({received.geom.origin_x:g}, {received.geom.origin_y:g}), "
                        f"not on the world's {world.shape} lattice; reprojecting "
                        "it. Pass map_merge the world `extent` (bringup does) "
                        "so Nav2's costmap covers the whole world too."
                    )
                self.merged = received.reprojected(world)
                if self.pricer is not None and self.map_source == "slam":
                    self.pricer.submit(
                        build_grid(
                            self.world, map_source="slam", merged=self.merged,
                            swept=self._swept_copy(),
                        )[1]
                    )
            except Exception as exc:  # pragma: no cover - malformed map
                self.get_logger().warning(f"/map ignored: {exc}")

        def _swept_copy(self) -> np.ndarray | None:
            """A snapshot of the swept mask: the grid built from it goes to
            another thread (the solve) or process (the pricer)."""
            return None if self.swept is None else self.swept.copy()

        def _coverage_slam(self, truth: Grid) -> float:
            """The merged map's coverage against the ground truth."""
            if self.merged is None:
                return 0.0
            return self.merged.coverage(truth)

        def _on_replan(self, _request, response):
            """Start (or queue) a replan and answer at once. The outcome arrives on
            ``/mrexp/plan_stats``.
            """
            ok, detail = self._trigger("service")
            response.success = ok
            response.message = detail
            return response

        def _check_ready(self) -> None:
            if self.solved and self.solve_once_only:
                return
            if self._gate_open and (
                self.solved or self.worker.busy or self.policy.pending is not None
            ):
                return  # the gate has done its job; events drive replans now

            now = self._now()
            if self._first_clock is None:
                self._first_clock = now
            elif now > self._first_clock:
                self._clock_moved = True

            missing = [rid for rid in self.fleet.ids if rid not in self.states]
            stale = [
                rid
                for rid in self.fleet.ids
                if rid in self.state_at
                and now - self.state_at[rid] > self.state_stale_s
            ]
            not_ready = [
                rid
                for rid in self.fleet.ids
                if self.require_nav_ready
                and rid in self.states
                and not self.states[rid].nav_ready
            ]
            # Don't solve on a RobotState that has no valid energy yet.
            no_energy = [
                rid
                for rid in self.fleet.ids
                if rid in self.states
                and not (self.states[rid].energy_valid and self.states[rid].pose_valid)
            ]
            no_map = self.map_source == "slam" and self.merged is None
            no_robot_map = (
                sorted(set(self.fleet.ids) - self.robot_maps_seen)
                if self.require_robot_maps
                else []
            )

            reasons: list[str] = []
            if not self._clock_moved:
                reasons.append("the sim clock has not advanced (/clock)")
            if missing:
                reasons.append("no RobotState from " + ", ".join(sorted(missing)))
            if stale:
                reasons.append(
                    f"RobotState older than {self.state_stale_s:.0f} s from "
                    + ", ".join(sorted(stale))
                )
            if not_ready:
                reasons.append(
                    "not nav_ready: "
                    + ", ".join(
                        f"{rid} ({self.states[rid].nav_status})"
                        for rid in sorted(not_ready)
                    )
                )
            if no_energy:
                reasons.append(
                    "no pose or energy reading yet from " + ", ".join(sorted(no_energy))
                )
            if no_map:
                reasons.append("no /map yet (map_source=slam)")
            if no_robot_map:
                reasons.append(
                    "no SLAM map yet from " + ", ".join(no_robot_map)
                    + " (/<id>/map; is its slam_toolbox active?)"
                )

            if reasons:
                self._ready_since = None
                if time.monotonic() - self._started > self.readiness_timeout_s:
                    self._on_timeout(reasons)
                else:
                    self.get_logger().info("waiting: " + "; ".join(reasons))
                return

            if self._ready_since is None:
                self._ready_since = now
                self.get_logger().info(
                    f"all robots ready; solving in {self.readiness_grace_s:.0f} s"
                )
                return
            if now - self._ready_since < self.readiness_grace_s:
                return

            self._gate_open = True
            self._trigger("readiness gate")

        def _on_timeout(self, reasons: Sequence[str]) -> None:
            text = "; ".join(reasons)
            self.get_logger().error(f"readiness timed out: {text}")
            stats = PlanStats()
            stats.header.stamp = self.get_clock().now().to_msg()
            stats.status = "not_ready"
            stats.accepted = False
            stats.reject_reason = "not_ready"
            stats.valid = False
            stats.sim_time_s = self._now()
            self._stats_pub.publish(stats)
            self._started = time.monotonic()  # keep waiting, and say so again
            if bool(self.get_parameter("exit_on_timeout").value):
                raise SystemExit(f"planner_node: {text}")

        def _tick(self) -> None:
            """Collect the solve, enforce its deadline, poll the pricer."""
            if self.pricer is not None:
                self._poll_pricer()
                self._check_map_delta()
            if self.worker.check_deadline():
                self._on_deadline_miss()
            done = self.worker.poll()
            if done is not None:
                self._on_completed(done)
            self._maybe_start()

        def _check_map_delta(self) -> None:
            """map_delta, raised when a *priced* map differs enough from the
            last solved one -- priced, because a replan before its distances
            exist would just solve the old snapshot again."""
            if self.solve_once_only or self.map_source != "slam" or self._solved_occ is None:
                return
            snap = self.pricer.snapshot()
            if snap is None or snap.revision == self._checked_revision:
                return
            self._checked_revision = snap.revision
            changed = map_delta_cells(self._solved_occ, snap.grid.occupancy)
            if changed >= self.map_delta_threshold:
                self.get_logger().info(f"trigger: map_delta ({changed} cells)")
                self.policy.request(f"map_delta:{changed}")

        def _trigger(
            self, reason: str, *, sim_time: float | None = None
        ) -> tuple[bool, str]:
            """Ask for a solve now; it starts if the policy allows, else queues."""
            self.policy.request(reason, sim_time=sim_time)
            seq = self._maybe_start()
            if seq is not None:
                return True, f"solve {seq} started ({reason})"
            why = "a solve is running" if self.worker.busy else "rate limit or map pricing"
            return True, f"queued ({reason}): {why}"

        def _maybe_start(self) -> int | None:
            if not self._gate_open:
                return None  # nothing before the readiness gate opens
            due = self.policy.due(
                busy=self.worker.busy,
                pricing_stale=bool(self.pricer is not None and self.pricer.stale),
                work_left=self.solved and not self.mission_complete,
            )
            if due is None:
                return None
            return self._start_solve(due)

        def _start_solve(self, due: Pending) -> int | None:
            """Build the inputs on this thread and start the worker on them.
            Only called by :meth:`_maybe_start`.
            """
            trigger = due.reason
            try:
                state = cv.sim_state(
                    {rid: self.states[rid] for rid in self.fleet.ids},
                    time=self._now(),
                    coverage=0.0,
                    known_cells=0,
                    events=tuple(self.events),
                    require=self.fleet.ids,
                )
            except KeyError as exc:
                self.get_logger().error(f"cannot solve ({trigger}): {exc}")
                return None

            inputs = self._inputs(state)
            if inputs is None:
                self.policy.requeue(due)
                self.get_logger().info(
                    f"queued ({trigger}): waiting for the first priced map"
                )
                return None
            inputs = replace(
                inputs,
                exclude_subareas=frozenset(self.retired | self.abandoned),
                pins=self._pins() if self.plan_in_force else {},
                previous=dict(self._routes_in_force) if self.plan_in_force else {},
                stickiness=float(self.get_parameter("stickiness").value),
                hysteresis=float(self.get_parameter("hysteresis").value),
            )

            self.events.clear()
            self._solved_occ = inputs.grid.occupancy.copy()
            if self._snap is not None:
                self._checked_revision = self._snap.revision
            coverage_truth = self._progress_grid(inputs.grid, inputs.truth).coverage(
                inputs.truth
            )
            coverage_slam = self._coverage_slam(inputs.truth)
            energy = ", ".join(
                f"{rid} {obs.energy_remaining:.1f} Wh"
                + ("" if self.states[rid].energy_valid else " (INVALID)")
                for rid, obs in state.robots.items()
            )
            self.get_logger().info(
                f"solving ({trigger}): coverage truth {coverage_truth:.3f}, "
                f"slam {coverage_slam:.3f}, "
                f"unknown {int(inputs.grid.unknown_mask().sum())} cells; {energy}"
            )
            # The cold start has no previous plan to keep, so no deadline: a
            # late first plan beats robots standing still.
            deadline = (
                float(self.get_parameter("cycle_deadline_s").value)
                if self.plan_in_force
                else None
            )
            seq = self.worker.start(
                inputs,
                deadline_s=deadline,
                tag=trigger,
                context={
                    "coverage_truth": coverage_truth,
                    "coverage_slam": coverage_slam,
                    "snap": self._snap,
                    "due": due,
                },
            )
            self.policy.started()
            return seq

        def _on_deadline_miss(self) -> None:
            """Deadline miss: keep the previous plan and report it."""
            self.deadline_misses += 1
            elapsed = self.worker.elapsed()
            deadline = float(self.get_parameter("cycle_deadline_s").value)
            self.get_logger().warning(
                f"deadline miss: solve running {elapsed * 1e3:.0f} ms against "
                f"{deadline * 1e3:.0f} ms; plan {self.plan_in_force} stays in "
                f"force ({self.deadline_misses} misses so far)"
            )
            stats = PlanStats()
            stats.header.stamp = self.get_clock().now().to_msg()
            stats.header.frame_id = "map"
            stats.sim_time_s = self._now()
            stats.solver = str(self.get_parameter("solver").value)
            stats.status = "deadline_miss"
            stats.deadline_s = float(self.get_parameter("deadline_s").value)
            stats.deadline_hit = True
            stats.wall_s = float(elapsed)
            stats.accepted = False
            stats.reject_reason = "deadline_miss"
            stats.plan_id = self.plan_in_force
            stats.deadline_misses = self.deadline_misses
            stats.replans = self.replans
            stats.extra = [KeyValue(key="cycle_deadline_s", value=repr(deadline))]
            self._stats_pub.publish(stats)

        def _on_completed(self, done: Completed) -> None:
            ctx = done.context
            coverage_truth = ctx["coverage_truth"]
            coverage_slam = ctx["coverage_slam"]

            if done.error is not None:
                # A solve that raises must still publish, so the failure is visible.
                exc = done.error
                detail = f"solve failed: {type(exc).__name__}: {exc}"
                self.get_logger().error(detail)
                stats = PlanStats()
                stats.header.stamp = self.get_clock().now().to_msg()
                stats.header.frame_id = "map"
                stats.sim_time_s = self._now()
                stats.solver = str(self.get_parameter("solver").value)
                stats.status = "error"
                stats.accepted = False
                stats.reject_reason = "error"
                stats.valid = False
                stats.wall_s = done.wall_s
                stats.coverage_truth = float(coverage_truth)
                stats.coverage_slam = float(coverage_slam)
                stats.plan_id = self.plan_in_force
                stats.deadline_misses = self.deadline_misses
                stats.extra = [KeyValue(key="exception", value=detail)]
                self._stats_pub.publish(stats)
                return

            if done.late and self.plan_in_force:
                # Already reported at the miss. Publishing it now would replace
                # the committed plan with one built from a stale state -- the
                # exact thing the deadline exists to prevent.
                self.get_logger().warning(
                    f"solve {done.seq} ({done.tag}) finished after "
                    f"{done.wall_s * 1e3:.0f} ms, past the cycle deadline; "
                    f"discarded, plan {self.plan_in_force} stays in force"
                )
                return

            out = done.outputs
            due: Pending = ctx["due"]
            dump_dir = str(self.get_parameter("debug_dump_dir").value)
            if dump_dir:
                try:
                    dump_solve(out, f"{dump_dir}/solve_{done.seq:04d}.npz")
                except Exception as exc:  # a debug aid must never stop the loop
                    self.get_logger().warning(f"debug dump failed: {exc}")
            for sub in out.subareas:
                self._subarea_cells[sub.id] = sub.cells
            out.stats.extra.update(pricing_extras(ctx["snap"], self.pricer))
            out.stats.extra["cycle_wall_s"] = round(done.wall_s, 4)
            out.stats.extra["trigger"] = due.reasons[0]
            out.stats.extra["trigger_reasons"] = ",".join(due.reasons)
            out.stats.extra["retired"] = len(self.retired)
            out.stats.extra["abandoned"] = len(self.abandoned)
            out.stats.extra["reachable"] = out.reachable
            out.stats.extra["pinned"] = len(out.pins)
            # Trigger-to-plan latency, on wall and sim clocks.
            out.stats.extra["trigger_latency_s"] = round(time.monotonic() - due.first_wall, 4)
            if due.first_sim is not None:
                out.stats.extra["trigger_latency_sim_s"] = round(
                    self._now() - due.first_sim, 4
                )

            self.plan_id += 1
            self.replans += 1
            superseded = self.plan_in_force
            publish0 = time.perf_counter()
            published = self._publish(
                out,
                wall_s=done.wall_s,
                coverage_truth=coverage_truth,
                coverage_slam=coverage_slam,
                publish_s=0.0,
                superseded_plan_id=superseded,
            )
            publish_s = time.perf_counter() - publish0
            self.solved = True

            summary = (
                f"plan {self.plan_id}: {out.stats.solver} {out.stats.status}, "
                f"makespan {out.solution.makespan:.1f} s, "
                f"energy {out.solution.total_energy:.1f} Wh, "
                f"served {len(out.subareas) - len(out.solution.postponed)}/"
                f"{len(out.subareas)}, "
                f"partition {out.partition_s * 1e3:.0f} ms, "
                f"distances {out.distance_s * 1e3:.0f} ms, "
                f"solve {out.solve_s * 1e3:.0f} ms, publish {publish_s * 1e3:.0f} ms, "
                f"cycle {done.wall_s * 1e3:.0f} ms"
            )
            if published:
                self.plan_in_force = self.plan_id
                self._routes_in_force = {
                    rid: tuple(int(i) for i in path.subarea_ids)
                    for rid, path in out.paths.items()
                }
                self.get_logger().info(f"{summary} [{due.reason}]")
                # Done when nothing left is reachable by any robot (unaffordable is
                # still work).
                reachable = out.reachable
                if reachable == 0 and not self.mission_complete:
                    self.mission_complete = True
                    self.get_logger().info(
                        f"mission complete: {len(out.subareas)} subareas left, none "
                        f"reachable by any robot ({len(self.retired)} retired, "
                        f"{len(self.abandoned)} abandoned, "
                        f"coverage {coverage_truth:.3f})"
                    )
                return

            self.get_logger().error(
                f"plan {self.plan_id} REFUSED: validate reported "
                f"{sorted(out.report.codes)}; plan {self.plan_in_force} stays in force"
            )

        def _publish(
            self,
            out: SolveOutputs,
            *,
            wall_s: float,
            coverage_truth: float,
            coverage_slam: float,
            publish_s: float,
            superseded_plan_id: int = 0,
        ) -> bool:
            instance = out.instance
            stamp = self.get_clock().now().to_msg()

            subareas = cv.subarea_array_msg(
                out.subareas,
                plan_id=self.plan_id,
                map_revision=0,
                sim_time_s=instance.time,
                block_m=float(self.get_parameter("block_m").value),
                blocks_x=out.blocks[0],
                blocks_y=out.blocks[1],
                map_source=self.map_source,
                coverage=coverage_truth,
                known_cells=int(out.instance.grid.known_mask().sum()),
            )
            subareas.header.stamp = stamp
            subareas.header.frame_id = "map"
            self._subarea_pub.publish(subareas)

            served = len(out.subareas) - len(out.solution.postponed)
            stats = cv.plan_stats_msg(
                out.stats,
                plan_id=self.plan_id,
                sim_time_s=instance.time,
                deadline_s=float(self.get_parameter("deadline_s").value),
                makespan_s=float(out.solution.makespan),
                reported_makespan_s=float(out.solution.reported_makespan or 0.0),
                total_energy_wh=float(out.solution.total_energy),
                total_distance_m=float(out.solution.total_distance),
                t_ref_s=float(out.refs.time),
                e_ref_wh=float(out.refs.energy),
                alpha=float(self.get_parameter("alpha").value),
                served=int(served),
                postponed=int(len(out.solution.postponed)),
                postponed_ids=[int(i) for i in out.solution.postponed_ids()],
                n_robots=int(instance.n_robots),
                # Pinned subareas included: they are open work, and a plan
                # whose every subarea is pinned must not read as "nothing
                # left" to the recorder.
                n_subareas=int(len(out.subareas)),
                n_nodes=int(instance.n_nodes),
                block_m=float(self.get_parameter("block_m").value),
                coverage_truth=float(coverage_truth),
                coverage_slam=float(coverage_slam),
                budget_factor=float(self.get_parameter("budget_factor").value),
                partition_s=float(out.partition_s),
                distance_s=float(out.distance_s),
                build_s=float(out.build_s),
                validate_s=float(out.validate_s),
                publish_s=float(publish_s),
                replans=int(self.replans),
                deadline_misses=int(self.deadline_misses),
                superseded_plan_id=int(superseded_plan_id) if out.report.ok else 0,
                valid=bool(out.report.ok),
                violation_codes=sorted(out.report.codes),
                accepted=bool(out.report.ok),
                reject_reason="" if out.report.ok else "invalid",
            )
            stats.header.stamp = stamp
            stats.header.frame_id = "map"
            stats.wall_s = float(wall_s)
            self._stats_pub.publish(stats)

            if not out.report.ok:
                # Never publish a partial or invalid plan.
                for violation in out.report.violations:
                    self.get_logger().error(
                        f"violation {violation.code}: {violation.detail}"
                    )
                return False

            dock_yaw = (
                self.world.base[2]
                if bool(self.get_parameter("dock_yaw").value)
                and len(self.world.base) > 2
                else None
            )
            for rid in self.fleet.ids:
                plan = cv.route_plan_msg(
                    instance,
                    out.solution,
                    rid,
                    out.paths[rid],
                    plan_id=self.plan_id,
                    valid=True,
                    final_yaw=dock_yaw,
                    pinned=out.pins.get(rid),
                )
                plan.header.stamp = stamp
                plan.header.frame_id = "map"
                self._plan_pubs[rid].publish(plan)
                fixes = out.paths[rid].repair
                self.get_logger().info(
                    f"  {rid}: {len(plan.subarea_ids)} subareas, "
                    f"{len(plan.poses)} poses, "
                    f"{plan.route_distance_m:.1f} m, "
                    f"{plan.route_energy_wh:.1f}/{plan.budget_wh:.1f} Wh"
                    + (
                        f", {fixes.touched} waypoint(s) moved off the lethal band"
                        if fixes.touched
                        else ""
                    )
                )
                # Log poses Nav2 may refuse before the goals go out.
                if fixes.unsafe:
                    self.get_logger().warning(
                        f"  {rid}: {fixes.unsafe} of {fixes.examined} waypoint(s) "
                        "could not be moved out of Nav2's inscribed band without "
                        "leaving the corridor; NavFn may abort a leg starting on "
                        "one of them"
                    )
            return True

    rclpy.init(args=argv)
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # pragma: no cover
        pass
    finally:
        node.worker.cancel()
        node.worker.join(timeout=2.0)
        if node.pricer is not None:
            node.pricer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
