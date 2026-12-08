"""One planning step, as the solvers see it: ``N``, ``A_r``, ``τ``, ``ε``, ``a``,
``E_r``.

Physical parameters come from the fleet YAML; spatial ones from the partition
and the distance cache. An instance is a snapshot: it copies its grid so the
map cannot change under a solver.

* Budgets use remaining energy, not capacity: ``E_r^rem − σ_r``.
* Subarea representatives are never snapped; robot poses and the base are
  snapped to the nearest cell the robot can stand on.
* Only the nodes a robot can use get a Dijkstra; the rest stay ``inf``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import numpy as np

from mrexp_core.fleet import Fleet, RobotSpec
from mrexp_core.observation import Pose, RobotMode, RobotObs, SimState
from mrexp_core.world import graph
from mrexp_core.world.distances import Cell, DistanceCache
from mrexp_core.world.grid import Grid
from mrexp_core.world.partition import PartitionConfig, Subarea, partition

__all__ = [
    "InstanceConfig",
    "mask_clearance",
    "Instance",
    "PricingPlan",
    "pricing_plan",
    "build",
    "from_observation",
    "derive_budgets",
]


def mask_clearance(inscribed_radius: float, slack_m: float) -> float:
    """Clearance a robot's mask is inflated by: ``inscribed_radius − slack_m``, >= 0."""
    return max(0.0, inscribed_radius - slack_m)


@dataclass(frozen=True)
class InstanceConfig:
    """Derivation knobs. The physical parameters are in the fleet YAML."""

    k_sweep: float = 1.0
    """``k`` of ``τ_rh``. Absorbs swath geometry and pass overlap."""

    optimistic_unknown: bool = True
    """Unknown cells are traversable. ``False`` is the pessimistic variant."""

    idle_to_makespan: bool = True
    """Also charge each robot's idle draw from the end of its route to the makespan,
    ``Σ_r p_idle,r · (T − c_r)``. Budgets are unaffected.
    """

    clearance_slack_m: float = 0.0
    """Taken off each robot's inscribed radius before inflating its mask. ``0`` on a
    ground-truth grid; one cell on a SLAM grid, whose walls come out a cell thicker.
    """

    snap_poses: bool = True
    """Snap a robot's own pose and the base onto its traversable mask."""

    snap_radius_cells: int = 40

    partition: PartitionConfig | None = None
    """``None`` uses the largest inscribed radius in the fleet."""


@dataclass(frozen=True)
class Instance:
    """The model's data for one planning step. Immutable."""

    robots: tuple[str, ...]
    subareas: tuple[Subarea, ...]
    nodes: tuple[Cell, ...]
    """``(base, *subarea representatives, *robot origins)``; node 0 is the base."""

    node_cells: Mapping[str, tuple[Cell, ...]]
    """Per robot, the cell each node resolved to. Identical to :attr:`nodes`
    except where the base or that robot's own pose was snapped."""

    origin_node: Mapping[str, int]
    node_of_subarea: Mapping[int, int]

    d: np.ndarray
    """``[r, i, j]`` metres, ``inf`` for an arc robot ``r`` cannot use. Symmetric."""

    tau: np.ndarray
    """``[r, h]`` seconds: ``τ_rh = u_h · res² · k / (ρ_r · speed_r)``."""

    eps: np.ndarray
    """``[r, h]`` Wh: ``ε_rh``, with ``len_in(h) = speed_r · τ_rh``."""

    a: np.ndarray
    """``[r, h]`` bool: ``a_rh``, terrain tag **and** reachability."""

    budget: np.ndarray
    """``[r]`` Wh: ``E_r^rem − σ_r``, the right-hand side of C7."""

    affordable: np.ndarray
    """``[r, h]`` bool: ``a_rh`` and the round trip origin → h → base fits in
    :attr:`budget`. Necessary, not sufficient; prunes insertion candidates.
    """

    available: np.ndarray
    """``[r]`` bool: ``RobotObs.is_available``. Carried, not applied."""

    base_pose: Pose
    grid: Grid
    fleet: Fleet
    resolution: float
    k_sweep: float
    time: float = 0.0
    """Simulated time of the snapshot."""

    base_node: int = 0

    optimistic_unknown: bool = True
    """The ``optimistic_unknown`` flag :attr:`d` was computed under. Anything that
    rebuilds the mask must use the same one to agree with ``d_ij``.
    """

    clearance_slack_m: float = 0.0
    """The slack :attr:`d` and :attr:`a` were computed under."""

    idle_to_makespan: bool = True
    """:attr:`InstanceConfig.idle_to_makespan`: which ``E_total`` the objective
    uses (``Solution.total_energy``, the MILP, the ALNS scorer)."""

    def robot_index(self, robot_id: str) -> int:
        return self.robots.index(robot_id)

    def subarea_index(self, subarea_id: int) -> int:
        for i, h in enumerate(self.subareas):
            if h.id == subarea_id:
                return i
        raise KeyError(subarea_id)

    def spec(self, robot_id: str) -> RobotSpec:
        return self.fleet.spec(robot_id)

    @property
    def n_robots(self) -> int:
        return len(self.robots)

    @property
    def n_subareas(self) -> int:
        return len(self.subareas)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def homeward_energy(self) -> np.ndarray:
        """``[r]`` Wh: cost of the trip home, which even an empty route pays.

        A budget below this makes every plan infeasible.
        """
        return np.array(
            [
                self.fleet.spec(rid).travel_energy_per_m
                * float(self.d[r, self.origin_node[rid], self.base_node])
                for r, rid in enumerate(self.robots)
            ]
        )

    @property
    def can_reach_base(self) -> np.ndarray:
        """``[r]`` bool: robots whose budget cannot cover the trip home."""
        return self.budget >= self.homeward_energy

    def travel_time(self, r: int, i: int, j: int) -> float:
        """``d_ij / speed_r`` seconds; ``inf`` when the arc is not in ``A_r``."""
        return float(self.d[r, i, j] / self.fleet.spec(self.robots[r]).model_speed)

    def travel_energy(self, r: int, i: int, j: int) -> float:
        """``(e_r + p_idle_r / s_r) · d_ij`` Wh (`RobotSpec.travel_energy_per_m`).
        Driving only -- sensing is in :attr:`eps`."""
        return float(self.d[r, i, j] * self.fleet.spec(self.robots[r]).travel_energy_per_m)

    def arc_exists(self, r: int, i: int, j: int) -> bool:
        return bool(np.isfinite(self.d[r, i, j]))

    def serves(self, r: int, h: int) -> bool:
        """May ``y_rh`` be 1 at all? C2 in one call."""
        return bool(self.a[r, h])

    def with_budgets(self, budgets: Mapping[str, float]) -> "Instance":
        """Replace ``E_r^rem − σ_r`` per robot, recomputing :attr:`affordable`."""
        new = np.array(
            [float(budgets.get(rid, self.budget[i])) for i, rid in enumerate(self.robots)]
        )
        return replace(self, budget=new, affordable=self._affordable(new))

    def summary(self) -> dict[str, object]:
        """One-line summary of the instance."""
        return {
            "robots": self.n_robots,
            "subareas": self.n_subareas,
            "nodes": self.n_nodes,
            "unknown_area_m2": round(sum(h.unknown_area for h in self.subareas), 2),
            "accessible": {
                rid: int(self.a[i].sum()) for i, rid in enumerate(self.robots)
            },
            "affordable": {
                rid: int(self.affordable[i].sum()) for i, rid in enumerate(self.robots)
            },
            "budget_wh": {
                rid: round(float(self.budget[i]), 2)
                for i, rid in enumerate(self.robots)
            },
            "mixed_terrain_subareas": sum(h.is_mixed_terrain for h in self.subareas),
            "time": self.time,
        }

    def self_check(self) -> None:
        """Structural invariants of the instance. Raises ``ValueError``."""
        nr, nh, nn = self.n_robots, self.n_subareas, self.n_nodes
        if self.d.shape != (nr, nn, nn):
            raise ValueError(f"d has shape {self.d.shape}, expected {(nr, nn, nn)}")
        for name, arr in (("tau", self.tau), ("eps", self.eps), ("a", self.a)):
            if arr.shape != (nr, nh):
                raise ValueError(f"{name} has shape {arr.shape}, expected {(nr, nh)}")
        if not np.isfinite(self.tau).all() or (self.tau < 0).any():
            raise ValueError("tau must be finite and non-negative")
        if not np.isfinite(self.eps).all() or (self.eps < 0).any():
            raise ValueError("eps must be finite and non-negative")
        if (self.budget < 0).any():
            raise ValueError("a budget below zero: sigma_r exceeds remaining energy")
        if not (self.affordable <= self.a).all():
            raise ValueError("affordable must imply a_rh")
        for r in range(nr):
            if not np.array_equal(self.d[r], self.d[r].T):
                raise ValueError(f"d[{r}] is not symmetric")
            origin = self.origin_node[self.robots[r]]
            for h in range(nh):
                if not self.a[r, h]:
                    continue
                node = self.node_of_subarea[self.subareas[h].id]
                if not (
                    np.isfinite(self.d[r, origin, node])
                    and np.isfinite(self.d[r, node, self.base_node])
                ):
                    raise ValueError(
                        f"a[{r},{h}] is set but the route origin -> h -> base is broken"
                    )

    def _affordable(self, budget: np.ndarray) -> np.ndarray:
        out = np.zeros_like(self.a)
        for r, rid in enumerate(self.robots):
            e_r = self.fleet.spec(rid).travel_energy_per_m
            origin = self.origin_node[rid]
            for h, sub in enumerate(self.subareas):
                if not self.a[r, h]:
                    continue
                node = self.node_of_subarea[sub.id]
                trip = self.d[r, origin, node] + self.d[r, node, self.base_node]
                out[r, h] = e_r * trip + self.eps[r, h] <= budget[r]
        return out


@dataclass(frozen=True)
class PricingPlan:
    """Which cells ``d`` is priced between, and on which mask, per robot.

    Shared with the background pricer so both ask the cache for the same cells.
    """

    robots: tuple[str, ...]
    subareas: tuple[Subarea, ...]
    nodes: tuple[Cell, ...]
    """``(base, *representatives, *robot origins)``, unsnapped."""
    origin_node: Mapping[str, int]
    node_of_subarea: Mapping[int, int]
    masks: Mapping[str, np.ndarray]
    node_cells: Mapping[str, tuple[Cell, ...]]
    """Per robot, ``nodes`` with the base and its own origin snapped onto its mask."""

    @property
    def n_static(self) -> int:
        """Base + representatives: the nodes that do not move between cycles."""
        return 1 + len(self.subareas)

    def relevant(self, robot: str) -> list[int]:
        """Node indices robot ``robot``'s matrix covers: static nodes + its origin."""
        out = list(range(self.n_static))
        if robot in self.origin_node:
            out.append(self.origin_node[robot])
        return out

    def static_cells(self, robot: str) -> list[Cell]:
        """The base and representative cells for ``robot``: what can be priced ahead."""
        return list(self.node_cells[robot][: self.n_static])


def pricing_plan(
    grid: Grid,
    fleet: Fleet,
    robots: Sequence[str],
    base: Pose | tuple[float, float],
    *,
    subareas: Sequence[Subarea] | None = None,
    config: InstanceConfig | None = None,
    poses: Mapping[str, Pose] | None = None,
) -> PricingPlan:
    """Partition (unless given), masks and node cells for ``robots`` on ``grid``.
    Without ``poses`` only the static nodes are included.
    """
    cfg = config or InstanceConfig()
    robots = tuple(robots)
    part_cfg = cfg.partition or PartitionConfig(
        clearance_m=max(fleet.spec(r).body.inscribed_radius for r in robots)
    )
    subs = tuple(subareas) if subareas is not None else tuple(partition(grid, part_cfg))

    base_cell = grid.geom.world_to_cell(base[0], base[1])
    nodes: list[Cell] = [base_cell]
    nodes += [h.rep_cell for h in subs]
    origin_node: dict[str, int] = {}
    for rid in robots:
        if poses is None or rid not in poses:
            continue
        origin_node[rid] = len(nodes)
        pose = poses[rid]
        nodes.append(grid.geom.world_to_cell(pose[0], pose[1]))
    node_of_subarea = {h.id: 1 + i for i, h in enumerate(subs)}

    masks: dict[str, np.ndarray] = {}
    node_cells: dict[str, tuple[Cell, ...]] = {}
    for rid in robots:
        spec = fleet.spec(rid)
        masks[rid] = graph.traversable(
            grid,
            spec.terrain,
            mask_clearance(spec.body.inscribed_radius, cfg.clearance_slack_m),
            optimistic=cfg.optimistic_unknown,
        )
        cells = list(nodes)
        if cfg.snap_poses:
            snap = [0] + ([origin_node[rid]] if rid in origin_node else [])
            for idx in snap:  # the base and this robot's pose
                snapped = graph.nearest_allowed(
                    masks[rid], cells[idx], cfg.snap_radius_cells
                )
                if snapped is not None:
                    cells[idx] = snapped
        node_cells[rid] = tuple(cells)

    return PricingPlan(
        robots=robots,
        subareas=subs,
        nodes=tuple(nodes),
        origin_node=origin_node,
        node_of_subarea=node_of_subarea,
        masks=masks,
        node_cells=node_cells,
    )


def build(
    grid: Grid,
    fleet: Fleet,
    states: Mapping[str, RobotObs],
    base: Pose | tuple[float, float],
    *,
    subareas: Sequence[Subarea] | None = None,
    config: InstanceConfig | None = None,
    caches: Mapping[str, DistanceCache] | None = None,
    time: float = 0.0,
) -> Instance:
    """Build one instance from a map, a fleet and the robots' states.

    Pass the same ``caches`` mapping every cycle to reuse distance fields.
    """
    cfg = config or InstanceConfig()
    snapshot = grid.copy()
    res = snapshot.resolution

    robots = tuple(m.id for m in fleet if m.id in states)
    if not robots:
        raise ValueError("no robot in the fleet has a state in `states`")

    plan = pricing_plan(
        snapshot,
        fleet,
        robots,
        base,
        subareas=subareas,
        config=cfg,
        poses={rid: states[rid].pose for rid in robots},
    )
    subs = plan.subareas
    nodes = plan.nodes
    origin_node = plan.origin_node
    node_of_subarea = plan.node_of_subarea
    node_cells = plan.node_cells

    n_nodes = len(nodes)
    d = np.full((len(robots), n_nodes, n_nodes), np.inf)
    for r, rid in enumerate(robots):
        cache = (caches or {}).get(rid) or DistanceCache(res)
        relevant = plan.relevant(rid)
        sub_matrix = cache.matrix(plan.masks[rid], [node_cells[rid][i] for i in relevant])
        idx = np.asarray(relevant)
        d[r][np.ix_(idx, idx)] = sub_matrix

    tau = np.zeros((len(robots), len(subs)))
    eps = np.zeros((len(robots), len(subs)))
    a = np.zeros((len(robots), len(subs)), dtype=bool)
    for r, rid in enumerate(robots):
        spec = fleet.spec(rid)
        origin = origin_node[rid]
        for h, sub in enumerate(subs):
            tau[r, h] = spec.sweep_time(sub.unknown_cells, res, cfg.k_sweep)
            eps[r, h] = spec.energy_for(spec.model_speed * tau[r, h], tau[r, h])
            node = node_of_subarea[sub.id]
            a[r, h] = (
                spec.can_enter(sub.tag)
                and np.isfinite(d[r, origin, node])
                and np.isfinite(d[r, node, 0])
            )

    budget = np.array(
        [
            max(0.0, states[rid].energy_remaining - fleet.spec(rid).reserve)
            for rid in robots
        ]
    )
    available = np.array([states[rid].is_available for rid in robots], dtype=bool)
    # A charging or depleted robot takes no work this cycle.
    resting = np.array(
        [states[rid].mode in (RobotMode.CHARGING, RobotMode.DEPLETED) for rid in robots],
        dtype=bool,
    )
    a[resting, :] = False

    instance = Instance(
        robots=robots,
        subareas=subs,
        nodes=tuple(nodes),
        node_cells=node_cells,
        origin_node=origin_node,
        node_of_subarea=node_of_subarea,
        d=d,
        tau=tau,
        eps=eps,
        a=a,
        budget=budget,
        affordable=np.zeros_like(a),
        available=available,
        base_pose=(base[0], base[1], base[2] if len(base) > 2 else 0.0),
        grid=snapshot,
        fleet=fleet,
        resolution=res,
        k_sweep=cfg.k_sweep,
        time=time,
        optimistic_unknown=cfg.optimistic_unknown,
        clearance_slack_m=cfg.clearance_slack_m,
        idle_to_makespan=cfg.idle_to_makespan,
    )
    # Floor at the trip home, as derive_budgets does; otherwise no plan exists.
    homeward = instance.homeward_energy
    budget = np.where(np.isfinite(homeward), np.maximum(budget, homeward), budget)
    return replace(instance, budget=budget, affordable=instance._affordable(budget))


def from_observation(
    grid: Grid,
    fleet: Fleet,
    base: Pose,
    state: SimState,
    *,
    subareas: Sequence[Subarea] | None = None,
    config: InstanceConfig | None = None,
    caches: Mapping[str, DistanceCache] | None = None,
) -> Instance:
    """Build from one observation of the running system (live or a snapshot).

    ``a_rh`` is all ones on a wholly unexplored map and ``H`` is empty on a fully
    known one, so a useful instance needs a partly explored map.
    """
    return build(
        grid,
        fleet,
        state.robots,
        base,
        subareas=subareas,
        config=config,
        caches=caches,
        time=state.time,
    )


def derive_budgets(
    instance: Instance,
    mission_energy: Mapping[str, float],
    factor: float = 1.3,
    *,
    floor_at_homeward: bool = True,
) -> Instance:
    """``E_r = factor × the greedy plan's mission energy``.

    Floored at the trip home, since a smaller budget makes every plan infeasible.
    Pass ``floor_at_homeward=False`` to study that on purpose.
    """
    if factor <= 0:
        raise ValueError("factor must be positive")
    homeward = instance.homeward_energy
    budgets: dict[str, float] = {}
    for rid in mission_energy:
        value = factor * float(mission_energy[rid])
        if floor_at_homeward:
            floor = float(homeward[instance.robot_index(rid)])
            if np.isfinite(floor):
                value = max(value, floor)
        budgets[rid] = value
    return instance.with_budgets(budgets)
