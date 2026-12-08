"""Instance derivations (``τ``, ``ε``, ``a``) and the remaining-energy budget.

Fixtures are hand-built partial reveals, since ``a_rh`` only binds on a partly
explored map. Two tests use ``from_observation`` on a stored snapshot.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrexp_core import instance as inst
from mrexp_core.fleet import Fleet, RobotSpec
from mrexp_core import snapshot
from mrexp_core.observation import RobotObs
from mrexp_core.world import graph
from mrexp_core.world.distances import DistanceCache
from mrexp_core.world.grid import FREE, OCCUPIED, UNKNOWN, Grid, GridGeometry
from mrexp_core.world.partition import PartitionConfig
from mrexp_core.world.world_spec import WorldSpec

HETERO = ("husky", "turtlebot")


def obs(rid: str, pose, energy: float | None = None) -> RobotObs:
    spec = RobotSpec.load(rid)
    return RobotObs(
        id=rid,
        spec_name=rid,
        pose=pose,
        energy_remaining=spec.energy_capacity if energy is None else energy,
    )


@pytest.fixture(scope="module")
def two_sided() -> tuple[Grid, tuple[float, float, float]]:
    """world_a with its walls known and two pockets still unswept: ``a_rh`` binds
    in both directions.
    """
    ws = WorldSpec.load("world_a")
    grid = ws.to_grid()
    grid.set_rect(2.0, 13.2, 5.8, 19.6, value=UNKNOWN)  # TurtleBot-only chamber
    grid.set_rect(10.3, 14.2, 19.6, 19.6, value=UNKNOWN)  # Husky-only strip
    return grid, ws.base


@pytest.fixture(scope="module")
def states() -> dict[str, RobotObs]:
    return {"husky": obs("husky", (3.0, 1.5, 0.0)), "turtlebot": obs("turtlebot", (1.5, 3.0, 0.0))}


@pytest.fixture(scope="module")
def built(two_sided, states) -> inst.Instance:
    """One instance shared by the read-only tests below (module-scoped)."""
    grid, base = two_sided
    return inst.build(grid, Fleet.load("hetero"), states, base)


@pytest.fixture
def open_grid() -> Grid:
    grid = Grid.unknown(GridGeometry(80, 80, 0.1))
    grid.set_rect(0.0, 0.0, 4.0, 8.0, value=FREE)  # west half known-free
    return grid


def test_node_order_is_base_then_subareas_then_origins(built, two_sided) -> None:
    grid, base = two_sided
    i = built

    assert i.base_node == 0
    assert i.nodes[0] == grid.geom.world_to_cell(base[0], base[1])
    assert [i.nodes[i.node_of_subarea[h.id]] for h in i.subareas] == [
        h.rep_cell for h in i.subareas
    ]
    assert sorted(i.origin_node.values()) == list(
        range(1 + i.n_subareas, 1 + i.n_subareas + i.n_robots)
    )
    assert i.n_nodes == 1 + i.n_subareas + i.n_robots
    i.self_check()


def test_another_robots_origin_is_not_an_arc(built) -> None:
    """C4: nothing enters a robot's origin, so paying 89 ms for it is waste."""
    i = built

    husky = i.robot_index("husky")
    other = i.origin_node["turtlebot"]
    assert np.isinf(i.d[husky, :, other]).all()
    assert np.isinf(i.d[husky, other, :]).all()
    assert np.isfinite(i.d[husky, i.origin_node["husky"], 0])


def test_tau_is_the_sweep_time_formula(built) -> None:
    i = built

    for r, rid in enumerate(i.robots):
        spec = i.spec(rid)
        for h, sub in enumerate(i.subareas):
            assert i.tau[r, h] == pytest.approx(
                spec.sweep_time(sub.unknown_cells, i.resolution, i.k_sweep)
            )


def test_eps_takes_len_in_as_speed_times_tau(built) -> None:
    """The two derivations must agree."""
    i = built

    for r, rid in enumerate(i.robots):
        spec = i.spec(rid)
        closed_form = (spec.energy_per_m * spec.model_speed + spec.idle_power / 3600.0) * i.tau[r]
        assert i.eps[r] == pytest.approx(closed_form)


def test_a_longer_range_sweeps_faster_for_the_same_subarea(built) -> None:
    """ρ_r earning its energy cost: the Husky's 20 m beats the TurtleBot's 8 m."""
    i = built
    husky, turtle = i.robot_index("husky"), i.robot_index("turtlebot")
    busy = [h for h in range(i.n_subareas) if i.subareas[h].unknown_cells > 0]

    assert busy
    assert (i.tau[husky, busy] < i.tau[turtle, busy]).all()


def test_k_sweep_scales_tau_and_eps_together(two_sided, states) -> None:
    grid, base = two_sided
    fleet = Fleet.load("hetero")
    one = inst.build(grid, fleet, states, base)
    two = inst.build(grid, fleet, states, base, config=inst.InstanceConfig(k_sweep=2.0))

    assert two.tau == pytest.approx(2.0 * one.tau)
    assert two.eps == pytest.approx(2.0 * one.eps)


def test_a_rh_binds_in_both_directions(two_sided, states) -> None:
    grid, base = two_sided
    i = inst.build(
        grid,
        Fleet.load("hetero"),
        states,
        base,
        config=inst.InstanceConfig(partition=PartitionConfig(block_m=2.0, clearance_m=0.335)),
    )
    husky, turtle = i.robot_index("husky"), i.robot_index("turtlebot")

    chamber = [h for h, s in enumerate(i.subareas) if s.bounds_m[0] < 6.0 and s.bounds_m[1] > 13.0]
    strip = [h for h, s in enumerate(i.subareas) if s.bounds_m[0] > 10.0 and s.bounds_m[1] > 14.0]
    assert chamber and strip

    assert not i.a[husky, chamber].any()  # 0.67 m robot, 0.6 m doorway
    assert i.a[turtle, chamber].all()
    assert i.a[husky, strip].all()  # crosses the rough band
    assert not i.a[turtle, strip].any()  # cannot
    i.self_check()


def test_a_rh_is_all_true_on_a_blank_map_and_that_is_the_optimism() -> None:
    """Why the fixtures above are partial reveals and not blank maps."""
    grid = Grid.unknown(GridGeometry(60, 60, 0.1))
    small = {"husky": obs("husky", (1.0, 1.0, 0.0)), "turtlebot": obs("turtlebot", (1.0, 2.0, 0.0))}
    i = inst.build(grid, Fleet.load("hetero"), small, (0.5, 0.5, 0.0))
    assert i.n_subareas > 0
    assert i.a.all()


def test_the_pessimistic_variant_closes_everything_off() -> None:
    """``optimistic_unknown=False`` changes routes."""
    grid = Grid.unknown(GridGeometry(60, 60, 0.1))
    small = {"husky": obs("husky", (1.0, 1.0, 0.0))}
    i = inst.build(
        grid,
        Fleet.load("hetero"),
        small,
        (0.5, 0.5, 0.0),
        config=inst.InstanceConfig(optimistic_unknown=False),
    )
    assert not i.a.any()


def test_a_representative_is_never_snapped_but_a_pose_is(open_grid) -> None:
    """The asymmetry the module docstring argues for, as a test."""
    grid = open_grid
    grid.set_rect(3.9, 0.0, 4.1, 8.0, value=OCCUPIED)  # a wall to crowd against
    fleet = Fleet.load("hetero")
    pressed = {"husky": obs("husky", (3.85, 4.0, 0.0))}  # inside its own clearance

    i = inst.build(grid, fleet, pressed, (1.0, 1.0, 0.0))
    origin = i.origin_node["husky"]
    cells = i.node_cells["husky"]

    assert cells[origin] != i.nodes[origin]  # the robot's pose was snapped...
    mask = graph.traversable(grid, i.spec("husky").terrain, i.spec("husky").body.inscribed_radius)
    assert mask[cells[origin][1], cells[origin][0]]
    for h in i.subareas:  # ...and no representative was
        node = i.node_of_subarea[h.id]
        assert cells[node] == i.nodes[node] == h.rep_cell


def test_budget_is_remaining_energy_minus_the_reserve(two_sided) -> None:
    grid, base = two_sided
    spec = RobotSpec.load("husky")
    half = {"husky": obs("husky", (3.0, 1.5, 0.0), energy=spec.energy_capacity / 2)}

    i = inst.build(grid, Fleet.load("hetero"), half, base)
    assert i.budget[0] == pytest.approx(spec.energy_capacity / 2 - spec.reserve)


def test_a_budget_below_the_reserve_floors_at_the_trip_home(two_sided) -> None:
    """``E^rem − σ`` below zero is floored at the homeward cost, so the instance
    stays feasible and the robot can't afford a subarea.
    """
    grid, base = two_sided
    spec = RobotSpec.load("husky")
    flat = {"husky": obs("husky", (3.0, 1.5, 0.0), energy=spec.reserve / 2)}

    i = inst.build(grid, Fleet.load("hetero"), flat, base)
    assert i.budget[0] == pytest.approx(i.homeward_energy[0])
    assert i.can_reach_base[0]
    assert not i.affordable.any()
    i.self_check()


def test_a_half_drained_robot_gets_a_smaller_feasible_set(two_sided) -> None:
    """The builder uses remaining energy, not capacity."""
    grid, base = two_sided
    fleet = Fleet.load("hetero")

    full = inst.build(grid, fleet, {"husky": obs("husky", (3.0, 1.5, 0.0))}, base)
    # "Half drained" relative to what the subareas cost, not in absolute Wh.
    r = full.robots.index("husky")
    e_r = full.spec("husky").energy_per_m
    origin, base_node = full.origin_node["husky"], full.base_node
    costs = [
        e_r * (full.d[r, origin, full.node_of_subarea[sub.id]]
               + full.d[r, full.node_of_subarea[sub.id], base_node]) + full.eps[r, h]
        for h, sub in enumerate(full.subareas) if full.affordable[r, h]
    ]
    energy = fleet.spec("husky").reserve + 0.5 * max(costs)
    drained = inst.build(
        grid, fleet, {"husky": obs("husky", (3.0, 1.5, 0.0), energy=energy)}, base
    )

    assert full.affordable.sum() > drained.affordable.sum()
    assert (drained.affordable <= drained.a).all()
    assert (drained.affordable <= full.affordable).all()


def test_affordable_implies_the_round_trip_fits(built) -> None:
    i = built

    for r, rid in enumerate(i.robots):
        e_r = i.spec(rid).energy_per_m
        origin = i.origin_node[rid]
        for h, sub in enumerate(i.subareas):
            if not i.affordable[r, h]:
                continue
            node = i.node_of_subarea[sub.id]
            trip = i.d[r, origin, node] + i.d[r, node, i.base_node]
            assert e_r * trip + i.eps[r, h] <= i.budget[r] + 1e-9


def test_derive_budgets_is_a_multiple_of_mission_energy(built) -> None:
    """Budgets are a multiple of mission energy, never absolute Wh."""
    i = built

    generous = inst.derive_budgets(i, {"husky": 100.0, "turtlebot": 40.0}, factor=1.3)
    tight = inst.derive_budgets(i, {"husky": 100.0, "turtlebot": 40.0}, factor=0.5)

    assert generous.budget[generous.robot_index("husky")] == pytest.approx(130.0)
    assert tight.budget[tight.robot_index("turtlebot")] == pytest.approx(20.0)
    assert tight.affordable.sum() <= generous.affordable.sum()
    with pytest.raises(ValueError):
        inst.derive_budgets(i, {"husky": 100.0}, factor=0.0)


def test_the_distance_cache_survives_across_builds(two_sided, states) -> None:
    """Pass the same caches every cycle and an unchanged map is ~free."""
    grid, base = two_sided
    fleet = Fleet.load("hetero")
    caches = {rid: DistanceCache(grid.resolution) for rid in HETERO}

    inst.build(grid, fleet, states, base, caches=caches)
    first = {rid: caches[rid].stats.misses for rid in HETERO}
    inst.build(grid, fleet, states, base, caches=caches)

    assert all(caches[rid].stats.misses == first[rid] for rid in HETERO)
    assert all(caches[rid].stats.hits > 0 for rid in HETERO)


def test_self_check_catches_an_inconsistent_instance(two_sided, states) -> None:
    from dataclasses import replace

    grid, base = two_sided
    i = inst.build(grid, Fleet.load("hetero"), states, base)

    broken = i.a.copy()
    broken[:] = True  # claim access to everything, including the unreachable
    with pytest.raises(ValueError, match="origin -> h -> base"):
        replace(i, a=broken).self_check()

    with pytest.raises(ValueError, match="below zero"):
        replace(i, budget=np.array([-1.0] * i.n_robots)).self_check()


def test_summary_reports_what_the_write_up_needs(built) -> None:
    s = built.summary()
    i = built

    assert s["robots"] == 2 and s["subareas"] == i.n_subareas
    assert set(s["accessible"]) == set(HETERO)
    assert s["unknown_area_m2"] > 0


def test_an_empty_task_set_is_a_valid_instance(two_sided, states) -> None:
    """``H = ∅`` happens for real: a fully explored map. Solvers must get it."""
    grid, base = two_sided
    i = inst.build(grid, Fleet.load("hetero"), states, base, subareas=[])

    assert i.n_subareas == 0
    assert i.tau.shape == (2, 0) and i.a.shape == (2, 0)
    assert i.n_nodes == 1 + i.n_robots
    assert np.isfinite(i.d[i.robot_index("husky"), i.origin_node["husky"], 0])
    i.self_check()


def test_a_robot_without_a_state_is_not_in_the_instance(two_sided) -> None:
    grid, base = two_sided
    i = inst.build(grid, Fleet.load("hetero"), {"husky": obs("husky", (3.0, 1.5, 0.0))}, base)
    assert i.robots == ("husky",)
    with pytest.raises(ValueError):
        inst.build(grid, Fleet.load("hetero"), {}, base)


def test_from_observation_builds_the_mid_mission_instance() -> None:
    """The reference instance, through the call the planner itself makes."""
    snap = snapshot.load("world_a")
    world = WorldSpec.load("world_a")

    i = inst.from_observation(snap.grid, Fleet.load("hetero"), world.base, snap.state)
    i.self_check()

    assert 0.0 < snap.state.coverage < 1.0  # genuinely mid-mission
    assert i.n_subareas > 0
    assert i.time == pytest.approx(snap.state.time)
    assert i.n_nodes == 1 + i.n_subareas + 2
    assert i.a.any()  # somebody can do something


def test_an_instance_is_a_snapshot_not_a_live_map() -> None:
    """The Instance owns its grid: a later observation cannot mutate it."""
    snap = snapshot.load("world_a")
    world = WorldSpec.load("world_a")
    i = inst.from_observation(
        snap.grid, Fleet.load("hetero"), world.base, snap.state, subareas=[]
    )
    before = i.grid.known_mask().sum()

    snap.grid.occupancy[:] = UNKNOWN  # whatever happens to the live map next

    assert i.grid.known_mask().sum() == before




def _slam_doorway(two_sided) -> Grid:
    """``two_sided`` with world_a's doorway as SLAM maps it: 4 cells instead of 6."""
    grid, _ = two_sided
    g = grid.copy()
    for ix in (20, 25):  # the cells either side of the 6-cell gap x = 20..25
        g.occupancy[129:131, ix] = OCCUPIED
    return g


def _chamber(i: inst.Instance) -> list[int]:
    return [k for k, h in enumerate(i.subareas) if h.rep_pose[1] > 13.1 and h.rep_pose[0] < 5.9]


def test_slam_jambs_close_the_doorway_without_slack(two_sided, states) -> None:
    """The defect 5.6's first SLAM run found, reproduced: no slack, no chamber."""
    i = inst.build(_slam_doorway(two_sided), Fleet.load("hetero"), states, two_sided[1])
    chamber = _chamber(i)
    assert chamber
    assert not i.a[:, chamber].any()


def test_one_cell_of_slack_reopens_it_for_the_turtlebot_only(two_sided, states) -> None:
    cfg = inst.InstanceConfig(clearance_slack_m=0.1)
    i = inst.build(_slam_doorway(two_sided), Fleet.load("hetero"), states, two_sided[1], config=cfg)
    chamber = _chamber(i)
    assert i.a[i.robot_index("turtlebot"), chamber].all()
    assert not i.a[i.robot_index("husky"), chamber].any()  # 0.67 m wide: still out
    assert i.clearance_slack_m == 0.1


def test_routes_rebuild_the_mask_the_distances_were_priced_on(two_sided, states) -> None:
    """``routes.robot_mask`` must carry the slack, or the executor's geometry
    walks a different graph from ``d`` (the reason ``optimistic_unknown`` is
    carried on the instance too)."""
    from mrexp_core import routes

    cfg = inst.InstanceConfig(clearance_slack_m=0.1)
    i = inst.build(_slam_doorway(two_sided), Fleet.load("hetero"), states, two_sided[1], config=cfg)
    spec = i.spec("turtlebot")
    expected = graph.traversable(
        i.grid, spec.terrain, inst.mask_clearance(spec.body.inscribed_radius, 0.1)
    )
    assert np.array_equal(routes.robot_mask(i, "turtlebot"), expected)


def test_mask_clearance_never_goes_negative() -> None:
    assert inst.mask_clearance(0.05, 0.1) == 0.0
    assert inst.mask_clearance(0.171, 0.1) == pytest.approx(0.071)


def test_more_slack_widens_reachability_but_never_moves_waypoints_closer(two_sided, states) -> None:
    """``safe_mask`` (where Nav2 waypoints may sit) is floored at the inscribed
    radius: two cells of slack must not put waypoints inside Nav2's lethal band
    (s57_slam_1's doorway stall). One cell already sat exactly on that floor."""
    from mrexp_core import routes

    g = _slam_doorway(two_sided)
    one = inst.build(g, Fleet.load("hetero"), states, two_sided[1],
                     config=inst.InstanceConfig(clearance_slack_m=0.1))
    two = inst.build(g, Fleet.load("hetero"), states, two_sided[1],
                     config=inst.InstanceConfig(clearance_slack_m=0.2))
    for robot in ("turtlebot", "husky"):
        assert np.array_equal(routes.safe_mask(one, robot), routes.safe_mask(two, robot))
    assert routes.robot_mask(two, "turtlebot").sum() > routes.robot_mask(one, "turtlebot").sum()
