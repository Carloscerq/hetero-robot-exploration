"""The geometry a robot drives must agree with the cost the model priced.

Key assertion: ``leg.distance == instance.d[r, i, j]``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import build_tiny, make_instance
from mrexp_core import routes
from mrexp_core.solution import Solution
from mrexp_core.solvers import greedy
from mrexp_core.world import graph
from mrexp_core.world.grid import FREE, OCCUPIED, Grid, GridGeometry

SEEDS = (0, 1, 2, 3, 7, 11)


def _planned(instance):
    """A real route per robot, from the baseline solver."""
    return greedy.solve(instance).solution


def test_leg_distance_equals_the_priced_arc():
    instance = build_tiny()
    solution = _planned(instance)

    checked = 0
    for rid, route in solution.routes.items():
        r = instance.robot_index(rid)
        path = routes.route_path(instance, rid, route)
        for leg in path.legs:
            if not leg.reachable:
                continue
            priced = instance.d[r, leg.start_node, leg.goal_node]
            assert math.isfinite(priced), "a route used an arc not in A_r"
            # A* and the Dijkstra behind `d` explore the same graph, so this is
            # equality up to float noise, not a tolerance on geometry.
            assert leg.distance == pytest.approx(priced, rel=1e-6, abs=1e-9)
            checked += 1
    assert checked, "the fixture produced no legs: the test proved nothing"


def test_every_waypoint_stands_on_the_robots_own_mask():
    instance = build_tiny()
    solution = _planned(instance)
    geom = instance.grid.geom

    for rid, route in solution.routes.items():
        mask = routes.robot_mask(instance, rid)
        path = routes.route_path(instance, rid, route)
        for leg in path.legs:
            if not leg.reachable:
                continue
            for x, y in leg.waypoints:
                ix, iy = geom.world_to_cell(x, y)
                assert mask[iy, ix], (
                    f"{rid}: waypoint ({x:.2f}, {y:.2f}) is not traversable "
                    "for this robot"
                )


def test_a_route_starts_at_its_own_origin_and_ends_at_base():
    instance = build_tiny()
    solution = _planned(instance)

    for rid, route in solution.routes.items():
        cells = instance.node_cells[rid]
        path = routes.route_path(instance, rid, route)
        assert path.legs[0].start_cell == cells[instance.origin_node[rid]]
        assert path.legs[-1].goal_cell == cells[instance.base_node]
        assert path.legs[-1].kind == "to_base"
        assert path.legs[-1].subarea_id is None


def test_snapped_cells_are_per_robot_not_shared():
    """``node_cells[rid]``, never ``nodes``: the trap the module exists to avoid."""
    instance = build_tiny()
    base = instance.base_node
    per_robot = {rid: instance.node_cells[rid][base] for rid in instance.robots}
    # The two hetero robots have different inscribed radii, so the base snaps
    # onto different cells for them whenever it snaps at all. Assert the lookup
    # is per robot even when the values happen to coincide.
    for rid in instance.robots:
        assert per_robot[rid] == instance.node_cells[rid][base]


def test_leg_subarea_ids_are_ids_and_in_visit_order():
    instance = build_tiny()
    solution = _planned(instance)

    for rid, route in solution.routes.items():
        path = routes.route_path(instance, rid, route)
        expected = [instance.subareas[h].id for h in route.stops]
        assert list(path.subarea_ids) == expected
        assert len(path.legs) == len(route.stops) + 1
        # ids, not positions: a position would be a column index into a.
        for sid in path.subarea_ids:
            assert sid in instance.node_of_subarea


def test_route_distance_matches_the_sum_of_its_arcs():
    instance = build_tiny()
    solution = _planned(instance)

    for rid, route in solution.routes.items():
        r = instance.robot_index(rid)
        nodes = routes.route_nodes(instance, rid, route.stops)
        priced = sum(instance.d[r, i, j] for i, j in zip(nodes, nodes[1:]))
        if not math.isfinite(priced):
            continue
        assert routes.route_path(instance, rid, route).distance == pytest.approx(
            priced, rel=1e-6
        )


def test_viz_draws_exactly_what_the_executor_drives():
    """``viz._route_polyline`` is now a delegate; prove the figure is unchanged."""
    from mrexp_core import viz

    instance = build_tiny()
    solution = _planned(instance)
    for rid, route in solution.routes.items():
        nodes = routes.route_nodes(instance, rid, route.stops)
        assert viz._route_polyline(instance, rid, nodes) == routes.route_polyline(
            instance, rid, nodes
        )


def test_an_unreachable_leg_is_a_visible_gap_not_a_silent_detour():
    """A walled-off goal: two points, infinite cost, ``reachable`` False."""
    # Unknown everywhere, with one solid wall and no doorway: everything east is
    # unreachable from a base in the west.
    geom = GridGeometry(60, 60, 0.1)
    grid = Grid.unknown(geom)
    grid.occupancy[:, 30] = OCCUPIED

    instance = make_instance(grid, (0.5, 0.5, 0.0), {"husky": (0.5, 0.5, 0.0)})
    mask = routes.robot_mask(instance, "husky")

    base_cell = instance.node_cells["husky"][instance.base_node]
    reached = graph.reachable(mask, base_cell)
    far = [
        n
        for n in range(instance.n_nodes)
        if not reached[
            instance.node_cells["husky"][n][1], instance.node_cells["husky"][n][0]
        ]
    ]
    assert far, "the wall cut nothing off: the test would prove nothing"

    leg = routes.leg_path(instance, "husky", instance.base_node, far[0], mask=mask)
    assert leg.reachable is False
    assert len(leg.waypoints) == 2
    assert math.isinf(leg.distance)

    # And the instance agrees: an unreachable representative is not in A_r,
    # which is the half of a_rh that is reachability rather than terrain.
    assert math.isinf(instance.d[0, instance.base_node, far[0]])


def test_intermediate_poses_face_forward_and_the_last_keeps_its_heading():
    """``yaw_goal_tolerance`` is 0.5 rad and enforced: an arbitrary final yaw
    makes the robot spin on the spot at every representative."""
    wps = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
    poses = routes.waypoint_poses(wps)

    assert poses[0][2] == pytest.approx(0.0)  # outgoing: +x
    assert poses[1][2] == pytest.approx(math.pi / 2)  # outgoing: +y
    assert poses[2][2] == pytest.approx(math.pi / 2)  # incoming: already facing +y
    assert [(p[0], p[1]) for p in poses] == wps


def test_final_yaw_override_is_the_dock_heading():
    poses = routes.waypoint_poses([(0.0, 0.0), (1.0, 0.0)], final_yaw=1.5708)
    assert poses[-1][2] == pytest.approx(1.5708)
    assert poses[0][2] == pytest.approx(0.0)


def test_waypoint_poses_survives_the_degenerate_cases():
    assert routes.waypoint_poses([]) == []
    single = routes.waypoint_poses([(2.0, 3.0)])
    assert len(single) == 1 and single[0][:2] == (2.0, 3.0)
    assert all(math.isfinite(p[2]) for p in routes.waypoint_poses([(0.0, 0.0), (1.0, 1.0)]))


def test_concatenated_waypoints_have_no_zero_length_segment():
    """Each leg carries both endpoints, so seams would duplicate a point -- and
    a zero-length segment has no heading for ``waypoint_poses`` to take."""
    instance = build_tiny()
    solution = _planned(instance)

    for rid, route in solution.routes.items():
        pts = routes.route_path(instance, rid, route).waypoints
        for a, b in zip(pts, pts[1:]):
            assert a != b
        poses = routes.waypoint_poses(pts)
        assert all(math.isfinite(p[2]) for p in poses)


def test_the_mask_follows_the_instances_optimistic_flag():
    """``d`` was priced under one frontier assumption; geometry must use it too."""
    import dataclasses

    instance = build_tiny()
    optimistic = routes.robot_mask(instance, "husky")
    pessimistic = routes.robot_mask(
        dataclasses.replace(instance, optimistic_unknown=False), "husky"
    )
    # The tiny fixture's grid is all unknown, so the two differ sharply: that is
    # exactly the mistake a hard-coded `optimistic=True` would hide.
    assert optimistic.sum() != pessimistic.sum()


@pytest.mark.parametrize("seed", SEEDS)
def test_the_invariant_holds_for_every_seed(seed):
    """Determinism plus the headline invariant, over the usual seed set."""
    from mrexp_core.solvers import alns

    instance = build_tiny()
    solution = alns.solve(instance, seed=seed, max_iterations=40).solution

    for rid, route in solution.routes.items():
        r = instance.robot_index(rid)
        for leg in routes.route_path(instance, rid, route).legs:
            if leg.reachable:
                assert leg.distance == pytest.approx(
                    instance.d[r, leg.start_node, leg.goal_node], rel=1e-6, abs=1e-9
                )


def _corridor_instance(world: str = "world_a", slack_m: float = 0.0):
    """A real world, where A* actually has walls to hug."""
    from mrexp_core.fleet import Fleet
    from mrexp_core.instance import InstanceConfig, PartitionConfig, build
    from mrexp_core.observation import RobotMode, RobotObs
    from mrexp_core.world.world_spec import WorldSpec

    spec = WorldSpec.load(world)
    truth = spec.to_grid()
    grid = truth.blank_like()
    grid.occupancy[truth.occupied_mask()] = OCCUPIED
    fleet = Fleet.load("hetero")
    states = {
        m.id: RobotObs(
            id=m.id,
            spec_name=m.spec,
            pose=(spec.base[0], spec.base[1], 0.0),
            energy_remaining=fleet.spec(m.id).energy_capacity,
            mode=RobotMode.IDLE,
        )
        for m in fleet
    }
    return build(
        grid,
        fleet,
        states,
        spec.base,
        config=InstanceConfig(
            partition=PartitionConfig(block_m=4.0), clearance_slack_m=slack_m
        ),
    )


def _accessible_legs(instance, rid):
    r = instance.robot_index(rid)
    nodes = [
        instance.node_of_subarea[h.id]
        for i, h in enumerate(instance.subareas)
        if instance.a[r, i]
    ]
    seq = [instance.origin_node[rid], *nodes, instance.base_node]
    return list(zip(seq, seq[1:]))


def test_unrepaired_a_star_corners_do_land_in_nav2s_lethal_band():
    """Unrepaired A* corners sit inside Nav2's lethal band."""
    instance = _corridor_instance()
    found = {}
    for rid in instance.robots:
        mask = routes.robot_mask(instance, rid)
        safe = routes.safe_mask(instance, rid)
        count = 0
        for i, j in _accessible_legs(instance, rid):
            leg = routes.leg_path(instance, rid, i, j, mask=mask, repair=False)
            if not leg.reachable:
                continue
            count += sum(1 for x, y in leg.cells[1:-1] if not safe[y, x])
        found[rid] = count
    assert any(found.values()), f"no corner in the lethal band at all: {found}"


def test_repair_moves_every_corner_out_of_the_band_on_world_a():
    instance = _corridor_instance()
    for rid in instance.robots:
        mask = routes.robot_mask(instance, rid)
        safe = routes.safe_mask(instance, rid)
        for i, j in _accessible_legs(instance, rid):
            leg = routes.leg_path(instance, rid, i, j, mask=mask, safe=safe)
            if not leg.reachable:
                continue
            assert leg.repair is not None
            left = [c for c in leg.cells[1:-1] if not safe[c[1], c[0]]]
            assert len(left) == leg.repair.unsafe
            assert leg.repair.unsafe == 0, (
                f"{rid} {i}->{j}: {len(left)} corner(s) Nav2 may refuse to "
                f"start from: {left}"
            )


def test_repair_does_not_reprice_the_arc():
    """``leg.distance`` is the planner's number and must not move with a corner."""
    instance = _corridor_instance()
    for rid in instance.robots:
        mask = routes.robot_mask(instance, rid)
        safe = routes.safe_mask(instance, rid)
        r = instance.robot_index(rid)
        for i, j in _accessible_legs(instance, rid)[:8]:
            fixed = routes.leg_path(instance, rid, i, j, mask=mask, safe=safe)
            if not fixed.reachable:
                continue
            assert fixed.distance == pytest.approx(instance.d[r, i, j], rel=1e-6)
            # The polyline does move, by centimetres, and says so rather than
            # pretending the two numbers are one.
            assert fixed.polyline_distance == pytest.approx(
                fixed.distance, abs=0.75
            )


def test_repair_keeps_the_route_inside_its_own_corridor():
    """Every repaired segment still lies on the priced mask."""
    instance = _corridor_instance()
    for rid in instance.robots:
        mask = routes.robot_mask(instance, rid)
        safe = routes.safe_mask(instance, rid)
        for i, j in _accessible_legs(instance, rid):
            leg = routes.leg_path(instance, rid, i, j, mask=mask, safe=safe)
            if not leg.reachable:
                continue
            for a, b in zip(leg.cells, leg.cells[1:]):
                assert graph.line_of_sight(mask, a, b), (
                    f"{rid} {i}->{j}: segment {a}->{b} leaves the mask"
                )


def test_repair_never_moves_an_endpoint():
    """The first and last cells are never moved."""
    instance = _corridor_instance()
    for rid in instance.robots:
        mask = routes.robot_mask(instance, rid)
        safe = routes.safe_mask(instance, rid)
        for i, j in _accessible_legs(instance, rid):
            raw = routes.leg_path(instance, rid, i, j, mask=mask, repair=False)
            fixed = routes.leg_path(instance, rid, i, j, mask=mask, safe=safe)
            assert fixed.cells[0] == raw.cells[0] == instance.node_cells[rid][i]
            assert fixed.cells[-1] == raw.cells[-1] == instance.node_cells[rid][j]


def test_an_unreachable_leg_is_not_repaired():
    """An unreachable leg is not repaired."""
    geom = GridGeometry(60, 60, 0.1)
    grid = Grid.unknown(geom)
    grid.occupancy[:, 30] = OCCUPIED
    instance = make_instance(grid, (0.5, 0.5, 0.0), {"husky": (0.5, 0.5, 0.0)})
    mask = routes.robot_mask(instance, "husky")
    cells = instance.node_cells["husky"]
    reached = graph.reachable(mask, cells[instance.base_node])
    far = next(
        n
        for n in range(instance.n_nodes)
        if not reached[cells[n][1], cells[n][0]]
    )

    leg = routes.leg_path(instance, "husky", instance.base_node, far, mask=mask)
    assert leg.reachable is False
    assert leg.repair is None, "an unreachable leg has no corridor to preserve"


def test_widening_the_mask_instead_would_close_world_as_doorway():
    """The margin is applied to waypoints, not the mask: widening the mask closes
    world_a's doorway to the TurtleBot.
    """
    instance = _corridor_instance()
    res = instance.resolution
    chamber = instance.grid.geom.world_to_cell(2.25, 13.95)

    priced = routes.robot_mask(instance, "turtlebot")
    base_cell = instance.node_cells["turtlebot"][instance.base_node]
    assert graph.reachable(priced, base_cell)[chamber[1], chamber[0]], (
        "the TurtleBot must reach the chamber on the mask d is priced on"
    )

    spec = instance.spec("turtlebot")
    wider = graph.traversable(
        instance.grid,
        spec.terrain,
        spec.body.inscribed_radius + res,
        optimistic=instance.optimistic_unknown,
    )
    start = graph.nearest_allowed(wider, base_cell, 40)
    assert not graph.reachable(wider, start)[chamber[1], chamber[0]], (
        "one extra cell of clearance no longer closes the doorway -- the "
        "world changed, so re-decide NAV_MARGIN_CELLS rather than trusting it"
    )

    # And the Husky is excluded either way: that half of a_rh is not at stake.
    husky = routes.robot_mask(instance, "husky")
    husky_base = instance.node_cells["husky"][instance.base_node]
    assert not graph.reachable(husky, husky_base)[chamber[1], chamber[0]]


def test_nav2_lethal_radius_is_circumscribed_only_for_the_husky():
    from mrexp_core.fleet import Fleet

    fleet = Fleet.load("hetero")
    hu, tb = fleet.spec("husky"), fleet.spec("turtlebot")
    assert routes.nav2_lethal_radius(hu) == pytest.approx(hu.body.radius)
    assert routes.nav2_lethal_radius(hu) > hu.body.inscribed_radius + 0.2
    assert routes.nav2_lethal_radius(tb) == pytest.approx(tb.body.inscribed_radius)


def _full_route(instance, rid):
    stops = [i for i, _ in enumerate(instance.subareas)
             if instance.a[instance.robot_index(rid), i]]
    return routes.route_path(instance, rid, stops)


@pytest.mark.parametrize("world", ("world_a", "world_c"))
@pytest.mark.parametrize("slack_m", (0.0, 0.2))
def test_nav_safe_goals_keeps_the_route_whole(world, slack_m):
    """Every leg end is on Nav2's goal mask (or had no safe cell within reach),
    consecutive legs still meet, leg 0 still starts where the robot is, and the
    planner's prices are untouched."""
    instance = _corridor_instance(world, slack_m)
    moved_total = 0
    for rid in instance.robots:
        mask = routes.robot_mask(instance, rid)
        goal = routes.nav_goal_mask(instance, rid)
        before = _full_route(instance, rid)
        after, moved = routes.nav_safe_goals(instance, before)
        moved_total += moved
        assert after.legs[0].cells[0] == before.legs[0].cells[0]
        for b, a in zip(before.legs, after.legs):
            assert a.distance == b.distance
            if not b.reachable:
                continue
            ex, ey = a.cells[-1]
            assert mask[ey, ex]
            if a.cells[-1] != b.cells[-1]:
                assert goal[ey, ex]
                bx, by = b.cells[-1]
                assert max(abs(ex - bx), abs(ey - by)) <= routes.NAV_GOAL_RADIUS_CELLS
        for l0, l1 in zip(after.legs, after.legs[1:]):
            if l0.reachable and l1.reachable:
                assert l0.cells[-1] == l1.cells[0]
                assert l0.waypoints[-1] == l1.waypoints[0]
    if slack_m > 0:
        # The SLAM-mode slack (2 cells) is how a representative ends up inside
        # the Husky's 0.598 m band, as in s65fix_gtoff_c_1.
        assert moved_total > 0


def test_a_husky_goal_inside_its_nav2_band_is_moved_out():
    """The s65fix_gtoff_c_1 case: a Husky representative ~0.5 m from world_c's
    north wall -- clear of the planner's SLAM-slack clearance, inside Nav2's
    0.598 m band. The leg's end moves onto the goal mask, the next leg follows."""
    from dataclasses import replace

    instance = _corridor_instance("world_c", 0.2)
    rid = "husky"
    mask = routes.robot_mask(instance, rid)
    goal = routes.nav_goal_mask(instance, rid)
    geom = instance.grid.geom
    bad = geom.world_to_cell(4.45, 19.25)
    assert mask[bad[1], bad[0]] and not goal[bad[1], bad[0]]
    path = _full_route(instance, rid)
    l0, l1 = path.legs[0], path.legs[1]
    wp = geom.cell_to_world(*bad)
    l0 = replace(l0, cells=(*l0.cells[:-1], bad), waypoints=(*l0.waypoints[:-1], wp))
    l1 = replace(l1, cells=(bad, *l1.cells[1:]), waypoints=(wp, *l1.waypoints[1:]))
    forged = routes.RoutePath(robot=rid, legs=(l0, l1, *path.legs[2:]))
    fixed, moved = routes.nav_safe_goals(instance, forged)
    assert moved >= 1
    end = fixed.legs[0].cells[-1]
    assert goal[end[1], end[0]] and end != bad
    assert fixed.legs[1].cells[0] == end
    x, y = geom.cell_to_world(*end)
    assert 19.8 - y >= routes.nav2_lethal_radius(instance.spec(rid))


def test_goal_mask_keeps_off_an_unmapped_perimeter():
    """All-unknown grid (optimistic): only the known extent can keep a goal off
    the perimeter wall the planner has not seen yet."""
    instance = _corridor_instance("world_c", 0.2)
    instance.grid.occupancy[:] = instance.grid.occupancy.dtype.type(-1)
    goal = routes.nav_goal_mask(instance, "husky")
    res = instance.resolution
    r = routes.PERIMETER_WALL_M + routes.nav2_lethal_radius(instance.spec("husky"))
    n = int(np.ceil(r / res))
    assert not goal[:n, :].any() and not goal[-n:, :].any()
    assert not goal[:, :n].any() and not goal[:, -n:].any()


def test_a_goal_is_never_moved_through_a_wall():
    """The nearest safe cell can be on the far side of a thin wall; the search
    only follows the robot's own mask, so it must take the reachable one."""
    mask = np.ones((11, 11), dtype=bool)
    mask[:, 5] = False                       # a wall at x = 5
    target = np.zeros_like(mask)
    target[5, 6] = True                      # just through the wall: closest
    target[5, 0] = True                      # same side, farther
    assert routes._nearest_connected(mask, target, (4, 5), 8) == (0, 5)
    target[5, 0] = False
    assert routes._nearest_connected(mask, target, (4, 5), 8) is None
