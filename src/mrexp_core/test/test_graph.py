"""Traversability and shortest paths: the a_rh / footprint policy."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mrexp_core.world import graph
from mrexp_core.world.grid import FREE, OCCUPIED, UNKNOWN, Grid, GridGeometry
from mrexp_core.world.terrain import FLAT, NARROW, ROUGH


@pytest.fixture
def corridor() -> Grid:
    """Two 4 m rooms joined by a 1 m gap, with the gap tagged ``narrow``."""
    grid = Grid.unknown(GridGeometry(100, 50, 0.1))
    grid.occupancy[:] = FREE
    grid.set_rect(4.9, 0.0, 5.1, 5.0, value=OCCUPIED)
    grid.set_rect(4.9, 2.0, 5.1, 3.0, value=FREE, tag=NARROW)
    return grid


def test_dijkstra_matches_euclidean_distance_in_open_space() -> None:
    grid = Grid.unknown(GridGeometry(50, 50, 0.1))
    grid.occupancy[:] = FREE
    mask = graph.traversable(grid)
    start = grid.geom.world_to_cell(0.5, 0.5)
    goal = grid.geom.world_to_cell(4.5, 2.5)
    _, cost = graph.dijkstra(mask, start, goal, grid.resolution)
    straight = math.hypot(4.0, 2.0)
    # 8-connected on a grid cannot beat the straight line, and overshoots it by
    # a bounded amount.
    assert straight <= cost <= straight * 1.09


def test_dijkstra_equals_brute_force_on_a_tiny_grid() -> None:
    """Dijkstra vs an exhaustive DFS over simple paths on a tiny grid."""
    grid = Grid.unknown(GridGeometry(5, 3, 1.0))
    grid.occupancy[:] = FREE
    grid.set_rect(2.0, 0.0, 3.0, 2.0, value=OCCUPIED)
    mask = graph.traversable(grid)

    def brute(start, goal):
        best = math.inf

        def walk(cell, seen, cost):
            nonlocal best
            if cost >= best:
                return
            if cell == goal:
                best = cost
                return
            x, y = cell
            for dx, dy, step in graph._NEIGHBOURS:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < grid.width and 0 <= ny < grid.height):
                    continue
                if not mask[ny, nx] or (nx, ny) in seen:
                    continue
                if dx and dy and not (mask[y, nx] and mask[ny, x]):
                    continue
                walk((nx, ny), seen | {(nx, ny)}, cost + step)

        walk(start, {start}, 0.0)
        return best

    for start, goal in [((0, 0), (4, 0)), ((0, 2), (4, 1)), ((0, 1), (4, 2))]:
        _, cost = graph.dijkstra(mask, start, goal, grid.resolution)
        assert cost == pytest.approx(brute(start, goal), abs=1e-9), (start, goal)


def test_no_path_returns_infinity() -> None:
    grid = Grid.unknown(GridGeometry(20, 10, 0.5))
    grid.occupancy[:] = FREE
    grid.set_rect(4.5, 0.0, 5.0, 5.0, value=OCCUPIED)
    mask = graph.traversable(grid)
    path, cost = graph.dijkstra(
        mask, grid.geom.world_to_cell(1.0, 1.0), grid.geom.world_to_cell(8.0, 1.0),
        grid.resolution,
    )
    assert path == [] and cost == math.inf


def test_diagonals_cannot_cut_through_a_corner() -> None:
    grid = Grid.unknown(GridGeometry(3, 3, 1.0))
    grid.occupancy[:] = FREE
    grid.occupancy[0, 1] = OCCUPIED
    grid.occupancy[1, 0] = OCCUPIED
    mask = graph.traversable(grid)
    path, cost = graph.dijkstra(mask, (0, 0), (1, 1), 1.0)
    assert path == [] or cost > math.sqrt(2.0)


def test_narrow_gap_excludes_the_wide_robot(corridor: Grid) -> None:
    """a_rh, measured rather than declared: the Husky's own width blocks it."""
    start = corridor.geom.world_to_cell(2.0, 2.5)
    goal = corridor.geom.world_to_cell(8.0, 2.5)

    wide = graph.traversable(corridor, [FLAT, ROUGH], clearance_m=0.335)
    _, wide_cost = graph.dijkstra(wide, start, goal, corridor.resolution)
    assert wide_cost == math.inf

    slim = graph.traversable(corridor, [FLAT, NARROW], clearance_m=0.171)
    _, slim_cost = graph.dijkstra(slim, start, goal, corridor.resolution)
    assert math.isfinite(slim_cost)


def test_clearance_alone_blocks_a_gap_too_tight_for_the_body(corridor: Grid) -> None:
    """Even with the tag allowed, a 1 m gap does not admit a 1.2 m clearance."""
    mask = graph.traversable(corridor, [FLAT, NARROW], clearance_m=0.6)
    start = corridor.geom.world_to_cell(2.0, 2.5)
    goal = corridor.geom.world_to_cell(8.0, 2.5)
    _, cost = graph.dijkstra(mask, start, goal, corridor.resolution)
    assert cost == math.inf


def test_rough_zone_blocks_the_robot_without_the_tag() -> None:
    grid = Grid.unknown(GridGeometry(60, 20, 0.1))
    grid.occupancy[:] = FREE
    grid.set_rect(2.5, 0.0, 3.5, 2.0, tag=ROUGH)  # a band across the corridor
    start = grid.geom.world_to_cell(1.0, 1.0)
    goal = grid.geom.world_to_cell(5.0, 1.0)

    flat_only = graph.traversable(grid, [FLAT], clearance_m=0.0)
    assert graph.dijkstra(flat_only, start, goal, grid.resolution)[1] == math.inf

    climber = graph.traversable(grid, [FLAT, ROUGH], clearance_m=0.0)
    assert math.isfinite(graph.dijkstra(climber, start, goal, grid.resolution)[1])


def test_unknown_is_traversable_only_when_optimistic() -> None:
    """Unknown space is traversable, with the pessimistic variant as a flag."""
    grid = Grid.unknown(GridGeometry(20, 10, 0.5))
    grid.set_rect(0.0, 0.0, 2.0, 5.0, value=FREE)
    assert (grid.occupancy == UNKNOWN).any()
    start = grid.geom.world_to_cell(1.0, 1.0)
    goal = grid.geom.world_to_cell(8.0, 1.0)

    optimistic = graph.traversable(grid, optimistic=True)
    assert math.isfinite(graph.dijkstra(optimistic, start, goal, grid.resolution)[1])
    pessimistic = graph.traversable(grid, optimistic=False)
    assert graph.dijkstra(pessimistic, start, goal, grid.resolution)[1] == math.inf


def test_dilate_grows_by_the_requested_radius() -> None:
    mask = np.zeros((11, 11), dtype=bool)
    mask[5, 5] = True
    grown = graph.dilate(mask, 2)
    assert grown[5, 3] and grown[3, 5] and not grown[5, 2]
    assert graph.dilate(mask, 0)[5, 5] and graph.dilate(mask, 0).sum() == 1


def test_nearest_allowed_snaps_a_goal_out_of_the_inflation_band() -> None:
    grid = Grid.unknown(GridGeometry(20, 20, 0.1))
    grid.occupancy[:] = FREE
    grid.set_rect(0.0, 0.0, 0.3, 2.0, value=OCCUPIED)
    mask = graph.traversable(grid, clearance_m=0.3)
    cell = grid.geom.world_to_cell(0.35, 1.0)
    assert not mask[cell[1], cell[0]]
    snapped = graph.nearest_allowed(mask, cell)
    assert snapped is not None and mask[snapped[1], snapped[0]]


def test_nearest_allowed_gives_up_rather_than_searching_forever() -> None:
    mask = np.zeros((50, 50), dtype=bool)
    assert graph.nearest_allowed(mask, (10, 10)) is None


def test_simplify_keeps_only_corners() -> None:
    straight = [(0, 0), (1, 0), (2, 0), (3, 0)]
    assert graph.simplify(straight) == [(0, 0), (3, 0)]
    bent = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]
    assert graph.simplify(bent) == [(0, 0), (2, 0), (2, 2)]


def test_path_length_matches_dijkstra_cost() -> None:
    grid = Grid.unknown(GridGeometry(30, 30, 0.2))
    grid.occupancy[:] = FREE
    grid.set_rect(2.0, 0.0, 2.4, 4.0, value=OCCUPIED)
    mask = graph.traversable(grid)
    path, cost = graph.dijkstra(
        mask, grid.geom.world_to_cell(0.5, 0.5), grid.geom.world_to_cell(5.0, 5.0),
        grid.resolution,
    )
    assert graph.path_length(path, grid.resolution) == pytest.approx(cost, rel=1e-9)


def test_astar_equals_dijkstra_on_random_maps() -> None:
    """On random obstacles, A* returns the same cost as the reference."""
    rng = np.random.default_rng(12345)
    for trial in range(25):
        grid = Grid.unknown(GridGeometry(40, 30, 0.1))
        grid.occupancy[:] = FREE
        blocked = rng.random(grid.geom.shape) < 0.22
        grid.occupancy[blocked] = OCCUPIED
        mask = graph.traversable(grid)
        start = (0, 0)
        goal = (grid.width - 1, grid.height - 1)
        mask[start[1], start[0]] = True
        mask[goal[1], goal[0]] = True

        ref_path, ref_cost = graph.dijkstra(mask, start, goal, grid.resolution)
        fast_path, fast_cost = graph.astar(mask, start, goal, grid.resolution)
        if math.isinf(ref_cost):
            assert math.isinf(fast_cost), trial
            assert fast_path == []
            continue
        assert fast_cost == pytest.approx(ref_cost, rel=1e-9), trial
        assert graph.path_length(fast_path, grid.resolution) == pytest.approx(
            fast_cost, rel=1e-9
        )
        assert fast_path[0] == start and fast_path[-1] == goal


def test_astar_handles_an_unreachable_or_invalid_goal() -> None:
    grid = Grid.unknown(GridGeometry(20, 20, 0.1))
    grid.occupancy[:] = FREE
    grid.set_rect(0.0, 0.0, 2.0, 1.0, value=OCCUPIED)
    mask = graph.traversable(grid)
    inside_wall = grid.geom.world_to_cell(0.5, 0.5)
    assert graph.astar(mask, (15, 15), inside_wall, grid.resolution) == ([], math.inf)
    assert graph.astar(mask, inside_wall, (15, 15), grid.resolution) == ([], math.inf)


def _open(w=10, h=10):
    geom = GridGeometry(width=w, height=h, resolution=0.1)
    return np.ones(geom.shape, dtype=bool)


def test_line_of_sight_is_clear_across_open_space():
    mask = _open()
    assert graph.line_of_sight(mask, (0, 0), (9, 9))
    assert graph.line_of_sight(mask, (3, 7), (3, 7))


def test_line_of_sight_sees_a_wall_it_crosses():
    mask = _open()
    mask[:, 5] = False
    assert not graph.line_of_sight(mask, (0, 0), (9, 0))
    assert graph.line_of_sight(mask, (0, 0), (4, 9))


def test_line_of_sight_does_not_slip_through_a_diagonal_pinch():
    """Two blocked cells touching only at a corner are not a gap."""
    mask = _open()
    mask[1, 2] = False
    mask[2, 1] = False
    assert not graph.line_of_sight(mask, (1, 1), (2, 2))


def test_line_of_sight_refuses_to_leave_the_grid():
    mask = _open()
    assert not graph.line_of_sight(mask, (0, 0), (20, 0))
    assert not graph.line_of_sight(mask, (0, 0), (-3, 0))


def test_line_cells_includes_both_endpoints_and_no_duplicates():
    cells = graph.line_cells((0, 0), (4, 2))
    assert cells[0] == (0, 0) and cells[-1] == (4, 2)
    assert len(cells) == len(set(cells))
    assert graph.line_cells((3, 3), (3, 3)) == [(3, 3)]
