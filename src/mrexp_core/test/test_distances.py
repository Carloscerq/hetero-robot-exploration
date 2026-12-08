"""``d_ij``: the cached matrix vs a from-scratch recompute, over random map
deltas, plus the cache's keeping decisions.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrexp_core.world import graph
from mrexp_core.world.distances import DistanceCache, matrix_from_scratch
from mrexp_core.world.grid import FREE, OCCUPIED, Grid, GridGeometry
from mrexp_core.world.partition import PartitionConfig, partition
from mrexp_core.world.world_spec import WorldSpec

RES = 0.1


@pytest.fixture
def rooms() -> np.ndarray:
    """Two rooms joined by one gap -- a mask with a bottleneck in it."""
    grid = Grid.unknown(GridGeometry(60, 40, RES))
    grid.occupancy[:] = FREE
    grid.set_rect(2.9, 0.0, 3.1, 4.0, value=OCCUPIED)
    grid.set_rect(2.9, 1.8, 3.1, 2.2, value=FREE)
    return graph.traversable(grid)


@pytest.fixture
def nodes() -> list[tuple[int, int]]:
    return [(2, 2), (10, 30), (55, 5), (40, 20), (25, 35)]


#: How far the C field may sit from the Python reference (tie order only).
REL_TOL = 1e-12

needs_scipy = pytest.mark.skipif(not graph.have_csgraph(), reason="scipy absent")


def test_python_field_is_bit_identical_to_dijkstra(rooms: np.ndarray) -> None:
    """The reference field and the simulator's navigation agree exactly."""
    source = (5, 5)
    field = graph.dijkstra_field_py(rooms, source, RES)
    for goal in [(50, 30), (31, 20), (4, 6), (59, 39)]:
        _, cost = graph.dijkstra(rooms, source, goal, RES)
        assert field[goal[1], goal[0]] == cost


@needs_scipy
def test_c_field_agrees_with_dijkstra(rooms: np.ndarray) -> None:
    """The planner's d_ij and the simulator's navigation agree to the ulp."""
    source = (5, 5)
    field = graph.dijkstra_field(rooms, source, RES)
    for goal in [(50, 30), (31, 20), (4, 6), (59, 39)]:
        _, cost = graph.dijkstra(rooms, source, goal, RES)
        assert field[goal[1], goal[0]] == pytest.approx(cost, rel=REL_TOL)


def _random_mask(rng: np.random.Generator, h: int, w: int, p: float) -> np.ndarray:
    return rng.random((h, w)) > p


@needs_scipy
@pytest.mark.parametrize("seed", range(12))
def test_c_field_equals_python_field_on_random_masks(seed: int) -> None:
    """Every cell, every source, on cluttered masks where the corner rule bites."""
    rng = np.random.default_rng(seed)
    h, w = int(rng.integers(5, 40)), int(rng.integers(5, 40))
    mask = _random_mask(rng, h, w, p=0.15 + 0.2 * rng.random())
    free = np.argwhere(mask)
    picks = free[rng.choice(len(free), size=min(6, len(free)), replace=False)]
    sources = [(int(x), int(y)) for y, x in picks] + [(0, 0), (w - 1, h - 1)]

    fast = graph.dijkstra_fields(mask, sources, RES, backend="scipy")
    for i, source in enumerate(sources):
        ref = graph.dijkstra_field_py(mask, source, RES)
        assert np.array_equal(np.isinf(fast[i]), np.isinf(ref)), source
        finite = np.isfinite(ref)
        np.testing.assert_allclose(fast[i][finite], ref[finite], rtol=REL_TOL, atol=0)


@needs_scipy
def test_c_field_refuses_the_corner_cut() -> None:
    """Two blocked cells touching at a corner are a wall, not a doorway."""
    mask = np.ones((2, 2), dtype=bool)
    mask[0, 1] = mask[1, 0] = False  # only the (0,0)-(1,1) diagonal remains
    field = graph.dijkstra_field(mask, (0, 0), 1.0)
    assert np.isinf(field[1, 1])
    assert field[0, 0] == 0.0


@needs_scipy
def test_c_field_off_the_mask_is_all_inf(rooms: np.ndarray) -> None:
    blocked = (30, 10)
    assert not rooms[blocked[1], blocked[0]]
    out = graph.dijkstra_fields(rooms, [(5, 5), blocked, (-1, 3)], RES, backend="scipy")
    assert np.isfinite(out[0]).any()
    assert np.isinf(out[1]).all() and np.isinf(out[2]).all()


def test_the_backends_agree_through_the_cache(rooms, nodes) -> None:
    """The cache's equality contract holds per backend, and across them."""
    py = DistanceCache(RES, backend="python").matrix(rooms, nodes)
    assert np.array_equal(py, matrix_from_scratch(rooms, nodes, RES, backend="python"))
    if graph.have_csgraph():
        c = DistanceCache(RES, backend="scipy").matrix(rooms, nodes)
        np.testing.assert_allclose(c, py, rtol=REL_TOL, atol=0)


@needs_scipy
def test_missing_fields_are_one_batch_on_one_graph(rooms, nodes) -> None:
    """The point of the C path: |N| misses, one backend call, one graph."""
    cache = DistanceCache(RES, backend="scipy")
    cache.matrix(rooms, nodes)
    assert cache.stats.misses == len(nodes)
    assert cache.stats.batches == 1
    assert cache.stats.graph_builds == 1

    cache.matrix(rooms, [*nodes, (58, 38)])  # same mask: graph reused
    assert cache.stats.batches == 2
    assert cache.stats.graph_builds == 1

    changed = rooms.copy()
    changed[20, 20] = False
    cache.matrix(changed, nodes)  # new mask: one new graph
    assert cache.stats.graph_builds == 2


def test_matrix_equals_from_scratch(rooms, nodes) -> None:
    cache = DistanceCache(RES)
    assert np.array_equal(
        cache.matrix(rooms, nodes), matrix_from_scratch(rooms, nodes, RES)
    )


def test_matrix_is_symmetric_with_a_zero_diagonal(rooms, nodes) -> None:
    """Exactly symmetric, not symmetric to within 1e-16."""
    m = DistanceCache(RES).matrix(rooms, nodes)
    assert np.array_equal(m, m.T)
    assert np.array_equal(np.diag(m), np.zeros(len(nodes)))


def test_the_raw_fields_really_are_asymmetric(rooms, nodes) -> None:
    """Guards the reason the symmetrization exists, so it cannot be dropped."""
    a, b = (2, 2), (40, 20)
    # On the Python reference, whose summation order is fixed and known to be
    # asymmetric here; the C backend may or may not happen to be, which is
    # exactly why nothing downstream may rely on either.
    forward = graph.dijkstra_field_py(rooms, a, RES)[b[1], b[0]]
    backward = graph.dijkstra_field_py(rooms, b, RES)[a[1], a[0]]
    assert forward != backward
    assert forward == pytest.approx(backward, rel=1e-12)


def test_cache_equals_recompute_across_random_map_deltas(rooms, nodes) -> None:
    """30 random deltas, re-asserting equality after each."""
    rng = np.random.default_rng(7)
    mask = rooms.copy()
    cache = DistanceCache(RES)
    cache.matrix(mask, nodes)

    for _ in range(30):
        # Unknown space resolving into walls: the mask only ever loses cells.
        ys = rng.integers(0, mask.shape[0], size=12)
        xs = rng.integers(0, mask.shape[1], size=12)
        mask = mask.copy()
        mask[ys, xs] = False

        assert np.array_equal(
            cache.matrix(mask, nodes), matrix_from_scratch(mask, nodes, RES)
        )

    # The mask only ever shrank, so the incremental path ran and the reset path
    # did not -- without which the assertions above compare a recompute against a
    # recompute and prove nothing.
    assert cache.stats.resets == 0
    assert cache.stats.invalidated > 0
    # A delta in the connected free space invalidates every row.
    assert cache.stats.kept_across_delta == 0


def test_an_unchanged_mask_recomputes_nothing(rooms, nodes) -> None:
    """Most cycles at 1-2 Hz have no map delta; those must be free."""
    cache = DistanceCache(RES)
    cache.matrix(rooms, nodes)
    misses = cache.stats.misses
    cache.matrix(rooms, nodes)
    cache.matrix(rooms, nodes)
    assert cache.stats.misses == misses == len(nodes)
    assert cache.stats.hits == 2 * len(nodes)


def test_a_delta_unreachable_from_a_source_keeps_its_field() -> None:
    """The incremental win, and the soundness argument, in one case."""
    grid = Grid.unknown(GridGeometry(60, 20, RES))
    grid.occupancy[:] = FREE
    grid.set_rect(3.0, 0.0, 3.2, 2.0, value=OCCUPIED)  # sealed partition
    mask = graph.traversable(grid)
    left, right = (5, 10), (50, 10)

    cache = DistanceCache(RES)
    cache.matrix(mask, [left, right])
    assert cache.stats.misses == 2

    changed = mask.copy()  # wall a cell deep inside the right-hand room
    changed[10, 45] = False
    cache.matrix(changed, [left, right])

    assert cache.stats.kept_across_delta == 1  # the left field cannot change
    assert cache.stats.invalidated == 1
    assert np.array_equal(
        cache.matrix(changed, [left, right]),
        matrix_from_scratch(changed, [left, right], RES),
    )


def test_gained_cells_reset_the_whole_cache(rooms, nodes) -> None:
    """Distances can only *fall* when the mask grows, and anywhere at all."""
    cache = DistanceCache(RES)
    cache.matrix(rooms, nodes)
    wider = rooms.copy()
    wider[0:40, 29:32] = True  # knock the dividing wall out entirely

    cache.matrix(wider, nodes)
    assert cache.stats.resets == 1
    assert cache.stats.misses == 2 * len(nodes)
    assert np.array_equal(
        cache.matrix(wider, nodes), matrix_from_scratch(wider, nodes, RES)
    )


def test_a_node_the_robot_cannot_stand_on_gives_an_infinite_row(rooms) -> None:
    """The reachability half of ``a_rh``: never snapped away."""
    blocked = (30, 10)  # inside the dividing wall
    assert not rooms[blocked[1], blocked[0]]
    m = DistanceCache(RES).matrix(rooms, [(5, 5), blocked])
    assert np.isinf(m[1]).all()
    assert np.isinf(m[:, 1]).all()


def test_an_enclosed_region_is_unreachable_not_merely_far() -> None:
    grid = Grid.unknown(GridGeometry(40, 40, RES))
    grid.occupancy[:] = FREE
    grid.set_rect(1.0, 1.0, 3.0, 3.0, value=OCCUPIED)
    grid.set_rect(1.2, 1.2, 2.8, 2.8, value=FREE)  # a sealed courtyard
    mask = graph.traversable(grid)

    m = DistanceCache(RES).matrix(mask, [(5, 5), (20, 20)])
    assert np.isinf(m[0, 1]) and np.isinf(m[1, 0])


def test_a_new_node_costs_exactly_one_field(rooms, nodes) -> None:
    """A subarea appearing in a later partition reuses every other row."""
    cache = DistanceCache(RES)
    cache.matrix(rooms, nodes)
    cache.matrix(rooms, [*nodes, (58, 38)])
    assert cache.stats.misses == len(nodes) + 1


def test_lru_bound_is_respected_across_calls(rooms) -> None:
    """The bound still holds between calls -- it is the memory ceiling."""
    cache = DistanceCache(RES, max_fields=4)
    for cell in [(5, 5), (6, 6), (7, 7), (8, 8), (9, 9), (10, 10)]:
        cache.distance(rooms, cell, (20, 20))
    assert cache.fields_held <= 5  # 4 sources + the shared target's own field
    assert cache.stats.evicted > 0


def test_an_lru_bound_below_the_node_count_does_not_thrash(rooms) -> None:
    """A soft bound: otherwise a call evicts fields it still needs itself."""
    nodes = [(2 + i, 2 + i) for i in range(10)]
    cache = DistanceCache(RES, max_fields=4)
    cache.matrix(rooms, nodes)
    assert cache.fields_held == len(nodes)

    cache.matrix(rooms, nodes)
    assert cache.stats.misses == len(nodes)  # second call recomputed nothing
    assert cache.stats.hits == len(nodes)


def test_distance_agrees_with_the_matrix(rooms, nodes) -> None:
    cache = DistanceCache(RES)
    m = cache.matrix(rooms, nodes)
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            assert cache.distance(rooms, a, b) == m[i, j]


def test_metric_distances_are_resolution_independent() -> None:
    """The same world at two resolutions must be the same number of metres."""
    coarse = Grid.unknown(GridGeometry(50, 50, 0.2))
    coarse.occupancy[:] = FREE
    fine = Grid.unknown(GridGeometry(100, 100, 0.1))
    fine.occupancy[:] = FREE

    a = DistanceCache(0.2).matrix(graph.traversable(coarse), [(5, 5), (45, 25)])
    b = DistanceCache(0.1).matrix(graph.traversable(fine), [(10, 10), (90, 50)])
    assert a[0, 1] == pytest.approx(b[0, 1], rel=1e-9)


def test_a_mask_of_a_different_shape_resets(rooms, nodes) -> None:
    cache = DistanceCache(RES)
    cache.matrix(rooms, nodes)
    other = np.ones((20, 20), dtype=bool)
    cache.matrix(other, [(1, 1), (18, 18)])
    assert cache.stats.resets == 1
    assert cache.fields_held == 2


def test_per_robot_masks_give_genuinely_different_distances() -> None:
    """One cache per robot: the Husky's d_ij is not the TurtleBot's."""
    from mrexp_core.fleet import RobotSpec

    ws = WorldSpec.load("world_a")
    grid = ws.to_grid()
    nodes = [grid.geom.world_to_cell(*ws.base[:2]), grid.geom.world_to_cell(3.0, 16.0)]

    out = {}
    for name in ("husky", "turtlebot"):
        spec = RobotSpec.load(name)
        mask = graph.traversable(grid, spec.terrain, spec.body.inscribed_radius)
        out[name] = DistanceCache(grid.resolution).matrix(mask, nodes)[0, 1]

    assert np.isinf(out["husky"])  # 0.67 m robot, 0.6 m doorway
    assert np.isfinite(out["turtlebot"])


def test_matrix_over_a_real_partition(rooms) -> None:
    """End-to-end with unit 1: every subarea representative is a node."""
    grid = WorldSpec.load("world_a").to_grid().blank_like()
    subareas = partition(grid, PartitionConfig(block_m=4.0))
    nodes = [h.rep_cell for h in subareas]
    mask = graph.traversable(grid)

    cache = DistanceCache(grid.resolution)
    m = cache.matrix(mask, nodes)
    assert m.shape == (len(subareas), len(subareas))
    assert np.isfinite(m).all()  # blank map: optimism makes everything reachable
    assert np.array_equal(m, matrix_from_scratch(mask, nodes, grid.resolution))
