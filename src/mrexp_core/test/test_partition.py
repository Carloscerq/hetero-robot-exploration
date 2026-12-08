"""Subareas: the covering invariant, id stability across a map delta, and
representatives that are standable, on-tag and clear of walls.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrexp_core.world import partition as part
from mrexp_core.world.graph import dilate
from mrexp_core.world.grid import FREE, OCCUPIED, Grid, GridGeometry
from mrexp_core.world.partition import PartitionConfig, Subarea, partition
from mrexp_core.world.terrain import FLAT, NARROW, ROUGH
from mrexp_core.world.world_spec import WorldSpec


@pytest.fixture
def blank_world_a() -> Grid:
    """world_a's terrain, nothing explored: what a mission starts from."""
    return WorldSpec.load("world_a").to_grid().blank_like()


def test_partition_covers_every_unknown_cell(blank_world_a: Grid) -> None:
    """``Σ_h u_h == unknown cells``: the module's headline invariant."""
    subareas = partition(blank_world_a)
    assert part.total_unknown(subareas) == int(blank_world_a.unknown_mask().sum())


def test_covering_invariant_holds_after_partial_exploration(
    blank_world_a: Grid,
) -> None:
    truth = WorldSpec.load("world_a").to_grid()
    cells = [(ix, iy) for iy in range(0, 60) for ix in range(0, 60)]
    blank_world_a.reveal(cells, truth)

    subareas = partition(blank_world_a)
    assert part.total_unknown(subareas) == int(blank_world_a.unknown_mask().sum())
    # ...and the fully-revealed corner has dropped out of H entirely.
    assert all(h.cells[2] >= 60 or h.cells[3] >= 60 for h in subareas)


def test_a_fully_known_map_has_no_subareas() -> None:
    grid = Grid.unknown(GridGeometry(60, 60, 0.1))
    grid.occupancy[:] = FREE
    assert partition(grid) == []


def test_ids_are_stable_under_a_map_delta(blank_world_a: Grid) -> None:
    """Stickiness compares assignments between horizons by id."""
    before = {h.id: h for h in partition(blank_world_a)}

    truth = WorldSpec.load("world_a").to_grid()
    blank_world_a.reveal(
        [(ix, iy) for iy in range(0, 40) for ix in range(0, 40)], truth
    )
    after = {h.id: h for h in partition(blank_world_a)}

    assert set(after) <= set(before)
    for hid, h in after.items():
        assert h.block == before[hid].block
        assert h.cells == before[hid].cells
        assert h.unknown_cells <= before[hid].unknown_cells


def test_block_size_is_metric_not_cell_based() -> None:
    """Same world, two resolutions -> the same subarea count and the same ids."""
    coarse = Grid.unknown(GridGeometry(100, 100, 0.2))  # 20 x 20 m
    fine = Grid.unknown(GridGeometry(200, 200, 0.1))  # the same 20 x 20 m

    a = partition(coarse, PartitionConfig(block_m=4.0))
    b = partition(fine, PartitionConfig(block_m=4.0))

    assert len(a) == len(b) == 25
    assert [h.id for h in a] == [h.id for h in b]
    for coarse_h, fine_h in zip(a, b):
        assert coarse_h.bounds_m == pytest.approx(fine_h.bounds_m)


def test_unknown_area_is_metric_and_resolution_independent() -> None:
    coarse = partition(Grid.unknown(GridGeometry(100, 100, 0.2)))
    fine = partition(Grid.unknown(GridGeometry(200, 200, 0.1)))
    assert sum(h.unknown_area for h in coarse) == pytest.approx(20.0 * 20.0)
    assert sum(h.unknown_area for h in fine) == pytest.approx(20.0 * 20.0)


def test_tag_is_the_dominant_tag_and_the_full_set_is_retained() -> None:
    """A block that is mostly ``rough`` is a ``rough`` subarea -- but remembers."""
    grid = Grid.unknown(GridGeometry(40, 40, 0.1))
    grid.set_rect(0.0, 0.0, 4.0, 3.0, tag=ROUGH)  # 3 m of a 4 m block

    (h,) = partition(grid, PartitionConfig(block_m=4.0))
    assert h.tag == ROUGH
    assert h.tags == frozenset({FLAT, ROUGH})
    assert h.is_mixed_terrain


def test_a_single_tag_block_is_not_mixed() -> None:
    grid = Grid.unknown(GridGeometry(40, 40, 0.1))
    grid.terrain[:] = 0  # all flat
    (h,) = partition(grid, PartitionConfig(block_m=4.0))
    assert h.tag == FLAT
    assert h.tags == frozenset({FLAT})
    assert not h.is_mixed_terrain


def test_occupied_cells_do_not_vote_on_the_tag() -> None:
    """Terrain under a wall is not terrain anyone drives on."""
    grid = Grid.unknown(GridGeometry(40, 40, 0.1))
    grid.set_rect(0.0, 0.0, 4.0, 3.0, value=OCCUPIED, tag=NARROW)  # walled off
    grid.set_rect(0.0, 3.0, 4.0, 4.0, tag=ROUGH)  # the only standable strip

    (h,) = partition(grid, PartitionConfig(block_m=4.0))
    assert h.tag == ROUGH
    assert NARROW not in h.tags


def test_representative_is_standable_on_tag_and_inside_its_block() -> None:
    grid = WorldSpec.load("world_a").to_grid().blank_like()
    grid.occupancy[grid.terrain == 0] = FREE  # known-free flat, unknown elsewhere

    for h in partition(grid, PartitionConfig(clearance_m=0.35)):
        ix, iy = h.rep_cell
        ix0, iy0, ix1, iy1 = h.cells
        assert ix0 <= ix <= ix1 and iy0 <= iy <= iy1
        assert grid.occupancy[iy, ix] != OCCUPIED
        assert grid.terrain_at(*h.rep_pose) == h.tag


def test_representative_keeps_clear_of_walls() -> None:
    """A node pressed against a wall is unreachable for the widest robot."""
    grid = Grid.unknown(GridGeometry(40, 40, 0.1))
    grid.set_rect(0.0, 0.0, 4.0, 1.0, value=OCCUPIED)  # 1 m wall along the south

    (h,) = partition(grid, PartitionConfig(block_m=4.0, clearance_m=0.5))
    blocked = dilate(grid.occupied_mask(), 5)
    ix, iy = h.rep_cell
    assert not blocked[iy, ix]


def test_representative_does_not_hug_the_map_border() -> None:
    """Outside the grid is a wall (``Grid.value_at``), so the border is not open."""
    grid = Grid.unknown(GridGeometry(40, 40, 0.1))
    (h,) = partition(grid, PartitionConfig(block_m=4.0, clearance_m=0.5))
    ix, iy = h.rep_cell
    assert 5 <= ix <= 34 and 5 <= iy <= 34


def test_representative_is_near_the_unexplored_mass() -> None:
    """Half-explored block: the node belongs on the half still to be swept."""
    grid = Grid.unknown(GridGeometry(40, 40, 0.1))
    grid.set_rect(0.0, 0.0, 4.0, 2.0, value=FREE)  # south half already known

    (h,) = partition(grid, PartitionConfig(block_m=4.0))
    _, iy = h.rep_cell
    assert iy >= 20


def test_partition_is_deterministic_and_id_ordered(blank_world_a: Grid) -> None:
    first = partition(blank_world_a)
    second = partition(blank_world_a)
    assert first == second
    assert [h.id for h in first] == sorted(h.id for h in first)


def test_min_unknown_cells_filters_crumbs(blank_world_a: Grid) -> None:
    truth = WorldSpec.load("world_a").to_grid()
    blank_world_a.reveal(
        [(ix, iy) for iy in range(0, 39) for ix in range(0, 200)], truth
    )
    kept = partition(blank_world_a, PartitionConfig(min_unknown_cells=200))
    assert all(h.unknown_cells >= 200 for h in kept)
    assert len(kept) < len(partition(blank_world_a))


def test_require_frontier_drops_unreachable_pockets() -> None:
    """A sealed unknown pocket is not a target."""
    grid = Grid.unknown(GridGeometry(120, 40, 0.1))
    grid.occupancy[:] = FREE
    grid.set_rect(0.0, 0.0, 4.0, 4.0, value=None)  # no-op; explicit about intent
    # Block 0: unknown, open to the known-free world -> a frontier.
    grid.set_rect(0.5, 0.5, 3.5, 3.5, value=-1)
    # Block 2: unknown, sealed behind a ring of wall -> no frontier.
    grid.set_rect(8.2, 0.2, 11.8, 3.8, value=OCCUPIED)
    grid.set_rect(8.6, 0.6, 11.4, 3.4, value=-1)

    cfg = PartitionConfig(block_m=4.0)
    assert {h.block[0] for h in partition(grid, cfg)} == {0, 2}

    frontier_only = partition(grid, PartitionConfig(block_m=4.0, require_frontier=True))
    assert {h.block[0] for h in frontier_only} == {0}


def test_ragged_edge_blocks_are_clipped_to_the_grid() -> None:
    """A world that is not a whole number of blocks wide still covers fully."""
    grid = Grid.unknown(GridGeometry(50, 50, 0.1))  # 5 x 5 m in 4 m blocks
    subareas = partition(grid, PartitionConfig(block_m=4.0))

    assert len(subareas) == 4
    assert part.total_unknown(subareas) == 50 * 50
    for h in subareas:
        ix0, iy0, ix1, iy1 = h.cells
        assert ix1 < 50 and iy1 < 50


def test_bounds_m_respects_a_shifted_grid_origin() -> None:
    """A tier-2 SLAM map's origin is not (0, 0)."""
    grid = Grid.unknown(GridGeometry(40, 40, 0.1, origin_x=-2.0, origin_y=5.0))
    (h,) = partition(grid, PartitionConfig(block_m=4.0))
    assert h.bounds_m == pytest.approx((-2.0, 5.0, 2.0, 9.0))
    x, y = h.rep_pose
    assert -2.0 <= x <= 2.0 and 5.0 <= y <= 9.0


def test_subarea_is_hashable_and_frozen() -> None:
    """Solvers key dicts on subareas; the dataclass must not drift."""
    grid = Grid.unknown(GridGeometry(40, 40, 0.1))
    (h,) = partition(grid, PartitionConfig(block_m=4.0))
    assert isinstance(h, Subarea)
    assert len({h, h}) == 1
    with pytest.raises(Exception):
        h.unknown_cells = 0  # type: ignore[misc]


def test_clearance_map_treats_outside_the_grid_as_blocked() -> None:
    free = np.zeros((10, 10), dtype=bool)
    clear = part._clearance_map(free, levels=3)
    assert clear[0, 0] == 0  # a corner is as enclosed as it looks
    assert clear[5, 5] == 3  # the middle is wide open
