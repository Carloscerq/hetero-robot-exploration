"""Grid geometry, ROS interop and the cell walkers."""

from __future__ import annotations

import numpy as np
import pytest

from mrexp_core.world.grid import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    Grid,
    GridGeometry,
    bresenham,
)
from mrexp_core.world.terrain import NARROW, ROUGH


@pytest.fixture
def geom() -> GridGeometry:
    return GridGeometry(width=20, height=10, resolution=0.5)


def test_world_cell_roundtrip(geom: GridGeometry) -> None:
    for x, y in [(0.0, 0.0), (0.25, 0.25), (9.99, 4.99), (3.3, 1.7)]:
        ix, iy = geom.world_to_cell(x, y)
        cx, cy = geom.cell_to_world(ix, iy)
        assert abs(cx - x) <= geom.resolution
        assert abs(cy - y) <= geom.resolution
        assert geom.world_to_cell(cx, cy) == (ix, iy)


def test_origin_offset_is_honoured() -> None:
    geom = GridGeometry(10, 10, 1.0, origin_x=-5.0, origin_y=-5.0)
    assert geom.world_to_cell(-5.0, -5.0) == (0, 0)
    assert geom.world_to_cell(0.0, 0.0) == (5, 5)


def test_out_of_bounds_reads_as_wall(geom: GridGeometry) -> None:
    grid = Grid.unknown(geom)
    grid.occupancy[:] = FREE
    assert grid.value_at(-1.0, 0.0) == OCCUPIED
    assert grid.value_at(1000.0, 0.0) == OCCUPIED


def test_terrain_defaults_to_flat_and_survives_blanking(geom: GridGeometry) -> None:
    grid = Grid.unknown(geom)
    grid.set_rect(1.0, 1.0, 3.0, 3.0, tag=ROUGH)
    grid.set_rect(4.0, 1.0, 5.0, 2.0, tag=NARROW)
    blank = grid.blank_like()
    assert (blank.occupancy == UNKNOWN).all()
    # Terrain is ground truth, not sensed: a fresh map still knows the tags.
    assert np.array_equal(blank.terrain, grid.terrain)
    assert blank.terrain_at(2.0, 2.0) == ROUGH


def test_coverage_counts_only_observable_free_space(geom: GridGeometry) -> None:
    truth = Grid.unknown(geom)
    truth.occupancy[:] = OCCUPIED
    truth.set_rect(0.0, 0.0, 5.0, 5.0, value=FREE)
    known = truth.blank_like()
    assert known.coverage(truth) == 0.0
    known.occupancy[:] = truth.occupancy
    assert known.coverage(truth) == 1.0


def test_reveal_copies_truth_and_counts_only_new_cells(geom: GridGeometry) -> None:
    truth = Grid.unknown(geom)
    truth.occupancy[:] = FREE
    truth.set_rect(2.0, 2.0, 3.0, 3.0, value=OCCUPIED)
    known = truth.blank_like()
    cells = [(ix, iy) for ix in range(6) for iy in range(6)]
    first = known.reveal(cells, truth)
    assert first == 36
    assert known.reveal(cells, truth) == 0  # nothing new the second time
    assert known.value_at(2.25, 2.25) == OCCUPIED


def test_reveal_ignores_out_of_bounds_cells(geom: GridGeometry) -> None:
    truth = Grid.unknown(geom)
    truth.occupancy[:] = FREE
    known = truth.blank_like()
    assert known.reveal([(-5, -5), (0, 0), (999, 999)], truth) == 1


def test_merge_known_beats_unknown(geom: GridGeometry) -> None:
    truth = Grid.unknown(geom)
    truth.occupancy[:] = FREE
    a, b = truth.blank_like(), truth.blank_like()
    a.reveal([(0, 0), (1, 0)], truth)
    b.reveal([(5, 5)], truth)
    learned = a.merge_from(b)
    assert learned == 1
    assert a.is_free(5, 5) and a.is_free(0, 0)


def test_merge_rejects_mismatched_geometry(geom: GridGeometry) -> None:
    other = Grid.unknown(GridGeometry(5, 5, 0.5))
    with pytest.raises(ValueError):
        Grid.unknown(geom).merge_from(other)


def test_ros_roundtrip_thresholds_probabilities() -> None:
    """SLAM publishes 0..100; both tiers must end up with the same three values."""
    data = [-1, 0, 50, 51, 100]
    grid = Grid.from_ros_data(data, width=5, height=1, resolution=0.1)
    assert list(grid.occupancy[0]) == [UNKNOWN, FREE, FREE, OCCUPIED, OCCUPIED]
    assert grid.to_ros_data() == [UNKNOWN, FREE, FREE, OCCUPIED, OCCUPIED]


def test_unknown_count_in_rect_is_u_h(geom: GridGeometry) -> None:
    grid = Grid.unknown(geom)
    assert grid.unknown_count_in_rect(0.0, 0.0, 1.0, 1.0) == 4  # 0.5 m cells
    grid.set_rect(0.0, 0.0, 1.0, 1.0, value=FREE)
    assert grid.unknown_count_in_rect(0.0, 0.0, 1.0, 1.0) == 0


def test_bresenham_is_symmetric_and_connected() -> None:
    line = bresenham(0, 0, 7, 3)
    assert line[0] == (0, 0) and line[-1] == (7, 3)
    assert list(reversed(bresenham(7, 3, 0, 0))) == line
    for (x0, y0), (x1, y1) in zip(line, line[1:]):
        assert max(abs(x1 - x0), abs(y1 - y0)) == 1


def test_grid_rejects_wrong_shaped_arrays(geom: GridGeometry) -> None:
    with pytest.raises(ValueError, match="shape"):
        Grid(geom, np.zeros((3, 3), dtype=np.int8))


from mrexp_core.world.grid import GridGeometry as _GG  # noqa: E402


def _occ(geom, rows):
    g = Grid.unknown(geom)
    g.occupancy[:] = np.asarray(rows, dtype=np.int8)
    return g


def test_reprojection_onto_the_same_lattice_is_a_copy():
    geom = _GG(3, 2, 0.1)
    g = _occ(geom, [[0, 100, -1], [0, 0, 100]])
    out = g.reprojected(geom)
    np.testing.assert_array_equal(out.occupancy, g.occupancy)
    out.occupancy[0, 0] = 100
    assert g.occupancy[0, 0] == 0


def test_reprojection_reproduces_the_s4_crash_shapes():
    """A 218 x 119 map against world_a's 200 x 200."""
    union = Grid.unknown(_GG(119, 218, 0.1, origin_x=-1.0, origin_y=-1.0))
    union.occupancy[11, 11] = 100  # world cell (1, 1): 1.0 m in from the union origin
    world = _GG(200, 200, 0.1)
    out = union.reprojected(world)
    assert out.occupancy.shape == (200, 200)
    assert out.occupancy[1, 1] == 100
    assert (out.occupancy != -1).sum() == 1
    # comparable now: coverage no longer broadcasts two shapes
    truth = Grid.unknown(world)
    truth.occupancy[:] = 0
    assert 0.0 <= out.coverage(truth) <= 1.0


def test_reprojection_leaves_cells_outside_the_source_unknown():
    src = _occ(_GG(2, 1, 0.1, origin_x=0.1), [[0, 100]])
    out = src.reprojected(_GG(4, 1, 0.1))
    np.testing.assert_array_equal(out.occupancy, [[-1, 0, 100, -1]])


def test_reprojection_refuses_a_resolution_mismatch():
    with pytest.raises(ValueError, match="resolution"):
        Grid.unknown(_GG(2, 2, 0.05)).reprojected(_GG(2, 2, 0.1))


def test_a_float32_resolution_is_the_same_lattice():
    """What grid_from_msg produces from a real map: res 0.10000000149."""
    world = _GG(4, 3, 0.1)
    received = _GG(4, 3, float(np.float32(0.1)))
    assert received != world and received.same_lattice(world)
    src = _occ(received, [[0, 100, -1, 0]] * 3)
    out = src.reprojected(world)
    assert out.geom == world  # the exact world geometry is adopted
    np.testing.assert_array_equal(out.occupancy, src.occupancy)
