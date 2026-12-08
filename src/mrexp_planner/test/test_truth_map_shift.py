"""The half-cell-shifted truth map centres world_a's doorway."""

import numpy as np

from mrexp_core.world.grid import OCCUPIED
from mrexp_core.world.world_spec import WorldSpec
from mrexp_planner.truth_map import shifted_truth


def _row(grid, y):
    g = grid.geom
    iy = int((y - g.origin_y) // g.resolution)
    xs = g.origin_x + (np.arange(g.width) + 0.5) * g.resolution
    return xs, grid.occupancy[iy] == OCCUPIED


def test_shift_centres_the_doorway_cells():
    grid = shifted_truth(WorldSpec.load("world_a"), 0.05)
    assert abs(grid.geom.origin_x + 0.05) < 1e-9
    xs, occ = _row(grid, 13.0)
    near = (xs > 1.5) & (xs < 3.1)
    free = np.round(xs[near & ~occ], 2)
    # Jambs at 2.0 / 2.6 sit mid-cell and are occupied; free centres 2.1..2.5.
    assert list(free) == [2.1, 2.2, 2.3, 2.4, 2.5]


def test_shift_never_frees_a_true_wall_cell():
    spec = WorldSpec.load("world_a")
    truth = spec.to_grid()
    grid = shifted_truth(spec, 0.05)
    g = grid.geom
    # Every unshifted occupied cell centre must fall in an occupied shifted cell.
    ys, xs = np.nonzero(truth.occupancy == OCCUPIED)
    cx = (xs + 0.5) * spec.resolution
    cy = (ys + 0.5) * spec.resolution
    ix = np.floor((cx - g.origin_x) / g.resolution).astype(int)
    iy = np.floor((cy - g.origin_y) / g.resolution).astype(int)
    assert (grid.occupancy[iy, ix] == OCCUPIED).all()


def test_zero_shift_is_the_plain_truth():
    spec = WorldSpec.load("world_a")
    assert (shifted_truth(spec, 0.0).occupancy == spec.to_grid().occupancy).all()
