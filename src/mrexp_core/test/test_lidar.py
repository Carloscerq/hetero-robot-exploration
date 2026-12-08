"""The sensor model, and agreement between its two implementations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mrexp_core.world import lidar
from mrexp_core.world.grid import FREE, OCCUPIED, Grid, GridGeometry
from mrexp_core.world.world_spec import WorldSpec


@pytest.fixture
def room() -> Grid:
    """A 10 x 10 m room (0.1 m cells) with a pillar at (5, 5)."""
    grid = Grid.unknown(GridGeometry(100, 100, 0.1))
    grid.occupancy[:] = FREE
    grid.set_rect(0.0, 0.0, 10.0, 0.2, value=OCCUPIED)
    grid.set_rect(0.0, 9.8, 10.0, 10.0, value=OCCUPIED)
    grid.set_rect(0.0, 0.0, 0.2, 10.0, value=OCCUPIED)
    grid.set_rect(9.8, 0.0, 10.0, 10.0, value=OCCUPIED)
    grid.set_rect(4.5, 4.5, 5.5, 5.5, value=OCCUPIED)
    return grid


def test_cast_ray_hits_the_wall_at_the_right_distance(room: Grid) -> None:
    # From (1, 5) looking -x, the west wall's inner face is at x = 0.2.
    r = lidar.cast_ray(room, 1.0, 5.0, math.pi, 20.0)
    assert 0.6 <= r <= 0.95  # cell-centre convention: within one cell of 0.8


def test_cast_ray_returns_max_range_when_nothing_is_there() -> None:
    empty = Grid.unknown(GridGeometry(100, 100, 0.1))
    empty.occupancy[:] = FREE
    assert lidar.cast_ray(empty, 5.0, 5.0, 0.0, 3.0) == 3.0


def test_ray_cells_are_contiguous_and_start_at_the_sensor(room: Grid) -> None:
    cells = lidar.ray_cells(room.geom, 2.0, 2.0, 0.6, 5.0)
    assert cells[0] == room.geom.world_to_cell(2.0, 2.0)
    for (x0, y0), (x1, y1) in zip(cells, cells[1:]):
        assert abs(x1 - x0) + abs(y1 - y0) == 1  # supercover: 4-connected steps


def test_pillar_casts_a_shadow(room: Grid) -> None:
    """Occlusion, hand-checked: the pillar must hide what is behind it."""
    obs = lidar.visible_cells(room, (2.0, 5.0, 0.0), 20.0, 720)
    seen = obs.cell_set()
    assert room.geom.world_to_cell(4.0, 5.0) in seen      # in front of the pillar
    assert room.geom.world_to_cell(7.0, 5.0) not in seen   # directly behind it
    assert room.geom.world_to_cell(7.0, 2.0) in seen       # around it


def test_fast_and_exact_methods_agree(room: Grid) -> None:
    """The fast path agrees with the exact one."""
    for pose in [(2.0, 5.0, 0.0), (5.0, 2.0, 1.1), (8.0, 8.0, -2.0)]:
        fast = lidar.visible_cells(room, pose, 20.0, 360, method="fast").cell_set()
        exact = lidar.visible_cells(room, pose, 20.0, 360, method="exact").cell_set()
        jaccard = len(fast & exact) / len(fast | exact)
        assert jaccard > 0.98, f"{pose}: methods disagree, jaccard {jaccard:.3f}"


def test_fast_and_exact_ranges_agree_on_almost_every_beam(room: Grid) -> None:
    _, fast = lidar.scan(room, (3.0, 3.0, 0.0), 20.0, 360, method="fast")
    _, exact = lidar.scan(room, (3.0, 3.0, 0.0), 20.0, 360, method="exact")
    delta = np.abs(fast - exact)
    # A beam that grazes a corner can land in a different cell in the two
    # methods and then differ by metres. That is inherent to sampling vs
    # stepping, so it is bounded rather than forbidden.
    assert np.median(delta) <= room.resolution
    assert (delta > room.resolution).mean() < 0.02


def test_no_return_clears_space_but_marks_nothing(room: Grid) -> None:
    """A LaserScan's inf means "nothing out there", not "a wall at range"."""
    angles = np.array([0.0])
    obs_inf = lidar.reveal_from_ranges(
        room.geom, (1.0, 1.0, 0.0), angles, np.array([np.inf]), max_range=2.0
    )
    assert len(obs_inf.hits) == 0
    assert len(obs_inf.free) > 0
    obs_hit = lidar.reveal_from_ranges(
        room.geom, (1.0, 1.0, 0.0), angles, np.array([1.0]), max_range=2.0
    )
    assert len(obs_hit.hits) == 1


def test_sensor_frame_angles_are_rotated_by_yaw(room: Grid) -> None:
    """How a real LaserScan must be read -- getting this wrong rotates the map."""
    ranges = np.array([1.0])
    sensor_frame = lidar.reveal_from_ranges(
        room.geom, (5.0, 5.0, math.pi / 2), np.array([0.0]), ranges,
        max_range=2.0, angles_are_absolute=False,
    )
    absolute = lidar.reveal_from_ranges(
        room.geom, (5.0, 5.0, math.pi / 2), np.array([math.pi / 2]), ranges,
        max_range=2.0, angles_are_absolute=True,
    )
    assert sensor_frame.hit_set() == absolute.hit_set()
    ix, iy = next(iter(sensor_frame.hit_set()))
    x, y = room.geom.cell_to_world(ix, iy)
    assert y > 5.0 and abs(x - 5.0) < 0.3  # +y, because yaw is +90 deg


def test_range_is_capped_at_rho_r(room: Grid) -> None:
    """rho_r bounds what the robot can see, in both tiers."""
    obs = lidar.visible_cells(room, (5.0, 5.0, 0.0), 1.0, 360)
    for ix, iy in obs.cell_set():
        x, y = room.geom.cell_to_world(ix, iy)
        assert math.hypot(x - 5.0, y - 5.0) <= 1.0 + room.resolution


def test_observe_never_mislabels_a_cell_even_with_noise(room: Grid) -> None:
    known = room.blank_like()
    rng = np.random.default_rng(0)
    for _ in range(5):
        lidar.observe(room, known, (3.0, 3.0, 0.0), 8.0, 360, noise_stddev=0.05, rng=rng)
    agree = known.known_mask()
    assert (known.occupancy[agree] == room.occupancy[agree]).all()


def test_beams_cover_the_whole_turn() -> None:
    angles = lidar.beam_angles(4, yaw=0.0)
    assert np.allclose(angles, [-math.pi, -math.pi / 2, 0.0, math.pi / 2])
    with pytest.raises(ValueError):
        lidar.beam_angles(0)


def test_mismatched_angles_and_ranges_are_rejected() -> None:
    geom = GridGeometry(10, 10, 1.0)
    with pytest.raises(ValueError, match="one entry per beam"):
        lidar.reveal_from_ranges(
            geom, (1.0, 1.0, 0.0), np.zeros(3), np.zeros(4), max_range=2.0
        )


def test_a_real_world_is_mostly_visible_from_its_middle() -> None:
    """Sanity check on the shipped worlds, not just a synthetic room."""
    world = WorldSpec.load("world_a")
    truth = world.to_grid()
    obs = lidar.visible_cells(truth, (5.0, 5.0, 0.0), 20.0, 900)
    assert len(obs) > 5000
