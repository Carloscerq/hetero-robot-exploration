"""The map-merge rule: known beats unknown, occupied beats free."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mrexp_sim.map_merge import UNKNOWN, Extent, GridView, merge, yaw_of

RES = 0.1


def grid(origin_x: float, origin_y: float, rows: list[list[int]]) -> GridView:
    data = np.asarray(rows, dtype=np.int8)
    return GridView(
        resolution=RES,
        origin_x=origin_x,
        origin_y=origin_y,
        width=data.shape[1],
        height=data.shape[0],
        data=data,
    )


def test_empty_input_is_none_not_an_empty_map():
    """"Nothing published yet" and "the world is empty" are different states."""
    assert merge([]) is None
    # a robot whose SLAM has published a zero-sized map counts as nothing too
    empty = GridView(RES, 0.0, 0.0, 0, 0, np.zeros((0, 0), dtype=np.int8))
    assert merge([empty]) is None


def test_single_map_passes_through_unchanged():
    g = grid(0.0, 0.0, [[0, 100], [UNKNOWN, 0]])
    out = merge([g])
    assert out is not None
    assert (out.width, out.height) == (2, 2)
    assert out.origin_x == pytest.approx(0.0)
    np.testing.assert_array_equal(out.data, g.data)


def test_known_beats_unknown():
    """One robot's observation survives the other's ignorance."""
    a = grid(0.0, 0.0, [[UNKNOWN, 100]])
    b = grid(0.0, 0.0, [[0, UNKNOWN]])
    out = merge([a, b])
    np.testing.assert_array_equal(out.data, np.asarray([[0, 100]], dtype=np.int8))


def test_occupied_beats_free():
    """A wall one robot saw is in the shared map."""
    a = grid(0.0, 0.0, [[100]])
    b = grid(0.0, 0.0, [[0]])
    assert merge([a, b]).data[0, 0] == 100
    assert merge([b, a]).data[0, 0] == 100


def test_merge_is_order_independent():
    a = grid(0.0, 0.0, [[UNKNOWN, 0, 100]])
    b = grid(0.2, 0.0, [[60, 0, UNKNOWN]])
    np.testing.assert_array_equal(merge([a, b]).data, merge([b, a]).data)


def test_disjoint_maps_are_composited_on_the_union_box():
    """Two robots in different halves of the world produce one wide map."""
    a = grid(0.0, 0.0, [[0, 0]])          # cells x = 0..1
    b = grid(1.0, 0.0, [[100, 100]])      # cells x = 10..11
    out = merge([a, b])
    assert (out.width, out.height) == (12, 1)
    assert out.origin_x == pytest.approx(0.0)
    np.testing.assert_array_equal(out.data[0, 0:2], [0, 0])
    # the gap nobody has seen stays unknown
    np.testing.assert_array_equal(out.data[0, 2:10], [UNKNOWN] * 8)
    np.testing.assert_array_equal(out.data[0, 10:12], [100, 100])


def test_negative_origins_extend_the_box_the_other_way():
    a = grid(0.0, 0.0, [[0]])
    b = grid(-0.2, -0.3, [[100]])
    out = merge([a, b])
    assert out.origin_x == pytest.approx(-0.2)
    assert out.origin_y == pytest.approx(-0.3)
    # (0,0) in the output is b's cell; a sits 2 east and 3 north of it
    assert out.data[0, 0] == 100
    assert out.data[3, 2] == 0


def test_pad_cells_rings_the_union_with_unknown():
    """Nav2 will not plan through the edge of its map, so a frontier on the
    boundary needs margin to be reachable at all."""
    out = merge([grid(0.0, 0.0, [[0]])], pad_cells=2)
    assert (out.width, out.height) == (5, 5)
    assert out.origin_x == pytest.approx(-0.2)
    assert out.data[2, 2] == 0
    assert out.data[0, 0] == UNKNOWN


def test_resolution_mismatch_raises_rather_than_resampling():
    """A mismatch means a stale generated params file, not a map to fix up."""
    a = grid(0.0, 0.0, [[0]])
    b = GridView(0.05, 0.0, 0.0, 1, 1, np.asarray([[0]], dtype=np.int8))
    with pytest.raises(ValueError, match="resolutions disagree"):
        merge([a, b])


def test_merged_map_grows_without_moving_its_cell_boundaries():
    """The output lattice is anchored on the global origin, not on a source."""
    a = grid(0.0, 0.0, [[100, 0]])
    first = merge([a])
    grown = merge([a, grid(-0.5, 0.0, [[0]])])
    # a's cells are still on the same lattice -- only the offset into it changed
    assert (first.origin_x / RES) % 1 == pytest.approx(0.0)
    assert (grown.origin_x / RES) % 1 == pytest.approx(0.0)
    offset = int(round((a.origin_x - grown.origin_x) / RES))
    np.testing.assert_array_equal(grown.data[0, offset : offset + 2], a.data[0])


# Each grid arrives in its own <id>/map frame and is warped into `map`.


def posed(pose, origin_x, origin_y, rows):
    g = grid(origin_x, origin_y, rows)
    return GridView(
        resolution=g.resolution,
        origin_x=g.origin_x,
        origin_y=g.origin_y,
        width=g.width,
        height=g.height,
        data=g.data,
        pose=pose,
    )


def test_identity_pose_is_the_default_and_changes_nothing():
    """A single-robot merge must need no TF at all."""
    rows = [[0, 100], [UNKNOWN, 0]]
    assert merge([grid(0.0, 0.0, rows)]).data.tolist() == merge(
        [posed((0.0, 0.0, 0.0), 0.0, 0.0, rows)]
    ).data.tolist()


def test_a_translated_map_frame_moves_the_map():
    """The bug in one assertion: two robots a metre apart must not land on the
    same cell."""
    a = posed((0.0, 0.0, 0.0), 0.0, 0.0, [[100]])
    b = posed((1.0, 0.0, 0.0), 0.0, 0.0, [[50]])
    out = merge([a, b])
    assert out.width == 11
    assert out.data[0, 0] == 100
    assert out.data[0, 10] == 50


def test_two_robots_at_the_same_spawn_pose_do_overlap():
    """The converse, so the test above is testing the transform and not just
    that two maps are two maps."""
    a = posed((2.0, 3.0, 0.0), 0.0, 0.0, [[0]])
    b = posed((2.0, 3.0, 0.0), 0.0, 0.0, [[100]])
    out = merge([a, b])
    assert (out.width, out.height) == (1, 1)
    assert out.data[0, 0] == 100  # occupied still beats free


def test_a_quarter_turn_map_frame_is_rotated_not_just_shifted():
    """configs/worlds/world_a.yaml spawns the TurtleBot at yaw 1.5708. A
    translation-only merge would lay its map on its side."""
    # a 3x1 strip along +x in its own frame, rotated +90 deg -> runs along +y
    strip = posed((0.0, 0.0, math.pi / 2), 0.0, 0.0, [[100, 100, 100]])
    out = merge([strip])
    assert (out.width, out.height) == (1, 3), (out.width, out.height)
    np.testing.assert_array_equal(out.data[:, 0], [100, 100, 100])


def test_rotation_is_about_the_map_frame_origin_not_the_grid_corner():
    """A strip 1 m out along +x, turned a quarter turn, ends up 1 m out along +y.
    The cell then spans x in [-0.1, 0].
    """
    strip = posed((0.0, 0.0, math.pi / 2), 1.0, 0.0, [[100]])
    out = merge([strip])
    assert out.origin_y == pytest.approx(1.0)
    assert out.max_x == pytest.approx(0.0)
    assert (out.width, out.height) == (1, 1)
    assert out.data[0, 0] == 100


def test_a_half_turn_reverses_the_strip():
    strip = posed((0.0, 0.0, math.pi), 0.0, 0.0, [[100, 0, 50]])
    out = merge([strip])
    assert (out.width, out.height) == (3, 1)
    # x in [-0.3, 0]: the cell that was at local x=0 is now the easternmost
    np.testing.assert_array_equal(out.data[0], [50, 0, 100])


def test_four_quarter_turns_are_the_identity():
    """The round trip the launch's static transforms have to survive."""
    rows = [[0, 100, UNKNOWN], [50, 0, 0]]
    base = merge([posed((0.0, 0.0, 0.0), 0.0, 0.0, rows)])
    turned = merge([posed((0.0, 0.0, 2 * math.pi), 0.0, 0.0, rows)])
    np.testing.assert_array_equal(base.data, turned.data)


def test_the_world_a_hetero_geometry_produces_one_coherent_map():
    """Both world_a spawn poses, each with a 1 m square mapped around it, come out
    as two separate squares (the TurtleBot's yaw is pi/2).
    """
    spawns = {
        "husky": (3.0, 1.5, 0.0),
        "turtlebot": (1.5, 3.0, 1.5708),
    }
    square = [[100] * 10 for _ in range(10)]
    views = [
        posed(pose, -0.5, -0.5, square) for pose in spawns.values()
    ]
    out = merge(views)
    known = int((out.data != UNKNOWN).sum())
    # Two 10x10 squares, 1.5 m apart on each axis, so they cannot overlap:
    # 200 cells, give or take a lattice cell on the rotated one.
    assert 195 <= known <= 205, known
    # And every spawn point itself is mapped, in the right place.
    for x, y, _ in spawns.values():
        col = int(round((x - out.origin_x) / RES - 0.5))
        row = int(round((y - out.origin_y) / RES - 0.5))
        assert out.data[row, col] == 100, (x, y, row, col)


def test_extent_fixes_the_output_lattice_whatever_was_mapped():
    """With an extent, /map is the world's grid, not the explored union."""
    world = Extent(0.0, 0.0, 20, 10, RES)
    small = merge([grid(0.5, 0.3, [[0, 100]])], extent=world)
    big = merge([grid(-1.0, -1.0, [[0] * 40] * 30)], extent=world)
    for out in (small, big):
        assert (out.width, out.height) == (20, 10)
        assert (out.origin_x, out.origin_y) == (0.0, 0.0)
        assert out.data.shape == (10, 20)
    # the small map lands on its own cells, unshifted
    assert small.data[3, 5] == 0 and small.data[3, 6] == 100
    assert (small.data != UNKNOWN).sum() == 2


def test_extent_drops_what_lies_outside_it():
    """A robot that mapped past the world's edge contributes nothing there."""
    out = merge([grid(-0.2, 0.0, [[100, 100, 0, 0]])], extent=Extent(0.0, 0.0, 3, 1, RES))
    np.testing.assert_array_equal(out.data, np.asarray([[0, 0, UNKNOWN]], dtype=np.int8))


def test_extent_ignores_pad_cells():
    out = merge([grid(0.0, 0.0, [[0]])], pad_cells=5, extent=Extent(0.0, 0.0, 4, 4, RES))
    assert (out.width, out.height) == (4, 4)


def test_extent_with_an_offset_origin():
    """A world whose grid does not start at the frame origin."""
    out = merge([grid(-1.0, 2.0, [[100]])], extent=Extent(-1.0, 2.0, 2, 2, RES))
    assert out.data[0, 0] == 100
    assert (out.origin_x, out.origin_y) == (-1.0, 2.0)


def test_extent_agrees_with_the_union_where_they_overlap():
    """Same merge rule, same cells: the extent only changes the frame."""
    views = [
        posed((3.0, 1.5, 0.0), -0.5, -0.5, [[100] * 10] * 10),
        posed((1.5, 3.0, 1.5708), -0.5, -0.5, [[0] * 10] * 10),
    ]
    union = merge(views)
    fixed = merge(views, extent=Extent(0.0, 0.0, 60, 60, RES))
    ox = int(round(union.origin_x / RES))
    oy = int(round(union.origin_y / RES))
    window = fixed.data[oy:oy + union.height, ox:ox + union.width]
    np.testing.assert_array_equal(window, union.data)
    assert (fixed.data != UNKNOWN).sum() == (union.data != UNKNOWN).sum()


def test_extent_resolution_must_match_the_maps():
    with pytest.raises(ValueError, match="resolutions disagree"):
        merge([grid(0.0, 0.0, [[0]])], extent=Extent(0.0, 0.0, 4, 4, 0.05))


def test_extent_accepts_a_float32_resolution():
    """OccupancyGrid's resolution is a float32: 0.1 arrives as 0.10000000149."""
    f32 = float(np.float32(RES))
    assert f32 != RES
    view = GridView(f32, 0.0, 0.0, 1, 1, np.asarray([[100]], dtype=np.int8))
    out = merge([view], extent=Extent(0.0, 0.0, 2, 2, RES))
    assert out.data[0, 0] == 100
    assert out.resolution == RES


def test_extent_parameter_parsing():
    assert Extent.from_param([0.0, 0.0, 0.0, 0.0, 0.0]) is None
    assert Extent.from_param([1.0, 2.0, 200.0, 100.0, 0.1]) == Extent(1.0, 2.0, 200, 100, 0.1)
    with pytest.raises(ValueError):
        Extent.from_param([0.0, 0.0, 10.5, 10.0, 0.1])
    with pytest.raises(ValueError):
        Extent.from_param([0.0, 0.0, 10.0])


def test_yaw_of_recovers_the_angle_a_static_transform_publishes():
    for angle in (0.0, 0.5, 1.5708, -1.5708, 3.0):
        q = (0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))
        assert yaw_of(*q) == pytest.approx(angle)


def test_carving_frees_occupied_cells_only() -> None:
    """A robot's track turns occupied to free; unknown stays unknown, so
    coverage (known / total) cannot move."""
    from mrexp_sim.map_merge import carve

    view = grid(0.0, 0.0, [[100, UNKNOWN, 0], [100, 100, UNKNOWN]])
    swept = np.ones((2, 3), dtype=bool)
    swept[1, 0] = False
    known_before = int((view.data != UNKNOWN).sum())

    assert carve(view, swept) == 2  # (0,0) and (1,1)
    assert view.data.tolist() == [[0, UNKNOWN, 0], [100, 0, UNKNOWN]]
    assert int((view.data != UNKNOWN).sum()) == known_before


def test_a_trail_mapped_by_the_other_robot_is_carved_out_of_the_merge() -> None:
    """s56_navslam_1's defect C: one robot's past positions on the other's map."""
    from mrexp_core.world.swept import stamp_segment
    from mrexp_sim.map_merge import carve

    ext = Extent(0.0, 0.0, 40, 20, RES)
    free = np.zeros((20, 40), dtype=np.int8)
    free[8:12, 10:30] = 100  # a trail of "obstacle" across the corridor
    merged = merge([grid(0.0, 0.0, free.tolist())], extent=ext)
    swept = np.zeros((20, 40), dtype=bool)
    stamp_segment(swept, 0.0, 0.0, RES, (1.0, 1.0), (3.0, 1.0), 0.171)

    carve(merged, swept)
    assert (merged.data[8:12, 10:30] == 0).all()
    assert (merged.data != UNKNOWN).all()


def test_carving_rejects_a_mask_on_another_lattice() -> None:
    from mrexp_sim.map_merge import carve

    with pytest.raises(ValueError):
        carve(grid(0.0, 0.0, [[0, 0]]), np.zeros((3, 3), dtype=bool))
