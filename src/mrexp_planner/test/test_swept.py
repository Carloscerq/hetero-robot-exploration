"""5.6: cells a robot's body has occupied are free on the planner's SLAM grid."""

from __future__ import annotations

import numpy as np

from mrexp_core.fleet import Fleet
from mrexp_core.world import graph
from mrexp_core.world.grid import FREE, OCCUPIED, UNKNOWN, GridGeometry
from mrexp_core.world.world_spec import WorldSpec
from mrexp_planner.planner_node import build_grid, stamp_swept


def test_stamp_marks_the_inscribed_disk_and_counts_new_cells() -> None:
    geom = GridGeometry(20, 20, 0.1)
    swept = np.zeros(geom.shape, dtype=bool)
    assert stamp_swept(swept, geom, 1.05, 1.05, 0.171) == 9  # centre +-1 cell, no corners at 0.171
    assert swept[9:12, 9:12].all() and swept.sum() == 9
    assert stamp_swept(swept, geom, 1.05, 1.05, 0.171) == 0  # idempotent


def test_a_zero_radius_still_marks_the_robot_s_own_cell() -> None:
    geom = GridGeometry(20, 20, 0.1)
    swept = np.zeros(geom.shape, dtype=bool)
    stamp_swept(swept, geom, 0.52, 0.31, 0.0)
    assert np.argwhere(swept).tolist() == [[3, 5]]


def test_off_grid_poses_are_ignored() -> None:
    geom = GridGeometry(20, 20, 0.1)
    swept = np.zeros(geom.shape, dtype=bool)
    assert stamp_swept(swept, geom, -5.0, 50.0, 0.171) == 0
    assert not swept.any()


#: world_a's doorway as mapped by SLAM: rows 134 (top) to 126, columns
#: x = 14..32. ``#`` occupied, ``.`` unknown, `` `` free.
DOORWAY_S56 = [
    "..           ......",
    "..            .....",
    "....    #     .....",
    "#########      ####",
    "########   # ######",
    "########   ########",
    "######       ###   ",
    "                   ",
    "                   ",
]


def _doorway_as_mapped(truth):
    merged = truth.copy()
    code = {"#": OCCUPIED, ".": UNKNOWN, " ": FREE}
    for k, row in enumerate(DOORWAY_S56):
        for j, ch in enumerate(row):
            merged.occupancy[134 - k, 14 + j] = code[ch]
    return merged


def test_the_turtlebot_s_own_track_reopens_the_doorway() -> None:
    world = WorldSpec.load("world_a")
    truth = world.to_grid()
    merged = _doorway_as_mapped(truth)
    spec = Fleet.load("hetero").spec("turtlebot")
    clearance = spec.body.inscribed_radius - truth.resolution  # the 5.6 slack
    inside, outside = (2.35, 14.3), (2.35, 11.5)

    def connected(grid) -> bool:
        # The distance graph, not graph.reachable: d forbids diagonal corner cuts.
        mask = graph.traversable(grid, spec.terrain, clearance)
        field = graph.dijkstra_field(mask, grid.geom.world_to_cell(*outside), grid.resolution)
        ix, iy = grid.geom.world_to_cell(*inside)
        return bool(np.isfinite(field[iy, ix]))

    _, closed = build_grid(world, map_source="slam", merged=merged)
    assert not connected(closed)

    swept = np.zeros(truth.geom.shape, dtype=bool)
    for y in np.arange(11.5, 14.31, 0.05):  # the TurtleBot drove in through the door
        stamp_swept(swept, truth.geom, 2.35, float(y), spec.body.inscribed_radius)
    _, carved = build_grid(world, map_source="slam", merged=merged, swept=swept)
    assert connected(carved)
    assert carved.occupancy[132, 22] != OCCUPIED


def test_truth_mode_ignores_the_swept_mask() -> None:
    world = WorldSpec.load("world_a")
    truth = world.to_grid()
    swept = np.ones(truth.geom.shape, dtype=bool)
    _, grid = build_grid(world, map_source="truth", swept=swept)
    assert (grid.occupancy == OCCUPIED).sum() == truth.occupied_mask().sum()


def test_two_cells_of_slack_open_the_doorway_before_anyone_drives_it() -> None:
    """With the default slack, the TurtleBot's mask passes a doorway mapped too
    narrow, and the Husky is still kept out.
    """
    from mrexp_core import instance as inst

    world = WorldSpec.load("world_a")
    truth = world.to_grid()
    _, grid = build_grid(world, map_source="slam", merged=_doorway_as_mapped(truth))
    fleet = Fleet.load("hetero")
    inside, outside = (2.35, 14.3), (2.35, 11.5)
    slack = 2 * truth.resolution

    def connected(robot: str) -> bool:
        spec = fleet.spec(robot)
        mask = graph.traversable(
            grid, None, inst.mask_clearance(spec.body.inscribed_radius, slack)
        )
        field = graph.dijkstra_field(mask, grid.geom.world_to_cell(*outside), grid.resolution)
        ix, iy = grid.geom.world_to_cell(*inside)
        return bool(np.isfinite(field[iy, ix]))

    assert connected("turtlebot")
    assert not connected("husky")
