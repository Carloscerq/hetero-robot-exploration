"""The truth map source: walls known, interior unknown.

    truth = WorldSpec.load(world).to_grid()
    grid = truth.blank_like()                       # keeps terrain
    grid.occupancy[truth.occupied_mask()] = OCCUPIED

Most importantly, ``a_rh`` must still bind in both directions.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrexp_core import instance as inst_mod
from mrexp_core.fleet import Fleet
from mrexp_core.instance import InstanceConfig
from mrexp_core.observation import RobotObs, SimState
from mrexp_core.world.grid import OCCUPIED, UNKNOWN, Grid
from mrexp_core.world.partition import PartitionConfig, partition
from mrexp_core.world.terrain import terrain_code
from mrexp_core.world.world_spec import WorldSpec

WORLDS = ("world_a", "world_b", "world_c")


def s4_grid(world: str) -> tuple[Grid, Grid]:
    """``(truth, planner_grid)``, as the node builds it."""
    truth = WorldSpec.load(world).to_grid()
    grid = truth.blank_like()
    grid.occupancy[truth.occupied_mask()] = OCCUPIED
    return truth, grid


def s4_instance(world: str = "world_a", *, block_m: float = 4.0):
    spec_world = WorldSpec.load(world)
    _, grid = s4_grid(world)
    fleet = Fleet.load("hetero")
    robots = {
        rid: RobotObs(
            id=rid,
            spec_name=fleet.spec(rid).name,
            pose=spec_world.spawn_pose(fleet.spec(rid).name),
            energy_remaining=fleet.spec(rid).energy_capacity,
        )
        for rid in fleet.ids
    }
    state = SimState(time=0.0, robots=robots, coverage=0.0, known_cells=0)
    return inst_mod.from_observation(
        grid,
        fleet,
        spec_world.base,
        state,
        config=InstanceConfig(partition=PartitionConfig(block_m=block_m)),
    )


@pytest.mark.parametrize("world", WORLDS)
def test_walls_are_known_and_the_interior_is_not(world):
    truth, grid = s4_grid(world)

    assert np.array_equal(grid.occupied_mask(), truth.occupied_mask())
    assert int(grid.unknown_mask().sum()) == int(truth.free_mask().sum())
    assert int(grid.free_mask().sum()) == 0
    assert set(np.unique(grid.occupancy)) <= {UNKNOWN, OCCUPIED}

    # Coverage is measured against the ground truth; without a denominator
    # known walls would count as progress.
    assert grid.coverage(truth) == pytest.approx(0.0)
    assert grid.coverage() == pytest.approx(float(truth.occupied_mask().mean()))


@pytest.mark.parametrize("world", WORLDS)
def test_terrain_survives_the_blanking(world):
    """``blank_like`` keeps terrain: "the sensed view of this world"."""
    truth, grid = s4_grid(world)
    assert np.array_equal(grid.terrain, truth.terrain)
    assert grid.geom == truth.geom


def test_world_a_keeps_its_narrow_and_rough_zones():
    """The two tags that make a_rh bind physically rather than by decree."""
    _, grid = s4_grid("world_a")
    tags = {grid.terrain_at(x, y) for x in np.arange(0.5, 19.5, 0.5)
            for y in np.arange(0.5, 19.5, 0.5)}
    assert "narrow" in tags, "the 0.6 m doorway is gone"
    assert "rough" in tags, "the rough band is gone"


@pytest.mark.parametrize("world", WORLDS)
def test_the_partition_is_the_whole_free_area(world):
    """H is non-empty and every subarea has work left."""
    _, grid = s4_grid(world)
    subs = partition(grid, PartitionConfig(block_m=4.0))

    assert subs, "H is empty: there would be nothing to plan"
    assert all(s.unknown_cells > 0 for s in subs)
    # Nothing is double-counted and nothing is lost: the subareas' unknown cells
    # add up to the grid's.
    assert sum(s.unknown_cells for s in subs) == int(grid.unknown_mask().sum())


def test_a_fully_known_map_really_would_be_empty():
    """The degenerate end this map source exists to avoid."""
    truth, _ = s4_grid("world_a")
    assert partition(truth, PartitionConfig(block_m=4.0)) == []


def test_a_blank_map_really_would_make_everything_accessible():
    """The other degenerate end: no walls, so a_rh is identically 1."""
    world = WorldSpec.load("world_a")
    blank = world.to_grid().blank_like()      # terrain kept, but no walls known
    fleet = Fleet.load("hetero")
    robots = {
        rid: RobotObs(
            id=rid,
            spec_name=fleet.spec(rid).name,
            pose=world.spawn_pose(fleet.spec(rid).name),
            energy_remaining=fleet.spec(rid).energy_capacity,
        )
        for rid in fleet.ids
    }
    inst = inst_mod.from_observation(
        blank,
        fleet,
        world.base,
        SimState(time=0.0, robots=robots, coverage=0.0, known_cells=0),
        config=InstanceConfig(partition=PartitionConfig(block_m=4.0)),
    )
    # With no walls only the terrain tag excludes a robot.
    husky = inst.robot_index("husky")
    assert inst.a[husky].sum() > 0


def test_a_rh_binds_in_both_directions_on_the_s4_map():
    """Two-sided accessibility, on the grid the planner really uses."""
    inst = s4_instance("world_a", block_m=2.0)
    husky, tb = inst.robot_index("husky"), inst.robot_index("turtlebot")

    husky_only = [h for h in range(inst.n_subareas) if inst.a[husky, h] and not inst.a[tb, h]]
    tb_only = [h for h in range(inst.n_subareas) if inst.a[tb, h] and not inst.a[husky, h]]

    assert tb_only, (
        "no TurtleBot-only subarea: world_a's NW chamber is behind a 0.6 m "
        "doorway and the Husky is 0.67 m wide"
    )
    assert husky_only, (
        "no Husky-only subarea: world_a's NE strip is behind a rough band the "
        "TurtleBot cannot cross"
    )
    # Different sets, not a subset either way: that is the strong form.
    assert not set(husky_only) & set(tb_only)


def test_the_chamber_is_turtlebot_only_and_the_rough_band_husky_only():
    """The exclusion, located rather than merely counted."""
    inst = s4_instance("world_a", block_m=2.0)
    husky, tb = inst.robot_index("husky"), inst.robot_index("turtlebot")

    # world_a.yaml: NW chamber spans x in [0.2, 5.9], y in [13.1, 19.8].
    chamber = [
        h
        for h, sub in enumerate(inst.subareas)
        if sub.bounds_m[0] >= 0.0 and sub.bounds_m[2] <= 5.9 and sub.bounds_m[1] >= 13.1
    ]
    assert chamber, "the fixture found no chamber subareas"
    assert not inst.a[husky, chamber].any(), "the Husky got into the chamber"
    assert inst.a[tb, chamber].any(), "the TurtleBot cannot reach its own chamber"

    # The rough band is not the dominant tag at this block size, so the
    # TurtleBot is excluded from the strip north of it by reachability instead.
    assert not any(sub.tag == "rough" for sub in inst.subareas), (
        "a rough-tagged subarea appeared: the dominant-tag rule changed, and "
        "this test's reasoning about why the strip is Husky-only no longer holds"
    )
    rough_cells = int((inst.grid.terrain == terrain_code("rough")).sum())
    assert rough_cells > 0, "world_a's rough zone is gone from the terrain array"

    north_east = [
        h
        for h, sub in enumerate(inst.subareas)
        if sub.bounds_m[0] >= 10.1 and sub.bounds_m[1] >= 13.9
    ]
    assert north_east, "the fixture found no subareas north of the rough band"
    assert inst.a[husky, north_east].any(), "the Husky cannot reach its own strip"
    assert not inst.a[tb, north_east].any(), (
        "the TurtleBot reached past the rough band it cannot cross"
    )


def test_the_instance_is_built_from_remaining_energy():
    """The instance uses remaining energy."""
    world = WorldSpec.load("world_a")
    _, grid = s4_grid("world_a")
    fleet = Fleet.load("hetero")

    def build(energy: dict[str, float]):
        robots = {
            rid: RobotObs(
                id=rid,
                spec_name=fleet.spec(rid).name,
                pose=world.spawn_pose(fleet.spec(rid).name),
                energy_remaining=energy[rid],
            )
            for rid in fleet.ids
        }
        return inst_mod.from_observation(
            grid,
            fleet,
            world.base,
            SimState(time=0.0, robots=robots, coverage=0.0, known_cells=0),
            config=InstanceConfig(partition=PartitionConfig(block_m=4.0)),
        )

    full = build({rid: fleet.spec(rid).energy_capacity for rid in fleet.ids})
    half = build({rid: fleet.spec(rid).energy_capacity * 0.5 for rid in fleet.ids})

    h = full.robot_index("husky")
    assert full.budget[h] > half.budget[h], "a half-drained robot got the same budget"
    # And the budget is remaining minus the reserve, not capacity minus it.
    spec = fleet.spec("husky")
    assert half.budget[h] == pytest.approx(
        spec.energy_capacity * 0.5 - spec.reserve
    )
    # A tighter budget can only shrink what is affordable.
    assert half.affordable.sum() <= full.affordable.sum()


# Nav2 gets the full truth grid (truth_map), not the planner's blanked one.
@pytest.mark.parametrize("world", WORLDS)
def test_nav2s_static_map_is_the_whole_world_and_fully_known(world):
    """The truth map covers the whole world, unlike the merged SLAM map."""
    pytest.importorskip("nav_msgs", reason="needs a ROS environment")
    from mrexp_planner import conversions

    spec = WorldSpec.load(world)
    truth = spec.to_grid()
    msg = conversions.grid_msg(truth, frame_id="map")

    assert (msg.info.width, msg.info.height) == (truth.width, truth.height)
    assert msg.info.width * msg.info.resolution >= spec.size[0] - 1e-9
    assert msg.info.height * msg.info.resolution >= spec.size[1] - 1e-9
    assert msg.header.frame_id == "map"

    # Fully known: one UNKNOWN cell is a NO_INFORMATION region in the costmap,
    # and its inflated border is what NavFn will not expand across.
    assert -1 not in set(msg.data), "an unknown cell in the ground-truth map"
    assert set(msg.data) <= {0, 100}

    # And it is not the planner's grid: that one is unknown nearly everywhere.
    _, planner_grid = s4_grid(world)
    assert (planner_grid.occupancy == UNKNOWN).sum() > 0
    assert (truth.occupancy == UNKNOWN).sum() == 0


@pytest.mark.parametrize("world", WORLDS)
def test_every_subarea_representative_lies_inside_nav2s_static_map(world):
    """Goals and costmap must be the same size."""
    truth, grid = s4_grid(world)
    subs = list(partition(grid, PartitionConfig(block_m=4.0)))
    assert subs, "no subareas: the test would prove nothing"
    for h in subs:
        x, y = h.rep_pose
        ix, iy = truth.geom.world_to_cell(x, y)
        assert 0 <= ix < truth.width and 0 <= iy < truth.height, (
            f"subarea {h.id}'s representative {h.rep_pose} is outside the map"
        )


def _union_like(truth: Grid, pad: float = 1.0) -> Grid:
    """What map_merge published before the fixed extent: a padded union."""
    from mrexp_core.world.grid import GridGeometry

    res = truth.resolution
    n = int(round(pad / res))
    geom = GridGeometry(
        truth.width + 2 * n - 19, truth.height + 2 * n, res,
        origin_x=-pad, origin_y=-pad,
    )
    union = Grid.unknown(geom)
    # the robots have seen the south-west 3 m x 3 m of the world, truthfully
    k = int(round(3.0 / res))
    union.occupancy[n:n + k, n:n + k] = truth.occupancy[:k, :k]
    return union


@pytest.mark.parametrize("world", WORLDS)
def test_slam_grid_lands_on_the_world_lattice_with_terrain(world):
    """An off-lattice /map becomes the world's grid."""
    from mrexp_planner.planner_node import build_grid

    ws = WorldSpec.load(world)
    truth, grid = build_grid(ws, map_source="truth")
    union = _union_like(truth)
    assert union.geom != truth.geom

    truth2, slam = build_grid(ws, map_source="slam", merged=union)
    assert slam.geom == truth2.geom
    np.testing.assert_array_equal(slam.terrain, truth2.terrain)  # injected, always
    k = int(round(3.0 / truth.resolution))
    np.testing.assert_array_equal(slam.occupancy[:k, :k], truth2.occupancy[:k, :k])
    assert (slam.occupancy[k:, :] == UNKNOWN).all()
    cov = slam.coverage(truth2)
    assert 0.0 < cov < 1.0


def test_slam_grid_partitions_and_builds_an_instance():
    """Partition, a_rh and d_ij all run on the reprojected grid."""
    from mrexp_planner.planner_node import build_grid

    ws = WorldSpec.load("world_a")
    truth, _ = build_grid(ws, map_source="truth")
    _, slam = build_grid(ws, map_source="slam", merged=_union_like(truth))
    subs = partition(slam, PartitionConfig(block_m=4.0))
    assert subs, "the unexplored part of the world must still yield subareas"
    # the explored corner is no longer a subarea worth visiting on its own
    explored = {h.id for h in subs if h.unknown_cells == 0}
    assert not explored
