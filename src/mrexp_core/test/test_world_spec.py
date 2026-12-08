"""Worlds: shared geometry of the two tiers, and the requirements every world
must satisfy.
"""

from __future__ import annotations

import pytest
import yaml

from mrexp_core.fleet import Fleet
from mrexp_core.world import audit
from mrexp_core.world.grid import FREE, OCCUPIED
from mrexp_core.world.terrain import NARROW, ROUGH
from mrexp_core.world.world_spec import WorldSpec

ALL_WORLDS = WorldSpec.available()


def test_there_are_worlds_to_test() -> None:
    assert ALL_WORLDS, "configs/worlds/ is empty"


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_world_loads_and_rasterizes(name: str) -> None:
    world = WorldSpec.load(name)
    grid = world.to_grid()
    assert grid.geom.size_m == pytest.approx(world.size)
    assert grid.free_mask().any() and grid.occupied_mask().any()
    # Fully known: this is ground truth, not a sensed map.
    assert grid.known_mask().all()


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_boundary_is_sealed(name: str) -> None:
    grid = WorldSpec.load(name).to_grid()
    assert (grid.occupancy[0, :] == OCCUPIED).all()
    assert (grid.occupancy[-1, :] == OCCUPIED).all()
    assert (grid.occupancy[:, 0] == OCCUPIED).all()
    assert (grid.occupancy[:, -1] == OCCUPIED).all()


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_openings_are_free_and_tagged(name: str) -> None:
    world = WorldSpec.load(name)
    grid = world.to_grid()
    for opening in world.openings:
        xmin, ymin, xmax, ymax = opening.rect
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        assert grid.value_at(cx, cy) == FREE
        assert grid.terrain_at(cx, cy) == opening.tag


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_base_and_spawns_are_in_free_space(name: str) -> None:
    world = WorldSpec.load(name)
    grid = world.to_grid()
    for label, pose in (("base", world.base), *world.spawns.items()):
        assert grid.value_at(pose[0], pose[1]) == FREE, f"{name}: {label} is inside a wall"


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_narrow_opening_is_narrow_enough_to_exclude_the_husky(name: str) -> None:
    world = WorldSpec.load(name)
    narrow = [o for o in world.openings if o.tag == NARROW]
    assert narrow, f"{name}: §1.3 requires a narrow passage"
    husky_width = 0.670
    for opening in narrow:
        assert opening.aperture_width < husky_width, (
            f"{name}: the 'narrow' opening at {opening.rect} is "
            f"{opening.aperture_width:.2f} m wide, so the {husky_width} m Husky fits "
            "through it and the tag is decorative"
        )
        # ...and the measurement must be the gap, not the wall it is cut into.
        assert opening.aperture_width >= opening.thickness


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_a_rh_binds_in_both_directions(name: str) -> None:
    """Each platform has area only it can reach, measured with real footprints."""
    result = audit.audit(WorldSpec.load(name), Fleet.load("hetero"))
    assert result.ok, "\n".join(result.problems)
    exclusive = {rid: result.exclusive_area(rid) for rid in result.reach}
    assert all(area > 1.0 for area in exclusive.values()), exclusive


def test_world_without_a_narrow_passage_is_rejected(tmp_path) -> None:
    raw = yaml.safe_load(WorldSpec.load(ALL_WORLDS[0]).source.read_text())
    raw["openings"] = [o for o in raw["openings"] if o.get("tag") != NARROW]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="narrow"):
        WorldSpec.from_yaml(path)


def test_world_without_a_rough_zone_is_rejected(tmp_path) -> None:
    raw = yaml.safe_load(WorldSpec.load(ALL_WORLDS[0]).source.read_text())
    raw["zones"] = []
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="rough"):
        WorldSpec.from_yaml(path)


def test_inverted_rect_is_rejected(tmp_path) -> None:
    raw = yaml.safe_load(WorldSpec.load(ALL_WORLDS[0]).source.read_text())
    raw["walls"].append([5.0, 5.0, 4.0, 4.0])
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="inverted"):
        WorldSpec.from_yaml(path)


def test_base_outside_the_world_is_rejected(tmp_path) -> None:
    raw = yaml.safe_load(WorldSpec.load(ALL_WORLDS[0]).source.read_text())
    raw["base"] = [100.0, 100.0, 0.0]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="outside"):
        WorldSpec.from_yaml(path)


def test_rough_zone_tag_lands_on_free_space() -> None:
    for name in ALL_WORLDS:
        world = WorldSpec.load(name)
        grid = world.to_grid()
        for zone in (z for z in world.zones if z.tag == ROUGH):
            xmin, ymin, xmax, ymax = zone.rect
            cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            assert grid.terrain_at(cx, cy) == ROUGH
            assert grid.value_at(cx, cy) == FREE, (
                f"{name}: a rough zone sits inside a wall, where it can never bind"
            )


def test_spawn_pose_offsets_a_homogeneous_fleets_second_robot() -> None:
    world = WorldSpec.load(ALL_WORLDS[0])
    first = world.spawn_pose("husky", 0)
    second = world.spawn_pose("husky", 1)
    assert second != first


def test_missing_spawn_falls_back_to_base() -> None:
    world = WorldSpec.load(ALL_WORLDS[0])
    assert world.spawn_pose("no_such_spec") == world.base
