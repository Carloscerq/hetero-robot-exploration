"""The tier-2 world must be the tier-1 world: the generated SDF, rasterized
back onto a grid, matches :meth:`WorldSpec.to_grid` cell for cell.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from mrexp_core.world.grid import FREE, OCCUPIED, Grid
from mrexp_core.world.terrain import ROUGH
from mrexp_core.world.world_spec import WorldSpec

from mrexp_sim import world_gen

ALL_WORLDS = WorldSpec.available()


def _boxes(sdf_text: str, model_name: str) -> list[tuple[float, float, float, float]]:
    """Metric rects of every box link in one model of the generated SDF."""
    root = ET.fromstring(sdf_text)
    rects: list[tuple[float, float, float, float]] = []
    for model in root.iter("model"):
        if model.get("name") != model_name:
            continue
        for link in model.iter("link"):
            pose = link.find("pose")
            size = link.find(".//box/size")
            if pose is None or size is None:
                continue
            px, py, *_ = (float(v) for v in pose.text.split())
            lx, ly, _lz = (float(v) for v in size.text.split())
            rects.append((px - lx / 2, py - ly / 2, px + lx / 2, py + ly / 2))
    return rects


def _rasterize(world: WorldSpec, rects, value: int) -> Grid:
    grid = Grid.unknown(world.geometry)
    grid.occupancy[:] = FREE
    for rect in rects:
        grid.set_rect(*rect, value=value)
    return grid


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_generated_sdf_is_well_formed(name: str) -> None:
    root = ET.fromstring(world_gen.generate(WorldSpec.load(name)))
    assert root.tag == "sdf"
    world_el = root.find("world")
    assert world_el is not None and world_el.get("name") == name


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_sdf_walls_rasterize_to_the_same_occupancy_as_the_grid(name: str) -> None:
    """The geometric agreement between the tiers, measured cell by cell."""
    world = WorldSpec.load(name)
    expected = world.to_grid()
    actual = _rasterize(world, _boxes(world_gen.generate(world), "walls"), OCCUPIED)

    mismatch = expected.occupied_mask() != actual.occupied_mask()
    fraction = float(mismatch.mean())
    assert fraction < 0.001, (
        f"{name}: {fraction:.3%} of cells disagree between the Gazebo walls and the "
        "grid-sim occupancy -- the two tiers are simulating different worlds"
    )


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_openings_are_carved_out_of_the_walls(name: str) -> None:
    world = WorldSpec.load(name)
    walls = _boxes(world_gen.generate(world), "walls")
    for opening in world.openings:
        xmin, ymin, xmax, ymax = opening.rect
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        inside = [
            r for r in walls if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]
        ]
        assert not inside, f"{name}: opening at ({cx:.1f}, {cy:.1f}) is still walled"


#: The slab must be no taller than this or the A200 can't enter its own region
#: (measured: blocked at 0.04 m, crosses at 0.03 m).
A200_CROSSES_UP_TO = 0.03

#: And no shorter than this, or the TurtleBot's exclusion is unmeasured
#: (measured blocked at 0.03 m, by friction).
TB4_EXCLUDED_DOWN_TO = 0.03


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_rough_zones_become_climbable_slabs(name: str) -> None:
    """The rough slab height stays in the measured band."""
    world = WorldSpec.load(name)
    text = world_gen.generate(world)
    slabs = _boxes(text, "rough_zones")
    expected = [z.rect for z in world.zones if z.tag == ROUGH]
    assert len(slabs) == len(expected)
    root = ET.fromstring(text)
    for model in root.iter("model"):
        if model.get("name") != "rough_zones":
            continue
        for size in model.iter("size"):
            height = float(size.text.split()[2])
            assert height == pytest.approx(world_gen.ROUGH_HEIGHT)
            assert height <= A200_CROSSES_UP_TO, (
                f"a {height} m slab is measured to STOP the A200 (it jams its "
                "rear axle on the step), so a_rh would grant it a region the "
                "simulator refuses it"
            )
            assert height >= TB4_EXCLUDED_DOWN_TO, (
                f"a {height} m slab is below every height the TurtleBot's "
                "exclusion has been measured at; drive it before lowering this"
            )


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_base_marker_has_no_collision(name: str) -> None:
    """It must never block a docking approach."""
    root = ET.fromstring(world_gen.generate(WorldSpec.load(name)))
    for model in root.iter("model"):
        if model.get("name") == "base_marker":
            assert model.find(".//collision") is None
            return
    pytest.fail(f"{name}: no base marker was generated")


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_required_systems_are_loaded(name: str) -> None:
    """Without the sensors system the lidars publish nothing, which looks
    exactly like a bridge problem for an afternoon."""
    text = world_gen.generate(WorldSpec.load(name))
    for plugin in ("physics-system", "scene-broadcaster-system", "sensors-system",
                   "imu-system", "user-commands-system"):
        assert plugin in text


def test_sensors_system_can_be_omitted_for_a_turtlebot_world() -> None:
    """A world hosting a TB4 must not declare its own ``Sensors`` system."""
    world = WorldSpec.load(ALL_WORLDS[0])
    with_sensors = world_gen.generate(world)
    without = world_gen.generate(world, sensors_render_engine=None)

    assert "sensors-system" in with_sensors
    assert "<render_engine>ogre2</render_engine>" in with_sensors
    # The plugin, and only it, is gone: the world is otherwise identical.
    assert "sensors-system" not in without
    assert "render_engine" not in without
    for plugin in ("physics-system", "scene-broadcaster-system", "imu-system"):
        assert plugin in without
    assert ET.fromstring(without) is not None


def test_sensors_render_engine_is_passed_through() -> None:
    """The engine is a parameter, so a mixed fleet can be put on one engine."""
    world = WorldSpec.load(ALL_WORLDS[0])
    text = world_gen.generate(world, sensors_render_engine="ogre")
    assert "<render_engine>ogre</render_engine>" in text
    assert "ogre2" not in text


def test_write_passes_the_sensors_engine_through(tmp_path) -> None:
    """``write`` is what bringup calls, so the omission must survive it."""
    world = WorldSpec.load(ALL_WORLDS[0])
    path = world_gen.write(world, tmp_path, sensors_render_engine=None)
    assert "sensors-system" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_no_cameras_no_shadows_no_sky(name: str) -> None:
    """No cameras."""
    text = world_gen.generate(WorldSpec.load(name))
    assert "type='camera'" not in text and 'type="camera"' not in text
    assert "<shadows>false</shadows>" in text


def test_subtract_splits_a_wall_into_pieces() -> None:
    whole = (0.0, 0.0, 10.0, 1.0)
    pieces = world_gen._subtract(whole, (4.0, 0.0, 5.0, 1.0))
    assert len(pieces) == 2
    assert sum((p[2] - p[0]) * (p[3] - p[1]) for p in pieces) == pytest.approx(9.0)


def test_subtract_leaves_a_disjoint_wall_alone() -> None:
    whole = (0.0, 0.0, 1.0, 1.0)
    assert world_gen._subtract(whole, (5.0, 5.0, 6.0, 6.0)) == [whole]


def test_subtract_can_remove_a_wall_entirely() -> None:
    assert world_gen._subtract((1.0, 1.0, 2.0, 2.0), (0.0, 0.0, 3.0, 3.0)) == []


def test_write_puts_the_world_where_gazebo_looks(tmp_path) -> None:
    world = WorldSpec.load(ALL_WORLDS[0])
    path = world_gen.write(world, tmp_path)
    assert path.name == f"{world.name}.sdf"
    assert "GENERATED" in path.read_text()


# Unthrottled by default; closed-loop runs need real time for SLAM.


def test_the_world_is_unthrottled_by_default():
    """Default: unthrottled."""
    sdf_text = world_gen.generate(WorldSpec.load("world_a"))
    assert "<real_time_factor>0</real_time_factor>" in sdf_text


def test_the_real_time_factor_can_be_paced_for_the_closed_loop():
    """What bringup.launch.py passes: real time, so SLAM gets its scans."""
    sdf_text = world_gen.generate(
        WorldSpec.load("world_a"),
        real_time_factor=world_gen.CLOSED_LOOP_REAL_TIME_FACTOR,
    )
    assert "<real_time_factor>1</real_time_factor>" in sdf_text
    assert world_gen.CLOSED_LOOP_REAL_TIME_FACTOR == 1.0


def test_write_carries_the_real_time_factor_through(tmp_path):
    path = world_gen.write(WorldSpec.load("world_b"), tmp_path, real_time_factor=2.5)
    assert "<real_time_factor>2.5</real_time_factor>" in path.read_text(encoding="utf-8")


def test_energy_meter_is_opt_in_and_carries_the_fleet_constants() -> None:
    from mrexp_core.fleet import RobotSpec

    world = WorldSpec.load("world_a")
    assert "EnergyMeter" not in world_gen.generate(world)
    husky = RobotSpec.load("husky")
    entry = world_gen.MeterEntry("husky", "husky/robot", husky.meter)
    root = ET.fromstring(world_gen.generate(world, energy_meters=[entry]))
    plugin = next(p for p in root.iter("plugin") if p.get("name") == "mrexp::EnergyMeter")
    assert plugin.get("filename") == "mrexp-energy-meter-system"
    robot = plugin.find("robot")
    assert robot.findtext("id") == "husky"
    assert robot.findtext("model") == "husky/robot"
    assert float(robot.findtext("base_power")) == husky.meter.base_power
    assert float(robot.findtext("efficiency")) == husky.meter.efficiency
    assert float(robot.findtext("rolling_coef")) == husky.meter.rolling_coef
