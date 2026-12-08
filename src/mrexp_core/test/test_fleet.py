"""Fleet parameters, and the invariants that keep rho_r single-sourced."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import yaml

from mrexp_core.fleet import Fleet, RobotSpec, SensorSpec
from mrexp_core.world.terrain import FLAT, NARROW, ROUGH


def test_shipped_specs_load_and_validate() -> None:
    for name in ("husky", "turtlebot"):
        spec = RobotSpec.load(name)
        spec.validate()  # must not raise
        assert spec.name == name


def test_the_two_platforms_are_non_dominated() -> None:
    """Neither robot is simply better; otherwise assignment is trivial."""
    husky = RobotSpec.load("husky")
    turtlebot = RobotSpec.load("turtlebot")
    assert husky.speed > turtlebot.speed
    assert husky.sensor_range > turtlebot.sensor_range
    assert husky.energy_per_m > turtlebot.energy_per_m  # ...and pays for it
    # Accessibility cuts both ways.
    assert husky.can_enter(ROUGH) and not husky.can_enter(NARROW)
    assert turtlebot.can_enter(NARROW) and not turtlebot.can_enter(ROUGH)


def _spec_with(tmp_path, name: str, **sensor_overrides):
    raw = yaml.safe_load((RobotSpec.load(name).source).read_text())
    for key, value in sensor_overrides.items():
        if key in raw:
            raw[key] = value
        else:
            raw["sensor"][key] = value
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_planning_beyond_the_sensor_is_rejected(tmp_path) -> None:
    """rho_r may not exceed what the lidar physically reaches."""
    path = _spec_with(tmp_path, "husky", range_max=8.0)  # sensor_range is 20.0
    with pytest.raises(ValueError, match="exceeds"):
        RobotSpec.from_yaml(path)


def test_planning_inside_the_sensor_is_allowed(tmp_path) -> None:
    """rho_r below the physical range is a modelling choice, not an error."""
    path = _spec_with(tmp_path, "husky", range_max=130.0, range_min=0.9)
    spec = RobotSpec.from_yaml(path)
    assert spec.sensor_range == 20.0
    assert spec.sensor.range_max == 130.0


def test_planning_inside_the_blind_zone_is_rejected(tmp_path) -> None:
    """rho_r below range_min would count on returns the sensor never makes."""
    path = _spec_with(tmp_path, "husky", range_min=25.0, range_max=130.0)
    with pytest.raises(ValueError, match="blind zone"):
        RobotSpec.from_yaml(path)


@pytest.mark.parametrize(
    "field,value",
    [("speed", 0.0), ("sensor_range", -1.0), ("energy_capacity", 0.0),
     ("reserve_fraction", 1.0), ("energy_per_m", -0.1)],
)
def test_implausible_parameters_are_rejected(tmp_path, field, value) -> None:
    raw = yaml.safe_load((RobotSpec.load("turtlebot").source).read_text())
    raw[field] = value
    if field == "sensor_range":
        raw["sensor"]["range_max"] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        RobotSpec.from_yaml(path)


def test_empty_terrain_mask_is_rejected(tmp_path) -> None:
    raw = yaml.safe_load((RobotSpec.load("turtlebot").source).read_text())
    raw["terrain"] = []
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="terrain"):
        RobotSpec.from_yaml(path)


def test_unknown_terrain_tag_is_rejected(tmp_path) -> None:
    raw = yaml.safe_load((RobotSpec.load("turtlebot").source).read_text())
    raw["terrain"] = ["flat", "swamp"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="swamp"):
        RobotSpec.from_yaml(path)


def test_reserve_and_usable_energy_split_the_capacity() -> None:
    spec = RobotSpec.load("husky")
    assert spec.reserve == pytest.approx(spec.reserve_fraction * spec.energy_capacity)
    assert spec.usable_energy + spec.reserve == pytest.approx(spec.energy_capacity)


def test_energy_for_combines_distance_and_idle_time() -> None:
    """e_r * d + p_idle_r * t, with idle_power in W and the result in Wh."""
    spec = RobotSpec.load("husky")
    assert spec.energy_for(10.0, 0.0) == pytest.approx(10.0 * spec.energy_per_m)
    assert spec.energy_for(0.0, 3600.0) == pytest.approx(spec.idle_power)
    assert spec.energy_for(0.0, 0.0) == 0.0


def test_sweep_time_is_resolution_independent() -> None:
    """tau_rh is seconds of real sweeping, so halving the cell size and
    quadrupling the cell count must not change it."""
    spec = RobotSpec.load("turtlebot")
    coarse = spec.sweep_time(100, 0.2)
    fine = spec.sweep_time(400, 0.1)
    assert coarse == pytest.approx(fine)
    assert spec.sweep_time(100, 0.1) > RobotSpec.load("husky").sweep_time(100, 0.1)


def test_inscribed_radius_is_what_fits_through_a_gap() -> None:
    husky = RobotSpec.load("husky")
    assert husky.body.inscribed_radius == pytest.approx(0.335)
    assert husky.body.radius > husky.body.inscribed_radius


def test_sensor_topics_are_computed_in_one_place() -> None:
    husky = RobotSpec.load("husky")
    turtlebot = RobotSpec.load("turtlebot")
    assert husky.sensor.is_3d and not turtlebot.sensor.is_3d
    assert husky.sensor.gz_cloud_topic("husky") == "/husky/velodyne/points"
    assert turtlebot.sensor.gz_cloud_topic("tb") is None
    # SLAM's /scan is a different topic from the Velodyne's own.
    assert husky.sensor.ros_scan_topic("husky") == "/husky/scan"
    assert husky.sensor.gz_scan_topic("husky") != husky.sensor.ros_scan_topic("husky")


def test_rays_per_second_is_the_igpu_budget() -> None:
    husky = RobotSpec.load("husky")
    assert husky.sensor.rays_per_second == pytest.approx(16 * 900 * 10)


def test_compositions_load_and_assign_distinct_ids() -> None:
    for name in Fleet.available():
        fleet = Fleet.load(name)
        assert len(set(fleet.ids)) == len(fleet)
        for member in fleet:
            assert fleet.spec(member.id) is member.spec


def test_homogeneous_fleet_indexes_its_copies() -> None:
    fleet = Fleet.load("homo_husky")
    assert [m.index for m in fleet] == [0, 1]
    assert fleet.total_rays_per_second == pytest.approx(
        2 * RobotSpec.load("husky").sensor.rays_per_second
    )


def test_fleet_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        Fleet.from_dict({"name": "x", "robots": [{"id": "a", "spec": "husky"},
                                                 {"id": "a", "spec": "turtlebot"}]})


def test_empty_fleet_is_rejected() -> None:
    with pytest.raises(ValueError, match="no robots"):
        Fleet.from_dict({"name": "x", "robots": []})


def test_missing_robot_id_raises_keyerror() -> None:
    with pytest.raises(KeyError):
        Fleet.load("hetero")["nope"]


def test_sensor_spec_defaults_are_consistent() -> None:
    sensor = SensorSpec()
    assert not sensor.is_3d
    assert sensor.rays_per_second == pytest.approx(360 * 10)


def test_min_usable_range_clears_the_body():
    """How close a return may be believed: a mast-mounted 3D lidar sees its own body."""
    for name in ("husky", "turtlebot"):
        spec = RobotSpec.load(name)
        assert spec.min_usable_range > spec.body.radius, (
            f"{name}: a return closer than the robot's own extent would be "
            "trusted, and nothing real can be there"
        )
        assert spec.min_usable_range >= spec.sensor.range_min
        # and it must leave the sensor almost all of its useful span
        assert spec.min_usable_range < 0.2 * spec.sensor_range


def test_min_usable_range_never_exceeds_the_sensor_reach():
    """A bound above ``sensor_range`` would filter out every return there is."""
    for name in ("husky", "turtlebot"):
        spec = RobotSpec.load(name)
        assert spec.min_usable_range < spec.sensor.range_max


def test_min_usable_range_respects_a_sensor_with_a_large_minimum():
    """If a sensor's own minimum is the larger of the two, it wins."""
    base = RobotSpec.load("turtlebot")
    far = replace(base, sensor=replace(base.sensor, range_min=2.0))
    assert far.min_usable_range == pytest.approx(2.0)


def test_meter_block_is_optional_and_validated() -> None:
    from mrexp_core.fleet import MeterSpec

    bare = RobotSpec.from_dict({"name": "x"})
    assert bare.meter is None and bare.energy_calibrated is False
    spec = RobotSpec.from_dict({"name": "x", "energy_calibrated": True,
                                "meter": {"base_power": 5, "efficiency": 0.5,
                                          "rolling_coef": 0.02}})
    assert spec.meter == MeterSpec(5.0, 0.5, 0.02) and spec.energy_calibrated
    with pytest.raises(ValueError, match="efficiency"):
        RobotSpec.from_dict({"name": "x", "meter": {"efficiency": 0.0}})


def test_both_platforms_carry_a_meter() -> None:
    for name in ("husky", "turtlebot"):
        assert RobotSpec.load(name).meter is not None
