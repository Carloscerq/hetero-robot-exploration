"""Conformance of the fleet configs with the vendor descriptions.

* Parser tests use fixtures written here.
* Conformance tests read the installed descriptions (container only).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mrexp_core.fleet import RobotSpec

from mrexp_sim import vendor_conform as vc

# The conformance half needs the vendor descriptions on the ament index. The
# `robots` fixture skips with a reason rather than failing, so a host-side
# `pytest src/` still runs the parser tests instead of erroring at collection.


@pytest.fixture(scope="module")
def robots():
    pytest.importorskip(
        "ament_index_python",
        reason="vendor descriptions are only installed in the container",
    )
    pytest.importorskip(
        "clearpath_config",
        reason="vendor configs are only parseable in the container",
    )
    try:
        return {r.name: r for r in vc.vendor_robots()}
    except Exception as exc:  # noqa: BLE001 - a missing vendor package reads as a skip
        pytest.skip(f"vendor descriptions unavailable: {exc}")


# the parser, on fixtures of its own


def _write(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(
        '<?xml version="1.0"?>\n'
        '<robot xmlns:xacro="http://ros.org/wiki/xacro">\n' + body + "\n</robot>\n",
        encoding="utf-8",
    )
    return path


def test_properties_read_literals_and_expressions(tmp_path):
    path = _write(
        tmp_path,
        "p.urdf.xacro",
        """
        <xacro:property name="track" value="0.555" />
        <xacro:property name="radius" value="${16.4*cm2m}" />
        <xacro:property name="half" value="${track/2}" />
        """,
    )
    props = vc.xacro_properties(path)
    assert props["track"] == pytest.approx(0.555)
    # the cm2m shorthand, which every create3 dimension is written with
    assert props["radius"] == pytest.approx(0.164)
    # and a property defined in terms of an earlier one, in document order
    assert props["half"] == pytest.approx(0.2775)


def test_properties_skip_what_they_cannot_evaluate(tmp_path):
    """A value the reader does not understand must be absent, never guessed."""
    path = _write(
        tmp_path,
        "p.urdf.xacro",
        """
        <xacro:property name="good" value="1.5" />
        <xacro:property name="mesh" value="package://foo/bar.dae" />
        <xacro:property name="fn" value="${some_undefined_macro(3)}" />
        """,
    )
    props = vc.xacro_properties(path)
    assert props["good"] == pytest.approx(1.5)
    assert "mesh" not in props
    assert "fn" not in props


def test_properties_accept_a_seed_from_an_included_file(tmp_path):
    path = _write(
        tmp_path,
        "p.urdf.xacro",
        '<xacro:property name="derived" value="${base*2}" />',
    )
    assert "derived" not in vc.xacro_properties(path)
    seeded = vc.xacro_properties(path, seed={"base": 0.25})
    assert seeded["derived"] == pytest.approx(0.5)


def test_macro_defaults_are_read_and_required_params_ignored(tmp_path):
    path = _write(
        tmp_path,
        "m.urdf.xacro",
        """
        <xacro:macro name="thing" params="name parent_link *origin
                                          min_range:=0.9 max_range:=130.0
                                          update_rate:=20">
        </xacro:macro>
        """,
    )
    defaults = vc.xacro_macro_defaults(path, "thing")
    assert defaults == pytest.approx(
        {"min_range": 0.9, "max_range": 130.0, "update_rate": 20.0}
    )
    # `name`, `parent_link` and `*origin` have no default and must not appear
    assert "name" not in defaults and "origin" not in defaults


def test_missing_macro_is_an_error_not_an_empty_dict(tmp_path):
    path = _write(tmp_path, "m.urdf.xacro", '<xacro:macro name="a" params="x:=1"/>')
    with pytest.raises(vc.VendorConformError, match="not found"):
        vc.xacro_macro_defaults(path, "b")


def test_sample_arithmetic_matches_the_vendor_macro():
    """The VLP-16 defaults give 900 x 15, not 900 x 16."""
    assert vc._samples(-3.141592, 3.141592, 0.4) == 900
    assert vc._samples(-0.261799, 0.261799, 2.0) == 15


# the real vendor descriptions


def test_both_vendor_robots_are_declared(robots):
    assert set(robots) == {"a200", "turtlebot4"}


@pytest.mark.parametrize("name", ["a200", "turtlebot4"])
def test_vendor_numbers_are_physically_sane(robots, name):
    """Guard against a parse that "succeeded" into nonsense."""
    robot = robots[name]
    body, sensor = robot.body, robot.sensor

    assert 0.0 < body.length < 3.0
    assert 0.0 < body.width < 3.0
    assert 0.0 < body.wheel_radius < 0.5
    assert 0.0 < body.wheel_separation < body.width + 0.2
    assert 0.0 < body.max_linear_velocity < 10.0
    assert 0.0 <= sensor.range_min < sensor.range_max < 500.0
    assert sensor.samples_h >= 1 and sensor.samples_v >= 1
    assert 0.0 < sensor.rate <= 200.0
    assert all(p.exists() for p in body.source + sensor.source)


def test_a200_matches_the_vendor_velodyne_and_chassis(robots):
    """The numbers the project relies on, pinned to the descriptions."""
    a200 = robots["a200"]
    # clearpath_sensors_description/urdf/velodyne_lidar.urdf.xacro macro defaults
    assert a200.sensor.range_min == pytest.approx(0.9)
    assert a200.sensor.range_max == pytest.approx(130.0)
    assert a200.sensor.rate == pytest.approx(20.0)
    assert (a200.sensor.samples_h, a200.sensor.samples_v) == (900, 15)
    # clearpath_platform_description/urdf/a200/
    assert a200.body.length == pytest.approx(0.98740)
    assert a200.body.wheel_separation == pytest.approx(0.555)
    assert a200.body.wheel_radius == pytest.approx(0.1651)
    # over the wheels: 0.555 track + 0.1143 wheel width, which is husky.yaml's 0.670
    assert a200.body.width == pytest.approx(0.6693)
    assert a200.body.max_linear_velocity == pytest.approx(1.0)


def test_turtlebot4_matches_the_vendor_rplidar_and_create3(robots):
    tb4 = robots["turtlebot4"]
    # turtlebot4_description/urdf/sensors/rplidar.urdf.xacro
    assert tb4.sensor.range_min == pytest.approx(0.164)
    assert tb4.sensor.range_max == pytest.approx(12.0)
    assert tb4.sensor.samples_h == 640
    assert tb4.sensor.samples_v == 1
    assert tb4.sensor.rate == pytest.approx(62.0)
    # irobot_create_description: 2 x 0.164 shell, 0.233 track, 0.03575 wheel
    assert tb4.body.length == pytest.approx(0.328)
    assert tb4.body.width == pytest.approx(0.328)
    assert tb4.body.wheel_separation == pytest.approx(0.233)
    assert tb4.body.wheel_radius == pytest.approx(0.03575)
    # the TB4 ceiling from configs/fleet/vendor/turtlebot4.yaml, not the
    # clearpath `generic` placeholder of 1.0 m/s
    assert tb4.body.max_linear_velocity == pytest.approx(0.31)


# conformance proper


@pytest.mark.parametrize("name", ["a200", "turtlebot4"])
def test_fleet_config_conforms_to_its_vendor_robot(robots, name):
    report = vc.check(robots[name])
    assert report.ok, "\n" + str(report)


@pytest.mark.parametrize("name", ["a200", "turtlebot4"])
def test_rho_r_fits_inside_the_physical_sensor(robots, name):
    """``rho_r <= range_max`` for every robot."""
    robot = robots[name]
    spec = RobotSpec.load(robot.fleet_spec)
    assert robot.sensor.range_min <= spec.sensor_range <= robot.sensor.range_max


def test_the_a200_headroom_is_the_documented_modelling_choice(robots):
    """And the gap is large: the planner uses a fraction of the sensor."""
    spec = RobotSpec.load("husky")
    assert spec.sensor_range == pytest.approx(20.0)
    assert robots["a200"].sensor.range_max / spec.sensor_range > 5.0


@pytest.mark.parametrize("name", ["a200", "turtlebot4"])
def test_fleet_footprint_never_underestimates_the_vendor_body(robots, name):
    """The inflation direction that keeps the robot out of walls."""
    robot = robots[name]
    spec = RobotSpec.load(robot.fleet_spec)
    assert spec.body.length >= robot.body.length - vc.GEOMETRY_TOL
    assert spec.body.width >= robot.body.width - vc.GEOMETRY_TOL


def test_turtlebot4_still_fits_the_world_a_doorway(robots):
    """The TB4's footprint fits world_a's 0.6 m doorway."""
    doorway = 0.6  # configs/worlds/world_a.yaml
    spec = RobotSpec.load("turtlebot")
    assert spec.body.width < doorway
    assert robots["turtlebot4"].body.width < doorway
    # and the Husky genuinely does NOT fit, which is the other half of a_rh
    assert RobotSpec.load("husky").body.width > doorway
    assert robots["a200"].body.width > doorway


@pytest.mark.parametrize("name", ["a200", "turtlebot4"])
def test_planned_speed_is_deliverable(robots, name):
    robot = robots[name]
    spec = RobotSpec.load(robot.fleet_spec)
    assert spec.speed <= robot.body.max_linear_velocity + 1e-9


def test_vendor_configs_point_at_the_ground_truth_xacro(robots):
    """The vendor config keeps the PosePublisher injection hook."""
    clearpath_config = pytest.importorskip("clearpath_config.clearpath_config")
    read_yaml = pytest.importorskip("clearpath_config.common.utils.yaml").read_yaml

    for name in vc.vendor_names():
        path = vc.vendor_config_path(name)
        assert path.exists(), path
        config = clearpath_config.ClearpathConfig(read_yaml(str(path)))
        urdf = config.platform.extras.urdf
        assert urdf is not None, f"{name} declares no platform.extras.urdf"
        assert urdf["package"] == "mrexp_sim"
        assert urdf["path"] == "urdf/pose_truth.urdf.xacro"


def test_vendor_namespaces_are_distinct_and_are_fleet_ids(robots):
    """``fleet.py``: "the id is the ROS namespace"."""
    clearpath_config = pytest.importorskip("clearpath_config.clearpath_config")
    read_yaml = pytest.importorskip("clearpath_config.common.utils.yaml").read_yaml

    seen = {}
    for name in vc.vendor_names():
        config = clearpath_config.ClearpathConfig(
            read_yaml(str(vc.vendor_config_path(name)))
        )
        seen[name] = config.get_namespace().strip("/")

    assert len(set(seen.values())) == len(seen), f"namespace collision: {seen}"
    assert seen["a200"] == vc.vendor_robot("a200").fleet_spec
    assert seen["turtlebot4"] == vc.vendor_robot("turtlebot4").fleet_spec


def test_blind_spot_divergence_is_reported_for_both_robots(robots):
    """Fleet near fields are closer than the vendor sensors': reported, not failed."""
    for name, expected in (("a200", 0.9), ("turtlebot4", 0.164)):
        report = vc.check(robots[name])
        notes = [n for n in report.notes if "BLIND SPOT DIVERGENCE" in n]
        assert len(notes) == 1, f"{name}: {report}"
        assert str(expected) in notes[0]


def test_turtlebot4_footprint_upper_bound_is_not_asserted(robots):
    """The TB4's vendor figure is a shell under a mesh, so only the A200 is checked
    both ways.
    """
    assert robots["turtlebot4"].body.footprint_is_lower_bound is True
    assert robots["a200"].body.footprint_is_lower_bound is False

    tb4 = vc.check(robots["turtlebot4"])
    names = [n for n, _, _ in tb4.checks]
    assert "fleet width ~ vendor width" not in names
    assert "fleet width >= vendor width" in names
    assert any("footprint upper bound unchecked" in n for n in tb4.notes)

    a200 = vc.check(robots["a200"])
    assert "fleet width ~ vendor width" in [n for n, _, _ in a200.checks]


def test_rate_divergence_is_reported_rather_than_asserted(robots):
    """Sensor rate differences are reported, not failed."""
    assert vc.rate_divergence(robots["a200"]) == pytest.approx(10.0)
    report = vc.check(robots["a200"])
    assert report.ok
    assert any("RATE DIVERGENCE" in n for n in report.notes)


def test_report_renders_failures_legibly(robots):
    """A failing report has to say which robot, which check and both numbers."""
    robot = robots["turtlebot4"]
    spec = RobotSpec.load(robot.fleet_spec)
    broken = RobotSpec.from_dict(
        {
            **{
                "name": spec.name,
                "platform": spec.platform,
                "speed": spec.speed,
                # a rho_r past the RPLIDAR's 12 m reach: the exact silent failure
                "sensor_range": 40.0,
                "energy_capacity": spec.energy_capacity,
                "energy_per_m": spec.energy_per_m,
                "idle_power": spec.idle_power,
                "reserve_fraction": spec.reserve_fraction,
                "terrain": sorted(spec.terrain),
            },
            "body": {
                "length": spec.body.length,
                "width": spec.body.width,
                "height": spec.body.height,
                "mass": spec.body.mass,
                "wheel_radius": spec.body.wheel_radius,
                "wheel_separation": spec.body.wheel_separation,
                "drive": spec.body.drive,
            },
            "sensor": {
                "type": spec.sensor.type,
                "topic": spec.sensor.topic,
                "range_min": spec.sensor.range_min,
                "range_max": 40.0,
                "rate": spec.sensor.rate,
                "horizontal_samples": spec.sensor.horizontal_samples,
                "vertical_samples": spec.sensor.vertical_samples,
            },
        }
    )

    report = vc.check(robot, spec=broken)
    assert not report.ok
    text = str(report)
    assert text.startswith("FAIL")
    assert "rho_r <= range_max" in text
    assert "40.0" in text and "12.0" in text
    assert [name for name, ok, _ in report.checks if not ok]


def test_main_exits_zero_on_the_real_fleet(robots, capsys):
    """The bringup pre-flight path, not only the pytest one."""
    assert vc.main([]) == 0
    out = capsys.readouterr().out
    assert "a200" in out and "turtlebot4" in out
    assert "FAIL" not in out
