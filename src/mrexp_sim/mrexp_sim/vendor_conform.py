"""Conformance of the vendor robot descriptions against ``configs/fleet/``.

Reads the vendor xacro sources (via ``ament_index``) and checks:

* ``rho_r <= range_max``: the planning range fits inside the sensor;
* ``s_r <=`` the controller's speed ceiling;
* the fleet footprint is not smaller than the vendor body.

Needs the vendor packages, so it only runs in the container. The Create 3's
outer shell is a mesh, so the TB4 footprint is only bounded from below.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from mrexp_core.fleet import RobotSpec

#
# GEOMETRY_TOL absorbs datasheet vs CAD rounding. RATE_TOL is zero: a sensor
# rate either matches or needs re-profiling.
GEOMETRY_TOL = 0.01   # m, absolute
RATE_TOL = 0.0        # Hz


class VendorConformError(AssertionError):
    """A fleet config and the vendor description it claims to describe disagree."""


#
# Reads <xacro:property> values and macro param defaults, evaluating simple
# arithmetic. Anything else returns None instead of guessing.

_PROPERTY_RE = re.compile(
    r"""<xacro:property\s+name\s*=\s*["']([A-Za-z0-9_]+)["']\s+"""
    r"""value\s*=\s*["']([^"']*)["']""",
    re.VERBOSE,
)
_MACRO_RE = re.compile(
    r"""<xacro:macro\s+name\s*=\s*["'](?P<name>[A-Za-z0-9_]+)["']"""
    r"""\s+params\s*=\s*["'](?P<params>[^"']*)["']""",
    re.VERBOSE | re.DOTALL,
)

# The unit shorthands every irobot_create / turtlebot4 xacro multiplies by,
# defined in irobot_create_description/urdf/common_properties.urdf.xacro.
_UNITS = {"cm2m": 1 / 100.0, "mm2m": 1 / 1000.0, "in2m": 0.0254, "pi": math.pi}

_SAFE_EXPR = re.compile(r"^[0-9eE_+\-*/(). ]+$")


def _evaluate(raw: str, scope: dict[str, float]) -> float | None:
    """Resolve one xacro value to a float, or None if it is not arithmetic.

    Handles a bare literal (``0.555``) and the ``${...}`` expression form over
    previously seen properties and the unit shorthands (``${16.4*cm2m}``).
    """
    text = raw.strip()
    if not text:
        return None

    match = re.fullmatch(r"\$\{(.*)\}", text, re.DOTALL)
    if match:
        expr = match.group(1)
        # Substitute known names, longest first so cm2m is not eaten by a
        # shorter prefix, then require the remainder to be pure arithmetic.
        for name in sorted(scope, key=len, reverse=True):
            expr = re.sub(rf"\b{re.escape(name)}\b", repr(float(scope[name])), expr)
        if not _SAFE_EXPR.fullmatch(expr):
            return None
        try:
            return float(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307
        except (ArithmeticError, SyntaxError, ValueError):
            return None

    try:
        return float(text)
    except ValueError:
        return None


def xacro_properties(path: Path, seed: dict[str, float] | None = None) -> dict[str, float]:
    """Every ``<xacro:property>`` in one file that resolves to a number.
    ``seed`` supplies constants from included files.
    """
    scope: dict[str, float] = dict(_UNITS)
    if seed:
        scope.update(seed)

    out: dict[str, float] = {}
    text = path.read_text(encoding="utf-8")
    for name, raw in _PROPERTY_RE.findall(text):
        value = _evaluate(raw, scope)
        if value is not None:
            scope[name] = value
            out[name] = value
    return out


def xacro_macro_defaults(path: Path, macro: str) -> dict[str, float]:
    """Default values of one macro's ``params="name:=value"`` entries."""
    text = path.read_text(encoding="utf-8")
    for match in _MACRO_RE.finditer(text):
        if match.group("name") != macro:
            continue
        out: dict[str, float] = {}
        for token in match.group("params").split():
            if ":=" not in token:
                continue  # a required positional param, or a *block
            name, _, raw = token.partition(":=")
            value = _evaluate(raw, dict(_UNITS))
            if value is not None:
                out[name.strip()] = value
        return out
    raise VendorConformError(f"macro {macro!r} not found in {path}")


def share(package: str) -> Path:
    """``<package>``'s installed share directory (imported lazily)."""
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory(package))




@dataclass(frozen=True)
class VendorSensor:
    """A vendor sensor's declared capability, as its own description states it."""

    range_min: float
    range_max: float
    samples_h: int
    samples_v: int
    rate: float
    source: tuple[Path, ...] = ()


@dataclass(frozen=True)
class VendorBody:
    """A vendor platform's declared geometry. ``width`` is over the wheels."""

    length: float
    width: float
    wheel_radius: float
    wheel_separation: float
    max_linear_velocity: float
    source: tuple[Path, ...] = ()
    notes: tuple[str, ...] = ()
    # True when the largest analytic solid is smaller than the real robot,
    # so the figure only bounds the footprint from below.
    footprint_is_lower_bound: bool = False


@dataclass(frozen=True)
class VendorRobot:
    """One vendor robot, paired with the ``configs/fleet/`` spec it must match."""

    name: str            # the configs/fleet/vendor/<name>.yaml stem
    fleet_spec: str      # the configs/fleet/<spec>.yaml stem it describes
    body: VendorBody
    sensor: VendorSensor


def _a200() -> VendorRobot:
    platform = share("clearpath_platform_description")
    sensors = share("clearpath_sensors_description")

    a200 = platform / "urdf" / "a200" / "a200.urdf.xacro"
    # indoor and outdoor wheels are declared with identical radius and width;
    # the check reads indoor and asserts the pair agrees, so a vendor that ever
    # splits them stops being silently averaged over.
    indoor = platform / "urdf" / "a200" / "drivetrain" / "wheels" / "indoor.urdf.xacro"
    outdoor = platform / "urdf" / "a200" / "drivetrain" / "wheels" / "outdoor.urdf.xacro"
    velodyne = sensors / "urdf" / "velodyne_lidar.urdf.xacro"

    chassis = xacro_properties(a200)
    wheels_in = xacro_properties(indoor)
    wheels_out = xacro_properties(outdoor)

    for key_in, key_out in (
        ("a200_indoor_wheel_radius", "a200_outdoor_wheel_radius"),
        ("a200_indoor_wheel_width", "a200_outdoor_wheel_width"),
    ):
        if wheels_in[key_in] != wheels_out[key_out]:
            raise VendorConformError(
                f"A200 indoor and outdoor wheels disagree: {key_in}="
                f"{wheels_in[key_in]} vs {key_out}={wheels_out[key_out]}. "
                "This module reads the indoor set; pick one deliberately."
            )

    track = chassis["wheel_track"]
    wheel_width = wheels_in["a200_indoor_wheel_width"]

    body = VendorBody(
        length=chassis["base_x_size"],
        width=track + wheel_width,
        wheel_radius=wheels_in["a200_indoor_wheel_radius"],
        wheel_separation=track,
        # The controller ceiling comes from the vendor platform config.
        max_linear_velocity=_extras_max_linear_velocity("a200"),
        source=(a200, indoor),
        notes=(
            f"chassis box is {chassis['base_y_size']:.4f} m wide; "
            f"{track:.3f} + {wheel_width:.4f} over the wheels is the figure used",
        ),
    )

    params = xacro_macro_defaults(velodyne, "velodyne_lidar")
    sensor = VendorSensor(
        range_min=params["min_range"],
        range_max=params["max_range"],
        # The macro derives its sample counts from the angular resolutions
        # rather than declaring them, so the same arithmetic is repeated here.
        samples_h=_samples(params["min_ang_h"], params["max_ang_h"], params["ang_res_h"]),
        samples_v=_samples(params["min_ang_v"], params["max_ang_v"], params["ang_res_v"]),
        rate=params["update_rate"],
        source=(velodyne,),
    )
    return VendorRobot(name="a200", fleet_spec="husky", body=body, sensor=sensor)


def _turtlebot4() -> VendorRobot:
    create = share("irobot_create_description")
    tb4 = share("turtlebot4_description")

    create3 = create / "urdf" / "create3.urdf.xacro"
    wheel = create / "urdf" / "wheel.urdf.xacro"
    rplidar = tb4 / "urdf" / "sensors" / "rplidar.urdf.xacro"

    chassis = xacro_properties(create3)
    wheel_props = xacro_properties(wheel)

    shell_diameter = 2.0 * chassis["body_radius"]
    body = VendorBody(
        # Round robot: one diameter serves as both. This is the SHELL beneath
        # the bumper mesh, which is the largest analytic solid the description
        # offers -- see the module docstring.
        length=shell_diameter,
        width=shell_diameter,
        wheel_radius=wheel_props["radius"],
        wheel_separation=chassis["distance_between_wheels"],
        max_linear_velocity=_extras_max_linear_velocity("turtlebot4"),
        source=(create3, wheel),
        footprint_is_lower_bound=True,
        notes=(
            "shell radius only; the Create 3's outer surface is a bumper MESH "
            "and has no analytic radius, so the real robot is ~0.339 m over the "
            "bumper against this 0.328 m shell",
        ),
    )

    # The RPLIDAR is declared as attributes on a ray_sensor call, not as
    # properties, so it is read from that element directly.
    sensor = _ray_sensor(rplidar)
    return VendorRobot(name="turtlebot4", fleet_spec="turtlebot", body=body, sensor=sensor)


def _samples(min_ang: float, max_ang: float, res_deg: float) -> int:
    """The vendor macro's sample arithmetic, ``round((max - min) * 180 / (res * pi))``.
    Yields 15 vertical beams for the VLP-16 defaults.
    """
    return int(round((max_ang - min_ang) * 180.0 / (res_deg * math.pi)))


_RAY_ATTR_RE = re.compile(r"""([A-Za-z0-9_]+)\s*=\s*["']([^"']*)["']""")


def _ray_sensor(path: Path) -> VendorSensor:
    """Read the ``<xacro:ray_sensor .../>`` call in a TurtleBot 4 sensor file."""
    text = path.read_text(encoding="utf-8")
    start = text.find("<xacro:ray_sensor")
    if start < 0:
        raise VendorConformError(f"no <xacro:ray_sensor> in {path}")
    end = text.find(">", start)
    attrs = dict(_RAY_ATTR_RE.findall(text[start:end]))

    def need(key: str) -> float:
        if key not in attrs:
            raise VendorConformError(f"ray_sensor in {path} declares no {key!r}")
        value = _evaluate(attrs[key], dict(_UNITS))
        if value is None:
            raise VendorConformError(
                f"ray_sensor {key!r}={attrs[key]!r} in {path} is not a number this "
                "module can evaluate"
            )
        return value

    return VendorSensor(
        range_min=need("r_min"),
        range_max=need("r_max"),
        samples_h=int(need("h_samples")),
        samples_v=1,  # a planar scanner
        rate=need("update_rate"),
        source=(path,),
    )


def _extras_max_linear_velocity(vendor_name: str) -> float:
    """``platform.extras``' effective forward speed ceiling for a vendor robot,
    read through the attribute so defaults resolve.
    """
    from clearpath_config.clearpath_config import ClearpathConfig
    from clearpath_config.common.utils.yaml import read_yaml

    config = ClearpathConfig(read_yaml(str(vendor_config_path(vendor_name))))
    return float(config.platform.extras.linear_max_velocity)


def vendor_config_path(name: str) -> Path:
    """``configs/fleet/vendor/<name>.yaml``, found the way the fleet configs are."""
    from mrexp_core import paths

    return paths.fleet_dir() / "vendor" / f"{Path(name).stem}.yaml"


_BUILDERS = {"a200": _a200, "turtlebot4": _turtlebot4}


def vendor_robots() -> tuple[VendorRobot, ...]:
    """Every vendor robot this repository declares, read from the descriptions."""
    return tuple(build() for build in _BUILDERS.values())


def vendor_robot(name: str) -> VendorRobot:
    if name not in _BUILDERS:
        raise VendorConformError(
            f"unknown vendor robot {name!r}; known: {sorted(_BUILDERS)}"
        )
    return _BUILDERS[name]()


def vendor_names() -> tuple[str, ...]:
    return tuple(_BUILDERS)




@dataclass
class Report:
    """What conformance found, as text, so the CLI and the test say the same thing."""

    robot: str
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def record(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append((name, bool(ok), detail))

    @property
    def failures(self) -> list[tuple[str, bool, str]]:
        return [c for c in self.checks if not c[1]]

    @property
    def ok(self) -> bool:
        return not self.failures

    def __str__(self) -> str:
        lines = [f"{'PASS' if self.ok else 'FAIL'}  {self.robot}"]
        for name, ok, detail in self.checks:
            lines.append(f"    {'ok ' if ok else 'XX '} {name}: {detail}")
        for note in self.notes:
            lines.append(f"    -- {note}")
        return "\n".join(lines)


def check(vendor: VendorRobot, spec: RobotSpec | None = None) -> Report:
    """Compare one vendor robot against the ``configs/fleet/`` spec it describes."""
    if spec is None:
        spec = RobotSpec.load(vendor.fleet_spec)

    report = Report(robot=f"{vendor.name} <-> configs/fleet/{vendor.fleet_spec}.yaml")
    body, sensor = vendor.body, vendor.sensor

    report.record(
        "rho_r <= range_max",
        spec.sensor_range <= sensor.range_max,
        f"rho_r={spec.sensor_range} m, vendor range_max={sensor.range_max} m "
        f"(headroom {sensor.range_max - spec.sensor_range:+.1f} m)",
    )
    # A planning range below the sensor's blind spot would mean the planner
    # counts on returns the sensor cannot produce at all.
    report.record(
        "rho_r >= range_min",
        spec.sensor_range >= sensor.range_min,
        f"rho_r={spec.sensor_range} m, vendor range_min={sensor.range_min} m",
    )
    report.record(
        "fleet range_max <= vendor range_max",
        spec.sensor.range_max <= sensor.range_max + 1e-9,
        f"fleet {spec.sensor.range_max} m, vendor {sensor.range_max} m",
    )
    # A smaller fleet range_min than the vendor's is reported as a divergence,
    # not a failure.
    if spec.sensor.range_min < sensor.range_min - 1e-9:
        report.notes.append(
            f"BLIND SPOT DIVERGENCE: fleet declares range_min "
            f"{spec.sensor.range_min} m, vendor {sensor.range_min} m -- the "
            f"planner counts returns from {sensor.range_min - spec.sensor.range_min:.3f} m "
            "closer than the sensor can produce them"
        )

    report.record(
        "s_r <= vendor max linear velocity",
        spec.speed <= body.max_linear_velocity + 1e-9,
        f"s_r={spec.speed} m/s, vendor ceiling={body.max_linear_velocity} m/s",
    )

    report.record(
        "fleet length >= vendor length",
        spec.body.length >= body.length - GEOMETRY_TOL,
        f"fleet {spec.body.length} m, vendor {body.length:.4f} m",
    )
    report.record(
        "fleet width >= vendor width",
        spec.body.width >= body.width - GEOMETRY_TOL,
        f"fleet {spec.body.width} m, vendor {body.width:.4f} m",
    )
    # The fleet footprint must not be much larger than the vendor's either
    # (only checked where the vendor figure is the real outline).
    if body.footprint_is_lower_bound:
        report.notes.append(
            f"footprint upper bound unchecked: vendor figure "
            f"{body.length:.4f} x {body.width:.4f} m is a lower bound, fleet "
            f"declares {spec.body.length} x {spec.body.width} m "
            f"({spec.body.width - body.width:+.4f} m)"
        )
    else:
        report.record(
            "fleet length ~ vendor length",
            abs(spec.body.length - body.length) <= GEOMETRY_TOL,
            f"|{spec.body.length} - {body.length:.4f}| <= {GEOMETRY_TOL}",
        )
        report.record(
            "fleet width ~ vendor width",
            abs(spec.body.width - body.width) <= GEOMETRY_TOL,
            f"|{spec.body.width} - {body.width:.4f}| <= {GEOMETRY_TOL}",
        )

    report.record(
        "wheel_radius ~ vendor",
        abs(spec.body.wheel_radius - body.wheel_radius) <= GEOMETRY_TOL,
        f"fleet {spec.body.wheel_radius} m, vendor {body.wheel_radius} m",
    )
    report.record(
        "wheel_separation ~ vendor",
        abs(spec.body.wheel_separation - body.wheel_separation) <= GEOMETRY_TOL,
        f"fleet {spec.body.wheel_separation} m, vendor {body.wheel_separation} m",
    )

    for note in body.notes:
        report.notes.append(note)

    if abs(spec.sensor.rate - sensor.rate) > RATE_TOL:
        report.notes.append(
            f"RATE DIVERGENCE: fleet plans {spec.sensor.rate} Hz, vendor declares "
            f"{sensor.rate} Hz -- re-profile RTF before trusting a latency number"
        )
    if spec.sensor.horizontal_samples != sensor.samples_h:
        report.notes.append(
            f"beam count: fleet {spec.sensor.horizontal_samples}x"
            f"{spec.sensor.vertical_samples}, vendor {sensor.samples_h}x"
            f"{sensor.samples_v}"
        )

    return report


def check_all(names: Iterable[str] | None = None) -> list[Report]:
    chosen = tuple(names) if names is not None else vendor_names()
    return [check(vendor_robot(name)) for name in chosen]


def rate_divergence(vendor: VendorRobot, spec: RobotSpec | None = None) -> float:
    """Vendor rate minus planned rate, in Hz. Positive means the vendor is faster."""
    if spec is None:
        spec = RobotSpec.load(vendor.fleet_spec)
    return vendor.sensor.rate - spec.sensor.rate


def main(argv: list[str] | None = None) -> int:
    """``ros2 run mrexp_sim vendor_conform`` -- a pre-flight check for bringup.

    Exits non-zero on any failure, so it can gate a launch instead of only
    running under pytest.
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "robots",
        nargs="*",
        help=f"vendor robots to check (default: all of {', '.join(vendor_names())})",
    )
    args = parser.parse_args(argv)

    reports = check_all(args.robots or None)
    failed = 0
    for report in reports:
        print(report)
        failed += len(report.failures)
    if failed:
        print(f"\n{failed} conformance check(s) FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
