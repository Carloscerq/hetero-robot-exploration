"""``configs/fleet/*.yaml`` -> typed fleet parameters, as the optimization sees them.

Of a robot the algorithm knows only ``s_r``, ``rho_r``, ``E_r``, ``e_r``,
``sigma_r`` and a terrain mask, all read from here. No rclpy.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Sequence

import yaml

from mrexp_core.world.terrain import FLAT, terrain_code


@dataclass(frozen=True)
class SensorSpec:
    """The lidar. ``horizontal_samples`` is both tier 1's beam count and the SDF's
    ``<horizontal><samples>``.
    """

    type: str = "lidar2d"
    topic: str = "scan"
    vertical_samples: int = 1
    horizontal_samples: int = 360
    vertical_fov_deg: float = 0.0
    rate: float = 10.0
    range_min: float = 0.1
    range_max: float = 8.0
    noise_stddev: float = 0.01
    mount_z: float = 0.2

    @property
    def is_3d(self) -> bool:
        return self.vertical_samples > 1

    def gz_scan_topic(self, robot_id: str) -> str:
        """Where Gazebo publishes this sensor's ``gz.msgs.LaserScan``."""
        return f"/{robot_id}/{self.topic}"

    def gz_cloud_topic(self, robot_id: str) -> str | None:
        """Where a 3D lidar publishes its ``gz.msgs.PointCloudPacked``."""
        return f"/{robot_id}/{self.topic}/points" if self.is_3d else None

    def ros_scan_topic(self, robot_id: str) -> str:
        """The ``/scan`` SLAM and Nav2 consume: the sensor topic for a 2D lidar, the
        ``pointcloud_to_laserscan`` output for a 3D one.
        """
        return f"/{robot_id}/scan"

    @property
    def rays_per_second(self) -> float:
        """Rays per scan the iGPU has to render."""
        return self.vertical_samples * self.horizontal_samples * self.rate


@dataclass(frozen=True)
class BodySpec:
    length: float = 0.4
    width: float = 0.4
    height: float = 0.2
    mass: float = 5.0
    wheel_radius: float = 0.05
    wheel_separation: float = 0.3
    drive: str = "differential"
    color: tuple[float, float, float, float] = (0.3, 0.3, 0.3, 1.0)

    @property
    def radius(self) -> float:
        """Circumscribed radius -- Nav2's inflation radius in tier 2."""
        return 0.5 * float((self.length**2 + self.width**2) ** 0.5)

    @property
    def inscribed_radius(self) -> float:
        """Half the narrowest body dimension: tier 1's obstacle clearance.

        Slightly optimistic in tight turns compared with the circumscribed radius.
        """
        return 0.5 * float(min(self.length, self.width))


@dataclass(frozen=True)
class MeterSpec:
    """The simulated electrical draw applied by ``mrexp_gz``'s EnergyMeter.

    ``P = base_power + (sum|tau*omega| + rolling_coef*m*g*|v|) / efficiency``.
    Used only for the measurement, never by the planner.
    """

    base_power: float = 0.0       # W   electronics, sensors, idle drivers
    efficiency: float = 1.0       # motor + gearbox, mechanical / electrical
    rolling_coef: float = 0.0     # C_rr, dimensionless

    def validate(self, name: str) -> None:
        if self.base_power < 0 or self.rolling_coef < 0:
            raise ValueError(f"{name}: meter.base_power and meter.rolling_coef must be >= 0")
        if not 0.0 < self.efficiency <= 1.0:
            raise ValueError(f"{name}: meter.efficiency must be in (0, 1], got {self.efficiency}")


@dataclass(frozen=True)
class RobotSpec:
    """One platform. The optimization sees only ``speed``, ``sensor_range``,
    ``energy_*`` and ``terrain``; the rest is for the simulators.
    """

    name: str
    platform: str = ""
    speed: float = 0.5                 # s_r   [m/s]  Nav2's velocity ceiling
    #: Speed the model plans with; ``None`` falls back to :attr:`speed`.
    #: Kept apart because ``speed`` is also Nav2's max velocity.
    model_speed_mps: float | None = None
    sensor_range: float = 8.0          # rho_r [m]
    energy_capacity: float = 100.0     # E_r   [Wh]
    energy_per_m: float = 0.05         # e_r   [Wh/m]
    idle_power: float = 5.0            # p_idle_r [W]
    reserve_fraction: float = 0.1      # sigma_r / E_r
    #: True once e_r / p_idle are fitted, not placeholders.
    energy_calibrated: bool = False
    #: None: no EnergyMeter for this platform (tier 1 never needs one).
    meter: MeterSpec | None = None
    terrain: frozenset[str] = frozenset({FLAT})
    body: BodySpec = field(default_factory=BodySpec)
    sensor: SensorSpec = field(default_factory=SensorSpec)
    source: Path | None = None

    @property
    def reserve(self) -> float:
        """sigma_r in Wh: the reserve needed to always reach base."""
        return self.reserve_fraction * self.energy_capacity

    @property
    def usable_energy(self) -> float:
        """``E_r - sigma_r``: the budget a committed route may consume."""
        return self.energy_capacity - self.reserve

    @property
    def min_usable_range(self) -> float:
        """The closest a lidar return may be trusted: circumscribed radius + 10 %.

        Filters out a mast-mounted 3D lidar's returns from the robot's own body,
        which would otherwise mark the start cell as an obstacle.
        """
        return max(self.sensor.range_min, 1.1 * self.body.radius)

    def can_enter(self, tag: str) -> bool:
        """``a_rh`` at cell granularity."""
        return tag in self.terrain

    @property
    def model_speed(self) -> float:
        """``s_r`` as the optimization sees it (see :attr:`model_speed_mps`)."""
        return self.speed if self.model_speed_mps is None else self.model_speed_mps

    @property
    def travel_energy_per_m(self) -> float:
        """Wh per metre of travel: ``e_r + p_idle_r / (3600 · s_r)``, idle draw included."""
        return self.energy_per_m + self.idle_power / (3600.0 * self.model_speed)

    def energy_for(self, distance_m: float, duration_s: float) -> float:
        """``e_r * d + p_idle_r * t`` in Wh. ``idle_power`` is W, hence /3600."""
        return self.energy_per_m * distance_m + self.idle_power * duration_s / 3600.0

    def sweep_time(self, unknown_cells: int, resolution: float, k: float = 1.0) -> float:
        """``tau_rh = u_h * k / (rho_r * s_r)``, with ``u_h`` in cells, converted to m²."""
        area = unknown_cells * resolution * resolution
        return k * area / (self.sensor_range * self.model_speed)

    def validate(self) -> None:
        for name, value in (
            ("speed", self.speed),
            ("model_speed", self.model_speed),
            ("sensor_range", self.sensor_range),
            ("energy_capacity", self.energy_capacity),
        ):
            if value <= 0:
                raise ValueError(f"{self.name}: {name} must be > 0, got {value}")
        if self.energy_per_m < 0 or self.idle_power < 0:
            raise ValueError(f"{self.name}: energy coefficients must be >= 0")
        if self.meter is not None:
            self.meter.validate(self.name)
        if not 0.0 <= self.reserve_fraction < 1.0:
            raise ValueError(
                f"{self.name}: reserve_fraction must be in [0, 1), got {self.reserve_fraction}"
            )
        if not self.terrain:
            raise ValueError(f"{self.name}: terrain mask is empty -- the robot can go nowhere")
        for tag in self.terrain:
            terrain_code(tag)
        # rho_r must fit inside what the sensor can physically reach. Containment,
        # not equality: the vendor sensor may reach much further than the range the
        # planner is allowed to count on.
        if self.sensor_range > self.sensor.range_max + 1e-9:
            raise ValueError(
                f"{self.name}: sensor_range ({self.sensor_range}) exceeds "
                f"sensor.range_max ({self.sensor.range_max}). A model "
                "that believes the lidar reaches 20 m while the sensor stops at 8 m yields "
                "plans that look fine and never finish their subareas."
            )
        if self.sensor_range <= self.sensor.range_min:
            raise ValueError(
                f"{self.name}: sensor_range ({self.sensor_range}) is inside the sensor's "
                f"blind zone (range_min {self.sensor.range_min}). The planner would be "
                "counting on returns the sensor never produces."
            )
        if self.sensor.horizontal_samples < 8:
            raise ValueError(f"{self.name}: sensor.horizontal_samples is implausibly low")

    @classmethod
    def from_dict(cls, raw: dict[str, Any], source: Path | None = None) -> "RobotSpec":
        body_raw = dict(raw.get("body") or {})
        if "color" in body_raw:
            body_raw["color"] = tuple(float(c) for c in body_raw["color"])
        spec = cls(
            name=str(raw["name"]),
            platform=str(raw.get("platform", "")),
            speed=float(raw.get("speed", 0.5)),
            model_speed_mps=(
                float(raw["model_speed"]) if raw.get("model_speed") is not None else None
            ),
            sensor_range=float(raw.get("sensor_range", 8.0)),
            energy_capacity=float(raw.get("energy_capacity", 100.0)),
            energy_per_m=float(raw.get("energy_per_m", 0.05)),
            idle_power=float(raw.get("idle_power", 5.0)),
            reserve_fraction=float(raw.get("reserve_fraction", 0.1)),
            energy_calibrated=bool(raw.get("energy_calibrated", False)),
            meter=MeterSpec(**{k: float(v) for k, v in raw["meter"].items()})
            if raw.get("meter")
            else None,
            # An explicitly empty terrain list is a misconfiguration; let validate()
            # see it.
            terrain=frozenset(
                str(t) for t in (raw["terrain"] if "terrain" in raw else [FLAT])
            ),
            body=BodySpec(**body_raw),
            sensor=SensorSpec(**(raw.get("sensor") or {})),
            source=source,
        )
        spec.validate()
        return spec

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RobotSpec":
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {}, source=path)

    @classmethod
    def load(cls, name: str) -> "RobotSpec":
        from mrexp_core import paths

        candidate = Path(name)
        if candidate.suffix in (".yaml", ".yml") and candidate.exists():
            return cls.from_yaml(candidate)
        return cls.from_yaml(paths.fleet_dir() / f"{Path(name).stem}.yaml")


@dataclass(frozen=True)
class FleetMember:
    """A robot instance: an id, its spec and which copy it is. The id is the ROS
    namespace in tier 2 and the dict key in tier 1.
    """

    id: str
    spec: RobotSpec
    index: int = 0  # n-th instance of this spec, for spawn offsets


@dataclass(frozen=True)
class Fleet:
    """A composition from ``configs/fleet/compositions/*.yaml``."""

    name: str
    members: tuple[FleetMember, ...]
    #: ``False`` for compositions that are only used offline (tier 1).
    simulated: bool = True

    def __iter__(self) -> Iterator[FleetMember]:
        return iter(self.members)

    def __len__(self) -> int:
        return len(self.members)

    def __getitem__(self, robot_id: str) -> FleetMember:
        for m in self.members:
            if m.id == robot_id:
                return m
        raise KeyError(robot_id)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(m.id for m in self.members)

    def spec(self, robot_id: str) -> RobotSpec:
        return self[robot_id].spec

    @property
    def total_rays_per_second(self) -> float:
        """Rays per second the whole fleet asks of the iGPU."""
        return sum(m.spec.sensor.rays_per_second for m in self.members)

    def with_capacities(self, capacities: dict[str, float]) -> "Fleet":
        """This fleet with ``energy_capacity`` overridden per robot id.

        Every node applies the same override, so they all agree on the battery.
        ``σ_r`` follows as ``reserve_fraction × capacity``. Unknown ids are an error.
        """
        unknown = set(capacities) - set(self.ids)
        if unknown:
            raise KeyError(f"battery_wh: not in fleet {self.name!r}: {sorted(unknown)}")
        members = []
        for m in self.members:
            if m.id in capacities:
                value = float(capacities[m.id])
                if not value > 0:
                    raise ValueError(f"battery_wh: {m.id} must be > 0, got {value}")
                m = replace(m, spec=replace(m.spec, energy_capacity=value))
            members.append(m)
        return replace(self, members=tuple(members))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Fleet":
        seen: dict[str, int] = {}
        members: list[FleetMember] = []
        for entry in raw.get("robots") or ():
            spec_name = str(entry.get("spec", entry["id"]))
            spec = RobotSpec.load(spec_name)
            index = seen.get(spec_name, 0)
            seen[spec_name] = index + 1
            members.append(FleetMember(id=str(entry["id"]), spec=spec, index=index))
        if not members:
            raise ValueError(f"fleet {raw.get('name')!r} has no robots")
        ids = [m.id for m in members]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate robot ids in fleet {raw.get('name')!r}: {ids}")
        return cls(
            name=str(raw.get("name", "fleet")),
            members=tuple(members),
            simulated=bool(raw.get("simulated", True)),
        )

    @classmethod
    def load(cls, name: str = "hetero") -> "Fleet":
        """Load a composition by name from ``configs/fleet/compositions``."""
        from mrexp_core import paths

        candidate = Path(name)
        if candidate.suffix in (".yaml", ".yml") and candidate.exists():
            path = candidate
        else:
            path = paths.fleet_dir() / "compositions" / f"{Path(name).stem}.yaml"
        with path.open("r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    @classmethod
    def of(cls, specs: Sequence[RobotSpec], name: str = "adhoc") -> "Fleet":
        """Build a fleet directly from specs -- for tests and quick sweeps."""
        seen: dict[str, int] = {}
        members = []
        for spec in specs:
            index = seen.get(spec.name, 0)
            seen[spec.name] = index + 1
            rid = spec.name if index == 0 else f"{spec.name}{index}"
            members.append(FleetMember(id=rid, spec=spec, index=index))
        return cls(name=name, members=tuple(members))

    @classmethod
    def available(cls) -> list[str]:
        """Every composition, simulated or not. Tier 1 wants all of them."""
        from mrexp_core import paths

        return sorted(p.stem for p in (paths.fleet_dir() / "compositions").glob("*.yaml"))

    @classmethod
    def simulated_names(cls) -> list[str]:
        """The compositions Gazebo is expected to bring up (not ``simulated: false``)."""
        return [n for n in cls.available() if cls.load(n).simulated]


def parse_capacities(text: str) -> dict[str, float]:
    """``"husky=2.6,turtlebot=0.21"`` -> ``{"husky": 2.6, "turtlebot": 0.21}``.
    Empty means no override.
    """
    out: dict[str, float] = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        rid, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"battery_wh: expected id=Wh, got {part!r}")
        out[rid.strip()] = float(value)
    return out
