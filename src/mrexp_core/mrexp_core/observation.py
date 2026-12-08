"""What the planner observes about the fleet, as plain data with no rclpy."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Mapping, Sequence


Waypoint = tuple[float, float]
Pose = tuple[float, float, float]


class RobotMode(str, Enum):
    """The route executor's state machine. ``DEPLETED`` should be unreachable."""

    IDLE = "idle"
    ROUTE_ACTIVE = "route_active"
    RETURNING = "returning"
    CHARGING = "charging"
    BLOCKED = "blocked"
    DEPLETED = "depleted"


@dataclass(frozen=True)
class RobotObs:
    """What the planner knows about one robot. ``energy_remaining`` is remaining
    charge, never capacity.
    """

    id: str
    spec_name: str
    pose: Pose
    energy_remaining: float          # Wh
    energy_used: float = 0.0         # Wh since reset
    distance: float = 0.0            # m since reset
    mode: RobotMode = RobotMode.IDLE
    waypoints_remaining: int = 0
    current_goal: Waypoint | None = None
    recharge_trips: int = 0
    idle_time: float = 0.0           # s spent not moving (charging excluded)

    @property
    def is_available(self) -> bool:
        return self.mode in (RobotMode.IDLE, RobotMode.ROUTE_ACTIVE)


@dataclass(frozen=True)
class SimState:
    """One snapshot of the fleet, as of one planning step."""

    time: float                       # s of simulated time since reset
    robots: Mapping[str, RobotObs]
    coverage: float                   # fraction of observable free area known
    known_cells: int
    newly_known: int = 0              # cells learned during the last step
    events: tuple[str, ...] = ()  # replan triggers raised this step

    def robot(self, robot_id: str) -> RobotObs:
        return self.robots[robot_id]

    @property
    def total_energy_used(self) -> float:
        """``E_total`` as measured so far."""
        return sum(r.energy_used for r in self.robots.values())

    @property
    def total_distance(self) -> float:
        return sum(r.distance for r in self.robots.values())

    @property
    def all_idle(self) -> bool:
        return all(
            r.mode in (RobotMode.IDLE, RobotMode.DEPLETED, RobotMode.BLOCKED)
            for r in self.robots.values()
        )

    def with_events(self, events: Sequence[str]) -> "SimState":
        return replace(self, events=tuple(events))
