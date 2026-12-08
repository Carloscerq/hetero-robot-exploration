from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from mrexp_core.observation import Pose, RobotMode, Waypoint

__all__ = [
    "Trigger",
    "CommandKind",
    "PlannedLeg",
    "Command",
    "Step",
    "RouteExecution",
    "redirect_home",
]


class Trigger(str, Enum):
    """What happened. Everything except :attr:`TICK` is a Nav2 goal outcome."""

    PLAN = "plan"
    LEG_SUCCEEDED = "leg_succeeded"
    LEG_ABORTED = "leg_aborted"
    LEG_REJECTED = "leg_rejected"
    LEG_CANCELED = "leg_canceled"
    LEG_TIMEOUT = "leg_timeout"
    LEG_STALLED = "leg_stalled"
    """Raised by the executor when the robot stays within ``stall_radius_m``
    for ``stall_window_s`` on a subarea leg.
    """
    TICK = "tick"


class CommandKind(str, Enum):
    NONE = "none"
    NAVIGATE = "navigate"
    CANCEL = "cancel"
    CHARGE = "charge"


#: Outcomes that mean the leg failed and may be worth retrying.
_FAILURES = (
    Trigger.LEG_ABORTED,
    Trigger.LEG_REJECTED,
    Trigger.LEG_TIMEOUT,
    Trigger.LEG_STALLED,
)


@dataclass(frozen=True)
class PlannedLeg:
    """One leg of a committed route: poses and id, no cells or mask."""

    poses: tuple[Pose, ...]
    subarea_id: int | None
    """``None`` on the homeward leg."""

    distance: float = 0.0

    @property
    def is_homeward(self) -> bool:
        return self.subarea_id is None


@dataclass(frozen=True)
class Command:
    """What the node should do about this :class:`Step`."""

    kind: CommandKind = CommandKind.NONE
    poses: tuple[Pose, ...] = ()
    subarea_id: int | None = None
    leg_index: int = -1

    @property
    def is_navigate(self) -> bool:
        return self.kind is CommandKind.NAVIGATE


@dataclass(frozen=True)
class Step:
    """The machine's whole output: the new mode, one command, the events raised."""

    mode: RobotMode
    command: Command = field(default_factory=Command)
    events: tuple[str, ...] = ()
    note: str = ""
    """For the log. Never parsed."""


def _dist(a: Pose | Waypoint, b: Pose | Waypoint) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def redirect_home(legs: Sequence[PlannedLeg], dock: Pose) -> tuple[PlannedLeg, ...]:
    """End every homeward leg at this robot's own ``dock`` instead of the shared base."""
    out = []
    for leg in legs:
        if leg.is_homeward and leg.poses:
            leg = PlannedLeg(
                poses=tuple(leg.poses[:-1]) + (tuple(dock),),
                subarea_id=None,
                distance=leg.distance,
            )
        out.append(leg)
    return tuple(out)


class RouteExecution:
    """One robot's execution state. Not thread-safe; one per executor node."""

    def __init__(
        self,
        robot_id: str,
        *,
        capacity_wh: float,
        reserve_wh: float,
        energy_per_m: float,
        charge_time_s: float = 30.0,
        charge_policy: str = "on_reserve",
        dock_radius_m: float = 1.0,
        homeward_detour_factor: float = 1.3,
        leg_retries: int = 1,
        skip_blocked_legs: bool = False,
        stall_window_s: float = 0.0,
        stall_radius_m: float = 0.5,
    ) -> None:
        if charge_policy not in ("on_reserve", "always", "never"):
            raise ValueError(f"charge_policy: {charge_policy!r}")

        self.robot_id = robot_id
        self.capacity_wh = float(capacity_wh)
        self.reserve_wh = float(reserve_wh)
        self.energy_per_m = float(energy_per_m)
        self.charge_time_s = float(charge_time_s)
        self.charge_policy = charge_policy
        self.dock_radius_m = float(dock_radius_m)
        self.homeward_detour_factor = float(homeward_detour_factor)
        self.leg_retries = int(leg_retries)
        self.skip_blocked_legs = bool(skip_blocked_legs)
        self.stall_window_s = float(stall_window_s)
        """No-progress watchdog on subarea legs; ``<= 0`` disables it."""
        self.stall_radius_m = float(stall_radius_m)
        self.legs_stalled: int = 0

        self.mode: RobotMode = RobotMode.IDLE
        self.plan_id: int = 0
        self.legs: tuple[PlannedLeg, ...] = ()
        self.leg_index: int = -1
        self.recharge_trips: int = 0
        self.idle_time: float = 0.0
        self.needs_charge: bool = False
        self.waypoints_remaining: int = 0
        self.subareas_done: list[int] = []
        self.finished: set[int] = set()
        """Every subarea this robot has completed, across plans."""
        self.legs_kept: int = 0
        self.nav_aborts: int = 0

        self._attempts: int = 0
        self._progress: tuple[Waypoint, float] | None = None
        """``(anchor position, time)`` of the last >= ``stall_radius_m`` move on the
        leg in flight. Reset by a new goal, not by a plan that keeps the leg.
        """
        self._charging_since: float | None = None
        self._route_finished_nominally: bool = False
        self._last_tick: float | None = None
        self._last_pose: Pose | None = None
        self._base: Pose | None = None

    @property
    def current_leg(self) -> PlannedLeg | None:
        if 0 <= self.leg_index < len(self.legs):
            return self.legs[self.leg_index]
        return None

    @property
    def current_subarea_id(self) -> int:
        leg = self.current_leg
        return -1 if leg is None or leg.subarea_id is None else leg.subarea_id

    @property
    def stops_remaining(self) -> int:
        """Subarea legs not yet completed, the one in flight included."""
        if self.mode in (RobotMode.IDLE, RobotMode.CHARGING, RobotMode.DEPLETED):
            return 0
        start = max(self.leg_index, 0)
        return sum(1 for leg in self.legs[start:] if not leg.is_homeward)

    @property
    def is_available(self) -> bool:
        """Matches ``RobotObs.is_available``, deliberately."""
        return self.mode in (RobotMode.IDLE, RobotMode.ROUTE_ACTIVE)

    @property
    def is_terminal(self) -> bool:
        return self.mode is RobotMode.DEPLETED

    def on_charger(self, pose: Pose, base: Pose) -> bool:
        """Idle or charging within the dock radius of base: no idle drain, no trip
        counted.
        """
        return (
            self.mode in (RobotMode.IDLE, RobotMode.CHARGING)
            and _dist(pose, base) <= self.dock_radius_m
        )

    def homeward_energy(self, pose: Pose, base: Pose) -> float:
        """Wh needed to get from ``pose`` to ``base``, with the detour allowance."""
        return self.energy_per_m * _dist(pose, base) * self.homeward_detour_factor

    def accept_plan(
        self, legs: Sequence[PlannedLeg], plan_id: int, *, now: float
    ) -> Step:
        """A new ``RoutePlan`` arrived. Starts the first leg.

        Accepted from ``IDLE``, ``BLOCKED`` and ``ROUTE_ACTIVE`` (cancels the leg in
        flight). Refused in ``CHARGING`` and ``DEPLETED``.
        """
        if self.mode in (RobotMode.CHARGING, RobotMode.DEPLETED):
            return self._stay(f"plan {plan_id} refused in {self.mode.value}")

        preempting = self.mode is RobotMode.ROUTE_ACTIVE and self.current_leg is not None
        in_flight = self.current_subarea_id if preempting else -1
        # Already driving home: don't cancel and resend the same goal.
        homing = (
            self.mode is RobotMode.RETURNING
            and self.current_leg is not None
            and self.current_leg.is_homeward
        )
        # Never drive a subarea again that finished while the plan was being solved.
        legs = [
            leg for leg in legs
            if leg.is_homeward or leg.subarea_id not in self.finished
        ]
        self.plan_id = int(plan_id)
        self.legs = tuple(legs)
        self.leg_index = -1
        # The retry count belongs to the goal in flight; keep it when the goal is kept.
        kept_attempts = self._attempts
        self._attempts = 0
        self.subareas_done = []
        self._route_finished_nominally = False

        if not any(not leg.is_homeward for leg in self.legs):
            # Empty route: drive home unless already within the dock radius of base.
            # The leg length is the fallback before the first tick.
            home = next((leg for leg in self.legs if leg.is_homeward), None)
            if self._last_pose is not None and self._base is not None:
                at_home = _dist(self._last_pose, self._base) <= self.dock_radius_m
            else:
                at_home = home is not None and home.distance <= self.dock_radius_m
            if home is None or not home.poses or at_home:
                self.mode = RobotMode.IDLE
                self.legs = ()
                return self._stay(f"plan {plan_id}: no subareas assigned")
            if homing:
                self.legs = (home,)
                self.leg_index = 0
                self._attempts = kept_attempts
                self.mode = RobotMode.RETURNING
                return self._stay(f"plan {plan_id}: no subareas assigned, kept the leg home")
            self.legs = (home,)
            self._route_finished_nominally = False
            step = self._advance(now=now)
            return Step(
                mode=step.mode,
                command=step.command,
                events=step.events,
                note=f"plan {plan_id}: no subareas assigned, returning to base",
            )

        if preempting and self.legs[0].subarea_id == in_flight:
            # The new plan's first stop is where the robot is already going: keep the
            # goal
            # in flight and replace the rest of the route behind it.
            self.mode = RobotMode.ROUTE_ACTIVE
            self.leg_index = 0
            self._attempts = kept_attempts  # and _progress is left running
            self.legs_kept += 1
            return Step(
                mode=self.mode,
                events=(f"leg_kept:{self.robot_id}",),
                note=f"plan {plan_id} kept the leg in flight to {in_flight}",
            )

        if preempting:
            # Cancel, then send the new goal.
            self.mode = RobotMode.ROUTE_ACTIVE
            step = self._advance(now=now)
            return Step(
                mode=step.mode,
                command=step.command,
                events=step.events,
                note=f"plan {plan_id} preempted the leg in flight",
            )

        self.mode = RobotMode.ROUTE_ACTIVE
        return self._advance(now=now)

    def on_leg_result(
        self, trigger: Trigger, *, now: float, detail: str = ""
    ) -> Step:
        """A Nav2 goal finished, one way or another.

        Only the result drives transitions; feedback only updates
        :attr:`waypoints_remaining`, since it can drop poses that were never reached.
        """
        if self.is_terminal:
            return self._stay("already depleted")
        if self.mode not in (RobotMode.ROUTE_ACTIVE, RobotMode.RETURNING):
            return self._stay(f"leg result {trigger.value} ignored in {self.mode.value}")

        leg = self.current_leg
        if leg is None:
            return self._stay(f"leg result {trigger.value} with no leg in flight")

        if trigger is Trigger.LEG_SUCCEEDED:
            return self._on_success(leg, now=now)

        if trigger is Trigger.LEG_CANCELED:
            # Cancelled by the executor (reserve hit or new plan); next move already
            # chosen.
            return self._stay("leg canceled")

        if trigger in _FAILURES:
            return self._on_failure(trigger, now=now, detail=detail)

        return self._stay(f"unhandled trigger {trigger.value}")

    def tick(
        self, *, now: float, pose: Pose, remaining_wh: float, base: Pose
    ) -> Step:
        """Time passed. Runs the energy guard and the clocks; cheap and idempotent."""
        dt = 0.0 if self._last_tick is None else max(0.0, now - self._last_tick)
        self._last_tick = now
        self._last_pose, self._base = pose, base

        if remaining_wh <= 0.0 and not self.is_terminal:
            return self._deplete()
        if self.is_terminal:
            return self._stay("depleted")

        if self.mode is RobotMode.IDLE:
            self.idle_time += dt
            return self._stay("")

        if self.mode is RobotMode.CHARGING:
            return self._tick_charging(now=now, remaining_wh=remaining_wh)

        if self.mode is RobotMode.RETURNING:
            # Also dock by proximity, in case Nav2's goal checker never reports
            # SUCCEEDED.
            if _dist(pose, base) <= self.dock_radius_m:
                return self._dock(now=now, remaining_wh=remaining_wh)
            return self._stay("")

        if self.mode is RobotMode.ROUTE_ACTIVE:
            margin = remaining_wh - self.reserve_wh
            if margin < self.homeward_energy(pose, base):
                return self._turn_for_home(
                    now=now,
                    base=base,
                    reason=(
                        f"margin {margin:.2f} Wh below homeward "
                        f"{self.homeward_energy(pose, base):.2f} Wh"
                    ),
                )
            return self._watch_progress(pose=pose, now=now)

        return self._stay("")

    def on_feedback(self, poses_remaining: int) -> None:
        """Telemetry only. See :meth:`on_leg_result`."""
        self.waypoints_remaining = max(0, int(poses_remaining))

    def _stay(self, note: str) -> Step:
        return Step(mode=self.mode, note=note)

    def _watch_progress(self, *, pose: Pose, now: float) -> Step:
        """No-progress watchdog (ROUTE_ACTIVE only).

        A stall is handled like a Nav2 abort: retried ``leg_retries`` times, then
        ``route_blocked``.
        """
        if self.stall_window_s <= 0.0 or self.current_leg is None:
            return self._stay("")
        here = (pose[0], pose[1])
        if self._progress is None or _dist(here, self._progress[0]) > self.stall_radius_m:
            self._progress = (here, now)
            return self._stay("")
        if now - self._progress[1] <= self.stall_window_s:
            return self._stay("")
        self.legs_stalled += 1
        step = self._on_failure(
            Trigger.LEG_STALLED,
            now=now,
            detail=(
                f"moved < {self.stall_radius_m:.2f} m in "
                f"{now - self._progress[1]:.0f} s"
            ),
        )
        if step.command.kind is CommandKind.NONE:
            step = Step(
                mode=step.mode,
                command=Command(kind=CommandKind.CANCEL),
                events=step.events,
                note=step.note,
            )
        return step

    def _advance(self, *, now: float) -> Step:
        """Issue the next leg, skipping any that are already satisfied."""
        self.leg_index += 1
        self._attempts = 0
        self._progress = None
        leg = self.current_leg

        if leg is None:
            # Ran off the end without a homeward leg: treat as docked-by-plan.
            self._route_finished_nominally = True
            self.mode = RobotMode.RETURNING
            return self._stay("route had no homeward leg")

        if leg.is_homeward:
            self.mode = RobotMode.RETURNING
        else:
            self.mode = RobotMode.ROUTE_ACTIVE

        self.waypoints_remaining = len(leg.poses)
        return Step(
            mode=self.mode,
            command=Command(
                kind=CommandKind.NAVIGATE,
                poses=leg.poses,
                subarea_id=leg.subarea_id,
                leg_index=self.leg_index,
            ),
            note=f"leg {self.leg_index} ({'home' if leg.is_homeward else leg.subarea_id})",
        )

    def _on_success(self, leg: PlannedLeg, *, now: float) -> Step:
        if leg.is_homeward:
            self._route_finished_nominally = True
            return self._dock(now=now, remaining_wh=None)

        self.subareas_done.append(leg.subarea_id)  # type: ignore[arg-type]
        self.finished.add(leg.subarea_id)  # type: ignore[arg-type]
        events = (f"subarea_done:{leg.subarea_id}",)

        remaining = [l for l in self.legs[self.leg_index + 1 :] if not l.is_homeward]
        step = self._advance(now=now)
        if not remaining:
            events = events + (f"route_complete:{self.robot_id}",)
        return Step(
            mode=step.mode, command=step.command, events=events, note=step.note
        )

    def _on_failure(self, trigger: Trigger, *, now: float, detail: str) -> Step:
        self.nav_aborts += 1
        self._attempts += 1
        leg = self.current_leg
        assert leg is not None

        if self._attempts <= self.leg_retries:
            self.waypoints_remaining = len(leg.poses)
            self._progress = None  # a fresh goal gets a full window
            return Step(
                mode=self.mode,
                command=Command(
                    kind=CommandKind.NAVIGATE,
                    poses=leg.poses,
                    subarea_id=leg.subarea_id,
                    leg_index=self.leg_index,
                ),
                note=(
                    f"{trigger.value} on leg {self.leg_index}, retry "
                    f"{self._attempts}/{self.leg_retries}: {detail}"
                ),
            )

        events = (f"route_blocked:{self.robot_id}",)

        if self.mode is RobotMode.RETURNING:
            # Can't reach base: the sigma_r reserve failed in the world. Stop loudly.
            self.mode = RobotMode.BLOCKED
            return Step(
                mode=self.mode,
                events=events,
                note=f"cannot reach base: {trigger.value} after retries: {detail}",
            )

        if self.skip_blocked_legs:
            step = self._advance(now=now)
            return Step(
                mode=step.mode,
                command=step.command,
                events=events,
                note=f"skipped leg {self.leg_index - 1}: {detail}",
            )

        self.mode = RobotMode.BLOCKED
        return Step(
            mode=self.mode,
            events=events,
            note=f"{trigger.value} on leg {self.leg_index} after retries: {detail}",
        )

    def _turn_for_home(self, *, now: float, base: Pose, reason: str) -> Step:
        """Abandon the route and drive to base.

        The distance driven here is not a planner prediction, so it is flagged
        rather than compared against the plan.
        """
        self.needs_charge = True
        self.mode = RobotMode.RETURNING
        # Point leg_index at the homeward leg so stops_remaining ignores abandoned
        # subareas.
        self.leg_index = max(len(self.legs) - 1, 0)
        self._attempts = 0
        self.waypoints_remaining = 1
        return Step(
            mode=self.mode,
            command=Command(
                kind=CommandKind.NAVIGATE,
                poses=(base,),
                subarea_id=None,
                leg_index=self.leg_index,
            ),
            events=(f"reserve_hit:{self.robot_id}",),
            note=f"turning for home: {reason}",
        )

    def _wants_charge(self, remaining_wh: float | None) -> bool:
        if self.charge_policy == "never":
            return False
        if self.charge_policy == "always":
            return True
        if self.needs_charge:
            return True
        return remaining_wh is not None and remaining_wh < self.reserve_wh

    def _dock(self, *, now: float, remaining_wh: float | None) -> Step:
        events = [f"docked:{self.robot_id}"]
        if self._route_finished_nominally:
            # Raise route_complete only if the last leg was the homeward one.
            if not self.subareas_done:
                events.append(f"route_complete:{self.robot_id}")

        if self._wants_charge(remaining_wh):
            self.mode = RobotMode.CHARGING
            self._charging_since = now
            self.waypoints_remaining = 0
            return Step(
                mode=self.mode,
                command=Command(kind=CommandKind.CHARGE),
                events=tuple(events),
                note="docked, charging",
            )

        self.mode = RobotMode.IDLE
        self.needs_charge = False
        self.leg_index = -1
        self.legs = ()
        self.waypoints_remaining = 0
        return Step(mode=self.mode, events=tuple(events), note="docked, idle")

    def _tick_charging(self, *, now: float, remaining_wh: float) -> Step:
        full = remaining_wh >= 0.99 * self.capacity_wh
        elapsed = now - (self._charging_since or now)
        if not (full or elapsed >= self.charge_time_s):
            return self._stay("")

        self.mode = RobotMode.IDLE
        self.needs_charge = False
        self.recharge_trips += 1
        self._charging_since = None
        self.leg_index = -1
        self.legs = ()
        return Step(
            mode=self.mode,
            events=(f"charged:{self.robot_id}",),
            note="full" if full else f"charge_time_s {self.charge_time_s} elapsed",
        )

    def _deplete(self) -> Step:
        self.mode = RobotMode.DEPLETED
        self.waypoints_remaining = 0
        return Step(
            mode=self.mode,
            command=Command(kind=CommandKind.CANCEL),
            events=(f"depleted:{self.robot_id}",),
            note="energy reached zero: the sigma_r reserve did not hold",
        )
