"""The executor state machine and its safety invariant.

Transitions are tested row by row; the safety property (never keep driving a
route the remaining charge can't finish, never strand a robot) is tested over
random states. The forced-drain path is asserted as an exact event sequence.
"""

from __future__ import annotations

import math
import random

import pytest

from mrexp_core.execution import (
    Command,
    CommandKind,
    PlannedLeg,
    RouteExecution,
    Step,
    Trigger,
)
from mrexp_core.fleet import Fleet
from mrexp_core.observation import RobotMode

SEEDS = (0, 1, 2, 3, 7, 11)

BASE = (0.0, 0.0, 0.0)


def _legs(*subarea_ids: int, homeward: bool = True) -> list[PlannedLeg]:
    """One two-pose leg per subarea, plus the homeward leg."""
    out = [
        PlannedLeg(
            poses=((float(n), 0.0, 0.0), (float(n) + 1.0, 0.0, 0.0)),
            subarea_id=sid,
            distance=1.0,
        )
        for n, sid in enumerate(subarea_ids)
    ]
    if homeward:
        out.append(PlannedLeg(poses=(BASE,), subarea_id=None, distance=1.0))
    return out


def _exe(**kw) -> RouteExecution:
    """A husky-shaped executor, from the real fleet spec."""
    spec = Fleet.load("hetero").spec("husky")
    params = dict(
        capacity_wh=spec.energy_capacity,
        reserve_wh=spec.reserve,
        energy_per_m=spec.energy_per_m,
        charge_time_s=30.0,
    )
    params.update(kw)
    return RouteExecution("husky", **params)


def _full(exe: RouteExecution) -> float:
    return exe.capacity_wh


def test_available_is_idle_and_is_not_a_mode():
    """"available" is a predicate over modes, never a mode."""
    assert not hasattr(RobotMode, "AVAILABLE")
    exe = _exe()
    assert exe.mode is RobotMode.IDLE
    assert exe.is_available
    exe.accept_plan(_legs(1), plan_id=1, now=0.0)
    # Mid-route is still available.
    assert exe.mode is RobotMode.ROUTE_ACTIVE and exe.is_available


def test_a_route_runs_its_legs_then_returns_and_idles():
    exe = _exe(charge_policy="on_reserve")

    step = exe.accept_plan(_legs(3, 7), plan_id=1, now=0.0)
    assert step.mode is RobotMode.ROUTE_ACTIVE
    assert step.command.kind is CommandKind.NAVIGATE
    assert step.command.subarea_id == 3
    assert exe.stops_remaining == 2

    step = exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=1.0)
    assert step.events == ("subarea_done:3",)
    assert step.command.subarea_id == 7
    assert exe.mode is RobotMode.ROUTE_ACTIVE

    step = exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=2.0)
    assert step.events == ("subarea_done:7", "route_complete:husky")
    assert step.mode is RobotMode.RETURNING
    assert step.command.kind is CommandKind.NAVIGATE
    assert exe.stops_remaining == 0

    step = exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=3.0)
    assert step.mode is RobotMode.IDLE          # a full battery wants no charge
    assert step.events == ("docked:husky",)
    assert exe.recharge_trips == 0
    assert exe.subareas_done == [3, 7]


def test_an_empty_route_is_not_an_error():
    """Everything postponed: z_h is the model's escape valve."""
    exe = _exe()
    step = exe.accept_plan(_legs(), plan_id=1, now=0.0)
    assert step.mode is RobotMode.IDLE
    assert step.command.kind is CommandKind.NONE
    assert exe.stops_remaining == 0


def test_an_empty_route_away_from_base_drives_home():
    """The last replan has no subareas left: a robot in the field must go home."""
    exe = _exe()
    exe.accept_plan(_legs(3), plan_id=1, now=0.0)
    far_home = [PlannedLeg(poses=((5.0, 0.0, 0.0), BASE), subarea_id=None, distance=6.0)]
    step = exe.accept_plan(far_home, plan_id=2, now=1.0)
    assert step.mode is RobotMode.RETURNING
    assert step.command.kind is CommandKind.NAVIGATE
    assert step.command.poses[-1] == BASE
    # and on arrival it docks and says the (empty) route is complete
    step = exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=5.0)
    assert step.mode is RobotMode.IDLE
    assert set(step.events) == {"docked:husky", "route_complete:husky"}


def test_an_empty_route_at_base_raises_nothing():
    """No docked -> replan -> empty -> docked cycle: a robot already home stays
    idle and silent."""
    exe = _exe(dock_radius_m=1.0)
    at_home = [PlannedLeg(poses=(BASE,), subarea_id=None, distance=0.2)]
    step = exe.accept_plan(at_home, plan_id=1, now=0.0)
    assert step.mode is RobotMode.IDLE
    assert step.command.kind is CommandKind.NONE and step.events == ()


def test_home_is_judged_by_the_robot_s_distance_not_the_leg_length():
    """The near-cycle from the first recorder run: a docked robot whose empty
    route carried a homeward leg *priced* longer than the dock radius drove
    home again. Its actual distance to base is what decides."""
    exe = _exe(dock_radius_m=1.0)
    exe.tick(now=0.0, pose=(0.4, 0.3, 0.0), remaining_wh=_full(exe), base=BASE)
    detour = [PlannedLeg(poses=((0.4, 0.3, 0.0), BASE), subarea_id=None, distance=1.2)]
    step = exe.accept_plan(detour, plan_id=7, now=1.0)
    assert step.mode is RobotMode.IDLE and step.events == ()

    exe.tick(now=2.0, pose=(4.0, 0.0, 0.0), remaining_wh=_full(exe), base=BASE)
    short = [PlannedLeg(poses=((4.0, 0.0, 0.0), BASE), subarea_id=None, distance=0.5)]
    assert exe.accept_plan(short, plan_id=8, now=3.0).mode is RobotMode.RETURNING


def test_a_forced_drain_drives_returning_charging_available():
    """A forced drain, as an exact mode and event sequence."""
    exe = _exe(charge_policy="on_reserve", charge_time_s=30.0)
    exe.accept_plan(_legs(3, 7), plan_id=1, now=0.0)

    modes = [exe.mode]
    events: list[str] = []

    # Driving along, plenty of margin.
    step = exe.tick(now=1.0, pose=(10.0, 0.0, 0.0), remaining_wh=_full(exe), base=BASE)
    assert step.mode is RobotMode.ROUTE_ACTIVE

    # The drain: ForceDrain changed only the remaining energy. No test-only
    # branch -- the margin rule fires on the very next tick. Half the trip
    # home above the reserve, so it holds whatever e_r the fleet YAML carries.
    drained = exe.reserve_wh + 0.5 * exe.homeward_energy((10.0, 0.0, 0.0), BASE)
    step = exe.tick(now=2.0, pose=(10.0, 0.0, 0.0), remaining_wh=drained, base=BASE)
    modes.append(step.mode)
    events += list(step.events)
    assert step.mode is RobotMode.RETURNING
    assert step.command.kind is CommandKind.NAVIGATE
    assert step.command.poses == (BASE,)

    # Arrives at base.
    step = exe.tick(now=20.0, pose=(0.2, 0.0, 0.0), remaining_wh=drained, base=BASE)
    modes.append(step.mode)
    events += list(step.events)
    assert step.mode is RobotMode.CHARGING

    # Charging, not yet done.
    step = exe.tick(now=30.0, pose=BASE, remaining_wh=drained + 10.0, base=BASE)
    assert step.mode is RobotMode.CHARGING

    # t_charge elapses.
    step = exe.tick(now=51.0, pose=BASE, remaining_wh=drained + 10.0, base=BASE)
    modes.append(step.mode)
    events += list(step.events)

    assert modes == [
        RobotMode.ROUTE_ACTIVE,
        RobotMode.RETURNING,
        RobotMode.CHARGING,
        RobotMode.IDLE,
    ]
    assert events == ["reserve_hit:husky", "docked:husky", "charged:husky"]
    assert exe.recharge_trips == 1
    assert exe.is_available


def test_charging_ends_early_when_the_battery_is_full():
    """``t_charge`` is a ceiling, not the only clock."""
    exe = _exe(charge_time_s=1000.0, charge_policy="always")
    exe.accept_plan(_legs(3), plan_id=1, now=0.0)
    exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=1.0)
    step = exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=2.0)
    assert step.mode is RobotMode.CHARGING

    step = exe.tick(now=3.0, pose=BASE, remaining_wh=_full(exe), base=BASE)
    assert step.mode is RobotMode.IDLE
    assert step.events == ("charged:husky",)
    assert "full" in step.note


@pytest.mark.parametrize("policy", ["on_reserve", "always", "never"])
@pytest.mark.parametrize("drained", [False, True])
def test_charge_policy_matrix(policy, drained):
    exe = _exe(charge_policy=policy)
    exe.accept_plan(_legs(3), plan_id=1, now=0.0)

    if drained:
        exe.tick(
            now=1.0,
            pose=(50.0, 0.0, 0.0),
            remaining_wh=exe.reserve_wh + 0.5,
            base=BASE,
        )
        step = exe.tick(now=2.0, pose=BASE, remaining_wh=exe.reserve_wh + 0.5, base=BASE)
    else:
        exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=1.0)
        step = exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=2.0)

    if policy == "always":
        expected = RobotMode.CHARGING
    elif policy == "never":
        expected = RobotMode.IDLE
    else:
        expected = RobotMode.CHARGING if drained else RobotMode.IDLE
    assert step.mode is expected


def test_a_leg_is_retried_then_blocks():
    exe = _exe(leg_retries=1)
    exe.accept_plan(_legs(3, 7), plan_id=1, now=0.0)

    step = exe.on_leg_result(Trigger.LEG_ABORTED, now=1.0, detail="costmap")
    assert step.mode is RobotMode.ROUTE_ACTIVE
    assert step.command.kind is CommandKind.NAVIGATE
    assert step.command.subarea_id == 3        # the same leg, retried
    assert "retry 1/1" in step.note

    step = exe.on_leg_result(Trigger.LEG_ABORTED, now=2.0, detail="costmap")
    assert step.mode is RobotMode.BLOCKED
    assert step.events == ("route_blocked:husky",)
    assert exe.nav_aborts == 2
    assert not exe.is_available


def test_zero_retries_blocks_immediately():
    exe = _exe(leg_retries=0)
    exe.accept_plan(_legs(3), plan_id=1, now=0.0)
    step = exe.on_leg_result(Trigger.LEG_REJECTED, now=1.0)
    assert step.mode is RobotMode.BLOCKED


def test_skip_blocked_legs_carries_on():
    """Default: let a replan fix it rather than parking the robot."""
    exe = _exe(leg_retries=0, skip_blocked_legs=True)
    exe.accept_plan(_legs(3, 7), plan_id=1, now=0.0)

    step = exe.on_leg_result(Trigger.LEG_ABORTED, now=1.0)
    assert step.mode is RobotMode.ROUTE_ACTIVE
    assert step.command.subarea_id == 7
    assert step.events == ("route_blocked:husky",)


def test_a_blocked_robot_is_rescued_by_a_new_plan():
    exe = _exe(leg_retries=0)
    exe.accept_plan(_legs(3), plan_id=1, now=0.0)
    exe.on_leg_result(Trigger.LEG_ABORTED, now=1.0)
    assert exe.mode is RobotMode.BLOCKED

    step = exe.accept_plan(_legs(9), plan_id=2, now=2.0)
    assert step.mode is RobotMode.ROUTE_ACTIVE
    assert step.command.subarea_id == 9
    assert exe.plan_id == 2


def test_failing_the_homeward_leg_blocks_loudly():
    """A robot that cannot reach base is sigma_r failing in the world."""
    exe = _exe(leg_retries=0)
    exe.accept_plan(_legs(3), plan_id=1, now=0.0)
    exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=1.0)
    assert exe.mode is RobotMode.RETURNING

    step = exe.on_leg_result(Trigger.LEG_TIMEOUT, now=2.0, detail="stuck")
    assert step.mode is RobotMode.BLOCKED
    assert "cannot reach base" in step.note


@pytest.mark.parametrize(
    "mode_setup",
    ["idle", "route_active", "returning", "charging", "blocked"],
)
def test_depletion_is_terminal_from_every_mode(mode_setup):
    exe = _exe(leg_retries=0, charge_policy="always")
    if mode_setup == "route_active":
        exe.accept_plan(_legs(3), plan_id=1, now=0.0)
    elif mode_setup == "returning":
        exe.accept_plan(_legs(3), plan_id=1, now=0.0)
        exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=1.0)
    elif mode_setup == "charging":
        exe.accept_plan(_legs(3), plan_id=1, now=0.0)
        exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=1.0)
        exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=2.0)
    elif mode_setup == "blocked":
        exe.accept_plan(_legs(3), plan_id=1, now=0.0)
        exe.on_leg_result(Trigger.LEG_ABORTED, now=1.0)

    step = exe.tick(now=10.0, pose=(1.0, 0.0, 0.0), remaining_wh=0.0, base=BASE)
    assert step.mode is RobotMode.DEPLETED
    assert step.events == ("depleted:husky",)
    assert step.command.kind is CommandKind.CANCEL
    assert exe.is_terminal

    # Terminal: nothing moves it.
    assert exe.accept_plan(_legs(9), plan_id=2, now=11.0).mode is RobotMode.DEPLETED
    assert exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=12.0).mode is RobotMode.DEPLETED


@pytest.mark.parametrize("seed", SEEDS)
def test_a_robot_is_never_left_unable_to_reach_base(seed):
    """The executor's half of the sigma_r invariant.

    Over random poses and drains, the machine must never still be driving the
    route when the margin above the reserve no longer covers the trip home.
    """
    rng = random.Random(seed)
    spec = Fleet.load("hetero").spec("husky")

    for _ in range(300):
        exe = _exe(charge_policy="on_reserve")
        exe.accept_plan(_legs(1, 2, 3), plan_id=1, now=0.0)

        now = 0.0
        remaining = rng.uniform(0.0, exe.capacity_wh)
        for _ in range(12):
            now += rng.uniform(0.5, 5.0)
            pose = (rng.uniform(-40.0, 40.0), rng.uniform(-40.0, 40.0), 0.0)
            remaining = max(0.0, remaining - rng.uniform(0.0, 20.0))
            exe.tick(now=now, pose=pose, remaining_wh=remaining, base=BASE)

            if exe.mode is RobotMode.ROUTE_ACTIVE:
                margin = remaining - exe.reserve_wh
                assert margin >= exe.homeward_energy(pose, BASE), (
                    "still driving the route with no energy to get home: "
                    f"margin {margin:.2f} Wh, homeward "
                    f"{exe.homeward_energy(pose, BASE):.2f} Wh"
                )
            if exe.is_terminal:
                assert remaining <= 0.0, "depleted while energy remained"
                break


@pytest.mark.parametrize("seed", SEEDS)
def test_the_margin_rule_uses_remaining_energy_not_capacity(seed):
    """A half-drained robot must behave differently."""
    rng = random.Random(seed)
    pose = (rng.uniform(5.0, 30.0), 0.0, 0.0)

    full = _exe()
    full.accept_plan(_legs(1), plan_id=1, now=0.0)
    full.tick(now=1.0, pose=pose, remaining_wh=full.capacity_wh, base=BASE)

    low = _exe()
    low.accept_plan(_legs(1), plan_id=1, now=0.0)
    low.tick(now=1.0, pose=pose, remaining_wh=low.reserve_wh, base=BASE)

    assert full.mode is RobotMode.ROUTE_ACTIVE
    assert low.mode is RobotMode.RETURNING


def test_a_new_plan_preempts_the_leg_in_flight():
    """A new plan while a route is active."""
    exe = _exe()
    exe.accept_plan(_legs(3, 7), plan_id=1, now=0.0)
    step = exe.accept_plan(_legs(11), plan_id=2, now=1.0)

    assert step.mode is RobotMode.ROUTE_ACTIVE
    assert step.command.subarea_id == 11
    assert "preempted" in step.note
    assert exe.plan_id == 2
    assert exe.subareas_done == []


def test_a_plan_repeating_the_target_keeps_the_goal_in_flight():
    """5.5's commit rule, executor half: no cancel, no resend, new tail."""
    exe = _exe()
    exe.accept_plan(_legs(3, 7), plan_id=1, now=0.0)
    step = exe.accept_plan(_legs(3, 11, 12), plan_id=2, now=1.0)

    assert step.command.kind is CommandKind.NONE
    assert step.events == ("leg_kept:husky",)
    assert exe.mode is RobotMode.ROUTE_ACTIVE
    assert exe.current_subarea_id == 3 and exe.plan_id == 2
    assert exe.legs_kept == 1

    # The kept goal's result advances along the *new* route.
    step = exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=5.0)
    assert step.events == ("subarea_done:3",)
    assert step.command.subarea_id == 11


def test_a_finished_subarea_is_never_driven_again():
    """The race the commit rule opens: the plan pinned 3, the robot finished 3
    while it was being solved, and must not be turned round for it."""
    exe = _exe()
    exe.accept_plan(_legs(3, 7), plan_id=1, now=0.0)
    exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=5.0)    # 3 done, driving to 7
    assert exe.current_subarea_id == 7

    step = exe.accept_plan(_legs(3, 7, 9), plan_id=2, now=6.0)
    assert step.command.kind is CommandKind.NONE      # 3 dropped, 7 kept
    assert [leg.subarea_id for leg in exe.legs] == [7, 9, None]

    # Even if every subarea in the plan is finished, it is a homeward plan.
    exe2 = _exe()
    exe2.accept_plan(_legs(3), plan_id=1, now=0.0)
    exe2.on_leg_result(Trigger.LEG_SUCCEEDED, now=1.0)
    exe2.tick(now=1.5, pose=(20.0, 0.0, 0.0), remaining_wh=_full(exe2), base=BASE)
    step = exe2.accept_plan(_legs(3), plan_id=2, now=2.0)
    assert exe2.legs == (_legs(3)[-1],)
    assert exe2.mode is RobotMode.RETURNING


def test_a_plan_is_refused_while_charging_or_depleted():
    exe = _exe(charge_policy="always")
    exe.accept_plan(_legs(3), plan_id=1, now=0.0)
    exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=1.0)
    exe.on_leg_result(Trigger.LEG_SUCCEEDED, now=2.0)
    assert exe.mode is RobotMode.CHARGING

    step = exe.accept_plan(_legs(9), plan_id=2, now=3.0)
    assert step.mode is RobotMode.CHARGING
    assert step.command.kind is CommandKind.NONE
    assert exe.plan_id == 1


def test_feedback_is_telemetry_and_never_a_transition():
    """``number_of_poses_remaining`` is pruned by proximity, not by arrival."""
    exe = _exe()
    exe.accept_plan(_legs(3, 7), plan_id=1, now=0.0)
    before = exe.mode

    for n in (2, 1, 0):
        exe.on_feedback(n)
        assert exe.mode is before, "feedback moved the state machine"
    assert exe.waypoints_remaining == 0
    assert exe.current_subarea_id == 3          # still on the first leg


def test_idle_time_accumulates_only_while_idle():
    exe = _exe()
    exe.tick(now=1.0, pose=BASE, remaining_wh=_full(exe), base=BASE)
    exe.tick(now=6.0, pose=BASE, remaining_wh=_full(exe), base=BASE)
    assert exe.idle_time == pytest.approx(5.0)

    exe.accept_plan(_legs(3), plan_id=1, now=6.0)
    exe.tick(now=20.0, pose=(1.0, 0.0, 0.0), remaining_wh=_full(exe), base=BASE)
    assert exe.idle_time == pytest.approx(5.0), "driving counted as idle"


def test_a_bad_charge_policy_is_refused_at_construction():
    with pytest.raises(ValueError):
        _exe(charge_policy="sometimes")
