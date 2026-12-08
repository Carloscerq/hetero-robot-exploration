"""A robot stuck on an unreachable subarea, executor half.

A kept leg keeps its retry count, and a no-progress watchdog fails a leg that
does not move.
"""

from __future__ import annotations

from mrexp_core.execution import CommandKind, PlannedLeg, RouteExecution, Trigger
from mrexp_core.fleet import Fleet
from mrexp_core.observation import RobotMode

BASE = (0.0, 0.0, 0.0)
FAR = (10.0, 10.0, 0.0)  # well away from base, plenty of charge


def _legs(*sids):
    out = [PlannedLeg(poses=((12.0, 12.0, 0.0),), subarea_id=s, distance=1.0) for s in sids]
    return out + [PlannedLeg(poses=(BASE,), subarea_id=None, distance=1.0)]


def _exe(**kw):
    spec = Fleet.load("hetero").spec("turtlebot")
    params = dict(capacity_wh=spec.energy_capacity, reserve_wh=0.0,
                  energy_per_m=0.0, leg_retries=1)
    params.update(kw)
    return RouteExecution("turtlebot", **params)


def _tick(exe, now, pose=FAR):
    return exe.tick(now=now, pose=pose, remaining_wh=exe.capacity_wh, base=BASE)


def test_a_kept_leg_keeps_its_retry_count():
    exe = _exe()
    exe.accept_plan(_legs(21, 15), plan_id=1, now=0.0)
    step = exe.on_leg_result(Trigger.LEG_ABORTED, now=300.0)
    assert step.command.kind is CommandKind.NAVIGATE and "retry 1/1" in step.note

    step = exe.accept_plan(_legs(21, 15), plan_id=2, now=330.0)
    assert step.events == ("leg_kept:turtlebot",)

    step = exe.on_leg_result(Trigger.LEG_ABORTED, now=600.0)
    assert step.events == ("route_blocked:turtlebot",)
    assert exe.mode is RobotMode.BLOCKED


def test_a_new_leg_still_starts_with_a_fresh_retry_count():
    exe = _exe()
    exe.accept_plan(_legs(21), plan_id=1, now=0.0)
    exe.on_leg_result(Trigger.LEG_ABORTED, now=300.0)
    step = exe.accept_plan(_legs(15), plan_id=2, now=330.0)  # preempts: other target
    assert step.command.subarea_id == 15
    step = exe.on_leg_result(Trigger.LEG_ABORTED, now=400.0)
    assert "retry 1/1" in step.note and not step.events


def test_a_kept_homeward_leg_keeps_its_retry_count():
    exe = _exe()
    _tick(exe, 0.0)  # learn a pose away from home first
    exe.accept_plan([PlannedLeg(poses=(BASE,), subarea_id=None, distance=1.0)],
                    plan_id=1, now=0.0)
    assert exe.mode is RobotMode.RETURNING
    exe.on_leg_result(Trigger.LEG_ABORTED, now=100.0)
    step = exe.accept_plan([PlannedLeg(poses=(BASE,), subarea_id=None, distance=1.0)],
                           plan_id=2, now=110.0)
    assert "kept the leg home" in step.note
    step = exe.on_leg_result(Trigger.LEG_ABORTED, now=200.0)
    assert exe.mode is RobotMode.BLOCKED and step.events == ("route_blocked:turtlebot",)


def test_watchdog_is_off_by_default():
    exe = _exe()
    exe.accept_plan(_legs(21), plan_id=1, now=0.0)
    for t in range(0, 1000, 10):
        assert _tick(exe, float(t)).command.kind is CommandKind.NONE


def test_a_robot_that_does_not_move_fails_the_leg_then_is_blocked():
    exe = _exe(stall_window_s=90.0, stall_radius_m=0.5)
    exe.accept_plan(_legs(21, 15), plan_id=1, now=0.0)
    steps = [_tick(exe, float(t)) for t in range(0, 150)]
    retries = [s for s in steps if s.command.kind is CommandKind.NAVIGATE]
    assert len(retries) == 1 and "leg_stalled" in retries[0].note
    assert exe.legs_stalled == 1
    # The retry gets a full window of its own, then the leg is blocked and the
    # goal still in flight is cancelled.
    steps = [_tick(exe, float(t)) for t in range(150, 300)]
    blocked = [s for s in steps if s.events]
    assert len(blocked) == 1
    assert blocked[0].events == ("route_blocked:turtlebot",)
    assert blocked[0].command.kind is CommandKind.CANCEL
    assert exe.mode is RobotMode.BLOCKED and exe.legs_stalled == 2


def test_spinning_in_place_is_a_stall_and_creeping_is_not():
    exe = _exe(stall_window_s=90.0, stall_radius_m=0.5)
    exe.accept_plan(_legs(21), plan_id=1, now=0.0)
    for t in range(0, 300):  # 0.01 m/s: 0.9 m per window, never a stall
        assert not _tick(exe, float(t), (10.0 + 0.01 * t, 10.0, t * 1.2)).events
        assert _tick(exe, float(t) + 0.5, (10.0 + 0.01 * t, 10.0, 0.0)).command.kind \
            is CommandKind.NONE
    exe2 = _exe(stall_window_s=90.0, stall_radius_m=0.5)
    exe2.accept_plan(_legs(21), plan_id=1, now=0.0)
    kinds = [_tick(exe2, float(t), (10.0, 10.0, t * 1.2)).command.kind for t in range(100)]
    assert CommandKind.NAVIGATE in kinds  # yaw alone is not progress


def test_a_kept_leg_does_not_restart_the_watchdog():
    """The same reset bug, watchdog side: periodic replans must not feed it."""
    exe = _exe(stall_window_s=90.0, stall_radius_m=0.5)
    exe.accept_plan(_legs(21, 15), plan_id=1, now=0.0)
    fired = False
    for t in range(0, 120):
        if t % 30 == 0 and t:
            assert exe.accept_plan(_legs(21, 15), plan_id=t, now=float(t)).events == (
                "leg_kept:turtlebot",)
        fired |= _tick(exe, float(t)).command.kind is CommandKind.NAVIGATE
    assert fired


def test_watchdog_leaves_homeward_legs_alone():
    exe = _exe(stall_window_s=90.0, stall_radius_m=0.5)
    _tick(exe, 0.0)
    exe.accept_plan([PlannedLeg(poses=(BASE,), subarea_id=None, distance=1.0)],
                    plan_id=1, now=0.0)
    for t in range(0, 500):
        assert _tick(exe, float(t)).command.kind is CommandKind.NONE
    assert exe.mode is RobotMode.RETURNING
