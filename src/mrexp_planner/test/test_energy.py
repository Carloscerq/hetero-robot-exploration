"""The energy integrator, on the host, against hand-computed values."""

from __future__ import annotations

import math

import pytest

from mrexp_core.fleet import Fleet
from mrexp_planner.energy_node import (
    MOVE_EPSILON_M,
    STATUS_CHARGING,
    STATUS_DISCHARGING,
    STATUS_FULL,
    EnergyIntegrator,
)


def _spec(spec_name: str = "husky"):
    """The YAML's numbers, read rather than restated."""
    return Fleet.load("hetero").spec(spec_name)


def _integ(spec_name: str = "husky", **kw) -> EnergyIntegrator:
    spec = Fleet.load("hetero").spec(spec_name)
    params = dict(
        capacity_wh=spec.energy_capacity,
        reserve_wh=spec.reserve,
        energy_per_m=spec.energy_per_m,
        idle_power_w=spec.idle_power,
        charge_rate_wh_s=spec.energy_capacity / 60.0,
    )
    params.update(kw)
    return EnergyIntegrator(**params)


def test_travel_costs_exactly_e_r_times_distance():
    integ, e_r = _integ(), _spec().energy_per_m
    integ.on_pose(0.0, 0.0)                # the first pose only anchors
    assert integ.used_wh == 0.0

    integ.on_pose(10.0, 0.0)
    assert integ.distance_m == pytest.approx(10.0)
    assert integ.used_wh == pytest.approx(10.0 * e_r)
    assert integ.remaining_wh == pytest.approx(480.0 - 10.0 * e_r)


def test_idling_costs_exactly_p_idle_times_time():
    integ, p_idle = _integ(), _spec().idle_power
    integ.on_time(0.0)
    integ.on_time(100.0)
    assert integ.idle_time_s == pytest.approx(100.0)
    assert integ.used_wh == pytest.approx(100.0 * p_idle / 3600.0)


def test_both_specs_use_their_own_numbers():
    husky = _integ("husky")
    tb = _integ("turtlebot")
    for integ in (husky, tb):
        integ.on_pose(0.0, 0.0)
        integ.on_pose(5.0, 0.0)
    # Each its own e_r, not a shared default (they differ by ~15x once fitted).
    assert _spec("husky").energy_per_m != _spec("turtlebot").energy_per_m
    assert husky.used_wh == pytest.approx(5.0 * _spec("husky").energy_per_m)
    assert tb.used_wh == pytest.approx(5.0 * _spec("turtlebot").energy_per_m)
    assert tb.capacity_wh == pytest.approx(26.0)
    assert tb.reserve_wh == pytest.approx(2.6)


def test_pose_jitter_does_not_drain_a_parked_robot():
    """+/-5 mm at 1 Hz for 600 s is ~3 m of phantom travel without a threshold."""
    integ = _integ()
    integ.on_pose(0.0, 0.0)

    rng = __import__("random").Random(7)
    for _ in range(600):
        integ.on_pose(rng.uniform(-0.005, 0.005), rng.uniform(-0.005, 0.005))

    assert integ.distance_m < 0.01, f"jitter integrated to {integ.distance_m:.3f} m"
    assert integ.used_wh == 0.0


def test_a_real_move_just_above_the_threshold_is_counted():
    integ = _integ(move_epsilon_m=MOVE_EPSILON_M)
    integ.on_pose(0.0, 0.0)
    integ.on_pose(MOVE_EPSILON_M * 1.5, 0.0)
    assert integ.distance_m == pytest.approx(MOVE_EPSILON_M * 1.5)


def test_rejected_jitter_does_not_move_the_anchor():
    """Otherwise a long slow drift accumulates one sub-threshold step at a time."""
    integ = _integ()
    integ.on_pose(0.0, 0.0)
    for n in range(100):
        integ.on_pose((n + 1) * 0.005, 0.0)   # 0.5 m of real travel, 5 mm at a time
    # The anchor stays put until a single delta clears the threshold, so the
    # distance is measured from the anchor rather than lost entirely.
    assert integ.distance_m == pytest.approx(0.5, abs=0.01)


def test_time_going_backwards_is_a_reset_not_a_credit():
    integ = _integ()
    integ.on_time(100.0)
    before = integ.used_wh
    assert integ.on_time(5.0) == 0.0          # /clock restarted
    assert integ.used_wh == before
    integ.on_time(10.0)
    assert integ.used_wh > before


def test_the_first_time_sample_only_anchors():
    integ = _integ()
    assert integ.on_time(1234.0) == 0.0
    assert integ.used_wh == 0.0
    assert integ.idle_time_s == 0.0


def test_force_drain_sets_the_number_and_nothing_else():
    integ = _integ()
    integ.set_remaining(40.0)
    assert integ.remaining_wh == pytest.approx(40.0)
    assert integ.forced_drain_wh == pytest.approx(480.0 - 40.0)
    assert integ.used_wh == pytest.approx(480.0 - 40.0)
    assert integ.recharge_trips == 0
    assert integ.charging is False


def test_force_drain_is_clamped_to_the_battery():
    integ = _integ()
    assert integ.set_remaining(-50.0) == pytest.approx(0.0)
    assert integ.set_remaining(10_000.0) == pytest.approx(480.0)


def test_remaining_never_goes_negative():
    integ = _integ(initial_charge_fraction=0.001)
    integ.on_pose(0.0, 0.0)
    integ.on_pose(1000.0, 0.0)
    assert integ.remaining_wh == 0.0


def test_the_charge_ramps_rather_than_jumping():
    """A curve in the BatteryState plot, and `t_charge` stays a ceiling."""
    integ = _integ(charge_rate_wh_s=48.0)     # full in 10 s from empty
    integ.set_remaining(0.0)
    integ.on_time(0.0)
    integ.start_recharge()

    integ.on_time(1.0)
    assert integ.remaining_wh == pytest.approx(48.0)
    assert integ.status == STATUS_CHARGING
    assert integ.charging is True
    assert integ.recharge_trips == 0

    integ.on_time(5.0)
    assert integ.remaining_wh == pytest.approx(240.0)

    integ.on_time(20.0)
    assert integ.remaining_wh == pytest.approx(480.0)
    assert integ.charging is False
    assert integ.recharge_trips == 1
    assert integ.status == STATUS_FULL


def test_charging_does_not_also_bill_idle_power():
    integ = _integ(charge_rate_wh_s=1.0)
    integ.set_remaining(100.0)
    integ.on_time(0.0)
    integ.start_recharge()
    used = integ.used_wh
    integ.on_time(50.0)
    assert integ.used_wh == pytest.approx(used), "idle power billed while charging"
    assert integ.idle_time_s == 0.0


def test_the_charge_never_overshoots_capacity():
    integ = _integ(charge_rate_wh_s=1e6)
    integ.set_remaining(0.0)
    integ.on_time(0.0)
    integ.start_recharge()
    integ.on_time(1.0)
    assert integ.remaining_wh == pytest.approx(480.0)


def test_reserve_hit_is_raised_once_per_crossing():
    integ = _integ()
    assert integ.drain_events("husky") == []

    integ.set_remaining(integ.reserve_wh - 1.0)
    assert integ.drain_events("husky") == ["reserve_hit:husky"]
    assert integ.drain_events("husky") == [], "reserve_hit raised twice"

    # Recharging past the reserve re-arms it, so the next trip fires again.
    integ.set_remaining(integ.capacity_wh)
    assert integ.drain_events("husky") == []
    integ.set_remaining(integ.reserve_wh - 1.0)
    assert integ.drain_events("husky") == ["reserve_hit:husky"]


def test_depleted_takes_precedence_over_reserve_hit():
    integ = _integ()
    integ.set_remaining(0.0)
    assert integ.drain_events("husky") == ["depleted:husky"]
    assert integ.drain_events("husky") == []


def test_the_reserve_matches_the_fleet_spec_for_both_robots():
    for name, capacity, reserve in (("husky", 480.0, 48.0), ("turtlebot", 26.0, 2.6)):
        spec = Fleet.load("hetero").spec(name)
        assert spec.energy_capacity == pytest.approx(capacity)
        assert spec.reserve == pytest.approx(reserve)
        assert _integ(name).reserve_wh == pytest.approx(reserve)


def test_fraction_and_status_track_the_battery():
    integ = _integ()
    assert integ.fraction == pytest.approx(1.0)
    assert integ.status == STATUS_FULL

    integ.set_remaining(240.0)
    assert integ.fraction == pytest.approx(0.5)
    assert integ.status == STATUS_DISCHARGING
    assert not integ.is_full
    assert not integ.below_reserve

    integ.set_remaining(10.0)
    assert integ.below_reserve


def test_a_partial_initial_charge_is_honoured():
    """A tighter budget comes from starting lower, not from a new constraint."""
    integ = _integ(initial_charge_fraction=0.5)
    assert integ.remaining_wh == pytest.approx(240.0)
    assert integ.fraction == pytest.approx(0.5)


def test_a_full_mission_adds_up():
    """Drive 200 m, idle 300 s: the two terms are independent and both land."""
    integ = _integ()
    integ.on_time(0.0)
    integ.on_pose(0.0, 0.0)
    integ.on_pose(200.0, 0.0)
    integ.on_time(300.0)

    spec = _spec()
    expected = 200.0 * spec.energy_per_m + 300.0 * spec.idle_power / 3600.0
    assert integ.used_wh == pytest.approx(expected)
    assert integ.remaining_wh == pytest.approx(480.0 - expected)
    assert math.isclose(integ.distance_m, 200.0)


def test_docked_at_base_does_not_drain_and_tops_up():
    """Idle at base = on the charger."""
    integ = _integ(capacity_wh=2.6, reserve_wh=0.26, charge_rate_wh_s=2.6 / 30.0)
    integ.set_remaining(1.0)
    integ.docked = True
    integ.on_time(0.0)
    integ.on_time(10.0)
    assert integ.remaining_wh == pytest.approx(1.0 + 10 * 2.6 / 30.0)
    integ.on_time(100.0)
    assert integ.remaining_wh == pytest.approx(2.6)
    assert integ.recharge_trips == 0  # topping up on the dock is not a trip
    assert integ.idle_time_s == 0.0


def test_undocked_idle_drains_again():
    spec = _spec("husky")
    integ = _integ(capacity_wh=2.6, reserve_wh=0.26)
    integ.docked = False
    integ.on_time(0.0)
    integ.on_time(36.0)
    assert integ.remaining_wh == pytest.approx(2.6 - spec.idle_power * 36.0 / 3600.0)


def test_a_dock_top_up_rearms_the_reserve_event():
    integ = _integ(capacity_wh=2.6, reserve_wh=0.26, charge_rate_wh_s=2.6 / 30.0)
    integ.set_remaining(0.2)
    assert integ.drain_events("husky") == ["reserve_hit:husky"]
    integ.docked = True
    integ.on_time(0.0)
    integ.on_time(30.0)
    integ.docked = False
    integ.set_remaining(0.2)
    assert integ.drain_events("husky") == ["reserve_hit:husky"]
