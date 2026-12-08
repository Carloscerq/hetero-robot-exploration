"""The recorder's definitions: churn, interruptions, coverage timing, the end."""

from __future__ import annotations

import pytest

from mrexp_planner.run_record import RunRecord, percentile

ROBOTS = ("husky", "turtlebot")


def accept(rec, plan_id, sim, *, postponed=(), n=10, reachable=None, **extra):
    x = {"cycle_wall_s": repr(0.3), "trigger": repr("periodic"),
         "trigger_reasons": repr("periodic")}
    if reachable is not None:
        x["reachable"] = repr(reachable)
    x.update({k: repr(v) for k, v in extra.items()})
    return rec.plan_stats(sim=sim, wall=sim, plan_id=plan_id, accepted=True,
                          status="time_limit", n_subareas=n,
                          postponed_ids=postponed, extra=x)


def routes(rec, plan_id, sim, husky=(), turtlebot=()):
    rec.route_plan(sim=sim, robot="husky", plan_id=plan_id, subarea_ids=list(husky))
    rec.route_plan(sim=sim, robot="turtlebot", plan_id=plan_id, subarea_ids=list(turtlebot))


def state(rec, robot, mode, sim=0.0, goal=True, sub=-1, plan=1):
    rec.robot_state(sim=sim, robot=robot, mode=mode, has_goal=goal,
                    current_subarea=sub, plan_id=plan)


def test_churn_counts_reassignments_among_subareas_open_in_both_plans():
    rec = RunRecord(ROBOTS)
    accept(rec, 1, 0.0, postponed=[9])
    routes(rec, 1, 0.0, husky=[1, 2, 3], turtlebot=[4])
    accept(rec, 2, 10.0, postponed=[])
    # 1 finished (gone), 2 moved to the turtlebot, 9 un-postponed to the husky
    routes(rec, 2, 10.0, husky=[3, 9], turtlebot=[2, 4])
    churn = rec.churn_series()
    value, shared, changed = churn[2]
    assert shared == 4          # 2, 3, 4, 9 -- not the finished 1
    assert changed == 2         # 2 (husky->turtlebot), 9 (postponed->husky)
    assert value == pytest.approx(0.5)


def test_finished_work_alone_is_not_churn():
    """The metrics.plan_churn trap: the union would call progress churn."""
    rec = RunRecord(ROBOTS)
    accept(rec, 1, 0.0)
    routes(rec, 1, 0.0, husky=[1, 2], turtlebot=[3, 4])
    accept(rec, 2, 5.0)
    routes(rec, 2, 5.0, husky=[2], turtlebot=[4])
    assert rec.churn_series()[2] == (0.0, 2, 0)


def test_route_plans_may_arrive_before_their_stats():
    rec = RunRecord(ROBOTS)
    routes(rec, 1, 0.0, husky=[1], turtlebot=[2])
    accept(rec, 1, 0.1)
    accept(rec, 2, 5.0)
    routes(rec, 2, 5.0, husky=[2], turtlebot=[1])
    assert rec.churn_series()[2] == (1.0, 2, 2)


def test_a_plan_landing_on_a_driving_robot_is_an_interruption():
    rec = RunRecord(ROBOTS)
    accept(rec, 1, 0.0)
    routes(rec, 1, 0.0, husky=[1, 2], turtlebot=[3])
    state(rec, "husky", "route_active", sub=1)
    state(rec, "turtlebot", "idle", goal=False)
    accept(rec, 2, 5.0)
    routes(rec, 2, 5.0, husky=[1, 2], turtlebot=[3])   # same target: restarted only
    assert rec.plans[2].interrupted == 1 and rec.plans[2].target_changed == 0

    state(rec, "husky", "route_active", sub=1, plan=2)
    accept(rec, 3, 9.0)
    routes(rec, 3, 9.0, husky=[2], turtlebot=[1, 3])   # sent elsewhere
    assert rec.plans[3].interrupted == 1 and rec.plans[3].target_changed == 1


def test_the_first_plan_interrupts_nothing_and_latched_repeats_are_ignored():
    rec = RunRecord(ROBOTS)
    state(rec, "husky", "route_active", sub=1)
    accept(rec, 1, 0.0)
    routes(rec, 1, 0.0, husky=[1])
    routes(rec, 1, 0.5, husky=[1])  # latched repeat
    assert rec.plans[1].interrupted == 0
    assert rec.plans[1].assignment == {1: "husky"}


def test_time_to_coverage_is_measured_from_the_first_plan():
    rec = RunRecord(ROBOTS)
    rec.coverage(sim=40.0, wall=40.0, value=0.0)   # before the mission
    accept(rec, 1, 50.0)
    for t, c in [(60, 0.3), (80, 0.55), (120, 0.81), (200, 0.96)]:
        rec.coverage(sim=float(t), wall=float(t), value=c)
    assert rec.time_to(0.5) == pytest.approx(30.0)
    assert rec.time_to(0.8) == pytest.approx(70.0)
    assert rec.time_to(0.95) == pytest.approx(150.0)
    assert rec.time_to(0.99) is None


def test_the_mission_ends_when_nothing_is_reachable_and_everyone_settled():
    rec = RunRecord(ROBOTS)
    accept(rec, 1, 10.0)
    routes(rec, 1, 10.0, husky=[1], turtlebot=[2])
    accept(rec, 2, 50.0, n=3, reachable=0)
    routes(rec, 2, 50.0)
    state(rec, "husky", "returning", sim=55.0, plan=2)
    state(rec, "turtlebot", "idle", sim=56.0, goal=False, plan=2)
    assert not rec.done()
    state(rec, "husky", "idle", sim=70.0, goal=False, plan=2)
    assert rec.done()
    assert rec.mission_end == 70.0
    assert rec.summary()["mission_s"] == pytest.approx(60.0)


def test_a_depleted_robot_on_an_old_plan_does_not_hold_the_end():
    """A depleted robot's plan_id stays behind; it counts as settled anyway."""
    rec = RunRecord(ROBOTS)
    accept(rec, 1, 10.0)
    routes(rec, 1, 10.0, husky=[1], turtlebot=[2])
    state(rec, "turtlebot", "depleted", sim=40.0, goal=False, plan=1)
    accept(rec, 2, 50.0, n=2, reachable=0)
    routes(rec, 2, 50.0)
    state(rec, "husky", "idle", sim=60.0, goal=False, plan=2)
    assert rec.done()


def test_idle_on_an_old_plan_is_not_the_end():
    rec = RunRecord(ROBOTS)
    accept(rec, 1, 0.0)
    accept(rec, 2, 5.0, n=0)
    state(rec, "husky", "idle", plan=1, goal=False)
    state(rec, "turtlebot", "idle", plan=1, goal=False)
    assert not rec.done()  # neither has received the final plan yet


def test_summary_rates_misses_cycles_and_triggers():
    rec = RunRecord(ROBOTS)
    accept(rec, 1, 0.0, cycle_wall_s=0.4, trigger_latency_s=0.5)
    routes(rec, 1, 0.0, husky=[1], turtlebot=[2])
    rec.plan_stats(sim=4.0, wall=4.0, plan_id=1, accepted=False,
                   status="deadline_miss", reject_reason="deadline_miss",
                   wall_s=0.55, deadline_misses=1)
    accept(rec, 2, 10.0, trigger_reasons="route_complete:husky,docked:husky",
           cycle_wall_s=0.3, trigger_latency_s=0.7)
    routes(rec, 2, 10.0, husky=[2], turtlebot=[1])
    s = rec.summary(sim_elapsed=100.0, wall_elapsed=160.0)
    assert s["solves"] == 3 and s["plans_accepted"] == 2
    assert s["deadline_misses"] == 1
    assert s["deadline_miss_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["cycle_max_s"] == pytest.approx(0.55)
    assert s["cycle_p50_s"] == pytest.approx(0.4)
    assert s["triggers"] == "docked=1 periodic=1 route_complete=1"
    assert s["churn_mean"] == pytest.approx(1.0)
    assert s["latency_p50_s"] == pytest.approx(0.6)
    assert s["rtf"] == pytest.approx(0.625)
    assert s["replan_rate_hz"] == pytest.approx(0.1)


def test_readiness_reports_are_not_solves():
    rec = RunRecord(ROBOTS)
    rec.plan_stats(sim=0.0, wall=0.0, plan_id=0, accepted=False, status="not_ready")
    assert rec.summary()["solves"] == 0


def test_distance_ignores_jitter_and_home_is_checked_per_robot():
    rec = RunRecord(ROBOTS)
    rec.pose("husky", 0.0, 0.0)
    rec.pose("husky", 0.005, 0.0)   # jitter
    rec.pose("husky", 3.0, 4.0)
    rec.pose("turtlebot", 1.0, 0.0)
    s = rec.summary(base=(0.0, 0.0), base_tolerance=1.5)
    assert s["distance_m"] == pytest.approx(5.0)
    assert s["returned_to_base"] is False


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([3.0], 95) == 3.0
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4, 100], 95) == pytest.approx(80.8)


def test_kept_legs_are_not_restarts():
    """5.5: a same-target landing the executor kept costs nothing."""
    rec = RunRecord(ROBOTS)
    accept(rec, 1, 0.0)
    routes(rec, 1, 0.0, husky=[1, 2], turtlebot=[3])
    state(rec, "husky", "route_active", sub=1)
    state(rec, "turtlebot", "route_active", sub=3)
    accept(rec, 2, 5.0, pinned=1)
    routes(rec, 2, 5.0, husky=[1, 2], turtlebot=[3])   # both same target
    rec.event(sim=5.0, token="leg_kept:husky")          # only the husky kept it
    s = rec.summary()
    assert s["interrupted"] == 2 and s["target_changed"] == 0
    assert s["legs_kept"] == 1 and s["restarted"] == 1
    assert s["pinned_total"] == 1


def test_returned_is_judged_per_robot_dock_when_given_a_dict():
    """Each robot ends at its own dock."""
    rec = RunRecord(ROBOTS)
    rec.pose("husky", 3.0, 1.5)
    rec.pose("turtlebot", 1.5, 3.0)
    docks = {"husky": (3.0, 1.5), "turtlebot": (1.5, 3.0)}
    assert rec.summary(base=docks, base_tolerance=0.5)["returned_to_base"] is True
    assert rec.summary(base=(1.5, 1.5), base_tolerance=0.5)["returned_to_base"] is False
