"""Trigger rules: which events replan, how often, and what merges."""

from __future__ import annotations

import numpy as np
import pytest

from mrexp_planner.replan_policy import DEFAULT_TRIGGERS, ReplanPolicy, map_delta_cells


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def policy(**kw) -> tuple[ReplanPolicy, Clock]:
    clock = Clock()
    return ReplanPolicy(clock=clock, **kw), clock


def test_the_default_vocabulary_is_section_3_1():
    """subarea_done joined at 5.5, once the commit rule made it cheap."""
    p, _ = policy()
    for token in ("route_complete:husky", "route_blocked:turtlebot", "reserve_hit:husky",
                  "docked:husky", "charged:husky", "depleted:husky", "map_delta",
                  "subarea_done:12"):
        assert p.is_trigger(token), token
    assert not p.is_trigger("leg_kept:husky")


def test_a_trigger_is_due_at_once_when_idle():
    p, _ = policy()
    assert p.on_event("route_complete:husky", sim_time=12.0)
    due = p.due(busy=False)
    assert due.reasons == ["route_complete:husky"] and due.first_sim == 12.0
    assert p.due(busy=False) is None  # cleared


def test_a_non_trigger_is_ignored():
    p, _ = policy()
    assert not p.on_event("leg_kept:husky")
    assert p.due(busy=False) is None


def test_nothing_starts_while_a_solve_runs_and_triggers_merge():
    p, clock = policy()
    p.request("readiness gate")
    assert p.due(busy=False).reasons == ["readiness gate"]
    p.started()
    clock.t += 1.0
    p.on_event("route_complete:husky", sim_time=5.0)
    clock.t += 0.1
    p.on_event("docked:husky", sim_time=5.1)
    assert p.due(busy=True) is None
    due = p.due(busy=False)
    assert due.reasons == ["route_complete:husky", "docked:husky"]
    assert due.first_wall == pytest.approx(101.0)  # latency counts from the first
    assert due.first_sim == 5.0
    assert p.coalesced == 1
    assert due.reason == "route_complete:husky +1"


def test_the_rate_limit_holds_a_trigger_until_the_interval_passes():
    p, clock = policy(min_interval_s=0.5)
    p.request("a")
    assert p.due(busy=False)
    p.started()
    clock.t += 0.2
    p.request("b")
    assert p.due(busy=False) is None   # 0.2 s after the last start
    clock.t += 0.31
    assert p.due(busy=False).reasons == ["b"]


def test_a_trigger_waits_for_the_newer_map_but_not_forever():
    p, clock = policy(pricing_wait_s=1.0)
    p.request("route_complete:husky")
    assert p.due(busy=False, pricing_stale=True) is None
    clock.t += 0.5
    assert p.due(busy=False, pricing_stale=True) is None
    clock.t += 0.6
    assert p.due(busy=False, pricing_stale=True) is not None  # waited long enough


def test_the_wait_ends_as_soon_as_the_map_is_priced():
    p, clock = policy(pricing_wait_s=1.0)
    p.request("x")
    assert p.due(busy=False, pricing_stale=True) is None
    clock.t += 0.1
    assert p.due(busy=False, pricing_stale=False) is not None


def test_the_fallback_period_fires_only_while_work_remains():
    p, clock = policy(period_s=10.0)
    p.request("readiness gate")
    p.due(busy=False)
    p.started()
    clock.t += 9.0
    assert p.due(busy=False) is None
    clock.t += 1.5
    assert p.due(busy=False, work_left=False) is None
    assert p.due(busy=False).reasons == ["periodic"]


def test_no_fallback_before_the_first_solve():
    p, clock = policy(period_s=1.0)
    clock.t += 50
    assert p.due(busy=False) is None


def test_requeue_keeps_the_earliest_arrival():
    p, clock = policy()
    p.request("first")
    pending = p.due(busy=False)
    clock.t += 1.0
    p.request("second")
    p.requeue(pending)
    due = p.due(busy=False)
    assert due.reasons == ["first", "second"]
    assert due.first_wall == pytest.approx(100.0)


def test_map_delta_counts_changed_cells():
    a = np.full((4, 4), -1, dtype=np.int8)
    b = a.copy()
    b[0, :] = 0
    b[1, 1] = 100
    assert map_delta_cells(a, b) == 5
    assert map_delta_cells(a, a) == 0
    assert map_delta_cells(a, np.zeros((3, 3), dtype=np.int8)) == 9
