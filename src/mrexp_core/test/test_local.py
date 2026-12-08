"""The shared 2-opt pass and the deadline object both solvers are built on."""

from __future__ import annotations

import time

import pytest

from mrexp_core.solution import Solution
from mrexp_core.solvers import Deadline
from mrexp_core.solvers.local import two_opt


def test_two_opt_only_shortens(tiny) -> None:
    crossed = Solution(tiny, {"husky": [0, 4, 1, 5, 2]})
    before = crossed.routes["husky"].time
    moves = two_opt(crossed)

    assert moves > 0
    assert crossed.routes["husky"].time < before
    assert crossed.drift() < 1e-9
    assert sorted(crossed.routes["husky"].stops) == [0, 1, 2, 4, 5]


def test_two_opt_can_be_restricted_to_the_routes_a_repair_touched(tiny) -> None:
    """What the ALNS wants: re-scanning untouched routes is deadline spend."""
    solution = Solution(tiny, {"husky": [0, 4, 1], "turtlebot": [5, 2, 6]})
    before = dict(solution.route_ids())

    two_opt(solution, ["husky"])

    assert solution.route_ids()["turtlebot"] == before["turtlebot"]


def test_two_opt_is_a_fixpoint_once_run(tiny) -> None:
    solution = Solution(tiny, {"husky": [0, 4, 1, 5, 2]})
    two_opt(solution)

    assert two_opt(solution) == 0


def test_an_expired_deadline_stops_the_pass(tiny) -> None:
    solution = Solution(tiny, {"husky": [0, 4, 1, 5, 2]})
    spent = Deadline(budget_s=0.0)

    assert two_opt(solution, deadline=spent) == 0


def test_the_deadline_reports_time_and_cancel(tiny) -> None:
    unbounded = Deadline()
    assert unbounded.remaining() == float("inf")
    assert unbounded.fraction == 0.0
    assert not unbounded.expired

    bounded = Deadline(budget_s=0.05)
    assert 0.0 < bounded.remaining() <= 0.05
    time.sleep(0.06)
    assert bounded.remaining() == 0.0
    assert bounded.fraction == 1.0
    assert bounded.expired

    cancelled = Deadline(budget_s=10.0, cancel=lambda: True)
    assert cancelled.cancelled
    assert cancelled.expired
    assert cancelled.remaining() > 0.0


def test_the_deadline_can_be_reset(tiny) -> None:
    deadline = Deadline(budget_s=0.02)
    time.sleep(0.03)
    assert deadline.expired

    assert deadline.reset().remaining() == pytest.approx(0.02, abs=5e-3)
    assert not deadline.expired
