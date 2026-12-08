"""The solve worker: one solve at a time, a cycle deadline, a cancel, no rclpy.

The solves block on an ``Event`` and the clock is injected.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

import pytest

from mrexp_planner.solve_worker import SolveWorker


@dataclass(frozen=True)
class Inputs:
    value: int = 0
    cancel: Callable[[], bool] | None = None


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def gated():
    """A solve that runs until released, recording the cancel it was handed."""
    release = threading.Event()
    entered = threading.Event()
    seen: dict = {}

    def solve(inputs: Inputs):
        seen["cancel"] = inputs.cancel
        entered.set()
        release.wait(5)
        return inputs.value * 2

    return solve, release, entered, seen


def finish(worker: SolveWorker, release: threading.Event):
    release.set()
    assert worker.join(5)
    return worker.poll()


def test_a_solve_runs_off_the_calling_thread_and_comes_back_once():
    solve, release, entered, _ = gated()
    w = SolveWorker(solve)
    assert w.start(Inputs(21), deadline_s=None, tag="t", context={"k": 1}) == 1
    assert entered.wait(5) and w.busy
    assert w.poll() is None  # still running: the caller is not blocked
    done = finish(w, release)
    assert done.outputs == 42 and done.error is None
    assert done.tag == "t" and done.context == {"k": 1}
    assert not done.late and not done.cancelled
    assert w.poll() is None and not w.busy


def test_one_solve_at_a_time():
    solve, release, entered, _ = gated()
    w = SolveWorker(solve)
    w.start(Inputs(), deadline_s=None)
    entered.wait(5)
    assert w.start(Inputs(), deadline_s=None) is None  # the caller queues
    finish(w, release)
    assert w.start(Inputs(), deadline_s=None) == 2


def test_the_job_gets_its_own_cancel_predicate():
    solve, release, entered, seen = gated()
    w = SolveWorker(solve)
    w.start(Inputs(), deadline_s=None)
    entered.wait(5)
    assert seen["cancel"] is not None and seen["cancel"]() is False
    w.cancel()
    assert seen["cancel"]() is True
    assert finish(w, release).cancelled


def test_a_deadline_miss_fires_once_and_cancels_the_search():
    clock = Clock()
    solve, release, entered, seen = gated()
    w = SolveWorker(solve, clock=clock)
    w.start(Inputs(), deadline_s=0.5)
    entered.wait(5)

    clock.t = 0.4
    assert not w.check_deadline()
    clock.t = 0.6
    assert w.check_deadline()       # the miss, reported now -- not at the end
    assert seen["cancel"]()         # and the ALNS is told to stop
    assert not w.check_deadline()   # once
    assert w.misses == 1

    clock.t = 1.7
    done = finish(w, release)
    assert done.late and done.cancelled
    assert done.wall_s == pytest.approx(1.7)
    assert w.misses == 1


def test_finishing_late_between_two_checks_is_still_a_miss():
    clock = Clock()
    solve, release, entered, _ = gated()
    w = SolveWorker(solve, clock=clock)
    w.start(Inputs(), deadline_s=0.5)
    entered.wait(5)
    clock.t = 0.8
    done = finish(w, release)  # no check_deadline() ran in between
    assert done.late and w.misses == 1


def test_no_deadline_never_misses():
    """The cold start: no previous plan, so nothing to keep in force."""
    clock = Clock()
    solve, release, entered, _ = gated()
    w = SolveWorker(solve, clock=clock)
    w.start(Inputs(), deadline_s=None)
    entered.wait(5)
    clock.t = 99.0
    assert not w.check_deadline()
    assert not finish(w, release).late


def test_an_exception_comes_back_as_data_not_as_a_dead_thread():
    def boom(_):
        raise ValueError("bad instance")

    w = SolveWorker(boom)
    w.start(Inputs(), deadline_s=None)
    assert w.join(5)
    done = w.poll()
    assert isinstance(done.error, ValueError) and done.outputs is None
    assert not w.busy


def test_inputs_without_a_cancel_field_are_passed_through():
    w = SolveWorker(lambda x: x + 1)
    w.start(41, deadline_s=None)
    assert w.join(5)
    assert w.poll().outputs == 42
