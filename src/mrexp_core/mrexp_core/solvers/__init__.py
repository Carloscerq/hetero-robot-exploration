"""Solvers, and the one shape they all return."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from mrexp_core.solution import Solution

__all__ = ["Deadline", "SolveStats", "Result"]


@dataclass
class Deadline:
    """A wall-clock budget, plus the cancel hook"""

    budget_s: float | None = None
    cancel: Callable[[], bool] | None = None
    started: float = field(default_factory=time.perf_counter)

    def reset(self) -> "Deadline":
        self.started = time.perf_counter()
        return self

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def remaining(self) -> float:
        """Seconds left; ``inf`` when unbounded, never negative."""
        if self.budget_s is None:
            return float("inf")
        return max(0.0, self.budget_s - self.elapsed)

    @property
    def fraction(self) -> float:
        """How far through the budget, in [0, 1]"""
        if self.budget_s is None or self.budget_s <= 0:
            return 0.0
        return min(1.0, self.elapsed / self.budget_s)

    @property
    def cancelled(self) -> bool:
        return self.cancel is not None and self.cancel()

    @property
    def expired(self) -> bool:
        """Out of time *or* cancelled. One check per iteration covers both."""
        return self.remaining() <= 0.0 or self.cancelled


@dataclass(frozen=True)
class SolveStats:
    """What the report and ``PlanStats`` need from any solve."""

    solver: str
    wall_s: float
    status: str = "ok"
    """``ok`` | ``optimal`` | ``feasible`` | ``time_limit`` | ``infeasible``."""

    iterations: int = 0
    objective: float | None = None

    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "solver": self.solver,
            "wall_s": round(self.wall_s, 6),
            "status": self.status,
            "iterations": self.iterations,
            "objective": self.objective,
            **{f"x_{k}": v for k, v in self.extra.items()},
        }


@dataclass(frozen=True)
class Result:
    solution: Solution
    stats: SolveStats
