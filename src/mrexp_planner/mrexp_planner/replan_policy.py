"""When to replan: event triggers, rate-limited and coalesced. No rclpy.

* Triggers that arrive during a solve or inside the rate limit merge into one
  request, keeping every reason and the earliest arrival time.
* A trigger arriving while a newer map is being priced waits up to
  ``pricing_wait_s`` for it.
* If nothing fires for ``period_s`` while work remains, a ``periodic`` replan
  runs anyway.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

__all__ = [
    "DEFAULT_TRIGGERS",
    "Pending",
    "ReplanPolicy",
    "map_delta_cells",
]

#: Tokens that trigger a replan.
DEFAULT_TRIGGERS = (
    "subarea_done",
    "map_delta",
    "route_complete",
    "route_blocked",
    "reserve_hit",
    "docked",
    "charged",
    "depleted",
)


def map_delta_cells(before: np.ndarray, after: np.ndarray) -> int:
    """Cells whose occupancy changed between two maps on the same lattice
    (unknown -> known and known -> different known).
    """
    if before.shape != after.shape:
        return int(after.size)
    return int(np.count_nonzero(before != after))


@dataclass
class Pending:
    """One coalesced request for a solve."""

    reasons: list[str]
    first_wall: float
    """Monotonic time of the earliest trigger merged into this request."""
    first_sim: float | None
    """Sim time of that trigger, when its source stamped one."""

    @property
    def reason(self) -> str:
        """The first reason, for the log; ``+N`` when others were merged."""
        extra = f" +{len(self.reasons) - 1}" if len(self.reasons) > 1 else ""
        return f"{self.reasons[0]}{extra}"


@dataclass
class ReplanPolicy:
    triggers: Iterable[str] = DEFAULT_TRIGGERS
    """Token prefixes (the part before ``:``) that ask for a replan."""
    min_interval_s: float = 0.5
    """Minimum time between two solve starts."""
    period_s: float = 15.0
    """Fallback: replan after this long without one while work remains. 0: off."""
    pricing_wait_s: float = 1.0
    """Longest a trigger is held for a newer map still being priced."""
    clock: Callable[[], float] = time.monotonic

    pending: Pending | None = None
    last_start: float | None = None
    starts: int = 0
    coalesced: int = 0
    _held_since: float | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.triggers = frozenset(self.triggers)

    def is_trigger(self, token: str) -> bool:
        return token.split(":", 1)[0] in self.triggers

    def on_event(self, token: str, *, sim_time: float | None = None) -> bool:
        """Record ``token`` if it is a trigger. Returns whether it was."""
        if not self.is_trigger(token):
            return False
        self.request(token, sim_time=sim_time)
        return True

    def request(self, reason: str, *, sim_time: float | None = None) -> None:
        """Ask for a solve, whatever the reason (service, readiness, map delta)."""
        now = self.clock()
        if self.pending is None:
            self.pending = Pending([reason], now, sim_time)
        else:
            self.coalesced += 1
            self.pending.reasons.append(reason)
            if sim_time is not None and self.pending.first_sim is None:
                self.pending.first_sim = sim_time

    def due(
        self, *, busy: bool, pricing_stale: bool = False, work_left: bool = True
    ) -> Pending | None:
        """The request to start now, if any -- and it is then cleared.

        ``busy``: a solve is running (one at a time). ``pricing_stale``: a
        newer map than the one a solve would use is being priced.
        ``work_left``: whether the fallback period applies.
        """
        now = self.clock()
        if (
            self.pending is None
            and work_left
            and self.period_s > 0
            and self.last_start is not None
            and now - self.last_start >= self.period_s
        ):
            self.pending = Pending(["periodic"], now, None)

        if self.pending is None or busy:
            return None
        if self.last_start is not None and now - self.last_start < self.min_interval_s:
            return None
        if pricing_stale:
            if self._held_since is None:
                self._held_since = now
            if now - self._held_since < self.pricing_wait_s:
                return None
        self._held_since = None
        out, self.pending = self.pending, None
        return out

    def started(self) -> None:
        """A solve was started (by :meth:`due`'s request or otherwise)."""
        self.last_start = self.clock()
        self.starts += 1

    def requeue(self, pending: Pending) -> None:
        """Put back a request that could not start after all (e.g. no map yet)."""
        if self.pending is None:
            self.pending = pending
        else:
            self.pending.reasons[:0] = pending.reasons
            self.pending.first_wall = min(self.pending.first_wall, pending.first_wall)
            if pending.first_sim is not None:
                self.pending.first_sim = pending.first_sim
