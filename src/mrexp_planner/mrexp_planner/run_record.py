"""What one run did, as numbers: the recorder's arithmetic, no rclpy.

:class:`RunRecord` turns the recorded stream (``PlanStats``, ``RoutePlan``\\ s,
robot states, events, poses, coverage) into three tables: per plan, per
coverage sample, and a summary row.

* Churn is measured over subareas open in both plans.
* A leg is interrupted when a plan lands on a robot driving one.
  ``legs_kept`` counts kept goals; ``restarted`` counts same-target restarts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "PlanEntry",
    "RunRecord",
    "percentile",
    "SUMMARY_FIELDS",
    "PLAN_FIELDS",
    "COVERAGE_FIELDS",
]

DRIVING = ("route_active", "returning")
SETTLED = ("idle", "blocked", "depleted")

PLAN_FIELDS = (
    "plan_id", "sim_s", "wall_s", "accepted", "status", "reject_reason",
    "trigger", "trigger_reasons", "cycle_wall_s", "deadline_misses",
    "n_subareas", "served", "postponed", "reachable", "retired",
    "coverage_truth", "coverage_slam", "trigger_latency_s",
    "trigger_latency_sim_s", "pricing_lag_s", "churn", "churn_shared",
    "churn_changed", "interrupted", "target_changed",
    # 5.5: what churn control did on this plan.
    "pinned", "warm_start", "free_robots", "reassignment",
    "hysteresis_gain", "hysteresis_kept",
)
COVERAGE_FIELDS = ("sim_s", "mission_s", "wall_s", "coverage")
SUMMARY_FIELDS = (
    "stamp", "tag", "world", "fleet", "map_source", "verdict",
    "mission_s", "time_to_50_s", "time_to_80_s", "time_to_95_s",
    "final_coverage", "plans_accepted", "solves", "deadline_misses",
    "deadline_miss_rate", "refused", "errors",
    "cycle_p50_s", "cycle_p95_s", "cycle_max_s",
    "replan_rate_hz", "latency_p50_s", "latency_p95_s",
    "latency_sim_p50_s", "latency_sim_p95_s",
    "churn_mean", "churn_max", "interrupted", "target_changed",
    "triggers", "distance_m", "robot_distance_m", "returned_to_base",
    "rtf", "sim_s", "wall_total_s",
    # 5.5; appended so rows written before it keep their columns.
    "legs_kept", "restarted", "pinned_total",
)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, ``q`` in [0, 100]; ``None`` if empty."""
    data = sorted(v for v in values if v is not None and math.isfinite(v))
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    pos = (len(data) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


def _num(text: str | None) -> float | None:
    """A ``PlanStats.extra`` value (``repr`` of a number) back to a float."""
    if text is None:
        return None
    try:
        return float(text.strip("'\""))
    except ValueError:
        return None


@dataclass
class PlanEntry:
    """One ``PlanStats`` as received, plus what the recorder added to it."""

    plan_id: int
    sim_s: float
    wall_s: float
    accepted: bool
    status: str
    reject_reason: str
    cycle_wall_s: float | None
    deadline_misses: int
    n_subareas: int
    served: int
    postponed_ids: frozenset[int]
    coverage_truth: float
    coverage_slam: float
    extra: Mapping[str, str] = field(default_factory=dict)
    assignment: dict[int, str] = field(default_factory=dict)
    """subarea id -> robot, filled from the ``RoutePlan``\\ s."""
    robots_received: set[str] = field(default_factory=set)
    interrupted: int = 0
    target_changed: int = 0

    @property
    def is_solve(self) -> bool:
        """A solve that ended one way or another -- not a readiness report."""
        return self.status != "not_ready"

    def open_ids(self) -> set[int]:
        return set(self.assignment) | set(self.postponed_ids)

    def owner(self, sid: int) -> str | None:
        return self.assignment.get(sid)  # None: postponed

    def row(self, churn: tuple[float, int, int] | None) -> dict:
        x = self.extra
        return {
            "plan_id": self.plan_id,
            "sim_s": round(self.sim_s, 3),
            "wall_s": round(self.wall_s, 3),
            "accepted": self.accepted,
            "status": self.status,
            "reject_reason": self.reject_reason,
            "trigger": x.get("trigger", "").strip("'\""),
            "trigger_reasons": x.get("trigger_reasons", "").strip("'\""),
            "cycle_wall_s": "" if self.cycle_wall_s is None else round(self.cycle_wall_s, 4),
            "deadline_misses": self.deadline_misses,
            "n_subareas": self.n_subareas,
            "served": self.served,
            "postponed": len(self.postponed_ids),
            "reachable": x.get("reachable", ""),
            "retired": x.get("retired", ""),
            "coverage_truth": round(self.coverage_truth, 4),
            "coverage_slam": round(self.coverage_slam, 4),
            "trigger_latency_s": x.get("trigger_latency_s", ""),
            "trigger_latency_sim_s": x.get("trigger_latency_sim_s", ""),
            "pricing_lag_s": x.get("pricing_lag_s", ""),
            "churn": "" if churn is None else round(churn[0], 4),
            "churn_shared": "" if churn is None else churn[1],
            "churn_changed": "" if churn is None else churn[2],
            "interrupted": self.interrupted,
            "target_changed": self.target_changed,
            **{
                k: x.get(k, "").strip("'\"")
                for k in ("pinned", "warm_start", "free_robots", "reassignment",
                          "hysteresis_gain", "hysteresis_kept")
            },
        }


@dataclass
class _Robot:
    mode: str = ""
    has_goal: bool = False
    current_subarea: int = -1
    plan_id: int = 0
    pose: tuple[float, float] | None = None
    distance_m: float = 0.0
    last_plan_seen: int = 0


class RunRecord:
    """Accumulates one run; every input carries the sim time it was seen at."""

    #: Pose deltas below this are jitter, not travel -- ``energy_node``'s value.
    MOVE_EPSILON_M = 0.01

    def __init__(self, robots: Iterable[str]) -> None:
        self.robots = {rid: _Robot() for rid in robots}
        self.plans: dict[int, PlanEntry] = {}
        self.stats_rows: list[PlanEntry] = []
        """Every PlanStats in arrival order, including misses and refusals,
        which share the plan id of the plan in force."""
        self.coverage_samples: list[tuple[float, float, float]] = []
        self.events: list[tuple[float, str]] = []
        self.mission_start: float | None = None
        self.mission_end: float | None = None
        self.complete_seen = False

    def plan_stats(
        self,
        *,
        sim: float,
        wall: float,
        plan_id: int,
        accepted: bool,
        status: str,
        reject_reason: str = "",
        wall_s: float = 0.0,
        deadline_misses: int = 0,
        n_subareas: int = 0,
        served: int = 0,
        postponed_ids: Iterable[int] = (),
        coverage_truth: float = 0.0,
        coverage_slam: float = 0.0,
        extra: Mapping[str, str] | None = None,
    ) -> PlanEntry:
        extra = dict(extra or {})
        cycle = _num(extra.get("cycle_wall_s"))
        if cycle is None and status == "deadline_miss":
            cycle = wall_s  # the elapsed time at the miss
        entry = PlanEntry(
            plan_id=int(plan_id),
            sim_s=sim,
            wall_s=wall,
            accepted=bool(accepted),
            status=status,
            reject_reason=reject_reason,
            cycle_wall_s=cycle,
            deadline_misses=int(deadline_misses),
            n_subareas=int(n_subareas),
            served=int(served),
            postponed_ids=frozenset(int(i) for i in postponed_ids),
            coverage_truth=float(coverage_truth),
            coverage_slam=float(coverage_slam),
            extra=extra,
        )
        self.stats_rows.append(entry)
        if entry.accepted:
            # Route plans may have arrived first: keep what they recorded.
            known = self.plans.get(entry.plan_id)
            if known is not None:
                entry.assignment = known.assignment
                entry.robots_received = known.robots_received
                entry.interrupted = known.interrupted
                entry.target_changed = known.target_changed
            self.plans[entry.plan_id] = entry
            if self.mission_start is None:
                self.mission_start = sim
            reachable = _num(extra.get("reachable"))
            if entry.n_subareas == 0 or reachable == 0:
                self.complete_seen = True
        return entry

    def route_plan(
        self, *, sim: float, robot: str, plan_id: int, subarea_ids: Sequence[int]
    ) -> None:
        r = self.robots[robot]
        if plan_id <= r.last_plan_seen:
            return  # a latched repeat
        entry = self.plans.get(plan_id)
        if entry is None:  # arrived before its PlanStats: hold a placeholder
            entry = PlanEntry(
                plan_id=plan_id, sim_s=sim, wall_s=0.0, accepted=True, status="",
                reject_reason="", cycle_wall_s=None, deadline_misses=0,
                n_subareas=0, served=0, postponed_ids=frozenset(),
                coverage_truth=0.0, coverage_slam=0.0,
            )
            self.plans[plan_id] = entry
        for sid in subarea_ids:
            entry.assignment[int(sid)] = robot
        entry.robots_received.add(robot)

        if r.last_plan_seen > 0 and r.mode in DRIVING and r.has_goal:
            entry.interrupted += 1
            first = int(subarea_ids[0]) if len(subarea_ids) else -1
            if r.mode == "returning" or first != r.current_subarea:
                entry.target_changed += 1
        r.last_plan_seen = plan_id

    def robot_state(
        self,
        *,
        sim: float,
        robot: str,
        mode: str,
        has_goal: bool,
        current_subarea: int,
        plan_id: int,
    ) -> None:
        r = self.robots[robot]
        r.mode, r.has_goal = mode, bool(has_goal)
        r.current_subarea, r.plan_id = int(current_subarea), int(plan_id)
        if self.mission_end is None and self.done():
            self.mission_end = sim

    def pose(self, robot: str, x: float, y: float) -> None:
        r = self.robots[robot]
        if r.pose is not None:
            step = math.hypot(x - r.pose[0], y - r.pose[1])
            if step < self.MOVE_EPSILON_M:
                return
            r.distance_m += step
        r.pose = (x, y)

    def event(self, *, sim: float, token: str) -> None:
        self.events.append((sim, token))

    def coverage(self, *, sim: float, wall: float, value: float) -> None:
        self.coverage_samples.append((sim, wall, float(value)))

    def done(self) -> bool:
        """The mission ended: nothing reachable left, and every robot settled
        on the final plan (so the last homeward legs have been driven)."""
        if not self.complete_seen or not self.plans:
            return False
        last = max(pid for pid, p in self.plans.items() if p.accepted)
        # A depleted robot never catches up on plan_id; don't wait for it.
        return all(
            r.mode in SETTLED and (r.plan_id >= last or r.mode == "depleted")
            for r in self.robots.values()
        )

    def accepted_plans(self) -> list[PlanEntry]:
        return [self.plans[k] for k in sorted(self.plans) if self.plans[k].accepted
                and self.plans[k].status]

    def churn_series(self) -> dict[int, tuple[float, int, int]]:
        """plan id -> (churn, shared open subareas, changed), vs the plan before."""
        out: dict[int, tuple[float, int, int]] = {}
        plans = [p for p in self.accepted_plans()
                 if p.robots_received >= set(self.robots)]
        for prev, cur in zip(plans, plans[1:]):
            shared = prev.open_ids() & cur.open_ids()
            changed = sum(1 for sid in shared if prev.owner(sid) != cur.owner(sid))
            out[cur.plan_id] = (changed / len(shared) if shared else 0.0,
                                len(shared), changed)
        return out

    def time_to(self, threshold: float) -> float | None:
        """Mission seconds until coverage first reached ``threshold``."""
        if self.mission_start is None:
            return None
        for sim, _, value in self.coverage_samples:
            if value >= threshold:
                return max(0.0, sim - self.mission_start)
        return None

    def plan_rows(self) -> list[dict]:
        # An accepted entry *is* the one in self.plans (plan_stats adopts any
        # placeholder's assignment), so route plans that arrived on either
        # side of their PlanStats are already counted on it.
        churn = self.churn_series()
        return [
            e.row(churn.get(e.plan_id) if e.accepted else None)
            for e in self.stats_rows
        ]

    def coverage_rows(self) -> list[dict]:
        start = self.mission_start
        return [
            {
                "sim_s": round(sim, 3),
                "mission_s": "" if start is None else round(sim - start, 3),
                "wall_s": round(wall, 3),
                "coverage": round(value, 4),
            }
            for sim, wall, value in self.coverage_samples
        ]

    def summary(
        self,
        *,
        base: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
        base_tolerance: float = 1.5,
        sim_elapsed: float = 0.0,
        wall_elapsed: float = 0.0,
    ) -> dict:
        solves = [e for e in self.stats_rows if e.is_solve]
        accepted = [e for e in solves if e.accepted]
        misses = [e for e in solves if e.status == "deadline_miss"]
        cycles = [e.cycle_wall_s for e in solves if e.cycle_wall_s is not None]
        lat = [_num(e.extra.get("trigger_latency_s")) for e in accepted]
        lat_sim = [_num(e.extra.get("trigger_latency_sim_s")) for e in accepted]
        churn = [c[0] for c in self.churn_series().values()]
        plans = self.accepted_plans()

        triggers: dict[str, int] = {}
        for e in accepted:
            for reason in e.extra.get("trigger_reasons", "").strip("'\"").split(","):
                kind = reason.split(":", 1)[0].strip()
                if kind:
                    triggers[kind] = triggers.get(kind, 0) + 1

        mission = None
        if self.mission_start is not None and self.mission_end is not None:
            mission = self.mission_end - self.mission_start
        span = None
        if self.mission_start is not None:
            # The run's span: to the end if it ended, else to the last thing
            # observed -- a coverage sample, or failing that the last plan.
            last = self.mission_end
            if last is None and self.coverage_samples:
                last = self.coverage_samples[-1][0]
            if last is None and plans:
                last = plans[-1].sim_s
            span = None if last is None else last - self.mission_start

        home = ""
        if base is not None:
            # A dict is one dock per robot; a pair is the shared base.
            docks = base if isinstance(base, dict) else {rid: base for rid in self.robots}
            home = all(
                r.pose is not None
                and math.hypot(r.pose[0] - docks[rid][0], r.pose[1] - docks[rid][1])
                <= base_tolerance
                for rid, r in self.robots.items()
            )

        interrupted = sum(p.interrupted for p in plans)
        changed = sum(p.target_changed for p in plans)
        kept = sum(1 for _, token in self.events if token.startswith("leg_kept:"))

        def rnd(v, n=4):
            return "" if v is None else round(v, n)

        return {
            "mission_s": rnd(mission, 2),
            "time_to_50_s": rnd(self.time_to(0.50), 2),
            "time_to_80_s": rnd(self.time_to(0.80), 2),
            "time_to_95_s": rnd(self.time_to(0.95), 2),
            "final_coverage": rnd(self.coverage_samples[-1][2] if self.coverage_samples else None),
            "plans_accepted": len(accepted),
            "solves": len(solves),
            "deadline_misses": len(misses),
            "deadline_miss_rate": rnd(len(misses) / len(solves) if solves else None),
            "refused": sum(1 for e in solves if not e.accepted and e.reject_reason == "invalid"),
            "errors": sum(1 for e in solves if e.status == "error"),
            "cycle_p50_s": rnd(percentile(cycles, 50)),
            "cycle_p95_s": rnd(percentile(cycles, 95)),
            "cycle_max_s": rnd(max(cycles) if cycles else None),
            "replan_rate_hz": rnd(
                (len(plans) - 1) / span if span and len(plans) > 1 else None
            ),
            "latency_p50_s": rnd(percentile([v for v in lat if v is not None], 50)),
            "latency_p95_s": rnd(percentile([v for v in lat if v is not None], 95)),
            "latency_sim_p50_s": rnd(percentile([v for v in lat_sim if v is not None], 50)),
            "latency_sim_p95_s": rnd(percentile([v for v in lat_sim if v is not None], 95)),
            "churn_mean": rnd(sum(churn) / len(churn) if churn else None),
            "churn_max": rnd(max(churn) if churn else None),
            "interrupted": interrupted,
            "target_changed": changed,
            "triggers": " ".join(f"{k}={v}" for k, v in sorted(triggers.items())),
            "distance_m": round(sum(r.distance_m for r in self.robots.values()), 3),
            "robot_distance_m": " ".join(
                f"{rid}={r.distance_m:.2f}" for rid, r in self.robots.items()
            ),
            "returned_to_base": home,
            "rtf": rnd(sim_elapsed / wall_elapsed if wall_elapsed > 0 else None, 3),
            "sim_s": round(sim_elapsed, 2),
            "wall_total_s": round(wall_elapsed, 2),
            "legs_kept": kept,
            "restarted": max(0, interrupted - changed - kept),
            "pinned_total": int(sum(_num(e.extra.get("pinned")) or 0 for e in accepted)),
        }
