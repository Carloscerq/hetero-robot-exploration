"""Price the next map in another process while the solve uses the last one.

:class:`BackgroundPricer` keeps a priced snapshot (a grid plus per-robot caches
complete for its base and representatives); the planner always builds on it.
:meth:`submit` hands over a new map, :meth:`poll` swaps the snapshot when done.

* A spawned process, not a thread: scipy holds the GIL during the search.
* The whole snapshot is swapped so grid and distances always agree.
* Only static nodes are priced ahead; robot poses are priced by the solve.
* Latest map wins: a newer submit replaces any waiting one.
"""

from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

from mrexp_core.fleet import Fleet
from mrexp_core.instance import InstanceConfig, PricingPlan, pricing_plan
from mrexp_core.observation import Pose
from mrexp_core.world.distances import Cell, DistanceCache
from mrexp_core.world.graph import GridGraph, dijkstra_fields, have_csgraph
from mrexp_core.world.grid import Grid

__all__ = ["PricedMap", "PricerStats", "BackgroundPricer", "compute_fields"]


def compute_fields(
    jobs: Sequence[tuple[np.ndarray, Sequence[Cell]]], resolution: float
) -> list[list[np.ndarray]]:
    """``[(mask, sources), ...]`` -> per job, one ``(h, w)`` field per source.
    Module-level so a spawned worker can unpickle it.
    """
    out = []
    for mask, sources in jobs:
        if not sources:
            out.append([])
            continue
        if have_csgraph():
            batch = GridGraph(mask).fields(list(sources), resolution)
        else:  # pragma: no cover - the container always has scipy
            batch = dijkstra_fields(mask, list(sources), resolution, backend="python")
        out.append([f.copy() for f in batch])
    return out


def _warm() -> bool:
    """Imported and ready: spawn + numpy + scipy happen here, not on a deadline."""
    return have_csgraph()


@dataclass(frozen=True)
class PricedMap:
    """A grid whose static-node fields are complete in ``caches``."""

    grid: Grid
    caches: Mapping[str, DistanceCache]
    revision: int
    """:meth:`BackgroundPricer.submit`'s counter for this grid."""
    submitted_at: float
    priced_at: float
    compute_s: float
    """Wall time from submit to install: what the background job cost."""
    fields_computed: int

    def lag_s(self, newest_submitted_at: float) -> float:
        """How much older this grid is than the newest one submitted."""
        return max(0.0, newest_submitted_at - self.submitted_at)


@dataclass
class PricerStats:
    submitted: int = 0
    unchanged: int = 0
    """Submits identical to the newest grid -- ignored, not re-priced."""
    coalesced: int = 0
    """Maps replaced while waiting -- never priced, by design."""
    jobs: int = 0
    installed: int = 0
    failures: int = 0
    inline_fallbacks: int = 0
    """Jobs computed on the caller's thread because no worker could be had."""
    last_error: str = ""

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


@dataclass
class _Job:
    revision: int
    grid: Grid
    submitted_at: float
    plan: PricingPlan
    staging: dict[str, DistanceCache]
    requests: list[tuple[str, list[Cell]]]
    future: Future | None = None
    result: list[np.ndarray] | None = None


@dataclass
class BackgroundPricer:
    """Keep a priced snapshot; price newer maps without blocking the caller.

    Not thread-safe: call from one thread. ``mode="inline"`` computes inside
    :meth:`submit`. Scripts using ``mode="process"`` need an
    ``if __name__ == "__main__":`` guard.
    """

    fleet: Fleet
    base: Pose
    config: InstanceConfig
    resolution: float
    robots: Sequence[str] | None = None
    """Robots to price for; ``None`` means the whole fleet."""
    mode: str = "process"
    max_fields: int = 128
    clock: Callable[[], float] = time.monotonic
    executor: Executor | None = None
    """Use this instead of spawning a worker (``mode="process"`` only), for tests."""

    stats: PricerStats = field(default_factory=PricerStats)
    _priced: PricedMap | None = field(default=None, repr=False)
    _running: _Job | None = field(default=None, repr=False)
    _pending: tuple[int, Grid, float] | None = field(default=None, repr=False)
    _revision: int = field(default=0, repr=False)
    _newest_at: float = field(default=0.0, repr=False)
    _newest_grid: Grid | None = field(default=None, repr=False)
    _executor: Executor | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in ("process", "inline"):
            raise ValueError(f"mode: {self.mode!r} (expected 'process' or 'inline')")
        self.robots = tuple(self.robots or self.fleet.ids)
        if self.mode == "process":
            self._ensure_executor()

    def submit(self, grid: Grid) -> int:
        """Price ``grid`` in the background. Returns its revision.

        If a job is running, ``grid`` waits (replacing any waiting grid). A grid
        identical to the newest one is not a new revision.
        """
        newest = self._newest_grid
        if (
            newest is not None
            and newest.geom == grid.geom
            and np.array_equal(newest.occupancy, grid.occupancy)
            and np.array_equal(newest.terrain, grid.terrain)
        ):
            self.stats.unchanged += 1
            return self._revision
        self._newest_grid = grid.copy()
        self._revision += 1
        now = self.clock()
        self._newest_at = now
        self.stats.submitted += 1
        if self._running is not None:
            if self._pending is not None:
                self.stats.coalesced += 1
            self._pending = (self._revision, grid.copy(), now)
        else:
            self._start(self._revision, grid.copy(), now)
        self.poll()  # inline: installs now; process: only if already done
        return self._revision

    def poll(self) -> bool:
        """Install a finished job, start a waiting one. ``True`` if installed."""
        installed = False
        while self._running is not None and self._done(self._running):
            job, self._running = self._running, None
            installed = self._install(job) or installed
            if self._pending is not None:
                rev, grid, at = self._pending
                self._pending = None
                self._start(rev, grid, at)
        return installed

    def snapshot(self, *, wait: bool = False, timeout: float | None = None) -> PricedMap | None:
        """The priced snapshot to solve on, or ``None`` before the first one.
        ``wait=True`` blocks only when there is no snapshot yet.
        """
        self.poll()
        if self._priced is None and wait and self._running is not None:
            job = self._running
            if job.future is not None:
                try:
                    job.future.result(timeout=timeout)
                except Exception:
                    pass  # _install records it
            self.poll()
        return self._priced

    @property
    def stale(self) -> bool:
        """A newer grid than the snapshot's is running or waiting."""
        return self._running is not None or self._pending is not None

    @property
    def newest_submitted_at(self) -> float:
        return self._newest_at

    def close(self) -> None:
        self._drop_executor()

    @staticmethod
    def _done(job: _Job) -> bool:
        return job.result is not None or (job.future is not None and job.future.done())

    def _start(self, revision: int, grid: Grid, submitted_at: float) -> None:
        plan = pricing_plan(grid, self.fleet, self.robots, self.base, config=self.config)
        staging: dict[str, DistanceCache] = {}
        requests: list[tuple[str, list[Cell]]] = []
        for rid in self.robots:
            if self._priced is not None and rid in self._priced.caches:
                cache = self._priced.caches[rid].fork()
            else:
                cache = DistanceCache(self.resolution, self.max_fields)
            staging[rid] = cache
            requests.append((rid, cache.missing(plan.masks[rid], plan.static_cells(rid))))

        job = _Job(revision, grid, submitted_at, plan, staging, requests)
        self.stats.jobs += 1
        payload = [(plan.masks[rid], cells) for rid, cells in requests]
        if self.mode == "inline" or not any(cells for _, cells in requests):
            job.result = compute_fields(payload, self.resolution)
        else:
            job.future = self._submit_or_inline(payload)
            if job.future is None:
                job.result = compute_fields(payload, self.resolution)
        self._running = job

    def _ensure_executor(self) -> Executor:
        if self._executor is None:
            if self.executor is not None:
                self._executor = self.executor
            else:
                self._executor = ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context("spawn")
                )
                self._executor.submit(_warm)  # pay spawn + imports now
        return self._executor

    def _submit_or_inline(self, payload) -> Future | None:
        """Submit to the worker; rebuild a broken pool once; else ``None`` (run inline)."""
        for _ in range(2):
            try:
                return self._ensure_executor().submit(
                    compute_fields, payload, self.resolution
                )
            except Exception as exc:  # BrokenProcessPool, RuntimeError on shutdown
                self.stats.failures += 1
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                self._drop_executor()
        self.stats.inline_fallbacks += 1
        return None

    def _drop_executor(self) -> None:
        if self._executor is not None and self.executor is None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        self._executor = None

    def _install(self, job: _Job) -> bool:
        try:
            results = job.result if job.result is not None else job.future.result()
        except Exception as exc:  # the worker died or raised
            self.stats.failures += 1
            self.stats.last_error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, BrokenProcessPool):
                self._drop_executor()  # the next job spawns a fresh worker
            return False
        computed = 0
        for (rid, cells), fields in zip(job.requests, results):
            if cells:
                job.staging[rid].insert(
                    job.plan.masks[rid], dict(zip(cells, fields)), copy=False
                )
                computed += len(cells)
        now = self.clock()
        self._priced = PricedMap(
            grid=job.grid,
            caches=job.staging,
            revision=job.revision,
            submitted_at=job.submitted_at,
            priced_at=now,
            compute_s=now - job.submitted_at,
            fields_computed=computed,
        )
        self.stats.installed += 1
        return True
