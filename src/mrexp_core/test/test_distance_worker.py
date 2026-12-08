"""The background pricer: the solve keeps the last priced map, never waits.

Most tests use a hand-cranked executor; two spawn the real worker process.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future

import numpy as np
import pytest

from mrexp_core import instance as inst
from mrexp_core.fleet import Fleet, RobotSpec
from mrexp_core.observation import RobotObs
from mrexp_core.world import graph
from mrexp_core.world.distance_worker import BackgroundPricer, compute_fields
from mrexp_core.world.distances import DistanceCache
from mrexp_core.world.grid import OCCUPIED, UNKNOWN, Grid
from mrexp_core.world.partition import PartitionConfig
from mrexp_core.world.world_spec import WorldSpec

CONFIG = inst.InstanceConfig(partition=PartitionConfig(block_m=4.0))


class ManualExecutor:
    """Futures that complete only when the test says so."""

    def __init__(self) -> None:
        self.calls: list[tuple[Future, object, tuple]] = []

    def submit(self, fn, *args):
        fut: Future = Future()
        self.calls.append((fut, fn, args))
        return fut

    def finish(self, raise_exc: Exception | None = None) -> None:
        calls, self.calls = self.calls, []
        for fut, fn, args in calls:
            if raise_exc is not None:
                fut.set_exception(raise_exc)
            else:
                fut.set_result(fn(*args))

    def shutdown(self, **_):
        pass


def obs(rid: str, pose) -> RobotObs:
    spec = RobotSpec.load(rid)
    return RobotObs(id=rid, spec_name=rid, pose=pose, energy_remaining=spec.energy_capacity)


@pytest.fixture(scope="module")
def world():
    ws = WorldSpec.load("world_a")
    truth = ws.to_grid()
    grid = truth.blank_like()
    grid.occupancy[truth.occupied_mask()] = OCCUPIED
    return ws, grid


@pytest.fixture(scope="module")
def fleet() -> Fleet:
    return Fleet.load("hetero")


@pytest.fixture(scope="module")
def states():
    return {"husky": obs("husky", (3.0, 1.5, 0.0)), "turtlebot": obs("turtlebot", (1.5, 3.0, 0.0))}


def pricer(ws, fleet, **kw) -> BackgroundPricer:
    return BackgroundPricer(fleet, tuple(ws.base), CONFIG, ws.resolution, **kw)


def with_wall(grid: Grid, x: float, y: float) -> Grid:
    """A new wall in open space: removes cells from every robot's mask."""
    out = grid.copy()
    out.set_rect(x, y, x + 0.5, y + 0.5, value=OCCUPIED)
    return out


def test_a_priced_snapshot_leaves_only_the_poses_to_compute(world, fleet, states):
    """The point: after pricing, the solve's build computes one field per robot."""
    ws, grid = world
    p = pricer(ws, fleet, mode="inline")
    p.submit(grid)
    snap = p.snapshot()
    assert snap is not None and snap.revision == 1 and not p.stale

    before = {rid: c.stats.misses for rid, c in snap.caches.items()}
    built = inst.build(snap.grid, fleet, states, ws.base, config=CONFIG, caches=snap.caches)
    for rid, cache in snap.caches.items():
        assert cache.stats.misses - before[rid] == 1, rid  # its own pose only

    ref = inst.build(grid, fleet, states, ws.base, config=CONFIG)
    np.testing.assert_allclose(built.d, ref.d, rtol=1e-12)
    assert np.array_equal(built.a, ref.a)


def test_the_solve_keeps_the_old_snapshot_while_the_new_map_prices(world, fleet):
    ws, grid = world
    ex = ManualExecutor()
    p = pricer(ws, fleet, executor=ex)
    p.submit(grid)
    assert p.snapshot() is None  # nothing priced yet
    ex.finish()
    first = p.snapshot()
    assert first.revision == 1

    newer = with_wall(grid, 10.0, 8.0)
    p.submit(newer)
    assert p.stale
    assert p.snapshot() is first  # the solve's map is unchanged ...
    assert np.array_equal(p.snapshot().grid.occupancy, grid.occupancy)

    ex.finish()
    second = p.snapshot()  # ... until the job is installed
    assert second.revision == 2 and not p.stale
    assert np.array_equal(second.grid.occupancy, newer.occupancy)


def test_latest_map_wins_while_a_job_runs(world, fleet):
    ws, grid = world
    ex = ManualExecutor()
    p = pricer(ws, fleet, executor=ex)
    p.submit(grid)
    for i in range(3):
        p.submit(with_wall(grid, 8.0 + i, 8.0))  # revisions 2, 3, 4
    assert p.stats.coalesced == 2
    ex.finish()           # installs rev 1, starts rev 4
    assert p.snapshot().revision == 1
    assert len(ex.calls) == 1
    ex.finish()
    assert p.snapshot().revision == 4
    assert p.stats.jobs == 2 and p.stats.installed == 2


def test_the_running_snapshot_is_not_touched_by_the_job(world, fleet):
    """Forks share fields but not dicts: syncing the staging cache onto the new
    mask must not drop anything from the cache the solve is reading."""
    ws, grid = world
    ex = ManualExecutor()
    p = pricer(ws, fleet, executor=ex)
    p.submit(grid)
    ex.finish()
    snap = p.snapshot()
    held = {rid: c.fields_held for rid, c in snap.caches.items()}
    masks = {rid: c._mask.copy() for rid, c in snap.caches.items()}

    p.submit(with_wall(grid, 10.0, 8.0))  # staging invalidates its fields here
    for rid, cache in snap.caches.items():
        assert cache.fields_held == held[rid]
        assert np.array_equal(cache._mask, masks[rid])


def test_stored_fields_are_read_only(world, fleet):
    ws, grid = world
    p = pricer(ws, fleet, mode="inline")
    p.submit(grid)
    cache = next(iter(p.snapshot().caches.values()))
    field = next(iter(cache._fields.values()))
    with pytest.raises(ValueError):
        field[0, 0] = 1.0


def test_an_unchanged_mask_reprices_almost_nothing(world, fleet):
    """unknown -> free leaves every optimistic mask as it was; only the
    representatives that moved need new fields."""
    ws, grid = world
    p = pricer(ws, fleet, mode="inline")
    p.submit(grid)
    first = p.snapshot().fields_computed
    explored = grid.copy()
    explored.occupancy[20:40, 20:40][explored.occupancy[20:40, 20:40] == UNKNOWN] = 0
    p.submit(explored)
    assert p.snapshot().fields_computed < first / 4


def test_a_failed_job_keeps_the_previous_snapshot(world, fleet):
    ws, grid = world
    ex = ManualExecutor()
    p = pricer(ws, fleet, executor=ex)
    p.submit(grid)
    ex.finish()
    first = p.snapshot()
    p.submit(with_wall(grid, 10.0, 8.0))
    ex.finish(raise_exc=RuntimeError("worker died"))
    assert p.snapshot() is first
    assert p.stats.failures == 1 and "worker died" in p.stats.last_error
    assert not p.stale


class BrokenExecutor(ManualExecutor):
    def submit(self, fn, *args):
        raise RuntimeError("cannot schedule new futures after shutdown")


def test_an_unusable_worker_falls_back_to_pricing_inline(world, fleet):
    """A dead pool must not stop the planner receiving maps."""
    ws, grid = world
    p = pricer(ws, fleet, executor=BrokenExecutor())
    p.submit(grid)
    snap = p.snapshot()
    assert snap is not None and snap.revision == 1
    assert p.stats.inline_fallbacks == 1 and p.stats.failures == 2


def test_an_identical_map_is_not_a_new_revision(world, fleet):
    """map_merge republishes every period; an unchanged map is not news."""
    ws, grid = world
    ex = ManualExecutor()
    p = pricer(ws, fleet, executor=ex)
    assert p.submit(grid) == 1
    assert p.submit(grid.copy()) == 1
    assert p.stats.unchanged == 1 and p.stats.submitted == 1
    assert len(ex.calls) == 1


def test_lag_reports_how_old_the_solved_map_is(world, fleet):
    ws, grid = world
    now = [100.0]
    ex = ManualExecutor()
    p = pricer(ws, fleet, executor=ex, clock=lambda: now[0])
    p.submit(grid)
    ex.finish()
    now[0] = 101.5
    p.submit(with_wall(grid, 10.0, 8.0))
    snap = p.snapshot()
    assert snap.lag_s(p.newest_submitted_at) == pytest.approx(1.5)
    now[0] = 101.9
    ex.finish()
    snap = p.snapshot()
    assert snap.lag_s(p.newest_submitted_at) == 0.0
    assert snap.compute_s == pytest.approx(0.4)


needs_scipy = pytest.mark.skipif(not graph.have_csgraph(), reason="scipy absent")


@needs_scipy
def test_the_worker_process_returns_the_local_fields(world, fleet):
    ws, grid = world
    p = pricer(ws, fleet, mode="process")
    try:
        p.submit(grid)
        snap = p.snapshot(wait=True, timeout=60)
        assert snap is not None, p.stats.last_error
        plan = inst.pricing_plan(grid, fleet, fleet.ids, ws.base, config=CONFIG)
        for rid in fleet.ids:
            cells = plan.static_cells(rid)
            local = compute_fields([(plan.masks[rid], cells)], ws.resolution)[0]
            cache = snap.caches[rid]
            for cell, ref in zip(cells, local):
                assert np.array_equal(cache._fields[cell], ref), (rid, cell)
    finally:
        p.close()


@needs_scipy
def test_the_main_thread_keeps_running_while_the_worker_prices(fleet):
    """Why a process: a thread running scipy left the main thread 1 % of its
    throughput. Here the main thread must keep most of it -- the bound is loose
    because the host also runs whatever else the machine is doing."""
    ws = WorldSpec.load("world_c")
    grid = ws.to_grid().blank_like()
    config = inst.InstanceConfig(partition=PartitionConfig(block_m=2.0))
    p = BackgroundPricer(fleet, tuple(ws.base), config, ws.resolution, mode="process")
    try:
        warm = Grid(grid.geom, grid.occupancy.copy(), grid.terrain.copy())
        p.submit(warm)
        assert p.snapshot(wait=True, timeout=60) is not None

        def spin(seconds: float) -> float:
            """Iterations per second of a pure-Python loop -- the ALNS's shape."""
            n, t0 = 0, time.perf_counter()
            while (elapsed := time.perf_counter() - t0) < seconds:
                for _ in range(1000):
                    n += 1
            return n / elapsed

        solo = spin(0.3)
        p.submit(with_wall(grid, 10.0, 10.0))  # ~0.8 s of fields, 2 robots
        during = spin(0.3)  # entirely inside the job's compute phase
        assert p.stale, "the job finished inside the window; nothing was measured"
        share = during / solo
        print(f"\nmain thread kept {share:.0%} of its solo rate during a job")
        assert share > 0.5, share
        assert p.snapshot(wait=False) is not None
        t0 = time.perf_counter()
        while p.stale and time.perf_counter() - t0 < 30:
            p.poll()
            time.sleep(0.005)  # a node's executor idles between callbacks
        assert not p.stale, p.stats.last_error
    finally:
        p.close()
