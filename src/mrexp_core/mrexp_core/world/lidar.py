"""The sensor model.

Both tiers reduce their lidar to a horizontal ring of ranges and call
:func:`reveal_from_ranges`. Beam count comes from the fleet YAML.

``method="exact"`` walks each beam with a DDA (the reference);
``method="fast"`` (default) samples beams at 1/3-cell spacing with numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from mrexp_core.world.grid import OCCUPIED, Grid, GridGeometry

Method = Literal["fast", "exact"]
_SAMPLES_PER_CELL = 3.0  # beam sampling density of the "fast" path


@dataclass(frozen=True)
class Observation:
    """One scan's worth of revealed cells, as ``(N, 2)`` ``[ix, iy]`` arrays."""

    free: np.ndarray
    hits: np.ndarray

    @property
    def cells(self) -> np.ndarray:
        return np.concatenate((self.free, self.hits)) if len(self) else _EMPTY

    def __len__(self) -> int:
        return int(self.free.shape[0] + self.hits.shape[0])

    def free_set(self) -> set[tuple[int, int]]:
        return {(int(a), int(b)) for a, b in self.free}

    def hit_set(self) -> set[tuple[int, int]]:
        return {(int(a), int(b)) for a, b in self.hits}

    def cell_set(self) -> set[tuple[int, int]]:
        return self.free_set() | self.hit_set()


_EMPTY = np.empty((0, 2), dtype=np.int32)


def _cells(flat: np.ndarray, width: int) -> np.ndarray:
    """Flat row-major indices -> ``(N, 2)`` ``[ix, iy]``."""
    if flat.size == 0:
        return _EMPTY
    iy, ix = np.divmod(flat.astype(np.int64), width)
    return np.stack((ix, iy), axis=1).astype(np.int32)


def beam_angles(n: int, yaw: float = 0.0) -> np.ndarray:
    """``n`` beams spanning a full turn, centred on ``yaw``. A 360° lidar."""
    if n <= 0:
        raise ValueError("a scan needs at least one beam")
    return yaw + np.linspace(-np.pi, np.pi, n, endpoint=False)


def ray_cells(
    geom: GridGeometry,
    x: float,
    y: float,
    angle: float,
    reach: float,
) -> list[tuple[int, int]]:
    """Every cell a beam of length ``reach`` passes through, near to far
    (Amanatides-Woo supercover).
    """
    res = geom.resolution
    cx, cy = float(np.cos(angle)), float(np.sin(angle))
    ix, iy = geom.world_to_cell(x, y)
    cells: list[tuple[int, int]] = []

    step_x = 1 if cx > 0 else (-1 if cx < 0 else 0)
    step_y = 1 if cy > 0 else (-1 if cy < 0 else 0)
    inf = float("inf")
    dt_x = abs(res / cx) if cx else inf
    dt_y = abs(res / cy) if cy else inf

    # Distance along the beam to the first vertical / horizontal cell boundary.
    if cx > 0:
        t_x = (geom.origin_x + (ix + 1) * res - x) / cx
    elif cx < 0:
        t_x = (geom.origin_x + ix * res - x) / cx
    else:
        t_x = inf
    if cy > 0:
        t_y = (geom.origin_y + (iy + 1) * res - y) / cy
    elif cy < 0:
        t_y = (geom.origin_y + iy * res - y) / cy
    else:
        t_y = inf

    t = 0.0
    while t <= reach:
        if not geom.in_bounds(ix, iy):
            break
        cells.append((ix, iy))
        if t_x < t_y:
            t = t_x
            t_x += dt_x
            ix += step_x
        elif t_y < t_x:
            t = t_y
            t_y += dt_y
            iy += step_y
        else:  # exact corner: both cells the beam touches
            t = t_x
            t_x += dt_x
            t_y += dt_y
            if geom.in_bounds(ix + step_x, iy):
                cells.append((ix + step_x, iy))
            ix += step_x
            iy += step_y
    return cells


def _beam_samples(
    geom: GridGeometry,
    pose: tuple[float, float, float],
    angles: np.ndarray,
    reach: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample every beam. Returns ``(flat_cell_index, valid_mask, t)``.

    ``flat_cell_index`` and ``valid_mask`` are ``(B, n)``; ``t`` is ``(n,)`` and
    holds the distance of each sample from the sensor.
    """
    x, y, _ = pose
    step = geom.resolution / _SAMPLES_PER_CELL
    far = float(np.max(reach)) if reach.size else 0.0
    n = int(np.ceil(far / step)) + 1
    t = np.arange(n, dtype=float) * step

    xs = x + np.cos(angles)[:, None] * t[None, :]
    ys = y + np.sin(angles)[:, None] * t[None, :]
    ix = np.floor((xs - geom.origin_x) / geom.resolution).astype(np.int64)
    iy = np.floor((ys - geom.origin_y) / geom.resolution).astype(np.int64)

    valid = (
        (t[None, :] <= reach[:, None])
        & (ix >= 0)
        & (ix < geom.width)
        & (iy >= 0)
        & (iy < geom.height)
    )
    np.clip(ix, 0, geom.width - 1, out=ix)
    np.clip(iy, 0, geom.height - 1, out=iy)
    return iy * geom.width + ix, valid, t


def cast_ray(
    truth: Grid,
    x: float,
    y: float,
    angle: float,
    max_range: float,
) -> float:
    """Range returned by one beam, or ``max_range`` if it hits nothing.

    Exact reference; the range is to the blocking cell's centre.
    """
    geom = truth.geom
    for ix, iy in ray_cells(geom, x, y, angle, max_range):
        if truth.occupancy[iy, ix] == OCCUPIED:
            cx, cy = geom.cell_to_world(ix, iy)
            return float(min(np.hypot(cx - x, cy - y), max_range))
    return float(max_range)


def scan(
    truth: Grid,
    pose: tuple[float, float, float],
    max_range: float,
    n_beams: int,
    range_min: float = 0.0,
    noise_stddev: float = 0.0,
    rng: np.random.Generator | None = None,
    method: Method = "fast",
) -> tuple[np.ndarray, np.ndarray]:
    """Tier-1 lidar: ``(angles, ranges)`` cast over the ground-truth grid.

    ``noise_stddev`` mirrors the SDF's ``<noise>``. Returns shorter than
    ``range_min`` become ``inf``.
    """
    x, y, yaw = pose
    angles = beam_angles(n_beams, yaw)

    if method == "exact":
        ranges = np.fromiter(
            (cast_ray(truth, x, y, a, max_range) for a in angles),
            dtype=float,
            count=len(angles),
        )
    else:
        flat, valid, t = _beam_samples(
            truth.geom, pose, angles, np.full(angles.shape, float(max_range))
        )
        blocked = (truth.occupancy.reshape(-1)[flat] == OCCUPIED) & valid
        any_hit = blocked.any(axis=1)
        first = np.argmax(blocked, axis=1)
        # Report the hit cell's centre distance, as cast_ray does.
        hit_flat = flat[np.arange(flat.shape[0]), first]
        hy, hx = np.divmod(hit_flat, truth.geom.width)
        cx = truth.geom.origin_x + (hx + 0.5) * truth.geom.resolution
        cy = truth.geom.origin_y + (hy + 0.5) * truth.geom.resolution
        ranges = np.where(any_hit, np.hypot(cx - x, cy - y), float(max_range))
        np.clip(ranges, 0.0, max_range, out=ranges)

    if noise_stddev > 0.0:
        rng = rng or np.random.default_rng()
        hit = ranges < max_range
        ranges[hit] = np.clip(
            ranges[hit] + rng.normal(0.0, noise_stddev, int(hit.sum())), 0.0, max_range
        )
    ranges[ranges < range_min] = np.inf
    return angles, ranges


def reveal_from_ranges(
    geom: GridGeometry,
    pose: tuple[float, float, float],
    angles: np.ndarray,
    ranges: np.ndarray,
    max_range: float,
    angles_are_absolute: bool = True,
    method: Method = "fast",
) -> Observation:
    """``(angles, ranges)`` -> the cells this observation makes known.

    Cells along a beam become free; a beam that returned short of ``max_range``
    marks its endpoint occupied. ``inf``/``nan`` beams only clear space.
    Use ``angles_are_absolute=False`` for a ``LaserScan``.
    """
    x, y, yaw = pose
    angles = np.asarray(angles, dtype=float)
    ranges = np.asarray(ranges, dtype=float)
    if angles.shape != ranges.shape:
        raise ValueError(
            f"angles {angles.shape} and ranges {ranges.shape} must have one entry per beam"
        )
    if angles.ndim != 1:
        raise ValueError("angles and ranges must be one-dimensional")
    if not angles_are_absolute:
        angles = angles + yaw

    finite = np.isfinite(ranges)
    reach = np.where(finite, np.minimum(ranges, max_range), float(max_range))
    is_hit = finite & (ranges < max_range)

    # Hit cells: wherever each hit beam's endpoint falls.
    hx = x + reach[is_hit] * np.cos(angles[is_hit])
    hy = y + reach[is_hit] * np.sin(angles[is_hit])
    hix = np.clip(
        np.floor((hx - geom.origin_x) / geom.resolution).astype(np.int64), 0, geom.width - 1
    )
    hiy = np.clip(
        np.floor((hy - geom.origin_y) / geom.resolution).astype(np.int64), 0, geom.height - 1
    )
    hit_flat = np.unique(hiy * geom.width + hix)

    if method == "exact":
        free: set[int] = set()
        for angle, r in zip(angles, reach):
            for bx, by in ray_cells(geom, x, y, float(angle), float(r)):
                free.add(by * geom.width + bx)
        free_flat = np.fromiter(free, dtype=np.int64, count=len(free))
    else:
        flat, valid, _ = _beam_samples(geom, pose, angles, reach)
        free_flat = np.unique(flat[valid])

    free_flat = np.setdiff1d(free_flat, hit_flat, assume_unique=False)
    return Observation(free=_cells(free_flat, geom.width), hits=_cells(hit_flat, geom.width))


def observe(
    truth: Grid,
    known: Grid,
    pose: tuple[float, float, float],
    max_range: float,
    n_beams: int,
    range_min: float = 0.0,
    noise_stddev: float = 0.0,
    rng: np.random.Generator | None = None,
    method: Method = "fast",
) -> tuple[Observation, int]:
    """Tier-1 one-step sensing: cast, convert, write into ``known``.

    Returns the observation and the count of newly learned cells. Occupancy is
    copied from ``truth``.
    """
    angles, ranges = scan(
        truth, pose, max_range, n_beams, range_min, noise_stddev, rng, method=method
    )
    obs = reveal_from_ranges(
        truth.geom, pose, angles, ranges, max_range=max_range, method=method
    )
    learned = known.reveal(obs.cells, truth)
    return obs, learned


def visible_cells(
    truth: Grid,
    pose: tuple[float, float, float],
    max_range: float,
    n_beams: int,
    method: Method = "fast",
) -> Observation:
    """Noise-free visibility from ``pose``, for tests."""
    angles, ranges = scan(truth, pose, max_range, n_beams, method=method)
    return reveal_from_ranges(
        truth.geom, pose, angles, ranges, max_range=max_range, method=method
    )
