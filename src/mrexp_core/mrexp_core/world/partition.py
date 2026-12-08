"""Subareas: ``H``, ``u_h``, each subarea's tag and its representative pose.

* Regular blocks; ids come from block position, so they are stable across replans.
* Every block with at least ``min_unknown_cells`` unknown cells is a subarea,
  so ``Σ_h u_h == grid.unknown_mask().sum()`` by default.
* One tag per subarea: the dominant tag over its non-occupied cells.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from mrexp_core.world.graph import dilate
from mrexp_core.world.grid import Grid
from mrexp_core.world.terrain import TERRAIN_CODES, terrain_name

__all__ = ["Subarea", "PartitionConfig", "partition", "by_id", "total_unknown"]


@dataclass(frozen=True)
class PartitionConfig:
    """Knobs. Defaults suit 20 x 20 m worlds at 0.1 m."""

    block_m: float = 4.0
    """Block edge in metres, so the subarea count doesn't depend on resolution."""

    min_unknown_cells: int = 1
    """A block is a task only if it has this many unknown cells."""

    clearance_m: float = 0.0
    """Clearance the representative should preferably have; normally the
    largest inscribed radius in the fleet.
    """

    require_frontier: bool = False
    """Keep only blocks holding a frontier cell (unknown and 8-adjacent to free).
    Drops unknown pockets sealed behind walls.
    """

    def block_cells(self, resolution: float) -> int:
        return max(1, int(round(self.block_m / resolution)))

    def clearance_cells(self, resolution: float) -> int:
        return max(0, int(math.ceil(self.clearance_m / resolution - 1e-9)))


@dataclass(frozen=True)
class Subarea:
    """One ``h ∈ H``: a block of world with unexplored area in it."""

    id: int
    """``by * blocks_x + bx``. Stable for a given (geometry, ``block_m``)."""

    block: tuple[int, int]
    """``(bx, by)`` block index, for debugging and for viz overlays."""

    cells: tuple[int, int, int, int]
    """``(ix0, iy0, ix1, iy1)`` inclusive cell bounds of the block."""

    rep_cell: tuple[int, int]
    """The node the distance matrix routes to: ``(ix, iy)``."""

    rep_pose: tuple[float, float]
    """``rep_cell`` as a metric ``(x, y)``."""

    unknown_cells: int
    """``u_h``, in cells. Metric area is :attr:`unknown_area`."""

    standable_cells: int
    """Non-occupied cells in the block: free or unknown."""

    tag: str
    """The one tag ``a_rh`` is evaluated against."""

    tags: frozenset[str] = field(default_factory=frozenset)
    """Every tag present on the block's non-occupied cells, ``tag`` included."""

    resolution: float = 0.1

    origin: tuple[float, float] = (0.0, 0.0)
    """The grid's metric origin, so :attr:`bounds_m` is right on a SLAM map."""

    @property
    def cell_slice(self) -> tuple[slice, slice]:
        """``(y_slice, x_slice)``, ready to index a grid array."""
        ix0, iy0, ix1, iy1 = self.cells
        return (slice(iy0, iy1 + 1), slice(ix0, ix1 + 1))

    @property
    def unknown_area(self) -> float:
        """``u_h · res²`` in m²."""
        return self.unknown_cells * self.resolution * self.resolution

    @property
    def bounds_m(self) -> tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)`` of the block, for viz and for rects."""
        ix0, iy0, ix1, iy1 = self.cells
        res = self.resolution
        ox, oy = self.origin
        return (
            ox + ix0 * res,
            oy + iy0 * res,
            ox + (ix1 + 1) * res,
            oy + (iy1 + 1) * res,
        )

    @property
    def is_mixed_terrain(self) -> bool:
        """True when :attr:`tag` is a reduction of more than one tag."""
        return len(self.tags) > 1


def partition(grid: Grid, config: PartitionConfig | None = None) -> list[Subarea]:
    """Build ``H`` from the current map. Deterministic, sorted by id."""
    cfg = config or PartitionConfig()
    res = grid.resolution
    step = cfg.block_cells(res)

    unknown = grid.unknown_mask()
    standable = ~grid.occupied_mask()
    clearance = _clearance_map(grid.occupied_mask(), cfg.clearance_cells(res))
    frontier = unknown & dilate(grid.free_mask(), 1) if cfg.require_frontier else None

    blocks_x = max(1, math.ceil(grid.width / step))
    blocks_y = max(1, math.ceil(grid.height / step))

    out: list[Subarea] = []
    for by in range(blocks_y):
        iy0 = by * step
        iy1 = min(iy0 + step, grid.height) - 1
        for bx in range(blocks_x):
            ix0 = bx * step
            ix1 = min(ix0 + step, grid.width) - 1
            ys, xs = slice(iy0, iy1 + 1), slice(ix0, ix1 + 1)

            u_h = int(unknown[ys, xs].sum())
            if u_h < cfg.min_unknown_cells:
                continue
            if frontier is not None and not frontier[ys, xs].any():
                continue

            stand = standable[ys, xs]
            tag, tags = _tags(grid.terrain[ys, xs], stand)
            rep = _representative(
                stand=stand,
                tag_ok=grid.terrain[ys, xs] == TERRAIN_CODES[tag],
                clearance=clearance[ys, xs],
                unknown=unknown[ys, xs],
                origin=(ix0, iy0),
            )
            out.append(
                Subarea(
                    id=by * blocks_x + bx,
                    block=(bx, by),
                    cells=(ix0, iy0, ix1, iy1),
                    rep_cell=rep,
                    rep_pose=grid.geom.cell_to_world(*rep),
                    unknown_cells=u_h,
                    standable_cells=int(stand.sum()),
                    tag=tag,
                    tags=tags,
                    resolution=res,
                    origin=(grid.geom.origin_x, grid.geom.origin_y),
                )
            )
    return out


def by_id(subareas: Iterable[Subarea]) -> dict[int, Subarea]:
    """Lookup for the solvers, which index ``y_rh`` and ``z_h`` by id."""
    return {h.id: h for h in subareas}


def total_unknown(subareas: Iterable[Subarea]) -> int:
    """``Σ_h u_h``. Equals ``grid.unknown_mask().sum()`` under the defaults."""
    return sum(h.unknown_cells for h in subareas)


def _clearance_map(blocked: np.ndarray, levels: int) -> np.ndarray:
    """Per-cell clearance in cells, saturating at ``levels``. Outside the grid
    counts as blocked.
    """
    out = np.zeros(blocked.shape, dtype=np.int16)
    if levels <= 0:
        return out
    padded = np.ones((blocked.shape[0] + 2 * levels, blocked.shape[1] + 2 * levels), bool)
    padded[levels:-levels, levels:-levels] = blocked
    for radius in range(1, levels + 1):
        grown = dilate(padded, radius)[levels:-levels, levels:-levels]
        out += (~grown).astype(np.int16)
    return out


def _tags(terrain: np.ndarray, standable: np.ndarray) -> tuple[str, frozenset[str]]:
    """Dominant tag over the non-occupied cells, plus every tag present.
    Ties go to the lower terrain code.
    """
    codes = terrain[standable] if standable.any() else terrain.reshape(-1)
    counts = np.bincount(codes.astype(np.intp), minlength=len(TERRAIN_CODES))
    dominant = terrain_name(int(np.argmax(counts)))
    present = frozenset(terrain_name(int(c)) for c in np.flatnonzero(counts))
    return dominant, present


def _representative(
    stand: np.ndarray,
    tag_ok: np.ndarray,
    clearance: np.ndarray,
    unknown: np.ndarray,
    origin: tuple[int, int],
) -> tuple[int, int]:
    """Pick the block's node: standable on the block's own tag, then maximum
    clearance, then nearest the centroid of the unknown cells.
    """
    candidates = stand & tag_ok
    if not candidates.any():  # a block whose only standable cells are off-tag
        candidates = stand
    if not candidates.any():  # wholly occupied: only reachable via min_unknown_cells=0
        candidates = np.ones_like(stand)
    best = int(clearance[candidates].max())
    sel = candidates & (clearance == best)

    iys, ixs = np.nonzero(sel)
    cy, cx = _centroid(unknown if unknown.any() else sel)
    d2 = (ixs - cx) ** 2 + (iys - cy) ** 2
    pick = int(np.lexsort((ixs, iys, d2))[0])  # d2, then y, then x: deterministic
    return (origin[0] + int(ixs[pick]), origin[1] + int(iys[pick]))


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    iys, ixs = np.nonzero(mask)
    return (float(iys.mean()), float(ixs.mean()))
