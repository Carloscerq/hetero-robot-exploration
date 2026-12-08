"""Occupancy grid + terrain tags, in the ROS ``nav_msgs/OccupancyGrid`` layout.

Row-major ``[y, x]``, origin at the bottom-left corner.

* ``occupancy`` int8: ``UNKNOWN`` (-1), ``FREE`` (0), ``OCCUPIED`` (100).
* ``terrain``   uint8: ground-truth tag codes, never sensed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence

import numpy as np

from mrexp_core.world.terrain import FLAT, terrain_code, terrain_name

UNKNOWN = -1
FREE = 0
OCCUPIED = 100

#: Relative tolerance for "the same resolution": ``OccupancyGrid`` sends it as
# float32.
RES_REL_TOL = 1e-6


@dataclass(frozen=True)
class GridGeometry:
    """Cell <-> metric mapping."""

    width: int           # cells along x
    height: int          # cells along y
    resolution: float    # m / cell
    origin_x: float = 0.0  # metric position of cell (0, 0)'s lower-left corner
    origin_y: float = 0.0

    @property
    def shape(self) -> tuple[int, int]:
        """numpy shape, ``(height, width)`` -- i.e. ``[y, x]``, as in ROS."""
        return (self.height, self.width)

    @property
    def size_m(self) -> tuple[float, float]:
        return (self.width * self.resolution, self.height * self.resolution)

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Metric -> ``(ix, iy)``. Not bounds-checked; see :meth:`in_bounds`."""
        return (
            int(np.floor((x - self.origin_x) / self.resolution)),
            int(np.floor((y - self.origin_y) / self.resolution)),
        )

    def cell_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        """``(ix, iy)`` -> the metric centre of that cell."""
        return (
            self.origin_x + (ix + 0.5) * self.resolution,
            self.origin_y + (iy + 0.5) * self.resolution,
        )

    def same_lattice(self, other: "GridGeometry", rel_tol: float = RES_REL_TOL) -> bool:
        """Same cells, allowing for ``OccupancyGrid``'s float32 resolution."""
        res = self.resolution
        return (
            self.width == other.width
            and self.height == other.height
            and math.isclose(res, other.resolution, rel_tol=rel_tol)
            and abs(self.origin_x - other.origin_x) <= rel_tol * max(res, 1.0)
            and abs(self.origin_y - other.origin_y) <= rel_tol * max(res, 1.0)
        )

    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.width and 0 <= iy < self.height

    def clip(self, ix: int, iy: int) -> tuple[int, int]:
        return (
            int(min(max(ix, 0), self.width - 1)),
            int(min(max(iy, 0), self.height - 1)),
        )

    def cells_in_rect(
        self, xmin: float, ymin: float, xmax: float, ymax: float
    ) -> tuple[slice, slice]:
        """Metric rect -> ``(y_slice, x_slice)`` ready to index a grid.

        A cell belongs to the rect when its centre lies inside it.
        """
        ix0 = math.ceil((xmin - self.origin_x) / self.resolution - 0.5)
        iy0 = math.ceil((ymin - self.origin_y) / self.resolution - 0.5)
        ix1 = math.ceil((xmax - self.origin_x) / self.resolution - 0.5) - 1
        iy1 = math.ceil((ymax - self.origin_y) / self.resolution - 0.5) - 1
        ix0, iy0 = self.clip(ix0, iy0)
        ix1, iy1 = self.clip(ix1, iy1)
        return (slice(iy0, iy1 + 1), slice(ix0, ix1 + 1))


@dataclass
class Grid:
    """An occupancy grid with ground-truth terrain tags."""

    geom: GridGeometry
    occupancy: np.ndarray = field(default=None)  # type: ignore[assignment]
    terrain: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.occupancy is None:
            self.occupancy = np.full(self.geom.shape, UNKNOWN, dtype=np.int8)
        if self.terrain is None:
            self.terrain = np.full(self.geom.shape, terrain_code(FLAT), dtype=np.uint8)
        self.occupancy = np.asarray(self.occupancy, dtype=np.int8)
        self.terrain = np.asarray(self.terrain, dtype=np.uint8)
        for name, arr in (("occupancy", self.occupancy), ("terrain", self.terrain)):
            if arr.shape != self.geom.shape:
                raise ValueError(
                    f"{name} shape {arr.shape} != geometry shape {self.geom.shape}"
                )

    @classmethod
    def unknown(cls, geom: GridGeometry) -> "Grid":
        """A fully unexplored grid -- what a robot starts a mission with."""
        return cls(geom=geom)

    def copy(self) -> "Grid":
        return Grid(self.geom, self.occupancy.copy(), self.terrain.copy())

    def blank_like(self) -> "Grid":
        """Unknown occupancy, *same* terrain: the sensed view of this world."""
        return Grid(
            self.geom,
            np.full(self.geom.shape, UNKNOWN, dtype=np.int8),
            self.terrain.copy(),
        )

    @property
    def width(self) -> int:
        return self.geom.width

    @property
    def height(self) -> int:
        return self.geom.height

    @property
    def resolution(self) -> float:
        return self.geom.resolution

    def value_at(self, x: float, y: float) -> int:
        ix, iy = self.geom.world_to_cell(x, y)
        if not self.geom.in_bounds(ix, iy):
            return OCCUPIED  # outside the world behaves like a wall
        return int(self.occupancy[iy, ix])

    def terrain_at(self, x: float, y: float) -> str:
        ix, iy = self.geom.world_to_cell(x, y)
        if not self.geom.in_bounds(ix, iy):
            return FLAT
        return terrain_name(int(self.terrain[iy, ix]))

    def is_free(self, ix: int, iy: int) -> bool:
        return self.geom.in_bounds(ix, iy) and self.occupancy[iy, ix] == FREE

    def known_mask(self) -> np.ndarray:
        return self.occupancy != UNKNOWN

    def unknown_mask(self) -> np.ndarray:
        return self.occupancy == UNKNOWN

    def free_mask(self) -> np.ndarray:
        return self.occupancy == FREE

    def occupied_mask(self) -> np.ndarray:
        return self.occupancy == OCCUPIED

    def terrain_mask_array(self, tags: Iterable[str]) -> np.ndarray:
        """Boolean array: cells whose terrain tag is in ``tags``."""
        codes = {terrain_code(t) for t in tags}
        out = np.zeros(self.geom.shape, dtype=bool)
        for code in codes:
            out |= self.terrain == code
        return out

    def coverage(self, denominator: "Grid | None" = None) -> float:
        """Fraction of the knowable area already known.

        With ``denominator`` (the ground-truth grid), measured against observable free
        cells.
        """
        if denominator is None:
            total = self.occupancy.size
            return float(self.known_mask().sum() / total) if total else 0.0
        reachable = denominator.free_mask()
        total = int(reachable.sum())
        if total == 0:
            return 1.0
        return float((reachable & self.known_mask()).sum() / total)

    def unknown_count_in_rect(
        self, xmin: float, ymin: float, xmax: float, ymax: float
    ) -> int:
        """``u_h`` for a rectangular subarea."""
        ys, xs = self.geom.cells_in_rect(xmin, ymin, xmax, ymax)
        return int(self.unknown_mask()[ys, xs].sum())

    def set_rect(
        self,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        value: int | None = None,
        tag: str | None = None,
    ) -> None:
        ys, xs = self.geom.cells_in_rect(xmin, ymin, xmax, ymax)
        if value is not None:
            self.occupancy[ys, xs] = value
        if tag is not None:
            self.terrain[ys, xs] = terrain_code(tag)

    def reveal(self, cells: Sequence[tuple[int, int]], truth: "Grid") -> int:
        """Copy ``truth``'s occupancy into ``cells``. Returns newly-known count."""
        if not len(cells):
            return 0
        idx = np.asarray(cells, dtype=np.intp)
        ix, iy = idx[:, 0], idx[:, 1]
        keep = (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)
        ix, iy = ix[keep], iy[keep]
        was_unknown = int((self.occupancy[iy, ix] == UNKNOWN).sum())
        self.occupancy[iy, ix] = truth.occupancy[iy, ix]
        return was_unknown

    def merge_from(self, other: "Grid") -> int:
        """Merge another robot's map in. Known beats unknown; where both are known,
        ``other`` wins. Returns the number of cells learned.
        """
        if other.geom != self.geom:
            raise ValueError("cannot merge grids with different geometry")
        incoming = other.known_mask()
        learned = int((incoming & self.unknown_mask()).sum())
        self.occupancy[incoming] = other.occupancy[incoming]
        return learned

    def reprojected(self, geom: GridGeometry) -> "Grid":
        """This grid's occupancy on another lattice in the same frame.

        Each target cell takes the source cell under its centre; cells outside are
        ``UNKNOWN``. Same resolution required. Terrain is not carried.
        """
        if not math.isclose(geom.resolution, self.resolution, rel_tol=RES_REL_TOL):
            raise ValueError(
                f"reprojected: resolution {self.resolution} != target "
                f"{geom.resolution}; regenerate the stale config rather than resample"
            )
        if geom.same_lattice(self.geom):
            return Grid(geom, self.occupancy.copy())  # and adopt the exact geometry
        res = geom.resolution
        # The epsilon keeps lattice-aligned shifts exact.
        cx = geom.origin_x + (np.arange(geom.width) + 0.5) * res
        cy = geom.origin_y + (np.arange(geom.height) + 0.5) * res
        sx = np.floor((cx - self.geom.origin_x) / res + 1e-9).astype(np.intp)
        sy = np.floor((cy - self.geom.origin_y) / res + 1e-9).astype(np.intp)
        okx = (sx >= 0) & (sx < self.width)
        oky = (sy >= 0) & (sy < self.height)
        out = np.full(geom.shape, UNKNOWN, dtype=np.int8)
        if okx.any() and oky.any():
            out[np.ix_(oky, okx)] = self.occupancy[np.ix_(sy[oky], sx[okx])]
        return Grid(geom, out)

    def to_ros_data(self) -> list[int]:
        """Row-major ``int8`` list for ``nav_msgs/OccupancyGrid.data``."""
        return self.occupancy.reshape(-1).tolist()

    @classmethod
    def from_ros_data(
        cls,
        data: Sequence[int],
        width: int,
        height: int,
        resolution: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        terrain: np.ndarray | None = None,
    ) -> "Grid":
        """Wrap a ``nav_msgs/OccupancyGrid`` payload. Values above ``50`` are occupied."""
        geom = GridGeometry(width, height, resolution, origin_x, origin_y)
        raw = np.asarray(data, dtype=np.int16).reshape(geom.shape)
        occ = np.full(geom.shape, UNKNOWN, dtype=np.int8)
        known = raw >= 0
        occ[known & (raw > 50)] = OCCUPIED
        occ[known & (raw <= 50)] = FREE
        return cls(geom, occ, terrain)

    def ascii(self, marks: dict[tuple[int, int], str] | None = None) -> str:
        """Render for eyeballing a world or a run. ``marks`` is ``(ix, iy) -> ch``.

        ``#`` occupied · ``.`` free · ``?`` unknown; free cells carry their
        terrain tag instead where tagged: ``n`` narrow, ``r`` rough.
        """
        marks = marks or {}
        rows: list[str] = []
        for iy in range(self.height - 1, -1, -1):  # +y up, like the metric frame
            row: list[str] = []
            for ix in range(self.width):
                if (ix, iy) in marks:
                    row.append(marks[(ix, iy)])
                    continue
                occ = self.occupancy[iy, ix]
                if occ == OCCUPIED:
                    row.append("#")
                elif occ == UNKNOWN:
                    row.append("?")
                else:
                    tag = terrain_name(int(self.terrain[iy, ix]))
                    row.append({"narrow": "n", "rough": "r"}.get(tag, "."))
            rows.append("".join(row))
        return "\n".join(rows)

    def __iter_cells__(self) -> Iterator[tuple[int, int]]:  # pragma: no cover
        for iy in range(self.height):
            for ix in range(self.width):
                yield ix, iy


def bresenham(ix0: int, iy0: int, ix1: int, iy1: int) -> list[tuple[int, int]]:
    """Integer line from ``(ix0, iy0)`` to ``(ix1, iy1)``, both inclusive."""
    cells: list[tuple[int, int]] = []
    dx = abs(ix1 - ix0)
    dy = abs(iy1 - iy0)
    sx = 1 if ix1 >= ix0 else -1
    sy = 1 if iy1 >= iy0 else -1
    err = dx - dy
    x, y = ix0, iy0
    while True:
        cells.append((x, y))
        if x == ix1 and y == iy1:
            return cells
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
