"""Traversability and shortest paths on the grid.

* A robot may occupy a cell only if no obstacle is within its inscribed radius.
* Unknown space is traversable unless ``optimistic=False``.
"""

from __future__ import annotations

import heapq
import math
from typing import Iterable, Sequence

import numpy as np

from mrexp_core.world.grid import FREE, OCCUPIED, UNKNOWN, Grid
from mrexp_core.world.terrain import terrain_code

_SQRT2 = math.sqrt(2.0)
# 8-connected neighbourhood: (dx, dy, step cost in cells)
_NEIGHBOURS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)


def _disk_offsets(radius_cells: int) -> list[tuple[int, int]]:
    r = int(radius_cells)
    return [
        (dx, dy)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if dx * dx + dy * dy <= r * r
    ]


def dilate(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Grow ``mask`` by a disk of ``radius_cells`` (numpy only)."""
    if radius_cells <= 0:
        return mask.copy()
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dx, dy in _disk_offsets(radius_cells):
        ys_dst = slice(max(dy, 0), h + min(dy, 0))
        ys_src = slice(max(-dy, 0), h + min(-dy, 0))
        xs_dst = slice(max(dx, 0), w + min(dx, 0))
        xs_src = slice(max(-dx, 0), w + min(-dx, 0))
        out[ys_dst, xs_dst] |= mask[ys_src, xs_src]
    return out


def traversable(
    grid: Grid,
    terrain_mask: Iterable[str] | None = None,
    clearance_m: float = 0.0,
    optimistic: bool = True,
) -> np.ndarray:
    """Boolean ``[y, x]`` array of cells a robot may occupy.

    ``terrain_mask`` is the robot's ``terrain:`` set; ``None`` ignores terrain.
    """
    blocked = grid.occupancy == OCCUPIED
    if not optimistic:
        blocked |= grid.occupancy == UNKNOWN

    if clearance_m > 0.0:
        radius_cells = int(math.ceil(clearance_m / grid.resolution - 1e-9))
        blocked = dilate(blocked, radius_cells)

    allowed = ~blocked
    if terrain_mask is not None:
        codes = {terrain_code(t) for t in terrain_mask}
        tag_ok = np.zeros(grid.geom.shape, dtype=bool)
        for code in codes:
            tag_ok |= grid.terrain == code
        allowed &= tag_ok
    return allowed


def reachable(mask: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Connected component of ``mask`` containing ``start`` (8-connected)."""
    ix, iy = start
    out = np.zeros_like(mask)
    h, w = mask.shape
    if not (0 <= ix < w and 0 <= iy < h) or not mask[iy, ix]:
        return out
    out[iy, ix] = True
    stack = [(ix, iy)]
    while stack:
        x, y = stack.pop()
        for dx, dy, _ in _NEIGHBOURS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not out[ny, nx]:
                out[ny, nx] = True
                stack.append((nx, ny))
    return out


def reachable_area(
    grid: Grid, mask: np.ndarray, start: tuple[int, int]
) -> float:
    """Area in m^2 a robot can reach from ``start``."""
    cells = int(reachable(mask, start).sum())
    return cells * grid.resolution * grid.resolution


def nearest_allowed(
    mask: np.ndarray, cell: tuple[int, int], max_radius_cells: int = 40
) -> tuple[int, int] | None:
    """Closest cell to ``cell`` that ``mask`` allows."""
    ix, iy = cell
    h, w = mask.shape
    if 0 <= ix < w and 0 <= iy < h and mask[iy, ix]:
        return (ix, iy)
    for r in range(1, max_radius_cells + 1):
        best: tuple[float, tuple[int, int]] | None = None
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < w and 0 <= ny < h and mask[ny, nx]:
                    d = dx * dx + dy * dy
                    if best is None or d < best[0]:
                        best = (d, (nx, ny))
        if best is not None:
            return best[1]
    return None


def line_cells(
    a: tuple[int, int], b: tuple[int, int]
) -> list[tuple[int, int]]:
    """The cells the segment ``a``--``b`` runs through, endpoints included.
    Sampled at half-cell steps, so the walk is 8-connected.
    """
    (x0, y0), (x1, y1) = a, b
    steps = int(math.ceil(2.0 * max(abs(x1 - x0), abs(y1 - y0))))
    if steps <= 0:
        return [a]
    out: list[tuple[int, int]] = []
    for n in range(steps + 1):
        t = n / steps
        cell = (int(round(x0 + t * (x1 - x0))), int(round(y0 + t * (y1 - y0))))
        if not out or out[-1] != cell:
            out.append(cell)
    return out


def line_of_sight(
    mask: np.ndarray, a: tuple[int, int], b: tuple[int, int]
) -> bool:
    """``True`` when every cell under the segment ``a``--``b`` is in ``mask``."""
    h, w = mask.shape
    cells = line_cells(a, b)
    for x, y in cells:
        if not (0 <= x < w and 0 <= y < h) or not mask[y, x]:
            return False
    # Same rule as `astar`: no cutting a diagonal between two blocked cells.
    for (x0, y0), (x1, y1) in zip(cells, cells[1:]):
        if x0 != x1 and y0 != y1 and not (mask[y0, x1] and mask[y1, x0]):
            return False
    return True


def dijkstra(
    mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    resolution: float = 1.0,
) -> tuple[list[tuple[int, int]], float]:
    """Shortest 8-connected path through ``mask``, by uniform-cost search.

    Reference for :func:`astar`. Returns ``([], inf)`` when no path exists;
    cost is metric.
    """
    h, w = mask.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < w and 0 <= sy < h and mask[sy, sx]):
        return [], math.inf
    if not (0 <= gx < w and 0 <= gy < h and mask[gy, gx]):
        return [], math.inf

    dist = np.full(mask.shape, math.inf, dtype=float)
    prev = np.full(mask.shape, -1, dtype=np.int64)
    dist[sy, sx] = 0.0
    heap: list[tuple[float, int, int]] = [(0.0, sx, sy)]
    visited = np.zeros(mask.shape, dtype=bool)

    while heap:
        d, x, y = heapq.heappop(heap)
        if visited[y, x]:
            continue
        visited[y, x] = True
        if (x, y) == (gx, gy):
            break
        for dx, dy, step in _NEIGHBOURS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h) or not mask[ny, nx] or visited[ny, nx]:
                continue
            if dx and dy and not (mask[y, nx] and mask[ny, x]):
                continue  # no cutting a diagonal between two blocked cells
            nd = d + step
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                prev[ny, nx] = y * w + x
                heapq.heappush(heap, (nd, nx, ny))

    if not math.isfinite(dist[gy, gx]):
        return [], math.inf
    return _trace(prev, start, goal, w), float(dist[gy, gx] * resolution)


def dijkstra_field(
    mask: np.ndarray, start: tuple[int, int], resolution: float = 1.0
) -> np.ndarray:
    """Metric cost from ``start`` to every reachable cell; ``inf`` elsewhere.

    Uses :class:`GridGraph` (scipy) when available, else :func:`dijkstra_field_py`.
    The two agree to a few ulps.
    """
    return dijkstra_fields(mask, [start], resolution)[0]


def dijkstra_fields(
    mask: np.ndarray,
    sources: Sequence[tuple[int, int]],
    resolution: float = 1.0,
    *,
    backend: str = "auto",
) -> np.ndarray:
    """:func:`dijkstra_field` for many sources at once: shape ``(k, h, w)``.

    ``backend`` is ``"auto"`` (C when scipy is importable), ``"scipy"`` (C or
    raise) or ``"python"`` (the reference loop, always available).
    """
    if backend not in ("auto", "scipy", "python"):
        raise ValueError(f"backend: {backend!r} (expected auto, scipy or python)")
    if backend == "python" or (backend == "auto" and not have_csgraph()):
        h, w = mask.shape
        out = np.empty((len(sources), h, w), dtype=float)
        for i, source in enumerate(sources):
            out[i] = dijkstra_field_py(mask, source, resolution)
        return out
    return GridGraph(mask).fields(sources, resolution)


def have_csgraph() -> bool:
    """Whether the C backend is available (scipy importable). Cached."""
    global _CSGRAPH
    if _CSGRAPH is None:
        try:
            from scipy.sparse import csgraph  # noqa: F401
        except ImportError:  # pragma: no cover - the container always has it
            _CSGRAPH = False
        else:
            _CSGRAPH = True
    return _CSGRAPH


_CSGRAPH: bool | None = None


class GridGraph:
    """``mask`` as a sparse 8-connected graph, for ``scipy.sparse.csgraph``.

    Cell ``(x, y)`` is vertex ``y * w + x``. A diagonal edge needs both endpoints
    and both cells it brushes past in the mask. Stored with both directions.
    """

    def __init__(self, mask: np.ndarray) -> None:
        from scipy.sparse import csr_matrix

        self.mask = np.asarray(mask, dtype=bool)
        h, w = self.mask.shape
        self.shape = (h, w)
        idx = np.arange(h * w, dtype=np.int32).reshape(h, w)
        m = self.mask

        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        wts: list[np.ndarray] = []

        def add(ok: np.ndarray, a: np.ndarray, b: np.ndarray, cost: float) -> None:
            u, v = a[ok], b[ok]
            rows.extend((u, v))
            cols.extend((v, u))
            wts.extend((np.full(u.size, cost),) * 2)

        # +x and +y: both endpoints in the mask
        add(m[:, :-1] & m[:, 1:], idx[:, :-1], idx[:, 1:], 1.0)
        add(m[:-1, :] & m[1:, :], idx[:-1, :], idx[1:, :], 1.0)
        # (+1, +1): endpoints plus the two cells the diagonal brushes past
        ne = m[:-1, :-1] & m[1:, 1:] & m[:-1, 1:] & m[1:, :-1]
        add(ne, idx[:-1, :-1], idx[1:, 1:], _SQRT2)
        # (-1, +1): same four cells, the other diagonal
        add(ne, idx[:-1, 1:], idx[1:, :-1], _SQRT2)

        n = h * w
        if rows:
            r = np.concatenate(rows)
            c = np.concatenate(cols)
            d = np.concatenate(wts)
        else:  # pragma: no cover - a 1-cell grid
            r = c = np.empty(0, dtype=np.int32)
            d = np.empty(0)
        self.csr = csr_matrix((d, (r, c)), shape=(n, n))

    def fields(
        self, sources: Sequence[tuple[int, int]], resolution: float = 1.0
    ) -> np.ndarray:
        """Shape ``(k, h, w)``, metres. A source off the mask gives all ``inf``."""
        from scipy.sparse.csgraph import dijkstra as cs_dijkstra

        h, w = self.shape
        out = np.full((len(sources), h, w), math.inf, dtype=float)
        live = [
            i
            for i, (x, y) in enumerate(sources)
            if 0 <= x < w and 0 <= y < h and self.mask[y, x]
        ]
        if not live:
            return out
        indices = np.fromiter(
            (sources[i][1] * w + sources[i][0] for i in live),
            dtype=np.int32,
            count=len(live),
        )
        dist = cs_dijkstra(self.csr, directed=True, indices=indices)
        out[live] = dist.reshape(len(live), h, w) * resolution
        return out


def dijkstra_field_py(
    mask: np.ndarray, start: tuple[int, int], resolution: float = 1.0
) -> np.ndarray:
    """The pure-Python single-source field: reference and fallback.
    Bit-identical to :func:`dijkstra` for the same pair.
    """
    h, w = mask.shape
    sx, sy = start
    dist = np.full(mask.shape, math.inf, dtype=float)
    if not (0 <= sx < w and 0 <= sy < h and mask[sy, sx]):
        return dist  # a node its robot cannot stand on: the whole row is inf

    dist[sy, sx] = 0.0
    heap: list[tuple[float, int, int]] = [(0.0, sx, sy)]
    visited = np.zeros(mask.shape, dtype=bool)

    while heap:
        d, x, y = heapq.heappop(heap)
        if visited[y, x]:
            continue
        visited[y, x] = True
        for dx, dy, step in _NEIGHBOURS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h) or not mask[ny, nx] or visited[ny, nx]:
                continue
            if dx and dy and not (mask[y, nx] and mask[ny, x]):
                continue  # no cutting a diagonal between two blocked cells
            nd = d + step
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                heapq.heappush(heap, (nd, nx, ny))

    return dist * resolution


def astar(
    mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    resolution: float = 1.0,
) -> tuple[list[tuple[int, int]], float]:
    """Same answer as :func:`dijkstra`, with an octile heuristic."""
    h, w = mask.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < w and 0 <= sy < h and mask[sy, sx]):
        return [], math.inf
    if not (0 <= gx < w and 0 <= gy < h and mask[gy, gx]):
        return [], math.inf

    def heuristic(x: int, y: int) -> float:
        dx, dy = abs(x - gx), abs(y - gy)
        return max(dx, dy) + (_SQRT2 - 1.0) * min(dx, dy)

    dist = np.full(mask.shape, math.inf, dtype=float)
    prev = np.full(mask.shape, -1, dtype=np.int64)
    visited = np.zeros(mask.shape, dtype=bool)
    dist[sy, sx] = 0.0
    heap: list[tuple[float, float, int, int]] = [(heuristic(sx, sy), 0.0, sx, sy)]

    while heap:
        _, d, x, y = heapq.heappop(heap)
        if visited[y, x]:
            continue
        visited[y, x] = True
        if (x, y) == (gx, gy):
            break
        for dx, dy, step in _NEIGHBOURS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h) or not mask[ny, nx] or visited[ny, nx]:
                continue
            if dx and dy and not (mask[y, nx] and mask[ny, x]):
                continue  # no cutting a diagonal between two blocked cells
            nd = d + step
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                prev[ny, nx] = y * w + x
                heapq.heappush(heap, (nd + heuristic(nx, ny), nd, nx, ny))

    if not math.isfinite(dist[gy, gx]):
        return [], math.inf
    return _trace(prev, start, goal, w), float(dist[gy, gx] * resolution)


def _trace(
    prev: np.ndarray, start: tuple[int, int], goal: tuple[int, int], width: int
) -> list[tuple[int, int]]:
    path: list[tuple[int, int]] = []
    cx, cy = goal
    while True:
        path.append((cx, cy))
        if (cx, cy) == start:
            break
        cy, cx = divmod(int(prev[cy, cx]), width)
    path.reverse()
    return path


def path_length(path: Sequence[tuple[int, int]], resolution: float) -> float:
    total = 0.0
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        total += resolution * math.hypot(x1 - x0, y1 - y0)
    return total


def simplify(path: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Drop collinear interior cells, leaving only the corners."""
    if len(path) < 3:
        return list(path)
    out = [path[0]]
    for prev, cur, nxt in zip(path, path[1:], path[2:]):
        if (cur[0] - prev[0], cur[1] - prev[1]) != (nxt[0] - cur[0], nxt[1] - cur[1]):
            out.append(cur)
    out.append(path[-1])
    return out
