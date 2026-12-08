"""``d_ij``: the planner's cached, incrementally invalidated distance matrix.

* One Dijkstra field per source, cached, so new subareas reuse old fields.
* The cache compares the mask it is given against the last one instead of
  trusting a revision counter.
* Invalidation is sound: a field is kept only if it cannot have changed.
  Tested against :func:`matrix_from_scratch`.
* Missing fields are computed in one scipy batch, with a pure-Python fallback.

Nodes are not snapped: a source the robot cannot stand on gives an all-``inf``
row. Robot poses are snapped in ``instance.py`` before reaching here.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from mrexp_core.world.graph import GridGraph, dijkstra_fields, have_csgraph

__all__ = ["Cell", "CacheStats", "DistanceCache", "matrix_from_scratch"]

Cell = tuple[int, int]


@dataclass
class CacheStats:
    """Counters for ``PlanStats``."""

    calls: int = 0
    """Matrix builds requested."""

    hits: int = 0
    """Source fields answered from cache."""

    misses: int = 0
    """Source fields computed -- a Dijkstra each."""

    batches: int = 0
    """Calls into the shortest-path backend; each covers every miss of one request."""

    graph_builds: int = 0
    """``GridGraph`` constructions -- one per distinct mask that missed."""

    invalidated: int = 0
    """Fields dropped because a map delta could have changed them."""

    kept_across_delta: int = 0
    """Fields a map delta provably could not change. The incremental win."""

    resets: int = 0
    """Whole-cache drops: a mask that *gained* cells, or changed shape."""

    evicted: int = 0
    """Fields dropped to respect ``max_fields``."""

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "hits": self.hits,
            "misses": self.misses,
            "batches": self.batches,
            "graph_builds": self.graph_builds,
            "invalidated": self.invalidated,
            "kept_across_delta": self.kept_across_delta,
            "resets": self.resets,
            "evicted": self.evicted,
        }


@dataclass
class DistanceCache:
    """Metric shortest-path distances between nodes, for one robot's mask.
    One cache per robot, since masks differ by terrain and clearance.
    """

    resolution: float
    max_fields: int = 64
    """LRU bound (one grid-sized float64 array per field). Soft: a :meth:`matrix`
    call raises it to its own node count so it never evicts fields it needs.
    """

    stats: CacheStats = field(default_factory=CacheStats)

    _fields: "OrderedDict[Cell, np.ndarray]" = field(
        default_factory=OrderedDict, repr=False
    )
    backend: str = "auto"
    """``"auto"`` (C when scipy is importable), ``"scipy"`` or ``"python"``.
    See :func:`mrexp_core.world.graph.dijkstra_fields`."""

    _mask: np.ndarray | None = field(default=None, repr=False)
    _floor: int = field(default=0, repr=False)
    _graph: GridGraph | None = field(default=None, repr=False)

    def matrix(self, mask: np.ndarray, nodes: Sequence[Cell]) -> np.ndarray:
        """``|N| x |N|`` metres, row ``i`` = distances from ``nodes[i]``.

        Unreachable pairs are ``inf``; the diagonal is ``inf`` for a node the robot
        can't stand on. Symmetric via ``min(d_ij, d_ji)`` to remove float asymmetry.

        After syncing on ``mask``:

        * unchanged: every field is reused;
        * cells removed: a field is kept iff it is ``inf`` on every removed cell;
        * cells gained: the cache resets.
        """
        self.stats.calls += 1
        self._sync(mask)
        self._floor = len(nodes)

        xs = np.fromiter((c[0] for c in nodes), dtype=np.intp, count=len(nodes))
        ys = np.fromiter((c[1] for c in nodes), dtype=np.intp, count=len(nodes))
        fresh = self._prefetch(mask, nodes)
        out = np.empty((len(nodes), len(nodes)), dtype=float)
        for i, source in enumerate(nodes):
            out[i] = self._field(mask, source, fresh)[ys, xs]
        return np.minimum(out, out.T)

    def distance(self, mask: np.ndarray, a: Cell, b: Cell) -> float:
        """One pair, symmetrized the same way as :meth:`matrix`."""
        self.stats.calls += 1
        self._sync(mask)
        fresh = self._prefetch(mask, (a, b))
        forward = self._field(mask, a, fresh)[b[1], b[0]]
        backward = self._field(mask, b, fresh)[a[1], a[0]]
        return float(min(forward, backward))

    def field(self, mask: np.ndarray, source: Cell) -> np.ndarray:
        """The cached single-source field, metres per cell. Read-only."""
        self._sync(mask)
        return self._field(mask, source)  # stored read-only

    def fork(self) -> "DistanceCache":
        """A new cache sharing the same (read-only) fields, for a background job to
        extend.
        Counters start at zero.
        """
        out = DistanceCache(self.resolution, self.max_fields, backend=self.backend)
        out._fields = OrderedDict(self._fields)
        out._mask = None if self._mask is None else self._mask.copy()
        out._graph = self._graph
        return out

    def missing(self, mask: np.ndarray, sources: Sequence[Cell]) -> list[Cell]:
        """The sources whose fields this cache lacks under ``mask``, deduplicated."""
        self._sync(mask)
        return list(dict.fromkeys(s for s in sources if s not in self._fields))

    def insert(
        self, mask: np.ndarray, fields: Mapping[Cell, np.ndarray], *, copy: bool = True
    ) -> None:
        """Store fields computed elsewhere for ``mask``. Counted as misses.

        ``copy=False`` takes ownership of the arrays and marks them read-only.
        """
        self._sync(mask)
        h, w = mask.shape
        for source, computed in fields.items():
            arr = np.array(computed, dtype=float, copy=copy)
            if arr.shape != (h, w):
                raise ValueError(f"field for {source} has shape {arr.shape}, mask {mask.shape}")
            arr.flags.writeable = False
            self._fields[source] = arr
            self.stats.misses += 1
        while len(self._fields) > max(self.max_fields, self._floor, len(fields)):
            self._fields.popitem(last=False)
            self.stats.evicted += 1

    def clear(self) -> None:
        self._fields.clear()
        self._mask = None
        self._graph = None

    @property
    def fields_held(self) -> int:
        return len(self._fields)

    def _sync(self, mask: np.ndarray) -> None:
        if self._mask is not None and not (
            self._mask.shape == mask.shape and np.array_equal(self._mask, mask)
        ):
            self._graph = None  # built lazily, on the first miss under the new mask
        if self._mask is None or self._mask.shape != mask.shape:
            if self._fields:
                self.stats.resets += 1
            self._fields.clear()
            self._mask = mask.copy()
            return
        if np.array_equal(self._mask, mask):
            return

        gained = mask & ~self._mask
        if gained.any():
            self.stats.resets += 1
            self._fields.clear()
            self._mask = mask.copy()
            return

        removed = self._mask & ~mask
        for source in list(self._fields):
            if np.isfinite(self._fields[source][removed]).any():
                del self._fields[source]
                self.stats.invalidated += 1
            else:
                self.stats.kept_across_delta += 1
        self._mask = mask.copy()

    def _prefetch(self, mask: np.ndarray, sources) -> frozenset:
        """Compute every missing field among ``sources`` in one backend call.
        Returns the sources computed, so they aren't counted as hits too.
        """
        missing = list(dict.fromkeys(s for s in sources if s not in self._fields))
        if not missing:
            return frozenset()
        self.stats.misses += len(missing)
        self.stats.batches += 1
        if self.backend == "python" or (
            self.backend == "auto" and not have_csgraph()
        ):
            fields = dijkstra_fields(mask, missing, self.resolution, backend="python")
        else:
            if self._graph is None:
                self._graph = GridGraph(mask)
                self.stats.graph_builds += 1
            fields = self._graph.fields(missing, self.resolution)
        for source, computed in zip(missing, fields):
            # Copy, so evicting one field actually frees its memory.
            self._fields[source] = np.array(computed, copy=True)
            self._fields[source].flags.writeable = False  # shared by forks
        # Don't evict anything this request still needs.
        while len(self._fields) > max(self.max_fields, self._floor, len(missing)):
            self._fields.popitem(last=False)
            self.stats.evicted += 1
        return frozenset(missing)

    def _field(
        self, mask: np.ndarray, source: Cell, fresh: frozenset = frozenset()
    ) -> np.ndarray:
        cached = self._fields.get(source)
        if cached is None:
            fresh = self._prefetch(mask, (source,))
            cached = self._fields[source]
        if source not in fresh:
            self.stats.hits += 1
        self._fields.move_to_end(source)
        return cached


def matrix_from_scratch(
    mask: np.ndarray,
    nodes: Sequence[Cell],
    resolution: float,
    *,
    backend: str = "auto",
) -> np.ndarray:
    """Uncached reference for the equality tests, with the same symmetrization."""
    xs = np.fromiter((c[0] for c in nodes), dtype=np.intp, count=len(nodes))
    ys = np.fromiter((c[1] for c in nodes), dtype=np.intp, count=len(nodes))
    fields = dijkstra_fields(mask, list(nodes), resolution, backend=backend)
    out = fields[:, ys, xs]
    return np.minimum(out, out.T)
