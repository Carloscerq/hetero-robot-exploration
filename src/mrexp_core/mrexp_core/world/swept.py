"""Cells a robot's body has occupied: free space, whatever the map says.

Clears SLAM noise (thickened walls, the other robot mapped as an obstacle).
Shared by ``planner_node.build_grid`` and ``map_merge``.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["stamp_disk", "stamp_segment"]


def stamp_disk(
    swept: np.ndarray,
    origin_x: float,
    origin_y: float,
    resolution: float,
    x: float,
    y: float,
    radius_m: float,
) -> int:
    """Mark, in place, every cell of ``swept`` (``[y, x]``) whose centre lies within
    ``radius_m`` of ``(x, y)`` (at least the containing cell). Returns the count
    newly marked.
    """
    res = resolution
    h, w = swept.shape
    cx = (x - origin_x) / res - 0.5
    cy = (y - origin_y) / res - 0.5
    r = radius_m / res
    x0, x1 = max(0, int(np.floor(cx - r))), min(w - 1, int(np.ceil(cx + r)))
    y0, y1 = max(0, int(np.floor(cy - r))), min(h - 1, int(np.ceil(cy + r)))
    if x0 > x1 or y0 > y1:
        return 0
    ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    disk = (xs - cx) ** 2 + (ys - cy) ** 2 <= r * r
    ix, iy = int(np.floor(cx + 0.5)), int(np.floor(cy + 0.5))
    if 0 <= ix < w and 0 <= iy < h:
        disk |= (xs == ix) & (ys == iy)
    patch = swept[y0:y1 + 1, x0:x1 + 1]
    new = int((disk & ~patch).sum())
    patch |= disk
    return new


def stamp_segment(
    swept: np.ndarray,
    origin_x: float,
    origin_y: float,
    resolution: float,
    start: tuple[float, float],
    end: tuple[float, float],
    radius_m: float,
) -> int:
    """:func:`stamp_disk` along ``start -> end``, at most half a cell apart.
    Returns the count newly marked.
    """
    (x0, y0), (x1, y1) = start, end
    steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / (0.5 * resolution))))
    new = 0
    for k in range(steps + 1):
        t = k / steps
        new += stamp_disk(
            swept, origin_x, origin_y, resolution,
            x0 + t * (x1 - x0), y0 + t * (y1 - y0), radius_m,
        )
    return new
