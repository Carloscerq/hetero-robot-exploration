"""mrexp_core.world.swept: the cells a robot's body has covered."""

from __future__ import annotations

import numpy as np

from mrexp_core.world.swept import stamp_disk, stamp_segment


def test_a_segment_leaves_no_gaps_between_samples() -> None:
    """map_merge samples poses ~10 Hz and the planner at RobotState's rate: a
    fast robot moves several cells between samples, and the track must be
    continuous anyway."""
    swept = np.zeros((20, 40), dtype=bool)
    stamp_segment(swept, 0.0, 0.0, 0.1, (0.55, 1.05), (3.45, 1.05), 0.0)
    assert swept[10, 5:35].all()
    assert swept.sum() == 30


def test_a_zero_length_segment_is_a_disk() -> None:
    a = np.zeros((20, 20), dtype=bool)
    b = np.zeros((20, 20), dtype=bool)
    stamp_segment(a, 0.0, 0.0, 0.1, (1.05, 1.05), (1.05, 1.05), 0.171)
    stamp_disk(b, 0.0, 0.0, 0.1, 1.05, 1.05, 0.171)
    assert np.array_equal(a, b) and a.sum() == 9


def test_the_origin_offsets_the_lattice() -> None:
    swept = np.zeros((10, 10), dtype=bool)
    stamp_disk(swept, -1.0, -1.0, 0.1, -0.95, -0.95, 0.0)
    assert np.argwhere(swept).tolist() == [[0, 0]]
