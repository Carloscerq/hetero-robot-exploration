"""Stored mid-mission maps: a partly explored grid, without a simulator.

For figures and test fixtures only, never for results.

    grid, state = snapshot.load("world_a")
    instance = mrexp_core.instance.build(grid, fleet, state.robots, base)
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from mrexp_core import paths
from mrexp_core.observation import RobotObs, SimState
from mrexp_core.world.grid import Grid, GridGeometry

__all__ = ["snapshot_dir", "available", "load", "Snapshot"]


def snapshot_dir() -> Path:
    return paths.config_dir() / "snapshots"


def available() -> list[str]:
    """World names with a stored snapshot."""
    return sorted(
        p.name.removesuffix("_midmission.npz")
        for p in snapshot_dir().glob("*_midmission.npz")
    )


class Snapshot:
    """One stored mid-mission map and the fleet state that produced it."""

    def __init__(self, world: str, grid: Grid, state: SimState, meta: str):
        self.world = world
        self.grid = grid
        self.state = state
        #: The provenance line: world, fleet, seed and coverage target.
        self.meta = meta

    def __repr__(self) -> str:  # pragma: no cover - diagnostics
        return f"<Snapshot {self.meta} coverage={self.state.coverage:.3f}>"


def load(world: str) -> Snapshot:
    """Load ``configs/snapshots/<world>_midmission.npz``."""
    path = snapshot_dir() / f"{world}_midmission.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"no snapshot for {world!r}; have {available()}. "
            "Snapshots are stored artefacts, not generated -- see this module's docstring."
        )
    with np.load(path, allow_pickle=True) as data:
        geom = GridGeometry(
            width=int(data["width"]),
            height=int(data["height"]),
            resolution=float(data["resolution"]),
            origin_x=float(data["origin_x"]),
            origin_y=float(data["origin_y"]),
        )
        grid = Grid(geom=geom, occupancy=data["occupancy"], terrain=data["terrain"])
        # Stored as a repr so literal_eval can read it back safely.
        robots_raw = ast.literal_eval(str(data["robots"].item()))
        robots = {
            rid: RobotObs(
                id=rid,
                spec_name=fields["spec_name"],
                pose=tuple(fields["pose"]),
                energy_remaining=float(fields["energy_remaining"]),
                energy_used=float(fields["energy_used"]),
                distance=float(fields["distance"]),
            )
            for rid, fields in robots_raw.items()
        }
        state = SimState(
            time=float(data["time"]),
            robots=robots,
            coverage=float(data["coverage"]),
            known_cells=int(data["known_cells"]),
        )
        meta = str(data["meta"].item())
    return Snapshot(world, grid, state, meta)
