"""Shared fixtures: a small instance that is cheap to build."""

from __future__ import annotations

import pytest

from mrexp_core import instance as inst
from mrexp_core.fleet import Fleet, RobotSpec
from mrexp_core.observation import RobotObs
from mrexp_core.world.grid import Grid, GridGeometry
from mrexp_core.world.partition import PartitionConfig

BASE = (0.5, 0.5, 0.0)
POSES = {"husky": (1.5, 0.5, 0.0), "turtlebot": (5.5, 5.5, 0.0)}


def robot_obs(rid: str, energy: float | None = None) -> RobotObs:
    spec = RobotSpec.load(rid)
    return RobotObs(
        id=rid,
        spec_name=rid,
        pose=POSES[rid],
        energy_remaining=spec.energy_capacity if energy is None else energy,
    )


def build_tiny(grid: Grid | None = None, **states: float | None) -> inst.Instance:
    """A 6 x 6 m unexplored world, 2 m blocks -> 9 subareas, 12 nodes."""
    grid = Grid.unknown(GridGeometry(60, 60, 0.1)) if grid is None else grid
    obs = {rid: robot_obs(rid, states.get(rid)) for rid in POSES}
    return inst.build(
        grid,
        Fleet.load("hetero"),
        obs,
        BASE,
        config=inst.InstanceConfig(
            partition=PartitionConfig(block_m=2.0, clearance_m=0.335)
        ),
    )


def make_instance(
    grid: Grid,
    base: tuple[float, float, float],
    poses: dict[str, tuple[float, float, float]],
    *,
    block_m: float = 2.0,
    energy: dict[str, float] | None = None,
) -> inst.Instance:
    """An instance with the poses spelled out, for fixtures of a chosen size."""
    energy = energy or {}
    obs = {
        rid: RobotObs(
            id=rid,
            spec_name=rid,
            pose=pose,
            energy_remaining=energy.get(rid, RobotSpec.load(rid).energy_capacity),
        )
        for rid, pose in poses.items()
    }
    return inst.build(
        grid,
        Fleet.load("hetero"),
        obs,
        base,
        config=inst.InstanceConfig(
            partition=PartitionConfig(block_m=block_m, clearance_m=0.335)
        ),
    )


@pytest.fixture(scope="session")
def five() -> inst.Instance:
    """A 10 x 2 m strip in 2 m blocks: exactly 5 subareas and 2 robots, small
    enough to brute-force the optimum.
    """
    grid = Grid.unknown(GridGeometry(100, 20, 0.1))
    return make_instance(
        grid,
        (0.5, 1.0, 0.0),
        {"husky": (1.5, 1.0, 0.0), "turtlebot": (8.5, 1.0, 0.0)},
    )


@pytest.fixture(scope="session")
def tiny() -> inst.Instance:
    """Read-only: ``Instance`` is frozen and owns a copy of its grid. A test that
    needs different numbers uses ``dataclasses.replace`` or :func:`build_tiny`."""
    return build_tiny()
