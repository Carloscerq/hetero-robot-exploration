"""Check that each world gives the platforms different reachable sets.

    python -m mrexp_core.world.audit                 # every world, every fleet
    python -m mrexp_core.world.audit world_a --ascii

Exits non-zero if any world fails.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np

from mrexp_core.fleet import Fleet, RobotSpec
from mrexp_core.world import graph
from mrexp_core.world.grid import Grid
from mrexp_core.world.world_spec import WorldSpec


@dataclass
class RobotReach:
    robot_id: str
    spec_name: str
    area_m2: float
    mask: np.ndarray

    @property
    def cells(self) -> int:
        return int(self.mask.sum())


@dataclass
class WorldAudit:
    world: WorldSpec
    grid: Grid
    reach: dict[str, RobotReach]
    free_area_m2: float
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems

    def exclusive_area(self, robot_id: str) -> float:
        """Area only this robot can reach -- the number that makes a_rh bind."""
        mine = self.reach[robot_id].mask
        others = np.zeros_like(mine)
        for rid, r in self.reach.items():
            if rid != robot_id:
                others |= r.mask
        cell_area = self.grid.resolution**2
        return float((mine & ~others).sum() * cell_area)

    def unoccupiable_area(self) -> float:
        """Free area no robot can stand in (walled-off rooms plus wall clearance bands)."""
        union = np.zeros(self.grid.geom.shape, dtype=bool)
        for r in self.reach.values():
            union |= r.mask
        free = self.grid.free_mask()
        return float((free & ~union).sum() * self.grid.resolution**2)

    def report(self) -> str:
        lines = [
            f"world {self.world.name}: {self.world.size[0]:.0f} x {self.world.size[1]:.0f} m "
            f"@ {self.world.resolution} m/cell, free area {self.free_area_m2:.1f} m^2"
        ]
        for rid, r in self.reach.items():
            lines.append(
                f"  {rid:<12} ({r.spec_name:<10}) reachable {r.area_m2:7.1f} m^2 "
                f"({100 * r.area_m2 / self.free_area_m2:5.1f}%)  "
                f"exclusive {self.exclusive_area(rid):6.1f} m^2"
            )
        unoccupiable = self.unoccupiable_area()
        if unoccupiable > 0.0:
            lines.append(
                f"  {unoccupiable:5.1f} m^2 free but not occupiable by any robot "
                "(wall clearance band + any walled-off room); still observable, so "
                "still in the coverage denominator"
            )
        for problem in self.problems:
            lines.append(f"  FAIL {problem}")
        return "\n".join(lines)


def audit(world: WorldSpec, fleet: Fleet, min_exclusive_m2: float = 1.0) -> WorldAudit:
    """Measure each robot's reachable set with its own footprint and a_rh mask."""
    grid = world.to_grid()
    cell_area = grid.resolution**2
    free_area = float(grid.free_mask().sum() * cell_area)

    reach: dict[str, RobotReach] = {}
    for member in fleet:
        spec: RobotSpec = member.spec
        mask = graph.traversable(
            grid, spec.terrain, clearance_m=spec.body.inscribed_radius, optimistic=False
        )
        start_xy = world.spawn_pose(spec.name, member.index)
        start = graph.nearest_allowed(mask, grid.geom.world_to_cell(*start_xy[:2]))
        if start is None:
            reach[member.id] = RobotReach(
                member.id, spec.name, 0.0, np.zeros(grid.geom.shape, dtype=bool)
            )
            continue
        component = graph.reachable(mask, start)
        reach[member.id] = RobotReach(
            member.id, spec.name, float(component.sum() * cell_area), component
        )

    problems: list[str] = []
    for rid, r in reach.items():
        if r.area_m2 <= 0.0:
            problems.append(f"{rid} cannot leave its spawn pose (spawned inside an obstacle?)")
        elif r.area_m2 < 0.2 * free_area:
            problems.append(
                f"{rid} reaches only {100 * r.area_m2 / free_area:.0f}% of the free area; "
                "the world is probably over-partitioned for its footprint"
            )

    specs = {m.spec.name for m in fleet}
    if len(specs) > 1:
        probe = WorldAudit(world, grid, reach, free_area, [])
        exclusives = {rid: probe.exclusive_area(rid) for rid in reach}
        with_exclusive = [rid for rid, a in exclusives.items() if a >= min_exclusive_m2]
        if len(with_exclusive) < 2:
            problems.append(
                "a_rh does not bind both ways: fewer than two robots have "
                f">= {min_exclusive_m2:.1f} m^2 only they can reach "
                f"({ {k: round(v, 1) for k, v in exclusives.items()} }). "
                "docs/PLAN.md §1.3 requires a narrow passage AND a rough zone that "
                "each actually exclude the other platform."
            )

    return WorldAudit(world, grid, reach, free_area, problems)


def _ascii(result: WorldAudit) -> str:
    marks: dict[tuple[int, int], str] = {}
    geom = result.grid.geom
    for ch, (x, y, _) in [("B", result.world.base)] + [
        (rid[0].upper(), result.world.spawn_pose(r.spec_name, 0))
        for rid, r in result.reach.items()
    ]:
        marks[geom.world_to_cell(x, y)] = ch
    return result.grid.ascii(marks=marks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", nargs="*", default=None, help="world names (default: all)")
    parser.add_argument("--fleet", action="append", default=None, help="fleet composition(s)")
    parser.add_argument("--ascii", action="store_true", help="also print the grid")
    parser.add_argument(
        "--stride",
        type=int,
        default=4,
        help="downsample factor for --ascii (default 4, i.e. 0.4 m per character)",
    )
    args = parser.parse_args(argv)

    worlds = args.world or WorldSpec.available()
    fleets = args.fleet or Fleet.available()
    failed = False
    for world_name in worlds:
        world = WorldSpec.load(world_name)
        for fleet_name in fleets:
            result = audit(world, Fleet.load(fleet_name))
            print(f"[{fleet_name}] {result.report()}")
            failed |= not result.ok
        if args.ascii:
            grid = world.to_grid()
            text = grid.ascii()
            rows = text.splitlines()[:: args.stride]
            print("\n".join(row[:: args.stride] for row in rows))
        print()
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
