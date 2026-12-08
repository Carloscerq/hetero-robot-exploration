"""``configs/worlds/*.yaml``: one world definition for both simulators.

:meth:`WorldSpec.to_grid` builds the tier-1 grid; ``mrexp_sim.world_gen``
emits the Gazebo SDF.

Schema (lengths in metres, rects are ``[xmin, ymin, xmax, ymax]``)::

    name: world_a
    size: [20.0, 20.0]
    resolution: 0.1
    wall_thickness: 0.2         # outer boundary
    base: [1.5, 1.5, 0.0]       # x, y, yaw: depot / recharge pose (node 0)
    spawns: {husky: [...], turtlebot: [...]}   # per fleet-spec-name start poses
    walls:    [[...], ...]      # occupied rects (interior dividers)
    openings: [{rect: [...], tag: narrow}, ...]   # carved OUT of walls
    zones:    [{rect: [...], tag: rough}, ...]    # terrain tags on free space

Applied in order: boundary, walls, openings, zones, then opening tags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

from mrexp_core.world.grid import FREE, OCCUPIED, Grid, GridGeometry
from mrexp_core.world.terrain import FLAT, NARROW, ROUGH, terrain_code

Rect = tuple[float, float, float, float]
Pose = tuple[float, float, float]


def _rect(value: Sequence[float], where: str) -> Rect:
    if len(value) != 4:
        raise ValueError(f"{where}: expected [xmin, ymin, xmax, ymax], got {value!r}")
    xmin, ymin, xmax, ymax = (float(v) for v in value)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"{where}: empty or inverted rect {value!r}")
    return (xmin, ymin, xmax, ymax)


def _pose(value: Sequence[float], where: str) -> Pose:
    if len(value) == 2:
        return (float(value[0]), float(value[1]), 0.0)
    if len(value) == 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    raise ValueError(f"{where}: expected [x, y] or [x, y, yaw], got {value!r}")


@dataclass(frozen=True)
class TaggedRect:
    rect: Rect
    tag: str

    @property
    def aperture_width(self) -> float:
        """The gap a robot must fit through: the longer side of the opening."""
        return max(self.rect[2] - self.rect[0], self.rect[3] - self.rect[1])

    @property
    def thickness(self) -> float:
        """The shorter side: how deep the aperture is through the wall."""
        return min(self.rect[2] - self.rect[0], self.rect[3] - self.rect[1])


@dataclass(frozen=True)
class WorldSpec:
    name: str
    size: tuple[float, float]
    resolution: float = 0.1
    wall_thickness: float = 0.2
    height: float = 1.0  # wall height, tier 2 only
    base: Pose = (1.5, 1.5, 0.0)
    spawns: dict[str, Pose] = field(default_factory=dict)
    walls: tuple[Rect, ...] = ()
    openings: tuple[TaggedRect, ...] = ()
    zones: tuple[TaggedRect, ...] = ()
    description: str = ""
    source: Path | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], source: Path | None = None) -> "WorldSpec":
        try:
            name = str(raw["name"])
            size = raw["size"]
        except KeyError as exc:
            raise ValueError(f"world spec missing required key {exc.args[0]!r}") from None
        if len(size) != 2:
            raise ValueError(f"{name}: size must be [x, y], got {size!r}")

        openings = tuple(
            TaggedRect(_rect(o["rect"], f"{name}.openings[{i}]"), str(o.get("tag", FLAT)))
            for i, o in enumerate(raw.get("openings") or ())
        )
        zones = tuple(
            TaggedRect(_rect(z["rect"], f"{name}.zones[{i}]"), str(z.get("tag", ROUGH)))
            for i, z in enumerate(raw.get("zones") or ())
        )
        for tr in (*openings, *zones):
            terrain_code(tr.tag)  # raises on an unknown tag, with the known set

        spec = cls(
            name=name,
            size=(float(size[0]), float(size[1])),
            resolution=float(raw.get("resolution", 0.1)),
            wall_thickness=float(raw.get("wall_thickness", 0.2)),
            height=float(raw.get("height", 1.0)),
            base=_pose(raw.get("base", (1.5, 1.5, 0.0)), f"{name}.base"),
            spawns={
                str(k): _pose(v, f"{name}.spawns.{k}")
                for k, v in (raw.get("spawns") or {}).items()
            },
            walls=tuple(
                _rect(w, f"{name}.walls[{i}]") for i, w in enumerate(raw.get("walls") or ())
            ),
            openings=openings,
            zones=zones,
            description=str(raw.get("description", "")).strip(),
            source=source,
        )
        spec.validate()
        return spec

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WorldSpec":
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {}, source=path)

    @classmethod
    def load(cls, name: str) -> "WorldSpec":
        """Load by bare name from ``configs/worlds`` (or by path, if it is one)."""
        from mrexp_core import paths

        candidate = Path(name)
        if candidate.suffix in (".yaml", ".yml") and candidate.exists():
            return cls.from_yaml(candidate)
        return cls.from_yaml(paths.worlds_dir() / f"{Path(name).stem}.yaml")

    @classmethod
    def available(cls) -> list[str]:
        from mrexp_core import paths

        return sorted(p.stem for p in paths.worlds_dir().glob("*.yaml"))

    def validate(self) -> None:
        """Fail loudly on a broken world. Every world needs a narrow passage and a rough
        zone.
        """
        if self.resolution <= 0:
            raise ValueError(f"{self.name}: resolution must be > 0")
        if self.wall_thickness <= 0:
            raise ValueError(f"{self.name}: wall_thickness must be > 0")
        if not any(o.tag == NARROW for o in self.openings):
            raise ValueError(
                f"{self.name}: no opening tagged 'narrow'. docs/PLAN.md §1.3 requires "
                "every world to have at least one narrow passage, or a_rh never binds "
                "in the TurtleBot's direction."
            )
        if not any(z.tag == ROUGH for z in self.zones):
            raise ValueError(
                f"{self.name}: no zone tagged 'rough'. docs/PLAN.md §1.3 requires every "
                "world to have at least one rough/raised zone, or a_rh never binds in "
                "the Husky's direction."
            )
        for label, pose in (("base", self.base), *self.spawns.items()):
            x, y, _ = pose
            if not (0.0 <= x <= self.size[0] and 0.0 <= y <= self.size[1]):
                raise ValueError(f"{self.name}: {label} pose {pose} is outside the world")

    @property
    def geometry(self) -> GridGeometry:
        return GridGeometry(
            width=int(round(self.size[0] / self.resolution)),
            height=int(round(self.size[1] / self.resolution)),
            resolution=self.resolution,
        )

    def to_grid(self) -> Grid:
        """The tier-1 ground truth: fully known occupancy plus terrain tags."""
        geom = self.geometry
        grid = Grid.unknown(geom)
        grid.occupancy[:] = FREE

        t = self.wall_thickness
        sx, sy = self.size
        for rect in (
            (0.0, 0.0, sx, t),        # south
            (0.0, sy - t, sx, sy),    # north
            (0.0, 0.0, t, sy),        # west
            (sx - t, 0.0, sx, sy),    # east
        ):
            grid.set_rect(*rect, value=OCCUPIED)
        for rect in self.walls:
            grid.set_rect(*rect, value=OCCUPIED)
        for opening in self.openings:
            grid.set_rect(*opening.rect, value=FREE)
        for zone in self.zones:
            grid.set_rect(*zone.rect, tag=zone.tag)
        for opening in self.openings:
            grid.set_rect(*opening.rect, tag=opening.tag)
        return grid

    def spawn_pose(self, spec_name: str, index: int = 0) -> Pose:
        """Start pose for a robot of fleet spec ``spec_name``. The n-th robot of a spec
        is offset along +x.
        """
        pose = self.spawns.get(spec_name)
        if pose is None:
            pose = self.base
        if index == 0:
            return pose
        return (pose[0] + 1.0 * index, pose[1], pose[2])
