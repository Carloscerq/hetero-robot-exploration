"""``configs/worlds/*.yaml`` -> a Gazebo Harmonic world, from the same file tier 1
builds its grid from.

* walls and the boundary -> static boxes;
* rough zones -> a low raised slab (:data:`ROUGH_HEIGHT`) the A200 crosses and
  the TB4 doesn't;
* base -> a visual marker only, no collision.

Static and textureless. A world hosting a TurtleBot 4 must be generated with
``sensors_render_engine=None`` (see :data:`SENSORS_ENGINE_CONFLICT`).

    python -m mrexp_sim.world_gen                 # regenerate every world
    python -m mrexp_sim.world_gen world_a -o /tmp
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from mrexp_core.fleet import MeterSpec
from mrexp_core.world.terrain import ROUGH
from mrexp_core.world.world_spec import Rect, WorldSpec

from mrexp_sim import sdf

#: Height of a ``rough`` slab, measured against the vendor robots: the A200
#: crosses 0.03 m but jams its rear axle at 0.04 m and above. The TB4 is kept
#: out by friction (0.03 m is below its wheel radius), so re-measure if the
#: slab's ``mu``, the wheels or the physics step change.
ROUGH_HEIGHT = 0.03

#: Physics step: 2 ms.
MAX_STEP_SIZE = 0.002

#: ``<real_time_factor>0</real_time_factor>``: unthrottled. Only safe with
#: ``use_sim_time`` everywhere. SLAM needs a throttled clock, so
#: ``bringup.launch.py`` passes ``rtf:=1.0`` (:data:`CLOSED_LOOP_REAL_TIME_FACTOR`).
REAL_TIME_FACTOR = 0.0

#: What ``bringup.launch.py`` asks for: real time. Faster costs SLAM scans.
CLOSED_LOOP_REAL_TIME_FACTOR = 1.0


def _box(
    name: str,
    rect: Rect,
    height: float,
    z0: float = 0.0,
    color: tuple[float, float, float, float] = (0.55, 0.55, 0.58, 1.0),
    collide: bool = True,
    mu: float = 1.0,
) -> str:
    xmin, ymin, xmax, ymax = rect
    lx, ly = xmax - xmin, ymax - ymin
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    geom = sdf.box_geometry(lx, ly, height)
    collision = (
        f"<collision name='{name}_collision'>{geom}{sdf.friction(mu)}</collision>"
        if collide
        else ""
    )
    return (
        f"<link name='{name}'>"
        f"{sdf.pose(cx, cy, z0 + height / 2.0)}"
        f"{collision}"
        f"<visual name='{name}_visual'>{geom}{sdf.material(color)}</visual>"
        "</link>"
    )


def boundary_rects(world: WorldSpec) -> list[Rect]:
    """The four outer walls -- the same rects :meth:`WorldSpec.to_grid` paints."""
    t = world.wall_thickness
    sx, sy = world.size
    return [
        (0.0, 0.0, sx, t),          # south
        (0.0, sy - t, sx, sy),      # north
        (0.0, 0.0, t, sy),          # west
        (sx - t, 0.0, sx, sy),      # east
    ]


def _wall_segments(world: WorldSpec) -> list[Rect]:
    """Wall rects with the openings carved out, as axis-aligned pieces matching the
    tier-1 grid.
    """
    pieces: list[Rect] = []
    for rect in [*boundary_rects(world), *world.walls]:
        pieces.extend(_subtract_all(rect, [o.rect for o in world.openings]))
    return pieces


def _subtract_all(rect: Rect, holes: list[Rect]) -> list[Rect]:
    out = [rect]
    for hole in holes:
        nxt: list[Rect] = []
        for piece in out:
            nxt.extend(_subtract(piece, hole))
        out = nxt
    return out


def _subtract(rect: Rect, hole: Rect) -> list[Rect]:
    """``rect`` minus ``hole`` as up to four axis-aligned rects."""
    rx0, ry0, rx1, ry1 = rect
    hx0, hy0, hx1, hy1 = hole
    if hx1 <= rx0 or hx0 >= rx1 or hy1 <= ry0 or hy0 >= ry1:
        return [rect]  # no overlap
    hx0, hy0 = max(hx0, rx0), max(hy0, ry0)
    hx1, hy1 = min(hx1, rx1), min(hy1, ry1)
    out: list[Rect] = []
    if hy0 > ry0:
        out.append((rx0, ry0, rx1, hy0))      # below
    if hy1 < ry1:
        out.append((rx0, hy1, rx1, ry1))      # above
    if hx0 > rx0:
        out.append((rx0, hy0, hx0, hy1))      # left
    if hx1 < rx1:
        out.append((hx1, hy0, rx1, hy1))      # right
    return [r for r in out if r[2] - r[0] > 1e-9 and r[3] - r[1] > 1e-9]


#: Render engine for the world's own ``Sensors`` system (``ogre2`` by default).
SENSORS_RENDER_ENGINE = "ogre2"

#: Why ``sensors_render_engine=None`` exists.
#:
#: A Gazebo server holds one render engine, and two ``Sensors`` systems on
#: different engines segfault. Clearpath puts the system in the world; the
#: TurtleBot 4 puts it in the robot. So a world hosting a TB4 omits it, and
#: ``bringup.launch.py`` rewrites the TB4's engine to ``ogre2``
#: (``TB4_RENDER_ENGINE``).
SENSORS_ENGINE_CONFLICT = (
    "gz::sim::systems::Sensors is world-level and a server holds one render "
    "engine; create3.urdf.xacro hard-codes 'ogre', so a world hosting a TB4 "
    "must not declare its own 'ogre2' instance."
)


def generate(
    world: WorldSpec,
    rough_height: float = ROUGH_HEIGHT,
    real_time_factor: float = REAL_TIME_FACTOR,
    sensors_render_engine: str | None = SENSORS_RENDER_ENGINE,
    energy_meters: Sequence[MeterEntry] = (),
) -> str:
    """The world's SDF, as a string.

    ``real_time_factor`` is 0 (unthrottled) by default; pass 1.0 with SLAM.
    ``sensors_render_engine=None`` omits the ``Sensors`` plugin (needed for a TB4).
    ``energy_meters`` adds ``mrexp_gz``'s EnergyMeter, one ``<robot>`` per entry.
    """
    sx, sy = world.size
    parts: list[str] = [
        "<?xml version='1.0'?>",
        "<sdf version='1.9'>",
        f"<world name='{sdf.esc(world.name)}'>",
        f"<!-- GENERATED from {world.source.name if world.source else world.name}"
        " by mrexp_sim.world_gen. Do not edit: edit configs/worlds/ instead,"
        " or the two tiers of docs/PLAN.md §2 stop simulating the same world. -->",
        f"<physics name='{sdf.fmt(MAX_STEP_SIZE * 1000)}ms' type='ignored'>"
        f"<max_step_size>{sdf.fmt(MAX_STEP_SIZE)}</max_step_size>"
        f"<real_time_factor>{sdf.fmt(real_time_factor)}</real_time_factor>"
        "</physics>",
        f"<plugin filename='{sdf.PHYSICS}' name='gz::sim::systems::Physics'/>",
        f"<plugin filename='{sdf.USER_COMMANDS}' name='gz::sim::systems::UserCommands'/>",
        f"<plugin filename='{sdf.SCENE_BROADCASTER}'"
        " name='gz::sim::systems::SceneBroadcaster'/>",
        *(
            []
            if sensors_render_engine is None
            else [
                f"<plugin filename='{sdf.SENSORS}'"
                " name='gz::sim::systems::Sensors'>"
                f"<render_engine>{sensors_render_engine}</render_engine></plugin>"
            ]
        ),
        f"<plugin filename='{sdf.IMU}' name='gz::sim::systems::Imu'/>",
        f"<plugin filename='{sdf.CONTACT}' name='gz::sim::systems::Contact'/>",
        *([energy_meter_plugin(energy_meters)] if energy_meters else []),
        "<gravity>0 0 -9.8</gravity>",
        # One directional light, no skybox.
        "<scene><ambient>0.6 0.6 0.6 1</ambient><background>0.75 0.8 0.85 1</background>"
        "<shadows>false</shadows><grid>false</grid></scene>",
        "<light type='directional' name='sun'>"
        "<pose>0 0 10 0 0 0</pose><direction>-0.4 0.3 -0.9</direction>"
        "<diffuse>0.9 0.9 0.9 1</diffuse><specular>0.1 0.1 0.1 1</specular>"
        "<cast_shadows>false</cast_shadows></light>",
        # Ground: a plane sized to the world, so nothing falls off the edge.
        "<model name='ground_plane'><static>true</static><link name='link'>"
        "<collision name='collision'><geometry><plane><normal>0 0 1</normal>"
        f"<size>{sdf.vec(sx, sy)}</size></plane></geometry>"
        f"{sdf.friction(1.0)}</collision>"
        "<visual name='visual'><geometry><plane><normal>0 0 1</normal>"
        f"<size>{sdf.vec(sx, sy)}</size></plane></geometry>"
        f"{sdf.material((0.8, 0.8, 0.8, 1.0))}</visual>"
        "</link></model>",
    ]

    # Walls, openings already carved out.
    wall_links = "".join(
        _box(f"wall_{i}", rect, world.height)
        for i, rect in enumerate(_wall_segments(world))
    )
    parts.append(f"<model name='walls'><static>true</static>{wall_links}</model>")

    # Rough zones: a low slab with high friction, climbable only by the Husky.
    rough = [z for z in world.zones if z.tag == ROUGH]
    if rough:
        slabs = "".join(
            _box(
                f"rough_{i}",
                z.rect,
                rough_height,
                color=(0.45, 0.32, 0.18, 1.0),
                mu=1.2,
            )
            for i, z in enumerate(rough)
        )
        parts.append(
            "<model name='rough_zones'><static>true</static>"
            f"<!-- {rough_height} m slabs: the A200 crosses these and the TB4"
            " does not, both measured (world_gen.ROUGH_HEIGHT). NOT derived"
            " from the wheel radii: the A200 is stopped by its REAR axle"
            " jamming on the step, not by its wheels being too small. This is"
            " the a_rh constraint of §1.3 realized as geometry. -->"
            f"{slabs}</model>"
        )

    # Base marker: visual only, so it can never block the dock approach.
    bx, by, _ = world.base
    parts.append(
        "<model name='base_marker'><static>true</static>"
        f"<link name='marker'>{sdf.pose(bx, by, 0.005)}"
        "<visual name='visual'>"
        f"{sdf.cylinder_geometry(0.5, 0.01)}{sdf.material((0.1, 0.6, 0.2, 0.9))}"
        "</visual></link></model>"
    )

    parts.append("</world>")
    parts.append("</sdf>")
    return sdf.pretty("".join(parts))


@dataclass(frozen=True)
class MeterEntry:
    """One robot for the EnergyMeter: its fleet id (the gz topic namespace),
    the spawned model's name (``husky/robot``: the vendor's, not ours), and the
    fleet YAML's ``meter:`` constants."""

    robot_id: str
    model_name: str
    meter: MeterSpec


def energy_meter_plugin(entries: Sequence[MeterEntry], publish_rate: float = 10.0) -> str:
    """The ``<plugin>`` element for ``mrexp_gz``'s world-level EnergyMeter."""
    robots = "".join(
        "<robot>"
        f"<id>{sdf.esc(e.robot_id)}</id><model>{sdf.esc(e.model_name)}</model>"
        f"<base_power>{sdf.fmt(e.meter.base_power)}</base_power>"
        f"<efficiency>{sdf.fmt(e.meter.efficiency)}</efficiency>"
        f"<rolling_coef>{sdf.fmt(e.meter.rolling_coef)}</rolling_coef>"
        "</robot>"
        for e in entries
    )
    return (
        f"<plugin filename='{sdf.ENERGY_METER}' name='mrexp::EnergyMeter'>"
        f"<publish_rate>{sdf.fmt(publish_rate)}</publish_rate>{robots}</plugin>"
    )


def write(
    world: WorldSpec,
    out_dir: Path,
    rough_height: float = ROUGH_HEIGHT,
    real_time_factor: float = REAL_TIME_FACTOR,
    sensors_render_engine: str | None = SENSORS_RENDER_ENGINE,
    energy_meters: Sequence[MeterEntry] = (),
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{world.name}.sdf"
    path.write_text(
        generate(
            world,
            rough_height,
            real_time_factor,
            sensors_render_engine=sensors_render_engine,
            energy_meters=energy_meters,
        ),
        encoding="utf-8",
    )
    return path


def default_out_dir() -> Path:
    """``src/mrexp_sim/worlds`` -- already on ``GZ_SIM_RESOURCE_PATH`` (Dockerfile)."""
    return Path(__file__).resolve().parents[1] / "worlds"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", nargs="*", help="world names (default: all)")
    parser.add_argument("-o", "--out-dir", type=Path, default=None)
    parser.add_argument(
        "--rough-height",
        type=float,
        default=ROUGH_HEIGHT,
        help=f"height of a rough slab in metres (default {ROUGH_HEIGHT})",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir or default_out_dir()
    for name in args.world or WorldSpec.available():
        world = WorldSpec.load(name)
        path = write(world, out_dir, args.rough_height)
        print(f"{world.name}: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
