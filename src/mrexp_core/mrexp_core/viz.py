"""Figures of the environments, of a mid-mission map and of the solver benchmarks.

    python -m mrexp_core.viz                     # every world: plain + reachability
    python -m mrexp_core.viz world_c --reach
    python -m mrexp_core.viz --explored world_a  # the stored mid-mission map
    python -m mrexp_core.viz --plan world_a      # routes: greedy, then the MILP
    python -m mrexp_core.viz --alns              # the benchmark figures
    python -m mrexp_core.viz --dark              # dark-surface variants, for slides

Robots own the first two hues (Husky blue, TurtleBot orange) in every figure;
rough terrain takes the third. Narrow passages are drawn as dimensioned
apertures in ink. Matplotlib is imported lazily.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np

from mrexp_core.fleet import Fleet
from mrexp_core.world import graph
from mrexp_core.world.grid import FREE, OCCUPIED, UNKNOWN, Grid
from mrexp_core.world.terrain import NARROW, ROUGH
from mrexp_core.world.world_spec import TaggedRect, WorldSpec

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from mrexp_core.observation import SimState


@dataclass(frozen=True)
class Theme:
    """Surfaces, ink and the three categorical hues, for light and dark surfaces."""

    surface: str
    ink: str            # primary text
    ink_soft: str       # secondary text
    ink_mute: str       # axes, grid, dimension lines
    wall: str
    free: str
    unknown: str
    series: tuple[str, str]   # robot identity, in fixed order
    zone: str                 # rough terrain
    zone_edge: str


LIGHT = Theme(
    surface="#fcfcfb",
    ink="#0b0b0b",
    ink_soft="#52514e",
    ink_mute="#8c8b85",
    wall="#52514e",
    free="#fcfcfb",
    unknown="#e4e3df",
    series=("#2a78d6", "#eb6834"),
    zone="#1baf7a",
    zone_edge="#15885f",
)

DARK = Theme(
    surface="#1a1a19",
    ink="#f0efec",
    ink_soft="#c3c2b7",
    ink_mute="#7a7971",
    wall="#c3c2b7",
    free="#242423",
    unknown="#1f1f1e",
    series=("#3987e5", "#d95926"),
    zone="#199e70",
    zone_edge="#2bbd8a",
)


def _mpl(theme: Theme):
    """Import matplotlib, configure it headless, and return the module."""
    try:
        import matplotlib
    except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
        raise SystemExit(
            "matplotlib is needed for figures but not installed.\n"
            "It ships in requirements/mrexp.txt, so the container has it:\n"
            "  docker exec -w /workspace mrexp-dev python3 -m mrexp_core.viz\n"
            "To plot on the host instead: uv pip install matplotlib"
        ) from exc
    matplotlib.use("Agg")  # no display: these are files, and experiments run headless
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
            "text.color": theme.ink,
            "axes.labelcolor": theme.ink_soft,
            "xtick.color": theme.ink_mute,
            "ytick.color": theme.ink_mute,
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "figure.dpi": 170,
        }
    )
    return plt


def _robot_colour(theme: Theme, index: int) -> str:
    """Fixed order, never cycled: a third robot folds into one shared ink."""
    if index < len(theme.series):
        return theme.series[index]
    return theme.ink_soft


def _draw_base_grid(ax: "Axes", grid: Grid, theme: Theme) -> None:
    """Occupancy as the base layer, in neutrals only."""
    from matplotlib.colors import ListedColormap

    lut = {UNKNOWN: 0, FREE: 1, OCCUPIED: 2}
    image = np.vectorize(lut.get)(grid.occupancy).astype(np.uint8)
    sx, sy = grid.geom.size_m
    ax.imshow(
        image,
        origin="lower",                 # grid row 0 is y = 0, as in the metric frame
        extent=(0.0, sx, 0.0, sy),
        cmap=ListedColormap([theme.unknown, theme.free, theme.wall]),
        vmin=0,
        vmax=2,
        interpolation="nearest",
        zorder=1,
    )


def _frame(ax: "Axes", world: WorldSpec, theme: Theme) -> None:
    sx, sy = world.size
    ax.set_xlim(-0.6, sx + 0.6)
    ax.set_ylim(-0.6, sy + 0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("metres")
    ax.set_ylabel("metres")
    ax.set_xticks(np.arange(0, sx + 1, 5))
    ax.set_yticks(np.arange(0, sy + 1, 5))
    ax.tick_params(length=3, width=0.6)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(theme.ink_mute)
        spine.set_linewidth(0.6)


def _draw_rough_zones(
    ax: "Axes", zones: Iterable[TaggedRect], theme: Theme, label: bool = True
) -> bool:
    """Rough terrain: the one area fill, and the one that needs a hue."""
    from matplotlib.patches import Rectangle

    drawn = False
    for zone in (z for z in zones if z.tag == ROUGH):
        x0, y0, x1, y1 = zone.rect
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor=theme.zone,
                edgecolor=theme.zone_edge,
                linewidth=1.2,
                alpha=0.38,
                zorder=2,
            )
        )
        if label:
            # This hue is below 3:1 contrast on the light surface; never use it alone.
            ax.annotate(
                "rough\nHusky only",
                xy=(0.5 * (x0 + x1), 0.5 * (y0 + y1)),
                ha="center",
                va="center",
                fontsize=7.5,
                color=theme.ink,
                zorder=6,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": theme.surface,
                    "edgecolor": theme.zone_edge,
                    "linewidth": 0.8,
                    "alpha": 0.92,
                },
            )
        drawn = True
    return drawn


def _draw_narrow_apertures(
    ax: "Axes", openings: Iterable[TaggedRect], theme: Theme, note: str = "TurtleBot only"
) -> bool:
    """Dimension every narrow gap, floor-plan style, in ink."""
    drawn = False
    for opening in (o for o in openings if o.tag == NARROW):
        x0, y0, x1, y1 = opening.rect
        dx, dy = x1 - x0, y1 - y0
        horizontal = dx >= dy          # the gap runs along x
        width = opening.aperture_width
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        if horizontal:
            ax.annotate(
                "",
                xy=(x0, cy),
                xytext=(x1, cy),
                arrowprops={
                    "arrowstyle": "|-|,widthA=0.3,widthB=0.3",
                    "color": theme.ink,
                    "linewidth": 1.1,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
                zorder=6,
            )
            text_xy, offset, ha, va = (cx, y1), (0, 14), "center", "bottom"
        else:
            ax.annotate(
                "",
                xy=(cx, y0),
                xytext=(cx, y1),
                arrowprops={
                    "arrowstyle": "|-|,widthA=0.3,widthB=0.3",
                    "color": theme.ink,
                    "linewidth": 1.1,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
                zorder=6,
            )
            text_xy, offset, ha, va = (x1, cy), (14, 0), "left", "center"

        ax.annotate(
            f"{width:.2f} m\n{note}",
            xy=text_xy,
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.5,
            color=theme.ink,
            zorder=7,
            arrowprops={
                "arrowstyle": "-",
                "color": theme.ink_mute,
                "linewidth": 0.7,
                "shrinkA": 1,
                "shrinkB": 1,
            },
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": theme.surface,
                "edgecolor": theme.ink_mute,
                "linewidth": 0.8,
                "alpha": 0.92,
            },
        )
        drawn = True
    return drawn


def _draw_base_and_spawns(
    ax: "Axes", world: WorldSpec, fleet: Fleet | None, theme: Theme
) -> None:
    bx, by, _ = world.base
    ax.plot(
        [bx],
        [by],
        marker="s",
        markersize=8,
        markerfacecolor=theme.surface,
        markeredgecolor=theme.ink,
        markeredgewidth=1.6,
        zorder=8,
        linestyle="none",
    )
    ax.annotate(
        "base",
        xy=(bx, by),
        xytext=(0, -13),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=7.5,
        color=theme.ink_soft,
        zorder=8,
    )
    if fleet is None:
        return
    for index, member in enumerate(fleet):
        x, y, _ = world.spawn_pose(member.spec.name, member.index)
        colour = _robot_colour(theme, index)
        ax.plot(
            [x],
            [y],
            marker="o",
            markersize=8,
            markerfacecolor=colour,
            # A surface ring keeps the marker legible where it overlaps a track.
            markeredgecolor=theme.surface,
            markeredgewidth=1.6,
            linestyle="none",
            zorder=8,
        )
        ax.annotate(
            member.id,
            xy=(x, y),
            xytext=(11, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.5,
            color=theme.ink_soft,
            zorder=8,
        )


def _caption(ax: "Axes", text: str, theme: Theme) -> None:
    """Anchored to the axes so it stacks under the legend."""
    ax.annotate(
        text,
        xy=(0.0, -0.155),
        xycoords="axes fraction",
        ha="left",
        va="top",
        fontsize=7.5,
        color=theme.ink_soft,
        annotation_clip=False,
    )


def _legend(ax: "Axes", handles: list, theme: Theme) -> None:
    """A frameless legend row in the header, never over the map."""
    if len(handles) < 2:
        return  # one series needs no legend box; the title names it
    legend = ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.085),
        ncols=min(len(handles), 3),
        fontsize=7.5,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.4,
        borderpad=0.0,
        labelcolor=theme.ink_soft,
    )
    legend.set_zorder(9)


def figure_world(
    world: WorldSpec | str,
    fleet: Fleet | str | None = "hetero",
    theme: Theme = LIGHT,
) -> "Figure":
    """What the world is: ground-truth geometry and the terrain that gates it."""
    world = WorldSpec.load(world) if isinstance(world, str) else world
    fleet = Fleet.load(fleet) if isinstance(fleet, str) else fleet
    plt = _mpl(theme)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    grid = world.to_grid()
    fig, ax = plt.subplots(figsize=_figsize(world))
    _draw_base_grid(ax, grid, theme)
    has_zone = _draw_rough_zones(ax, world.zones, theme)
    has_narrow = _draw_narrow_apertures(ax, world.openings, theme)
    _draw_base_and_spawns(ax, world, fleet, theme)
    _frame(ax, world, theme)

    ax.set_title(f"{world.name} — the world both tiers simulate")
    handles: list = []
    if has_zone:
        handles.append(Patch(facecolor=theme.zone, edgecolor=theme.zone_edge,
                             alpha=0.38, label="rough zone"))
    if has_narrow:
        handles.append(Line2D([], [], color=theme.ink, linewidth=1.1,
                              marker="|", label="narrow aperture"))
    handles.append(Line2D([], [], color=theme.ink, linewidth=0, marker="s",
                          markerfacecolor=theme.surface, markeredgewidth=1.6,
                          markersize=8, label="base"))
    _legend(ax, handles, theme)

    free_area = float(grid.free_mask().sum()) * grid.resolution**2
    _caption(
        ax,
        f"{world.size[0]:.0f} × {world.size[1]:.0f} m at {world.resolution} m/cell · "
        f"{free_area:.0f} m² free\n"
        f"generated from configs/worlds/{world.name}.yaml — the same file "
        "mrexp_sim turns into the Gazebo SDF",
        theme,
    )
    return fig


def figure_reachability(
    world: WorldSpec | str,
    fleet: Fleet | str = "hetero",
    theme: Theme = LIGHT,
) -> "Figure":
    """Why ``a_rh`` binds: the area each platform alone can reach, flood-filled
    from its spawn pose with its own clearance and terrain mask.
    """
    world = WorldSpec.load(world) if isinstance(world, str) else world
    fleet = Fleet.load(fleet) if isinstance(fleet, str) else fleet
    plt = _mpl(theme)
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    grid = world.to_grid()
    fig, ax = plt.subplots(figsize=_figsize(world))
    _draw_base_grid(ax, grid, theme)

    masks: dict[str, np.ndarray] = {}
    for member in fleet:
        spec = member.spec
        allowed = graph.traversable(
            grid, spec.terrain, clearance_m=spec.body.inscribed_radius, optimistic=False
        )
        start = graph.nearest_allowed(
            allowed, grid.geom.world_to_cell(*world.spawn_pose(spec.name, member.index)[:2])
        )
        masks[member.id] = (
            graph.reachable(allowed, start) if start else np.zeros(grid.geom.shape, bool)
        )

    sx, sy = grid.geom.size_m
    cell_area = grid.resolution**2
    handles: list = []
    areas: list[str] = []
    for index, (rid, mask) in enumerate(masks.items()):
        others = np.zeros_like(mask)
        for other_id, other in masks.items():
            if other_id != rid:
                others |= other
        exclusive = mask & ~others
        colour = _robot_colour(theme, index)
        ax.imshow(
            np.ma.masked_where(~exclusive, exclusive.astype(float)),
            origin="lower",
            extent=(0.0, sx, 0.0, sy),
            cmap=ListedColormap([colour]),
            vmin=0,
            vmax=1,
            alpha=0.45,
            interpolation="nearest",
            zorder=3,
        )
        area = float(exclusive.sum()) * cell_area
        handles.append(Patch(facecolor=colour, alpha=0.45, label=f"{rid} only"))
        areas.append(f"{rid} {area:.0f} m²")

    _draw_narrow_apertures(ax, world.openings, theme)
    if _draw_rough_zones(ax, world.zones, theme, label=False):
        # The band is visible here too, so it needs its key.
        handles.append(Patch(facecolor=theme.zone, edgecolor=theme.zone_edge,
                             alpha=0.38, label="rough zone"))
    _draw_base_and_spawns(ax, world, fleet, theme)
    _frame(ax, world, theme)
    ax.set_title(f"{world.name} — where only one platform can go")
    _legend(ax, handles, theme)
    _caption(
        ax,
        "exclusive reachable area: flood-filled from each spawn pose with that\n"
        "platform's own footprint clearance and terrain mask · " + " · ".join(areas),
        theme,
    )
    return fig


def figure_explored(
    world: WorldSpec,
    grid: Grid,
    state: "SimState",
    fleet: Fleet,
    theme: Theme = LIGHT,
    title: str | None = None,
    tracks: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> "Figure":
    """What the robots did: the explored map and each robot's travelled path.

    ``grid`` and ``state`` come from a snapshot or a run; ``tracks`` are omitted
    when not given.
    """
    plt = _mpl(theme)
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=_figsize(world))
    _draw_base_grid(ax, grid, theme)
    _draw_rough_zones(ax, world.zones, theme, label=False)
    _draw_base_and_spawns(ax, world, None, theme)

    handles: list = []
    for index, member in enumerate(fleet):
        rid = member.id
        track = (tracks or {}).get(rid, ())
        colour = _robot_colour(theme, index)
        if len(track) > 1:
            xs, ys = zip(*track)
            ax.plot(xs, ys, color=colour, linewidth=2.0, solid_capstyle="round",
                    zorder=5, alpha=0.95)
        obs = state.robot(rid)
        ax.plot(
            [obs.pose[0]],
            [obs.pose[1]],
            marker="o",
            markersize=9,
            markerfacecolor=colour,
            markeredgecolor=theme.surface,
            markeredgewidth=2.0,
            linestyle="none",
            zorder=8,
        )
        # Direct label at the end of the path, so identity is never colour alone.
        side = 1 if index % 2 == 0 else -1
        ax.annotate(
            rid,
            xy=obs.pose[:2],
            xytext=(12 * side, 9 * side),
            textcoords="offset points",
            ha="left" if side > 0 else "right",
            va="center",
            fontsize=8,
            color=theme.ink,
            zorder=9,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": theme.surface,
                "edgecolor": colour,
                "linewidth": 0.9,
                "alpha": 0.94,
            },
        )
        handles.append(
            Line2D([], [], color=colour, linewidth=2.0,
                   label=f"{rid} · {obs.distance:.0f} m · {obs.energy_used:.2f} Wh")
        )

    _frame(ax, world, theme)
    ax.set_title(title or f"{world.name} — explored map, t = {state.time:.0f} s")
    _legend(ax, handles, theme)
    unexplored = int(grid.unknown_mask().sum())
    _caption(
        ax,
        f"coverage {state.coverage:.0%} of observable free area · "
        f"fleet energy {state.total_energy_used:.2f} Wh · "
        f"{state.total_distance:.0f} m travelled"
        + ("\nunexplored space is shaded" if unexplored else ""),
        theme,
    )
    return fig


def _platform_style(fleet) -> dict[str, tuple[int, object]]:
    """Robot id -> (hue index, dash pattern). One hue per platform; copies of the
    same platform differ by dash pattern.
    """
    dashes = ["solid", (0, (5, 1.6)), (0, (1.4, 1.4))]
    order: list[str] = []
    seen: dict[str, int] = {}
    style: dict[str, tuple[int, object]] = {}
    for member in fleet:
        spec = member.spec.name
        if spec not in order:
            order.append(spec)
        nth = seen.get(spec, 0)
        seen[spec] = nth + 1
        style[member.id] = (order.index(spec), dashes[min(nth, len(dashes) - 1)])
    return style


def _route_polyline(instance, robot: str, nodes: Sequence[int]):
    """The route along the traversable graph, via :mod:`mrexp_core.routes`."""
    from mrexp_core import routes

    return routes.route_polyline(instance, robot, nodes)


def figure_plan(
    world: WorldSpec,
    instance,
    solution,
    theme: Theme = LIGHT,
    title: str | None = None,
    refs=None,
) -> "Figure":
    """What the planner decided: subareas, routes, and what it postponed.

    Served subareas get a solid outline, postponed ones a dotted outline.
    """
    plt = _mpl(theme)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=_figsize(world))
    _draw_base_grid(ax, instance.grid, theme)
    _draw_rough_zones(ax, world.zones, theme, label=False)

    for h, sub in enumerate(instance.subareas):
        xmin, ymin, xmax, ymax = sub.bounds_m
        served = solution.owner(h) is not None
        ax.add_patch(
            Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                facecolor="none",
                edgecolor=theme.ink_mute if served else theme.ink_soft,
                linewidth=0.7,
                linestyle="solid" if served else (0, (1, 2)),
                zorder=3,
            )
        )
        ax.plot(
            [sub.rep_pose[0]],
            [sub.rep_pose[1]],
            marker="o" if served else "x",
            markersize=3.0 if served else 4.0,
            color=theme.ink_soft,
            linestyle="none",
            zorder=6,
        )

    _draw_base_and_spawns(ax, world, None, theme)

    style = _platform_style(instance.fleet)
    handles: list = []
    for order, rid in enumerate(instance.robots):
        route = solution.routes[rid]
        hue, dash = style[rid]
        colour = _robot_colour(theme, hue)
        nodes = [
            instance.origin_node[rid],
            *(instance.node_of_subarea[instance.subareas[h].id] for h in route.stops),
            instance.base_node,
        ]
        xs, ys = _route_polyline(instance, rid, nodes)
        if xs:
            ax.plot(
                xs,
                ys,
                color=colour,
                linestyle=dash,
                linewidth=2.0,
                solid_capstyle="round",
                zorder=5,
                alpha=0.95,
            )
        origin_cell = instance.node_cells[rid][instance.origin_node[rid]]
        ox, oy = instance.grid.geom.cell_to_world(*origin_cell)
        ax.plot(
            [ox],
            [oy],
            marker="o",
            markersize=9,
            markerfacecolor=colour,
            markeredgecolor=theme.surface,
            markeredgewidth=2.0,
            linestyle="none",
            zorder=8,
        )
        # Robots of one platform spawn close together; fan out their labels.
        side = 1 if order % 2 == 0 else -1
        ax.annotate(
            rid,
            xy=(ox, oy),
            xytext=(12 * side, 9 * side),
            textcoords="offset points",
            ha="left" if side > 0 else "right",
            va="center",
            fontsize=8,
            color=theme.ink,
            zorder=9,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": theme.surface,
                "edgecolor": colour,
                "linewidth": 0.9,
                "alpha": 0.94,
            },
        )
        handles.append(
            Line2D(
                [],
                [],
                color=colour,
                linestyle=dash,
                linewidth=2.0,
                label=(
                    f"{rid} · {len(route.stops)} subareas · "
                    f"{route.time:.0f} s · {route.energy:.2f} Wh"
                ),
            )
        )

    _frame(ax, world, theme)
    ax.set_title(title or f"{world.name} — plan, {instance.n_subareas} subareas")
    _legend(ax, handles, theme)

    caption = (
        f"makespan {solution.makespan:.0f} s · fleet energy "
        f"{solution.total_energy:.2f} Wh · {len(solution.assignment)} served, "
        f"{len(solution.postponed)} postponed (dotted)"
    )
    if refs is not None:
        from mrexp_core.metrics import objective

        caption += f"\nobjective {objective(solution, refs):.4f} at α = 0.5"
    _caption(ax, caption, theme)
    return fig


def read_rows(path: Path) -> list[dict]:
    """A benchmark CSV as rows of floats where they parse. Data, not a solve."""
    import csv

    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for row in rows:
        parsed: dict = {}
        for key, value in row.items():
            try:
                parsed[key] = float(value)
            except (TypeError, ValueError):
                parsed[key] = value
        out.append(parsed)
    return out


def _series_colours(theme: Theme) -> tuple[str, ...]:
    """The three categorical hues, in fixed order."""
    return (theme.series[0], theme.series[1], theme.zone)


MARKERS = ("o", "s", "^")


def figure_deadline_curve(rows: list[dict], theme: Theme = LIGHT):
    """Quality against the solve budget: mean over seeds per instance size, with
    the seed spread as a band. Log x axis; 250 ms is marked.
    """
    plt = _mpl(theme)
    import numpy as np

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    sizes = sorted({int(r["subareas"]) for r in rows})
    colours = _series_colours(theme)

    for index, size in enumerate(sizes):
        budgets = sorted({r["deadline_s"] for r in rows if int(r["subareas"]) == size})
        mean, low, high = [], [], []
        for budget in budgets:
            values = [
                r["improvement_pct"]
                for r in rows
                if int(r["subareas"]) == size and r["deadline_s"] == budget
            ]
            mean.append(float(np.mean(values)))
            low.append(min(values))
            high.append(max(values))
        colour = colours[index % len(colours)]
        ax.fill_between([b * 1000 for b in budgets], low, high, color=colour, alpha=0.14,
                        linewidth=0)
        ax.plot(
            [b * 1000 for b in budgets],
            mean,
            color=colour,
            linewidth=2.0,
            marker=MARKERS[index % len(MARKERS)],
            markersize=5,
            markeredgecolor=theme.surface,
            markeredgewidth=1.2,
            label=f"|H| = {size}",
            zorder=3,
        )
        ax.annotate(
            f"|H| = {size}",
            (budgets[-1] * 1000, mean[-1]),
            textcoords="offset points",
            xytext=(8, 0),
            color=theme.ink_soft,
            fontsize=9,
            va="center",
        )

    ax.axvline(250, color=theme.ink_mute, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(
        "§3.2 solve budget",
        (250, ax.get_ylim()[0]),
        textcoords="offset points",
        xytext=(6, 8),
        color=theme.ink_mute,
        fontsize=8,
    )
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 250, 500, 1000])
    from matplotlib.ticker import ScalarFormatter

    ax.get_xaxis().set_major_formatter(ScalarFormatter())
    ax.set_xlabel("solve deadline (ms, log scale)", color=theme.ink_soft)
    ax.set_ylabel("improvement on the greedy plan (%)", color=theme.ink_soft)
    ax.set_title("What a deadline buys", color=theme.ink, loc="left")
    ax.margins(x=0.12)
    _benchmark_axes(ax, theme)
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=theme.ink_soft)
    _caption(
        ax,
        "ALNS, warm-started from the greedy plan. Mean over seeds; band is the seed spread.",
        theme,
    )
    return fig


def figure_gap(rows: list[dict], theme: Theme = LIGHT):
    """Gap to the proven optimum, per instance size (only sizes the MILP closed)."""
    plt = _mpl(theme)
    import numpy as np

    closed = [r for r in rows if r.get("milp_status") == "optimal"]
    sizes = sorted({int(r["subareas"]) for r in closed})
    means = [
        float(np.mean([max(0.0, r["gap_pct"]) for r in closed if int(r["subareas"]) == s]))
        for s in sizes
    ]
    worst = [
        max(max(0.0, r["gap_pct"]) for r in closed if int(r["subareas"]) == s)
        for s in sizes
    ]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    positions = np.arange(len(sizes))
    ax.bar(positions, means, width=0.56, color=theme.series[0], zorder=3)
    ax.scatter(
        positions,
        worst,
        s=28,
        facecolor=theme.surface,
        edgecolor=theme.ink_soft,
        linewidth=1.2,
        zorder=4,
        label="worst seed",
    )
    for x, mean, high in zip(positions, means, worst):
        ax.annotate(
            f"{mean:.2f} %",
            (x, max(mean, high)),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            color=theme.ink_soft,
            fontsize=9,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([f"|H| = {s}" for s in sizes])
    ax.set_ylabel("gap to optimum (%)", color=theme.ink_soft)
    ax.set_title("How far from optimal, where optimal is known", color=theme.ink, loc="left")
    ax.set_ylim(0, max([*worst, 0.01]) * 1.45)
    _benchmark_axes(ax, theme)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=theme.ink_soft)
    _caption(
        ax,
        "Bar is the mean over seeds; marker is the worst seed. Only MILP-closed sizes.",
        theme,
    )
    return fig


def _benchmark_axes(ax, theme: Theme) -> None:
    """Recessive grid and axes: the data is the ink, the frame is not."""
    ax.set_facecolor(theme.surface)
    ax.figure.set_facecolor(theme.surface)
    ax.grid(True, axis="y", color=theme.ink_mute, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.ink_mute)
    ax.tick_params(colors=theme.ink_soft, labelsize=9)


def _figsize(world: WorldSpec) -> tuple[float, float]:
    sx, sy = world.size
    base = 6.4
    return (base, base * sy / sx) if sx >= sy else (base * sx / sy, base)


def default_out_dir() -> Path:
    from mrexp_core import paths

    return paths.repo_root() / "docs" / "figures"


def _save(fig, path: Path) -> Path:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", nargs="*", help="world names (default: all)")
    parser.add_argument("--fleet", default="hetero")
    parser.add_argument("-o", "--out-dir", type=Path, default=None)
    parser.add_argument("--reach", action="store_true", help="only the reachability figure")
    parser.add_argument(
        "--explored",
        "--run",
        dest="run",
        action="store_true",
        help="also draw the stored mid-mission map (configs/snapshots/)",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="plan a mid-mission instance (greedy, then the MILP if it is small)"
        " and draw the routes",
    )
    parser.add_argument("--plan-limit", type=float, default=120.0,
                        help="seconds given to HiGHS for the plan figure")
    parser.add_argument("--plan-blocks", type=float, default=4.0,
                        help="subarea edge in metres; this is what sizes |H|")
    parser.add_argument("--plan-min-unknown", type=int, default=1,
                        help="drop blocks with less unexplored area than this (cells)")
    parser.add_argument(
        "--alns",
        action="store_true",
        help="only the §S3 benchmark figures, from the alns-bench.py CSVs",
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=None,
        help="where those CSVs live (default: docs/)",
    )
    parser.add_argument("--dark", action="store_true", help="dark-surface variants")
    args = parser.parse_args(argv)

    theme = DARK if args.dark else LIGHT
    suffix = "_dark" if args.dark else ""
    out_dir = args.out_dir or default_out_dir()
    written: list[Path] = []

    if args.alns:
        # Exclusive: these figures are about the solver, not a world.
        bench = args.bench_dir or default_out_dir().parent
        for stem, draw in (
            ("alns_deadline", figure_deadline_curve),
            ("alns_gap", figure_gap),
        ):
            source = bench / f"{stem}.csv"
            if not source.exists():
                print(f"missing {source} -- run tools/alns-bench.py first", file=sys.stderr)
                continue
            written.append(
                _save(draw(read_rows(source), theme), out_dir / f"{stem}{suffix}.png")
            )
        for path in written:
            print(path)
        return 0 if written else 1

    for name in args.world or WorldSpec.available():
        world = WorldSpec.load(name)
        if not args.reach:
            written.append(
                _save(figure_world(world, args.fleet, theme), out_dir / f"{name}{suffix}.png")
            )
        written.append(
            _save(
                figure_reachability(world, args.fleet, theme),
                out_dir / f"{name}_reachability{suffix}.png",
            )
        )
        if args.run:
            written.append(_save(_explored_figure(world, args.fleet, theme),
                                 out_dir / f"{name}_explored{suffix}.png"))
        if args.plan:
            plans = _plan_figures(
                world,
                args.fleet,
                theme,
                time_limit=args.plan_limit,
                block_m=args.plan_blocks,
                min_unknown_cells=args.plan_min_unknown,
            )
            for label, figure in plans:
                written.append(_save(figure, out_dir / f"{name}_{label}{suffix}.png"))

    for path in written:
        print(path)
    return 0


def _explored_figure(world: WorldSpec, fleet_name: str, theme: Theme):
    """The stored mid-mission map, drawn."""
    from mrexp_core import snapshot

    snap = snapshot.load(world.name)
    return figure_explored(
        world,
        snap.grid,
        snap.state,
        Fleet.load(fleet_name),
        theme,
        title=f"{world.name} — stored mid-mission map ({snap.state.coverage:.0%} covered)",
    )


def _plan_figures(
    world: WorldSpec,
    fleet: str,
    theme: Theme,
    *,
    time_limit: float = 120.0,
    block_m: float = 4.0,
    min_unknown_cells: int = 1,
):
    """The reference figure: a mid-mission instance, planned two ways.

    ``block_m`` and ``min_unknown_cells`` size ``|H|``, which decides whether
    HiGHS closes the instance within ``time_limit``.
    """
    from mrexp_core import snapshot
    from mrexp_core.instance import InstanceConfig, from_observation
    from mrexp_core.solvers import greedy
    from mrexp_core.world.partition import PartitionConfig

    config = InstanceConfig(
        partition=PartitionConfig(
            block_m=block_m,
            min_unknown_cells=min_unknown_cells,
            clearance_m=0.335,
        )
    )
    snap = snapshot.load(world.name)
    instance, baseline, refs = greedy.calibrate(
        from_observation(
            snap.grid, Fleet.load(fleet), world.base, snap.state, config=config
        )
    )
    out = [
        (
            "plan_greedy",
            figure_plan(
                world,
                instance,
                baseline.solution,
                theme,
                title=f"{world.name} — greedy baseline, {instance.n_subareas} subareas",
                refs=refs,
            ),
        )
    ]
    try:
        from mrexp_core.solvers import milp

        exact = milp.solve(instance, refs=refs, time_limit=time_limit)
        out.append(
            (
                "plan_milp",
                figure_plan(
                    world,
                    instance,
                    exact.solution,
                    theme,
                    title=(
                        f"{world.name} — MILP {exact.stats.status}, "
                        f"{instance.n_subareas} subareas"
                    ),
                    refs=refs,
                ),
            )
        )
    except Exception as exc:  # pragma: no cover - the MILP is an offline extra
        print(f"skipping the MILP figure: {exc}", file=sys.stderr)
    return out


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
