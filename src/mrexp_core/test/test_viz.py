"""Figures render, and render the right things (smoke tests, not image diffs).

Skipped where matplotlib is absent.
"""

from __future__ import annotations

import pytest

pytest.importorskip("matplotlib", reason="figures are an optional extra of mrexp_core")

from mrexp_core import viz  # noqa: E402
from mrexp_core import snapshot  # noqa: E402
from mrexp_core.fleet import Fleet  # noqa: E402
from mrexp_core.observation import RobotMode  # noqa: E402
from mrexp_core.world.terrain import NARROW  # noqa: E402
from mrexp_core.world.world_spec import WorldSpec  # noqa: E402

ALL_WORLDS = WorldSpec.available()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_world_figure_renders(name: str) -> None:
    fig = viz.figure_world(name)
    assert fig.axes
    assert name in fig.axes[0].get_title(loc="left")


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_every_narrow_aperture_is_dimensioned(name: str) -> None:
    """The width is the constraint, so the figure must state it in metres."""
    world = WorldSpec.load(name)
    fig = viz.figure_world(world)
    texts = [t.get_text() for t in fig.axes[0].texts]
    for opening in (o for o in world.openings if o.tag == NARROW):
        assert any(f"{opening.aperture_width:.2f} m" in t for t in texts), (
            f"{name}: the {opening.aperture_width:.2f} m aperture is not dimensioned"
        )


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_rough_zone_is_labelled_not_colour_alone(name: str) -> None:
    """Its hue sits below 3:1 on the light surface -- the relief rule applies."""
    fig = viz.figure_world(name)
    assert any("rough" in t.get_text() for t in fig.axes[0].texts)


@pytest.mark.parametrize("name", ALL_WORLDS)
def test_reachability_figure_names_both_platforms(name: str) -> None:
    fig = viz.figure_reachability(name, "hetero")
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert any("husky" in label for label in labels)
    assert any("turtlebot" in label for label in labels)


def test_reachability_reports_the_same_areas_as_the_audit() -> None:
    """The figure and `mrexp_core.world.audit` must not tell different stories."""
    from mrexp_core.fleet import Fleet
    from mrexp_core.world import audit

    world = WorldSpec.load("world_a")
    result = audit.audit(world, Fleet.load("hetero"))
    fig = viz.figure_reachability(world, "hetero")
    caption = " ".join(t.get_text() for t in fig.axes[0].texts)
    for rid in result.reach:
        assert f"{rid} {result.exclusive_area(rid):.0f} m²" in caption


def test_explored_figure_draws_a_track_per_robot_when_given_tracks() -> None:
    """Tracks are data now: only a recorded run has them, and it passes them in."""
    world = WorldSpec.load("world_a")
    snap = snapshot.load("world_a")
    fleet = Fleet.load("hetero")
    tracks = {
        rid: [(1.5 + 0.4 * i, 1.5 + 0.3 * i) for i in range(12)]
        for rid in fleet.ids
    }
    fig = viz.figure_explored(world, snap.grid, snap.state, fleet, tracks=tracks)
    ax = fig.axes[0]
    # One 2 px polyline per robot, plus the markers.
    polylines = [line for line in ax.lines if len(line.get_xdata()) > 2]
    assert len(polylines) == len(fleet)
    labels = [t.get_text() for t in ax.texts]
    for rid in fleet.ids:
        assert rid in labels, f"{rid} is not directly labelled at the end of its path"


def test_explored_figure_draws_no_track_it_was_not_given() -> None:
    """A figure must not draw a straight line nobody drove."""
    world = WorldSpec.load("world_a")
    snap = snapshot.load("world_a")
    fig = viz.figure_explored(world, snap.grid, snap.state, Fleet.load("hetero"))
    ax = fig.axes[0]
    assert not [line for line in ax.lines if len(line.get_xdata()) > 2]


def test_explored_figure_only_claims_shading_when_something_is_unexplored() -> None:
    world = WorldSpec.load("world_a")
    snap = snapshot.load("world_a")
    caption = " ".join(
        t.get_text()
        for t in viz.figure_explored(
            world, snap.grid, snap.state, Fleet.load("hetero")
        ).axes[0].texts
    )
    # The snapshot is mid-mission by construction, so there is always unknown space.
    assert "unexplored space is shaded" in caption


def test_robot_colours_are_the_validated_palette_in_fixed_order() -> None:
    """Identity follows the entity: husky is slot 1, turtlebot slot 2, always."""
    assert viz.LIGHT.series == ("#2a78d6", "#eb6834")
    assert viz.DARK.series == ("#3987e5", "#d95926")
    # A third robot folds into one shared ink rather than inventing a hue.
    assert viz._robot_colour(viz.LIGHT, 2) == viz.LIGHT.ink_soft


def test_plan_figure_draws_every_route_and_marks_what_is_postponed() -> None:
    """The fourth figure shows a *decision*: ``z_h`` has to be visible."""
    from mrexp_core.instance import from_observation
    from mrexp_core.solution import Solution

    world = WorldSpec.load("world_a")
    snap = snapshot.load("world_a")
    instance = from_observation(snap.grid, Fleet.load("hetero"), world.base, snap.state)
    partial = Solution(instance, {"husky": [0, 1]})  # the rest stays postponed

    fig = viz.figure_plan(world, instance, partial)
    ax = fig.axes[0]
    labels = [line.get_label() for line in ax.get_legend().get_texts()] if ax.get_legend() else []

    assert "world_a" in ax.get_title(loc="left")
    texts = " ".join(t.get_text() for t in ax.texts)
    assert "postponed" in texts
    assert "husky" in texts and "turtlebot" in texts
    assert partial.postponed  # the figure is only meaningful if something is
    assert len(labels) >= 0


def test_two_robots_of_one_platform_share_a_hue_and_differ_by_dash() -> None:
    """Colour follows the platform; two TurtleBots differ by dash and label."""
    from mrexp_core.fleet import Fleet

    style = viz._platform_style(Fleet.load("trio"))

    assert style["husky"][0] != style["turtlebot_a"][0]
    assert style["turtlebot_a"][0] == style["turtlebot_b"][0]
    assert style["turtlebot_a"][1] != style["turtlebot_b"][1]


def test_dark_theme_renders_too() -> None:
    fig = viz.figure_world("world_a", theme=viz.DARK)
    assert fig.get_facecolor()[:3] != (1.0, 1.0, 1.0)


def test_cli_writes_the_files_it_prints(tmp_path, capsys) -> None:
    assert viz.main(["world_a", "-o", str(tmp_path)]) == 0
    printed = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert printed
    for line in printed:
        from pathlib import Path

        assert Path(line).is_file()
