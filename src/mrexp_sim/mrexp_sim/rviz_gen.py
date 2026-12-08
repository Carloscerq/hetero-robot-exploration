"""An RViz config for a given fleet, generated from the composition.

* the merged ``/map``, with each robot's ``/<id>/map`` unchecked;
* per robot, in its own colour: ``/scan``, global plan, local costmap, TF axes;
* the TF tree, unchecked.

    python -m mrexp_sim.rviz_gen hetero -o /tmp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

from mrexp_core.fleet import Fleet, FleetMember


def _rgb(color: tuple[float, float, float, float]) -> str:
    """RViz stores colours as a ``"r; g; b"`` string of 0-255 ints."""
    return "; ".join(str(int(round(255 * c))) for c in color[:3])


def _display(class_name: str, name: str, **kwargs: Any) -> dict[str, Any]:
    display = {"Class": class_name, "Name": name, "Enabled": True}
    display.update(kwargs)
    return display


def _map_display(name: str, topic: str, enabled: bool = True) -> dict[str, Any]:
    return {
        "Class": "rviz_default_plugins/Map",
        "Name": name,
        "Enabled": enabled,
        "Topic": {
            "Value": topic,
            # Latched, as every map publisher in this project is -- a volatile
            # subscription here shows an empty view for the first seconds of a
            # run and looks exactly like a map_merge that is not working.
            "Durability Policy": "Transient Local",
            "Reliability Policy": "Reliable",
            "Depth": 1,
            "History Policy": "Keep Last",
        },
        "Color Scheme": "map",
        "Draw Behind": True,
        "Alpha": 0.9,
        "Update Topic": {"Value": f"{topic}_updates"},
    }


def _robot_displays(member: FleetMember) -> list[dict[str, Any]]:
    rid = member.id
    color = _rgb(member.spec.body.color)
    scan_topic = member.spec.sensor.ros_scan_topic(rid)
    best_effort = {
        "Value": scan_topic,
        "Reliability Policy": "Best Effort",
        "Durability Policy": "Volatile",
        "Depth": 5,
        "History Policy": "Keep Last",
    }
    displays: list[dict[str, Any]] = [
        {
            "Class": "rviz_default_plugins/LaserScan",
            "Name": f"{rid}: scan",
            "Enabled": True,
            "Topic": best_effort,
            "Color": color,
            "Color Transformer": "FlatColor",
            "Size (m)": 0.04,
            "Style": "Points",
            "Decay Time": 0.0,
        },
        {
            "Class": "rviz_default_plugins/Path",
            "Name": f"{rid}: global plan",
            "Enabled": True,
            "Topic": {"Value": f"/{rid}/plan", "Depth": 1},
            "Color": color,
            "Line Style": "Lines",
            "Alpha": 1.0,
        },
        {
            "Class": "rviz_default_plugins/Map",
            "Name": f"{rid}: local costmap",
            # Off by default: three costmaps drawn on top of the merged map is
            # an unreadable screen. On when a robot is refusing to move.
            "Enabled": False,
            "Topic": {
                "Value": f"/{rid}/local_costmap/costmap",
                "Durability Policy": "Transient Local",
                "Depth": 1,
            },
            "Color Scheme": "costmap",
            "Alpha": 0.5,
        },
        {
            "Class": "rviz_default_plugins/Map",
            "Name": f"{rid}: own SLAM map",
            # Off by default, one click away: this is how you see which
            # robot's map has drifted when the merged map looks doubled.
            "Enabled": False,
            "Topic": {
                "Value": f"/{rid}/map",
                "Durability Policy": "Transient Local",
                "Depth": 1,
            },
            "Color Scheme": "map",
            "Alpha": 0.7,
        },
        {
            "Class": "rviz_default_plugins/Axes",
            "Name": f"{rid}: base",
            "Enabled": True,
            "Reference Frame": f"{rid}/base_link",
            "Length": 0.4,
            "Radius": 0.04,
        },
    ]
    return displays


def generate(fleet: Fleet, fixed_frame: str = "map") -> str:
    """The whole ``.rviz`` config for ``fleet``, as YAML text."""
    displays: list[dict[str, Any]] = [
        _display("rviz_default_plugins/Grid", "Grid", **{
            "Cell Size": 1.0,
            "Plane Cell Count": 40,
            "Color": "100; 100; 100",
            "Alpha": 0.3,
        }),
        # The merged map.
        _map_display("Merged map (/map)", "/map", enabled=True),
    ]
    for member in fleet:
        displays.extend(_robot_displays(member))
    displays.append(
        {
            "Class": "rviz_default_plugins/TF",
            "Name": "TF tree",
            # Expensive to draw with N robots, and the first thing to switch on
            # when nothing else appears -- an unprefixed frame shows up here as
            # two robots sharing one base_link.
            "Enabled": False,
            "Show Names": True,
            "Show Axes": True,
            "Show Arrows": False,
            "Marker Scale": 0.5,
        }
    )

    config: dict[str, Any] = {
        "Panels": [
            {
                "Class": "rviz_common/Displays",
                "Name": "Displays",
                "Property Tree Widget": {"Expanded": ["/Merged map (/map)1"]},
            },
            {"Class": "rviz_common/Views", "Name": "Views"},
            # Panel for sending each robot a Nav2 goal by hand.
            {"Class": "nav2_rviz_plugins/Navigation 2", "Name": "Navigation 2"},
        ],
        "Visualization Manager": {
            "Class": "",
            "Name": "root",
            "Displays": displays,
            "Global Options": {
                "Fixed Frame": fixed_frame,
                "Background Color": "48; 48; 48",
                "Frame Rate": 20,
            },
            "Tools": [
                {"Class": "rviz_default_plugins/MoveCamera"},
                {"Class": "rviz_default_plugins/Select"},
                {"Class": "rviz_default_plugins/Measure", "Line color": "128; 128; 0"},
                # Goal and initial pose go to the *first* robot's namespace by
                # default; the Navigation 2 panel is how the others are driven.
                {
                    "Class": "rviz_default_plugins/SetInitialPose",
                    "Topic": {"Value": f"/{fleet.ids[0]}/initialpose"},
                },
                {
                    "Class": "rviz_default_plugins/SetGoal",
                    "Topic": {"Value": f"/{fleet.ids[0]}/goal_pose"},
                },
            ],
            "Views": {
                "Current": {
                    "Class": "rviz_default_plugins/Orbit",
                    "Name": "Current View",
                    # Looking straight down: the merged map is the thing being
                    # judged and a 20 m world fits in one screen this way.
                    "Distance": 32.0,
                    "Pitch": 1.5698,
                    "Yaw": 1.5708,
                    "Focal Point": {"X": 10.0, "Y": 10.0, "Z": 0.0},
                    "Target Frame": fixed_frame,
                },
                "Saved": None,
            },
        },
        "Window Geometry": {"Height": 900, "Width": 1500, "Displays": {"collapsed": False}},
    }
    return (
        f"# GENERATED by mrexp_sim.rviz_gen for fleet {fleet.name!r}"
        f" ({', '.join(fleet.ids)}).\n"
        "# Do not edit: add a robot to configs/fleet/compositions/ instead\n"
        "# (docs/PLAN.md §S1).\n"
        + yaml.safe_dump(config, sort_keys=False, default_flow_style=False)
    )


def write(fleet: Fleet, out_dir: Path, fixed_frame: str = "map") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{fleet.name}.rviz"
    path.write_text(generate(fleet, fixed_frame), encoding="utf-8")
    return path


def default_out_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "rviz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fleet", nargs="?", default="hetero")
    parser.add_argument("-o", "--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    path = write(Fleet.load(args.fleet), args.out_dir or default_out_dir())
    print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
