"""The generated RViz config shows every robot in the composition."""

from __future__ import annotations

import pytest
import yaml

from mrexp_core.fleet import Fleet

from mrexp_sim import rviz_gen

FLEETS = ("hetero", "solo_husky", "solo_turtlebot")


def _config(fleet_name: str) -> dict:
    return yaml.safe_load(rviz_gen.generate(Fleet.load(fleet_name)))


def _displays(config: dict) -> list[dict]:
    return config["Visualization Manager"]["Displays"]


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_config_is_loadable_yaml_with_the_sections_rviz_needs(fleet_name):
    config = _config(fleet_name)
    assert set(config) >= {"Panels", "Visualization Manager", "Window Geometry"}
    assert config["Visualization Manager"]["Global Options"]["Fixed Frame"] == "map"


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_every_robot_in_the_composition_appears(fleet_name):
    """The actual point: no robot can be in the fleet and off the screen."""
    fleet = Fleet.load(fleet_name)
    names = [d["Name"] for d in _displays(_config(fleet_name))]
    for rid in fleet.ids:
        assert f"{rid}: scan" in names
        assert f"{rid}: base" in names
        assert f"{rid}: global plan" in names


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_the_merged_map_is_the_one_shown_by_default(fleet_name):
    """The merged map is on; per-robot maps are present but off."""
    displays = _displays(_config(fleet_name))
    merged = [d for d in displays if d.get("Topic", {}).get("Value") == "/map"]
    assert len(merged) == 1
    assert merged[0]["Enabled"] is True
    for member in Fleet.load(fleet_name):
        own = [
            d
            for d in displays
            if d.get("Topic", {}).get("Value") == f"/{member.id}/map"
        ]
        assert len(own) == 1
        assert own[0]["Enabled"] is False


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_map_displays_subscribe_transient_local(fleet_name):
    """Every map publisher in this project is latched. A volatile subscription
    shows an empty view for the first seconds of a run, which looks exactly
    like a map_merge that is not working."""
    for display in _displays(_config(fleet_name)):
        if display["Class"].endswith("/Map"):
            assert display["Topic"]["Durability Policy"] == "Transient Local"


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_scan_topics_are_the_ones_sensorspec_computes(fleet_name):
    fleet = Fleet.load(fleet_name)
    by_name = {d["Name"]: d for d in _displays(_config(fleet_name))}
    for member in fleet:
        display = by_name[f"{member.id}: scan"]
        assert display["Topic"]["Value"] == member.spec.sensor.ros_scan_topic(member.id)
        # Gazebo's sensor stream crosses the bridge best-effort; a reliable
        # subscription here silently shows nothing.
        assert display["Topic"]["Reliability Policy"] == "Best Effort"


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_robot_frames_are_prefixed(fleet_name):
    for display in _displays(_config(fleet_name)):
        frame = display.get("Reference Frame")
        if frame:
            assert "/" in frame, f"{display['Name']}: {frame!r} is not prefixed"


def test_each_robot_is_drawn_in_its_own_chassis_colour():
    """The same RGBA the SDF paints the chassis with, so a trail in RViz is the
    colour of the robot leaving it."""
    fleet = Fleet.load("hetero")
    by_name = {d["Name"]: d for d in _displays(_config("hetero"))}
    colors = {}
    for member in fleet:
        expected = rviz_gen._rgb(member.spec.body.color)
        assert by_name[f"{member.id}: scan"]["Color"] == expected
        colors[member.id] = expected
    assert len(set(colors.values())) == len(colors), (
        "two platforms share a colour -- configs/fleet/*.yaml should differ"
    )


def test_the_nav2_panel_is_present_for_sending_per_namespace_goals():
    """The goal panel, where the namespace is chosen."""
    config = _config("hetero")
    assert any("Navigation 2" in p["Class"] for p in config["Panels"])


def test_tf_tree_is_available_but_off():
    """Expensive to draw with N robots; the first thing to switch on when
    nothing appears -- an unprefixed frame shows up here as two robots sharing
    one base_link."""
    tf = [d for d in _displays(_config("hetero")) if d["Class"].endswith("/TF")]
    assert len(tf) == 1 and tf[0]["Enabled"] is False


def test_write_names_the_file_after_the_fleet(tmp_path):
    path = rviz_gen.write(Fleet.load("hetero"), tmp_path)
    assert path.name == "hetero.rviz"
    assert "GENERATED" in path.read_text(encoding="utf-8")
