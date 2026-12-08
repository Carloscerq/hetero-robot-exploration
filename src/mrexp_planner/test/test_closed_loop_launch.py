"""The joins ``closed_loop.launch.py`` owns, without starting a simulator.

* bringup arguments must not revert to their own defaults;
* ``world`` and ``fleet`` must match between Gazebo and the planner;
* every node must set ``use_sim_time``.

Skips on the host without the ROS ``launch`` packages.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("launch", reason="needs the ROS launch packages")
pytest.importorskip("launch_ros")

from launch import LaunchContext  # noqa: E402
from launch.actions import (  # noqa: E402
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    TimerAction,
)
from launch_ros.actions import Node  # noqa: E402

from mrexp_core.fleet import Fleet  # noqa: E402

LAUNCH_FILE = (
    Path(__file__).resolve().parents[1] / "launch" / "closed_loop.launch.py"
)


@pytest.fixture(scope="module")
def launch_module():
    spec = importlib.util.spec_from_file_location("closed_loop_launch", LAUNCH_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["closed_loop_launch"] = module
    spec.loader.exec_module(module)
    return module


def _perform(value) -> str:
    """Resolve a str, a Substitution, or a list to a string."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "".join(_perform(v) for v in value)
    if hasattr(value, "perform"):
        return value.perform(LaunchContext())
    return str(value)


def _declared(module) -> dict[str, str]:
    out = {}
    for action in module.generate_launch_description().entities:
        if isinstance(action, DeclareLaunchArgument):
            out[action.name] = _perform(action.default_value)
    return out


def _yaml(value):
    """Resolve a substitution and parse the YAML scalar launch_ros stored."""
    if isinstance(value, (bool, int, float)):
        return value
    text = _perform(value)
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:  # pragma: no cover
        return text


def _params(node) -> dict:
    """Node parameters, parsed back from their YAML form."""
    merged: dict = {}
    for entry in node._Node__parameters:  # type: ignore[attr-defined]
        if not isinstance(entry, dict):
            continue
        for key, value in entry.items():
            merged[_yaml(key)] = _yaml(value)
    return merged


def _namespace(node) -> str:
    raw = getattr(node, "expanded_node_namespace", None) or None
    if raw is None or "unspecified" in str(raw):
        raw = node._Node__node_namespace  # type: ignore[attr-defined]
    return _perform(raw).lstrip("/")


def _executable(node) -> str:
    return _perform(node.node_executable)


def _nodes(actions) -> list:
    """Every ``Node`` the launch produces, timed or not (``truth_map`` isn't timed)."""
    out = [node for node in actions if isinstance(node, Node)]
    out += [
        node
        for timer in actions
        if isinstance(timer, TimerAction)
        for node in timer.actions
        if isinstance(node, Node)
    ]
    return out


def _fresh_module(name: str):
    """A separate import of the launch file, so one test's module-level state
    cannot leak into another's."""
    spec = importlib.util.spec_from_file_location(name, LAUNCH_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _setup(module, **overrides):
    """Run ``_setup`` with the declared defaults, plus any overrides."""
    context = LaunchContext()
    for name, value in {**_declared(module), **overrides}.items():
        context.launch_configurations[name] = str(value)
    return module._setup(context), context


def test_the_forced_bringup_arguments_are_what_s4_needs(launch_module):
    declared = _declared(launch_module)
    assert declared["ground_truth"] == "true"
    assert declared["slam"] == "true", (
        "SLAM runs for Nav2's costmaps; off leaves the global costmap with no "
        "static layer"
    )
    assert declared["map_merge"] == "true"
    assert declared["nav_map"] == "truth", (
        "S4 is 'first closed loop, KNOWN map': the costmaps read the world's "
        "own grid. The merge is sized to the explored area, so a pose past its "
        "edge is off the costmap and NavFn aborts the goal"
    )
    assert declared["rtf"] == "1.0", (
        "unthrottled, SLAM drops every scan as older than its TF and builds no "
        "map, and no wall-clock latency number means anything"
    )


def test_the_planner_defaults_match_the_stage(launch_module):
    declared = _declared(launch_module)
    assert declared["map_source"] == "truth"
    assert declared["solver"] == "alns"
    assert declared["deadline_s"] == "0.25"
    assert declared["budget_factor"] == "1.3"
    assert float(declared["block_m"]) >= 2.0
    assert declared["solve_once"] == "true", (
        "S4 runs must stay single-solve unless S5's loop is asked for"
    )
    assert declared["cycle_deadline_s"] == "0.5"
    assert declared["replan_on_reserve"] == "false", (
        "an S4 run is the single solve §S4 specifies"
    )
    assert declared["charge_policy"] == "on_reserve", (
        "charging at every nominal dock would add t_charge to every makespan"
    )
    assert declared["pose_source"] == "ground_truth"


def test_every_argument_has_a_description_or_is_obvious(launch_module):
    """`--show-args` is the authoritative list, so it has to read well."""
    described = {
        action.name: getattr(action, "description", "") or ""
        for action in launch_module.generate_launch_description().entities
        if isinstance(action, DeclareLaunchArgument)
    }
    plain = {"gui", "rviz", "log_level", "spawn_stagger", "seed", "leg_retries"}
    missing = [
        name
        for name, text in described.items()
        if name not in plain and (not text or len(text) < 20)
    ]
    assert not missing, f"arguments with no useful description: {missing}"


def test_bringup_is_included_with_world_and_fleet_threaded_through(launch_module):
    actions, _ = _setup(launch_module, world="world_c", fleet="hetero")
    includes = [a for a in actions if isinstance(a, IncludeLaunchDescription)]
    assert len(includes) == 1

    passed = {_perform(k): _perform(v) for k, v in includes[0].launch_arguments}
    assert passed["world"] == "world_c"
    assert passed["fleet"] == "hetero"
    assert passed["ground_truth"] == "true"
    assert passed["slam"] == "true"
    assert passed["map_merge"] == "true"
    assert passed["map_topic"] == "/map_truth", (
        "nav_map defaults to truth, so the static layer must not be pointed at "
        "the merge"
    )
    assert passed["rtf"] == "1.0"


def test_nav_map_is_the_one_switch_between_the_truth_grid_and_the_merge():
    """Both halves, because a switch that only works one way is not a switch."""
    for nav_map, topic, publisher in (
        ("truth", "/map_truth", True),
        ("slam", "/map", False),
    ):
        module = _fresh_module("cl_launch_nav_" + nav_map)
        actions, _ = _setup(module, nav_map=nav_map)

        include = next(a for a in actions if isinstance(a, IncludeLaunchDescription))
        passed = {_perform(k): _perform(v) for k, v in include.launch_arguments}
        assert passed["map_topic"] == topic, nav_map

        published = [n for n in _nodes(actions) if _executable(n) == "truth_map"]
        assert bool(published) is publisher, (
            f"nav_map={nav_map}: expected truth_map "
            f"{'present' if publisher else 'absent'}"
        )
        if publisher:
            params = _params(published[0])
            assert params["topic"] == topic, (
                "the publisher and the costmaps must name the same topic; a "
                "mismatch is a costmap with no static layer and no error"
            )
            assert params["frame_id"] == "map"


def test_the_truth_map_starts_with_bringup_not_on_a_timer(launch_module):
    """A static layer that misses its map waits a full update cycle for one."""
    actions, _ = _setup(launch_module)
    top_level = [n for n in actions if isinstance(n, Node)]
    assert [_executable(n) for n in top_level] == ["truth_map"]


def test_the_truth_map_publishes_the_same_world_gazebo_runs(launch_module):
    actions, _ = _setup(launch_module, world="world_c")
    truth_map = next(n for n in _nodes(actions) if _executable(n) == "truth_map")
    assert _params(truth_map)["world"] == "world_c"


def test_one_executor_and_one_energy_node_per_robot(launch_module):
    actions, _ = _setup(launch_module, fleet="hetero")
    fleet = Fleet.load("hetero")

    timers = [a for a in actions if isinstance(a, TimerAction)]
    assert len(timers) == 2, "expected the per-robot timer and the planner timer"

    nodes = [a for a in timers[0].actions if isinstance(a, Node)]
    assert len(nodes) == 2 * len(fleet.members)

    executables = sorted(_executable(n) for n in nodes)
    assert executables == sorted(
        ["energy_node", "route_executor"] * len(fleet.members)
    )

    assert {_namespace(n) for n in nodes} == set(fleet.ids)


def test_the_planner_comes_up_after_the_autonomy_stacks(launch_module):
    actions, _ = _setup(launch_module, fleet="hetero", spawn_stagger="8.0")
    timers = [a for a in actions if isinstance(a, TimerAction)]

    per_robot_at = float(_perform(timers[0].period))
    planner_at = float(_perform(timers[1].period))

    # bringup schedules the stacks at stagger*(N-1) + STACK_DELAY.
    expected = 8.0 * (len(Fleet.load("hetero").members) - 1) + launch_module.STACK_DELAY
    assert per_robot_at == pytest.approx(expected)
    assert planner_at == pytest.approx(expected + launch_module.PLANNER_DELAY)
    assert planner_at > per_robot_at


def test_every_node_runs_on_sim_time(launch_module):
    """Every node uses sim time."""
    actions, _ = _setup(launch_module)
    nodes = _nodes(actions)
    assert nodes
    for node in nodes:
        assert _params(node).get("use_sim_time") is True, (
            f"{_executable(node)} has no use_sim_time"
        )


def test_each_robots_id_reaches_its_own_nodes(launch_module):
    """One typo here drives the wrong robot, and the system looks healthy."""
    actions, _ = _setup(launch_module, fleet="hetero")
    timers = [a for a in actions if isinstance(a, TimerAction)]
    for node in timers[0].actions:
        params = _params(node)
        namespace = _namespace(node)
        assert params["robot_id"] == namespace, (
            f"robot_id {params['robot_id']!r} does not match namespace {namespace!r}"
        )
        assert params["robot_id"] in Fleet.load("hetero").ids


def test_the_planner_and_gazebo_cannot_disagree_about_the_world(launch_module):
    actions, _ = _setup(launch_module, world="world_b")
    include = next(a for a in actions if isinstance(a, IncludeLaunchDescription))
    bringup_world = {
        _perform(k): _perform(v) for k, v in include.launch_arguments
    }["world"]

    planner = next(n for n in _nodes(actions) if _executable(n) == "planner_node")
    params = _params(planner)
    assert params["world"] == bringup_world == "world_b"
    assert params["fleet"] == "hetero"


def test_an_unsimulated_fleet_is_refused_by_name(launch_module):
    """`trio` is parked (`simulated: false`); it must fail loudly, not spawn."""
    with pytest.raises(RuntimeError) as excinfo:
        _setup(launch_module, fleet="trio")
    assert "simulated: false" in str(excinfo.value)
    for name in Fleet.simulated_names():
        assert name in str(excinfo.value)


@pytest.mark.parametrize("fleet", Fleet.simulated_names())
def test_every_simulated_fleet_composes(fleet):
    """solo_husky, solo_turtlebot and hetero all have to launch."""
    spec = importlib.util.spec_from_file_location("cl_launch_" + fleet, LAUNCH_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["cl_launch_" + fleet] = module
    spec.loader.exec_module(module)

    actions, _ = _setup(module, fleet=fleet)
    timers = [a for a in actions if isinstance(a, TimerAction)]
    assert len(timers[0].actions) == 2 * len(Fleet.load(fleet).members)
