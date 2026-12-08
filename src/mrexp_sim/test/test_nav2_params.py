"""The generated Nav2 / slam_toolbox parameters."""

from __future__ import annotations

import pytest
import yaml

from mrexp_core.fleet import Fleet
from mrexp_core.world.world_spec import WorldSpec

from mrexp_sim import nav2_params

FLEETS = ("hetero", "solo_husky", "solo_turtlebot")


@pytest.fixture(scope="module")
def world():
    return WorldSpec.load("world_a")


def _params_of(tree: dict, robot_id: str, node: str) -> dict:
    return tree[robot_id][node]["ros__parameters"]


def _walk(obj):
    """Every (key, value) pair in a nested dict/list tree."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key, value
            yield from _walk(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk(item)


def _ros_parameter_blocks(tree: dict):
    """Each ``ros__parameters`` dict in the tree, with the path that reached it."""
    def rec(obj, path):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key == "ros__parameters":
                    yield path, value
                else:
                    yield from rec(value, path + (key,))

    yield from rec(tree, ())


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_tree_is_rooted_at_the_robot_id(fleet_name, world):
    """Robots are namespaced; the root key is the robot id."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        tree = nav2_params.nav2_params(member, world)
        assert list(tree) == [member.id]


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_every_robot_frame_is_prefixed(fleet_name, world):
    """Frames are prefixed; ``map`` is shared."""
    fleet = Fleet.load(fleet_name)
    frame_keys = {
        "robot_base_frame",
        "odom_frame",
        "base_frame",
        "local_frame",
        "global_frame",
        "map_frame",
        "base_frame_id",
        "odom_frame_id",
        "target_frame",
    }
    for member in fleet:
        trees = (
            nav2_params.nav2_params(member, world),
            nav2_params.slam_params(member, world),
        )
        seen = 0
        for tree in trees:
            for key, value in _walk(tree):
                if key in frame_keys and isinstance(value, str):
                    seen += 1
                    assert value == "map" or value.startswith(f"{member.id}/"), (
                        f"{member.id}: {key}={value!r} is neither the shared "
                        "'map' frame nor prefixed with the robot id -- robot "
                        "two's costmap would be reading robot one's TF"
                    )
        assert seen > 0, "no frame parameters found; the test has gone blind"


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_every_topic_is_namespaced_or_the_shared_map(fleet_name, world):
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        trees = (
            nav2_params.nav2_params(member, world),
            nav2_params.slam_params(member, world),
        )
        for tree in trees:
            for key, value in _walk(tree):
                if key in ("odom_topic", "scan_topic") and isinstance(value, str):
                    assert value.startswith(
                        f"/{member.id}/"
                    ), f"{member.id}: {key}={value!r} is not namespaced"


def test_scan_topic_is_the_one_sensorspec_computes(world):
    """The Husky's SLAM reads pointcloud_to_laserscan's output."""
    fleet = Fleet.load("hetero")
    for member in fleet:
        expected = member.spec.sensor.ros_scan_topic(member.id)
        slam = _params_of(nav2_params.slam_params(member, world), member.id, "slam_toolbox")
        assert slam["scan_topic"] == expected
        nav = nav2_params.nav2_params(member, world)
        local = nav[member.id]["local_costmap"]["local_costmap"]["ros__parameters"]
        assert local["obstacle_layer"]["scan"]["topic"] == expected


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_use_sim_time_is_set_on_every_single_node(fleet_name, world):
    """``use_sim_time`` in every ``ros__parameters`` block of every file."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        for tree in (
            nav2_params.nav2_params(member, world),
            nav2_params.slam_params(member, world),
        ):
            blocks = list(_ros_parameter_blocks(tree))
            assert blocks
            for path, params in blocks:
                assert params.get("use_sim_time") is True, (
                    f"{member.id}: {'/'.join(path)} has no use_sim_time: true"
                )


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_nav2_never_drives_faster_than_s_r(fleet_name, world):
    """Nav2 never exceeds ``s_r``."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        speed = member.spec.speed
        tree = nav2_params.nav2_params(member, world)
        follow = _params_of(tree, member.id, "controller_server")["FollowPath"]
        assert follow["desired_linear_vel"] == pytest.approx(speed)
        smoother = _params_of(tree, member.id, "velocity_smoother")
        assert smoother["max_velocity"][0] == pytest.approx(speed)
        assert smoother["min_velocity"][0] == pytest.approx(-speed)


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_footprint_and_inflation_come_from_the_body(fleet_name, world):
    """The circumscribed radius is Nav2's inflation radius."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        radius = member.spec.body.radius
        tree = nav2_params.nav2_params(member, world)
        round_body = nav2_params.body_is_round(member.spec)
        polygon = nav2_params.passes_narrow(member.spec) and not round_body
        for scope in ("local_costmap", "global_costmap"):
            params = tree[member.id][scope][scope]["ros__parameters"]
            if polygon:
                # A narrow-capable *rectangle* gets the polygon, so a_rh's
                # promise is one Nav2 can keep. See
                # test_only_a_narrow_capable_rectangle_gets_a_polygon_footprint.
                assert "robot_radius" not in params
                assert params["footprint"].startswith("[[")
            elif round_body:
                # A cylinder is a circle at its TRUE radius, not the diagonal
                # of the square its `d x d` body spec looks like.
                assert params["robot_radius"] == pytest.approx(
                    member.spec.body.inscribed_radius
                )
            else:
                assert params["robot_radius"] == pytest.approx(radius)
            inflation = params["inflation_layer"]["inflation_radius"]
            assert inflation == pytest.approx(nav2_params.inflation_radius(member.spec))
            floor = (
                member.spec.body.inscribed_radius
                if (polygon or round_body)
                else radius
            )
            assert inflation > floor, "inflation inside the footprint does nothing"


def test_the_husky_does_not_fit_world_a_s_narrow_doorway(world):
    """The Husky's footprint doesn't fit world_a's doorway."""
    fleet = Fleet.load("hetero")
    doorway = 0.6  # configs/worlds/world_a.yaml, the 'narrow' opening
    husky = fleet.spec("husky")
    turtlebot = fleet.spec("turtlebot")
    assert 2 * husky.body.inscribed_radius > doorway
    assert 2 * turtlebot.body.inscribed_radius < doorway


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_costmaps_are_gridded_like_tier_one(fleet_name, world):
    """Costmap and SLAM resolutions are the world YAML's."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        tree = nav2_params.nav2_params(member, world)
        for scope in ("local_costmap", "global_costmap"):
            params = tree[member.id][scope][scope]["ros__parameters"]
            assert params["resolution"] == pytest.approx(world.resolution)
        slam = _params_of(nav2_params.slam_params(member, world), member.id, "slam_toolbox")
        assert slam["resolution"] == pytest.approx(world.resolution)


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_sensor_range_reaches_the_costmap(fleet_name, world):
    """Nav2's 2.5 m obstacle default would throw away three quarters of the
    Husky's 20 m Velodyne."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        rho = member.spec.sensor.range_max
        tree = nav2_params.nav2_params(member, world)
        for scope in ("local_costmap", "global_costmap"):
            params = tree[member.id][scope][scope]["ros__parameters"]
            if "obstacle_layer" not in params["plugins"]:
                continue  # the TB4's global costmap: no live layer
            scan = params["obstacle_layer"]["scan"]
            assert scan["obstacle_max_range"] == pytest.approx(rho)
            assert scan["raytrace_max_range"] >= rho


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_unknown_space_is_plannable(fleet_name, world):
    """An exploration planner must be able to route *into* unmapped territory.
    This is the opposite of the usual Nav2 posture, hence the explicit test."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        tree = nav2_params.nav2_params(member, world)
        assert _params_of(tree, member.id, "planner_server")["GridBased"]["allow_unknown"]
        global_costmap = tree[member.id]["global_costmap"]["global_costmap"][
            "ros__parameters"
        ]
        # False: unmapped cells read as free so NavFn plans through them.
        assert global_costmap["track_unknown_space"] is False


#: The nodes that publish a velocity command, and so must agree with the
#: vendor's ``cmd_vel`` subscriber about the message shape.
CMD_VEL_NODES = ("controller_server", "behavior_server", "velocity_smoother")


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_cmd_vel_shape_defaults_to_unstamped(fleet_name, world):
    """The default is ``Twist``, for a caller that does not know the platform."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        tree = nav2_params.nav2_params(member, world)
        for node in CMD_VEL_NODES:
            assert _params_of(tree, member.id, node)["enable_stamped_cmd_vel"] is False


def test_cmd_vel_shape_is_per_platform(world):
    """The vendors disagree: the A200 wants ``TwistStamped``, the TB4 ``Twist``."""
    fleet = Fleet.load("hetero")
    shapes = {"husky": True, "turtlebot": False}
    trees = yaml.safe_load(
        nav2_params.generate(fleet, world, stamped_cmd_vel=shapes)["nav2_husky"]
    )
    for node in CMD_VEL_NODES:
        assert trees["husky"][node]["ros__parameters"]["enable_stamped_cmd_vel"] is True

    tb4 = yaml.safe_load(
        nav2_params.generate(fleet, world, stamped_cmd_vel=shapes)["nav2_turtlebot"]
    )
    for node in CMD_VEL_NODES:
        assert tb4["turtlebot"][node]["ros__parameters"]["enable_stamped_cmd_vel"] is False


def test_cmd_vel_shape_matches_drive_check_profiles(world):
    """``tools/drive-check.py``'s PROFILES must agree."""
    import importlib.util
    from mrexp_core import paths

    spec = importlib.util.spec_from_file_location(
        "drive_check", paths.repo_root() / "tools" / "drive-check.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    import importlib.util as _u
    bspec = _u.spec_from_file_location(
        "bringup_launch_cmdvel",
        paths.repo_root() / "src" / "mrexp_sim" / "launch" / "bringup.launch.py",
    )
    bringup = _u.module_from_spec(bspec)
    import sys
    sys.modules["bringup_launch_cmdvel"] = bringup
    bspec.loader.exec_module(bringup)

    for platform_key, profile_key in [
        ("clearpath_husky_a200", "clearpath"),
        ("turtlebot4", "turtlebot4"),
    ]:
        assert (
            bringup.PLATFORMS[platform_key].stamped_cmd_vel
            is module.PROFILES[profile_key]["stamped"]
        ), f"{platform_key} and drive-check's {profile_key!r} profile disagree"


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_the_controller_is_not_mppi(fleet_name, world):
    """Regulated Pure Pursuit, not MPPI (CPU)."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        follow = _params_of(
            nav2_params.nav2_params(member, world), member.id, "controller_server"
        )["FollowPath"]
        assert "mppi" not in follow["plugin"].lower()
        assert "mppi" not in follow["primary_controller"].lower()


def _managed(tree: dict, robot_id: str) -> set[str]:
    mgr = tree[robot_id].get("lifecycle_manager_navigation")
    return set(mgr["ros__parameters"]["node_names"]) if mgr else set()


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_lifecycle_manager_manages_exactly_what_is_configured(fleet_name, world):
    """The managed lifecycle nodes match the launched ones; ``slam_toolbox`` is
    not managed.
    """
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        for smoother in (True, False):
            tree = nav2_params.nav2_params(member, world, velocity_smoother=smoother)
            managed = _managed(tree, member.id)
            configured = {
                key
                for key in tree[member.id]
                if key
                not in ("local_costmap", "global_costmap", "lifecycle_manager_navigation")
            }
            assert managed == configured
            assert ("velocity_smoother" in managed) is smoother


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_slam_drives_its_own_lifecycle_not_nav2_s_manager(fleet_name, world):
    """``slam_toolbox`` is driven by ``EmitEvent``, not ``nav2_lifecycle_manager``,
    and is told no manager will bond with it.
    """
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        tree = nav2_params.nav2_params(member, world, slam=True)
        assert "slam_toolbox" not in _managed(tree, member.id)
        slam = _params_of(
            nav2_params.slam_params(member, world), member.id, "slam_toolbox"
        )
        assert slam["use_lifecycle_manager"] is False
    assert "slam_toolbox" not in nav2_params.LIFECYCLE_NODES


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_bt_navigator_is_activated_last(fleet_name, world):
    """It starts asking the other servers for plans the moment it is active."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        order = _params_of(
            nav2_params.nav2_params(member, world), member.id, "lifecycle_manager_navigation"
        )["node_names"]
        assert order.index("bt_navigator") > order.index("planner_server")
        assert order.index("bt_navigator") > order.index("controller_server")
        assert order.index("bt_navigator") > order.index("behavior_server")


def test_slam_only_bringup_configures_no_nav2_stack(world):
    """``nav2:=false slam:=true`` is a legitimate configuration -- it is how the
    merged map gets looked at without Nav2 in the way -- and it needs no
    lifecycle manager, because SLAM drives itself."""
    member = Fleet.load("hetero")["husky"]
    tree = nav2_params.nav2_params(member, world, slam=True, nav2=False)
    assert tree == {"husky": {}}


def test_no_manager_is_configured_when_nothing_needs_managing(world):
    """``slam:=false nav2:=false`` launches no lifecycle manager."""
    member = Fleet.load("hetero")["husky"]
    tree = nav2_params.nav2_params(member, world, slam=False, nav2=False)
    assert tree == {"husky": {}}


def test_nav2_without_slam_does_not_wait_on_a_node_that_is_not_running(world):
    """``slam:=false`` with ground-truth localization: Nav2 must not be waiting
    on a slam_toolbox nobody launched, or the whole stack hangs in
    'configuring' with only a timeout to show for it."""
    member = Fleet.load("hetero")["husky"]
    tree = nav2_params.nav2_params(member, world, slam=False, nav2=True)
    assert "slam_toolbox" not in _managed(tree, "husky")
    assert "controller_server" in _managed(tree, "husky")


def test_ground_truth_mode_silences_slam_s_tf_but_keeps_it_mapping(world):
    """Ground-truth mode: slam_toolbox keeps mapping but doesn't publish TF."""
    member = Fleet.load("hetero")["husky"]
    on = _params_of(nav2_params.slam_params(member, world, publish_tf=True), "husky", "slam_toolbox")
    off = _params_of(nav2_params.slam_params(member, world, publish_tf=False), "husky", "slam_toolbox")
    assert on["transform_publish_period"] > 0.0
    assert off["transform_publish_period"] == 0.0
    assert on["mode"] == off["mode"] == "mapping"



def test_known_poses_maps_from_the_truth_anchored_odometry(world):
    """Under known poses slam_toolbox's odometry is ``<id>/odom_truth`` with scan
    matching and loop closure off. The default is unchanged.
    """
    member = Fleet.load("hetero")["husky"]
    est = _params_of(nav2_params.slam_params(member, world, publish_tf=False), "husky", "slam_toolbox")
    known = _params_of(
        nav2_params.slam_params(member, world, publish_tf=False, known_poses=True),
        "husky", "slam_toolbox",
    )
    assert est["odom_frame"] == "husky/odom"
    assert est["use_scan_matching"] and est["do_loop_closing"]
    assert known["odom_frame"] == nav2_params.odom_truth_frame(member) == "husky/odom_truth"
    assert not known["use_scan_matching"] and not known["do_loop_closing"]
    # Everything else is the same map: frame, resolution, mode.
    for key in ("map_frame", "base_frame", "resolution", "mode", "transform_publish_period"):
        assert est[key] == known[key]


def test_global_costmap_reads_the_merged_map_by_default(world):
    member = Fleet.load("hetero")["husky"]
    tree = nav2_params.nav2_params(member, world)
    static = tree["husky"]["global_costmap"]["global_costmap"]["ros__parameters"][
        "static_layer"
    ]
    assert static["map_topic"] == "/map"
    # and it must be latched, or the costmap starts with no map at all
    assert static["map_subscribe_transient_local"] is True


def test_map_topic_can_be_pointed_at_a_single_robot_for_the_no_sharing_baseline(world):
    member = Fleet.load("hetero")["husky"]
    tree = nav2_params.nav2_params(member, world, map_topic="/husky/map")
    static = tree["husky"]["global_costmap"]["global_costmap"]["ros__parameters"][
        "static_layer"
    ]
    assert static["map_topic"] == "/husky/map"


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_generated_files_are_loadable_yaml_one_per_robot_per_stack(fleet_name, world, tmp_path):
    fleet = Fleet.load(fleet_name)
    paths = nav2_params.write(fleet, world, tmp_path)
    assert set(paths) == {f"{k}_{m.id}" for k in ("nav2", "slam") for m in fleet}
    for name, path in paths.items():
        tree = yaml.safe_load(path.read_text(encoding="utf-8"))
        robot_id = name.split("_", 1)[1]
        assert list(tree) == [robot_id]
    assert "GENERATED" in paths[f"nav2_{fleet.ids[0]}"].read_text(encoding="utf-8")


def test_map_topic_none_gives_each_robot_its_own_map(world):
    """``shared_map:=false`` in bringup.launch.py: one argument, N topics."""
    for member in Fleet.load("hetero"):
        tree = nav2_params.nav2_params(member, world, map_topic=None)
        static = tree[member.id]["global_costmap"]["global_costmap"][
            "ros__parameters"
        ]["static_layer"]
        assert static["map_topic"] == f"/{member.id}/map"


@pytest.mark.parametrize("fleet_name", FLEETS)
def test_costmap_ignores_returns_inside_the_robots_own_body(fleet_name, world):
    """The inner range bound comes from the body, so the lidar doesn't mark the robot."""
    fleet = Fleet.load(fleet_name)
    for member in fleet:
        inner = member.spec.min_usable_range
        assert inner > member.spec.body.radius
        tree = nav2_params.nav2_params(member, world)
        for scope in ("local_costmap", "global_costmap"):
            if "obstacle_layer" not in tree[member.id][scope][scope][
                    "ros__parameters"]["plugins"]:
                continue  # the TB4's global costmap: no live layer
            scan = tree[member.id][scope][scope]["ros__parameters"][
                "obstacle_layer"
            ]["scan"]
            assert scan["obstacle_min_range"] == pytest.approx(inner)
            assert scan["raytrace_min_range"] == pytest.approx(inner)
            # and the window must still be a window
            assert scan["obstacle_min_range"] < scan["obstacle_max_range"]


def test_a_robot_clears_itself_from_the_shared_map(world):
    """The static layer must clear this robot's own footprint (on a shared map
    the other robots mark it).
    """
    for rid in ("husky", "turtlebot"):
        member = Fleet.load("hetero")[rid]
        tree = nav2_params.nav2_params(member, world)
        static = tree[rid]["global_costmap"]["global_costmap"][
            "ros__parameters"
        ]["static_layer"]
        assert static["footprint_clearing_enabled"] is True, (
            f"{rid}: the static layer would keep this robot's own body, as "
            "mapped by the rest of the fleet, as an inflated obstacle under "
            "it -- so it cannot plan from where it is standing"
        )


def test_only_a_narrow_capable_rectangle_gets_a_polygon_footprint():
    """Shape decides the footprint representation; terrain only its precision."""
    fleet = Fleet.load("hetero")
    husky, turtlebot = fleet.spec("husky"), fleet.spec("turtlebot")

    assert nav2_params.passes_narrow(turtlebot)
    assert not nav2_params.passes_narrow(husky)

    # Round, so a circle -- despite being the narrow-capable one.
    assert nav2_params.body_is_round(turtlebot)
    assert nav2_params._footprint_params(turtlebot) == {
        "robot_radius": turtlebot.body.inscribed_radius
    }
    # Rectangular, and not narrow-capable, so the conservative circle.
    assert not nav2_params.body_is_round(husky)
    assert nav2_params._footprint_params(husky) == {
        "robot_radius": husky.body.radius
    }

    # The polygon branch is still live, for a narrow-capable rectangle. No
    # fleet has one today, which is exactly why it is exercised here rather
    # than left to be discovered wrong by whoever adds the first.
    from dataclasses import replace

    rectangular = replace(
        turtlebot, body=replace(turtlebot.body, length=0.5, width=0.342)
    )
    assert nav2_params.passes_narrow(rectangular)
    assert not nav2_params.body_is_round(rectangular)
    params = nav2_params._footprint_params(rectangular)
    assert "robot_radius" not in params
    assert params["footprint"].startswith("[[")


def test_the_turtlebot_footprint_fits_world_a_doorway_and_the_husky_does_not():
    """The plannable width of the doorway is the gap minus twice the half-width."""
    fleet = Fleet.load("hetero")
    doorway_m = 0.6  # configs/worlds/world_a.yaml, the `narrow` opening

    turtlebot = fleet.spec("turtlebot")
    half_width = max(abs(y) for _, y in nav2_params.body_footprint(turtlebot))
    assert half_width == pytest.approx(turtlebot.body.inscribed_radius)
    plannable = doorway_m - 2 * half_width
    assert plannable > 0.2, (
        f"only {plannable:.3f} m of plannable width: at 0.1 m cells that is "
        "two cells or fewer, which is what made NavFn return NO_VALID_PATH"
    )
    # The circle it replaced would have left one cell.
    assert doorway_m - 2 * turtlebot.body.radius < 0.15

    # The Husky is excluded on the footprint alone, which world_a depends on.
    husky = fleet.spec("husky")
    assert husky.body.width > doorway_m
    assert doorway_m - 2 * husky.body.radius < 0


def test_a_narrow_capable_robot_keeps_a_zero_cost_centre_line():
    """1.5 circumscribed radii reached past the doorway from both walls."""
    fleet = Fleet.load("hetero")
    turtlebot = fleet.spec("turtlebot")

    assert nav2_params.inflation_radius(turtlebot) == pytest.approx(
        1.5 * turtlebot.body.inscribed_radius
    )
    assert nav2_params.inflation_radius(turtlebot) < 0.3, (
        "inflation reaches past the doorway's half-width from both sides: no "
        "centre line, and NavFn refuses the chamber"
    )
    # Unchanged for everyone else.
    husky = fleet.spec("husky")
    assert nav2_params.inflation_radius(husky) == pytest.approx(
        1.5 * husky.body.radius
    )


def test_both_costmaps_carry_the_footprint_decision():
    """A polygon in one costmap and a circle in the other plans what it cannot drive."""
    fleet = Fleet.load("hetero")
    world = WorldSpec.load("world_a")
    for member in fleet:
        expect_polygon = nav2_params.passes_narrow(
            member.spec
        ) and not nav2_params.body_is_round(member.spec)
        tree = nav2_params.nav2_params(member, world)
        for costmap in ("local_costmap", "global_costmap"):
            node = tree[member.id][costmap][costmap]["ros__parameters"]
            if expect_polygon:
                assert "footprint" in node and node["footprint"].startswith("[[")
                assert "robot_radius" not in node
            else:
                assert "robot_radius" in node
                assert "footprint" not in node


# A square footprint for the cylindrical TurtleBot is checked at its
# circumscribed radius when turning, so it gains nothing.
import math

import numpy as np

DOORWAY_WIDTH_M = 0.6
DOORWAY_CENTRE = (2.3, 13.0)


def _occupied_world_points(world_name):
    from mrexp_core.world.grid import OCCUPIED

    truth = WorldSpec.load(world_name).to_grid()
    ys, xs = np.nonzero(truth.occupancy == OCCUPIED)
    return truth, np.array(
        [truth.geom.cell_to_world(int(x), int(y)) for x, y in zip(xs, ys)]
    )


# An occupied cell is a square of side `resolution`, not its centre point.
def _circle_free(points, x, y, radius, res=0.1):
    half = res / 2.0
    dx = np.maximum(np.abs(points[:, 0] - x) - half, 0.0)
    dy = np.maximum(np.abs(points[:, 1] - y) - half, 0.0)
    return bool((np.hypot(dx, dy) >= radius).all())


def _rect_free(points, x, y, theta, half_x, half_y, res=0.1):
    """Separating-axis test: a rotated rectangle against axis-aligned squares."""
    half = res / 2.0
    c, s = math.cos(theta), math.sin(theta)
    # Footprint axes in world frame, and the cell's axes (x, y).
    axes = ((c, s), (-s, c), (1.0, 0.0), (0.0, 1.0))
    dx, dy = points[:, 0] - x, points[:, 1] - y
    overlap = np.ones(len(points), dtype=bool)
    for ax, ay in axes:
        # Half-extent of the rotated footprint along this axis.
        r_foot = half_x * abs(ax * c + ay * s) + half_y * abs(-ax * s + ay * c)
        r_cell = half * (abs(ax) + abs(ay))
        dist = np.abs(dx * ax + dy * ay)
        overlap &= dist <= r_foot + r_cell
        if not overlap.any():
            return True
    return not bool(overlap.any())


#: The divider's depth in y, from `configs/worlds/world_a.yaml`'s
#: `rect: [2.0, 12.9, 2.6, 13.1]`, padded by a cell on each side.
DOORWAY_Y_SPAN = (12.85, 13.15)


def _drivable_width(free_at, span=0.8, step=0.02):
    """Width of the band the body can traverse the doorway in, over every y through
    the wall and every heading.
    """
    cx, _ = DOORWAY_CENTRE
    xs = np.arange(cx - span / 2, cx + span / 2 + 1e-9, step)
    ys = np.arange(DOORWAY_Y_SPAN[0], DOORWAY_Y_SPAN[1] + 1e-9, 0.05)
    widths = []
    for y in ys:
        ok = [x for x in xs if free_at(x, y)]
        widths.append((max(ok) - min(ok) + step) if ok else 0.0)
    return min(widths) if widths else 0.0


def test_a_round_body_gets_a_circle_at_its_true_radius():
    """Not the circumscribed radius, which for a `d x d` body is the diagonal."""
    spec = Fleet.load("hetero").spec("turtlebot")
    assert nav2_params.body_is_round(spec)

    params = nav2_params._footprint_params(spec)
    assert "footprint" not in params, "a cylinder is not a polygon"
    assert params["robot_radius"] == pytest.approx(spec.body.inscribed_radius)
    assert params["robot_radius"] == pytest.approx(0.171)
    # The bug this replaces: the diagonal of a square that is not a square.
    assert params["robot_radius"] < spec.body.radius


def test_a_rectangular_body_is_not_mistaken_for_a_cylinder():
    spec = Fleet.load("hetero").spec("husky")
    assert not nav2_params.body_is_round(spec)
    params = nav2_params._footprint_params(spec)
    assert params["robot_radius"] == pytest.approx(spec.body.radius)


def test_the_true_cylinder_has_more_than_twice_the_doorway_margin():
    """The true cylinder has more than twice the square's doorway margin."""
    _, points = _occupied_world_points("world_a")
    spec = Fleet.load("hetero").spec("turtlebot")
    half = spec.body.width / 2.0

    cylinder = _drivable_width(lambda x, y: _circle_free(points, x, y, half))
    square = _drivable_width(
        lambda x, y: all(
            _rect_free(points, x, y, t, half, half)
            for t in np.linspace(0.0, math.pi / 2, 19)
        )
    )
    circumscribed = _drivable_width(
        lambda x, y: _circle_free(points, x, y, spec.body.radius)
    )

    # 0.600 - 2 x 0.171 = 0.258: the true cylinder's band is the doorway less
    # the body, which is the only one of the three that is a real quantity.
    assert cylinder == pytest.approx(0.26, abs=0.03), cylinder
    assert square == pytest.approx(0.10, abs=0.03), square
    assert circumscribed == pytest.approx(0.10, abs=0.03), circumscribed

    # Rotated 45 degrees the square equals the circumscribed circle.
    assert square == pytest.approx(circumscribed, abs=0.03)
    assert cylinder > 2.0 * square


def test_the_husky_is_excluded_by_the_doorway_on_either_representation():
    """`world_a`'s premise must not be an artefact of the chosen footprint."""
    _, points = _occupied_world_points("world_a")
    spec = Fleet.load("hetero").spec("husky")
    half_x, half_y = spec.body.length / 2.0, spec.body.width / 2.0

    as_circle = _drivable_width(
        lambda x, y: _circle_free(points, x, y, spec.body.inscribed_radius)
    )
    as_rect = _drivable_width(
        lambda x, y: all(
            _rect_free(points, x, y, t, half_x, half_y)
            for t in np.linspace(0.0, math.pi / 2, 19)
        )
    )
    assert as_circle == 0.0, (
        "0.67 m of Husky must not traverse a 0.6 m gap even as its inscribed "
        f"circle, but found a {as_circle:.2f} m band"
    )
    assert as_rect == 0.0


def test_the_controller_fails_fast_so_the_recovery_subtree_can_run():
    """`failure_tolerance` must stay short: failing is what triggers recovery."""
    fleet = Fleet.load("hetero")
    world = WorldSpec.load("world_a")
    for member in fleet:
        tree = nav2_params.nav2_params(member, world)
        params = tree[member.id]["controller_server"]["ros__parameters"]
        tolerance = params["failure_tolerance"]
        assert 0.0 < tolerance <= 0.5, (
            f"{member.id}: failure_tolerance {tolerance} s delays the recovery "
            "subtree that FollowPath's failure triggers; measured at 2.0 s the "
            "TurtleBot reached 0 of 2 subareas"
        )


def test_overrides_reach_nested_parameters(tmp_path, monkeypatch):
    world = WorldSpec.load("world_a")
    fleet = Fleet.load("hetero")
    path = tmp_path / "ov.json"
    path.write_text(
        '{"turtlebot": {"controller_server/FollowPath/max_allowed_time_to_collision_up_to_carrot": 0.4,'
        ' "global_costmap/global_costmap/inflation_layer/cost_scaling_factor": 7.0},'
        ' "*": {"planner_server/GridBased/tolerance": 0.5}}'
    )
    monkeypatch.setenv(nav2_params.OVERRIDES_ENV, str(path))
    tb = nav2_params.nav2_params(next(m for m in fleet if m.id == "turtlebot"), world)["turtlebot"]
    hu = nav2_params.nav2_params(next(m for m in fleet if m.id == "husky"), world)["husky"]
    ctl = tb["controller_server"]["ros__parameters"]["FollowPath"]
    assert ctl["max_allowed_time_to_collision_up_to_carrot"] == 0.4
    gc = tb["global_costmap"]["global_costmap"]["ros__parameters"]
    assert gc["inflation_layer"]["cost_scaling_factor"] == 7.0
    assert tb["planner_server"]["ros__parameters"]["GridBased"]["tolerance"] == 0.5
    assert hu["planner_server"]["ros__parameters"]["GridBased"]["tolerance"] == 0.5
    hctl = hu["controller_server"]["ros__parameters"]["FollowPath"]
    assert hctl["max_allowed_time_to_collision_up_to_carrot"] == 1.0


def test_override_with_a_bad_path_raises():
    nodes = {"controller_server": {"ros__parameters": {"FollowPath": {}}}}
    with pytest.raises(KeyError):
        nav2_params.apply_overrides(nodes, "tb", {"tb": {"controler_server/FollowPath/x": 1}})


def test_no_override_env_changes_nothing(monkeypatch):
    monkeypatch.delenv(nav2_params.OVERRIDES_ENV, raising=False)
    assert nav2_params.load_overrides() == {}


@pytest.mark.parametrize("local_in_map", (False, True))
def test_local_costmap_frame_follows_ground_truth(local_in_map, world):
    """With ground truth the local costmap is in map, half a cell shifted; with
    SLAM it stays in odom. The behaviours' frame matches.
    """
    for member in Fleet.load("hetero"):
        tree = nav2_params.nav2_params(member, world, local_in_map=local_in_map)
        lc = tree[member.id]["local_costmap"]["local_costmap"]["ros__parameters"]
        bs = _params_of(tree, member.id, "behavior_server")
        if local_in_map:
            assert lc["global_frame"] == "map"
            assert lc["origin_x"] == lc["origin_y"] == world.resolution / 2.0
        else:
            assert lc["global_frame"] == f"{member.id}/odom"
            assert "origin_x" not in lc and "origin_y" not in lc
        assert bs["local_frame"] == lc["global_frame"]


def test_local_in_map_ids_all_with_ground_truth_narrow_only_with_slam():
    """With SLAM only the narrow-capable TB4 gets its local costmap in map. The env
    var restores odom.
    """
    fleet = Fleet.load("hetero")
    env_odom = {nav2_params.NARROW_LOCAL_FRAME_ENV: "odom"}
    assert nav2_params.local_in_map_ids(fleet, True, {}) == {"husky", "turtlebot"}
    assert nav2_params.local_in_map_ids(fleet, False, {}) == {"turtlebot"}
    assert nav2_params.local_in_map_ids(fleet, False, env_odom) == set()
    assert nav2_params.local_in_map_ids(fleet, True, env_odom) == {"husky", "turtlebot"}


def test_generate_applies_local_in_map_per_robot(world):
    fleet = Fleet.load("hetero")
    out = nav2_params.generate(fleet, world, local_in_map={"turtlebot"})
    tb = yaml.safe_load(out["nav2_turtlebot"])["turtlebot"]
    hu = yaml.safe_load(out["nav2_husky"])["husky"]
    assert tb["local_costmap"]["local_costmap"]["ros__parameters"]["global_frame"] == "map"
    assert hu["local_costmap"]["local_costmap"]["ros__parameters"]["global_frame"] == "husky/odom"


def test_core_nav2_lethal_radius_matches_the_footprint_nav2_gets():
    """routes.nav2_lethal_radius (mrexp_core cannot import mrexp_sim) must agree
    with the footprint written into Nav2's params: robot_radius when there is
    one, the body's inscribed radius for a polygon."""
    from mrexp_core import routes

    for member in Fleet.load("hetero"):
        spec = member.spec
        fp = nav2_params._footprint_params(spec)
        want = fp.get("robot_radius", spec.body.inscribed_radius)
        assert routes.nav2_lethal_radius(spec) == pytest.approx(want)


def test_narrow_robots_global_costmap_has_no_live_obstacle_layer(world):
    """The TB4's global costmap has no live obstacle layer; the Husky keeps it.
    Every plugin has its config and vice versa.
    """
    for member in Fleet.load("hetero"):
        gc = nav2_params.nav2_params(member, world)[member.id]["global_costmap"][
            "global_costmap"]["ros__parameters"]
        if nav2_params.passes_narrow(member.spec):
            assert gc["plugins"] == ["static_layer", "inflation_layer"]
            assert "obstacle_layer" not in gc
        else:
            assert gc["plugins"] == ["static_layer", "obstacle_layer", "inflation_layer"]
        for name in gc["plugins"]:
            assert "plugin" in gc[name]
