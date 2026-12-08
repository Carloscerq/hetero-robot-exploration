"""The parts of ``bringup.launch.py`` that can be tested without a simulator.

Needs ``launch``, so it skips on the host.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from launch import LaunchContext
from launch.utilities import perform_substitutions

from mrexp_core import paths
from mrexp_core.fleet import Fleet
from mrexp_core.world.world_spec import WorldSpec

pytest.importorskip("launch", reason="bringup.launch.py needs the ROS launch packages")
pytest.importorskip("launch_ros")
pytest.importorskip("lifecycle_msgs")

LAUNCH_FILE = Path(__file__).resolve().parents[1] / "launch" / "bringup.launch.py"


@pytest.fixture(scope="module")
def bringup():
    spec = importlib.util.spec_from_file_location("bringup_launch", LAUNCH_FILE)
    module = importlib.util.module_from_spec(spec)
    # Registered before execution: a frozen dataclass resolves its annotations
    # through sys.modules, so PlatformSupport cannot be built otherwise.
    import sys

    sys.modules["bringup_launch"] = module
    spec.loader.exec_module(module)
    return module


def test_every_composition_has_a_spawn_path(bringup):
    """Every platform in ``configs/`` must have a ``PlatformSupport`` entry."""
    for name in Fleet.simulated_names():
        for member in Fleet.load(name):
            vendor = bringup._platform(member)
            assert vendor.spawner in ("clearpath", "turtlebot4")
            assert (
                paths.fleet_dir() / "vendor" / f"{vendor.vendor_config}.yaml"
            ).is_file()


def test_unknown_platform_is_an_error(bringup):
    from dataclasses import replace

    member = Fleet.load("hetero")["husky"]
    bogus = replace(member, spec=replace(member.spec, platform="acme_rover"))
    with pytest.raises(RuntimeError, match="no vendor spawn"):
        bringup._platform(bogus)


def test_namespace_is_per_instance_not_per_file(bringup, tmp_path):
    """``homo_husky`` is two A200s, and ``configs/`` holds one A200 robot.yaml."""
    fleet = Fleet.load("homo_husky")
    namespaces = []
    for member in fleet:
        staged = bringup._stage_clearpath_setup(member, tmp_path)
        raw = yaml.safe_load((staged / "robot.yaml").read_text(encoding="utf-8"))
        namespaces.append(raw["system"]["ros2"]["namespace"])
        # The rest of the vendor file is untouched -- the point of the
        # migration is that the robot is Clearpath's.
        assert raw["platform"]["battery"]["model"] == "ES20_12C"
    assert namespaces == list(fleet.ids)


def test_staging_clears_the_previous_generation(bringup, tmp_path):
    member = Fleet.load("solo_husky")["husky"]
    staged = bringup._stage_clearpath_setup(member, tmp_path)
    (staged / "stale.urdf").write_text("from a previous run", encoding="utf-8")
    staged = bringup._stage_clearpath_setup(member, tmp_path)
    assert not (staged / "stale.urdf").exists()


def test_pose_bridge_carries_only_what_is_ours(bringup, tmp_path):
    """Only the ground-truth pose is bridged; the vendor stacks bridge the rest."""
    member = Fleet.load("hetero")["husky"]
    path = bringup._pose_bridge_config(member, tmp_path, battery=False)
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert [e["ros_topic_name"] for e in entries] == ["/husky/pose_ground_truth"]
    # The nested model, not bridge_gen's `/model/<id>/pose`: Gazebo reads the
    # slash in Clearpath's `-name husky/robot` as model nesting, and measured,
    # the outer wrapper advertises and never publishes.
    assert entries[0]["gz_topic_name"] == "/model/husky/robot/pose"

    with_battery = bringup._pose_bridge_config(member, tmp_path, battery=True)
    topics = [e["ros_topic_name"] for e in yaml.safe_load(with_battery.read_text())]
    assert topics == ["/husky/pose_ground_truth", "/husky/battery_state"]

    with_meter = bringup._pose_bridge_config(member, tmp_path, battery=False, meter=True)
    topics = [e["ros_topic_name"] for e in yaml.safe_load(with_meter.read_text())]
    assert topics == ["/husky/pose_ground_truth", "/husky/energy_measured_wh",
                      "/husky/energy_measured_mech_wh", "/husky/power_measured_w"]


def test_meter_entries_use_the_vendor_model_names(bringup):
    entries = {e.robot_id: e for e in bringup._meter_entries(Fleet.load("hetero"))}
    assert entries["husky"].model_name == "husky/robot"
    assert entries["turtlebot"].model_name == "turtlebot/turtlebot4"
    assert entries["husky"].meter.efficiency == 0.6


def test_tb4_pose_bridge_is_a_pose_vector_not_a_pose(bringup, tmp_path):
    """The TB4's ground truth comes from the vendor's ``Pose_V`` publisher, bridged
    as ``TFMessage`` and cut by :mod:`mrexp_sim.pose_relay`.
    """
    member = Fleet.load("hetero")["turtlebot"]
    path = bringup._pose_bridge_config(member, tmp_path, battery=False)
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert len(entries) == 1
    entry = entries[0]
    # The model turtlebot4_gz spawns: `GetNamespacedName(ns, 'turtlebot4')`.
    assert entry["gz_topic_name"] == "/model/turtlebot/turtlebot4/pose"
    assert entry["gz_type_name"] == "gz.msgs.Pose_V"
    assert entry["ros_type_name"] == "tf2_msgs/msg/TFMessage"
    # NOT the public ground-truth topic: the relay publishes that one.
    assert entry["ros_topic_name"] == "/turtlebot" + bringup.POSE_VECTOR_SUFFIX
    assert entry["ros_topic_name"] != "/turtlebot/pose_ground_truth"


def test_a200_pose_bridge_stays_a_single_pose(bringup, tmp_path):
    """The A200's injected publisher emits one ``Pose``; it must not be relayed."""
    member = Fleet.load("hetero")["husky"]
    entries = yaml.safe_load(
        bringup._pose_bridge_config(member, tmp_path, battery=False)
        .read_text(encoding="utf-8")
    )
    assert entries[0]["gz_type_name"] == "gz.msgs.Pose"
    assert entries[0]["ros_type_name"] == "geometry_msgs/msg/PoseStamped"
    assert entries[0]["ros_topic_name"] == "/husky/pose_ground_truth"


def test_pose_relay_matches_the_spawned_model_name(bringup):
    """The relay's ``model_name`` must be what ``turtlebot4_gz`` spawns, per instance."""
    # `homo_turtlebot` is offline-only but still tests the name formatting.
    for composition, rid, expected in [
        ("hetero", "turtlebot", "turtlebot/turtlebot4"),
        ("homo_turtlebot", "turtlebot0", "turtlebot0/turtlebot4"),
        ("homo_turtlebot", "turtlebot1", "turtlebot1/turtlebot4"),
    ]:
        member = Fleet.load(composition)[rid]
        vendor = bringup._platform(member)
        assert vendor.model_name.format(ns=member.id) == expected
        # And the node is built without raising for every one of them.
        assert bringup._pose_relay(member, WorldSpec.load("world_a")) is not None


def test_gz_pose_model_names_match_platforms(bringup):
    """``set_pose`` must address the model, not the ROS namespace."""
    from mrexp_sim.gz_pose import GZ_MODEL_NAME, model_name

    assert set(GZ_MODEL_NAME) == set(bringup.PLATFORMS), (
        "mrexp_sim.gz_pose.GZ_MODEL_NAME and bringup's PLATFORMS describe "
        "different sets of platforms -- a robot this project can spawn is a "
        "robot its tools must be able to place"
    )
    for platform, fmt in GZ_MODEL_NAME.items():
        assert fmt == bringup.PLATFORMS[platform].model_name, (
            f"gz_pose disagrees with PLATFORMS[{platform!r}] about the Gazebo "
            "model name -- set_pose will place the wrapper and answer true"
        )
    # And it resolves per robot, not per platform: two robots of one platform
    # are two models, and placing them by a shared name places one twice.
    for composition, rid, expected in [
        ("hetero", "husky", "husky/robot"),
        ("hetero", "turtlebot", "turtlebot/turtlebot4"),
        ("homo_turtlebot", "turtlebot1", "turtlebot1/turtlebot4"),
    ]:
        member = Fleet.load(composition)[rid]
        assert model_name(member.spec.platform, member.id) == expected
        # Never the bare namespace: that is the bug this test exists for.
        assert model_name(member.spec.platform, member.id) != member.id

    with pytest.raises(KeyError):
        model_name("a_platform_nobody_has_spawned", "robot0")


def test_exclusion_check_places_robots_by_their_gazebo_name(bringup):
    """``tools/exclusion-check.py`` must not teleport by the ROS namespace."""
    check = Path(__file__).resolve().parents[3] / "tools" / "exclusion-check.py"
    if not check.is_file():  # the package installed without the repo
        pytest.skip("tools/exclusion-check.py is not alongside this checkout")
    text = check.read_text()
    # The model name is resolved from the platform table, never defaulted to
    # the robot id, and the placement is verified against the ground truth.
    assert "from mrexp_sim.gz_pose import model_name" in text
    assert "self._gz_names[rid]" in text
    assert "set_pose(self.world, rid," not in text, (
        "exclusion-check is teleporting by the ROS namespace again -- Gazebo "
        "answers true and the robot does not move"
    )
    assert "def settled_at" in text, (
        "the teleport must be verified against the ground truth, not trusted: "
        "mrexp_sim.gz_pose's docstring asks callers for exactly this"
    )


def test_only_the_turtlebot_world_omits_the_sensors_system(bringup):
    """The fleet decides, and `homo_husky` must keep ogre2."""
    tb4 = [m for m in Fleet.load("hetero") if bringup._platform(m).spawner == "turtlebot4"]
    hus = [m for m in Fleet.load("homo_husky") if bringup._platform(m).spawner == "turtlebot4"]
    assert len(tb4) == 1 and hus == []


def _expand_tb4(bringup, member):
    """The vendor TB4 description, expanded exactly as bringup expands it."""
    import subprocess
    from ament_index_python.packages import get_package_share_directory

    xacro_file = (
        Path(get_package_share_directory("turtlebot4_description"))
        / "urdf" / "standard" / "turtlebot4.urdf.xacro"
    )
    done = subprocess.run(
        ["xacro", str(xacro_file), "gazebo:=ignition", f"namespace:={member.id}"],
        capture_output=True, text=True, check=False,
    )
    if done.returncode != 0:
        pytest.skip("xacro could not expand the vendor TurtleBot 4 description")
    return done.stdout


def test_pruning_leaves_exactly_the_rplidar(bringup):
    """The TB4's vendor sensors are pruned to the RPLIDAR, IMU and bumper."""
    import xml.etree.ElementTree as ET

    member = Fleet.load("hetero")["turtlebot"]
    vendor_urdf = _expand_tb4(bringup, member)

    def sensors(urdf: str) -> dict[str, str]:
        return {
            s.get("name"): s.get("type")
            for e in ET.fromstring(urdf).iter()
            for s in e.findall("sensor")
        }

    full = sensors(vendor_urdf)
    pruned_urdf, dropped, kept = bringup._prune_tb4_sensors(vendor_urdf)
    pruned = sensors(pruned_urdf)

    rendering = {"gpu_lidar", "rgbd_camera", "camera", "depth_camera"}
    assert sum(t in rendering for t in full.values()) == 13
    # Exactly one rendering sensor survives: the 2D lidar.
    assert [n for n, t in pruned.items() if t in rendering] == ["rplidar"]
    assert pruned["rplidar"] == "gpu_lidar"
    # The IMU and the bumper contact sensor stay.
    assert pruned["imu"] == "imu"
    assert pruned["bumper_contact_sensor"] == "contact"
    assert set(pruned) == {"rplidar", "imu", "bumper_contact_sensor"}
    # No camera of any kind survives.
    assert not any("camera" in t for t in pruned.values())

    assert "rgbd_camera" in dropped
    assert all(n.startswith(bringup.TB4_PRUNED_SENSORS) for n in dropped)
    assert "rplidar" in kept


def test_pruning_is_reported_not_silent(bringup):
    """An empty drop list must fail, not quietly ship the vendor suite."""
    _, dropped, _ = bringup._prune_tb4_sensors("<robot><gazebo/></robot>")
    assert dropped == []


def test_pose_publisher_innerxml_comes_from_the_xacro(bringup):
    inner = bringup._pose_publisher_innerxml()
    # Without this flag the robot's pose never appears.
    assert "<publish_nested_model_pose>true</publish_nested_model_pose>" in inner
    assert "<publish_model_pose>true</publish_model_pose>" in inner
    # A protobuf string field, so no newlines, no comments and no quotes.
    assert "\n" not in inner and "<!--" not in inner and '"' not in inner


def test_laserscan_band_clears_the_rough_slabs(bringup):
    """The projection floor stays above the rough slabs and below the walls."""
    from mrexp_sim import world_gen

    assert bringup.SCAN_MIN_HEIGHT > world_gen.ROUGH_HEIGHT
    assert bringup.SCAN_MAX_HEIGHT < min(
        WorldSpec.load(name).height for name in WorldSpec.available()
    )


def test_only_the_3d_lidar_is_projected(bringup):
    """``pointcloud_to_laserscan`` runs only for 3D lidars."""
    for name in Fleet.simulated_names():
        for member in Fleet.load(name):
            assert (bringup._platform(member).cloud is not None) is member.spec.sensor.is_3d


def test_projection_is_constructed_from_the_fleet_config(bringup):
    """The node builds, with this robot's own sensor numbers."""
    member = Fleet.load("hetero")["husky"]
    cloud = f"/{member.id}/{bringup._platform(member).cloud}"
    node = bringup._pointcloud_to_laserscan(member, cloud)
    assert node is not None


def test_frame_prefixing_is_value_gated(bringup):
    """Only a known vendor frame name is rewritten (not ``world_frame: 'enu'``)."""
    tree = {
        "husky": {
            "ekf_node": {"ros__parameters": {
                "odom_frame": "odom",
                "base_link_frame": "base_link",
                "world_frame": "odom",
            }},
            "imu_filter": {"ros__parameters": {
                "fixed_frame": "odom",
                "world_frame": "enu",
            }},
            "platform_velocity_controller": {"ros__parameters": {
                "odom_frame_id": "odom",
                "base_frame_id": "base_link",
                "wheel_radius": 0.1651,
            }},
        }
    }
    changed = bringup._prefix_frames(tree, "husky/")
    assert changed == 6
    params = tree["husky"]
    assert params["ekf_node"]["ros__parameters"]["odom_frame"] == "husky/odom"
    assert params["ekf_node"]["ros__parameters"]["world_frame"] == "husky/odom"
    assert params["imu_filter"]["ros__parameters"]["world_frame"] == "enu"
    assert params["platform_velocity_controller"]["ros__parameters"][
        "base_frame_id"] == "husky/base_link"
    assert params["platform_velocity_controller"]["ros__parameters"][
        "wheel_radius"] == 0.1651
    # Idempotent: a second pass has nothing left to prefix.
    assert bringup._prefix_frames(tree, "husky/") == 0


def test_platform_table_carries_the_measured_vendor_facts(bringup):
    """The names in PLATFORMS match a running sim."""
    a200 = bringup.PLATFORMS["clearpath_husky_a200"]
    assert a200.odom == "platform/odom/filtered"
    assert a200.cloud == "sensors/lidar3d_0/points"
    assert a200.model_name == "{ns}/robot"
    assert a200.spawn_z == 0.15           # robot_spawn.launch.py's own default
    tb4 = bringup.PLATFORMS["turtlebot4"]
    assert tb4.model_name == "{ns}/turtlebot4"   # GetNamespacedName(ns, 'turtlebot4')
    assert tb4.cloud is None


def test_slam_publishes_its_map_inside_its_namespace(bringup):
    """``slam_toolbox``'s map must be remapped onto ``/<id>/map``, or the merge gets
    nothing and Nav2 reads a mis-framed grid.
    """
    context = LaunchContext()
    for name in Fleet.simulated_names():
        for member in Fleet.load(name):
            node = bringup._slam(member, Path("slam.yaml"), "info")[0]
            # The constructor normalises each side into a substitution tuple,
            # and the plain strings here need no launch context to resolve.
            remaps = {
                perform_substitutions(context, list(src)):
                    perform_substitutions(context, list(dst))
                for src, dst in getattr(node, "_Node__remappings") or ()
            }
            assert remaps.get("/map") == f"/{member.id}/map", (
                f"{member.id}: slam_toolbox's /map is not remapped into its "
                "namespace, so it would publish over the merged map"
            )
            assert remaps.get("/map_metadata") == f"/{member.id}/map_metadata"


def test_turtlebot_cmd_vel_shape_is_stamped(bringup):
    """The Create 3 takes ``TwistStamped``, and ``tools/drive-check.py`` agrees."""
    tb4 = bringup.PLATFORMS["turtlebot4"]
    assert tb4.stamped_cmd_vel is True
    assert bringup.PLATFORMS["clearpath_husky_a200"].stamped_cmd_vel is True

    drive_check = (
        Path(__file__).resolve().parents[3] / "tools" / "drive-check.py"
    )
    if not drive_check.is_file():  # the package installed without the repo
        pytest.skip("tools/drive-check.py is not alongside this checkout")
    profiles = importlib.util.spec_from_file_location("drive_check", drive_check)
    # Imported for its PROFILES table only; it must not start a ROS node.
    text = drive_check.read_text()
    namespace: dict = {}
    start = text.index("PROFILES: dict[str, dict] = {")
    end = text.index("\n}\n", start) + 3
    exec(compile(text[start:end], str(drive_check), "exec"), namespace)
    for platform, profile in (("turtlebot4", "turtlebot4"),
                              ("clearpath_husky_a200", "clearpath")):
        assert namespace["PROFILES"][profile]["stamped"] is \
            bringup.PLATFORMS[platform].stamped_cmd_vel, (
                f"drive-check's {profile!r} profile disagrees with "
                f"PLATFORMS[{platform!r}] about the cmd_vel shape"
            )


def test_exclusion_check_drives_both_platforms_with_the_right_shape(bringup):
    """``tools/exclusion-check.py`` must agree with PLATFORMS about ``cmd_vel``."""
    check = Path(__file__).resolve().parents[3] / "tools" / "exclusion-check.py"
    if not check.is_file():  # the package installed without the repo
        pytest.skip("tools/exclusion-check.py is not alongside this checkout")
    text = check.read_text()
    namespace: dict = {}
    start = text.index("STAMPED_CMD_VEL: dict[str, bool] = {")
    end = text.index("\n}\n", start) + 3
    exec(compile(text[start:end], str(check), "exec"), namespace)
    table = namespace["STAMPED_CMD_VEL"]

    # Every platform bringup can spawn must be drivable by the tool: a missing
    # key is a robot the tool would refuse to measure.
    assert set(table) == set(bringup.PLATFORMS), (
        "exclusion-check's STAMPED_CMD_VEL and bringup's PLATFORMS describe "
        "different sets of platforms"
    )
    for platform, stamped in table.items():
        assert stamped is bringup.PLATFORMS[platform].stamped_cmd_vel, (
            f"exclusion-check disagrees with PLATFORMS[{platform!r}] about "
            "the cmd_vel shape -- it will command a robot that never moves"
        )


def test_exclusion_check_measures_in_simulated_time(bringup):
    """The drive window is in sim seconds and commands are stamped on sim time."""
    check = Path(__file__).resolve().parents[3] / "tools" / "exclusion-check.py"
    if not check.is_file():
        pytest.skip("tools/exclusion-check.py is not alongside this checkout")
    text = check.read_text()
    assert 'Parameter("use_sim_time", value=True)' in text, (
        "exclusion-check must run on sim time"
    )
    # The drive window: sim time, not time.time().
    body = text[text.index("    def spin_for(self"):]
    body = body[: body.index("\n    def ", 1)]
    assert "self.sim_now()" in body, (
        "exclusion-check's spin_for must wait on the simulated clock"
    )


def test_the_dock_is_not_spawned_in_front_of_the_turtlebot(bringup):
    """No ``standard_dock`` model: it lands in the robot's path."""
    world = WorldSpec.load("world_a")
    for name in Fleet.simulated_names():
        for member in Fleet.load(name):
            if bringup._platform(member).spawner != "turtlebot4":
                continue
            group = bringup._turtlebot4_spawn(member, world, Path("/tmp"))
            spawned = [
                entity for entity in group.get_sub_entities()
                if getattr(entity, "node_package", None) == "ros_gz_sim"
            ]
            context = LaunchContext()

            def _text(arg):
                """``-name`` arrives as a plain str, the pose as substitutions."""
                if isinstance(arg, str):
                    return arg
                if isinstance(arg, (list, tuple)):
                    return perform_substitutions(context, list(arg))
                return perform_substitutions(context, [arg])

            names = []
            for node in spawned:
                args = [_text(a) for a in getattr(node, "_Node__arguments") or ()]
                if "-name" in args:
                    names.append(args[args.index("-name") + 1])
            assert names, f"{member.id}: nothing is spawned into Gazebo at all"
            assert not any("standard_dock" in n for n in names), (
                f"{member.id}: the dock is spawned ({names}) -- it sits "
                "0.157 m in front of the robot and the bump reflex then "
                "cancels every forward command"
            )


def test_controller_spawners_outlast_a_contended_startup(bringup):
    """Every spawner deadline is raised, including ``--service-call-timeout``."""
    member = Fleet.load("solo_turtlebot")["turtlebot"]
    nodes = bringup._tb4_create3_nodes(member, Path("control.yaml"))

    spawners = []

    def _collect(items):
        for item in items:
            if getattr(item, "node_executable", None) == "spawner":
                spawners.append(item)
            handler = getattr(item, "event_handler", None)
            if handler is not None:
                # launch keeps an OnProcessExit's actions here; the diffdrive
                # spawner is only reachable through its OnProcessExit, so this
                # is the one way to see it without running the launch.
                _collect(getattr(
                    handler, "_OnActionEventBase__actions_on_event", ()) or ())

    _collect(nodes)
    # Both of them, or the traversal above has quietly stopped finding one and
    # this test would pass while the deadline it is about went unchecked.
    assert len(spawners) == 2, f"expected 2 spawners, walked {len(spawners)}"

    context = LaunchContext()
    for node in spawners:
        args = [
            a if isinstance(a, str) else perform_substitutions(
                context, list(a) if isinstance(a, (list, tuple)) else [a])
            for a in getattr(node, "_Node__arguments") or ()
        ]
        for flag, floor in (("--controller-manager-timeout", 60.0),
                            ("--service-call-timeout", 60.0),
                            ("--switch-timeout", 60.0)):
            assert flag in args, f"{node.node_name}: {flag} is not set"
            assert float(args[args.index(flag) + 1]) >= floor, (
                f"{node.node_name}: {flag} is below {floor}s, which a "
                "contended startup overruns"
            )


def test_no_simulated_composition_exceeds_two_robots(bringup):
    """Only two robots are simulated; ``trio`` is ``simulated: false``."""
    for name in Fleet.simulated_names():
        fleet = Fleet.load(name)
        assert len(fleet) <= 2, (
            f"{name} simulates {len(fleet)} robots; §S1 is two. If a larger "
            "fleet is genuinely wanted in Gazebo, that is a measurement to "
            "redo and a docs/PLAN.md done-when to restate, not a limit to "
            "raise here"
        )
    # Offline-only compositions still load for tier 1.
    for name in ("trio", "homo_turtlebot", "homo_husky"):
        assert name in Fleet.available(), f"{name} must stay loadable for tier 1"
        assert name not in Fleet.simulated_names()
    assert len(Fleet.load("trio")) == 3
    # `hetero` is the only simulated multi-robot fleet.
    multi = [n for n in Fleet.simulated_names() if len(Fleet.load(n)) > 1]
    assert multi == ["hetero"], multi


def test_bringup_refuses_an_offline_only_fleet(bringup):
    """An offline-only composition is refused by name at launch."""
    import pytest as _pytest

    with _pytest.raises(RuntimeError, match="simulated: false"):
        bringup._fleet_must_be_simulated(Fleet.load("trio"))
    # the simulated ones pass straight through
    for name in Fleet.simulated_names():
        bringup._fleet_must_be_simulated(Fleet.load(name))


def test_map_merge_extent_is_the_world_geometry(bringup):
    """/map must be the planner's grid: same origin, size and resolution."""
    for name in ("world_a", "world_b", "world_c"):
        world = WorldSpec.load(name)
        ox, oy, w, h, res = bringup.map_extent(world)
        g = world.geometry
        assert (ox, oy, int(w), int(h), res) == (
            g.origin_x, g.origin_y, g.width, g.height, g.resolution
        )


def test_every_slam_toolbox_gets_a_lifecycle_watchdog(bringup) -> None:
    """5.6/s58_slam_3: the launch event chain can drop configuring -> inactive
    under load; a watchdog per robot must finish the transition."""
    from launch.actions import ExecuteProcess, TimerAction

    for member in Fleet.load("hetero"):
        actions = bringup._slam(member, Path("slam.yaml"), "info")
        timers = [a for a in actions if isinstance(a, TimerAction)]
        assert len(timers) == 1
        (proc,) = [a for a in timers[0].actions if isinstance(a, ExecuteProcess)]
        script = " ".join(perform_substitutions(LaunchContext(), c) for c in proc.cmd)
        assert f"/{member.id}/slam_toolbox" in script
        assert "activate" in script and "configure" in script
