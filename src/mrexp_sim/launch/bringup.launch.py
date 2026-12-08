"""Multi-robot bringup around the vendor spawns.

In order:

1. A pre-flight conformance check (``conform:=true``,
   :mod:`mrexp_sim.vendor_conform`).
2. The generated assets (world SDF, Nav2 and slam_toolbox params, bridges,
   RViz config), regenerated on every run.
3. Gazebo, with ``/clock`` bridged immediately.
4. One vendor spawn per namespace, staggered.
5. Per robot: ``pointcloud_to_laserscan`` for 3D lidars, the static
   ``map -> <id>/map``, ``slam_toolbox`` and the Nav2 stack.
6. Fleet-wide: :mod:`mrexp_sim.map_merge`, optionally
   :mod:`mrexp_sim.ground_truth_tf`, and RViz.

::

    ros2 launch mrexp_sim bringup.launch.py world:=world_a fleet:=hetero \\
        slam:=false nav2:=false map_merge:=false ground_truth:=true
    ros2 launch mrexp_sim bringup.launch.py fleet:=hetero slam:=false nav2:=false

Vendor topic names live only in :data:`PLATFORMS`; check them with
``ros2 topic list`` after a vendor upgrade.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import namedtuple
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import matches_action
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch.actions import GroupAction
from launch_ros.actions import (
    LifecycleNode,
    Node,
    PushRosNamespace,
    SetParameter,
    SetRemap,
)
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition

from mrexp_core import paths
from mrexp_core.fleet import Fleet, FleetMember
from mrexp_core.world.world_spec import WorldSpec

from mrexp_sim import bridge_gen, nav2_params, rviz_gen, world_gen


#: How one platform is spawned, and the topic names its own stack uses.
#: Joined to the fleet YAML by ``RobotSpec.platform``.
#:
#: * ``spawner``       -- which vendor launch file spawns it
#: * ``vendor_config`` -- ``configs/fleet/vendor/<name>.yaml``
#: * ``odom``          -- vendor odometry topic, relative to the namespace
#: * ``cloud``         -- vendor 3D lidar cloud topic; ``None`` for a 2D lidar
#: * ``cmd_vel``       -- vendor velocity command topic
#: * ``spawn_z``       -- the vendor's default drop height
#: * ``model_name``    -- the Gazebo model name, as a format string over the
#:                        namespace
#: * ``stamped_cmd_vel`` -- whether ``cmd_vel`` wants ``TwistStamped``
#:
#: A ``namedtuple`` because ``launch`` doesn't register this file in
#: ``sys.modules``, which breaks ``dataclasses``.
PlatformSupport = namedtuple(
    "PlatformSupport",
    "spawner vendor_config odom cloud cmd_vel spawn_z model_name stamped_cmd_vel",
    defaults=("cmd_vel", 0.15, "{ns}", False),
)


PLATFORMS = {
    # clearpath_simulator: robot_spawn.launch.py brings up the description,
    # ros2_control and the sensor bridges. `platform/odom/filtered` is the
    # EKF estimate, not raw wheel odometry.
    "clearpath_husky_a200": PlatformSupport(
        spawner="clearpath",
        vendor_config="a200",
        odom="platform/odom/filtered",
        cloud="sensors/lidar3d_0/points",
        # robot_spawn.launch.py's own default for `z`, and the A200 needs it:
        # base_link sits at the wheel axle, so a smaller drop creates the
        # wheels inside the ground plane.
        spawn_z=0.15,
        # `-name <namespace>/robot`, which Gazebo reads as model nesting.
        model_name="{ns}/robot",
        # twist_mux uses `use_stamped: true`, so the A200 wants TwistStamped.
        stamped_cmd_vel=True,
    ),
    # turtlebot4_simulator; the RPLIDAR is already a 2D scan.
    "turtlebot4": PlatformSupport(
        spawner="turtlebot4",
        vendor_config="turtlebot4",
        odom="odom",
        cloud=None,
        # turtlebot4_spawn.launch.py's own default for `z`: the Create 3's
        # base_link is at floor level and it spawns flat.
        spawn_z=0.0,
        # `GetNamespacedName(namespace, 'turtlebot4')`, so the model is nested
        # under the namespace exactly as Clearpath's is.
        model_name="{ns}/turtlebot4",
        # The Create 3's motion_control subscribes `cmd_vel` as TwistStamped
        # (plain Twist goes to `cmd_vel_unstamped`).
        stamped_cmd_vel=True,
    ),
}

#: Spawner timeouts, raised together for a loaded machine: a late
#: ``load_controller`` response otherwise leaves the controller unconfigured.
SPAWNER_TIMEOUTS: tuple[str, ...] = (
    "--controller-manager-timeout", "60",
    "--service-call-timeout", "60",
    "--switch-timeout", "60",
)

#: Seconds between two robots' spawns, and before the autonomy stack starts.
#: Raise it if spawns or lifecycle transitions time out.
SPAWN_STAGGER = 8.0
STACK_DELAY = 6.0

#: The height band ``pointcloud_to_laserscan`` keeps, in the robot's base frame:
#: above the rough slabs (the Husky drives over them), below the walls and
#: the robot's own arch.
SCAN_MIN_HEIGHT = 0.10
SCAN_MAX_HEIGHT = 0.80


def _generated_root() -> Path:
    """Where this launch writes everything it generates: ``$MREXP_GENERATED_DIR``,
    or ``src/mrexp_sim`` in the source tree.
    """
    env = os.environ.get("MREXP_GENERATED_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return paths.repo_root() / "src" / "mrexp_sim"


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _platform(member: FleetMember) -> PlatformSupport:
    key = member.spec.platform
    if key not in PLATFORMS:
        raise RuntimeError(
            f"{member.id}: configs/fleet/{member.spec.name}.yaml declares "
            f"platform {key!r}, which bringup has no vendor spawn for. "
            f"Known: {sorted(PLATFORMS)}. Add a PlatformSupport entry -- and a "
            "vendor robot.yaml under configs/fleet/vendor/ -- rather than "
            "spawning it as something else."
        )
    return PLATFORMS[key]


def _stage_clearpath_setup(member: FleetMember, setup_root: Path) -> Path:
    """``<setup_root>/<id>/robot.yaml``, with the namespace set to this instance's id.
    A copy under the generated tree, never ``configs/`` itself.
    """
    source = paths.fleet_dir() / "vendor" / f"{_platform(member).vendor_config}.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    raw.setdefault("system", {}).setdefault("ros2", {})["namespace"] = member.id

    out_dir = setup_root / member.id
    # Wiped rather than merged: the generator's previous output is in here, and
    # a stale generated description is the same failure as a stale world SDF.
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "robot.yaml").write_text(
        f"# GENERATED by mrexp_sim/launch/bringup.launch.py from {source}\n"
        f"# with system.ros2.namespace overridden to {member.id!r}. Do not edit:\n"
        "# edit configs/fleet/vendor/ instead.\n"
        + yaml.safe_dump(raw, sort_keys=False),
        encoding="utf-8",
    )
    return out_dir


#: Clearpath's generator chain, in the order ``robot_spawn.launch.py`` runs it.
#: Each reads ``<setup_path>/robot.yaml`` and writes beside it.
CLEARPATH_GENERATORS = (
    ("clearpath_generator_common", "generate_description"),
    ("clearpath_generator_common", "generate_semantic_description"),
    ("clearpath_generator_gz", "generate_launch"),
    ("clearpath_generator_gz", "generate_param"),
)


def _generate_clearpath(setup_dir: Path) -> None:
    """Run the vendor generators over a staged ``robot.yaml``, synchronously.

    Done here instead of via ``robot_spawn.launch.py``'s ``generate``, whose
    event-handler chain loses ``setup_path`` when the file is included. The
    include gets ``generate:=false``.
    """
    for package, executable in CLEARPATH_GENERATORS:
        done = subprocess.run(
            ["ros2", "run", package, executable, "-s", str(setup_dir) + os.sep],
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"{package}/{executable} failed for {setup_dir} "
                f"(exit {done.returncode}). The vendor description could not be "
                "generated, so there is nothing to spawn.\n"
                + (done.stderr or done.stdout).strip()
            )


#: Vendor frame names to prefix with ``<id>/``. Only these values are rewritten.
VENDOR_FRAMES = frozenset({"odom", "base_link", "base_footprint"})

#: Keys whose value is a TF frame, across the generated Clearpath configs:
#: ``platform_velocity_controller`` (control.yaml), ``ekf_node``
#: (localization.yaml) and ``imu_filter`` (imu_filter.yaml).
FRAME_KEYS = frozenset({
    "odom_frame_id", "base_frame_id", "odom_frame", "base_link_frame",
    "world_frame", "fixed_frame", "frame_id",
})


def _prefix_frames(node, prefix: str) -> int:
    """Rewrite every unprefixed vendor frame name in a loaded YAML tree (recursively)."""
    changed = 0
    if isinstance(node, dict):
        for key, value in node.items():
            if key in FRAME_KEYS and isinstance(value, str) and value in VENDOR_FRAMES:
                node[key] = f"{prefix}{value}"
                changed += 1
            else:
                changed += _prefix_frames(value, prefix)
    elif isinstance(node, list):
        for item in node:
            changed += _prefix_frames(item, prefix)
    return changed


def _prefix_clearpath_setup(member: FleetMember, setup_dir: Path) -> list[Path]:
    """Prefix the generated Clearpath configs' frames with ``<id>/``, for the single
    global TF tree. Returns the files changed.
    """
    prefix = f"{member.id}/"
    touched: list[Path] = []
    for path in sorted(setup_dir.rglob("*.yaml")):
        if path.name == "robot.yaml":
            continue  # the input, not generated output
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError:
            continue
        if raw is None or _prefix_frames(raw, prefix) == 0:
            continue
        path.write_text(
            f"# Frames prefixed with {prefix!r} by bringup.launch.py; see\n"
            "# _prefix_clearpath_setup for why, and docs/PLAN.md §S1.\n"
            + yaml.safe_dump(raw, sort_keys=False),
            encoding="utf-8",
        )
        touched.append(path)
    return touched


#: ROS topic suffix the TB4's bridged ``Pose_V`` lands on (internal).
POSE_VECTOR_SUFFIX = "/_pose_vector"


def _pose_relay(member: FleetMember, world: WorldSpec) -> Node:
    """Turn the TB4's vendor-published pose vector into its ground-truth pose.
    See :mod:`mrexp_sim.pose_relay`.
    """
    model = _platform(member).model_name.format(ns=member.id)
    return Node(
        package="mrexp_sim",
        executable="pose_relay",
        name="pose_relay",
        namespace=member.id,
        output="screen",
        parameters=[{
            "use_sim_time": True,
            "model_name": model,
            # The A200's injected publisher stamps the world name, and
            # ground_truth_tf reads frame_id, so both robots must agree.
            "world_frame": world.name,
            "input_topic": f"/{member.id}{POSE_VECTOR_SUFFIX}",
            "output_topic": f"/{member.id}/pose_ground_truth",
        }],
    )


def _meter_entries(fleet: Fleet) -> list[world_gen.MeterEntry]:
    """EnergyMeter entries for every member whose fleet YAML has a ``meter:``."""
    return [
        world_gen.MeterEntry(
            robot_id=m.id,
            model_name=_platform(m).model_name.format(ns=m.id),
            meter=m.spec.meter,
        )
        for m in fleet
        if m.spec.meter is not None
    ]


def _pose_bridge_config(
    member: FleetMember, out_dir: Path, battery: bool, meter: bool = False
) -> Path:
    """The ground-truth pose bridge, and only it; the vendor stacks bridge the rest."""
    keep = (
        ("pose_ground_truth",)
        + (("battery_state",) if battery else ())
        # The EnergyMeter is ours too (world-level, src/mrexp_gz), so its
        # topics ride this bridge.
        + (tuple(bridge_gen.METER_TOPICS.values()) if meter else ())
    )
    entries = [
        e
        for e in bridge_gen.robot_entries(member, with_battery=battery, with_meter=meter)
        if e["ros_topic_name"].rsplit("/", 1)[-1] in keep
    ]
    # The gz topic uses the vendor's nested model name from PLATFORMS
    # (`/model/<ns>/<something>/pose`), not `/model/<id>/pose`.
    vendor = _platform(member)
    model = vendor.model_name.format(ns=member.id)
    for entry in entries:
        if not entry["ros_topic_name"].endswith("pose_ground_truth"):
            continue
        entry["gz_topic_name"] = f"/model/{model}/pose"
        if vendor.spawner != "clearpath":
            # The TB4 publishes gz.msgs.Pose_V: bridge it as TFMessage to a private
            # topic
            # and let mrexp_sim.pose_relay extract the robot's entry.
            entry["ros_topic_name"] = f"/{member.id}{POSE_VECTOR_SUFFIX}"
            entry["ros_type_name"] = "tf2_msgs/msg/TFMessage"
            entry["gz_type_name"] = "gz.msgs.Pose_V"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"bridge_pose_{member.id}.yaml"
    path.write_text(
        "# GENERATED by bringup.launch.py from mrexp_sim.bridge_gen.\n"
        "# The ground-truth pose only: every other topic is the vendor stack's.\n"
        + yaml.safe_dump(entries, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _pose_publisher_innerxml() -> str:
    """The ``PosePublisher`` body, read out of ``urdf/pose_truth.urdf.xacro``."""
    share = Path(__file__).resolve().parent.parent  # share/mrexp_sim
    xacro = share / "urdf" / "pose_truth.urdf.xacro"
    if not xacro.is_file():  # source tree, not an install
        xacro = paths.repo_root() / "src" / "mrexp_sim" / "urdf" / "pose_truth.urdf.xacro"
    text = xacro.read_text(encoding="utf-8")
    body = re.search(r"<plugin\b[^>]*>(.*?)</plugin>", text, re.S)
    if body is None:
        raise RuntimeError(f"no <plugin> element in {xacro}")
    # One line, comments stripped: this becomes a protobuf string field.
    inner = re.sub(r"<!--.*?-->", "", body.group(1), flags=re.S)
    return re.sub(r"\s+", "", inner)


def _clearpath_spawn(member: FleetMember, world: WorldSpec,
                     setup_dir: Path) -> IncludeLaunchDescription:
    from ament_index_python.packages import get_package_share_directory

    x, y, yaw = world.spawn_pose(member.spec.name, member.index)
    launch_file = (
        Path(get_package_share_directory("clearpath_gz")) / "launch" / "robot_spawn.launch.py"
    )
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(launch_file)),
        launch_arguments={
            "world": world.name,
            "setup_path": str(setup_dir) + os.sep,
            "x": str(x),
            "y": str(y),
            # The vendor's own default drop, not gz_pose.DEFAULT_DROP: the
            # A200's base_link sits at the wheel axle, so 2 cm would create the
            # wheels inside the ground plane and launch the robot skyward.
            "z": str(_platform(member).spawn_z),
            "yaw": str(yaw),
            # Already done, synchronously, by _generate_clearpath: see there
            # for why this cannot be left to the include.
            "generate": "false",
            # Clearpath's own RViz is single-robot and on an unprefixed frame.
            "rviz": "false",
            "use_sim_time": "true",
        }.items(),
    )


#: The Create 3 nodes from ``create3_nodes.launch.py``, as
#: ``(executable, parameter file)``, without its control include (see
#: :func:`_tb4_create3_nodes`). ``motion_control`` and ``ui_mgr`` are built
#: separately.
CREATE3_NODES = (
    ("hazards_vector_publisher", "hazard_vector_params.yaml"),
    ("ir_intensity_vector_publisher", "ir_intensity_vector_params.yaml"),
    ("wheel_status_publisher", "wheel_status_params.yaml"),
    ("mock_publisher", "mock_params.yaml"),
    ("robot_state", "robot_state_params.yaml"),
    ("kidnap_estimator_publisher", "kidnap_estimator_params.yaml"),
)


#: Vendor TB4 sensors to remove with ``tb4_sensors:=minimal`` (name prefixes):
#: the cliff and IR-intensity rings and the OAK-D camera, leaving only the
#: RPLIDAR. They cost rendering time and slow ``/clock`` badly. The IMU and
#: bumper stay.
TB4_PRUNED_SENSORS = ("rgbd_camera", "cliff_", "ir_intensity_")


def _tb4_control_params(member: FleetMember, out_dir: Path) -> Path:
    """``irobot_create_control``'s ``control.yaml``, with the frames prefixed.

    Sets the controller's ``tf_frame_prefix`` so it broadcasts ``<id>/odom ->
    <id>/base_link``; everything else is kept as shipped.
    """
    from ament_index_python.packages import get_package_share_directory

    vendor = (
        Path(get_package_share_directory("irobot_create_control"))
        / "config"
        / "control.yaml"
    )
    tree = yaml.safe_load(vendor.read_text(encoding="utf-8"))
    # The file is keyed `/**:`; the controller's own block is nested under it.
    for block in tree.values():
        params = block.get("diffdrive_controller", {}).get("ros__parameters")
        if params is None:
            continue
        # Don't rename odom_frame_id/base_frame_id: the controller already prefixes
        # with its namespace; make that prefix explicit instead.
        params["tf_frame_prefix_enable"] = True
        params["tf_frame_prefix"] = f"{member.id}/"
    # Match the controller_manager rate to the physics step (the vendor's 1000 Hz
    # is faster than Gazebo can run it).
    for block in tree.values():
        cm = block.get("controller_manager", {}).get("ros__parameters")
        if cm is not None:
            cm["update_rate"] = int(round(1.0 / world_gen.MAX_STEP_SIZE))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"control_{member.id}.yaml"
    path.write_text(
        "# GENERATED by bringup.launch.py from "
        "irobot_create_control/config/control.yaml.\n"
        "# Only tf_frame_prefix[_enable] differ; see _tb4_control_params.\n"
        + yaml.safe_dump(tree, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _prune_tb4_sensors(urdf: str) -> tuple[str, list[str], list[str]]:
    """Drop the ``<sensor>`` elements named in :data:`TB4_PRUNED_SENSORS`.

    Returns the rewritten URDF, the names dropped and the names kept. The empty
    ``<gazebo reference>`` wrappers are left in place.
    """
    root = ET.fromstring(urdf)
    dropped: list[str] = []
    kept: list[str] = []
    for parent in root.iter():
        for sensor in list(parent.findall("sensor")):
            name = sensor.get("name", "")
            if name.startswith(TB4_PRUNED_SENSORS):
                parent.remove(sensor)
                dropped.append(name)
            else:
                kept.append(name)
    return ET.tostring(root, encoding="unicode"), sorted(dropped), sorted(kept)


#: The render engine for the TB4's ``Sensors`` system, which renders every
#: sensor in a mixed fleet. The vendor's ``ogre`` lets the Husky's lidar see
#: through walls, so it is rewritten to ``ogre2``.
#: ``MREXP_TB4_RENDER_ENGINE=ogre`` restores the vendor engine.
TB4_RENDER_ENGINE = "ogre2"
TB4_RENDER_ENGINE_ENV = "MREXP_TB4_RENDER_ENGINE"


def set_tb4_render_engine(urdf: str, engine: str) -> str:
    """Rewrite the description's single ``<render_engine>`` to ``engine``."""
    found = re.findall(r"<render_engine>\s*([^<\s]+)\s*</render_engine>", urdf)
    if len(found) != 1:
        raise RuntimeError(
            f"expected one <render_engine> in the TB4 description, found {found}: "
            "the vendor's Sensors block changed shape"
        )
    return re.sub(r"<render_engine>\s*[^<\s]+\s*</render_engine>",
                  f"<render_engine>{engine}</render_engine>", urdf)


def _tb4_description(
    member: FleetMember, out_dir: Path, control_params: Path,
    sensors: str = "minimal",
) -> str:
    """The vendor TB4 description, with the edits bringup has to own.

    Expanded like ``robot_description.launch.py`` does, then:

    1. ``gz_ros2_control``'s ``<parameters>`` points at
       :func:`_tb4_control_params`.
    2. The ``/tf`` and ``/tf_static`` remappings are dropped, so odometry
       reaches the global tree.
    3. Unwanted sensors are removed unless ``sensors="full"``
       (:data:`TB4_PRUNED_SENSORS`).
    4. The ``Sensors`` render engine is set to :data:`TB4_RENDER_ENGINE`.

    Returned as a string; a copy is written beside the other generated assets.
    """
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
        raise RuntimeError(
            f"{member.id}: xacro failed on the vendor TurtleBot 4 description "
            f"(exit {done.returncode}).\n" + (done.stderr or done.stdout).strip()
        )
    urdf = done.stdout

    before = urdf
    urdf = re.sub(
        r"<parameters>[^<]*irobot_create_control/config/control\.yaml</parameters>",
        f"<parameters>{control_params}</parameters>",
        urdf,
    )
    if urdf == before:
        raise RuntimeError(
            f"{member.id}: could not repoint the gz_ros2_control <parameters> "
            "block in the vendor description. The TurtleBot would come up with "
            "the vendor's 1 kHz update_rate and no tf_frame_prefix, which is a "
            "robot whose controllers never load and whose odom frame does not "
            "exist. Check whether turtlebot4_description still routes "
            "irobot_create_control/config/control.yaml through <parameters>."
        )
    # Only inside the gz_ros2_control <ros> block; both are on their own lines.
    urdf = re.sub(r"\s*<remapping>/tf(_static)?:=tf(_static)?</remapping>", "", urdf)

    if sensors != "full":
        urdf, dropped, kept = _prune_tb4_sensors(urdf)
        if not dropped:
            raise RuntimeError(
                f"{member.id}: tb4_sensors:={sensors} matched nothing to prune "
                f"(sensors present: {kept}). Either the vendor renamed them or "
                "the description changed shape -- failing rather than silently "
                "running the §1.3-violating sensor suite and the clock rate "
                "that comes with it. Pass tb4_sensors:=full to accept it."
            )

    # 4. The world's render engine: see TB4_RENDER_ENGINE.
    urdf = set_tb4_render_engine(
        urdf, os.environ.get(TB4_RENDER_ENGINE_ENV) or TB4_RENDER_ENGINE
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"description_{member.id}.urdf").write_text(urdf, encoding="utf-8")
    return urdf


def _tb4_create3_nodes(member: FleetMember, control_params: Path) -> list:
    """``create3_nodes.launch.py`` minus its control include, plus ours.

    The vendor control include resolves its namespace inside an event handler
    (which fails in an included scope) and publishes static aliases that split
    the global TF tree. So the nodes are kept and the controller spawners are
    ours, with an explicit namespace.
    """
    from ament_index_python.packages import get_package_share_directory

    cfg = Path(get_package_share_directory("irobot_create_common_bringup")) / "config"
    # No `namespace=`: these are visited inside this group's PushRosNamespace,
    # exactly as they are inside the vendor's. Setting it as well would nest it
    # twice (`/<id>/<id>`).
    common = {"output": "screen"}
    nodes: list = [
        Node(
            package="irobot_create_nodes", executable=exe, name=exe,
            parameters=[str(cfg / params), {"use_sim_time": True}], **common,
        )
        for exe, params in CREATE3_NODES
    ]
    nodes.append(
        Node(
            package="irobot_create_nodes", executable="motion_control",
            name="motion_control",
            # The vendor's value. `backup_only` keeps the cliff/bumper reflexes
            # that stop the robot from driving off an edge, without the full
            # safety override that would also cap Nav2's commanded speed.
            parameters=[{"use_sim_time": True, "safety_override": "backup_only"}],
            **common,
        )
    )
    nodes.append(
        Node(
            package="irobot_create_nodes", executable="ui_mgr", name="ui_mgr",
            parameters=[
                str(cfg / "ui_mgr_params.yaml"),
                {"use_sim_time": True, "gazebo": "ignition"},
            ],
            **common,
        )
    )
    # Spawn the controllers in order, with the namespace given outright.
    # ROS_HOME is per robot so spawners don't queue on one global file lock.
    spawner_home = str(control_params.parent / "spawner_home" / member.id)
    common_spawner = {**common, "additional_env": {"ROS_HOME": spawner_home}}
    jsb = Node(
        package="controller_manager", executable="spawner",
        name="spawner_joint_state_broadcaster",
        arguments=["joint_state_broadcaster", "-c", "controller_manager",
                   *SPAWNER_TIMEOUTS],
        **common_spawner,
    )
    diff = Node(
        package="controller_manager", executable="spawner",
        name="spawner_diffdrive_controller",
        # Explicit namespace: a pushed namespace doesn't reach event-handler actions.
        namespace=member.id,
        arguments=["diffdrive_controller", "-c", "controller_manager",
                   "--param-file", str(control_params),
                   *SPAWNER_TIMEOUTS],
        **common_spawner,
    )
    nodes.append(jsb)
    # Same ordering the vendor wants -- the broadcaster first -- but keyed on
    # OUR node, whose namespace is a string, so nothing has to be resolved
    # later in a scope that no longer exists.
    nodes.append(
        RegisterEventHandler(
            event_handler=OnProcessExit(target_action=jsb, on_exit=[diff])
        )
    )
    return nodes


def _turtlebot4_spawn(
    member: FleetMember, world: WorldSpec, config_dir: Path,
    sensors: str = "minimal",
) -> GroupAction:
    """The TB4 spawn, as its pieces rather than ``turtlebot4_spawn.launch.py``.

    ===========================  ============================================
    ``robot_description``        ``turtlebot4_description``, as-is
    the dock                     ``irobot_create_common_bringup``, as-is
    the two ``create`` calls     ours, trivially (``-topic`` + the spawn pose)
    the gz<->ROS bridges         ``turtlebot4_gz_bringup``, as-is
    the TB4 nodes                ``turtlebot4_gz_bringup``, as-is
    the Create 3 gz nodes        ``irobot_create_gz_bringup``, as-is
    the Create 3 nodes           :func:`_tb4_create3_nodes`
    the sensor frame statics     ours, because the parents are now prefixed
    ===========================  ============================================

    The vendor's localization, SLAM, Nav2 and RViz are not launched.
    """
    from ament_index_python.packages import get_package_share_directory

    tb4_gz = Path(get_package_share_directory("turtlebot4_gz_bringup"))
    create_common = Path(get_package_share_directory("irobot_create_common_bringup"))
    create_gz = Path(get_package_share_directory("irobot_create_gz_bringup"))

    x, y, yaw = world.spawn_pose(member.spec.name, member.index)
    robot_name = f"{member.id}/turtlebot4"
    # Still passed to the vendor bridges below, which name their gz topics
    # after it. The dock model itself is NOT spawned -- see _create below.
    dock_name = f"{member.id}/standard_dock"
    spawn_z = _platform(member).spawn_z

    def _inc(path: Path, args: dict[str, str]) -> IncludeLaunchDescription:
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(path)), launch_arguments=args.items()
        )

    # Generated first: the description below embeds its path, and the spawner
    # loads it again before configuring the controller.
    control_params = _tb4_control_params(member, config_dir)

    def _create(name: str, topic: str, cx: float, cy: float, cyaw: float) -> Node:
        return Node(
            package="ros_gz_sim", executable="create", output="screen",
            arguments=["-name", name, "-topic", topic,
                       "-x", str(cx), "-y", str(cy), "-z", str(spawn_z),
                       "-Y", str(cyaw)],
        )

    actions: list = [
        # Vendor includes take their namespace from this push.
        PushRosNamespace(member.id),
        # Our description (see _tb4_description). `frame_prefix` prefixes the frames.
        Node(
            package="robot_state_publisher", executable="robot_state_publisher",
            name="robot_state_publisher", output="screen",
            parameters=[{
                "use_sim_time": True,
                "robot_description": _tb4_description(
                    member, config_dir, control_params, sensors,
                ),
            }],
        ),
        Node(
            package="joint_state_publisher", executable="joint_state_publisher",
            name="joint_state_publisher", output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        _inc(create_common / "launch" / "dock_description.launch.py", {
            "gazebo": "ignition",
            "namespace": member.id,
        }),
        _create(robot_name, "robot_description", x, y, yaw),
        # The dock is not spawned: it sits right in front of the robot, and the
        # bumper reflex then fights every forward command.
        _inc(tb4_gz / "launch" / "ros_gz_bridge.launch.py", {
            "model": "standard",
            "robot_name": robot_name,
            "dock_name": dock_name,
            "namespace": member.id,
        }),
        _inc(tb4_gz / "launch" / "turtlebot4_nodes.launch.py", {
            "model": "standard",
        }),
        _inc(create_gz / "launch" / "create3_gz_nodes.launch.py", {
            "robot_name": robot_name,
            "dock_name": dock_name,
        }),
    ]
    actions.extend(_tb4_create3_nodes(member, control_params))
    # Sensor frame statics, as turtlebot4_spawn does them. The parents are
    # prefixed, since robot_state_publisher has a `frame_prefix`.
    for name, parent, child, rpy in (
        ("rplidar_stf", f"{member.id}/rplidar_link",
         f"{robot_name}/rplidar_link/rplidar", ("0", "0", "0")),
        ("camera_stf", f"{member.id}/oakd_rgb_camera_optical_frame",
         f"{robot_name}/oakd_rgb_camera_frame/rgbd_camera",
         ("1.5707", "-1.5707", "0")),
    ):
        actions.append(
            Node(
                package="tf2_ros", executable="static_transform_publisher",
                name=name, output="screen",
                arguments=["0", "0", "0", *rpy, parent, child],
            )
        )
    # Scoped so the namespace doesn't leak into the next robot's spawn.
    return GroupAction(actions, scoped=True)


def _tb4_pose_truth(member: FleetMember, world: WorldSpec, delay: float) -> TimerAction:
    """Superseded: the TurtleBot's ground truth comes from :func:`_pose_relay`.

    Only runs with ``tb4_pose_truth:=true``. Attaches a second ``PosePublisher``
    through ``/world/<w>/entity/system/add``, which fails (and can crash Gazebo)
    because the description already has one. Retried until the model exists,
    with a cap; not fatal.
    """
    inner = _pose_publisher_innerxml()
    model = _platform(member).model_name.format(ns=member.id)
    req = (
        f'entity: {{name: "{model}", type: MODEL}}, '
        'plugins: [{name: "gz::sim::systems::PosePublisher", '
        f'filename: "gz-sim-pose-publisher-system", innerxml: "{inner}"}}]'
    )
    script = (
        "for i in $(seq 1 30); do "
        f"  if gz service -s /world/{world.name}/entity/system/add "
        "       --reqtype gz.msgs.EntityPlugin_V --reptype gz.msgs.Boolean "
        f"       --timeout 2000 --req '{req}' 2>&1 | grep -qi true; then "
        f"    echo 'ground truth: PosePublisher attached to model {model}'; exit 0; "
        "  fi; sleep 2; done; "
        f"echo 'WARNING {member.id}: could not attach the ground-truth"
        " PosePublisher. This is the SUPERSEDED path and nothing is lost:"
        f" mrexp_sim.pose_relay still publishes /{member.id}/pose_ground_truth"
        " from the publisher create3.urdf.xacro already runs. Drop"
        " tb4_pose_truth:=true (see bringup.launch.py:_tb4_pose_truth).' >&2"
    )
    return TimerAction(
        period=delay,
        actions=[ExecuteProcess(cmd=["bash", "-c", script], output="screen")],
    )


def _fleet_must_be_simulated(fleet: Fleet) -> None:
    """Refuse an offline-only (``simulated: false``) composition."""
    if not fleet.simulated:
        raise RuntimeError(
            f"fleet {fleet.name!r} is marked `simulated: false` in "
            "configs/fleet/compositions/"
        )


def _global_tf_rules():
    """Put a vendor launch's TF back onto the global ``/tf``.

    Both vendors remap ``/tf -> tf``. An identity ``SetRemap`` on ``/tf`` is
    applied first, so the vendor rule never fires. Not scoped, so it also covers
    nodes launched later.
    """
    return [SetRemap(src="/tf", dst="/tf"), SetRemap(src="/tf_static", dst="/tf_static")]


#: The xacro arguments ``description.launch.py`` expands the robot with,
#: repeated here only to read the description back.
def _xacro_argv(member: FleetMember, setup_dir: Path) -> list[str]:
    return [
        "xacro", str(setup_dir / "robot.urdf.xacro"),
        "is_sim:=true",
        f"gazebo_controllers:={setup_dir / 'platform' / 'config' / 'control.yaml'}",
        f"namespace:={member.id}",
    ]


def _gz_frame_aliases(member: FleetMember, setup_dir: Path) -> list[Node]:
    """Keep each sensor's own frame reachable after the description is prefixed.

    Gazebo sensors stamp unprefixed frames (e.g. ``lidar3d_0_laser``), so each is
    aliased from its prefixed self with an identity transform. Names are read from
    the expanded description. Two robots of the same platform would collide here.
    """
    try:
        done = subprocess.run(
            _xacro_argv(member, setup_dir), capture_output=True, text=True, timeout=120
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"{member.id}: could not expand the description: {exc}") from exc
    if done.returncode != 0:
        raise RuntimeError(
            f"{member.id}: xacro failed on the generated description "
            f"(exit {done.returncode}); without it the sensor frames cannot be "
            "aliased and no scan will ever reach SLAM.\n"
            + (done.stderr or done.stdout).strip()
        )
    frames = sorted(set(re.findall(r"<gz_frame_id>([^<]+)</gz_frame_id>", done.stdout)))
    return [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name=f"gz_frame_alias_{member.id}_{frame}",
            output="log",
            parameters=[{"use_sim_time": True}],
            arguments=[
                "--frame-id", f"{member.id}/{frame}",
                "--child-frame-id", frame,
            ],
        )
        for frame in frames
    ]


def _with_frame_prefix(member: FleetMember, spawn):
    """Wrap a vendor spawn so its ``robot_state_publisher`` prefixes frames
    (``SetParameter`` ``frame_prefix``, scoped per robot).
    """
    return GroupAction(
        scoped=True,
        actions=[SetParameter(name="frame_prefix", value=f"{member.id}/"), spawn],
    )


def _pointcloud_to_laserscan(member: FleetMember, cloud_topic: str) -> Node:
    """The Velodyne cloud -> the ``/scan`` SLAM and the costmaps consume."""
    spec = member.spec
    return Node(
        package="pointcloud_to_laserscan",
        executable="pointcloud_to_laserscan_node",
        name="pointcloud_to_laserscan",
        namespace=member.id,
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                "target_frame": f"{member.id}/base_link",
                "transform_tolerance": 0.05,
                "min_height": SCAN_MIN_HEIGHT,
                "max_height": SCAN_MAX_HEIGHT,
                "angle_min": -math.pi,
                "angle_max": math.pi,
                # Horizontal beam count from the fleet YAML.
                "angle_increment": 2.0 * math.pi / spec.sensor.horizontal_samples,
                "scan_time": 1.0 / spec.sensor.rate,
                # Inner bound from the body (RobotSpec.min_usable_range).
                "range_min": spec.min_usable_range,
                "range_max": spec.sensor.range_max,
                "use_inf": True,
                "inf_epsilon": 1.0,
                # One thread.
                "concurrency_level": 1,
            }
        ],
        remappings=[
            ("cloud_in", cloud_topic),
            ("scan", spec.sensor.ros_scan_topic(member.id)),
        ],
    )


def map_extent(world: WorldSpec) -> list[float]:
    """``map_merge``'s ``extent`` parameter: the world's ``GridGeometry``."""
    g = world.geometry
    return [float(g.origin_x), float(g.origin_y), float(g.width), float(g.height),
            float(g.resolution)]


def _map_anchor(member: FleetMember, world: WorldSpec) -> Node:
    """The static ``map -> <id>/map``, from the robot's spawn pose."""
    x, y, yaw = world.spawn_pose(member.spec.name, member.index)
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name=f"map_anchor_{member.id}",
        output="screen",
        parameters=[{"use_sim_time": True}],
        arguments=[
            "--x", str(x), "--y", str(y), "--z", "0.0",
            "--yaw", str(yaw), "--pitch", "0.0", "--roll", "0.0",
            "--frame-id", "map",
            "--child-frame-id", f"{member.id}/map",
        ],
    )


def _odom_truth_anchor(member: FleetMember, world: WorldSpec) -> Node:
    """The static ``map -> <id>/odom_truth`` at the spawn pose: slam_toolbox's
    odometry frame under known poses (:func:`mrexp_sim.nav2_params.odom_truth_frame`).
    """
    x, y, yaw = world.spawn_pose(member.spec.name, member.index)
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name=f"odom_truth_anchor_{member.id}",
        output="screen",
        parameters=[{"use_sim_time": True}],
        arguments=[
            "--x", str(x), "--y", str(y), "--z", "0.0",
            "--yaw", str(yaw), "--pitch", "0.0", "--roll", "0.0",
            "--frame-id", "map",
            "--child-frame-id", nav2_params.odom_truth_frame(member),
        ],
    )


def _slam(member: FleetMember, params: Path, log_level: str) -> list:
    """``slam_toolbox``, with its lifecycle driven from here via ``EmitEvent``
    (see :data:`mrexp_sim.nav2_params.LIFECYCLE_NODES`).
    """
    node = LifecycleNode(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        namespace=member.id,
        output="screen",
        parameters=[str(params)],
        # slam_toolbox publishes on an absolute `/map`; remap it to `/<id>/map` so
        # map_merge owns `/map`.
        remappings=[("/map", f"/{member.id}/map"),
                    ("/map_metadata", f"/{member.id}/map_metadata")],
        arguments=["--ros-args", "--log-level", log_level],
    )
    configure = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(node),
            transition_id=Transition.TRANSITION_CONFIGURE,
        )
    )
    activate = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=node,
            start_state="configuring",
            goal_state="inactive",
            entities=[
                LogInfo(msg=f"{member.id}: slam_toolbox configured, activating"),
                EmitEvent(
                    event=ChangeState(
                        lifecycle_node_matcher=matches_action(node),
                        transition_id=Transition.TRANSITION_ACTIVATE,
                    )
                ),
            ],
        )
    )
    # The handler is registered before the transition is emitted, or the
    # activate can miss a configure that finished first.
    return [node, activate, configure, _slam_watchdog(member)]


#: When the slam_toolbox watchdog starts, and how often / how long it checks.
SLAM_WATCHDOG_DELAY_S = 40.0
SLAM_WATCHDOG_PERIOD_S = 10.0
SLAM_WATCHDOG_TRIES = 30


def _slam_watchdog(member: FleetMember) -> TimerAction:
    """Finish a lifecycle transition the event chain dropped under load.
    Exits as soon as the node is active.
    """
    fqn = f"/{member.id}/slam_toolbox"
    script = (
        f"for i in $(seq 1 {SLAM_WATCHDOG_TRIES}); do "
        f"s=$(ros2 lifecycle get {fqn} 2>/dev/null); "
        'case "$s" in '
        f"active*) echo 'slam watchdog: {fqn} active'; exit 0;; "
        f"inactive*) echo 'slam watchdog: {fqn} inactive, activating'; "
        f"ros2 lifecycle set {fqn} activate;; "
        f"unconfigured*) echo 'slam watchdog: {fqn} unconfigured, configuring'; "
        f"ros2 lifecycle set {fqn} configure;; "
        "esac; "
        f"sleep {SLAM_WATCHDOG_PERIOD_S:g}; done; "
        f"echo 'slam watchdog: {fqn} still not active, giving up'"
    )
    return TimerAction(
        period=SLAM_WATCHDOG_DELAY_S,
        actions=[ExecuteProcess(cmd=["bash", "-c", script], output="screen",
                                name=f"slam_watchdog_{member.id}")],
    )


def _nav2(member: FleetMember, params: Path, velocity_smoother: bool,
          log_level: str) -> list[Node]:
    """One Nav2 stack in one namespace, launched node by node (no amcl,
    map_server, collision_monitor or docking_server). ``/tf`` stays global.
    """
    vendor = _platform(member)
    common = dict(namespace=member.id, output="screen",
                  arguments=["--ros-args", "--log-level", log_level])
    # odom_topic is a parameter, so it is overridden per node.
    odom = {"odom_topic": f"/{member.id}/{vendor.odom}"}
    params_s = str(params)

    # With the smoother, controller and behaviours publish to cmd_vel_nav and
    # the smoother publishes cmd_vel.
    cmd_out = "cmd_vel_nav" if velocity_smoother else vendor.cmd_vel

    nodes = [
        Node(package="nav2_controller", executable="controller_server",
             name="controller_server", parameters=[params_s, odom],
             remappings=[("cmd_vel", cmd_out)], **common),
        Node(package="nav2_smoother", executable="smoother_server",
             name="smoother_server", parameters=[params_s], **common),
        Node(package="nav2_planner", executable="planner_server",
             name="planner_server", parameters=[params_s], **common),
        Node(package="nav2_behaviors", executable="behavior_server",
             name="behavior_server", parameters=[params_s],
             remappings=[("cmd_vel", cmd_out)], **common),
        Node(package="nav2_bt_navigator", executable="bt_navigator",
             name="bt_navigator", parameters=[params_s, odom], **common),
    ]
    if velocity_smoother:
        nodes.append(
            Node(package="nav2_velocity_smoother", executable="velocity_smoother",
                 name="velocity_smoother", parameters=[params_s, odom],
                 remappings=[("cmd_vel", cmd_out),
                             ("cmd_vel_smoothed", vendor.cmd_vel)], **common)
        )
    nodes.append(
        # The managed list comes from the same flags these nodes are launched from.
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager_navigation", parameters=[params_s], **common)
    )
    return nodes


def _setup(context, *args, **kwargs) -> list:
    cfg = {name: LaunchConfiguration(name).perform(context) for name in (
        "world", "fleet", "slam", "nav2", "map_merge", "ground_truth", "rviz",
        "gui", "rtf", "map_topic", "conform", "generate", "velocity_smoother",
        "tb4_sensors",
        "battery", "energy_meter", "spawn_stagger", "log_level", "tb4_pose_truth",
        "slam_known_poses", "carve_map",
    )}
    use_slam = _as_bool(cfg["slam"])
    use_nav2 = _as_bool(cfg["nav2"])
    use_merge = _as_bool(cfg["map_merge"])
    ground_truth = _as_bool(cfg["ground_truth"])
    # Mapping with known poses needs a true pose to map from: ground truth only.
    known_poses = ground_truth and _as_bool(cfg["slam_known_poses"])
    use_rviz = _as_bool(cfg["rviz"])
    gui = _as_bool(cfg["gui"])
    smoother = _as_bool(cfg["velocity_smoother"])
    battery = _as_bool(cfg["battery"])
    meter_on = _as_bool(cfg["energy_meter"])
    stagger = float(cfg["spawn_stagger"])
    log_level = cfg["log_level"]

    world = WorldSpec.load(cfg["world"])
    fleet = Fleet.load(cfg["fleet"])
    _fleet_must_be_simulated(fleet)
    for member in fleet:          # fail now, not at the Nth spawn
        _platform(member)

    actions: list = [
        LogInfo(msg=f"bringup: world {world.name}, fleet {fleet.name} "
                    f"({', '.join(fleet.ids)}), slam={use_slam} nav2={use_nav2} "
                    f"ground_truth={ground_truth}")
    ]
    if use_nav2 and not use_slam and not ground_truth:
        # With neither SLAM nor ground truth nothing publishes map -> <id>/odom.
        actions.append(LogInfo(
            msg="bringup: WARNING nav2 is on with slam:=false and "
                "ground_truth:=false -- nothing will publish map->odom, so the "
                "global costmaps will never get a map frame."
        ))

    # 1. The conformance gate. What robot_gen.py used to guarantee structurally.
    if _as_bool(cfg["conform"]):
        from mrexp_sim import vendor_conform

        reports = vendor_conform.check_all()
        failures = [f for r in reports for f in r.failures]
        for report in reports:
            actions.append(LogInfo(msg=str(report)))
        if failures:
            raise RuntimeError(
                f"{len(failures)} vendor conformance check(s) FAILED -- "
                "configs/fleet/ and the vendor descriptions disagree about the "
                "robot this run would be simulating. Fix configs/fleet/, or "
                "pass conform:=false to launch anyway and own the divergence.\n"
                + "\n".join(f"  {name}: {detail}" for name, _, detail in failures)
            )

    # Put every vendor node's TF back on the global /tf before anything is
    # launched; see _global_tf_rules.
    actions.extend(_global_tf_rules())

    # 2. The generated assets. Everything, every run.
    root = _generated_root()
    worlds_dir, config_dir, rviz_dir = root / "worlds", root / "config", root / "rviz"
    # No world-level Sensors plugin when a TurtleBot 4 is in the fleet; its
    # description declares one (see world_gen.SENSORS_ENGINE_CONFLICT).
    tb4_members = [m for m in fleet if _platform(m).spawner == "turtlebot4"]
    hosts_tb4 = bool(tb4_members)
    sdf = world_gen.write(
        world, worlds_dir,
        real_time_factor=float(cfg["rtf"]),
        sensors_render_engine=None if hosts_tb4 else world_gen.SENSORS_RENDER_ENGINE,
        energy_meters=_meter_entries(fleet) if meter_on else (),
    )
    if hosts_tb4:
        actions.append(LogInfo(msg=(
            "bringup: world Sensors system omitted -- the TurtleBot 4 supplies "
            "it (render engine 'ogre'). " + world_gen.SENSORS_ENGINE_CONFLICT)))
    nav2_params.write(
        fleet, world, config_dir,
        map_topic=None if cfg["map_topic"] == "own" else cfg["map_topic"],
        # With ground truth, ground_truth_tf owns map -> odom; slam_toolbox must not
        # publish it too.
        publish_slam_tf=not ground_truth,
        slam_known_poses=known_poses,
        # Local costmap in map, half a cell shifted. See nav2_params.local_in_map_ids.
        local_in_map=nav2_params.local_in_map_ids(fleet, ground_truth),
        velocity_smoother=smoother,
        # The vendor's cmd_vel shape, per robot. PLATFORMS stays the one table
        # that knows the vendor topic contract; see PlatformSupport.
        stamped_cmd_vel={m.id: _platform(m).stamped_cmd_vel for m in fleet},
        slam=use_slam,
        nav2=use_nav2,
    )
    rviz_config = rviz_gen.write(fleet, rviz_dir)
    actions.append(LogInfo(msg=f"bringup: generated {sdf} and {config_dir}"))

    # Prepend the generated directory to GZ_SIM_RESOURCE_PATH.
    actions.append(
        SetEnvironmentVariable(
            "GZ_SIM_RESOURCE_PATH",
            os.pathsep.join([str(worlds_dir), os.environ.get("GZ_SIM_RESOURCE_PATH", "")]),
        )
    )

    # 3. Gazebo, then the clock, before anything else exists.
    from ament_index_python.packages import get_package_share_directory

    gz_launch = (
        Path(get_package_share_directory("ros_gz_sim")) / "launch" / "gz_sim.launch.py"
    )
    # -r: start unpaused. -s: headless without the GUI.
    gz_args = f"-r -v3 {'' if gui else '-s '}{sdf.name}"
    # MREXP_GUI_CONFIG: a gz GUI layout for the screen recordings
    # (tools/gz-demo); unset, the GUI uses the user's default gui.config.
    gui_config = os.environ.get("MREXP_GUI_CONFIG", "")
    if gui and gui_config:
        gz_args += f" --gui-config {gui_config}"
    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(gz_launch)),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items(),
        )
    )
    # Only the clock is bridged here.
    clock_bridge = config_dir / "bridge_clock.yaml"
    clock_bridge.write_text(
        "# GENERATED by bringup.launch.py from mrexp_sim.bridge_gen.\n"
        + yaml.safe_dump([bridge_gen.clock_entry()], sort_keys=False),
        encoding="utf-8",
    )
    actions.append(
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="clock_bridge",
            output="screen",
            parameters=[{"config_file": str(clock_bridge), "use_sim_time": False}],
        )
    )

    # 4-5. Per robot: the vendor spawn, then its share of the autonomy stack.
    setup_root = root / "setup"
    for i, member in enumerate(fleet):
        vendor = _platform(member)
        spawn_at = stagger * i
        stack_at = spawn_at + STACK_DELAY

        if vendor.spawner == "clearpath":
            setup_dir = _stage_clearpath_setup(member, setup_root)
            if _as_bool(cfg["generate"]):
                _generate_clearpath(setup_dir)
            touched = _prefix_clearpath_setup(member, setup_dir)
            actions.append(LogInfo(
                msg=f"bringup: {member.id}: prefixed frames in "
                    + ", ".join(f.name for f in touched)
            ))
            spawn = _clearpath_spawn(member, world, setup_dir)
        else:
            spawn = _turtlebot4_spawn(
                member, world, config_dir, cfg["tb4_sensors"]
            )
        # Prefix frames per robot for the single global TF tree.
        spawn = _with_frame_prefix(member, spawn)
        actions.append(TimerAction(period=spawn_at, actions=[spawn]))

        # The ground-truth pose: injected for Clearpath; relayed from Pose_V for the
        # TB4.
        if vendor.spawner != "clearpath" and _as_bool(cfg["tb4_pose_truth"]):
            actions.append(LogInfo(msg=(
                f"bringup: {member.id}: tb4_pose_truth:=true attaches a SECOND "
                "PosePublisher; create3.urdf.xacro already runs one and the "
                "relay uses it. This path is superseded and known to fail with "
                "'PosePublisher plugin should be attached to a model entity'.")))
            actions.append(_tb4_pose_truth(member, world, spawn_at + 2.0))
        actions.append(
            TimerAction(period=stack_at, actions=[
                Node(
                    package="ros_gz_bridge",
                    executable="parameter_bridge",
                    name=f"pose_bridge_{member.id}",
                    output="screen",
                    parameters=[{
                        "config_file": str(
                            _pose_bridge_config(member, config_dir, battery, meter_on)
                        ),
                        "use_sim_time": True,
                    }],
                )
            ])
        )

        stack: list = []
        if vendor.spawner == "clearpath":
            stack.extend(_gz_frame_aliases(member, setup_dir))
        if vendor.cloud is not None:
            stack.append(_pointcloud_to_laserscan(member, f"/{member.id}/{vendor.cloud}"))
        if vendor.spawner != "clearpath":
            # The Pose_V -> PoseStamped relay; see _pose_relay. The A200 needs
            # none: its injected publisher emits a single Pose the bridge
            # carries to PoseStamped directly.
            stack.append(_pose_relay(member, world))
        stack.append(_map_anchor(member, world))
        if use_slam and known_poses:
            stack.append(_odom_truth_anchor(member, world))
        if use_slam:
            stack.extend(_slam(member, config_dir / f"slam_{member.id}.yaml", log_level))
        if use_nav2:
            stack.extend(_nav2(member, config_dir / f"nav2_{member.id}.yaml",
                               smoother, log_level))
        if stack:
            actions.append(TimerAction(period=stack_at, actions=stack))

    # 6. The fleet-wide nodes.
    fleet_at = stagger * max(len(fleet) - 1, 0) + STACK_DELAY
    tail: list = []
    if use_merge:
        tail.append(
            Node(
                package="mrexp_sim",
                executable="map_merge",
                name="map_merge",
                output="screen",
                parameters=[{
                    "use_sim_time": True,
                    "robot_ids": list(fleet.ids),
                    "map_frame": "map",
                    "publish_period": 1.0,
                    "output_topic": "/map",
                    # The world's own lattice (see mrexp_sim.map_merge).
                    "extent": map_extent(world),
                    # Publish cells a robot's body covered as free. Inscribed radii,
                    # one per
                    # robot_ids entry; zeros turn it off.
                    "carve_radii": [
                        float(m.spec.body.inscribed_radius)
                        if _as_bool(cfg["carve_map"]) else 0.0
                        for m in fleet
                    ],
                }],
            )
        )
    if ground_truth:
        tail.append(
            Node(
                package="mrexp_sim",
                executable="ground_truth_tf",
                name="ground_truth_tf",
                output="screen",
                parameters=[{
                    "use_sim_time": True,
                    "robot_ids": list(fleet.ids),
                    "map_frame": "map",
                    "publish_rate": 20.0,
                }],
            )
        )
        if any(_platform(m).spawner != "clearpath" for m in fleet):
            tail.append(LogInfo(
                msg="bringup: ground truth for the TurtleBot(s) comes from the "
                    "PosePublisher create3.urdf.xacro already runs, carried by "
                    "mrexp_sim.pose_relay -- nothing is attached at runtime. It "
                    "is change-triggered, so a robot that never moves publishes "
                    "no pose and its map->odom stays uncorrected until it does; "
                    "that is the publisher being idle, not missing. A pose_relay "
                    "warning about the model name is the real failure "
                    "(MIGRATION.md, 'The TB4's ground truth')."
            ))
    if use_rviz:
        tail.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                parameters=[{"use_sim_time": True}],
                arguments=["-d", str(rviz_config)],
            )
        )
    if tail:
        actions.append(TimerAction(period=fleet_at, actions=tail))
    return actions


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("world", default_value="world_a",
                             description="a configs/worlds/ name"),
        DeclareLaunchArgument("fleet", default_value="hetero",
                             description="a configs/fleet/compositions/ name"),
        DeclareLaunchArgument("slam", default_value="true",
                             description="one slam_toolbox per namespace"),
        DeclareLaunchArgument("nav2", default_value="true",
                             description="one Nav2 stack per namespace"),
        DeclareLaunchArgument("map_merge", default_value="true",
                             description="merge /<id>/map into /map"),
        DeclareLaunchArgument(
            "ground_truth", default_value="false",
            description="§2 ground-truth-pose mode: Gazebo's true pose drives "
                        "map->odom and slam_toolbox stops publishing it"),
        DeclareLaunchArgument(
            "slam_known_poses", default_value="true",
            description="with ground_truth: slam_toolbox maps from the true pose "
                        "(no scan matching, no loop closure) instead of wheel "
                        "odometry + scan matching. Ignored without ground_truth"),
        DeclareLaunchArgument(
            "carve_map", default_value="true",
            description="map_merge publishes occupied cells a robot's body has "
                        "covered as free (5.6 defect C)"),
        DeclareLaunchArgument("rviz", default_value="true",
                             description="RViz on the generated per-fleet config"),
        DeclareLaunchArgument("gui", default_value="true",
                             description="false runs Gazebo headless (gz sim -s), "
                                         "which is how §8's matrix runs"),
        DeclareLaunchArgument(
            "rtf", default_value=str(world_gen.CLOSED_LOOP_REAL_TIME_FACTOR),
            description="the world's <real_time_factor>. 1.0 because SLAM "
                        "matches each scan against the TF at the scan's own "
                        "timestamp, and an unthrottled clock leaves every scan "
                        "older than the oldest transform in the buffer -- SLAM "
                        "then drops every message and builds no map at all. 0 "
                        "is unthrottled, for sensors-only profiling."),
        DeclareLaunchArgument(
            "map_topic", default_value="/map",
            description="what the global costmaps' static layer subscribes to: "
                        "/map (the merge) or 'own' for each robot's own map, "
                        "which is the no-sharing baseline"),
        DeclareLaunchArgument("conform", default_value="true",
                             description="gate the launch on mrexp_sim.vendor_conform"),
        DeclareLaunchArgument("generate", default_value="true",
                             description="run Clearpath's generators over the "
                                         "staged robot.yaml before spawning; "
                                         "false reuses the previous generation"),
        DeclareLaunchArgument("velocity_smoother", default_value="true",
                             description="rate-limit cmd_vel before the vendor stack"),
        DeclareLaunchArgument("energy_meter", default_value="true",
                             description="mrexp_gz EnergyMeter in the world and "
                                         "/<id>/energy_measured_wh bridged (§S6)"),
        DeclareLaunchArgument("battery", default_value="false",
                             description="bridge the vendor battery state (§4 "
                                         "calibration runs only)"),
        DeclareLaunchArgument(
            "tb4_sensors", default_value="minimal", choices=["minimal", "full"],
            description="minimal strips the TurtleBot sensors §1.3 does not "
                        "want -- the OAK-D camera and the cliff and "
                        "IR-intensity lidar rings, 12 of its 13 rendering "
                        "sensors -- leaving the RPLIDAR, plus the IMU and the "
                        "bumper, which do not render. full keeps the vendor "
                        "description as shipped "
                        "and costs the RTF and the /clock rate to match "
                        "(see TB4_PRUNED_SENSORS)"),
        DeclareLaunchArgument("spawn_stagger", default_value=str(SPAWN_STAGGER),
                             description="seconds between two robots' spawns"),
        DeclareLaunchArgument("log_level", default_value="info"),
        DeclareLaunchArgument(
            "tb4_pose_truth", default_value="false",
            description="attach a SECOND ground-truth PosePublisher to the "
                        "spawned TurtleBot at runtime. SUPERSEDED and off by "
                        "default -- leave it off. ground_truth:=true needs "
                        "nothing from it: create3.urdf.xacro already runs a "
                        "PosePublisher and mrexp_sim.pose_relay carries it to "
                        "/<id>/pose_ground_truth. Turning this on is measured "
                        "to log 'PosePublisher plugin should be attached to a "
                        "model entity. Failed to initialize.' and segfault the "
                        "simulator. See _tb4_pose_truth."),
    ]
    return LaunchDescription([*args, OpaqueFunction(function=_setup)])
