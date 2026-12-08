"""Per-namespace Nav2 and ``slam_toolbox`` parameters, generated from the fleet YAML.

* Frames and topics are derived from ``member.id``.
* Velocity limits are ``spec.speed``, the ``s_r`` the optimization uses.
* Footprints come from the body (see :func:`body_footprint`).
* Costmap resolution is the world YAML's resolution.

The tree is wrapped under the robot id, like ``RewrittenYaml``'s ``root_key``.
Departures from ``nav2_bringup``, for CPU: Regulated Pure Pursuit behind a
``RotationShim`` instead of MPPI; no amcl, map_server, collision_monitor or
docking_server.

    python -m mrexp_sim.nav2_params hetero -o /tmp/params
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from collections.abc import Collection, Mapping
from typing import Any

import yaml

from mrexp_core.fleet import Fleet, FleetMember, RobotSpec
from mrexp_core.world.terrain import NARROW
from mrexp_core.world.world_spec import WorldSpec

#: The Nav2 lifecycle nodes ``lifecycle_manager`` brings up, in order
#: (``bt_navigator`` last). ``slam_toolbox`` is driven by the launch file with
#: ``EmitEvent`` instead, because its configure can exceed the lifecycle
#: manager's service timeout.
LIFECYCLE_NODES: tuple[str, ...] = (
    "controller_server",
    "smoother_server",
    "planner_server",
    "behavior_server",
    "bt_navigator",
    "velocity_smoother",
)


def passes_narrow(spec: RobotSpec) -> bool:
    """Does ``a_rh`` let this robot into ``narrow`` terrain? If so it gets a precise
    footprint (see :func:`body_footprint`).
    """
    return NARROW in spec.terrain


def body_is_round(spec: RobotSpec) -> bool:
    """Is this body a cylinder? Encoded as ``length == width`` in the fleet YAML."""
    return abs(spec.body.length - spec.body.width) < 1e-9


def body_footprint(spec: RobotSpec) -> list[list[float]]:
    """The body as a rectangle in ``base_link``, for the costmap's ``footprint``.

    Only for genuinely rectangular bodies: a square polygon for a cylinder is
    checked at its circumscribed radius and gains nothing over ``robot_radius``.
    """
    half_x = spec.body.length / 2.0
    half_y = spec.body.width / 2.0
    return [
        [round(half_x, 4), round(half_y, 4)],
        [round(half_x, 4), round(-half_y, 4)],
        [round(-half_x, 4), round(-half_y, 4)],
        [round(-half_x, 4), round(half_y, 4)],
    ]


def _footprint_params(spec: RobotSpec) -> dict[str, Any]:
    """The body's shape, in whichever of Nav2's two forms fits it.

    1. A round body gets ``robot_radius`` at its true (inscribed) radius.
    2. A rectangular body allowed into ``narrow`` terrain gets the polygon.
    3. Any other rectangular body keeps the circumscribed circle.
    """
    if body_is_round(spec):
        return {"robot_radius": spec.body.inscribed_radius}
    if not passes_narrow(spec):
        return {"robot_radius": spec.body.radius}
    points = ", ".join(f"[{x}, {y}]" for x, y in body_footprint(spec))
    return {"footprint": f"[{points}]"}


def inflation_radius(spec: RobotSpec) -> float:
    """How far cost bleeds out from an obstacle: 1.5 robot radii.

    Narrow-capable robots scale off their inscribed radius instead, so a doorway
    keeps a low-cost centre line.
    """
    if passes_narrow(spec):
        return 1.5 * spec.body.inscribed_radius
    return 1.5 * spec.body.radius


def _costmap_scan_source(member: FleetMember) -> dict[str, Any]:
    """The one observation source: this robot's own ``/scan``."""
    sensor = member.spec.sensor
    return {
        "topic": sensor.ros_scan_topic(member.id),
        "data_type": "LaserScan",
        "clearing": True,
        "marking": True,
        # Clear and mark out to the sensor's range. The inner bound is the body,
        # so a lidar never marks the robot itself (RobotSpec.min_usable_range).
        "obstacle_min_range": member.spec.min_usable_range,
        "obstacle_max_range": sensor.range_max,
        "raytrace_min_range": member.spec.min_usable_range,
        "raytrace_max_range": sensor.range_max + 0.5,
        "max_obstacle_height": 2.0,
        "min_obstacle_height": -0.1,
        "inf_is_valid": True,
    }


def _local_costmap(
    member: FleetMember, world: WorldSpec, local_in_map: bool = False
) -> dict[str, Any]:
    """A rolling window, in the robot's odom frame or, with ground truth, in map.

    With SLAM it is in ``<id>/odom`` so loop closures don't move local obstacles.
    In ``map`` the window is shifted half a cell (``origin_x/y``) so doorway jambs
    sit mid-cell, matching ``mrexp_planner.truth_map``'s ``cell_shift``.
    Narrow-capable robots also use ``map`` under SLAM (:func:`local_in_map_ids`).
    """
    spec = member.spec
    frame = (
        {"global_frame": "map",
         "origin_x": world.resolution / 2.0, "origin_y": world.resolution / 2.0}
        if local_in_map else {"global_frame": f"{member.id}/odom"}
    )
    return {
        "update_frequency": 5.0,
        "publish_frequency": 2.0,
        **frame,
        "robot_base_frame": f"{member.id}/base_link",
        "use_sim_time": True,
        "rolling_window": True,
        # Wide enough to hold the whole controller lookahead plus a sensor
        # footprint; 6 m square at 0.1 m is 3600 cells, which is cheap.
        "width": 6,
        "height": 6,
        "resolution": world.resolution,
        **_footprint_params(spec),
        "transform_tolerance": 0.3,
        # No static_layer here. The local costmap is the live-sensor view; the
        # merged map belongs in the global one.
        "plugins": ["obstacle_layer", "inflation_layer"],
        "obstacle_layer": {
            "plugin": "nav2_costmap_2d::ObstacleLayer",
            "enabled": True,
            "observation_sources": "scan",
            "scan": _costmap_scan_source(member),
        },
        "inflation_layer": {
            "plugin": "nav2_costmap_2d::InflationLayer",
            "cost_scaling_factor": 3.0,
            "inflation_radius": inflation_radius(spec),
        },
        "always_send_full_costmap": True,
    }


def _global_costmap(
    member: FleetMember, world: WorldSpec, map_topic: str
) -> dict[str, Any]:
    """The whole world, in ``map``, seeded by whichever map ``map_topic`` names.

    The extent comes from that map. ``track_unknown_space: False`` makes unknown
    cells free, so exploration goals are plannable; otherwise inflation around
    unknown space blocks every plan.
    """
    spec = member.spec
    # No live obstacle layer for narrow-capable robots: pose error put marks
    # inside doorways. The static map holds the walls; the local costmap still
    # stops for the other robot.
    live = not passes_narrow(spec)
    layers = ["static_layer", "obstacle_layer", "inflation_layer"] if live else [
        "static_layer", "inflation_layer"]
    obstacle = {
        "obstacle_layer": {
            "plugin": "nav2_costmap_2d::ObstacleLayer",
            "enabled": True,
            "observation_sources": "scan",
            "scan": _costmap_scan_source(member),
        },
    } if live else {}
    return {
        "update_frequency": 1.0,
        "publish_frequency": 1.0,
        "global_frame": "map",
        "robot_base_frame": f"{member.id}/base_link",
        "use_sim_time": True,
        **_footprint_params(spec),
        "resolution": world.resolution,
        "track_unknown_space": False,
        "transform_tolerance": 0.3,
        "plugins": layers,
        "static_layer": {
            "plugin": "nav2_costmap_2d::StaticLayer",
            "map_topic": map_topic,
            # slam_toolbox and the merge node both publish the map as transient
            # local; subscribing any other way means the costmap waits for the
            # next 5 s map update before it has any map at all.
            "map_subscribe_transient_local": True,
            # A robot is not an obstacle to itself. On a shared map the other robots'
            # SLAM marks it, and without this its own cell is lethal and every plan
            # fails.
            "footprint_clearing_enabled": True,
        },
        **obstacle,
        "inflation_layer": {
            "plugin": "nav2_costmap_2d::InflationLayer",
            "cost_scaling_factor": 3.0,
            "inflation_radius": inflation_radius(spec),
        },
        "always_send_full_costmap": True,
    }


def _controller_server(member: FleetMember, stamped_cmd_vel: bool) -> dict[str, Any]:
    spec = member.spec
    # Angular limit straight from the drive geometry, the same expression
    # robot_gen hands DiffDrive's <max_angular_velocity>.
    wz_max = 2.0 * spec.speed / spec.body.wheel_separation
    return {
        "use_sim_time": True,
        "controller_frequency": 20.0,
        "costmap_update_timeout": 0.3,
        "min_x_velocity_threshold": 0.001,
        "min_y_velocity_threshold": 0.5,
        "min_theta_velocity_threshold": 0.001,
        # How long the controller may fail before reporting failure. Keep it short:
        # failure is what triggers the recovery subtree.
        "failure_tolerance": 0.3,
        "odom_topic": f"/{member.id}/odom",
        # cmd_vel shape is per vendor (PLATFORMS): the A200's twist_mux wants
        # TwistStamped, the TB4 takes plain Twist.
        "enable_stamped_cmd_vel": stamped_cmd_vel,
        "progress_checker_plugins": ["progress_checker"],
        "goal_checker_plugins": ["general_goal_checker"],
        "controller_plugins": ["FollowPath"],
        "use_realtime_priority": False,
        "progress_checker": {
            "plugin": "nav2_controller::SimpleProgressChecker",
            "required_movement_radius": 0.5,
            # Generous: headless runs vary in RTF.
            "movement_time_allowance": 20.0,
        },
        "general_goal_checker": {
            "plugin": "nav2_controller::SimpleGoalChecker",
            "stateful": True,
            # Arriving within 25 cm of a subarea's entry point is arriving.
            "xy_goal_tolerance": 0.25,
            "yaw_goal_tolerance": 0.5,
        },
        "FollowPath": {
            # RotationShim turns to face the path, then hands over to RPP.
            "plugin": "nav2_rotation_shim_controller::RotationShimController",
            "primary_controller": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
            "angular_dist_threshold": 0.785,
            "forward_sampling_distance": 0.5,
            "rotate_to_heading_angular_vel": 0.6 * wz_max,
            "max_angular_accel": 3.2,
            "simulate_ahead_time": 1.0,
            "rotate_to_goal_heading": False,
            # dict by RotationShim's loader ---
            "desired_linear_vel": spec.speed,
            "lookahead_dist": 0.6,
            "min_lookahead_dist": 0.3,
            "max_lookahead_dist": 0.9,
            "lookahead_time": 1.5,
            "use_velocity_scaled_lookahead_dist": True,
            "transform_tolerance": 0.2,
            "min_approach_linear_velocity": 0.05,
            "approach_velocity_scaling_dist": 0.6,
            "use_collision_detection": True,
            "max_allowed_time_to_collision_up_to_carrot": 1.0,
            "use_regulated_linear_velocity_scaling": True,
            "use_fixed_curvature_lookahead": False,
            "regulated_linear_scaling_min_radius": 0.9,
            "regulated_linear_scaling_min_speed": 0.25,
            "use_cost_regulated_linear_velocity_scaling": False,
            "allow_reversing": False,
            "use_rotate_to_heading": True,
            "rotate_to_heading_min_angle": 0.785,
            "max_robot_pose_search_dist": 10.0,
        },
    }


def _planner_server(member: FleetMember) -> dict[str, Any]:
    return {
        "use_sim_time": True,
        "expected_planner_frequency": 10.0,
        "costmap_update_timeout": 1.0,
        "planner_plugins": ["GridBased"],
        "GridBased": {
            "plugin": "nav2_navfn_planner::NavfnPlanner",
            # Generous: a representative is a point in a region.
            "tolerance": 1.0,
            # Dijkstra (NavFn default).
            "use_astar": False,
            # The exploration requirement: a goal in unmapped space must be
            # plannable, or the planner refuses every frontier it is sent to.
            "allow_unknown": True,
        },
    }


def _bt_navigator(member: FleetMember) -> dict[str, Any]:
    return {
        "use_sim_time": True,
        "global_frame": "map",
        "robot_base_frame": f"{member.id}/base_link",
        "odom_topic": f"/{member.id}/odom",
        "bt_loop_duration": 10,
        "default_server_timeout": 20,
        "wait_for_service_timeout": 1000,
        "action_server_result_timeout": 900.0,
        # Both navigators: NavigateToPose by hand, NavigateThroughPoses for routes.
        "navigators": ["navigate_to_pose", "navigate_through_poses"],
        "navigate_to_pose": {"plugin": "nav2_bt_navigator::NavigateToPoseNavigator"},
        "navigate_through_poses": {
            "plugin": "nav2_bt_navigator::NavigateThroughPosesNavigator"
        },
        "error_code_names": ["compute_path_error_code", "follow_path_error_code"],
    }


def _behavior_server(
    member: FleetMember, stamped_cmd_vel: bool, local_in_map: bool = False
) -> dict[str, Any]:
    spec = member.spec
    wz_max = 2.0 * spec.speed / spec.body.wheel_separation
    return {
        "use_sim_time": True,
        "local_costmap_topic": "local_costmap/costmap_raw",
        "global_costmap_topic": "global_costmap/costmap_raw",
        "local_footprint_topic": "local_costmap/published_footprint",
        "global_footprint_topic": "global_costmap/published_footprint",
        "cycle_frequency": 10.0,
        # Same shape as the controller: the behaviours drive the robot too.
        "enable_stamped_cmd_vel": stamped_cmd_vel,
        # No assisted_teleop: nothing in this project teleoperates a robot
        # during a run, and it is one more lifecycle transition per robot.
        "behavior_plugins": ["spin", "backup", "drive_on_heading", "wait"],
        "spin": {"plugin": "nav2_behaviors::Spin"},
        "backup": {"plugin": "nav2_behaviors::BackUp"},
        "drive_on_heading": {"plugin": "nav2_behaviors::DriveOnHeading"},
        "wait": {"plugin": "nav2_behaviors::Wait"},
        # Must match the local costmap's frame: the behaviours check collisions
        # against it. See _local_costmap.
        "local_frame": "map" if local_in_map else f"{member.id}/odom",
        "global_frame": "map",
        "robot_base_frame": f"{member.id}/base_link",
        "transform_tolerance": 0.3,
        "simulate_ahead_time": 2.0,
        "max_rotational_vel": wz_max,
        "min_rotational_vel": 0.2 * wz_max,
        "rotational_acc_lim": 3.2,
    }


def _smoother_server(member: FleetMember) -> dict[str, Any]:
    return {
        "use_sim_time": True,
        "smoother_plugins": ["simple_smoother"],
        "simple_smoother": {
            "plugin": "nav2_smoother::SimpleSmoother",
            "tolerance": 1.0e-10,
            "max_its": 1000,
            "do_refinement": True,
        },
    }


def _velocity_smoother(member: FleetMember, stamped_cmd_vel: bool) -> dict[str, Any]:
    """Rate-limits ``cmd_vel``; ``max_velocity`` is ``s_r``."""
    spec = member.spec
    wz_max = 2.0 * spec.speed / spec.body.wheel_separation
    return {
        "use_sim_time": True,
        "smoothing_frequency": 20.0,
        "scale_velocities": False,
        "feedback": "OPEN_LOOP",
        "max_velocity": [spec.speed, 0.0, wz_max],
        "min_velocity": [-spec.speed, 0.0, -wz_max],
        "max_accel": [2.5, 0.0, 3.2],
        "max_decel": [-2.5, 0.0, -3.2],
        "odom_topic": f"/{member.id}/odom",
        "odom_duration": 0.1,
        "deadband_velocity": [0.0, 0.0, 0.0],
        "velocity_timeout": 1.0,
        # The smoother is the LAST hop before the vendor's cmd_vel when it is
        # enabled, so this is the value that actually has to match twist_mux.
        "enable_stamped_cmd_vel": stamped_cmd_vel,
    }


def _lifecycle_manager(nodes: tuple[str, ...]) -> dict[str, Any]:
    return {
        "use_sim_time": True,
        "autostart": True,
        "node_names": list(nodes),
        "bond_timeout": 0.0,
    }


def nav2_params(
    member: FleetMember,
    world: WorldSpec,
    map_topic: str | None = "/map",
    velocity_smoother: bool = True,
    slam: bool = True,
    nav2: bool = True,
    stamped_cmd_vel: bool = False,
    local_in_map: bool = False,
) -> dict[str, Any]:
    """One robot's whole Nav2 parameter tree, keyed by its namespace.

    ``map_topic`` defaults to the merged ``/map``; ``None`` uses ``/<id>/map``.
    ``stamped_cmd_vel`` is the vendor's cmd_vel shape. ``local_in_map`` puts the
    local costmap in ``map`` (see :func:`_local_costmap`).
    """
    if map_topic is None:
        map_topic = f"/{member.id}/map"
    nodes: dict[str, Any] = {
        "controller_server": {
            "ros__parameters": _controller_server(member, stamped_cmd_vel)
        },
        "local_costmap": {
            "local_costmap": {
                "ros__parameters": _local_costmap(member, world, local_in_map)
            }
        },
        "global_costmap": {
            "global_costmap": {
                "ros__parameters": _global_costmap(member, world, map_topic)
            }
        },
        "planner_server": {"ros__parameters": _planner_server(member)},
        "smoother_server": {"ros__parameters": _smoother_server(member)},
        "behavior_server": {
            "ros__parameters": _behavior_server(
                member, stamped_cmd_vel, local_in_map
            )
        },
        "bt_navigator": {"ros__parameters": _bt_navigator(member)},
    }
    if velocity_smoother:
        nodes["velocity_smoother"] = {
            "ros__parameters": _velocity_smoother(member, stamped_cmd_vel)
        }
    if not nav2:
        nodes = {}

    # The managed list must match exactly the lifecycle nodes launched.
    managed = tuple(name for name in LIFECYCLE_NODES if nav2 and name in nodes)
    if managed:
        nodes["lifecycle_manager_navigation"] = {
            "ros__parameters": _lifecycle_manager(managed)
        }
    apply_overrides(nodes, member.id, load_overrides())
    return {member.id: nodes}


#: Optional JSON of parameter overrides, applied after generation, for experiments.
#: Shape: ``{"<robot id>" | "*": {"<path>": value, ...}}``, with ``<path>``
#: slash-separated and ``ros__parameters`` implicit, e.g.
#: ``global_costmap/global_costmap/inflation_layer/cost_scaling_factor``.
OVERRIDES_ENV = "MREXP_NAV2_OVERRIDES"


def load_overrides() -> dict[str, dict[str, Any]]:
    path = os.environ.get(OVERRIDES_ENV, "")
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def apply_overrides(
    nodes: dict[str, Any], robot_id: str, overrides: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Set each override in ``nodes`` in place; returns the paths applied.
    A missing parent raises KeyError; the leaf may be new.
    """
    applied = []
    for key in ("*", robot_id):
        for path, value in (overrides.get(key) or {}).items():
            parts = path.split("/")
            cur = nodes
            for part in parts[:-1]:
                if part not in cur and "ros__parameters" in cur:
                    cur = cur["ros__parameters"]
                cur = cur[part]
            if parts[-1] not in cur and "ros__parameters" in cur:
                cur = cur["ros__parameters"]
            cur[parts[-1]] = value
            applied.append(path)
    return applied


def odom_truth_frame(member: FleetMember) -> str:
    """slam_toolbox's odometry frame under known poses: a static child of ``map``
    at the robot's spawn pose.
    """
    return f"{member.id}/odom_truth"


def slam_params(
    member: FleetMember,
    world: WorldSpec,
    publish_tf: bool = True,
    known_poses: bool = False,
) -> dict[str, Any]:
    """One robot's ``slam_toolbox`` parameters, keyed by its namespace.

    ``known_poses=True``: map with ground-truth poses (odom frame
    :func:`odom_truth_frame`), scan matching and loop closure off.
    ``publish_tf=False``: keep mapping but don't publish ``map -> odom``
    (:mod:`mrexp_sim.ground_truth_tf` owns it).
    """
    spec = member.spec
    return {
        member.id: {
            "slam_toolbox": {
                "ros__parameters": {
                    "use_sim_time": True,
                    # slam_toolbox is a lifecycle node; the launch file drives its
                    # transitions
                    # with EmitEvent (see LIFECYCLE_NODES).
                    "use_lifecycle_manager": False,
                    "solver_plugin": "solver_plugins::CeresSolver",
                    "ceres_linear_solver": "SPARSE_NORMAL_CHOLESKY",
                    "ceres_preconditioner": "SCHUR_JACOBI",
                    "ceres_trust_strategy": "LEVENBERG_MARQUARDT",
                    "ceres_dogleg_type": "TRADITIONAL_DOGLEG",
                    "ceres_loss_function": "None",
                    "odom_frame": (
                        odom_truth_frame(member) if known_poses else f"{member.id}/odom"
                    ),
                    "base_frame": f"{member.id}/base_link",
                    # Each robot gets its own map frame; the launch publishes the
                    # static
                    # `map -> <id>/map` from its spawn pose, and map_merge warps each
                    # grid
                    # through it. A shared `map` would stack every robot's map at the
                    # origin.
                    "map_frame": f"{member.id}/map",
                    "scan_topic": spec.sensor.ros_scan_topic(member.id),
                    "mode": "mapping",
                    "use_map_saver": True,
                    "debug_logging": False,
                    "throttle_scans": 1,
                    "transform_publish_period": 0.02 if publish_tf else 0.0,
                    # Visible updates without dominating the CPU.
                    "map_update_interval": 2.0,
                    # Same resolution as the mrexp_core grid.
                    "resolution": world.resolution,
                    "min_laser_range": spec.sensor.range_min,
                    "max_laser_range": spec.sensor.range_max,
                    "minimum_time_interval": 0.2,
                    "transform_timeout": 0.3,
                    "tf_buffer_duration": 30.0,
                    "stack_size_to_use": 40000000,
                    # Off: it spawns an interactive marker server per robot,
                    # which is three of them publishing into RViz for a feature
                    # no experiment uses.
                    "enable_interactive_mode": False,
                    "use_scan_matching": not known_poses,
                    "use_scan_barycenter": True,
                    # A node every 25 cm, so slow robots in doorways still add to the
                    # map.
                    "minimum_travel_distance": 0.25,
                    "minimum_travel_heading": 0.25,
                    "scan_buffer_size": 10,
                    "scan_buffer_maximum_scan_distance": spec.sensor.range_max,
                    "link_match_minimum_response_fine": 0.1,
                    "link_scan_maximum_distance": 1.5,
                    "loop_search_maximum_distance": 3.0,
                    "do_loop_closing": not known_poses,
                    "loop_match_minimum_chain_size": 10,
                    "loop_match_maximum_variance_coarse": 3.0,
                    "loop_match_minimum_response_coarse": 0.35,
                    "loop_match_minimum_response_fine": 0.45,
                    "correlation_search_space_dimension": 0.5,
                    "correlation_search_space_resolution": 0.01,
                    "correlation_search_space_smear_deviation": 0.1,
                    "loop_search_space_dimension": 8.0,
                    "loop_search_space_resolution": 0.05,
                    "loop_search_space_smear_deviation": 0.03,
                    "distance_variance_penalty": 0.5,
                    "angle_variance_penalty": 1.0,
                    "fine_search_angle_offset": 0.00349,
                    "coarse_search_angle_offset": 0.349,
                    "coarse_angle_resolution": 0.0349,
                    "minimum_angle_penalty": 0.9,
                    "minimum_distance_penalty": 0.5,
                    "use_response_expansion": True,
                    "min_pass_through": 2,
                    "occupancy_threshold": 0.1,
                }
            }
        }
    }


_HEADER = (
    "# GENERATED by mrexp_sim.nav2_params from configs/fleet/ and configs/worlds/.\n"
    "# Do not edit: the frames, speeds and footprints are derived from the YAML\n"
    "# (docs/PLAN.md §1.3, §S1). Edit configs/ instead.\n"
)


#: ``MREXP_NARROW_LOCAL_FRAME=odom`` puts narrow-capable robots' local costmap
#: back in odom under SLAM.
NARROW_LOCAL_FRAME_ENV = "MREXP_NARROW_LOCAL_FRAME"


def local_in_map_ids(
    fleet: Fleet, ground_truth: bool, env: Mapping[str, str] | None = None
) -> set[str]:
    """Which robots get their local costmap in ``map`` (half-cell shifted).

    With ground truth, all of them. With SLAM, only robots that pass ``narrow``
    terrain; the rest stay in odom, which protects against SLAM pose jumps.
    """
    if ground_truth:
        return {m.id for m in fleet}
    env = os.environ if env is None else env
    if env.get(NARROW_LOCAL_FRAME_ENV, "map") == "odom":
        return set()
    return {m.id for m in fleet if passes_narrow(m.spec)}


def generate(
    fleet: Fleet,
    world: WorldSpec,
    map_topic: str | None = "/map",
    publish_slam_tf: bool = True,
    velocity_smoother: bool = True,
    slam: bool = True,
    nav2: bool = True,
    stamped_cmd_vel: Mapping[str, bool] | None = None,
    slam_known_poses: bool = False,
    local_in_map: bool | Collection[str] = False,
) -> dict[str, str]:
    """``{"nav2_<id>": yaml, "slam_<id>": yaml, ...}`` for the whole fleet.

    ``stamped_cmd_vel`` maps robot id -> cmd_vel shape (default ``False``).
    ``local_in_map`` is a bool or the ids that get it.
    """
    stamped = dict(stamped_cmd_vel or {})
    out: dict[str, str] = {}
    for member in fleet:
        in_map = (
            local_in_map if isinstance(local_in_map, bool)
            else member.id in local_in_map
        )
        out[f"nav2_{member.id}"] = yaml.safe_dump(
            nav2_params(
                member, world, map_topic, velocity_smoother, slam, nav2,
                stamped_cmd_vel=stamped.get(member.id, False),
                local_in_map=in_map,
            ),
            sort_keys=False,
            default_flow_style=False,
        )
        out[f"slam_{member.id}"] = yaml.safe_dump(
            slam_params(member, world, publish_slam_tf, slam_known_poses),
            sort_keys=False,
            default_flow_style=False,
        )
    return out


def write(
    fleet: Fleet,
    world: WorldSpec,
    out_dir: Path,
    map_topic: str | None = "/map",
    publish_slam_tf: bool = True,
    velocity_smoother: bool = True,
    slam: bool = True,
    nav2: bool = True,
    stamped_cmd_vel: Mapping[str, bool] | None = None,
    slam_known_poses: bool = False,
    local_in_map: bool | Collection[str] = False,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, text in generate(
        fleet, world, map_topic, publish_slam_tf, velocity_smoother, slam, nav2,
        stamped_cmd_vel=stamped_cmd_vel, slam_known_poses=slam_known_poses,
        local_in_map=local_in_map,
    ).items():
        path = out_dir / f"{name}.yaml"
        path.write_text(_HEADER + text, encoding="utf-8")
        paths[name] = path
    return paths


def default_out_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "config"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fleet", nargs="?", default="hetero")
    parser.add_argument("-w", "--world", default="world_a")
    parser.add_argument("-o", "--out-dir", type=Path, default=None)
    parser.add_argument(
        "--map-topic",
        default="/map",
        help="what the global costmaps' static layer subscribes to "
        "(/map = the merged map; 'own' = each robot's own /<id>/map, "
        "the no-sharing baseline)",
    )
    parser.add_argument(
        "--no-slam-tf",
        action="store_true",
        help="slam_toolbox maps but does not publish map->odom (§2 ground-truth mode)",
    )
    args = parser.parse_args(argv)
    paths = write(
        Fleet.load(args.fleet),
        WorldSpec.load(args.world),
        args.out_dir or default_out_dir(),
        None if args.map_topic == "own" else args.map_topic,
        publish_slam_tf=not args.no_slam_tf,
    )
    for name, path in sorted(paths.items()):
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
