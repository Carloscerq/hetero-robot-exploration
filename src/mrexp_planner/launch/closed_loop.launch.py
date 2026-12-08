"""The closed loop: ``mrexp_sim``'s bringup plus the planner nodes.

```
ros2 launch mrexp_planner closed_loop.launch.py
ros2 launch mrexp_planner closed_loop.launch.py world:=world_c gui:=false
ros2 launch mrexp_planner closed_loop.launch.py seed:=11 deadline_s:=0.5
ros2 launch mrexp_planner closed_loop.launch.py --show-args
```

``world`` and ``fleet`` are declared once and passed to bringup and every node.

Bringup overrides:

``ground_truth:=true``
    Ground-truth poses for the planner and the energy node.
``slam:=true`` and ``map_merge:=true``
    The merged map is always published, even at ``map_source:=truth``.
``nav_map:=truth``
    The costmaps read ``/map_truth`` (see :mod:`mrexp_planner.truth_map`);
    ``nav_map:=slam`` uses the merged ``/map``.
``rtf:=1.0``
    Unthrottled Gazebo breaks latency numbers and SLAM.

Nothing is solved until ``planner_node``'s readiness gate passes; the timers
only order startup.
"""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

#: Must match ``mrexp_sim/launch/bringup.launch.py``. Imported by value rather
#: than by import because that file is a launch file, not a module.
STACK_DELAY = 6.0

#: Seconds after the autonomy stack is scheduled before the planner starts. It
#: only decides when the readiness gate begins reporting, never when the solve
#: happens, so it is generous rather than tuned.
PLANNER_DELAY = 20.0


def _setup(context, *_args, **_kwargs):
    from mrexp_core.fleet import Fleet

    def arg(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    world = arg("world")
    fleet_name = arg("fleet")
    nav_map = arg("nav_map")
    log_level = arg("log_level")
    stagger = float(arg("spawn_stagger"))

    fleet = Fleet.load(fleet_name)
    if not fleet.simulated:
        raise RuntimeError(
            f"fleet {fleet_name!r} is marked simulated: false in "
            "configs/fleet/compositions -- it cannot be brought up in Gazebo. "
            f"Simulated fleets: {', '.join(Fleet.simulated_names())}"
        )

    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [FindPackageShare("mrexp_sim"), "/launch/bringup.launch.py"]
        ),
        launch_arguments={
            "world": world,
            "fleet": fleet_name,
            # Forced, for the reasons in the module docstring.
            "ground_truth": arg("ground_truth"),
            "slam_known_poses": arg("slam_known_poses"),
            "slam": arg("slam"),
            "map_merge": arg("map_merge"),
            "carve_map": arg("carve_swept"),
            # The costmaps' static layer: /map_truth or /map (the merge).
            "map_topic": "/map_truth" if nav_map == "truth" else "/map",
            "rtf": arg("rtf"),
            # Passed straight through.
            "gui": arg("gui"),
            "rviz": arg("rviz"),
            "battery": arg("battery"),
            "energy_meter": arg("energy_meter"),
            "spawn_stagger": arg("spawn_stagger"),
            "log_level": log_level,
        }.items(),
    )

    # When the per-robot autonomy stacks are scheduled by bringup.
    fleet_at = stagger * max(len(fleet.members) - 1, 0) + STACK_DELAY
    ros_args = ["--ros-args", "--log-level", log_level]

    per_robot: list[Node] = []
    for member in fleet:
        common = dict(
            package="mrexp_planner",
            namespace=member.id,
            output="screen",
            arguments=ros_args,
        )
        per_robot.append(
            Node(
                executable="energy_node",
                name="energy_node",
                parameters=[
                    {
                        "robot_id": member.id,
                        "fleet": fleet_name,
                        "pose_source": arg("pose_source"),
                        "battery_wh": arg("battery_wh"),
                        "charge_time_s": float(arg("charge_time_s")),
                        "use_sim_time": True,
                    }
                ],
                **common,
            )
        )
        per_robot.append(
            Node(
                executable="route_executor",
                name="route_executor",
                parameters=[
                    {
                        "robot_id": member.id,
                        "fleet": fleet_name,
                        "world": world,
                        "charge_time_s": float(arg("charge_time_s")),
                        "charge_policy": arg("charge_policy"),
                        "battery_wh": arg("battery_wh"),
                        "dock_at_spawn": arg("dock_at_spawn").lower() in ("true", "1"),
                        "leg_retries": int(arg("leg_retries")),
                        "stall_window_s": float(arg("stall_window_s")),
                        "stall_radius_m": float(arg("stall_radius_m")),
                        "skip_blocked_legs": arg("skip_blocked_legs").lower()
                        in ("true", "1"),
                        "use_sim_time": True,
                    }
                ],
                **common,
            )
        )

    planner = Node(
        package="mrexp_planner",
        executable="planner_node",
        name="planner_node",
        output="screen",
        arguments=ros_args,
        parameters=[
            {
                "world": world,
                "fleet": fleet_name,
                "map_source": arg("map_source"),
                "block_m": float(arg("block_m")),
                "solver": arg("solver"),
                "deadline_s": float(arg("deadline_s")),
                "seed": int(arg("seed")),
                "budget_factor": float(arg("budget_factor")),
                "battery_wh": arg("battery_wh"),
                "alpha": float(arg("alpha")),
                "replan_on_reserve": arg("replan_on_reserve").lower()
                in ("true", "1"),
                # false turns on the event-triggered loop.
                "solve_once": arg("solve_once").lower() in ("true", "1"),
                "cycle_deadline_s": float(arg("cycle_deadline_s")),
                "replan_period_s": float(arg("replan_period_s")),
                "t_commit_s": float(arg("t_commit_s")),
                # Empty keeps the planner's DEFAULT_TRIGGERS; otherwise a
                # comma list, e.g. the pre-5.5 set without subarea_done.
                **(
                    {"replan_triggers": [t.strip() for t in arg("replan_triggers").split(",") if t.strip()]}
                    if arg("replan_triggers").strip()
                    else {}
                ),
                "stickiness": float(arg("stickiness")),
                "hysteresis": float(arg("hysteresis")),
                "max_blocked_attempts": int(arg("max_blocked_attempts")),
                # 5.6: the partition's knobs, which matter once H is rebuilt
                # from the SLAM grid every cycle.
                "min_unknown_cells": int(arg("min_unknown_cells")),
                # auto: on at map_source=slam, where unknown cells nobody can
                # see (wall interiors, beyond the outer walls) would otherwise
                # be work forever (5.6); off on the truth grid, which has none.
                "require_frontier": (
                    arg("map_source") == "slam"
                    if arg("require_frontier").lower() == "auto"
                    else arg("require_frontier").lower() in ("true", "1")
                ),
                "slam_clearance_slack_cells": int(arg("slam_clearance_slack_cells")),
                "carve_swept": arg("carve_swept").lower() in ("true", "1"),
                "debug_dump_dir": arg("debug_dump_dir"),
                "use_sim_time": True,
            }
        ],
    )

    actions: list = [bringup]
    if nav_map == "truth":
        # Started with bringup; latched, so late subscribers still get it.
        actions.append(
            Node(
                package="mrexp_planner",
                executable="truth_map",
                name="truth_map",
                output="screen",
                arguments=ros_args,
                parameters=[
                    {
                        "world": world,
                        "topic": "/map_truth",
                        "frame_id": "map",
                        "publish_period": 5.0,
                        # Half a cell: centres the doorway for NavFn.
                        "cell_shift": 0.05,
                        "use_sim_time": True,
                    }
                ],
            )
        )
    actions.append(TimerAction(period=fleet_at, actions=per_robot))
    actions.append(TimerAction(period=fleet_at + PLANNER_DELAY, actions=[planner]))
    return actions


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("world", default_value="world_a",
                              description="a configs/worlds/ name, for BOTH "
                                          "Gazebo and the planner"),
        DeclareLaunchArgument("fleet", default_value="hetero",
                              description="a simulated composition; hetero is "
                                          "the §1.3 headline fleet"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("log_level", default_value="info"),
        DeclareLaunchArgument("spawn_stagger", default_value="8.0"),
        DeclareLaunchArgument("energy_meter", default_value="true",
                              description="mrexp_gz EnergyMeter: the measured side of §S6"),
        DeclareLaunchArgument("battery", default_value="false",
                              description="bridge the vendor battery state; S6's "
                                          "calibration input, not S4's model"),

        DeclareLaunchArgument("ground_truth", default_value="true",
                              description="§2 ground-truth-pose mode. On for "
                                          "S4: it is what energy integrates and "
                                          "what removes SLAM drift from the "
                                          "first closed loop"),
        DeclareLaunchArgument("slam", default_value="true",
                              description="SLAM runs for NAV2's costmaps, not "
                                          "for the planner. Off would leave the "
                                          "global costmap with no static layer"),
        DeclareLaunchArgument("map_merge", default_value="true",
                              description="publish the merged grid on /map. At "
                                          "S4 the planner only reads it, for "
                                          "the coverage_slam column; S5 plans "
                                          "on it"),
        DeclareLaunchArgument("nav_map", default_value="truth",
                              choices=["truth", "slam"],
                              description="what the global costmaps' static "
                                          "layer reads. truth: the world's own "
                                          "grid on /map_truth (S4's \"known "
                                          "map\"). slam: the merged /map, which "
                                          "is only as big as the explored area "
                                          "-- S5's configuration"),
        DeclareLaunchArgument("rtf", default_value="1.0",
                              description="keep at 1.0: unthrottled, SLAM drops "
                                          "every scan as older than its TF and "
                                          "builds no map, and no wall-clock "
                                          "latency number means anything"),

        DeclareLaunchArgument("map_source", default_value="truth",
                              choices=["truth", "slam"],
                              description="truth: real walls, unknown interior "
                                          "(S4). slam: the merged grid (S5)"),
        DeclareLaunchArgument("block_m", default_value="4.0",
                              description="subarea edge. 4.0 gives ~25 subareas "
                                          "on a 20 m world and a ~2.4 s cold "
                                          "distance build per robot; 2.0 costs "
                                          "~9 s each and is the floor"),
        DeclareLaunchArgument("solver", default_value="alns",
                              choices=["alns", "greedy"]),
        DeclareLaunchArgument("deadline_s", default_value="0.25",
                              description="§3.2's anytime allocation"),
        DeclareLaunchArgument("seed", default_value="7"),
        DeclareLaunchArgument("budget_factor", default_value="1.3",
                              description="E_r as a multiple of the greedy "
                                          "baseline's mission energy (§1.2). "
                                          "S7 tightens this to 0.5-0.7"),
        DeclareLaunchArgument("alpha", default_value="0.5",
                              description="the §1.1 makespan/energy weight"),
        DeclareLaunchArgument("replan_on_reserve", default_value="false",
                              description="false keeps an S4 run the single "
                                          "solve §S4 specifies; true is S5's "
                                          "first experiment"),
        DeclareLaunchArgument("solve_once", default_value="true",
                              description="true: S4's single solve. false: "
                                          "S5's event-triggered replanning "
                                          "(§3.1), rate-limited to 2 Hz"),
        DeclareLaunchArgument("cycle_deadline_s", default_value="0.5",
                              description="§3.1's deadline for a whole replan, "
                                          "wall clock; a miss keeps the plan "
                                          "in force (§3.3)"),
        DeclareLaunchArgument("replan_period_s", default_value="60.0",
                              description="fallback replan when no event "
                                          "arrived for this long; 0 disables"),
        DeclareLaunchArgument("t_commit_s", default_value="30.0",
                              description="§3.5 commit horizon: a robot keeps "
                                          "its current target this long after "
                                          "starting the leg; 0 disables"),
        DeclareLaunchArgument("replan_triggers", default_value="",
                              description="comma list of replan triggers; "
                                          "empty = planner default (§3.1)"),
        DeclareLaunchArgument("stickiness", default_value="0.1",
                              description="§3.5 λ: search-cost price of "
                                          "reassigning the plan in force; 0 "
                                          "disables"),
        DeclareLaunchArgument("max_blocked_attempts", default_value="3",
                              description="a subarea whose leg is blocked this "
                                          "many times is abandoned (never "
                                          "counted as explored); 0 = no cap"),
        DeclareLaunchArgument("hysteresis", default_value="0.02",
                              description="§3.5 δ: relative improvement a new "
                                          "plan needs to replace the carried "
                                          "one; 0 disables"),

        DeclareLaunchArgument("charge_policy", default_value="on_reserve",
                              choices=["on_reserve", "always", "never"],
                              description="on_reserve charges only after a "
                                          "reserve hit, so a nominal dock does "
                                          "not add t_charge to every makespan"),
        DeclareLaunchArgument("dock_at_spawn", default_value="false",
                              description="S7: each robot docks and charges at its own "
                              "spawn pose instead of the shared base (route_executor)."),
        DeclareLaunchArgument("battery_wh", default_value="",
                              description="S7: per-robot battery capacity override, "
                              "e.g. husky=2.6,turtlebot=0.21 (Wh). Empty: fleet YAML. "
                              "Applied in energy_node, route_executor and planner_node "
                              "alike; pair with budget_factor:=0 so the planner budgets "
                              "from the remaining charge."),
        DeclareLaunchArgument("charge_time_s", default_value="30.0",
                              description="t_charge, simulated seconds; a "
                                          "ceiling, since a full battery exits "
                                          "charging early"),
        DeclareLaunchArgument("slam_known_poses", default_value="true",
                              description="with ground_truth: slam_toolbox maps "
                                          "from the true pose (see bringup)"),
        DeclareLaunchArgument("min_unknown_cells", default_value="1",
                              description="a block becomes a subarea only with "
                                          "at least this many unknown cells"),
        DeclareLaunchArgument("require_frontier", default_value="auto",
                              choices=["auto", "true", "false"],
                              description="keep only blocks holding a frontier "
                                          "cell (unknown, 8-adjacent to free); "
                                          "auto = on at map_source:=slam"),
        DeclareLaunchArgument("slam_clearance_slack_cells", default_value="2",
                              description="map_source=slam: cells of robot "
                                          "inflation forgiven for wall faces "
                                          "the SLAM grid thickens"),
        DeclareLaunchArgument("carve_swept", default_value="true",
                              description="map_source=slam: cells a robot's "
                                          "body has occupied are free for the "
                                          "planner, and map_merge publishes "
                                          "them free on /map (Nav2)"),
        DeclareLaunchArgument("debug_dump_dir", default_value="",
                              description="non-empty: the planner saves each "
                                          "solve's grid and a_rh there (.npz)"),
        DeclareLaunchArgument("leg_retries", default_value="1"),
        DeclareLaunchArgument("stall_window_s", default_value="90.0",
                              description="executor no-progress watchdog on "
                                          "subarea legs (s, simulated); a leg "
                                          "that moves < stall_radius_m in this "
                                          "long fails like a Nav2 abort. "
                                          "0 disables"),
        DeclareLaunchArgument("stall_radius_m", default_value="0.5"),
        DeclareLaunchArgument("skip_blocked_legs", default_value="false",
                              description="false stops on a blocked leg (S4, "
                                          "where a block is a bug to look at); "
                                          "true carries on (S5, where a replan "
                                          "fixes it)"),
        DeclareLaunchArgument("pose_source", default_value="ground_truth",
                              choices=["ground_truth", "odom"],
                              description="what energy_node integrates. odom is "
                                          "an EKF estimate, so it measures the "
                                          "filter: S6's comparison only"),
    ]
    return LaunchDescription([*args, OpaqueFunction(function=_setup)])
