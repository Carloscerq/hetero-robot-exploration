"""Place a model in a running Gazebo through its ``set_pose`` service.

Does not reset the world (that would rewind ``/clock``) and does not zero
velocity: callers should let the robot settle and verify the pose.
"""

from __future__ import annotations

import math
import re
import subprocess

#: Metres above the floor to place the model origin, so wheels never start
#: inside the ground plane.
DEFAULT_DROP = 0.02

#: Service-call timeout in milliseconds. A busy Gazebo can be slow to answer,
#: but a reset that has not landed in three seconds has not landed.
TIMEOUT_MS = 3000

_WORLD_SET_POSE = re.compile(r"^/world/([^/]+)/set_pose$")


#: The Gazebo model name for a robot, as a format string over its ROS
#: namespace, keyed by ``RobotSpec.platform``.
#:
#: The namespace is not the model name: vendors spawn ``<ns>/<something>``,
#: and addressing the outer ``<ns>`` succeeds without moving the robot.
#: Must match ``bringup.launch.py``'s ``PLATFORMS[...].model_name``.
GZ_MODEL_NAME: dict[str, str] = {
    # `-name <namespace>/robot` in clearpath_gz's robot_spawn.launch.py.
    "clearpath_husky_a200": "{ns}/robot",
    # `GetNamespacedName(namespace, 'turtlebot4')` in turtlebot4_gz.
    "turtlebot4": "{ns}/turtlebot4",
}


def model_name(platform: str, robot_id: str) -> str:
    """The Gazebo model name to address ``robot_id`` by. ``KeyError`` for an
    unknown platform.
    """
    try:
        return GZ_MODEL_NAME[platform].format(ns=robot_id)
    except KeyError:
        raise KeyError(
            f"no Gazebo model name recorded for platform {platform!r}; add it "
            "to mrexp_sim.gz_pose.GZ_MODEL_NAME from "
            "bringup.launch.py PLATFORMS[...].model_name. Addressing a robot "
            "by its ROS namespace places the outer wrapper model, which "
            "answers 'true' and moves nothing."
        ) from None


def find_world(timeout: float = 5.0) -> str:
    """The name of the single running Gazebo world, read from the service list.
    Raises ``LookupError`` for zero or several worlds.
    """
    try:
        out = subprocess.run(
            ["gz", "service", "--list"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LookupError(f"could not list Gazebo services: {exc}") from exc
    worlds = []
    for line in out.stdout.splitlines():
        found = _WORLD_SET_POSE.match(line.strip())
        if found and found.group(1) not in worlds:
            worlds.append(found.group(1))
    if not worlds:
        raise LookupError(
            "no /world/<name>/set_pose service is advertised: either no "
            "simulator is running or this Gazebo has no pose service"
        )
    if len(worlds) > 1:
        raise LookupError(
            "more than one Gazebo world is running ("
            + ", ".join(worlds)
            + "); name the one to reset in with --world"
        )
    return worlds[0]


def set_pose(
    world: str,
    name: str,
    x: float,
    y: float,
    yaw: float,
    z: float = DEFAULT_DROP,
    timeout_ms: int = TIMEOUT_MS,
) -> tuple[bool, str]:
    """Teleport model ``name`` in ``world``. Returns ``(ok, detail)``; ``detail``
    holds the service's error.
    """
    req = (
        f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}, '
        f"orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}"
    )
    try:
        out = subprocess.run(
            [
                "gz", "service", "-s", f"/world/{world}/set_pose",
                "--reqtype", "gz.msgs.Pose",
                "--reptype", "gz.msgs.Boolean",
                "--timeout", str(timeout_ms),
                "--req", req,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_ms / 1000.0 + 5.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if "true" in out.stdout.lower():
        return True, ""
    detail = (out.stderr or out.stdout).strip().splitlines()
    return False, detail[-1] if detail else "the service did not answer true"
