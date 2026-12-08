# Multi-robot exploration

ROS 2 Jazzy + Gazebo Harmonic, with the vendor Husky A200 and TurtleBot 4
stacks, packaged as a Docker dev container.

## Host prerequisites

- Linux with Docker and the Docker Compose plugin
- An NVIDIA GPU with `nvidia-container-toolkit` registered with Docker.
  ```bash
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  ```
- An X server (XWayland works) with `xauth` and `xhost` installed, for the
  Gazebo and RViz windows
- VS Code with the **Dev Containers** extension (`ms-vscode-remote.remote-containers`)

`docker-compose.yml` passes the host's `video` (44) and `render` (990) group
IDs to the image. If yours are different (`getent group video render`), edit
them there before the first build.

## Open the container

Before the container starts, VS Code runs `tools/devcontainer-init.sh` on the
host. It writes `.env` and `.devcontainer/.docker.xauth` so the GUI can reach
your display. The first build of the image takes a while.

Once you're inside, check that rendering uses the GPU and not `llvmpipe`:

```bash
check-render
```

## Build

```bash
colcon build --symlink-install
source install/setup.bash
```

## Run


```bash
ros2 launch mrexp_sim bringup.launch.py world:=world_a fleet:=hetero
```

Closed loop (simulation + planner):

```bash
ros2 launch mrexp_planner closed_loop.launch.py
ros2 launch mrexp_planner closed_loop.launch.py world:=world_c gui:=false
ros2 launch mrexp_planner closed_loop.launch.py --show-args   # all arguments
```

- Worlds: `world_a`, `world_b`, `world_c` (`configs/worlds/`)
- Fleets that run in simulation: `hetero`, `solo_husky`
  (`configs/fleet/compositions/`)
- `gui:=false` runs Gazebo headless; `rviz:=true/false` toggles RViz

## Troubleshooting

- **The Gazebo or RViz window doesn't open:** run
  **Dev Containers: Rebuild Container**. That reruns the init script, which
  refreshes the X cookie (the cookie changes every time you log in).
- **Gazebo is very slow / `check-render` reports `llvmpipe`:** the NVIDIA
  runtime isn't registered with Docker, or the group IDs above don't match.
