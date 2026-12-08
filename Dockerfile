ARG UV_VERSION=0.13.7
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM ubuntu:noble

ARG ROS_DISTRO=jazzy
ARG GZ_VERSION=harmonic

ENV ROS_DISTRO=${ROS_DISTRO} \
  GZ_VERSION=${GZ_VERSION} \
  DEBIAN_FRONTEND=noninteractive \
  LANG=en_US.UTF-8 \
  LC_ALL=en_US.UTF-8 \
  PYTHONUNBUFFERED=1 \
  RCUTILS_COLORIZED_OUTPUT=1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  gnupg \
  locales \
  lsb-release \
  software-properties-common \
  sudo \
  && locale-gen en_US en_US.UTF-8 \
  && update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 \
  && add-apt-repository -y universe \
  && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  > /etc/apt/sources.list.d/ros2.list \
  && curl -fsSL https://packages.osrfoundation.org/gazebo.gpg \
  -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  > /etc/apt/sources.list.d/gazebo-stable.list

RUN apt-get update && apt-get install -y --no-install-recommends \
  ros-${ROS_DISTRO}-desktop \
  ros-${ROS_DISTRO}-navigation2 \
  ros-${ROS_DISTRO}-nav2-bringup \
  ros-${ROS_DISTRO}-nav2-simple-commander \
  ros-${ROS_DISTRO}-slam-toolbox \
  ros-${ROS_DISTRO}-pointcloud-to-laserscan \
  ros-${ROS_DISTRO}-robot-localization \
  ros-${ROS_DISTRO}-xacro \
  ros-${ROS_DISTRO}-robot-state-publisher \
  ros-${ROS_DISTRO}-joint-state-publisher \
  ros-${ROS_DISTRO}-joint-state-publisher-gui \
  ros-${ROS_DISTRO}-teleop-twist-keyboard \
  ros-${ROS_DISTRO}-teleop-twist-joy \
  ros-${ROS_DISTRO}-tf2-tools \
  ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
  ros-${ROS_DISTRO}-rosbag2 \
  ros-${ROS_DISTRO}-rosbag2-storage-mcap \
  ros-${ROS_DISTRO}-launch-testing \
  ros-${ROS_DISTRO}-launch-testing-ros \
  ros-${ROS_DISTRO}-launch-pytest \
  ros-dev-tools \
  && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
  gz-${GZ_VERSION} \
  ros-${ROS_DISTRO}-ros-gz \
  ros-${ROS_DISTRO}-ros-gz-bridge \
  ros-${ROS_DISTRO}-ros-gz-sim \
  ros-${ROS_DISTRO}-ros-gz-image \
  ros-${ROS_DISTRO}-ros-gz-interfaces \
  libgl1-mesa-dri \
  libglx-mesa0 \
  libegl1 \
  libegl-mesa0 \
  libgles2 \
  libglvnd0 \
  mesa-utils \
  xvfb \
  && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
  ros-${ROS_DISTRO}-clearpath-simulator \
  ros-${ROS_DISTRO}-clearpath-desktop \
  ros-${ROS_DISTRO}-clearpath-nav2-demos \
  ros-${ROS_DISTRO}-clearpath-sensors-description \
  ros-${ROS_DISTRO}-turtlebot4-simulator \
  ros-${ROS_DISTRO}-turtlebot4-desktop \
  ros-${ROS_DISTRO}-turtlebot4-navigation \
  && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
  python3 \
  python3-dev \
  python3-pip \
  python3-venv \
  python3-colcon-common-extensions \
  python3-rosdep \
  python3-vcstool \
  && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
COPY requirements/ /opt/mrexp/requirements/
RUN uv pip install --system --break-system-packages --no-deps --no-cache \
  --require-hashes -r /opt/mrexp/requirements/mrexp.txt \
  && uv --version

RUN source /opt/ros/${ROS_DISTRO}/setup.bash \
  && python3 -c "import numpy, scipy, pandas, matplotlib, networkx, yaml; print('stack: numpy', numpy.__version__, '/ scipy', scipy.__version__)" \
  && python3 -c "import rclpy, numpy; from nav_msgs.msg import OccupancyGrid; from sensor_msgs.msg import LaserScan, BatteryState; from geometry_msgs.msg import PoseStamped; import tf2_ros; print('rclpy + msgs OK against numpy', numpy.__version__)" \
  && python3 -c "from ortools.constraint_solver import pywrapcp; print('ortools OK', pywrapcp.RoutingIndexManager(4, 1, 0).GetNumberOfNodes(), 'nodes')" \
  && python3 -c "import pulp, highspy; highspy.Highs(); print('pulp', pulp.__version__, '+ highspy OK, solvers:', pulp.listSolvers(onlyAvailable=True))"

RUN rosdep init 2>/dev/null || true; rosdep update --rosdistro ${ROS_DISTRO}

# Non-root user, uid/gid 1000 to match the host user so files written into a
# bind-mounted workspace are not owned by root. ubuntu:noble already ships a
# user at uid 1000 ("ubuntu"), so rename it rather than fighting it.
ARG USERNAME=ros
ARG USER_UID=1000
ARG USER_GID=1000
ARG VIDEO_GID=44
ARG RENDER_GID=990
RUN if id -u ${USER_UID} >/dev/null 2>&1; then \
  existing_user="$(id -nu ${USER_UID})"; \
  existing_group="$(id -gn ${USER_UID})"; \
  if [ "${existing_user}" != "${USERNAME}" ]; then \
  usermod -l ${USERNAME} -d /home/${USERNAME} -m "${existing_user}"; \
  groupmod -n ${USERNAME} "${existing_group}" || true; \
  fi; \
  else \
  groupadd -g ${USER_GID} ${USERNAME}; \
  useradd -u ${USER_UID} -g ${USER_GID} -m -s /bin/bash ${USERNAME}; \
  fi \
  && chsh -s /bin/bash ${USERNAME} \
  && for spec in "video:${VIDEO_GID}" "render:${RENDER_GID}"; do \
  name="${spec%%:*}"; gid="${spec##*:}"; \
  if getent group "${gid}" >/dev/null; then \
  name="$(getent group "${gid}" | cut -d: -f1)"; \
  elif getent group "${name}" >/dev/null; then \
  groupmod -g "${gid}" "${name}"; \
  else \
  groupadd -g "${gid}" "${name}"; \
  fi; \
  usermod -aG "${name}" ${USERNAME}; \
  done \
  && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
  && chmod 0440 /etc/sudoers.d/${USERNAME} \
  && mkdir -p /workspace && chown ${USER_UID}:${USER_GID} /workspace

COPY --chmod=0755 tools/check-render.sh   /usr/local/bin/check-render
COPY --chmod=0755 tools/ros-entrypoint.sh /ros_entrypoint.sh

USER ${USERNAME}
WORKDIR /workspace

RUN echo 'source /opt/ros/'"${ROS_DISTRO}"'/setup.bash' >> ~/.bashrc \
  && echo '[ -f /workspace/install/setup.bash ] && source /workspace/install/setup.bash' >> ~/.bashrc

# Our own worlds stay generated into the workspace; the vendor packages add
# their own model paths through their ament environment hooks, so nothing about
# the Husky/TurtleBot/sensor meshes belongs in this variable.
ENV GZ_SIM_RESOURCE_PATH=/workspace/src/mrexp_sim/worlds:/workspace/src/mrexp_sim/models:/workspace/install/mrexp_sim/share/mrexp_sim/worlds:/workspace/install/mrexp_sim/share/mrexp_sim/models \
  ROS_LOCALHOST_ONLY=0 \
  QT_X11_NO_MITSHM=1 \
  QT_QPA_PLATFORM=xcb

ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]
