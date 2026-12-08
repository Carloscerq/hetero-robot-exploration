cmake_minimum_required(VERSION 3.8)
project(mrexp_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Subarea.msg"
  "msg/SubareaArray.msg"
  "msg/RobotState.msg"
  "msg/RoutePlan.msg"
  "msg/PlanStats.msg"
  "msg/EnergyState.msg"
  "msg/Event.msg"
  "srv/ForceDrain.srv"
  "action/SolvePlan.action"
  DEPENDENCIES
    std_msgs
    builtin_interfaces
    geometry_msgs
    nav_msgs
    diagnostic_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
