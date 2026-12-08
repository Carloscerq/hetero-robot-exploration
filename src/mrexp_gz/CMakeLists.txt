cmake_minimum_required(VERSION 3.16)
project(mrexp_gz CXX)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(gz_sim_vendor REQUIRED)
find_package(gz-sim REQUIRED)
find_package(gz_plugin_vendor REQUIRED)
find_package(gz-plugin REQUIRED COMPONENTS register)

# Library name = the <plugin filename=...> world_gen writes: mrexp-energy-meter-system
add_library(mrexp-energy-meter-system SHARED src/EnergyMeter.cc)
target_link_libraries(mrexp-energy-meter-system gz-sim::gz-sim gz-plugin::register)
install(TARGETS mrexp-energy-meter-system DESTINATION lib/${PROJECT_NAME})

# GZ_SIM_SYSTEM_PLUGIN_PATH, so Gazebo finds the system once install/ is sourced.
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/${PROJECT_NAME}.dsv.in")
ament_package()
