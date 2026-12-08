"""mrexp_sim: Gazebo Harmonic + ROS 2 Jazzy, with the vendor robot stacks.

    configs/worlds/*.yaml  --world_gen-->  <world>.sdf        GENERATED
    configs/fleet/*.yaml   --vendor_conform--> an ASSERTION    NOT generated

Worlds are generated from the same YAML as the planner's grid. Robots and
sensors are the vendors'; ``rho_r <= range_max`` is checked by a conformance
test. The generators are rclpy-free.
"""

__all__ = ["bridge_gen", "nav2_params", "rviz_gen", "sdf", "world_gen"]
