"""mrexp_core: the optimization. Pure Python; must never import rclpy.

    mrexp_core.observation   what the planner observes; filled from ROS topics
    mrexp_core.instance      the immutable Instance the solver consumes
    mrexp_core.snapshot      stored mid-mission maps, for fixtures
    mrexp_core.solvers       greedy, ALNS, MILP
"""

__all__ = ["fleet", "instance", "observation", "paths", "snapshot", "world"]
