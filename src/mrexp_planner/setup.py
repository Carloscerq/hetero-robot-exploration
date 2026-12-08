from glob import glob

from setuptools import find_packages, setup

package_name = "mrexp_planner"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test", "test.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Carlos Cerqueira",
    maintainer_email="ce.cesc01@gmail.com",
    description="ROS nodes for the multi-robot exploration planner (PLAN.md §S4).",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            # Solves after the readiness gate; publishes a RoutePlan per robot plus
            # the
            # SubareaArray and PlanStats.
            "planner_node = mrexp_planner.planner_node:main",
            # One per robot, namespaced: RoutePlan -> NavigateThroughPoses, and
            # the RouteExecution state machine of mrexp_core.execution.
            "route_executor = mrexp_planner.route_executor:main",
            # One per robot: integrates energy from the ground-truth pose and owns the
            # sigma_r threshold.
            "energy_node = mrexp_planner.energy_node:main",
            # The world's true grid as Nav2's static map.
            "truth_map = mrexp_planner.truth_map:main",
        ],
    },
)
