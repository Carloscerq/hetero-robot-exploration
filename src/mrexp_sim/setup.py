from glob import glob

from setuptools import find_packages, setup

package_name = "mrexp_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test", "test.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        # urdf/: hand-written fragments the vendor descriptions are extended with.
        (f"share/{package_name}/urdf", glob("urdf/*.xacro")),
        # worlds/, models/, config/ and rviz/ are generated on every run, so nothing
        # is installed from them.
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Carlos Cerqueira",
    maintainer_email="ce.cesc01@gmail.com",
    description="Gazebo Harmonic simulation with the vendor Clearpath / TurtleBot stacks.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "ground_truth_tf = mrexp_sim.ground_truth_tf:main",
            "gen_worlds = mrexp_sim.world_gen:main",
            "gen_bridges = mrexp_sim.bridge_gen:main",
            "gen_nav2_params = mrexp_sim.nav2_params:main",
            "gen_rviz = mrexp_sim.rviz_gen:main",
            "map_merge = mrexp_sim.map_merge:main",
            # The TB4's ground truth: the vendor PosePublisher already
            # publishes it, as a Pose_V the bridge cannot turn into a
            # PoseStamped. See mrexp_sim.pose_relay.
            "pose_relay = mrexp_sim.pose_relay:main",
            # Pre-flight: the conformance guarantee that replaced robot_gen.py
            # baking rho_r into the SDF. Exits non-zero, so bringup can gate a
            # launch on it instead of only pytest seeing it.
            "vendor_conform = mrexp_sim.vendor_conform:main",
        ],
    },
)
