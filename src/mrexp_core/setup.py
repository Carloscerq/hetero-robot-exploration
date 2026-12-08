from setuptools import find_packages, setup

package_name = "mrexp_core"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test", "test.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy>=2.0.2", "pyyaml>=6.0"],
    zip_safe=True,
    maintainer="Carlos Cerqueira",
    maintainer_email="ce.cesc01@gmail.com",
    description=(
        "Optimization core and tier-1 grid simulator for real-time multi-robot "
        "exploration (docs/PLAN.md). No rclpy, by design."
    ),
    license="MIT",
    # 3.12 is ROS 2 Jazzy's interpreter.
    python_requires=">=3.12",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            # Audit every world's accessibility requirements.
            "mrexp_world_audit = mrexp_core.world.audit:main",
        ],
    },
)
