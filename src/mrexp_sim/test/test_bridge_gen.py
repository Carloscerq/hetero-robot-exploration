"""The ros_gz bridge configuration."""

from __future__ import annotations

import pytest
import yaml

from mrexp_core.fleet import Fleet

from mrexp_sim import bridge_gen


@pytest.fixture
def fleet() -> Fleet:
    return Fleet.load("hetero")


def _entries(fleet: Fleet, robot_id: str, **kwargs) -> list[dict]:
    return yaml.safe_load(bridge_gen.generate(fleet, **kwargs)[robot_id])


def test_clock_is_bridged(fleet: Fleet) -> None:
    """Without /clock, use_sim_time pins every node at t=0."""
    entries = yaml.safe_load(bridge_gen.generate(fleet)["clock"])
    assert entries[0]["ros_topic_name"] == "/clock"
    assert entries[0]["gz_type_name"] == "gz.msgs.Clock"


def test_cmd_vel_is_the_only_ros_to_gz_direction(fleet: Fleet) -> None:
    for member in fleet:
        entries = _entries(fleet, member.id)
        to_gz = [e for e in entries if e["direction"] == bridge_gen.ROS_TO_GZ]
        assert [e["ros_topic_name"] for e in to_gz] == [f"/{member.id}/cmd_vel"]


def test_every_consumer_in_the_plans_table_gets_its_topic(fleet: Fleet) -> None:
    for member in fleet:
        ros_topics = {e["ros_topic_name"] for e in _entries(fleet, member.id)}
        rid = member.id
        assert {f"/{rid}/odom", f"/{rid}/imu", f"/{rid}/pose_ground_truth", "/tf"} <= ros_topics


def test_the_velodyne_is_bridged_as_a_cloud_not_a_scan(fleet: Fleet) -> None:
    """The cloud goes through pointcloud_to_laserscan for SLAM."""
    entries = _entries(fleet, "husky")
    by_ros = {e["ros_topic_name"]: e for e in entries}
    assert by_ros["/husky/points"]["gz_type_name"] == "gz.msgs.PointCloudPacked"
    assert by_ros["/husky/points"]["gz_topic_name"] == "/husky/velodyne/points"
    assert "/husky/scan" not in by_ros  # produced by the projection node, not the bridge


def test_a_flat_lidar_is_bridged_straight_to_scan(fleet: Fleet) -> None:
    by_ros = {e["ros_topic_name"]: e for e in _entries(fleet, "turtlebot")}
    assert by_ros["/turtlebot/scan"]["ros_type_name"] == "sensor_msgs/msg/LaserScan"


def test_tf_goes_to_the_global_topic_with_prefixed_frames(fleet: Fleet) -> None:
    entry = next(e for e in _entries(fleet, "husky") if e["ros_topic_name"] == "/tf")
    assert entry["gz_topic_name"] == "/husky/tf"
    assert entry["gz_type_name"] == "gz.msgs.Pose_V"


def test_battery_is_opt_in(fleet: Fleet) -> None:
    assert not [
        e for e in _entries(fleet, "husky") if "battery" in e["ros_topic_name"]
    ]
    with_battery = _entries(fleet, "husky", with_battery=True)
    entry = next(e for e in with_battery if "battery" in e["ros_topic_name"])
    assert entry["ros_type_name"] == "sensor_msgs/msg/BatteryState"


def test_energy_meter_is_opt_in_and_typed(fleet: Fleet) -> None:
    assert not [e for e in _entries(fleet, "husky") if "measured" in e["ros_topic_name"]]
    meter = [e for e in _entries(fleet, "husky", with_meter=True)
             if "measured" in e["ros_topic_name"]]
    assert {e["ros_topic_name"] for e in meter} == {
        "/husky/energy_measured_wh", "/husky/energy_measured_mech_wh",
        "/husky/power_measured_w",
    }
    for e in meter:
        assert e["gz_topic_name"].startswith("/model/husky/energy_meter/")
        assert (e["ros_type_name"], e["gz_type_name"]) == ("std_msgs/msg/Float64",
                                                           "gz.msgs.Double")


def test_no_camera_is_bridged(fleet: Fleet) -> None:
    for member in fleet:
        assert not [
            e for e in _entries(fleet, member.id) if "image" in e["ros_topic_name"]
        ]


def test_homogeneous_fleet_gets_one_config_per_robot() -> None:
    fleet = Fleet.load("homo_husky")
    configs = bridge_gen.generate(fleet)
    assert set(configs) == {"clock", *fleet.ids}
    for rid in fleet.ids:
        assert all(
            e["gz_topic_name"].startswith(f"/{rid}") or e["gz_topic_name"].startswith("/model")
            for e in yaml.safe_load(configs[rid])
        )


def test_write_marks_the_files_as_generated(tmp_path, fleet: Fleet) -> None:
    paths = bridge_gen.write(fleet, tmp_path)
    assert set(paths) == {"clock", *fleet.ids}
    assert "GENERATED" in paths["husky"].read_text()
