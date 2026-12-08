"""Per-robot energy: integrate ``e_r * distance + p_idle * dt``, own ``sigma_r``.

* Integrates the ground-truth pose, not ``/odom`` (an EKF estimate).
  ``pose_source`` keeps ``odom`` available.
* Uses the fleet YAML's ``e_r`` and ``p_idle,r`` (the model, not the
  measurement). The measurement is ``/<id>/energy_measured_wh``.

Publishes ``mrexp_msgs/EnergyState`` (Wh) and ``sensor_msgs/BatteryState``
(only ``percentage``; the Ah fields are NaN). The integrator has no rclpy;
the node is defined inside :func:`main`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["EnergyIntegrator", "main"]

#: Pose deltas below this are jitter, not travel.
MOVE_EPSILON_M = 0.01

#: ``sensor_msgs/BatteryState.power_supply_status`` values, inlined so the
#: integrator needs no ROS import.
STATUS_UNKNOWN = 0
STATUS_CHARGING = 1
STATUS_DISCHARGING = 2
STATUS_FULL = 4


@dataclass
class EnergyIntegrator:
    """One robot's energy state. Pure arithmetic; time and pose are pushed in."""

    capacity_wh: float
    reserve_wh: float
    energy_per_m: float
    idle_power_w: float
    charge_rate_wh_s: float
    initial_charge_fraction: float = 1.0
    move_epsilon_m: float = MOVE_EPSILON_M

    remaining_wh: float = field(init=False)
    used_wh: float = 0.0
    distance_m: float = 0.0
    idle_time_s: float = 0.0
    recharge_trips: int = 0
    forced_drain_wh: float = 0.0
    charging: bool = False
    docked: bool = False
    """A robot idle at base is on its charger: no idle drain, charged at
    ``charge_rate_wh_s``, no recharge trip counted.
    """

    _pose: tuple[float, float] | None = field(default=None, init=False, repr=False)
    _t: float | None = field(default=None, init=False, repr=False)
    _reserve_raised: bool = field(default=False, init=False, repr=False)
    _depleted_raised: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.remaining_wh = self.capacity_wh * float(self.initial_charge_fraction)

    @property
    def fraction(self) -> float:
        return 0.0 if self.capacity_wh <= 0 else self.remaining_wh / self.capacity_wh

    @property
    def is_full(self) -> bool:
        return self.remaining_wh >= 0.99 * self.capacity_wh

    @property
    def below_reserve(self) -> bool:
        return self.remaining_wh <= self.reserve_wh

    @property
    def status(self) -> int:
        if self.charging:
            return STATUS_CHARGING
        if self.is_full:
            return STATUS_FULL
        return STATUS_DISCHARGING

    def on_pose(self, x: float, y: float) -> float:
        """Travelled distance since the last pose, in metres. Does not advance time."""
        if self._pose is None:
            self._pose = (x, y)
            return 0.0

        delta = math.hypot(x - self._pose[0], y - self._pose[1])
        if delta < self.move_epsilon_m:
            return 0.0

        self._pose = (x, y)
        self.distance_m += delta
        self._spend(self.energy_per_m * delta)
        return delta

    def on_time(self, now: float) -> float:
        """Advance the clock. Returns the elapsed simulated seconds."""
        if self._t is None:
            self._t = now
            return 0.0
        dt = now - self._t
        if dt <= 0.0:
            # A clock that went backwards is a reset, not an error: re-anchor.
            self._t = now
            return 0.0
        self._t = now

        if self.charging:
            self.remaining_wh = min(
                self.capacity_wh, self.remaining_wh + self.charge_rate_wh_s * dt
            )
            if self.is_full:
                self.remaining_wh = self.capacity_wh
                self.charging = False
                self.recharge_trips += 1
            return dt

        if self.docked:
            self.remaining_wh = min(
                self.capacity_wh, self.remaining_wh + self.charge_rate_wh_s * dt
            )
            if self.remaining_wh > self.reserve_wh:
                self._reserve_raised = False
            return dt

        self.idle_time_s += dt
        self._spend(self.idle_power_w * dt / 3600.0)
        return dt

    def set_remaining(self, wh: float) -> float:
        """Force the remaining energy. Returns the new value."""
        target = max(0.0, min(float(wh), self.capacity_wh))
        drained = self.remaining_wh - target
        if drained > 0:
            self.forced_drain_wh += drained
            self.used_wh += drained
        self.remaining_wh = target
        self.charging = False
        if target > self.reserve_wh:
            self._reserve_raised = False
        if target > 0.0:
            self._depleted_raised = False
        return self.remaining_wh

    def start_recharge(self) -> None:
        self.charging = True

    def drain_events(self, robot_id: str) -> list[str]:
        """Trigger tokens this node owns, each raised once per crossing.
        Depletion also arms the reserve flag.
        """
        out: list[str] = []
        if self.remaining_wh <= 0.0:
            if not self._depleted_raised:
                self._depleted_raised = True
                self._reserve_raised = True
                out.append(f"depleted:{robot_id}")
        elif self.below_reserve and not self._reserve_raised:
            self._reserve_raised = True
            out.append(f"reserve_hit:{robot_id}")
        return out

    def _spend(self, wh: float) -> None:
        if wh <= 0.0:
            return
        self.used_wh += wh
        self.remaining_wh = max(0.0, self.remaining_wh - wh)


def main(argv: list[str] | None = None) -> None:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from sensor_msgs.msg import BatteryState

    from mrexp_core.fleet import Fleet, parse_capacities
    from mrexp_msgs.msg import EnergyState, Event
    from mrexp_msgs.srv import ForceDrain

    class EnergyNode(Node):
        """``e_r * distance + p_idle * dt`` for one robot, from its true pose."""

        def __init__(self) -> None:
            super().__init__("energy_node")

            self.declare_parameter("robot_id", "")
            self.declare_parameter("fleet", "hetero")
            self.declare_parameter("spec_name", "")
            self.declare_parameter("pose_source", "ground_truth")
            self.declare_parameter("energy_per_m", -1.0)
            self.declare_parameter("idle_power_w", -1.0)
            self.declare_parameter("capacity_wh", -1.0)
            self.declare_parameter("reserve_fraction", -1.0)
            self.declare_parameter("initial_charge_fraction", 1.0)
            self.declare_parameter("charge_rate_wh_s", -1.0)
            self.declare_parameter("move_epsilon_m", MOVE_EPSILON_M)
            self.declare_parameter("publish_period", 1.0)
            self.declare_parameter("tick_period", 0.2)
            self.declare_parameter("battery_wh", "")  # see Fleet.with_capacities
            self.declare_parameter("charge_time_s", 60.0)

            robot_id = self.get_parameter("robot_id").value
            if not robot_id:
                raise SystemExit("energy_node: parameter 'robot_id' is required")
            self.robot_id = str(robot_id)

            fleet = Fleet.load(str(self.get_parameter("fleet").value)).with_capacities(
                parse_capacities(str(self.get_parameter("battery_wh").value))
            )
            if self.robot_id not in fleet.ids:
                raise SystemExit(
                    f"energy_node: robot_id {self.robot_id!r} is not in fleet "
                    f"{fleet.name!r}: {', '.join(fleet.ids)}"
                )
            spec_name = str(self.get_parameter("spec_name").value)
            spec = fleet.spec(self.robot_id)
            self.spec_name = spec_name or spec.name

            def _or(param: str, fallback: float) -> float:
                value = float(self.get_parameter(param).value)
                return fallback if value < 0 else value

            # Calibrated only if the fitted YAML values are the ones in use: a
            # launch override of either coefficient is by definition not the fit.
            overridden = any(
                float(self.get_parameter(p).value) >= 0
                for p in ("energy_per_m", "idle_power_w")
            )
            self.calibrated = bool(spec.energy_calibrated) and not overridden
            capacity = _or("capacity_wh", spec.energy_capacity)
            reserve_fraction = _or("reserve_fraction", spec.reserve_fraction)
            self.integrator = EnergyIntegrator(
                capacity_wh=capacity,
                reserve_wh=capacity * reserve_fraction,
                energy_per_m=_or("energy_per_m", spec.energy_per_m),
                idle_power_w=_or("idle_power_w", spec.idle_power),
                # Empty to full in the executor's charge_time_s.
                charge_rate_wh_s=_or(
                    "charge_rate_wh_s",
                    capacity / max(1e-6, float(self.get_parameter("charge_time_s").value)),
                ),
                initial_charge_fraction=float(
                    self.get_parameter("initial_charge_fraction").value
                ),
                move_epsilon_m=float(self.get_parameter("move_epsilon_m").value),
            )

            # The ground-truth publisher is BEST_EFFORT and VOLATILE; a RELIABLE
            # subscriber would receive nothing.
            sensor_qos = QoSProfile(
                depth=1,
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            source = str(self.get_parameter("pose_source").value)
            if source == "odom":
                # For comparison only: /odom is an EKF estimate.
                self.create_subscription(
                    Odometry, "odom", self._on_odom, sensor_qos
                )
            else:
                self.create_subscription(
                    PoseStamped, "pose_ground_truth", self._on_pose, sensor_qos
                )

            self._energy_pub = self.create_publisher(EnergyState, "energy", 10)
            self._battery_pub = self.create_publisher(BatteryState, "battery_state", 10)
            self._event_pub = self.create_publisher(Event, "/mrexp/events", 50)

            self.create_service(ForceDrain, "force_drain", self._on_force_drain)

            self._seq = 0
            self.create_timer(
                float(self.get_parameter("tick_period").value), self._tick
            )
            self.create_timer(
                float(self.get_parameter("publish_period").value), self._publish
            )

            self.get_logger().info(
                f"energy_node {self.robot_id}: {self.integrator.capacity_wh:.1f} Wh "
                f"capacity, {self.integrator.reserve_wh:.1f} Wh reserve, "
                f"e_r={self.integrator.energy_per_m} Wh/m, "
                f"p_idle={self.integrator.idle_power_w} W, pose from {source}"
            )

        def _on_pose(self, msg: PoseStamped) -> None:
            self.integrator.on_pose(msg.pose.position.x, msg.pose.position.y)

        def _on_odom(self, msg: Odometry) -> None:
            self.integrator.on_pose(
                msg.pose.pose.position.x, msg.pose.pose.position.y
            )

        def _now(self) -> float:
            return self.get_clock().now().nanoseconds / 1e9

        def _tick(self) -> None:
            self.integrator.on_time(self._now())
            for token in self.integrator.drain_events(self.robot_id):
                self._raise(token)

        def _on_force_drain(self, request, response):
            given = [v for v in (request.remaining_wh, request.fraction) if v >= 0]
            if request.dock in (1, 2):
                self.integrator.docked = request.dock == 1
                if not request.recharge and not given:
                    response.ok = True
                    response.remaining_wh = self.integrator.remaining_wh
                    response.message = "docked" if self.integrator.docked else "undocked"
                    return response
            if request.recharge:
                self.integrator.start_recharge()
                response.ok = True
                response.remaining_wh = self.integrator.remaining_wh
                response.message = "charging"
                self._publish()
                return response

            if len(given) != 1:
                response.ok = False
                response.remaining_wh = self.integrator.remaining_wh
                response.message = (
                    "give exactly one of remaining_wh / fraction; "
                    "a negative value means ignore"
                )
                return response

            target = (
                request.remaining_wh
                if request.remaining_wh >= 0
                else request.fraction * self.integrator.capacity_wh
            )
            response.remaining_wh = self.integrator.set_remaining(target)
            response.ok = True
            response.message = f"remaining set to {response.remaining_wh:.2f} Wh"
            self.get_logger().warning(
                f"force_drain: {self.robot_id} -> {response.remaining_wh:.2f} Wh "
                f"(reserve {self.integrator.reserve_wh:.2f} Wh)"
            )
            self._publish()
            for token in self.integrator.drain_events(self.robot_id):
                self._raise(token)
            return response

        def _raise(self, token: str) -> None:
            msg = Event()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "map"
            msg.event = token
            msg.robot_id = self.robot_id
            msg.subarea_id = -1
            msg.sim_time_s = self._now()
            self._seq += 1
            msg.seq = self._seq
            self._event_pub.publish(msg)
            self.get_logger().warning(f"event: {token}")

        def _publish(self) -> None:
            integ = self.integrator
            stamp = self.get_clock().now().to_msg()

            msg = EnergyState()
            msg.header.stamp = stamp
            msg.header.frame_id = "map"
            msg.robot_id = self.robot_id
            msg.remaining_wh = integ.remaining_wh
            msg.capacity_wh = integ.capacity_wh
            msg.reserve_wh = integ.reserve_wh
            msg.used_wh = integ.used_wh
            msg.distance_m = integ.distance_m
            msg.idle_time_s = integ.idle_time_s
            msg.energy_per_m = integ.energy_per_m
            msg.idle_power_w = integ.idle_power_w
            msg.calibrated = self.calibrated
            msg.status = integ.status
            msg.recharge_trips = integ.recharge_trips
            msg.forced_drain_wh = integ.forced_drain_wh
            self._energy_pub.publish(msg)

            battery = BatteryState()
            battery.header.stamp = stamp
            battery.header.frame_id = f"{self.robot_id}/base_link"
            battery.present = True
            battery.percentage = integ.fraction
            battery.power_supply_status = integ.status
            # Volts and amp-hours aren't modelled; leave them NaN.
            battery.voltage = float("nan")
            battery.current = float("nan")
            battery.charge = float("nan")
            battery.capacity = float("nan")
            battery.design_capacity = float("nan")
            self._battery_pub.publish(battery)

    rclpy.init(args=argv)
    node = EnergyNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # pragma: no cover
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
