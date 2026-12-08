# The authoritative energy record, in watt-hours.
# energy_node also publishes a sensor_msgs/BatteryState (volts/Ah) for tooling.

std_msgs/Header header
string robot_id

float64 remaining_wh
float64 capacity_wh            # E_r
float64 reserve_wh             # sigma_r
float64 used_wh
float64 distance_m
float64 idle_time_s

# The parameters actually in use, so a bag records the model it was produced by
float64 energy_per_m           # e_r, Wh/m
float64 idle_power_w           # p_idle_r
bool calibrated                # true once e_r / p_idle are fitted

uint8 status                   # mirrors sensor_msgs/BatteryState.power_supply_status
int32 recharge_trips
float64 forced_drain_wh        # cumulative, from ForceDrain: keeps a forced run auditable
