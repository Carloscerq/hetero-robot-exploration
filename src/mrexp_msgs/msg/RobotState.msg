# What one robot's executor tells the planner. energy_remaining_wh is
# remaining energy, never capacity.

std_msgs/Header header         # stamp: sim time. frame_id: "map"

string robot_id                # "husky" | "turtlebot": Fleet.ids, and the ROS namespace
string spec_name               # RobotSpec.name

# The three things the optimization actually consumes
geometry_msgs/Pose pose        # in header.frame_id; the planner extracts yaw
float64 energy_remaining_wh
bool pose_valid                # latches true on the first sample, never back to false
bool energy_valid

# The rest of RobotObs
string mode                    # one of the MODE_ constants below
float64 energy_used_wh
float64 distance_m
int32 waypoints_remaining      # NavigateThroughPoses feedback: telemetry only
int32 stops_remaining          # subarea legs not yet completed, in-flight included
int32 current_subarea_id       # -1 when none: homeward leg, idle or charging
geometry_msgs/Point current_goal
bool has_goal
int32 recharge_trips
float64 idle_time_s

# Fleet constants echoed so a consumer need not load the YAML
float64 energy_capacity_wh
float64 reserve_wh             # sigma_r = reserve_fraction * capacity

# Execution and readiness
uint32 plan_id                 # plan in force on this robot; 0 = none
bool nav_ready                 # action server present AND bt_navigator ACTIVE
string nav_status              # why not, when nav_ready is false
int32 nav_aborts
int32 nav_recoveries
string last_event
uint32 event_seq

# mode: a string, so RobotMode(msg.mode) round-trips directly.
string MODE_IDLE=idle
string MODE_ROUTE_ACTIVE=route_active
string MODE_RETURNING=returning
string MODE_CHARGING=charging
string MODE_BLOCKED=blocked
string MODE_DEPLETED=depleted
