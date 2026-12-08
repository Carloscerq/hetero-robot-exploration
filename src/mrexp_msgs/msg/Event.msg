# One replanning trigger. A dedicated topic, since polling RobotState misses
# short-lived transitions.
#
# Vocabulary:
#   map_delta                      fleet wide
#   subarea_done:<subarea_id>      one subarea leg succeeded
#   route_complete:<robot_id>      this robot's whole route finished
#   reserve_hit:<robot_id>         remaining energy reached sigma_r
#   docked:<robot_id>              arrived at base
#   charged:<robot_id>             battery restored, robot available again
#   route_blocked:<robot_id>
#   depleted:<robot_id>

std_msgs/Header header

string event                   # the token, verbatim
string robot_id                # "" for fleet-wide events such as map_delta
int32 subarea_id               # -1 when not applicable
float64 sim_time_s
uint32 seq                     # per-publisher monotonic
string detail                  # free text for the log; never parsed
