# One robot's committed route, with the geometry already resolved.
#
# The planner runs A* on the robot's own mask and ships the corners, so Nav2
# drives the path whose length d_ij priced.

std_msgs/Header header
uint32 plan_id
string robot_id
float64 sim_time_s             # Instance.time the plan was built from

int32[] subarea_ids            # Solution.route_ids()[rid], in visit order

# The drivable geometry
geometry_msgs/PoseStamped[] poses
int32[] pose_subarea_id        # parallel to poses: subarea ID served, -1 homeward
int32[] leg_start              # index into poses where each leg begins;
                               # len == len(subarea_ids) + 1, last leg is homeward
float64[] leg_distance_m       # A* cost per leg; equals Instance.d[r, i, j]

# Predicted cost
float64 route_time_s           # Route.time, c_r
float64 route_energy_wh        # Route.energy, g_r
float64 route_distance_m
float64 homeward_energy_wh     # Instance.homeward_energy[r]
float64 reserve_wh             # sigma_r
float64 budget_wh              # Instance.budget[r], after greedy.calibrate
bool returns_to_base           # currently always true

geometry_msgs/Pose base_pose   # WorldSpec.base, so the executor needs no world file
bool valid                     # validate.Report.ok for the whole solution
