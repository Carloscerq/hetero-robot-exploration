# One solve, measured. Fields that don't apply are zero.

std_msgs/Header header
uint32 plan_id
uint32 superseded_plan_id      # the plan this replaced; 0 = none
float64 sim_time_s

# SolveStats, typed
string solver                  # "alns" | "greedy" | "milp"
string status                  # SolveStats.status, plus "not_ready" | "invalid" | "no_robots"
float64 wall_s
float64 deadline_s
bool deadline_hit
int32 iterations
float64 objective

# The ALNS extras that are reported figures, promoted so they are typed in bags.
# The diagnostic ones (weights_destroy, weights_repair, operator_calls) stay in `extra`.
int32 accepted_moves
int32 rejected_moves
int32 best_iteration
float64 time_to_best_s
bool warm_started
float64 search_cost
float64 start_search_cost
float64 construct_s

# Solution shape
float64 makespan_s
float64 reported_makespan_s
float64 total_energy_wh
float64 total_distance_m
float64 t_ref_s                # References.time
float64 e_ref_wh               # References.energy
float64 alpha
int32 served
int32 postponed
int32[] postponed_ids          # z_h = 1

# Instance shape
int32 n_robots
int32 n_subareas
int32 n_nodes
float64 block_m
uint32 map_revision
float64 coverage_truth
float64 coverage_slam          # coverage of the merged map
float64 budget_factor

# Latency, per stage
float64 partition_s
float64 distance_s
float64 build_s
float64 validate_s
float64 publish_s

# Acceptance and churn
bool accepted
string reject_reason           # "deadline_miss" | "hysteresis" | "invalid" | ""
float64 plan_churn             # metrics.plan_churn(previous, current)
int32 deadline_misses          # cumulative over the run
int32 replans                  # cumulative

# Validation
bool valid
string[] violation_codes       # validate.Report.codes

# Everything else: solver extras as x_<key>, so new stats need no .msg edit.
diagnostic_msgs/KeyValue[] extra
