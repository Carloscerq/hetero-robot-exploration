# The partition H one plan was built from.

std_msgs/Header header         # stamp: sim time. frame_id: "map" (unprefixed)

uint32 plan_id                 # the plan this partition belongs to; 0 = none yet
uint32 map_revision            # monotonic grid revision
float64 sim_time_s

float64 block_m                # PartitionConfig.block_m
int32 blocks_x
int32 blocks_y

string map_source              # "truth" | "slam"
float64 coverage               # Grid.coverage() at partition time
int32 known_cells

Subarea[] subareas
