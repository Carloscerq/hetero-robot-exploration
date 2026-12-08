# One subarea h in H (mrexp_core.world.partition.Subarea).

# Subarea.id = by * blocks_x + bx. Stable across replans.
int32 id
int32 block_x
int32 block_y

# Subarea.rep_pose: the centre of rep_cell, z = 0. Unsnapped and advisory;
# drive goals are in RoutePlan.poses.
geometry_msgs/Point rep

# xmin, ymin, xmax, ymax
float64[4] bounds_m

int32 cells
int32 unknown_cells        # u_h, the coverage driver
int32 standable_cells
float64 unknown_area_m2
float64 resolution

# The tag a_rh is evaluated against (dominant over non-occupied cells).
# `tags` is the full set; len(tags) > 1 is mixed.
string tag
string[] tags
