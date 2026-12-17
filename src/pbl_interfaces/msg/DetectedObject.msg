# One object on the staging table, estimated from YOLO boxes and aligned depth.
# Frame: the header of the enclosing DetectedObjectArray (world).

string code          # catalog code B1..B6, C1..C4, H1..H3 (closest match)
string shape         # box | cylinder | hex. Diagnostic only: hex_side, box_side_width, box_side_length
string label         # N | H | F, empty when no sticker was found
float32 label_score

# position: centre of the top face. orientation: rotation about +Z only;
# its +X axis is the gripper closing direction (box short side, hexagon
# across flats). Any yaw works for cylinders.
# For hex_side and box_side_*, +X follows the original Z axis, modulo pi.
# The box suffix identifies the catalog dimension now pointing vertically. The top
# centre is still in world. Length/width bound the axial/transverse footprint.
# No closing direction or commanded opening is provided for these obstacles.
geometry_msgs/Pose pose
float32 yaw_symmetry # yaw period in rad: pi box, pi/2 square box, pi/3 hex, 0 any (cylinder)

float32 length       # measured top view (m): box long side, cylinder diameter, hex across corners
float32 width        # measured top view (m): box short side, cylinder diameter, hex across flats
float32 height       # measured height above the staging surface (m)
float32 grasp_width  # catalog finger opening for this code (m)

bool accepted        # false when the size does not match the catalog; do not grasp
float32 match_error  # normalised catalog residual (about 1 = tolerance)
string reason        # why the estimate was rejected
uint32 num_points    # top-face depth points used

vision_msgs/BoundingBox2D bbox  # source detection box in the colour image
