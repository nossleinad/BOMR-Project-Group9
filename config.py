"""Constants shared by all modules (vision, global navigation, and later filtering / control).

Conventions (agreed between vision and global navigation):
    - units: millimetres and radians
    - origin at the bottom-left corner of the map, x to the right, y up
    - heading: 0 = along +x, counter-clockwise positive
    - robot position = centre of the robot ArUco marker (ID 4), stuck between the two wheels
      with its printed TOP edge towards the robot's front
    - obstacles = list of obstacles, each a list of (x, y) corners in order around the shape
"""

# Map: rectangle whose corners are the CENTRES of the 4 corner ArUco markers (IDs 0-3, the
# homography maps the marker centres to the map corners), NOT the size of the sheet.
MAP_W_MM = 1070
MAP_H_MM = 725
MAP_SIZE = (MAP_W_MM, MAP_H_MM)

# Thymio geometry:
# Thymio body is ~110 x 112 mm. Measured from the marker (between the wheels) to the farthest
# corner of the body: 80 mm. With this radius the robot can turn on the spot anywhere on the path.
ROBOT_RADIUS_MM = 80
AXLE_TO_CENTRE_MM = 24.5       # wheel axle -> marker. TODO team: check, the marker is now between the wheels

# Vision / localisation / control errors. Vision simplifies each obstacle outline with
# epsilon = 2% of its perimeter: the polygon can cut up to ~9 mm INTO a 150 mm wide round
# obstacle, so 15 mm covers that and leaves ~6 mm for the pose error.
MARGIN_MM = 15
PADDING_MM = ROBOT_RADIUS_MM + MARGIN_MM    # obstacles are grown ONCE, by global navigation
WALL_PADDING_MM = 0                         # map borders are not grown

# Control loop
TS = 0.1                       # s, control period
MAX_UNITS = 400                # motor saturation

# Mission
GOAL_RADIUS_MM = 30.0          # goal reached
KIDNAP_DIST_MM = 150.0         # camera vs filter distance -> kidnapping
