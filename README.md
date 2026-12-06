# Basics of Mobile Robotics – project group 9

A Thymio drives from its start to a red goal on an A0 map, around green obstacles seen by an
overhead camera and around circular obstacles it only feels with its proximity sensors. A Kalman
filter keeps the pose when the camera loses the robot, and the path is planned again after a
kidnapping or when the goal moves.

The report is **`Group_T09_report.ipynb`**: theory, choices, measurements and tests of every part.

## Setup

```bash
pip install -r requirements.txt      # any Python 3.10 or newer
```

Only extremitypathfinder is pinned (2.8.0, because 3.0.0 returns paths through some obstacles).

## Running

```bash
python run.py           # whole system: camera 0, Thymio Suite open, robot connected
python run.py 1         # another camera index
python vision.py        # vision alone, on the camera or on an image file given as argument
```

Stop with the middle button of the Thymio or Ctrl+C; the motors are always set to 0. Each run is
saved in `logs/` (camera pose, filtered pose and covariance, wheel speeds and commands at every step).

## Files

| Path | Part | Role |
|---|---|---|
| `run.py` | all | Main loop: vision, global navigation, Kalman filter, motion control, local navigation |
| `config.py` | all | Shared constants: map size, robot radius, padding, control period |
| `vision.py` | vision | ArUco homography (corner markers 0–3), robot pose (marker 4), green obstacles and red goal |
| `global_nav_lib.py` | global navigation | Padding with shapely, shortest path with extremitypathfinder |
| `FilteringnMotionControl/` | filtering, motion control | Kalman filter (`filtering.py`), path following (`control.py`), noise calibration, tests |
| `local_navigation/` | local navigation | Obstacle avoidance around circular obstacles and its test notebook |
| `thymio.py` | all | Connection to the Thymio (tdmclient) |
| `test/global_navigation_test/` | global navigation | Planner validation on 1000 random maps, library internals, scaling, older libraries |
| `report_tools/` | report | Figures of the global navigation section |
| `images/`, `videos/` | report | Figures and the demonstration video |

## Conventions

All lengths in **millimetres**, angles in **radians**. Origin at the bottom-left corner of the map
(centre of marker 3), x to the right, y up, heading 0 along +x and counter-clockwise positive.

- The map is the rectangle between the centres of the four corner markers: 1070 × 725 mm.
- The robot position is the centre of its marker, on the wheel axle (`AXLE_TO_CENTRE_MM = 0`).
- Obstacles are lists of corners `[[(x, y), ...], ...]`, one list per obstacle; the goal is a point.
- Obstacles are grown once by `PADDING_MM = ROBOT_RADIUS_MM + MARGIN_MM = 80 + 15 = 95` mm:
  80 mm from the marker to the farthest corner of the body, 15 mm for the vision outline
  simplification and the pose error. The map border is not padded (`WALL_PADDING_MM = 0`).
- The path is a list of waypoints `[(x0, y0), ..., (xg, yg)]` from the start to the goal, or
  `None` when the goal cannot be reached.

## Tests

```bash
cd FilteringnMotionControl && python test_project.py          # filter and controller checks
cd test/global_navigation_test && python validate_planner.py  # planner on 1000 random maps
python show_results.py                                        # all global navigation results on one page
```

`local_navigation/test_local_navigation.ipynb` calibrates the proximity sensors and tests the
avoidance on the robot. See `test/global_navigation_test/README.md` for the other planner tests.
