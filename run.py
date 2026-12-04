"""
run.py
The whole system in one control loop: vision, global navigation, Kalman filter,
motion control and local navigation.

Run from the terminal (conda env thymio-bomr, Thymio Suite open, robot on):
    python run.py               camera vision.CAMERA_INDEX
    python run.py 0             another camera index
Stop: middle button of the Thymio, or Ctrl+C. The motors are always set to 0.

The notebook main.ipynb imports the same functions (setup, run, ...) so there is
only one version of the loop.
"""

import asyncio
import math
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, "FilteringnMotionControl"), os.path.join(HERE, "local_navigation")]

import config
import global_nav_lib
import vision
import local_navigation as ln
import conversions
from config import TS, MAX_UNITS, AXLE_TO_CENTRE_MM, GOAL_RADIUS_MM, KIDNAP_DIST_MM
from conversions import tr_actuators, invtr_actuators, wrap
from filtering import ProjectThymio, motion_model, kalman
from local_navigation import LocalNavigation
from plotting import ellipse_points
from thymio import Thymio

from control import MotionController


MAX_TIME = 180                 # s, safety stop
CAMERA_TIMEOUT = 10            # s, waiting for the map, the robot and the goal
CAMERA_WARMUP = 30
GOAL_MOVED_MM = 40             # the goal seen by the camera is this far from the current one: it was moved
GOAL_STABLE_FRAMES = 10        # ... and stays at its new place this many frames in a row (not while carried)
SKIP_MARGIN_MM = 20.0          # waypoints this close to the robot's orbit are skipped



ALPHAS = np.array([0.0176, 2.31e+05, 5.95e-06, 0.409])     # TODO (filtering): calibrated values
Q0 = np.diag([0.01, 0.01, 1e-6])
SIGMA0 = np.diag([1.0, 1.0, 1e-4])
R_SAMPLES = 100                # camera poses used to calibrate R (robot standing still)
R_FLOOR = np.diag([1e-2, 1e-2, 1e-6])           # avoids a singular R

# motion control (see MotionController in control.py)
CONTROL = dict(
    # phase 1: turn on the spot
    k_turn=2.0,                     # [rad/s per rad]
    w_ramp=0.8,                     # ramp rate of the heading reference [rad/s]
    turn_hold=0.5,                  # time after the ramp ends before the tolerance is checked [s]
    w_max=1.2,                      # |omega| limit [rad/s]
    w_min=0.2,                      # minimum |omega| outside the tolerance (motor dead band) [rad/s]
    tol_heading=np.deg2rad(3.0),    # [rad]
    # phase 2: follow the segment (cruise, then dock near the vertex)
    dock_dist=70.0,                 # [mm]
    v_cruise=60.0,                  # [mm/s]
    v_dock=20.0,                    # [mm/s]
    k_cruise=(0.02, 1.5),           # (k1 [rad/s per mm], k2 [rad/s per rad]) at v_cruise
    k_dock=(0.06, 1.5),             # k1 scaled by v_cruise / v_dock: same closed-loop poles
    tol_pos=10.0,                   # [mm]
    settle_time=0.3,                # pause with motors off between phases [s]
    # decisions under uncertainty: belief (True) or mean (False)
    probabilistic=True,
    eps_heading=0.05,               # heading reached: P(|theta - ref| > tol_heading) < eps_heading
    eps_pos=0.05,                   # vertex reached:  P(|x - v_i| > tol_pos) < eps_pos
    p_cruise=0.5,                   # cruise while P(|x - v_i| > dock_dist) >= p_cruise
)


# ---------------------------------------------------------------- poses
def centre_to_axle(pose):
    """Body centre (vision, navigation) -> wheel axle (Kalman filter)."""
    x, y, th = pose
    return np.array([x - AXLE_TO_CENTRE_MM * math.cos(th),
                     y - AXLE_TO_CENTRE_MM * math.sin(th), th])


def axle_to_centre(mu):
    """Wheel axle (Kalman filter) -> body centre (vision, navigation)."""
    x, y, th = mu
    return (x + AXLE_TO_CENTRE_MM * math.cos(th),
            y + AXLE_TO_CENTRE_MM * math.sin(th), th)


# ---------------------------------------------------------------- camera and map
def read_camera(cap, hom):
    """Returns (vision result or None, debug image or None)."""
    ok, frame = cap.read()
    if not ok:
        return None, None
    return vision.process(frame, hom)


def plan(obstacles, start_xy, goal):
    """Global path from start_xy to goal. Returns (path or None, padded obstacles)."""
    path, padded, _ = global_nav_lib.plan_path(obstacles, start_xy, goal, config.PADDING_MM,
                                               config.MAP_SIZE, config.WALL_PADDING_MM)
    return path, padded


def calibrate_R(cap, hom, n=R_SAMPLES):
    """Robot standing still: the spread of n camera poses (converted to the
    wheel axle, as in the filter) is the measurement noise R."""
    samples = []
    while len(samples) < n:
        r, _ = read_camera(cap, hom)
        if r is not None and r["robot"] is not None:
            z = centre_to_axle(r["robot"])
            if samples:
                z[2] = samples[0][2] + wrap(z[2] - samples[0][2])   # no 2*pi jumps
            samples.append(z)
    return np.cov(np.array(samples).T) + R_FLOOR

def warm_up(cap, n=CAMERA_WARMUP):
    """Read and throw away the first images, while the camera adjusts its colours."""
    for _ in range(n):
        cap.read()

def setup(cap, timeout=CAMERA_TIMEOUT):
    """Robot standing still: wait until vision finds the map, the robot and the
    goal, keep the map, obstacles and goal fixed, calibrate the camera noise R
    and plan the first path.
    Returns a dict (hom, obstacles, goal, start_pose, path, padded, R)."""
    warm_up(cap)
    hom, reason, t0 = None, "no camera image", time.monotonic()
    while time.monotonic() - t0 < timeout:
        res, dbg = read_camera(cap, hom)
        if dbg is not None:
            cv2.imshow("Thymio", dbg)
            cv2.waitKey(1)
        if res is None:
            reason = "corner markers not found"
            continue
        hom = res["homography"]
        if res["robot"] is None:
            reason = "robot not found"
        elif res["goal"] is None:
            reason = "goal not found"
        else:
            R = calibrate_R(cap, hom)
            # The first frames come while the camera's auto-exposure is still settling, and the
            # green obstacles are often missed in them: take the map from a frame after calibrating R.
            while True:
                new, _ = read_camera(cap, hom)
                if new is not None and new["robot"] is not None and new["goal"] is not None:
                    res = new
                    break
            print(f"[run] {len(res['obstacles'])} obstacle(s) seen by the camera")
            path, padded = plan(res["obstacles"], res["robot"][:2], res["goal"])
            if path is None:
                raise RuntimeError("no path from the robot to the goal")
            return dict(hom=hom, obstacles=res["obstacles"], goal=res["goal"],
                        start_pose=res["robot"], path=path, padded=padded, R=R)
    raise RuntimeError(f"camera setup failed after {timeout} s: {reason}")


def circle_polygon(centre, radius, n=12):
    """Polygon containing a circle, so global navigation can plan around it."""
    r = radius / math.cos(math.pi / n)
    return [(centre[0] + r * math.cos(2 * math.pi * k / n),
             centre[1] + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def local_target(controller, local_nav, pose):
    """Waypoint given to local navigation. A waypoint inside (or on) the orbit
    the robot is driving around the obstacle can never be reached: the robot
    would circle forever. So the next waypoint outside the orbit is used."""
    path, i = controller.path, controller.target_ind
    if local_nav.centre is not None:
        orbit = math.dist(pose[:2], local_nav.centre)       # robot's real distance to the centre
        while i < len(path) - 1 and \
                math.dist(path[i], local_nav.centre) < orbit + SKIP_MARGIN_MM:
            i += 1
    return path[min(i, len(path) - 1)]


# ---------------------------------------------------------------- visualisation
def draw_state(img, mu, sigma, local_nav):
    """Filter pose, its 95% uncertainty ellipse and local navigation state."""
    # filter estimate (axle -> body centre)
    x, y, th = axle_to_centre(mu)
    p = vision.mm_to_px((x, y))
    tip = vision.mm_to_px((x + 60 * math.cos(th), y + 60 * math.sin(th)))
    cv2.circle(img, p, 6, (0, 0, 0), -1)                 # black dot = filter
    cv2.line(img, p, tip, (0, 0, 0), 2)                  # heading

    # 95% uncertainty ellipse of the position (same as the filtering plots)
    pts = ellipse_points(np.array([x, y]), sigma)
    pts_px = np.array([vision.mm_to_px(q) for q in pts], dtype=np.int32)
    cv2.polylines(img, [pts_px], True, (0, 0, 0), 1)

    # local navigation
    colour = (0, 0, 255) if local_nav.state == "LOCAL" else (0, 0, 0)
    text = local_nav.state if local_nav.state == "GLOBAL" else \
        f"LOCAL {local_nav.phase} {local_nav.side}"
    cv2.putText(img, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    if local_nav.centre is not None:
        R_circle = ln.OBSTACLE_RADIUS + ln.ROBOT_HALF_WIDTH + ln.MARGIN
        c = vision.mm_to_px(local_nav.centre)
        cv2.circle(img, c, int(ln.OBSTACLE_RADIUS * vision.PX_PER_MM), (0, 0, 255), 2)
        cv2.circle(img, c, int(R_circle * vision.PX_PER_MM), (0, 0, 255), 1)
    return img


# ---------------------------------------------------------------- main loop
async def run(robot, cap, scene, max_time=MAX_TIME, show=True, log=None):
    """Drive from the start to the goal. Returns the log (one dict per step).
    Pass your own list as log to keep the steps even if the run is interrupted."""
    log = [] if log is None else log
    hom, goal = scene["hom"], scene["goal"]
    obstacles = list(scene["obstacles"])         # + physical obstacles once avoided
    path, padded = scene["path"], scene["padded"]

    pt = ProjectThymio(TS, Q0, scene["R"], alphas=ALPHAS)
    mu, sigma = centre_to_axle(scene["start_pose"]), SIGMA0.copy()
    local_nav = LocalNavigation()
    controller = MotionController(path, **CONTROL)
    t_start = t_prev = time.monotonic()

    goal_candidate, goal_count = None, 0         # new goal position waiting to be confirmed

    def replan(start_xy, new_goal=None):
        """New path from start_xy (to new_goal if given); keeps the old path and
        goal if planning fails."""
        nonlocal path, padded, controller, goal
        target = goal if new_goal is None else new_goal
        new_path, new_padded = plan(obstacles, start_xy, target)
        if new_path is None:
            print("[run] replanning failed, keeping the old path")
            return
        path, padded, goal = new_path, new_padded, target
        controller = MotionController(path, **CONTROL)

    try:
        while time.monotonic() - t_start < max_time:
            t_loop = time.monotonic()
            controller.probabilistic = True

            # 1. sensors
            res, dbg = read_camera(cap, hom)
            cam = res["robot"] if res is not None else None      # body centre, or None
            prox = robot.read_prox()
            wheels = robot.read_wheel_speeds()                    # raw readings [units], logged
            u_meas = invtr_actuators(wheels)                      # (v, omega) really driven
            kidnapped = False

            # 2. filtering (state = axle)
            pt.Ts, t_prev = t_loop - t_prev, t_loop
            if cam is None:
                controller.probabilistic = False                                       # camera hidden
                mu, sigma = motion_model(mu, sigma, u_meas, pt)
            else:
                z = centre_to_axle(cam)
                z[2] = mu[2] + wrap(z[2] - mu[2])                 # no 2*pi jump
                if math.dist(z[:2], mu[:2]) > KIDNAP_DIST_MM:     # kidnapping
                    print("[run] kidnapping detected")
                    kidnapped = True
                    mu, sigma = z, SIGMA0.copy()
                    local_nav = LocalNavigation()
                    replan(cam[:2])
                else:
                    mu, sigma = kalman(mu, sigma, u_meas, z, pt)
            mu[2] = wrap(mu[2])
            pose = axle_to_centre(mu)                             # body centre, for navigation

            # 2b. goal moved? (replan once it has stayed at its new place for a few frames)
            seen = res["goal"] if res is not None else None
            if seen is not None and math.dist(seen, goal) > GOAL_MOVED_MM:
                if goal_candidate is not None and math.dist(seen, goal_candidate) < GOAL_MOVED_MM / 2:
                    goal_count += 1
                else:
                    goal_candidate, goal_count = seen, 1
                if goal_count >= GOAL_STABLE_FRAMES and local_nav.state == "GLOBAL":
                    print(f"[run] goal moved to ({seen[0]:.0f}, {seen[1]:.0f}), replanning")
                    replan(pose[:2], seen)
                    goal_candidate, goal_count = None, 0
            else:
                goal_candidate, goal_count = None, 0

            # 3. goal reached?
            if controller.done or math.dist(pose[:2], goal) < GOAL_RADIUS_MM:
                print("[run] goal reached")
                break

            # 4. local navigation (has priority)
            was_local = local_nav.state == "LOCAL"
            state, left, right = local_nav.update(prox, pose, local_target(controller, local_nav, pose))
            #if was_local and state == "GLOBAL":                   # obstacle passed
                # add it to the map, so the new path does not go back into it
                #obstacles.append(circle_polygon(local_nav.centre, ln.OBSTACLE_RADIUS))
                #replan(pose[:2])

            # 5. global motion control
            if state == "GLOBAL":
                v, omega = controller.step(mu, sigma, t_loop)     # mm/s, rad/s
                left, right = tr_actuators((v, omega))
            left, right = np.clip([left, right], -MAX_UNITS, MAX_UNITS)
            robot.set_wheel_speeds(left, right)

            # 6. visualisation + log
            if show and dbg is not None:
                vision.draw_plan(dbg, padded, path)
                draw_state(dbg, mu, sigma, local_nav)
                cv2.imshow("Thymio", dbg)
                cv2.waitKey(1)
            log.append(dict(t=t_loop - t_start, dt=pt.Ts, mu=mu.copy(), sigma=sigma.copy(),
                            cam=cam, prox=prox, state=state, phase=local_nav.phase,
                            centre=local_nav.centre, left=left, right=right,
                            wheels=wheels, kidnap=kidnapped))

            if robot.stop_requested():                            # emergency stop
                print("[run] stopped with the button")
                break
            await robot.sleep(max(0.0, TS - (time.monotonic() - t_loop)))
    finally:
        robot.stop()
    return log


# ---------------------------------------------------------------- log file
LOG_DIR = os.path.join(HERE, "logs")


def save_log(log, scene, path=None):
    """Write the run to an .npz file (one row per control step), plus the
    parameters it ran with. FilteringnMotionControl/calibrate_motion_noise.py
    reads it. Returns the path."""
    if path is None:
        os.makedirs(LOG_DIR, exist_ok=True)
        path = os.path.join(LOG_DIR, datetime.now().strftime("run_%Y%m%d_%H%M%S.npz"))
    nan3 = np.full(3, np.nan)
    np.savez(path,
             t=np.array([e["t"] for e in log]),
             dt=np.array([e["dt"] for e in log]),
             wheels=np.array([e["wheels"] for e in log], dtype=float),      # raw readings [units]
             cam=np.array([nan3 if e["cam"] is None else np.asarray(e["cam"], dtype=float)
                           for e in log]),                                   # body centre, NaN = not seen
             kidnap=np.array([e["kidnap"] for e in log], dtype=bool),
             mu=np.array([e["mu"] for e in log]),
             sigma=np.array([e["sigma"] for e in log]),
             cmd=np.array([[e["left"], e["right"]] for e in log], dtype=float),
             state=np.array([e["state"] for e in log], dtype=str),
             # parameters of this run
             R=scene["R"], alphas=ALPHAS, Q0=Q0, Ts=TS, S=conversions.S, D=conversions.D,
             axle_to_centre=AXLE_TO_CENTRE_MM)
    return path


# ---------------------------------------------------------------- script entry
async def main(camera_index=vision.CAMERA_INDEX):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera_index} - try another index (0, 1, 2...).")
    robot, scene, log = None, None, []
    try:
        scene = setup(cap)
        print(f"[run] {len(scene['obstacles'])} obstacles found")
        print("[run] R =\n", scene["R"])
        print("[run] path:", " -> ".join(f"({x:.0f},{y:.0f})" for x, y in scene["path"]))
        robot = await Thymio.connect()
        print("[run] connected to the Thymio")
        await run(robot, cap, scene, log=log)
        dts = [e["dt"] for e in log[1:]]
        if dts:
            print(f"[run] {len(log)} steps, mean period {np.mean(dts):.3f} s, max {max(dts):.3f} s")
    finally:
        if robot is not None:
            await robot.close()
        cap.release()
        cv2.destroyAllWindows()
        if log:                                   # also after Ctrl+C or the stop button
            print(f"[run] log saved to {save_log(log, scene)}")


if __name__ == "__main__":
    index = int(sys.argv[1]) if len(sys.argv) > 1 else vision.CAMERA_INDEX
    try:
        asyncio.run(main(index))
    except KeyboardInterrupt:
        print("[run] interrupted")
