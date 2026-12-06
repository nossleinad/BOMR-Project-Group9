"""
simulation.py
A simulated Thymio to check the turn and line-following controllers without the robot
(used in Group_T09_report.ipynb).

The wheels follow their targets with a first-order lag, and each wheel's true speed can be
slightly off the reported one (scale_err), as on the real robot.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [HERE, os.path.dirname(HERE)]

from config import MAX_UNITS, TS                                    # noqa: E402
from control import LineSegment, MotionController, follow_gain      # noqa: E402
from conversions import D, S, tr_actuators                          # noqa: E402


class SimThymio:
    """Differential drive, state = wheel-axle pose (x, y, theta) in mm and rad."""

    def __init__(self, pose, tau=0.15, scale_err=(1.0, 1.0)):
        self.pose = np.array(pose, dtype=float)
        self.tau, self.scale_err = tau, np.array(scale_err)
        self.target, self.actual = np.zeros(2), np.zeros(2)

    def set_wheel_speeds(self, left, right):
        self.target = np.array([left, right], dtype=float)

    def advance(self, dt, h=0.005):
        for _ in range(max(1, round(dt / h))):
            self.actual += (self.target - self.actual) * (h / self.tau)
            vl, vr = S * self.actual * self.scale_err
            v, w = (vl + vr) / 2, (vr - vl) / D
            self.pose += np.array([v * h * np.cos(self.pose[2]), v * h * np.sin(self.pose[2]), w * h])


def turn_response(delta, t_end=8.0, **control):
    """TURN phase of MotionController(**control) for a turn on the spot by delta rad (|delta| < pi),
    from rest; the controller sees the true pose with a tiny covariance (camera visible).
    Returns a dict of arrays (t, theta, ref, left, right: wheel targets) and t_done, the time
    at which the controller declared the heading reached (None if it did not within t_end)."""
    robot = SimThymio([0.0, 0.0, 0.0])
    controller = MotionController([(0, 0), (100 * np.cos(delta), 100 * np.sin(delta))], **control)
    sigma = np.diag([1e-2, 1e-2, 1e-6])
    log = {k: [] for k in ("t", "theta", "ref", "left", "right")}
    t_done = None
    for k in range(int(t_end / TS)):
        t = k * TS
        u = controller.step(robot.pose, sigma, t)
        if controller.phase != "turn":
            t_done = t
            break
        left, right = np.clip(np.round(tr_actuators(u)), -MAX_UNITS, MAX_UNITS)
        robot.set_wheel_speeds(left, right)
        for key, val in (("t", t), ("theta", robot.pose[2]), ("ref", controller.heading_ref),
                         ("left", left), ("right", right)):
            log[key].append(val)
        robot.advance(TS)
    return {k: np.array(v) for k, v in log.items()}, t_done


def line_follow_response(v, gains, offset, heading=0.0, t_end=10.0):
    """Robot starting `offset` mm to the left of the x axis (heading in rad), following it at
    speed v with follow_gain(gains) in a TS loop; the controller sees the true pose.
    Returns t and the distance to the line (mm)."""
    robot = SimThymio([0.0, offset, heading])
    ls = LineSegment([0, 0], [1e5, 0])
    t, e = [], []
    for k in range(int(t_end / TS)):
        omega = follow_gain(robot.pose, ls, K_p=gains)
        robot.set_wheel_speeds(*np.clip(np.round(tr_actuators([v, omega])), -MAX_UNITS, MAX_UNITS))
        t.append(k * TS)
        e.append(ls.dist(robot.pose[:2]))
        robot.advance(TS)
    return np.array(t), np.array(e)
