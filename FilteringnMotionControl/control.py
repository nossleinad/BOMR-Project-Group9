"""
Setup: The robot will follow a trajectory that connects a set of vertices with line segments.
Implementation: 2 different control scenarios:
    1. Turning at a vertex
    2. Following a line segment

The canonical state is [x1, x2, theta]
The canonical input is [v, omega], where v stands for velocity (mm/s) and omega for angular velocity (rad/s)
"""

import numpy as np
import math

from conversions import wrap

_rng = np.random.default_rng(0)


class MotionController:
    """Follows path (list of vertices, path[0] = start) one segment at a time:
    turn -> settle -> cruise/dock -> settle -> next segment's turn -> ... -> done.

    Phase 1: turn on the spot (turn_gain). The heading reference ramps from the current heading to
    the next segment's heading at w_ramp, then stays constant. The tolerance is only checked once it
    has been constant for turn_hold. With P control the robot lags the ramp by about w_ramp / k_turn rad.

    Phase 2: follow the segment at one of two constant speeds (follow_gain gives omega):
    cruise while the vertex is more than dock_dist away, then dock until it's reached (no switching back).
    Each speed has its own gains, since the linearised cross-track dynamics (e' = v psi, psi' = omega)
    depend on v. The natural frequency is sqrt(k1 v), so k1 * v = const keeps the closed-loop poles.

    Decisions under uncertainty. With probabilistic = True they use the belief:
      heading reached:  P(|theta - ref| > tol_heading) < eps_heading
      vertex reached:   P(|x - v_i| > tol_pos) < eps_pos
      cruise vs dock:   cruise while P(|x - v_i| > dock_dist) >= p_cruise
    With False they use the mean instead (|mean error| < tol, |mean - v_i| > dock_dist).
    With only the motion model, Sigma grows without bound, so use False without measurements.
    """

    def __init__(self, path, *,
                 # phase 1: turn
                 k_turn=2.0,                     # [rad/s per rad]
                 w_ramp=0.8,                     # ramp rate of the heading reference [rad/s]
                 turn_hold=0.5,                  # time after the ramp ends before the tolerance is checked [s]
                 w_max=1.2,                      # |omega| limit [rad/s]
                 w_min=0.2,                      # minimum |omega| outside the tolerance (motor dead band) [rad/s]
                 tol_heading=np.deg2rad(3.0),    # [rad]
                 # phase 2: follow the segment
                 dock_dist=70.0,                 # [mm]
                 v_cruise=60.0,                  # [mm/s]
                 v_dock=20.0,                    # [mm/s]
                 k_cruise=(0.02, 1.5),           # (k1 [rad/s per mm], k2 [rad/s per rad]) at v_cruise
                 k_dock=(0.06, 1.5),             # at v_dock: k1 scaled by v_cruise / v_dock, same poles
                 tol_pos=10.0,                   # [mm]
                 settle_time=0.3,                # pause with motors off between phases [s]
                 # decisions under uncertainty
                 probabilistic=True,
                 eps_heading=0.05,
                 eps_pos=0.05,
                 p_cruise=0.5):
        self.k_turn, self.w_ramp, self.turn_hold = k_turn, w_ramp, turn_hold
        self.w_max, self.w_min, self.tol_heading = w_max, w_min, tol_heading
        self.dock_dist, self.v_cruise, self.v_dock = dock_dist, v_cruise, v_dock
        self.k_cruise, self.k_dock, self.tol_pos = k_cruise, k_dock, tol_pos
        self.settle_time = settle_time
        self.probabilistic = probabilistic
        self.eps_heading, self.eps_pos, self.p_cruise = eps_heading, eps_pos, p_cruise

        # state
        self.path = [np.asarray(p, dtype=float) for p in path]
        self.target_ind = 1
        self.phase = "turn"
        self.next_phase = None
        self.theta_start = None
        self.theta_goal = None
        self.heading_ref = None
        self.ls = None
        self.phase_t0 = None     # set on the first step, so the clock starts when control starts
        if len(self.path) < 2:
            self.phase = "done"

    @property
    def done(self):
        return self.phase == "done"

    def current_target(self):
        return self.path[min(self.target_ind, len(self.path) - 1)]

    def _enter(self, phase, t, next_phase=None):
        self.phase, self.phase_t0 = phase, t
        if next_phase is not None:
            self.next_phase = next_phase

    def _next_segment(self, t):
        self.target_ind += 1
        self.theta_start = self.theta_goal = self.ls = None
        # skip repeated vertices
        while (self.target_ind < len(self.path)
               and np.linalg.norm(self.path[self.target_ind] - self.path[self.target_ind - 1]) < 1e-9):
            self.target_ind += 1
        self._enter("done" if self.target_ind >= len(self.path) else "turn", t)

    def step(self, mu, sigma, t_loop):
        """Returns u_cmd = [v (mm/s), omega (rad/s)]."""
        u_cmd = np.zeros(2)
        if self.phase_t0 is None:
            self.phase_t0 = t_loop
        if self.done:
            return u_cmd
        prev, target = self.path[self.target_ind - 1], self.current_target()
        if np.linalg.norm(target - prev) < 1e-9:  # repeated vertex: nothing to do
            self._next_segment(t_loop)
            return u_cmd
        elapsed = t_loop - self.phase_t0

        if self.phase == "turn":
            if self.theta_goal is None:  # new turn: ramp from the current heading
                self.theta_start = mu[2]
                self.theta_goal = math.atan2(target[1] - mu[1], target[0] - mu[0])
            self.heading_ref, ramp_time = self.heading_ramp(self.theta_start, self.theta_goal, elapsed)
            may_check = elapsed >= ramp_time + self.turn_hold
            timed_out = elapsed > ramp_time + 15
            if (may_check and self.heading_reached(mu, sigma, self.heading_ref)) or timed_out:
                if timed_out:
                    print(f"[warn] turn towards V{self.target_ind} timed out")
                self._enter("settle", t_loop, next_phase="cruise")
            else:
                omega = float(np.clip(turn_gain(mu, self.heading_ref, K_p=self.k_turn)[1], -self.w_max, self.w_max))
                if abs(wrap(self.heading_ref - mu[2])) > self.tol_heading and abs(omega) < self.w_min:
                    omega = math.copysign(self.w_min, omega)
                u_cmd = np.array([0.0, omega])

        elif self.phase in ("cruise", "dock"):
            if self.ls is None:
                self.ls = LineSegment(prev, target)
            self.heading_ref = self.ls.theta
            timed_out = elapsed > 3 * self.ls.length / self.v_dock + 10
            if self.vertex_reached(mu, sigma, self.ls) or timed_out:
                if timed_out:
                    print(f"[warn] segment to V{self.target_ind} timed out")
                self._enter("settle", t_loop, next_phase="next")
            else:
                if self.phase == "cruise" and not self.cruise_allowed(mu, sigma, target):
                    self.phase = "dock"  # stays docking until the vertex is reached
                v, K = (self.v_cruise, self.k_cruise) if self.phase == "cruise" else (self.v_dock, self.k_dock)
                omega = float(np.clip(follow_gain(mu, self.ls, K_p=K), -self.w_max, self.w_max))
                u_cmd = np.array([v, omega])

        elif self.phase == "settle" and elapsed >= self.settle_time:
            if self.next_phase == "next":
                self._next_segment(t_loop)
            else:
                self._enter(self.next_phase, t_loop)
        return u_cmd

    # decisions (mean or belief, see the class docstring)
    def heading_reached(self, mu, sigma, theta_ref):
        if self.probabilistic:
            return p_heading_outside(mu, sigma, theta_ref, self.tol_heading) < self.eps_heading
        return abs(wrap(mu[2] - theta_ref)) < self.tol_heading

    def vertex_reached(self, mu, sigma, ls):
        if ls.progress(mu[:2]) >= ls.length:  # passed the vertex: stop rather than turn back
            return True
        if self.probabilistic:
            return p_position_outside(mu, sigma, ls.p2, self.tol_pos) < self.eps_pos
        return np.linalg.norm(mu[:2] - ls.p2) < self.tol_pos

    def cruise_allowed(self, mu, sigma, target):
        """True: cruise speed. False: close enough to the vertex to dock."""
        if self.probabilistic:
            return p_position_outside(mu, sigma, target, self.dock_dist) >= self.p_cruise
        return np.linalg.norm(mu[:2] - target) > self.dock_dist

    def heading_ramp(self, theta_start, theta_goal, t):
        """Heading reference t seconds into the turn, and the ramp duration. The reference goes from
        theta_start to theta_goal (the short way round) at w_ramp, then stays at theta_goal."""
        delta = wrap(theta_goal - theta_start)
        ref = wrap(theta_start + math.copysign(min(self.w_ramp * t, abs(delta)), delta))
        return ref, abs(delta) / self.w_ramp


class LineSegment:
    def __init__(self, p1, p2):
        self.p1 = np.asarray(p1, dtype=float)
        self.p2 = np.asarray(p2, dtype=float)
        diff = self.p2-self.p1
        self.length = np.linalg.norm(diff)
        self.theta = np.arctan2(diff[1], diff[0])

    def dist(self, p):
        """Signed distance from the line: > 0 when p is to the left of p1 -> p2."""
        p0 = np.asarray(p, dtype=float)-self.p1
        diff = self.p2-self.p1
        projection = np.dot(p0, diff)/np.dot(diff, diff)*diff
        side = np.sign(diff[0]*p0[1] - diff[1]*p0[0])
        return side*np.linalg.norm(p0-projection)

    def progress(self, p):
        """Distance travelled along the segment (>= self.length once p is past p2)."""
        p0 = np.asarray(p, dtype=float)-self.p1
        return np.dot(p0, self.p2-self.p1)/self.length


def p_heading_outside(mu, sigma, theta_ref, tol):
    """P(|theta - theta_ref| > tol) under the Gaussian belief."""
    e = wrap(mu[2] - theta_ref)
    s = math.sqrt(max(sigma[2, 2], 1e-12))
    Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return 1.0 - (Phi((tol - e) / s) - Phi((-tol - e) / s))


def p_position_outside(mu, sigma, target, tol, n=4000):
    """P(|x - target| > tol) under the Gaussian belief (Monte Carlo)."""
    samples = _rng.multivariate_normal(mu[:2], sigma[:2, :2], n)
    return float(np.mean(np.linalg.norm(samples - target, axis=1) > tol))


def turn_gain(state, ref, K_p=1.0):
    theta = state[2]
    return np.array([0, K_p * wrap(ref-theta)])


def follow_gain(state, ls, K_p=np.ones(2)):
    """Returns omega (v is chosen by the caller)."""
    k1, k2 = K_p
    dist = ls.dist(state[0:2])
    heading_err = wrap(state[2] - ls.theta)
    return -k1*dist-k2*heading_err
