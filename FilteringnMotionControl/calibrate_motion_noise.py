"""
calibrate_motion_noise.py
Calibrates the motion model from logged runs, with the camera as ground truth:
the speed conversion S and the noise (ALPHAS, optionally Q0), fitted together.
Also checks the rest of the deterministic model (D, axle offset).

    python FilteringnMotionControl/calibrate_motion_noise.py logs/run_*.npz [--show]

Logs come from run.py (save_log). Use whole normal runs: the turn-on-the-spot phases
calibrate a2, a4 and the straight segments a1, a3.

Method
------
Noise model (filtering.py), per control step, on the measured inputs u = (v, omega):
    var(v) = a1 v^2 + a2 omega^2,   var(omega) = a3 v^2 + a4 omega^2,   + Q0 on the state.

1. Windows. For each step i where the camera sees the robot, and each horizon n,
   start at the camera pose z_i and integrate the motion model (no noise) with the
   logged wheel readings for n steps -> prediction p. The error is e = z_{i+n} - p.
2. Predicted covariance of e. Propagate the EKF covariance from Sigma_0 = R exactly
   like the filter does without a camera (Sigma <- A Sigma A' + V M V' + Q0), and add
   R for the camera noise at the end:
       P(i, n) = Sigma_n + R = B_0 + a1 B_1 + a2 B_2 + a3 B_3 + a4 B_4 (+ Q0 terms).
   P is linear in the parameters, so the B matrices are computed once per window.
3. Maximum likelihood: minimise  sum_w  e' P^-1 e + log det P  over the parameters
   (Fisher scoring in log space, so they stay positive). Windows whose error is
   impossible under the first fit (NEES > chi2_3 99.9 %: vision glitches, robot
   lifted) are dropped and the fit is repeated.
   S (D fixed) moves the mean of e: all inputs scale with S, so the prediction's
   sensitivity g = dp/dS is propagated with the windows (g <- A g + V u / S) and
   e(S + dS) = e - g dS. For given alphas the best dS is a weighted least-squares
   step, so it is solved inside every likelihood evaluation. The windows are then
   rebuilt at the new S (the prediction is nonlinear in S) until S stops moving.
   S and the alphas don't trade off: S moves the mean of e, the alphas its spread.
4. Checks (printed + plotted):
   - NEES = e' P^-1 e should average 3 (the dimension) and be < 7.81 in ~95 % of
     windows. Above 3: the filter is overconfident; below 3: too cautious.
   - Variance of e vs n, in the robot frame, for straight and turning windows:
     measured (dots) vs model (lines). White process noise -> the variance grows
     linearly with n; faster growth means a systematic error the noise can't model.
   - Bias: a mean error that grows with n is a wrong S, D or axle offset, not noise.
     The fitted S is set mostly by the long straight distances. A wrong D (the
     effective wheel base when turning on the spot) doesn't move S much: it shows in
     the D check and inflates a4. Inputs are recomputed from the raw wheel readings,
     so you can test values with --D / --axle-offset without driving again.

Standard errors of the fit: block jackknife (refit with each tenth of the data left
out), because overlapping windows are not independent.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [HERE, os.path.dirname(HERE)]

import conversions                                   # noqa: E402
from conversions import invtr_actuators, wrap        # noqa: E402
from filtering import ProjectThymio                  # noqa: E402

HORIZONS = (1, 2, 3, 5, 8, 12, 20, 30, 50)           # window lengths [steps]
MAX_DT = 0.5          # s, a longer loop period ends the window (the program stalled)
MAX_JUMP_MM = 40.0    # camera pose jumping more than this in one step = vision glitch
MAX_JUMP_RAD = 0.5
CHI2_3_95 = 7.815     # 95 % quantile of chi2 with 3 dof
CHI2_3_999 = 16.27    # 99.9 % quantile (outlier rejection)
MAX_S_ITERS = 8       # rebuilds of the windows while fitting S
S_TOL = 1e-5          # relative change of S at which it has converged
LOG_MIN, LOG_MAX = np.log(1e-12), np.log(1e6)        # bounds of the fitted parameters

# window classes (mean |v| [mm/s], mean |omega| [rad/s] over the window)
STRAIGHT = dict(v_min=10.0, w_max=0.1)
TURN = dict(v_max=5.0, w_min=0.15)


# ---------------------------------------------------------------- loading
def load_run(path, S=None, D=None, axle_offset=None):
    """One log -> dict of per-step arrays. S, D, axle_offset override the values
    the run used (default: the current values in conversions.py / config.py)."""
    import config
    f = np.load(path)
    S = conversions.S if S is None else S
    D = conversions.D if D is None else D
    a = config.AXLE_TO_CENTRE_MM if axle_offset is None else axle_offset

    u1 = np.array([invtr_actuators(w, s=1.0, d=D) for w in f["wheels"]])     # inputs per unit of S
    cam = f["cam"]
    z = cam - np.column_stack([a * np.cos(cam[:, 2]), a * np.sin(cam[:, 2]), np.zeros(len(cam))])
    valid = ~np.isnan(z).any(axis=1)

    # vision glitches: a pose that jumps away from the previous one
    for k in range(1, len(z)):
        if valid[k] and valid[k - 1]:
            if np.hypot(*(z[k, :2] - z[k - 1, :2])) > MAX_JUMP_MM or \
                    abs(wrap(z[k, 2] - z[k - 1, 2])) > MAX_JUMP_RAD:
                valid[k] = False
    # a gap in time or a kidnapping cuts the run: no window may cross it
    cut = f["kidnap"] | (f["dt"] > MAX_DT)
    return dict(name=os.path.basename(path), u1=u1, dt=f["dt"], z=z, valid=valid, cut=cut,
                R=f["R"], alphas=f["alphas"], Q0=f["Q0"], S=S, D=D, axle=a)


# ---------------------------------------------------------------- windows
def param_names(fit_q0):
    return ["a1", "a2", "a3", "a4"] + (["q0_xy", "q0_th"] if fit_q0 else [])


def build_windows(run, S, Q0_fixed, fit_q0, horizons=HORIZONS, stride=1, run_id=0):
    """All windows of one run, with the inputs converted with S. Returns a dict of
    arrays (one row per window): e (3), g = de/d(-S) (3), Bfix (3x3), B (m x 3 x 3),
    n, class info and bias-check quantities. The set of windows doesn't depend on S."""
    pt = ProjectThymio(1.0, np.zeros((3, 3)), run["R"])
    u = S * run["u1"]
    dt, z, valid, cut, R = run["dt"], run["z"], run["valid"], run["cut"], run["R"]
    N, n_max = len(u), max(horizons)
    E_XY, E_TH = np.diag([1.0, 1.0, 0.0]), np.diag([0.0, 0.0, 1.0])
    m = len(param_names(fit_q0))
    out = {k: [] for k in ("e", "g", "Bfix", "B", "n", "i", "run", "theta0", "v_abs", "w_abs",
                           "dist", "rot", "dz", "dh")}

    for i in range(0, N - 1, stride):
        if not valid[i]:
            continue
        mu = z[i].copy()
        Bfix = R.copy()                  # Sigma_0 = R, propagated
        B = np.zeros((m, 3, 3))
        g = np.zeros(3)                  # dp/dS
        v_abs = w_abs = dist = rot = 0.0
        for n in range(1, n_max + 1):
            k = i + n
            if k >= N or cut[k]:
                break
            v, w = u[k]
            pt.Ts = dt[k]
            A, V = pt.jacobians(mu, u[k])
            gv, gw = V[:, 0:1], V[:, 1:2]
            Gv, Gw = gv @ gv.T, gw @ gw.T
            Bfix = A @ Bfix @ A.T
            B = A @ B @ A.T
            g = A @ g + V @ u[k] / S         # u is proportional to S
            B[0] += v * v * Gv
            B[1] += w * w * Gv
            B[2] += v * v * Gw
            B[3] += w * w * Gw
            if fit_q0:
                B[4] += E_XY
                B[5] += E_TH
            else:
                Bfix = Bfix + Q0_fixed
            mu = pt.predict(mu, u[k])
            v_abs += abs(v)
            w_abs += abs(w)
            dist += v * dt[k]
            rot += w * dt[k]
            if n in horizons and valid[k]:
                e = z[k] - mu
                e[2] = wrap(e[2])
                out["e"].append(e)
                out["g"].append(g.copy())
                out["Bfix"].append(Bfix + R)          # + camera noise at the end
                out["B"].append(B.copy())
                out["n"].append(n)
                out["i"].append(i)
                out["run"].append(run_id)
                out["theta0"].append(z[i, 2])
                out["v_abs"].append(v_abs / n)
                out["w_abs"].append(w_abs / n)
                out["dist"].append(dist)
                out["rot"].append(rot)
                out["dz"].append(z[k, :2] - z[i, :2])         # displacement seen by the camera
                # change of the heading vector seen by the camera (axle-offset check)
                out["dh"].append([np.cos(z[k, 2]) - np.cos(z[i, 2]), np.sin(z[k, 2]) - np.sin(z[i, 2])])
    return {k: np.array(v) for k, v in out.items()}


def merge(ws):
    ws = [w for w in ws if len(w["e"])]
    return {k: np.concatenate([w[k] for w in ws]) for k in ws[0]}


def select(W, mask):
    return {k: v[mask] for k, v in W.items()}


def classes(W):
    straight = (W["v_abs"] > STRAIGHT["v_min"]) & (W["w_abs"] < STRAIGHT["w_max"])
    turn = (W["v_abs"] < TURN["v_max"]) & (W["w_abs"] > TURN["w_min"])
    return straight, turn


# ---------------------------------------------------------------- likelihood
def covariance(W, a):
    return W["Bfix"] + np.einsum("m,wmij->wij", a, W["B"])


def shifted(W, dS):
    """Windows with the errors moved to S + dS (to first order)."""
    return dict(W, e=W["e"] - dS * W["g"])


def best_dS(W, Pinv):
    """Weighted least squares for the S step, for given covariances."""
    Pg = np.einsum("wij,wj->wi", Pinv, W["g"])
    return np.sum(Pg * W["e"]) / np.sum(Pg * W["g"]), np.sum(Pg * W["g"])


def nees(W, a):
    P = covariance(W, a)
    return np.einsum("wi,wi->w", W["e"], np.linalg.solve(P, W["e"][..., None])[..., 0])


def nll_grad_fisher(W, a, fit_S=False):
    """Negative log-likelihood (up to a constant), its gradient and the Fisher
    information, all with respect to the linear parameters a. With fit_S, the S
    step is profiled out first (the gradient is then the profile likelihood's, and
    for a Gaussian the mean and covariance parameters have no cross-information)."""
    P = covariance(W, a)
    Pinv = np.linalg.inv(P)
    dS = 0.0
    if fit_S:
        dS, _ = best_dS(W, Pinv)
        W = shifted(W, dS)
    y = np.einsum("wij,wj->wi", Pinv, W["e"])
    _, logdet = np.linalg.slogdet(P)
    nll = 0.5 * np.sum(np.einsum("wi,wi->w", W["e"], y) + logdet)
    PB = np.einsum("wij,wmjk->wmik", Pinv, W["B"])
    grad = 0.5 * (np.einsum("wmii->m", PB) - np.einsum("wi,wmij,wj->m", y, W["B"], y))
    fisher = 0.5 * np.einsum("wmij,wnji->mn", PB, PB)
    return nll, grad, fisher, dS


def fit(W, a0, fit_S=False, iters=200, tol=1e-8):
    """Maximum likelihood by Fisher scoring on log(a), with step halving.
    Returns a, which parameters hit their bounds, and the S step."""
    th = np.clip(np.log(np.maximum(a0, 1e-12)), LOG_MIN, LOG_MAX)
    nll, g, F, dS = nll_grad_fisher(W, np.exp(th), fit_S)
    for _ in range(iters):
        a = np.exp(th)
        g_log = a * g
        F_log = F * np.outer(a, a)
        step = -np.linalg.solve(F_log + 1e-9 * np.trace(F_log) * np.eye(len(a)), g_log)
        step = np.clip(step, -3.0, 3.0)
        for _ in range(30):
            th_new = np.clip(th + step, LOG_MIN, LOG_MAX)
            nll_new, g_new, F_new, dS_new = nll_grad_fisher(W, np.exp(th_new), fit_S)
            if nll_new <= nll:
                break
            step /= 2
        else:
            break
        done = nll - nll_new < tol * max(1.0, abs(nll))
        th, nll, g, F, dS = th_new, nll_new, g_new, F_new, dS_new
        if done:
            break
    a = np.exp(th)
    at_bound = (th <= LOG_MIN + 1e-6) | (th >= LOG_MAX - 1e-6)
    return a, at_bound, dS


def jackknife_se(W, a_fit, fit_S=False, blocks=10):
    """Standard errors of (a, dS): the windows are cut into `blocks` blocks of
    consecutive start steps, and the fit is repeated with each block left out."""
    key = W["run"] * 10**9 + W["i"]
    edges = np.quantile(key, np.linspace(0, 1, blocks + 1))
    block = np.clip(np.searchsorted(edges, key, side="right") - 1, 0, blocks - 1)
    fits = []
    for b in range(blocks):
        a, _, dS = fit(select(W, block != b), a_fit, fit_S)
        fits.append(np.append(a, dS))
    fits = np.array(fits)
    return np.sqrt((blocks - 1) / blocks * np.sum((fits - fits.mean(axis=0)) ** 2, axis=0))


# ---------------------------------------------------------------- bias checks
def independent(W, mask, n):
    """Indices of windows of length n in mask that don't overlap (greedy, per run),
    so their errors are independent and the standard errors below are honest."""
    idx = np.flatnonzero(mask & (W["n"] == n))
    idx = idx[np.lexsort((W["i"][idx], W["run"][idx]))]
    keep, last_run, free_from = [], None, -1
    for k in idx:
        if W["run"][k] != last_run:
            last_run, free_from = W["run"][k], -1
        if W["i"][k] >= free_from:
            keep.append(k)
            free_from = W["i"][k] + n + 1     # no shared camera frame either
    return np.array(keep, dtype=int)


def pick(W, mask, target, min_count=8):
    """Independent windows with the length closest to target steps (enough of them)."""
    for n in sorted(HORIZONS, key=lambda h: abs(h - target)):
        sel = independent(W, mask, n)
        if len(sel) >= min_count:
            return sel, n
    return None, None


def ratio_se(num, den):
    """sum(num) / sum(den) and its standard error (delta method)."""
    r = num.sum() / den.sum()
    se = np.sqrt(np.sum((num - r * den) ** 2) / max(len(num) - 1, 1) * len(num)) / abs(den.sum())
    return r, se


def flag(dev, se):
    """Mark a correction that is clearly larger than its error."""
    return "   <- SIGNIFICANT: fix it and rerun" if abs(dev) > 3 * se else ""


def bias_checks(W, S, D, axle, fit_S):
    """Suggested S, D and axle offset from the mean errors, with standard errors:
    only change a value if the correction is clearly larger than its error."""
    straight, turn = classes(W)
    print("\nBias checks (the deterministic model; fix these before trusting the noise fit)")

    # S: distance seen by the camera / distance from the wheel readings. Medium windows:
    # long ones shorten the true chord through random heading changes.
    sel, n = pick(W, straight, 20)
    r_S, se_S = 1.0, 0.0
    if sel is None:
        print("  not enough straight windows for S")
    else:
        true_len = np.hypot(*W["dz"][sel].T)
        pred_len = np.hypot(*(W["dz"][sel] - W["e"][sel, :2]).T)
        r_S, se_S = ratio_se(true_len, pred_len)
        print(f"  S, straight only: driven / predicted distance = {r_S:.4f} ± {se_S:.4f}  ->  "
              f"S = {S * r_S:.6f} ± {S * se_S:.6f}   ({len(sel)} windows of {n} steps)"
              + flag(r_S - 1, se_S))
        if fit_S and abs(r_S - 1) > 3 * se_S:
            print("       straight driving disagrees with the fitted S, which also uses the turns: "
                  "D (effective wheel base) is probably off")
        rate = W["e"][sel, 2] / np.abs(W["dist"][sel]) * 1000
        se_rate = rate.std(ddof=1) / np.sqrt(len(rate))
        print(f"       heading drift while driving straight: {np.rad2deg(rate.mean()):+.2f} "
              f"± {np.rad2deg(se_rate):.2f} deg/m   (the two wheels' S differ if significant)"
              + flag(rate.mean(), se_rate))

    sel, n = pick(W, turn, 20)
    if sel is None:
        print("  not enough turning windows for D and the axle offset")
        return
    rot = W["rot"][sel]
    r, se = ratio_se(np.abs(rot), np.sign(rot) * (rot + W["e"][sel, 2]))
    # omega = S (right - left) / D: a wrong S also scales the turns, so D includes the S correction
    D_new = D * r * r_S
    se_D = D_new * np.hypot(se / r, se_S / r_S)
    print(f"  D:   predicted / turned angle = {r:.4f} ± {se:.4f}  ->  D = {D_new:.2f} ± {se_D:.2f} mm"
          f"   (now {D}, with the S above; {len(sel)} windows of {n} steps)" + flag(D_new - D, se_D))
    # If the axle offset is wrong by d, the camera's 'axle' moves by d * (h(theta_end) - h(theta_start))
    # while the robot turns on the spot (h = heading unit vector): least squares for d.
    dh, e_xy = W["dh"][sel], W["e"][sel, :2]
    if np.sum(dh * dh) > 1e-6:
        d = np.sum(e_xy * dh) / np.sum(dh * dh)
        res = e_xy - d * dh
        se_d = np.sqrt(np.sum(res ** 2) / max(res.size - 1, 1) / np.sum(dh * dh))
        print(f"  AXLE_TO_CENTRE_MM = {axle + d:.1f} ± {se_d:.1f} mm   (now {axle})" + flag(d, se_d))


# ---------------------------------------------------------------- report
def robot_frame_var(W, X):
    """Diagonal of the 3x3 matrices X (one per window) in the robot frame at the
    start of each window: (longitudinal, lateral, heading)."""
    c, s = np.cos(W["theta0"]), np.sin(W["theta0"])
    Rot = np.zeros((len(c), 3, 3))
    Rot[:, 0, 0], Rot[:, 0, 1], Rot[:, 1, 0], Rot[:, 1, 1], Rot[:, 2, 2] = c, s, -s, c, 1
    return np.einsum("wij,wjk,wik->wi", Rot, X, Rot)


def plot(W_old, a_old, W, a_fit, out_png, show):
    """W_old: windows with the logged S, W: with the fitted S (same windows)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    straight, turn = classes(W)
    emp = robot_frame_var(W, np.einsum("wi,wj->wij", W["e"], W["e"]))
    emp_old = robot_frame_var(W_old, np.einsum("wi,wj->wij", W_old["e"], W_old["e"]))
    mod_old = robot_frame_var(W_old, covariance(W_old, a_old))
    mod_fit = robot_frame_var(W, covariance(W, a_fit))
    labels = ["longitudinal [mm²]", "lateral [mm²]", "heading [rad²]"]

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for row, (name, mask) in enumerate([("straight", straight), ("turn on the spot", turn)]):
        for c in range(3):
            ax = axes[row, c]
            ns, e_, eo_, o_, f_ = [], [], [], [], []
            for n in HORIZONS:
                sel = mask & (W["n"] == n)
                if sel.sum() >= 10:
                    ns.append(n)
                    e_.append(emp[sel, c].mean())
                    eo_.append(emp_old[sel, c].mean())
                    o_.append(mod_old[sel, c].mean())
                    f_.append(mod_fit[sel, c].mean())
            if ns:
                ax.plot(ns, eo_, "x", color="tab:red", label="measured, old S")
                ax.plot(ns, o_, "--", color="tab:red", label="model, old")
                ax.plot(ns, e_, "o", color="k", label="measured, fitted S")
                ax.plot(ns, f_, "-", color="tab:blue", label="model, fitted")
                ax.set_yscale("log")
            ax.set_title(f"{name}: {labels[c]}", fontsize=9)
            ax.set_xlabel("window [steps]")
            ax.grid(True, alpha=0.3)
            if row == 0 and c == 0:
                ax.legend(fontsize=8)

    ax = axes[0, 3]
    for W_, a, style, lab in [(W_old, a_old, "--", "old"), (W, a_fit, "-", "fitted")]:
        q = nees(W_, a)
        ns = [n for n in HORIZONS if np.sum(W["n"] == n) >= 5]
        ax.plot(ns, [q[W["n"] == n].mean() for n in ns], style, marker="o", label=lab)
    ax.axhline(3, color="k", lw=1)
    ax.set_yscale("log")
    ax.set_title("mean NEES (should be 3)", fontsize=9)
    ax.set_xlabel("window [steps]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 3]
    q = nees(W, a_fit)
    bins = np.linspace(0, 20, 41)
    ax.hist(np.minimum(q, 20), bins=bins, density=True, color="tab:blue", alpha=0.6, label="fitted")
    x = np.linspace(0.01, 20, 200)
    ax.plot(x, np.sqrt(x) * np.exp(-x / 2) / np.sqrt(2 * np.pi), "k", label="χ²(3)")
    ax.set_title("NEES distribution, fitted", fontsize=9)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    print(f"\nPlots saved to {out_png}")
    if show:
        plt.show()


def describe(W, a, label):
    q = nees(W, a)
    print(f"  {label:<7} mean NEES = {q.mean():7.2f}   inside 95 % (< {CHI2_3_95}): "
          f"{100 * np.mean(q < CHI2_3_95):5.1f} %")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help=".npz logs written by run.py")
    ap.add_argument("--S", type=float, help="starting value of S (default: conversions.S)")
    ap.add_argument("--fix-S", action="store_true", help="keep S fixed (don't fit it)")
    ap.add_argument("--D", type=float, help="override the wheel base D [mm] (default: conversions.D)")
    ap.add_argument("--axle-offset", type=float, help="override AXLE_TO_CENTRE_MM (default: config)")
    ap.add_argument("--fit-q0", action="store_true",
                    help="also fit Q0 = diag(q0_xy, q0_xy, q0_th) (default: keep the logged Q0)")
    ap.add_argument("--stride", type=int, default=1, help="start a window every STRIDE steps")
    ap.add_argument("--show", action="store_true", help="show the plots (they are always saved)")
    args = ap.parse_args()

    runs = [load_run(p, args.S, args.D, args.axle_offset) for p in args.logs]
    Q0_old = runs[0]["Q0"]
    names = param_names(args.fit_q0)
    a_old = np.concatenate([runs[0]["alphas"], [Q0_old[0, 0], Q0_old[2, 2]] if args.fit_q0 else []])
    S_old, D, axle = runs[0]["S"], runs[0]["D"], runs[0]["axle"]
    fit_S = not args.fix_S

    def build(S):
        return merge([build_windows(r, S, Q0_old, args.fit_q0, stride=args.stride, run_id=k)
                      for k, r in enumerate(runs)])

    print(f"Start: S = {S_old:.6f}, D = {D} mm (fixed), axle offset = {axle} mm")
    for r in runs:
        print(f"{r['name']}: {len(r['u1'])} steps, camera valid in {100 * r['valid'].mean():.0f} %, "
              f"{int(r['cut'].sum())} cut(s)")
    W_old_all = build(S_old)
    straight, turn = classes(W_old_all)
    print(f"{len(W_old_all['n'])} windows ({straight.sum()} straight, {turn.sum()} turning on the spot)")

    # Fit at S, move S by the fitted step, rebuild the windows there, until S stops moving.
    S, a_fit, W_all = S_old, a_old, W_old_all
    for it in range(MAX_S_ITERS):
        a_fit, _, dS = fit(W_all, a_fit, fit_S)
        keep = nees(shifted(W_all, dS), a_fit) < CHI2_3_999
        W = select(W_all, keep)
        a_fit, at_bound, dS = fit(W, a_fit, fit_S)
        if not fit_S:
            break
        print(f"  iteration {it + 1}: S = {S + dS:.6f}")
        if abs(dS) < S_TOL * S:
            W, S = shifted(W, dS), S + dS
            break
        S += dS
        W_all = build(S)
    else:
        print(f"  S still moving after {MAX_S_ITERS} iterations: check the plots")
    print(f"Outliers dropped (NEES > {CHI2_3_999}): {np.sum(~keep)} ({100 * np.mean(~keep):.1f} %)"
          + ("   <- many: check the log (vision glitches? kidnapping?)" if np.mean(~keep) > 0.05 else ""))
    W_old = select(W_old_all, keep)           # same windows, logged S

    se = jackknife_se(W, a_fit, fit_S)
    print("\nFitted parameters (± std. error, block jackknife)")
    if fit_S:
        print(f"  S      = {S:.6f} ± {se[-1]:.6f}   (old {S_old:.6f}, {100 * (S / S_old - 1):+.2f} %)")
    for k, nm in enumerate(names):
        note = "  at its bound: not identifiable from these logs" if at_bound[k] else \
            ("  poorly determined (error > 50 %)" if se[k] > 0.5 * a_fit[k] else "")
        print(f"  {nm:<6} = {a_fit[k]:.3g} ± {se[k]:.2g}   (old {a_old[k]:.3g}){note}")
    if fit_S and len(runs) > 1:
        Pinv = np.linalg.inv(covariance(W, a_fit))
        print("  S per run (battery, floor): " + ", ".join(
            f"{r['name']} {S + best_dS(select(W, m), Pinv[m])[0]:.6f}"
            for k, r in enumerate(runs) if (m := W["run"] == k).any()))

    print("\nConsistency")
    describe(W_old, a_old, "old")
    describe(W, a_fit, "fitted")

    bias_checks(W, S, D, axle, fit_S)

    print("\nPaste into run.py / main.ipynb:")
    print("ALPHAS = np.array([" + ", ".join(f"{x:.3g}" for x in a_fit[:4]) + "])")
    if args.fit_q0:
        print(f"Q0 = np.diag([{a_fit[4]:.3g}, {a_fit[4]:.3g}, {a_fit[5]:.3g}])")
    if fit_S:
        print(f"and into conversions.py:\nS = {S:.6f}  # mm/s per Thymio speed unit")

    out_png = os.path.splitext(args.logs[0])[0] + "_motion_noise.png"
    plot(W_old, a_old, W, a_fit, out_png, args.show)


if __name__ == "__main__":
    main()
