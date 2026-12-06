# Schematic figures of the filtering and motion control sections of the report (not to scale).
# python report_tools/filtering_control_figures.py   (saves images/filtering.png and images/motion_control.png)
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "FilteringnMotionControl"))

from simulation import line_follow_response   # noqa: E402

BODY = "#cfe2f3"           # robot body, as in the local navigation figure
EST = "tab:blue"           # filter estimate
PRED = "tab:red"           # prediction only
CAM = "#2a9d8f"            # camera
OBST = "#7bc67b"           # green obstacles of the map
CHI2_2_95 = 5.991


# ---------------------------------------------------------------- drawing helpers
def robot(ax, x, y, th, alpha=1.0, dashed=False, zorder=3):
    """Thymio seen from above; (x, y) = wheel-axle midpoint, th = heading."""
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    place = lambda pts: np.asarray(pts, float) @ R.T + [x, y]
    ls = "--" if dashed else "-"
    ax.add_patch(Polygon(place([[-25, -55], [85, -55], [85, 55], [-25, 55]]), fc=BODY if not dashed else "none",
                         ec="k", lw=1, ls=ls, alpha=alpha, zorder=zorder))
    for side in (1, -1):
        ax.add_patch(Polygon(place([[-20, 55 * side], [20, 55 * side], [20, 68 * side], [-20, 68 * side]]),
                             fc="k" if not dashed else "none", ec="k", lw=1, ls=ls, alpha=alpha, zorder=zorder))
    ax.plot(x, y, "o", color="k", ms=4, alpha=alpha, zorder=zorder + 1)


def ellipse(ax, mu, cov, colour, lw=1.2, ls="-", alpha=1.0, fill=False, zorder=4):
    """95 % confidence ellipse of a 2-D Gaussian."""
    w, U = np.linalg.eigh(np.asarray(cov, float))
    angle = np.degrees(np.arctan2(U[1, 1], U[0, 1]))
    ax.add_patch(Ellipse(mu, 2 * np.sqrt(CHI2_2_95 * w[1]), 2 * np.sqrt(CHI2_2_95 * w[0]), angle=angle,
                         fc=colour if fill else "none", ec=colour, lw=lw, ls=ls, alpha=alpha, zorder=zorder))


def cov_along(th, sd_along, sd_across):
    """Covariance with standard deviations along / across the direction th."""
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return R @ np.diag([sd_along ** 2, sd_across ** 2]) @ R.T


def arrow(ax, p, q, colour="k", lw=1.5, style="-|>", ls="-", rad=0.0, zorder=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=colour, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=zorder))


def arc_pose(x, y, th, v, w, t):
    """Pose after driving t s at constant (v, w) from (x, y, th): the prediction of the filter."""
    return (x + v / w * (np.sin(th + w * t) - np.sin(th)), y - v / w * (np.cos(th + w * t) - np.cos(th)),
            th + w * t)


def tidy(ax, title):
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11)


# ---------------------------------------------------------------- filtering
def filtering_figure(save=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2))

    # (a) one step: predict along an arc, then update with the camera
    x0, y0, th0 = 0.0, 0.0, np.radians(10)
    v, w, T = 100.0, 0.2, 4.5                       # exaggerated step so that it can be seen
    robot(ax1, x0, y0, th0, alpha=0.4)
    ellipse(ax1, (x0, y0), cov_along(th0, 6, 6), EST)
    arc = np.array([arc_pose(x0, y0, th0, v, w, t) for t in np.linspace(0, T, 60)])
    ax1.plot(arc[:, 0], arc[:, 1], "--", color=PRED, lw=2, zorder=2)
    xp, yp, thp = arc[-1]
    ellipse(ax1, (xp, yp), cov_along(thp, 30, 60), PRED, lw=1.5)
    across = np.array([np.cos(thp - np.pi / 2), np.sin(thp - np.pi / 2)])
    z = np.array([xp, yp]) + 75 * across
    mu = z + 0.05 * (np.array([xp, yp]) - z)        # K close to I: the update lands on the camera
    robot(ax1, mu[0], mu[1], thp, zorder=2)
    ax1.plot(xp, yp, "o", color=PRED, ms=7, zorder=7)
    ax1.plot(*z, "x", color=CAM, ms=12, mew=3, zorder=8)
    ellipse(ax1, mu, cov_along(thp, 6, 6), EST, lw=1.5, zorder=7)
    arrow(ax1, (xp, yp), mu, colour=EST, lw=2, zorder=6)

    ax1.annotate(r"$\mu_k,\ \Sigma_k$ (wheel-axle midpoint)", (x0, y0), xytext=(-110, -170), fontsize=9,
                 arrowprops=dict(arrowstyle="-", lw=0.8, color="0.3"))
    ax1.text(200, -20, "prediction: drive along the arc with\n"
             r"$v = S\,\frac{s_r + s_l}{2},\ \ \omega = S\,\frac{s_r - s_l}{D}$" "\n(measured wheel speeds)",
             color=PRED, fontsize=9, va="top")
    ax1.annotate(r"$\mu^-,\quad \Sigma^- = A\Sigma A^\top + VMV^\top + Q_0$" "\n" r"($M$ grows with $v$ and $\omega$)",
                 (xp - 40, yp + 70), xytext=(-140, 470), color=PRED, fontsize=9,
                 arrowprops=dict(arrowstyle="-", lw=0.8, color=PRED))
    ax1.annotate("camera $z$, noise $R$\n(measured at start-up)", z, xytext=(500, 170), color=CAM, fontsize=9,
                 arrowprops=dict(arrowstyle="-", lw=0.8, color=CAM))
    ax1.annotate(r"update: $\mu = \mu^- + K(z - \mu^-)$" "\n" r"$\Sigma^- \gg R\ \Rightarrow\ K \approx I$:"
                 "\nthe estimate jumps to the camera", (xp + 40, yp - 20), xytext=(430, 450), color=EST,
                 fontsize=9, arrowprops=dict(arrowstyle="-", lw=0.8, color=EST))
    ax1.set_xlim(-160, 720)
    ax1.set_ylim(-200, 540)
    tidy(ax1, "(a) One filter step: predict, then update\n(step and ellipses enlarged)")

    # (b) camera hidden, back, then a kidnapping
    xs = np.linspace(-40, 560, 240)
    truth = np.column_stack([xs, 0.12 * xs + 30 * np.sin(xs / 120)])
    est = truth.copy()
    hidden = (xs > 140) & (xs < 420)
    est[:, 1] += 75 * (np.clip((xs - 140) / 280, 0, 1) * hidden) ** 1.5
    ax2.axvspan(140, 420, color="0.92", zorder=0)
    ax2.text(280, -320, "camera hidden:\nprediction only", ha="center", fontsize=10, color="0.35")
    ax2.plot(truth[:, 0], truth[:, 1], "-", color="0.55", lw=1, zorder=1, label="true path")
    seen = xs <= 140
    ax2.plot(est[seen, 0], est[seen, 1], "-", color=EST, lw=2, zorder=2, label="estimate (camera seen)")
    ax2.plot(est[hidden, 0], est[hidden, 1], "--", color=PRED, lw=2, zorder=2, label="estimate (prediction only)")
    for xc in (10, 80):
        k = np.argmin(abs(xs - xc))
        ax2.plot(*truth[k], "x", color=CAM, ms=7, mew=2, zorder=5)
        ellipse(ax2, est[k], cov_along(0.15, 4, 4), EST)
    for i, xc in enumerate((180, 240, 300, 360, 415)):
        k = np.argmin(abs(xs - xc))
        ellipse(ax2, est[k], cov_along(0.15, 6 + 4 * i, 10 + 8 * i), PRED, lw=1)
    kb = np.argmin(abs(xs - 420))
    ax2.plot(*truth[kb], "x", color=CAM, ms=12, mew=3, zorder=6, label="camera")
    arrow(ax2, est[kb], truth[kb] + [2, 6], colour=EST, lw=2)
    ax2.add_patch(Circle(est[kb], 150, fc="none", ec="k", ls=":", lw=1, zorder=1))
    ax2.text(est[kb][0] + 110, est[kb][1] + 115, "150 mm", fontsize=8, color="0.3")
    ax2.annotate("camera back < 150 mm from the estimate:\nupdate, the estimate jumps back",
                 truth[kb], xytext=(150, -230), fontsize=9, color=EST,
                 arrowprops=dict(arrowstyle="-", lw=0.8, color=EST))
    robot(ax2, *truth[-1], np.arctan2(*(truth[-1] - truth[-6])[::-1]), alpha=0.4)
    kid = np.array([720, -170])
    arrow(ax2, truth[-1] + [60, -40], kid + [0, 90], colour="0.4", lw=1.2, ls="--", rad=-0.35)
    ax2.text(690, 20, "carried\naway", fontsize=9, color="0.4")
    robot(ax2, *kid, np.radians(140))
    ax2.plot(*kid, "x", color=CAM, ms=12, mew=3, zorder=6)
    ax2.annotate("camera > 150 mm from the estimate:\nkidnapping, reset $\\mu = z,\\ \\Sigma = \\Sigma_0$, replan",
                 kid, xytext=(450, -330), fontsize=9, color=CAM,
                 arrowprops=dict(arrowstyle="-", lw=0.8, color=CAM))
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    ax2.set_xlim(-60, 860)
    ax2.set_ylim(-350, 400)
    tidy(ax2, "(b) Camera hidden, camera back, kidnapping\n(95 % ellipses, not to scale)")

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------- motion control
def motion_control_figure(save=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.1, 1]})

    # (a) following the path: turn, cruise, dock, settle
    pad = 70
    obst = np.array([[180, 70], [380, 70], [380, 300], [180, 300]])
    padded = np.array([[180 - pad, 70 - pad], [380 + pad, 70 - pad], [380 + pad, 300 + pad], [180 - pad, 300 + pad]])
    ax1.add_patch(Polygon(obst, fc=OBST, ec="k", lw=1, zorder=1))
    ax1.add_patch(Polygon(padded, fc="none", ec="0.4", ls="--", lw=1, zorder=1))
    ax1.text(280, 185, "obstacle", ha="center", fontsize=9)
    V = np.array([[-200, 0], [450, 0], [600, 420]])
    ax1.plot(V[:, 0], V[:, 1], "-", color="0.25", lw=1.5, zorder=2)
    for i, p in enumerate(V):
        ax1.plot(*p, "o", color="0.25", ms=6, zorder=6)
        ax1.annotate(f"$V_{i}$", p, xytext=((8, -18), (-4, -22), (-38, -4))[i], textcoords="offset points",
                     fontsize=11)
    # corner cutting, what we avoid
    t = np.linspace(0, 1, 40)
    cut = (1 - t)[:, None] ** 2 * [150, 0] + 2 * ((1 - t) * t)[:, None] * [470, 0] + (t ** 2)[:, None] * [530, 230]
    ax1.plot(cut[:, 0], cut[:, 1], ":", color="tab:red", lw=1.8, zorder=2,
             label="rounding the corner: enters the padding")
    ax1.plot([], [], "-", color="0.25", lw=1.5, label="path from global navigation")
    ax1.plot([], [], "--", color="0.4", lw=1, label="padding")
    # cruise and dock on the first segment
    ax1.plot([-200, 450 - 70], [0, 0], "-", color="tab:green", lw=5, alpha=0.5, zorder=2, solid_capstyle="butt")
    ax1.plot([450 - 70, 450], [0, 0], "-", color="tab:orange", lw=5, alpha=0.7, zorder=2, solid_capstyle="butt")
    robot(ax1, -60, 0, 0)
    ax1.text(-140, -125, "CRUISE 60 mm/s", color="tab:green", fontsize=10, weight="bold")
    ax1.annotate("DOCK 20 mm/s\n(last 70 mm)", (415, -8), xytext=(250, -150), color="tab:orange", fontsize=10,
                 weight="bold", arrowprops=dict(arrowstyle="-", lw=0.8, color="tab:orange"))
    # turn on the spot at V1
    th1 = np.degrees(np.arctan2(*(V[2] - V[1])[::-1]))
    ax1.add_patch(Arc(V[1], 120, 120, theta1=0, theta2=th1, color="tab:purple", lw=2, zorder=5))
    end = V[1] + 60 * np.array([np.cos(np.radians(th1)), np.sin(np.radians(th1))])
    arrow(ax1, end + [8, -4], end + [1, 1], colour="tab:purple", lw=2)
    ax1.annotate("TURN on the spot\n" r"$\theta_\mathrm{ref}$ ramps at 0.8 rad/s" "\nthen SETTLE 0.3 s",
                 V[1] + [55, 30], xytext=(560, 40), color="tab:purple", fontsize=10,
                 arrowprops=dict(arrowstyle="-", lw=0.8, color="tab:purple"))
    # arrival at V2: tolerance and belief
    d = (V[2] - V[1]) / np.linalg.norm(V[2] - V[1])
    ax1.add_patch(Circle(V[2], 30, fc="none", ec="k", lw=1, zorder=4))
    ellipse(ax1, V[2] - 8 * d, cov_along(np.arctan2(d[1], d[0]), 6, 4), EST, fill=True, alpha=0.5, zorder=5)
    n = np.array([-d[1], d[0]])
    ax1.plot(*np.array([V[2] - 70 * n, V[2] + 70 * n]).T, "--", color="0.4", lw=1, zorder=3)
    ax1.text(V[2][0] + 75, V[2][1] - 45, "reached:\n$P(\\|p - V_2\\| > 10$ mm$) < 5\\,\\%$\n"
             "(circle enlarged)\nor passed (dashed line)", fontsize=9, color=EST, va="top")
    ax1.legend(loc="upper left", fontsize=8, frameon=False)
    ax1.set_xlim(-230, 860)
    ax1.set_ylim(-230, 500)
    tidy(ax1, "(a) Following the path: turn, then drive straight\n(padding protects only the segments)")

    # (b) line following geometry and resulting path
    v, k1, k2 = 60.0, 0.02, 1.5
    e0, eth0 = 70.0, np.radians(20)
    t, e = line_follow_response(v, (k1, k2), offset=e0, heading=eth0, t_end=12.0)
    x = v * t
    ax2.plot([-60, 760], [0, 0], "-", color="0.25", lw=1.5)
    ax2.text(700, -30, "segment", fontsize=9, color="0.25")
    ax2.plot(x, e, "--", color="tab:green", lw=1.5, zorder=2)
    ax2.text(300, 40, "resulting path: $\\zeta = 0.68$, ≈ 5 % overshoot", color="tab:green", fontsize=9)
    robot(ax2, 0, e0, eth0)
    ax2.annotate("", (0, 0), (0, e0), arrowprops=dict(arrowstyle="<->", color="tab:red", lw=1.5))
    ax2.text(-62, e0 / 2 - 8, "$e_y$", color="tab:red", fontsize=13)
    ax2.plot([0, 170], [e0, e0], "--", color="0.5", lw=1)
    ax2.text(178, e0 - 5, r"$\theta_\mathrm{seg}$", color="0.4", fontsize=11)
    tip = np.array([170 * np.cos(eth0), e0 + 170 * np.sin(eth0)])
    arrow(ax2, (0, e0), tip, colour="k", lw=1.8)
    ax2.text(tip[0] + 5, tip[1], r"$\theta$", fontsize=12)
    ax2.add_patch(Arc((0, e0), 230, 230, theta1=0, theta2=np.degrees(eth0), color="tab:purple", lw=1.5))
    ax2.text(122, e0 + 15, r"$e_\theta$", color="tab:purple", fontsize=12)
    ax2.add_patch(Arc((0, e0), 190, 190, theta1=-40, theta2=-5, color="tab:blue", lw=2))
    arrow(ax2, (95 * np.cos(np.radians(-30)), e0 + 95 * np.sin(np.radians(-30))),
          (95 * np.cos(np.radians(-40)), e0 + 95 * np.sin(np.radians(-40))), colour="tab:blue", lw=2)
    ax2.text(60, -45, r"$\omega = -k_1 e_y - k_2 e_\theta$", color="tab:blue", fontsize=12)
    ax2.text(300, 300,
             r"$\dot e_y = v \sin e_\theta \approx v\,e_\theta, \quad \dot e_\theta = \omega$" "\n"
             r"$\Rightarrow\ \ddot e_y + k_2 \dot e_y + k_1 v\, e_y = 0$" "\n"
             r"$\omega_n = \sqrt{k_1 v} = 1.1$ rad/s,  $\zeta = \frac{k_2}{2\sqrt{k_1 v}} = 0.68$" "\n"
             r"$k_1 v$ = const: same poles at 60 and 20 mm/s",
             fontsize=10, va="top", bbox=dict(fc="white", ec="0.7"))
    ax2.set_xlim(-90, 780)
    ax2.set_ylim(-90, 310)
    tidy(ax2, "(b) Following a segment (CRUISE and DOCK)")

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    filtering_figure(ROOT / "images" / "filtering.png")
    motion_control_figure(ROOT / "images" / "motion_control.png")
    print("saved images/filtering.png and images/motion_control.png")
