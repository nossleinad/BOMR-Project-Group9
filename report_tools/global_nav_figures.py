# Figures of the global navigation section of the report.
import math

import matplotlib.pyplot as plt
from shapely.geometry import Polygon

import config
import global_nav_lib

EXAMPLE_OBSTACLES = [[(200, 260), (340, 240), (360, 410), (220, 430)],
                     [(610, 430), (750, 400), (780, 570), (640, 600)],
                     [(600, 60), (780, 90), (690, 190)]]


# Left: plan on a simulated map (obstacles, padding, library graph, path). Right: the real map.
def simulation_and_real(real_image="images/global_nav_real_map.png", obstacles=EXAMPLE_OBSTACLES,
                        start=(70, 90), goal=(990, 640)):
    path, padded, edges = global_nav_lib.plan_path(obstacles, start, goal, config.PADDING_MM,
                                                   config.MAP_SIZE, config.WALL_PADDING_MM)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 5.2))
    w, h = config.MAP_SIZE
    ax.plot([0, w, w, 0, 0], [0, 0, h, h, 0], color="0.2")
    for a, b in edges:
        ax.plot(*zip(a, b), color="0.8", lw=0.7, zorder=1)
    for p in padded:
        ax.fill(*zip(*p), color="#f2b8b5", alpha=0.6, zorder=2)
    for o in obstacles:
        ax.fill(*zip(*o), color="#2f7d32", zorder=3)
    ax.plot(*zip(*path), "-o", color="#1f77b4", lw=2.5, zorder=4)
    ax.plot(*start, "o", ms=10, color="#1f4e9c", zorder=5)
    ax.plot(*goal, "*", ms=16, color="#d4a017", mec="k", zorder=5)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(f"Simulation: padding (red), library graph (grey), path of {len(path)} waypoints",
                 fontsize=10)
    bx.imshow(plt.imread(real_image))
    bx.axis("off")
    bx.set_title("Real map: obstacles (magenta), padding (cyan), path (blue)", fontsize=10)
    fig.tight_layout()
    return fig


# Exact buffer, mitre limit 1 and mitre limit 10 on one triangle.
def padding_options(padding=config.PADDING_MM):
    obstacle = Polygon([(0, 0), (160, 0), (40, 120)])   # corners of 72, 45 and 63 degrees
    options = [("exact buffer", obstacle.buffer(padding)),
               ("mitre limit 1 (ours)", obstacle.buffer(padding, join_style="mitre", mitre_limit=1)),
               ("mitre limit 10", obstacle.buffer(padding, join_style="mitre", mitre_limit=10))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (title, shape) in zip(axes, options):
        ax.fill(*shape.exterior.xy, color="#f2b8b5", ec="#c0392b")
        ax.plot(*shape.exterior.xy, ".", color="#c0392b", ms=4)
        for x, y in obstacle.exterior.coords[:-1]:
            ax.add_patch(plt.Circle((x, y), padding, fill=False, ls=":", color="0.4"))
        ax.fill(*obstacle.exterior.xy, color="#2f7d32")
        ax.set_title(f"{title}: {len(shape.exterior.coords) - 1} corners", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-250, 650)
        ax.set_ylim(-200, 450)
        ax.axis("off")
    return fig


# Which corners can be on a shortest path: a convex obstacle corner can, a notch or a map corner cannot.
def extremity_examples():
    from matplotlib.patches import Arc
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    def angle_arc(ax, corner, start_deg, span_deg, colour):
        ax.add_patch(Arc(corner, 0.9, 0.9, theta1=start_deg, theta2=start_deg + span_deg,
                         color=colour, lw=2))
        mid = math.radians(start_deg + span_deg / 2)
        ax.text(corner[0] + 0.75 * math.cos(mid), corner[1] + 0.75 * math.sin(mid),
                f"{span_deg}°", color=colour, ha="center", va="center", fontsize=10, weight="bold")

    def ends(ax, a, b):
        ax.plot(*a, "o", ms=9, color="#1f4e9c", zorder=5)
        ax.plot(*b, "*", ms=15, color="#d4a017", mec="k", zorder=5)

    # 1. convex corners of an obstacle: the tight path wraps around them
    ax = axes[0]
    ax.fill([2, 4, 4, 2], [0, 0, 2.5, 2.5], color="#f2b8b5")
    a, b = (0.5, 0.5), (5.5, 0.5)
    ax.plot([a[0], 2, 4, b[0]], [a[1], 2.5, 2.5, b[1]], "-", color="#1f77b4", lw=2.5)
    for c, start in [((2, 2.5), 0), ((4, 2.5), -90)]:
        angle_arc(ax, c, start, 270, "#2ca02c")
        ax.plot(*c, "o", ms=8, color="#2ca02c", zorder=6)
    ends(ax, a, b)
    ax.set_title("Extremity: more than 180° free around it,\nthe shortest path bends on it", fontsize=10)

    # 2. notch between two merged paddings: a path through it can always be cut short
    ax = axes[1]
    ax.fill([1, 5, 5, 2.4, 2.4, 1], [0, 0, 1.2, 1.2, 3.5, 3.5], color="#f2b8b5")
    a, b = (3.0, 3.4), (5.6, 1.9)
    notch = (2.4, 1.2)
    ax.plot([a[0], notch[0], b[0]], [a[1], notch[1], b[1]], "--", color="#d62728", lw=2)
    ax.plot([a[0], b[0]], [a[1], b[1]], "-", color="#1f77b4", lw=2.5)
    angle_arc(ax, notch, 0, 90, "#d62728")
    ax.plot(*notch, "x", ms=10, mew=2.5, color="#d62728", zorder=6)
    ends(ax, a, b)
    ax.set_title("Notch where two paddings merge: only 90° free,\nthe straight line is always shorter", fontsize=10)

    # 3. corner of the map: same reason
    ax = axes[2]
    ax.plot([0, 6, 6], [0, 0, 3.6], color="0.2", lw=2.5)
    a, b = (2.6, 0.6), (5.4, 2.8)
    corner = (6, 0)
    ax.plot([a[0], corner[0], b[0]], [a[1], corner[1], b[1]], "--", color="#d62728", lw=2)
    ax.plot([a[0], b[0]], [a[1], b[1]], "-", color="#1f77b4", lw=2.5)
    angle_arc(ax, corner, 90, 90, "#d62728")
    ax.plot(*corner, "x", ms=10, mew=2.5, color="#d62728", zorder=6)
    ends(ax, a, b)
    ax.set_title("Corner of the map: only 90° free,\nnever on a shortest path", fontsize=10)

    for ax in axes:
        ax.set_xlim(0, 6.4)
        ax.set_ylim(-0.3, 3.9)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    return fig
