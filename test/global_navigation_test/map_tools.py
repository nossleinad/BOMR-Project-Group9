"""Random maps, path checks and drawing, shared by the global navigation tests.

Same conventions as the project (config.py): millimetres, origin at the bottom-left corner,
obstacles = list of obstacles, each a list of (x, y) corners in order around the shape.
"""
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

ROOT = Path(__file__).resolve().parents[2]   # repository root
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

MAP_SIZE = config.MAP_SIZE
MIN_GAP = 60            # mm between two random obstacles (< 2 * padding: some padded ones merge)
MIN_START_GOAL = 400    # mm between start and goal
CHECK_TOL = 1e-2        # mm, a path may touch the border of the free space but not go inside
MIN_ANGLE_DEG = 40      # no corner sharper than this, like the obstacles we cut


def corner_angles(corners):
    """Interior angle at each corner of a convex polygon, in degrees."""
    p = np.asarray(corners, dtype=float)
    a, b = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
    with np.errstate(invalid="ignore", divide="ignore"):          # repeated corner -> NaN
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def random_obstacle(rng, map_size=MAP_SIZE):
    """Random convex polygon, 3 to 7 corners, about 150 x 200 mm like the obstacles on our map.
    Corners at random angles on an ellipse, none sharper than MIN_ANGLE_DEG (checked in random_obstacles)."""
    n = rng.integers(3, 8)
    angles = np.sort(rng.uniform(0, 2 * np.pi, n))
    half_size = rng.uniform([55, 75], [100, 130])          # mm, half width and half length
    corners = np.column_stack([np.cos(angles), np.sin(angles)]) * half_size
    a = rng.uniform(0, np.pi)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    corners = corners @ rotation.T + rng.uniform([0, 0], map_size)
    return [tuple(c) for c in corners.round(1)]


def random_obstacles(rng, n_obstacles, map_size=MAP_SIZE):
    """n random obstacles inside the map, at least MIN_GAP from each other."""
    inside = box(0, 0, *map_size)
    obstacles = []
    while len(obstacles) < n_obstacles:
        poly = Polygon(random_obstacle(rng, map_size))
        if poly.area < 8000 or not inside.contains(poly):   # no needle-thin shapes (ours are ~150 x 200 mm)
            continue
        if not (corner_angles(list(poly.exterior.coords)[:-1]) >= MIN_ANGLE_DEG).all():   # NaN (repeated corner) fails too
            continue
        if all(poly.distance(Polygon(o)) > MIN_GAP for o in obstacles):
            obstacles.append(list(poly.exterior.coords)[:-1])
    return obstacles


def random_point_in(rng, region):
    x_min, y_min, x_max, y_max = region.bounds
    while True:
        p = Point(rng.uniform(x_min, x_max), rng.uniform(y_min, y_max))
        if region.contains(p):
            return (round(p.x, 1), round(p.y, 1))


def random_map(seed, free_space_of):
    """Obstacles, start and goal. Start and goal are drawn in the biggest piece of the free space
    given by free_space_of(obstacles), so a path exists. Returns None if no such pair is found."""
    rng = np.random.default_rng(seed)
    obstacles = random_obstacles(rng, rng.integers(3, 6))
    pieces = polygons_of(free_space_of(obstacles))
    if not pieces:
        return None
    region = max(pieces, key=lambda p: p.area)
    for _ in range(200):
        start, goal = random_point_in(rng, region), random_point_in(rng, region)
        if np.hypot(goal[0] - start[0], goal[1] - start[1]) > MIN_START_GOAL:
            return obstacles, start, goal
    return None


def polygons_of(geometry):
    if geometry.is_empty:
        return []
    return list(getattr(geometry, "geoms", [geometry]))


def path_length(path):
    return float(sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[:-1], path[1:])))


def path_is_free(path, free_space):
    """True if every segment of the path stays in the free space."""
    free = free_space.buffer(CHECK_TOL)
    return all(free.covers(LineString([a, b])) for a, b in zip(path[:-1], path[1:]))


def worst_intrusion(path, blocked):
    """Longest piece of the path that lies strictly inside a padded obstacle (mm)."""
    inner = blocked.buffer(-CHECK_TOL)
    return max((LineString([a, b]).intersection(inner).length for a, b in zip(path[:-1], path[1:])),
               default=0.0)


def draw_map(ax, obstacles, blocked, start, goal, paths=(), title=""):
    """paths = list of (path, colour, label)."""
    w, h = MAP_SIZE
    ax.plot([0, w, w, 0, 0], [0, 0, h, h, 0], color="0.2", lw=1.5)
    for poly in polygons_of(blocked):
        xs, ys = poly.exterior.xy
        ax.fill(xs, ys, color="#f2b8b5", alpha=0.55, lw=0)
        ax.plot(xs, ys, color="#c0392b", lw=0.8, ls="--")
        for hole in poly.interiors:
            ax.fill(*hole.xy, color="white", lw=0)
    for o in obstacles:
        ax.fill(*zip(*o), color="#2f7d32", lw=0)
    for path, colour, label in paths:
        if path:
            xs, ys = zip(*path)
            ax.plot(xs, ys, "-o", color=colour, lw=2, ms=3, label=label, zorder=4)
    ax.plot(*start, "o", color="#1f4e9c", ms=9, zorder=5)
    ax.plot(*goal, "*", color="#d4a017", ms=15, mec="k", mew=0.6, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlim(-30, w + 30)
    ax.set_ylim(-30, h + 30)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
