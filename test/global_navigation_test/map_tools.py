# Random maps like ours, path checks and drawing, shared by the global navigation tests (mm).
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

MAP_SIZE = config.MAP_SIZE
MIN_GAP = 60            # mm between obstacles, < 2 * padding so some padded ones merge
MIN_START_GOAL = 400    # mm
CHECK_TOL = 1e-2        # mm, a path may touch the free space border but not enter
MIN_ANGLE_DEG = 40      # sharpest corner allowed


# Interior angle at each corner, in degrees (NaN for a repeated corner).
def corner_angles(corners):
    p = np.asarray(corners, dtype=float)
    a, b = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


# Convex polygon of 3 to 7 corners on an ellipse, about 150 x 200 mm.
def random_obstacle(rng, map_size=MAP_SIZE):
    n = rng.integers(3, 8)
    angles = np.sort(rng.uniform(0, 2 * np.pi, n))
    half_size = rng.uniform([55, 75], [100, 130])
    corners = np.column_stack([np.cos(angles), np.sin(angles)]) * half_size
    a = rng.uniform(0, np.pi)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    corners = corners @ rotation.T + rng.uniform([0, 0], map_size)
    return [tuple(c) for c in corners.round(1)]


def random_obstacles(rng, n_obstacles, map_size=MAP_SIZE):
    inside = box(0, 0, *map_size)
    obstacles = []
    while len(obstacles) < n_obstacles:
        poly = Polygon(random_obstacle(rng, map_size))
        if poly.area < 8000 or not inside.contains(poly):
            continue
        if not (corner_angles(list(poly.exterior.coords)[:-1]) >= MIN_ANGLE_DEG).all():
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


# (obstacles, start, goal) with start and goal in the largest free piece, or None.
def random_map(seed, free_space_of):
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
    free = free_space.buffer(CHECK_TOL)
    return all(free.covers(LineString([a, b])) for a, b in zip(path[:-1], path[1:]))


# paths: list of (path, colour, label)
def draw_map(ax, obstacles, blocked, start, goal, paths=(), title=""):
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
