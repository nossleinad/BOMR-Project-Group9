"""Our own planner, written before choosing the library, used as a reference to validate it.

Same padding as global_nav_lib.py (shapely), then our own visibility graph and A*, written like
the A* of the course exercise (session 5): came_from, g_costs, open_set with heapq.
The graph keeps every corner of the free space and links every pair of corners that see each
other, so it is bigger than the library's graph but simple to check by hand.
"""
from heapq import heappush, heappop

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

from map_tools import polygons_of
from global_nav_lib import MITRE_LIMIT

EPS = 1e-3  # mm


def pad(obstacles, padding, map_size, wall_padding=0, mitre_limit=MITRE_LIMIT):
    """Same recipe as global_nav_lib.pad_obstacles, with the mitre limit as a parameter."""
    obstacles = [o for o in obstacles if len(o) >= 3]
    grown = [Polygon(o).buffer(padding, join_style="mitre", mitre_limit=mitre_limit) for o in obstacles]
    blocked = unary_union(grown)
    workspace = box(wall_padding, wall_padding, map_size[0] - wall_padding, map_size[1] - wall_padding)
    return blocked, workspace.difference(blocked)


def visibility_graph(nodes, free_space):
    free = prep(free_space.buffer(EPS))
    graph = {n: [] for n in nodes}
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            if free.covers(LineString([a, b])):
                d = float(np.hypot(b[0] - a[0], b[1] - a[1]))
                graph[a].append((b, d))
                graph[b].append((a, d))
    return graph


def heuristic(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def a_star(graph, S, G):
    came_from = {}
    g_costs = {S: 0.0}
    explored = set()
    open_set = [(heuristic(S, G), 0.0, S)]
    while open_set:
        _, g, current = heappop(open_set)
        if current in explored:
            continue
        explored.add(current)
        if current == G:
            break
        for neighbor, d in graph[current]:
            tentative = g + d
            if neighbor not in g_costs or tentative < g_costs[neighbor]:
                g_costs[neighbor] = tentative
                came_from[neighbor] = current
                heappush(open_set, (tentative + heuristic(neighbor, G), tentative, neighbor))
    if G not in explored:
        return None
    path = [G]
    while path[-1] != S:
        path.append(came_from[path[-1]])
    return path[::-1]


def plan_path(obstacles, start, goal, padding, map_size, wall_padding=0, mitre_limit=MITRE_LIMIT):
    """Same outputs as global_nav_lib.plan_path: (path or None, blocked geometry, free space)."""
    blocked, free_space = pad(obstacles, padding, map_size, wall_padding, mitre_limit)
    start, goal = tuple(map(float, start)), tuple(map(float, goal))
    free_tol = free_space.buffer(EPS)
    if not (free_tol.covers(Point(start)) and free_tol.covers(Point(goal))):
        return None, blocked, free_space
    corners = []
    for poly in polygons_of(free_space):
        for ring in [poly.exterior, *poly.interiors]:
            corners += [tuple(c) for c in ring.coords[:-1]]
    graph = visibility_graph([start, goal] + corners, free_space)
    return a_star(graph, start, goal), blocked, free_space
