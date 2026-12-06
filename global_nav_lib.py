# Global navigation: shortest path around the padded obstacles (shapely + extremitypathfinder).
from extremitypathfinder import PolygonEnvironment
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

EPS = 1e-3          # mm, a point on the border of the free space counts as inside
MITRE_LIMIT = 1.0   # corners cut flat at `padding`, tangent to the exact rounded padding


# Grown obstacles and free space of the robot centre (wall_padding None -> same as padding).
def pad_obstacles(obstacles, padding, map_size, wall_padding=None):
    if wall_padding is None:
        wall_padding = padding
    grown = [Polygon(o).buffer(padding, join_style='mitre', mitre_limit=MITRE_LIMIT)
             for o in obstacles if len(o) >= 3]
    blocked = unary_union(grown)
    workspace = box(wall_padding, wall_padding,
                    map_size[0] - wall_padding, map_size[1] - wall_padding)
    return blocked, workspace.difference(blocked)


def polygons_of(geometry):
    return list(getattr(geometry, "geoms", [geometry]))


# Returns (waypoints from start to goal or None, padded obstacles, graph edges), all in mm.
def plan_path(obstacles, start, goal, padding, map_size, wall_padding=None):
    blocked, free_space = pad_obstacles(obstacles, padding, map_size, wall_padding)
    padded = [list(p.exterior.coords)[:-1] for p in polygons_of(blocked)]
    start, goal = tuple(map(float, start)), tuple(map(float, goal))

    # the free space can be in several pieces: keep the robot's one
    region = [p for p in polygons_of(free_space) if p.buffer(EPS).covers(Point(start))]
    if not region:
        print("[global nav] the start is inside a padded obstacle or outside the map")
        return None, padded, []
    region = region[0]
    if not free_space.buffer(EPS).covers(Point(goal)):
        print("[global nav] the goal is inside a padded obstacle or outside the map")
        return None, padded, []
    if not region.buffer(EPS).covers(Point(goal)):
        print("[global nav] the goal cannot be reached from the start (blocked by obstacles)")
        return None, padded, []

    # the library wants the outline counter-clockwise and the holes clockwise
    region = orient(region, sign=1.0)
    environment = PolygonEnvironment()
    environment.store(list(region.exterior.coords)[:-1],
                      [list(hole.coords)[:-1] for hole in region.interiors])
    path, _ = environment.find_shortest_path(start, goal)

    coords = environment.coords
    edges = [(tuple(coords[i]), tuple(coords[j])) for i, j in environment.graph.edges]
    path = [(float(x), float(y)) for x, y in path] if path else None
    return path, padded, edges
