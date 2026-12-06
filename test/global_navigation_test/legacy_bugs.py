# The two older libraries we tried: pyvisgraph (path slides under obstacles cut at the border)
# and extremitypathfinder 3.0.0 (path through an obstacle on ORIGINAL_CASE). 2.8.0 is pinned.
# Needs the old versions, so run it in a throwaway environment, never the project one:
#   conda create -p legacy_env -c conda-forge python=3.12 numpy shapely=2.2.0 matplotlib networkx pip
#   legacy_env/python -m pip install pyvisgraph tqdm extremitypathfinder==3.0.0
#   legacy_env/python legacy_bugs.py
import json
import sys
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Point, box
from shapely.geometry.polygon import orient

import map_tools as mt
import own_planner
import config
from global_nav_lib import MITRE_LIMIT

OUT = Path(__file__).parent / "results" / "legacy"
PADDING, WALL = config.PADDING_MM, config.WALL_PADDING_MM
LIMIT = MITRE_LIMIT
N_SHOWN = 3

# First map on which 3.0.0 failed (old generator, walls padded too).
ORIGINAL_CASE = {
    "map_size": (1189, 841), "padding": 100, "wall_padding": 100, "mitre_limit": 1.0,
    "obstacles": [[(286.8, 532.9), (241.0, 390.1), (336.5, 416.2), (382.3, 559.0)],
                  [(509.7, 451.4), (545.3, 364.6), (729.7, 383.5), (694.2, 470.3)],
                  [(970.8, 241.6), (921.1, 240.5), (900.2, 200.5), (924.0, 151.7), (974.4, 131.0),
                   (1013.7, 153.8), (1012.1, 203.1)],
                  [(892.9, 602.5), (836.6, 563.7), (829.2, 495.7), (876.2, 449.8), (942.3, 460.4),
                   (977.7, 519.6), (955.7, 582.8)]],
    "start": (792.8, 704.9), "goal": (660.3, 168.8)}


def free_space_of(obstacles):
    return own_planner.pad(obstacles, PADDING, mt.MAP_SIZE, WALL, LIMIT)[1]


# Our first approach: padded obstacles cut at the map border, given to pyvisgraph.
def pyvisgraph_path(blocked, start, goal):
    import pyvisgraph as vg
    w, h = mt.MAP_SIZE
    parts = mt.polygons_of(blocked.intersection(box(WALL, WALL, w - WALL, h - WALL)))
    polygons = [[vg.Point(x, y) for x, y in p.exterior.coords[:-1]] for p in parts if p.area > 0]
    graph = vg.VisGraph()
    graph.build(polygons, workers=1, status=False)
    try:
        path = graph.shortest_path(vg.Point(*start), vg.Point(*goal))
    except KeyError:
        return None
    return [(p.x, p.y) for p in path]


# Same call as global_nav_lib.plan_path, with the 3.0.0 constructor.
def epf3_path(free, start, goal):
    from extremitypathfinder import PolygonEnvironment
    region = [p for p in mt.polygons_of(free) if p.buffer(1e-3).covers(Point(start))][0]
    region = orient(region, 1.0)
    env = PolygonEnvironment(list(region.exterior.coords)[:-1],
                             [list(h.coords)[:-1] for h in region.interiors])
    path, _ = env.find_shortest_path(start, goal)
    return [tuple(map(float, p)) for p in path] if path else None


# Counts the maps where each old library enters an obstacle, and draws the first ones.
def main(n_maps=1000):
    assert version("extremitypathfinder").startswith("3."), "run this in the throwaway environment"
    OUT.mkdir(parents=True, exist_ok=True)
    bad = {"pyvisgraph": [], "extremitypathfinder 3.0.0": []}
    n, seed = 0, 0
    while n < n_maps:
        seed += 1
        m = mt.random_map(seed, free_space_of)
        if m is None:
            continue
        n += 1
        obstacles, start, goal = m
        own, blocked, free = own_planner.plan_path(obstacles, start, goal, PADDING, mt.MAP_SIZE, WALL, LIMIT)
        if own is None:
            continue
        for name, path in [("pyvisgraph", pyvisgraph_path(blocked, start, goal)),
                           ("extremitypathfinder 3.0.0", epf3_path(free, start, goal))]:
            if path is None or not mt.path_is_free(path, free):
                bad[name].append(seed)

    summary = {"maps": n_maps, "versions": {"pyvisgraph": version("pyvisgraph"),
                                            "extremitypathfinder": version("extremitypathfinder")},
               **{f"{k}: path enters an obstacle or is missing": len(v) for k, v in bad.items()},
               **{f"{k}: seeds": v for k, v in bad.items()}}
    (OUT / "legacy_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    for name, seeds in bad.items():
        shown = seeds[:N_SHOWN]
        if not shown:
            continue
        fig, axes = plt.subplots(1, len(shown), figsize=(5.2 * len(shown), 3.8), squeeze=False)
        for ax, s in zip(axes[0], shown):
            obstacles, start, goal = mt.random_map(s, free_space_of)
            own, blocked, free = own_planner.plan_path(obstacles, start, goal, PADDING, mt.MAP_SIZE,
                                                       WALL, LIMIT)
            old = pyvisgraph_path(blocked, start, goal) if name == "pyvisgraph" else epf3_path(free, start, goal)
            mt.draw_map(ax, obstacles, blocked, start, goal,
                        [(own, "#1f77b4", "from-scratch planner"), (old, "#d62728", name)], f"seed {s}")
        axes[0][0].legend(loc="lower left", fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(OUT / f"{name.replace(' ', '_')}.png", dpi=120)
        plt.close(fig)


def original_case():
    c = ORIGINAL_CASE
    own, blocked, free = own_planner.plan_path(c["obstacles"], c["start"], c["goal"], c["padding"],
                                               c["map_size"], c["wall_padding"], c["mitre_limit"])
    old = epf3_path(free, c["start"], c["goal"])
    print("original case, 3.0.0 path inside the free space:", mt.path_is_free(old, free))
    saved = mt.MAP_SIZE
    mt.MAP_SIZE = c["map_size"]    # used by draw_map
    fig, ax = plt.subplots(figsize=(7, 5))
    mt.draw_map(ax, c["obstacles"], blocked, c["start"], c["goal"],
                [(own, "#1f77b4", f"from-scratch planner, {mt.path_length(own):.0f} mm"),
                 (old, "#d62728", f"extremitypathfinder 3.0.0, {mt.path_length(old):.0f} mm")],
                "map on which 3.0.0 failed (2.8.0 gives the blue path)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "extremitypathfinder_3.0.0_original_case.png", dpi=120)
    plt.close(fig)
    mt.MAP_SIZE = saved


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
    original_case()
