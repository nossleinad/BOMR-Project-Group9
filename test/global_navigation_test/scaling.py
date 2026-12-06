"""How the planning time grows with the size of the map: our own planner against the library.

The map keeps the density of ours (about 4 obstacles on 1070 x 725 mm) and grows with the number
of obstacles k: both sides are multiplied by sqrt(k / 4). For each k, a few random maps:
    own planner : all corners of the free space are nodes, every pair is tested (n (n - 1) / 2 tests)
    library     : store() builds the reduced graph once, find_shortest_path() answers one query
Nodes, edges and times are saved, and the slope of log(time) against log(n) gives the exponent.

    python scaling.py            # k = 4 ... 128, 3 maps each (a few minutes)
"""
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Point
from shapely.geometry.polygon import orient
from extremitypathfinder import PolygonEnvironment

import map_tools as mt
import own_planner
import config
import global_nav_lib

OUT = Path(__file__).parent / "results"
PADDING, WALL = config.PADDING_MM, config.WALL_PADDING_MM
KS = [4, 8, 16, 32, 64, 128]
MAPS_PER_K = 3
QUERIES = 20        # queries answered by the same library graph (start and goal drawn again)


def scaled_map(seed, k):
    s = math.sqrt(k / 4)
    size = (config.MAP_SIZE[0] * s, config.MAP_SIZE[1] * s)
    rng = np.random.default_rng(seed)
    obstacles = mt.random_obstacles(rng, k, size)
    free = global_nav_lib.pad_obstacles(obstacles, PADDING, size, WALL)[1]
    region = max(mt.polygons_of(free), key=lambda p: p.area)
    points = [mt.random_point_in(rng, region) for _ in range(2 * QUERIES)]
    return obstacles, size, region, points


def run(seed, k):
    obstacles, size, region, points = scaled_map(seed, k)
    start, goal = points[0], points[1]

    t = time.perf_counter()
    own_path, _, free = own_planner.plan_path(obstacles, start, goal, PADDING, size, WALL)
    t_own = time.perf_counter() - t
    n_own = 2 + sum(len(r.coords) - 1 for p in mt.polygons_of(free) for r in [p.exterior, *p.interiors])

    t = time.perf_counter()
    blocked, free = global_nav_lib.pad_obstacles(obstacles, PADDING, size, WALL)
    region = orient([p for p in mt.polygons_of(free) if p.buffer(1e-3).covers(Point(start))][0], 1.0)
    env = PolygonEnvironment()
    env.store(list(region.exterior.coords)[:-1], [list(h.coords)[:-1] for h in region.interiors])
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    lib_path, _ = env.find_shortest_path(start, goal)
    t_query = time.perf_counter() - t
    t = time.perf_counter()
    for a, b in zip(points[2::2], points[3::2]):
        env.find_shortest_path(a, b)
    t_more = (time.perf_counter() - t) / (QUERIES - 1)

    n_vertices = len(env.coords)
    return {"k": k, "seed": seed, "map_mm": [round(size[0]), round(size[1])],
            "vertices": n_vertices, "own_nodes": n_own, "extremities": len(env.extremity_indices),
            "library_edges": env.graph.number_of_edges(),
            "t_own_s": t_own, "t_lib_build_s": t_build, "t_lib_query_s": t_query,
            "t_lib_next_queries_s": t_more,
            "same_length": (own_path is None) == (not lib_path) and
                           (own_path is None or abs(mt.path_length(own_path) - mt.path_length(lib_path)) < 0.5)}


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main():
    rows = []
    for k in KS:
        for seed in range(1, MAPS_PER_K + 1):
            r = run(seed, k)
            rows.append(r)
            print(f"k={k:4d} n={r['own_nodes']:5d} own {r['t_own_s']:8.3f} s  "
                  f"library build {r['t_lib_build_s']:7.3f} s query {r['t_lib_query_s']:6.3f} s", flush=True)
    mean = lambda key, k: float(np.mean([r[key] for r in rows if r["k"] == k]))
    table = [{key: mean(key, k) for key in ["own_nodes", "extremities", "library_edges", "t_own_s",
                                             "t_lib_build_s", "t_lib_query_s", "t_lib_next_queries_s"]} | {"k": k}
             for k in KS]
    n = [t["own_nodes"] for t in table]
    summary = {
        "maps_per_k": MAPS_PER_K, "numba": False,
        "table": table,
        "all_same_length": all(r["same_length"] for r in rows),
        "exponent_own": slope(n, [t["t_own_s"] for t in table]),
        "exponent_library_build": slope(n, [t["t_lib_build_s"] for t in table]),
        "exponent_library_query": slope(n, [t["t_lib_query_s"] for t in table]),
        "rows": rows,
    }
    (OUT / "scaling_summary.json").write_text(json.dumps(summary, indent=2))
    plot(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


def plot(summary):
    t = summary["table"]
    n = np.array([x["own_nodes"] for x in t])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.loglog(n, [x["t_own_s"] * 1e3 for x in t], "o-", color="#1f77b4",
              label=f"own planner, ~n^{summary['exponent_own']:.1f}")
    ax.loglog(n, [(x["t_lib_build_s"] + x["t_lib_query_s"]) * 1e3 for x in t], "o-", color="#d62728",
              label=f"library, build + 1 query, ~n^{summary['exponent_library_build']:.1f}")
    ax.loglog(n, [x["t_lib_next_queries_s"] * 1e3 for x in t], "s--", color="#d62728", alpha=0.6,
              label="library, each next query")
    for x in t:
        ax.annotate(f"k={x['k']}", (x["own_nodes"], x["t_own_s"] * 1e3), textcoords="offset points",
                    xytext=(-10, 8), fontsize=8)
    ax.axvspan(n[0] * 0.8, n[0] * 1.25, color="0.9", zorder=0)
    ax.text(n[0], ax.get_ylim()[1] * 0.5, "our map", fontsize=8, ha="center")
    ax.set_xlabel("corners of the free space n")
    ax.set_ylabel("time [ms]")
    ax.set_title("Planning time against map size (k obstacles)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.loglog(n, n * (n - 1) / 2, "o-", color="#1f77b4", label="pairs tested by our planner, n(n-1)/2")
    ax.loglog(n, [x["extremities"] for x in t], "^-", color="#d62728", label="library nodes (extremities)")
    ax.loglog(n, [x["library_edges"] for x in t], "o-", color="#d62728", alpha=0.6, label="library graph edges")
    ax.loglog(n, n, ":", color="0.5", label="n")
    ax.set_xlabel("corners of the free space n")
    ax.set_title("Size of the work")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "scaling.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        KS = [int(a) for a in sys.argv[1:]]
    main()
