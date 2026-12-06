# Figures and counts of how extremitypathfinder works, drawn with its own functions.
# python library_internals.py [n_maps]   (default 1000, results in results/internals/)
import heapq
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge
from shapely.geometry import Point
from shapely.geometry.polygon import orient
from extremitypathfinder import PolygonEnvironment, utils
from extremitypathfinder.utils_numba import _compute_repr_n_dist

import map_tools as mt
import own_planner
import config
import global_nav_lib

OUT = Path(__file__).parent / "results" / "internals"
PADDING, WALL = config.PADDING_MM, config.WALL_PADDING_MM
COLOURS = {"visible": "#2ca02c", "hidden": "#d62728", "behind": "0.6", "in front": "#ff7f0e"}


def free_space_of(obstacles):
    return global_nav_lib.pad_obstacles(obstacles, PADDING, mt.MAP_SIZE, WALL)[1]


# Same steps as global_nav_lib.plan_path, keeping the library object.
def environment(obstacles, start):
    blocked, free = global_nav_lib.pad_obstacles(obstacles, PADDING, mt.MAP_SIZE, WALL)
    region = orient([p for p in mt.polygons_of(free) if p.buffer(1e-3).covers(Point(start))][0], 1.0)
    env = PolygonEnvironment()
    env.store(list(region.exterior.coords)[:-1], [list(h.coords)[:-1] for h in region.interiors])
    return env, blocked, region


def own_graph(region):
    corners = [tuple(c) for r in [region.exterior, *region.interiors] for c in r.coords[:-1]]
    graph = own_planner.visibility_graph(corners, region)
    edges = {tuple(sorted((a, b))) for a in graph for b, _ in graph[a]}
    return corners, edges


# The other extremities seen from `origin`, split as the library's compute_graph does.
def sweep_classes(env, origin):
    reprs = env.reprs_n_distances[origin][0]
    dists = env.reprs_n_distances[origin][1]
    others = {int(i) for i in env.extremity_indices if i != origin and dists[i] > 0}
    n1, n2 = utils.get_neighbour_idxs(origin, env.vertex_edge_idxs, env.edge_vertex_idxs)
    behind = utils._find_within_range(reprs[n1], reprs[n2], set(others), True, False, reprs)
    in_front, visible = utils._find_visible_and_in_front(
        origin, env.nr_edges, env.coords, set(others), set(others), env.extremity_mask,
        dists, reprs, env.vertex_edge_idxs, env.edge_vertex_idxs)
    hidden = others - behind - in_front - visible
    return {"visible": visible, "hidden": hidden, "behind": behind, "in front": in_front}, (n1, n2)


# A* (heuristic=True) or Dijkstra on the library graph: (path, nodes opened).
def search_counts(graph, start, goal, coords, heuristic=True):
    h = (lambda i: math.dist(coords[i], coords[goal])) if heuristic else (lambda i: 0.0)
    g, came, opened, heap = {start: 0.0}, {}, [], [(h(start), 0.0, start)]
    done = set()
    while heap:
        _, d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        opened.append(u)
        if u == goal:
            break
        for v in graph.neighbors(u):
            nd = d + graph[u][v]["weight"]
            if nd < g.get(v, math.inf):
                g[v], came[v] = nd, u
                heapq.heappush(heap, (nd + h(v), nd, v))
    path = [goal]
    while path[-1] != start:
        path.append(came[path[-1]])
    return path[::-1], opened


def draw_base(ax, obstacles, blocked, title):
    w, h = mt.MAP_SIZE
    ax.plot([0, w, w, 0, 0], [0, 0, h, h, 0], color="0.2", lw=1)
    for p in mt.polygons_of(blocked):
        ax.fill(*p.exterior.xy, color="#f2b8b5", alpha=0.5, lw=0)
    for o in obstacles:
        ax.fill(*zip(*o), color="#2f7d32", lw=0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


# First 4-obstacle map with an extremity showing every sweep case at least twice.
def pick_example(max_seed=300):
    best = None
    for seed in range(1, max_seed):
        m = mt.random_map(seed, free_space_of)
        if m is None or len(m[0]) != 4:
            continue
        env, _, _ = environment(m[0], m[1])
        for e in env.extremity_indices:
            classes, _ = sweep_classes(env, int(e))
            score = min(len(v) for v in classes.values())
            if best is None or score > best[0]:
                best = (score, seed, int(e))
        if best and best[0] >= 2:
            break
    return best[1], best[2]


def plot_graphs(env, obstacles, blocked, region):
    coords = env.coords
    corners, own_edges = own_graph(region)
    lib_edges = list(env.graph.edges)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    draw_base(axes[0], obstacles, blocked,
              f"From-scratch graph: {len(corners)} corners, {len(own_edges)} edges (every visible pair)")
    for a, b in own_edges:
        axes[0].plot(*zip(a, b), color="#1f77b4", lw=0.5, alpha=0.5)
    axes[0].plot(*zip(*corners), "o", color="#1f77b4", ms=4)
    draw_base(axes[1], obstacles, blocked,
              f"Library graph: {len(env.extremity_indices)} extremities, {len(lib_edges)} edges")
    for i, j in lib_edges:
        axes[1].plot(*zip(coords[i], coords[j]), color="#d62728", lw=0.9, alpha=0.7)
    non = [coords[i] for i in range(env.nr_vertices) if not env.extremity_mask[i]]
    if non:
        axes[1].plot(*zip(*non), "x", color="0.4", ms=6, label="corner, not an extremity")
    axes[1].plot(*zip(*[coords[i] for i in env.extremity_indices]), "o", color="#d62728", ms=5,
                 label="extremity")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "graphs.png", dpi=120)
    plt.close(fig)
    return len(corners), len(own_edges), len(lib_edges)


def plot_sweep(env, obstacles, blocked, origin):
    coords = env.coords
    classes, (n1, n2) = sweep_classes(env, origin)
    o = coords[origin]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    draw_base(ax, obstacles, blocked, "Angular sweep from one extremity")
    for nb in (n1, n2):
        d = coords[nb] - o
        ax.plot(*zip(o, o + d), color="k", lw=2)
        ax.plot(*zip(o, o - 3000 * d / np.linalg.norm(d)), color="#ff7f0e", lw=1, ls=":")
    a1, a2 = (math.degrees(math.atan2(*(coords[nb] - o)[::-1])) for nb in (n1, n2))
    lo, hi = sorted((a1, a2))
    if hi - lo > 180:
        lo, hi = hi, lo + 360
    ax.add_patch(Wedge(o, 2000, lo, hi, color="0.85", alpha=0.6, zorder=0))
    ax.add_patch(Wedge(o, 2000, lo + 180, hi + 180, color="#ffe0c2", alpha=0.6, zorder=0))
    for name, idxs in classes.items():
        for k, i in enumerate(sorted(idxs)):
            ax.plot(*zip(o, coords[i]), color=COLOURS[name], lw=1.2,
                    ls="-" if name == "visible" else "--", alpha=0.9,
                    label=f"{name} ({len(idxs)})" if k == 0 else None)
            ax.plot(*coords[i], "o", color=COLOURS[name], ms=6)
    ax.plot(*o, "*", color="k", ms=16, zorder=6, label="origin extremity")
    w, h = mt.MAP_SIZE
    ax.set_xlim(-30, w + 30)
    ax.set_ylim(-30, h + 30)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT / "sweep.png", dpi=120)
    plt.close(fig)
    return {k: len(v) for k, v in classes.items()}


def plot_search(env, obstacles, blocked, start, goal):
    env.find_shortest_path(start, goal, free_space_after=False)
    graph, qc = env.temp_graph, env._coords_tmp
    s, g = env._idx_start_tmp, env._idx_goal_tmp
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    counts = {}
    for ax, astar, name in [(axes[0], False, "Dijkstra"), (axes[1], True, "A*")]:
        path, opened = search_counts(graph, s, g, qc, astar)
        counts[name] = len(opened)
        draw_base(ax, obstacles, blocked, f"{name}: {len(opened)} of {graph.number_of_nodes()} nodes opened")
        for i, j in graph.edges:
            ax.plot(*zip(qc[i], qc[j]), color="0.8", lw=0.6)
        ax.plot(*zip(*[qc[i] for i in graph.nodes]), "o", color="0.6", ms=4)
        ax.plot(*zip(*[qc[i] for i in opened]), "o", color="#9467bd", ms=7, label="opened")
        ax.plot(*zip(*[qc[i] for i in path]), "-", color="#1f77b4", lw=2.5, label="path")
        ax.plot(*start, "o", ms=10, color="#1f4e9c")
        ax.plot(*goal, "*", ms=15, color="#d4a017", mec="k")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "search.png", dpi=120)
    plt.close(fig)
    return counts


def figures(seed, origin):
    obstacles, start, goal = mt.random_map(seed, free_space_of)
    env, blocked, region = environment(obstacles, start)
    corners, own_edges, lib_edges = plot_graphs(env, obstacles, blocked, region)
    sweep = plot_sweep(env, obstacles, blocked, origin)
    opened = plot_search(env, obstacles, blocked, start, goal)
    return {"seed": seed, "corners": corners, "own_edges": own_edges,
            "extremities": len(env.extremity_indices), "library_edges": lib_edges,
            "sweep": sweep, "opened": opened}


# The library's direction index: quarter of the circle (0 to 3) + how far into that quarter (0 to 1).
def pseudo_angle():
    examples = [20, 70, 135, 200, 300]
    index = lambda deg: _compute_repr_n_dist(np.array([math.cos(math.radians(deg)),
                                                      math.sin(math.radians(deg))]))[0]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
    for q, colour in enumerate(["#e8f1fa", "#fdf0e3", "#e8f1fa", "#fdf0e3"]):
        ax.add_patch(Wedge((0, 0), 1, 90 * q, 90 * (q + 1), color=colour))
        mid = math.radians(90 * q + 45)
        ax.text(0.55 * math.cos(mid), 0.55 * math.sin(mid), f"quarter {q}", ha="center", va="center",
                fontsize=9, color="0.4")
    for deg in examples:
        x, y = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        ax.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=1.5))
        ax.text(1.18 * x, 1.18 * y, f"{deg}° → {index(deg):.2f}", ha="center", va="center", fontsize=8.5)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Each direction gets a number (angle → index)", fontsize=10)
    t = np.linspace(0, 359.9, 720)
    bx.plot(t, [index(d) for d in t], color="#d62728", lw=2, label="direction index")
    bx.plot(t, t / 90, color="0.5", ls="--", label="angle / 90°")
    bx.plot(examples, [index(d) for d in examples], "o", color="#d62728")
    bx.set_xticks([0, 90, 180, 270, 360])
    bx.set_xlabel("direction [deg]")
    bx.set_ylabel("direction index")
    bx.set_title("The index always grows with the angle: same sorting order", fontsize=10)
    bx.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "pseudo_angle.png", dpi=120)
    plt.close(fig)


def averages(n_maps):
    rows, seed = [], 0
    while len(rows) < n_maps:
        seed += 1
        m = mt.random_map(seed, free_space_of)
        if m is None:
            continue
        obstacles, start, goal = m
        env, _, region = environment(obstacles, start)
        corners, own_edges = own_graph(region)
        path, _ = env.find_shortest_path(start, goal, free_space_after=False)
        if not path or env.temp_graph is None:     # goal visible from the start: no search
            rows.append((len(corners), len(own_edges), len(env.extremity_indices),
                         env.graph.number_of_edges(), None, None))
            continue
        s, g = env._idx_start_tmp, env._idx_goal_tmp
        d = len(search_counts(env.temp_graph, s, g, env._coords_tmp, False)[1])
        a = len(search_counts(env.temp_graph, s, g, env._coords_tmp, True)[1])
        rows.append((len(corners), len(own_edges), len(env.extremity_indices),
                     env.graph.number_of_edges(), d, a))
        env.temp_graph = None
    r = np.array([x[:4] for x in rows], dtype=float)
    searched = [x for x in rows if x[4] is not None]
    return {"maps": n_maps,
            "mean_corners": r[:, 0].mean(), "mean_own_edges": r[:, 1].mean(),
            "mean_extremities": r[:, 2].mean(), "mean_library_edges": r[:, 3].mean(),
            "maps_with_direct_line": n_maps - len(searched),
            "mean_opened_dijkstra": float(np.mean([x[4] for x in searched])),
            "mean_opened_astar": float(np.mean([x[5] for x in searched]))}


def main(n_maps=1000):
    OUT.mkdir(parents=True, exist_ok=True)
    seed, origin = pick_example()
    summary = {"example": figures(seed, origin)}
    pseudo_angle()
    summary["averages"] = averages(n_maps)
    (OUT / "internals_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
