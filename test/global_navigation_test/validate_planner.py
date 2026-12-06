"""Validation of global_nav_lib.plan_path (extremitypathfinder) against our own planner.

On N random maps with the project parameters (config.py) it checks that:
    - the library finds a path whenever our planner finds one (and says "no path" when ours does,
      e.g. when two padded obstacles touch in one point and cut the free space),
    - no segment of the path enters a padded obstacle,
    - its length is the same as the one of our own visibility graph + A*,
and it measures the planning time. Results go to results/.

    python validate_planner.py            # 1000 maps
    python validate_planner.py 200        # fewer maps
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import map_tools as mt
import own_planner
import global_nav_lib
import config

OUT = Path(__file__).parent / "results"
PADDING, WALL = config.PADDING_MM, config.WALL_PADDING_MM
LENGTH_TOL = 0.5   # mm, both planners should give the same length


def free_space_of(obstacles):
    return global_nav_lib.pad_obstacles(obstacles, PADDING, mt.MAP_SIZE, WALL)[1]


def main(n_maps=1000):
    (OUT / "failures").mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    seed = 0
    while len(rows) < n_maps:
        seed += 1
        m = mt.random_map(seed, free_space_of)
        if m is None:
            continue
        obstacles, start, goal = m
        blocked, free_space = global_nav_lib.pad_obstacles(obstacles, PADDING, mt.MAP_SIZE, WALL)

        t = time.perf_counter()
        lib_path, _, _ = global_nav_lib.plan_path(obstacles, start, goal, PADDING, mt.MAP_SIZE, WALL)
        t_lib = time.perf_counter() - t
        t = time.perf_counter()
        own_path, _, _ = own_planner.plan_path(obstacles, start, goal, PADDING, mt.MAP_SIZE, WALL)
        t_own = time.perf_counter() - t

        row = {"seed": seed, "t_lib_ms": 1e3 * t_lib, "t_own_ms": 1e3 * t_own,
               "lib_found": lib_path is not None, "own_found": own_path is not None}
        if lib_path and own_path:
            row.update(lib_len=mt.path_length(lib_path), own_len=mt.path_length(own_path),
                       lib_free=mt.path_is_free(lib_path, free_space),
                       waypoints=len(lib_path))
        rows.append(row)

        if row["lib_found"] != row["own_found"]:
            ok = False
        elif not row["lib_found"]:
            ok = True                       # both say no path: the free space is cut
        else:
            ok = row["lib_free"] and abs(row["lib_len"] - row["own_len"]) < LENGTH_TOL
        if not ok:
            failures.append(seed)
            fig, ax = plt.subplots(figsize=(7, 5))
            mt.draw_map(ax, obstacles, blocked, start, goal,
                        [(own_path, "#1f77b4", "own planner"), (lib_path, "#d62728", "library")],
                        f"seed {seed}")
            ax.legend(loc="upper right", fontsize=8)
            fig.savefig(OUT / "failures" / f"seed_{seed}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)

    summarise(rows, failures)
    examples(rows[:6])


def summarise(rows, failures):
    both = [r for r in rows if "lib_len" in r]
    diff = np.array([r["lib_len"] - r["own_len"] for r in both])
    t_lib = np.array([r["t_lib_ms"] for r in rows])
    t_own = np.array([r["t_own_ms"] for r in rows])
    summary = {
        "maps": len(rows),
        "padding_mm": PADDING,
        "mitre_limit": global_nav_lib.MITRE_LIMIT,
        "both_no_path": sum(not r["lib_found"] and not r["own_found"] for r in rows),
        "only_one_finds_a_path": sum(r["lib_found"] != r["own_found"] for r in rows),
        "library_path_enters_obstacle": sum(not r["lib_free"] for r in both),
        "length_differs": int(np.sum(np.abs(diff) >= LENGTH_TOL)),
        "max_abs_length_difference_mm": float(np.abs(diff).max()),
        "library_time_ms": {"median": float(np.median(t_lib)), "p95": float(np.percentile(t_lib, 95)),
                            "max": float(t_lib.max())},
        "own_time_ms": {"median": float(np.median(t_own)), "p95": float(np.percentile(t_own, 95)),
                        "max": float(t_own.max())},
        "waypoints_median": float(np.median([r["waypoints"] for r in both])),
        "failure_seeds": failures,
    }
    (OUT / "validation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].hist(diff, bins=40, color="#4c72b0")
    axes[0].set_xlabel("library length - own length [mm]")
    axes[0].set_ylabel("maps")
    axes[0].set_title(f"Path length difference over {len(both)} maps")
    bins = np.logspace(np.log10(min(t_lib.min(), t_own.min())), np.log10(max(t_lib.max(), t_own.max())), 40)
    axes[1].hist(t_own, bins=bins, alpha=0.7, label="own planner", color="#1f77b4")
    axes[1].hist(t_lib, bins=bins, alpha=0.7, label="library", color="#d62728")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("planning time [ms]")
    axes[1].set_title("Planning time")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "validation_statistics.png", dpi=130)
    plt.close(fig)


def examples(rows):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for ax, r in zip(axes.flat, rows):
        obstacles, start, goal = mt.random_map(r["seed"], free_space_of)
        blocked, _ = global_nav_lib.pad_obstacles(obstacles, PADDING, mt.MAP_SIZE, WALL)
        path, _, _ = global_nav_lib.plan_path(obstacles, start, goal, PADDING, mt.MAP_SIZE, WALL)
        mt.draw_map(ax, obstacles, blocked, start, goal, [(path, "#d62728", "library")],
                    f"seed {r['seed']}  |  {mt.path_length(path):.0f} mm")
    fig.tight_layout()
    fig.savefig(OUT / "validation_examples.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
