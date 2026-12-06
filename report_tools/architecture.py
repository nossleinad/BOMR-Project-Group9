"""Architecture diagram of the project, built from the code itself.

Every .py file of the repository is read with `ast` (nothing is executed). A box is drawn for
each module and an arrow A -> B when A imports B; the label of the arrow lists what A really
uses from B (functions, classes, constants). The rows also come from the imports:
    top     entry points: modules that no other module imports (run.py)
    middle  the parts of the system
    bottom  shared modules: imported by two modules or more (config, conversions)
The external libraries of a module are written inside its box.
Renaming a module, adding one or changing who calls whom changes the diagram at the next run.

    from report_tools.architecture import draw_architecture
    draw_architecture()                     # in the report
    python report_tools/architecture.py    # saves images/architecture.png

Only two things are written by hand below: the component of each module (for the colours) and
the folders that are not part of the running system.
"""
import ast
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]

# Component of a module, for the colour. Key = module name or folder. Unknown -> its folder.
COMPONENTS = {
    "vision": "Vision",
    "global_nav_lib": "Global navigation",
    "local_navigation": "Local navigation",
    "FilteringnMotionControl": "Filtering and motion control",
    "thymio": "Robot communication",
    "config": "Shared parameters",
    "run": "Main loop",
}
# Colour of each component; the middle row follows this order (the way the data flows).
COLOURS = {
    "Main loop": "#3b3b3b",
    "Vision": "#2a9d8f",
    "Robot communication": "#c9a227",
    "Filtering and motion control": "#457b9d",
    "Global navigation": "#e76f51",
    "Local navigation": "#8e6bbf",
    "Shared parameters": "#8d99ae",
}
# Not part of the running system: tests, calibration and report helpers.
EXCLUDED_DIRS = {"test", "tests", "report_tools", "logs", "__pycache__", ".git", ".ipynb_checkpoints"}
EXCLUDED_PREFIXES = ("test_", "calibrate")
MAX_NAMES = 4      # names shown on an arrow
HIDDEN_LIBS = {"numpy", "IPython"}   # used almost everywhere / notebook only: not written in the boxes


# ------------------------------------------------------------------ reading the code
def project_modules(root=ROOT):
    """{module name: path} of the .py files that make the running system."""
    modules = {}
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if any(part in EXCLUDED_DIRS or part.startswith(".") for part in rel.parts[:-1]):
            continue
        if path.stem.startswith(EXCLUDED_PREFIXES):
            continue
        modules[path.stem] = path
    return modules


def read_dependencies(modules):
    """For each module: {imported module: set of names used}, and the external libraries."""
    deps, external = {}, {}
    for name, path in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        uses, aliases, libs = defaultdict(set), {}, set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if top in modules:
                        aliases[a.asname or a.name] = top
                        uses[top]
                    else:
                        libs.add(top)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                if top in modules:
                    uses[top].update(a.name for a in node.names)
                else:
                    libs.add(top)
        for node in ast.walk(tree):      # module.attribute -> the attribute is used
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id in aliases):
                uses[aliases[node.value.id]].add(node.attr)
        uses.pop(name, None)
        deps[name] = dict(uses)
        external[name] = {lib for lib in libs if lib not in sys.stdlib_module_names}
    return deps, external


def component_of(name, path, root=ROOT):
    if name in COMPONENTS:
        return COMPONENTS[name]
    folder = path.relative_to(root).parts[0] if len(path.relative_to(root).parts) > 1 else ""
    return COMPONENTS.get(folder, folder or "Other")


# ------------------------------------------------------------------ layout
def rows_of(deps):
    """0 = entry points (imported by nobody), 2 = shared (imported by 2 modules or more), 1 = rest."""
    importers = defaultdict(set)
    for m, used in deps.items():
        for t in used:
            importers[t].add(m)
    return {m: 0 if not importers[m] else 2 if len(importers[m]) >= 2 else 1 for m in deps}


def _flow_key(modules):
    order = list(COLOURS)
    def key(m):
        comp = component_of(m, modules[m])
        return (order.index(comp) if comp in order else len(order), m)
    return key


# ------------------------------------------------------------------ drawing
COL_W, BOX_W, BOX_H = 3.0, 2.6, 1.05
ROW_Y = {0: 9.0, 1: 5.0, 2: 1.0}


def draw_architecture(root=ROOT, save=None):
    modules = project_modules(root)
    deps, external = read_dependencies(modules)
    row = rows_of(deps)
    key = _flow_key(modules)
    middle = sorted([m for m in modules if row[m] == 1], key=key)
    n = max(1, len(middle))
    width = 0.6 + n * COL_W
    fig, ax = plt.subplots(figsize=(width * 0.95, 10.4 * 0.95))

    # boxes: middle row first, the other rows share the full width
    box = {}                         # module -> (x_left, x_right, y_centre)
    for i, m in enumerate(middle):
        x = 0.3 + i * COL_W + (COL_W - BOX_W) / 2
        box[m] = (x, x + BOX_W, ROW_Y[1])
    centre_x = {m: (box[m][0] + box[m][1]) / 2 for m in middle}

    def under_importers(m):          # shared module: placed under the middle modules that use it
        xs = [centre_x[c] for c in middle if m in deps.get(c, {})]
        return sum(xs) / len(xs) if xs else width / 2

    for r in (0, 2):
        ms = sorted([m for m in modules if row[m] == r], key=key if r == 0 else under_importers)
        span = (width - 0.6) / max(1, len(ms))
        for i, m in enumerate(ms):
            box[m] = (0.3 + i * span + 0.15, 0.3 + (i + 1) * span - 0.15, ROW_Y[r])
    gaps = [0.3 + i * COL_W for i in range(n + 1)]       # free vertical lanes between middle boxes

    lane_use = defaultdict(int)
    for m, used in deps.items():
        for t, names in sorted(used.items(), key=lambda kv: key(kv[0])):
            _edge(ax, box[m], box[t], row[m], row[t], _label(names), gaps, lane_use)

    for m in modules:
        comp = component_of(m, modules[m])
        libs = sorted(external[m] - HIDDEN_LIBS)
        _box(ax, box[m], COLOURS.get(comp, "#999999"), m, modules[m].relative_to(root).as_posix(), libs)

    for r, txt in [(0, "entry point"), (1, "parts of the system"), (2, "shared by several modules")]:
        ax.text(0.05, ROW_Y[r] + BOX_H / 2 + 0.25, txt, fontsize=8.5, color="#777777", style="italic")
    comps = [c for c in COLOURS if any(component_of(m, modules[m]) == c for m in modules)]
    handles = [plt.Line2D([], [], marker="s", ls="", ms=11, color=COLOURS[c], label=c) for c in comps]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles),
              frameon=False, fontsize=9)
    ax.text(width - 0.3, 10.2, "A \u2192 B : A imports B.  On the arrow: what A uses from B.  "
            "In a box: external libraries (numpy everywhere).", fontsize=8.5, color="#555555", ha="right")
    ax.set_xlim(0, width)
    ax.set_ylim(0, 10.5)
    ax.axis("off")
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _label(names):
    names = sorted(names)
    if len(names) > MAX_NAMES:
        names = names[:MAX_NAMES] + [f"+{len(names) - MAX_NAMES} more"]
    return "\n".join(names)


def _box(ax, b, colour, title, subtitle, libs):
    x0, x1, y = b
    ax.add_patch(FancyBboxPatch((x0, y - BOX_H / 2), x1 - x0, BOX_H,
                                boxstyle="round,pad=0.02,rounding_size=0.12", fc=colour, ec="none", zorder=3))
    xc = (x0 + x1) / 2
    ax.text(xc, y + 0.22, title, ha="center", va="center", fontsize=11, weight="bold", color="white", zorder=4)
    ax.text(xc, y - 0.08, subtitle, ha="center", va="center", fontsize=7.2, color="white", alpha=0.85, zorder=4)
    if libs:
        ax.text(xc, y - 0.34, " \u00b7 ".join(libs), ha="center", va="center", fontsize=7.5,
                color="white", zorder=4, style="italic")


def _edge(ax, a, b, ra, rb, label, gaps, lane_use):
    """Arrow from box a to box b. Down one row: straight; down two rows (entry -> shared):
    through a free lane between the middle boxes; same row: an arc under the boxes."""
    ax0, ax1, ay = a
    bx0, bx1, by = b
    top_b = by + BOX_H / 2
    if rb == ra + 1:
        if ra == 0:                                   # from the wide entry box, straight down
            xe = (bx0 + bx1) / 2 + 0.4
            pts = [(xe, ay - BOX_H / 2), (xe, top_b)]
        else:                                         # from its own box, as straight as possible
            xs = (ax0 + ax1) / 2
            xe = min(max(xs, bx0 + 0.3), bx1 - 0.3)
            pts = [(xs, ay - BOX_H / 2), (xe, top_b)]
    elif rb == ra + 2:
        lanes = [g for g in gaps if bx0 + 0.1 <= g <= bx1 - 0.1] or [min(gaps, key=lambda g: abs(g - (bx0 + bx1) / 2))]
        lane = lanes[lane_use[tuple(lanes)] % len(lanes)]
        lane_use[tuple(lanes)] += 1
        pts = [(lane, ay - BOX_H / 2), (lane, top_b)]
    else:                                             # same row (or upwards): arc below
        ys = ay - BOX_H / 2
        pts = [((ax0 + ax1) / 2, ys), ((bx0 + bx1) / 2, by - BOX_H / 2)]
        ax.add_patch(FancyArrowPatch(*pts, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#555555",
                                     connectionstyle="arc3,rad=0.4", zorder=1))
        if label:
            ax.text((pts[0][0] + pts[1][0]) / 2, ys - 0.7, label, fontsize=7, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#dddddd"), zorder=2)
        return
    ax.add_patch(FancyArrowPatch(pts[0], pts[1], arrowstyle="-|>", mutation_scale=13, lw=1.3,
                                 color="#555555", zorder=1, shrinkA=0, shrinkB=1))
    if label:
        f = 0.5 if rb == ra + 1 else 0.72                 # long edges: label low, under the middle row
        lx, ly = pts[0][0] + f * (pts[1][0] - pts[0][0]), pts[0][1] + f * (pts[1][1] - pts[0][1])
        ax.text(lx, ly, label, fontsize=7, ha="center", va="center", linespacing=1.1, color="#222222",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#dddddd"), zorder=2)


if __name__ == "__main__":
    draw_architecture(save=ROOT / "images" / "architecture.png")
    print("saved", ROOT / "images" / "architecture.png")
