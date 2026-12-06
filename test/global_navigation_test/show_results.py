"""All the test results on one page: results/index.html, opened in the browser.

    python show_results.py            # after the tests (validate_planner.py, library_internals.py, scaling.py, legacy_bugs.py)
    python show_results.py --no-open  # only write the page

Every image of results/ is shown with a short caption, plus the main numbers of the json files.
Images the tests did not produce (yet) are skipped.
"""
import html
import json
import sys
import webbrowser
from pathlib import Path

OUT = Path(__file__).parent / "results"

SECTIONS = [
    ("Library against our own planner", "validation_summary.json", [
        ("validation_statistics.png", "Length difference between the two planners and planning time, 1000 maps."),
        ("validation_examples.png", "First maps of the test, path found by the project."),
        ("failures/*.png", "Maps where the test failed (none expected with the project parameters)."),
    ]),
    ("Inside the library (library_internals.py)", "internals/internals_summary.json", [
        ("internals/graphs.png", "Our graph (every corner, every visible pair) and the library graph (extremities only)."),
        ("internals/sweep.png", "Angular sweep from one extremity: visible, hidden, behind, in front."),
        ("internals/pseudo_angle.png", "Angle code used by the library instead of atan2."),
        ("internals/search.png", "Dijkstra and A* on the library graph, nodes opened."),
    ]),
    ("Time against map size (scaling.py)", "scaling_summary.json", [
        ("scaling.png", "Planning time and size of the graph from 4 to 128 obstacles."),
    ]),
    ("Older libraries (legacy_bugs.py)", "legacy/legacy_summary.json", [
        ("legacy/pyvisgraph.png", "pyvisgraph slides along the obstacles cut at the border."),
        ("legacy/extremitypathfinder_3.0.0_original_case.png", "extremitypathfinder 3.0.0 on the map where it failed first."),
    ]),
]


def numbers(name):
    """The json file as a small table (nested dicts flattened one level)."""
    f = OUT / name
    if not f.exists():
        return ""
    rows = []
    for k, v in json.loads(f.read_text()).items():
        if isinstance(v, dict):
            v = ", ".join(f"{a}: {b:.3g}" if isinstance(b, float) else f"{a}: {b}" for a, b in v.items())
        elif isinstance(v, float):
            v = f"{v:.3g}"
        rows.append(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>")
    return f"<details><summary>numbers ({name})</summary><table>{''.join(rows)}</table></details>"


def main(open_page=True):
    parts = []
    for title, summary, images in SECTIONS:
        body = []
        for pattern, caption in images:
            for img in sorted(OUT.glob(pattern)):
                rel = img.relative_to(OUT).as_posix()
                body.append(f"<figure><a href='{rel}'><img src='{rel}'></a>"
                            f"<figcaption>{html.escape(caption)} <code>{rel}</code></figcaption></figure>")
        if body or (OUT / summary).exists():
            parts.append(f"<h2>{html.escape(title)}</h2>{numbers(summary)}{''.join(body)}")
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Global navigation tests</title>
<style>body{{font-family:sans-serif;max-width:1300px;margin:auto;padding:1em}}
img{{max-width:100%;border:1px solid #ddd}}figure{{margin:1.2em 0}}figcaption{{color:#555}}
table{{border-collapse:collapse;font-size:90%}}td{{border:1px solid #ddd;padding:2px 8px}}</style></head>
<body><h1>Global navigation tests</h1>{''.join(parts) or '<p>No results yet: run the tests first.</p>'}</body></html>"""
    page_file = OUT / "index.html"
    OUT.mkdir(exist_ok=True)
    page_file.write_text(page, encoding="utf-8")
    print(page_file)
    if open_page:
        webbrowser.open(page_file.resolve().as_uri())


if __name__ == "__main__":
    main("--no-open" not in sys.argv)
