# Global navigation tests

These scripts back up the "Tests" part of the global navigation section of the report.
They are not used by `run.py`. Every map is drawn from a seed, so any figure can be rebuilt.

| File | What it does |
| --- | --- |
| `map_tools.py` | Random maps like ours (A0 sheet 1070 x 725 mm, 3 to 5 convex obstacles of about 150 x 200 mm, no corner under 40°), path checks with shapely, drawing |
| `own_planner.py` | From-scratch planner: same padding, our own visibility graph and A* (course style). Used as the reference |
| `validate_planner.py` | 1000 maps: `global_nav_lib` against `own_planner`, same length expected, library path checked against the free space |
| `library_internals.py` | Figures of how extremitypathfinder works (extremities, angular sweep, angle code, A* against Dijkstra), with the counts averaged on 1000 maps |
| `scaling.py` | Planning time of both planners from 4 to 128 obstacles, graph sizes, growth exponents |
| `show_results.py` | Puts every result image and the main numbers on one page, `results/index.html`, and opens it |
| `legacy_bugs.py` | pyvisgraph and extremitypathfinder 3.0.0 on the same maps, plus the map on which 3.0.0 failed first |

Results (json and images) go to `results/`. To look at them, run `python show_results.py`
(or open `results/index.html` after it has been written once).

## Running

From this folder, in the project environment:

```
pip install -r ../../requirements.txt
python validate_planner.py          # 1000 maps by default, python validate_planner.py 200 for fewer
python library_internals.py
python scaling.py                   # a few minutes
python show_results.py              # all the images on one page in the browser
```

`legacy_bugs.py` needs the old library versions, which must not go into the project environment.
Use a throwaway one (the commands are at the top of the file):

```
python -m venv legacy_env
legacy_env/Scripts/python -m pip install numpy shapely matplotlib networkx pyvisgraph tqdm extremitypathfinder==3.0.0
legacy_env/Scripts/python legacy_bugs.py
```

The padding, the map size and the mitre limit (1) are read from `config.py` and `global_nav_lib.py`,
so the tests always run with the values the robot uses.
