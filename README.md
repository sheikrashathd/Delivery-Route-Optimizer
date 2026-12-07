# Delivery Route Optimizer (TSP + Simulated Annealing)

M.Tech Fundamentals of AI - Mini-Project #5.
Finds short delivery routes for one vehicle and compares Simulated Annealing
with Nearest Neighbor, Hill Climbing (2-opt) and an exact solver.

**Headline results** (see REPORT.md): SA shortens routes by about 13-21% versus
Nearest Neighbor for 25-200 stops, beats 20-restart hill climbing at every size
tested, and matches the proven optimum on all ten 12-stop instances.

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py          # interactive demo
python benchmark.py --quick   # ~2 min, regenerates ./results (omit --quick for the full run)
```

## Files
| File | Purpose |
|---|---|
| tsp.py | Instances, distance matrices, all solvers (NN, HC, SA, Held-Karp) |
| benchmark.py | Experiments -> results/*.csv and figures |
| app.py | Streamlit demo (random or CSV input, maps, download route) |
| sample_locations.csv | Sample input: name, lat, lon (first row = depot) |
| REPORT.md | Full project report (formulation, technique, results, conclusion) |

## Use as a library
```python
from tsp import generate_instance, euclidean_matrix, nearest_neighbor, simulated_annealing
D = euclidean_matrix(generate_instance(80, seed=1, kind="clustered"))
nn = nearest_neighbor(D)
sa = simulated_annealing(D, init=nn.tour, alpha=0.995)
print(nn.length, sa.length, sa.tour)
```

## Resume bullet (edit with your own numbers)
Built a delivery route optimizer in Python using Simulated Annealing with 2-opt moves; cut route
length by up to 21% versus a nearest-neighbor baseline on 100-200 stop instances, matched exact
optimum on 12-stop tests, and shipped a Streamlit app with route visualisation and CSV import.
