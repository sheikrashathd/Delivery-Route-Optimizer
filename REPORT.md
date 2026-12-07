# Delivery Route Optimizer using Simulated Annealing

**Course:** M.Tech – Fundamentals of Artificial Intelligence  
**Mini-Project #5:** Delivery Route Optimizer (TSP + Simulated Annealing)  
**Team:** _<names / roll numbers>_

---

## 1. Problem Definition

A delivery company dispatches one vehicle from a depot to serve *n − 1* customers. The vehicle must visit every customer exactly once and return to the depot. Fuel, driver time and vehicle wear grow with distance, so the goal is the **shortest possible route**.

This is the **Travelling Salesman Problem (TSP)**, which is NP-hard. A route through *n* stops can be ordered in (n − 1)! ways. For 20 stops that is about 1.2 × 10¹⁷ routes, and for 100 stops it exceeds 10¹⁵⁰. Exhaustive search is impossible, so the problem needs heuristic and metaheuristic search.

**Objectives**

1. Formulate delivery routing as an AI search/optimisation problem.
2. Implement a metaheuristic (Simulated Annealing) and compare it with alternative techniques.
3. Evaluate solution quality, scalability and runtime on generated and real-style data.
4. Build a working prototype with visualisation.

---

## 2. AI Problem Formulation

| Component | Definition |
|---|---|
| **State** | A permutation of stops that starts at the depot: `[0, c₁, c₂, …, c_{n-1}]` |
| **Initial state** | Random tour, or a greedy Nearest Neighbor tour |
| **Actions / neighbourhood** | **2-opt move**: pick positions *i < j*, reverse the segment `tour[i..j]` |
| **Transition model** | The tour after the reversal (always still a valid tour) |
| **Objective (cost) function** | f(tour) = Σ d(tourₖ, tourₖ₊₁) + d(tour_{n-1}, tour₀) |
| **Goal** | Minimise f. No explicit goal test exists: this is an **optimisation (local-search) problem**, not a path-finding problem |
| **Constraints** | Every customer visited exactly once; route starts and ends at the depot (built into the state representation) |

**Distance model.** Euclidean distance for synthetic data; Haversine (great-circle, km) for real latitude/longitude data. The matrix is symmetric.

**Efficient evaluation.** Reversing a segment changes only two edges, so the change in cost is computed in O(1):

```
Δ = d(a,c) + d(b,d) − d(a,b) − d(c,d)
where a = tour[i-1], b = tour[i], c = tour[j], d = tour[j+1]
```

---

## 3. Selection and Explanation of the AI Technique

### 3.1 Why local search / metaheuristics?
The state space is huge, the path to the solution is irrelevant (only the final tour matters), and a good-but-not-provably-optimal answer is acceptable in practice. These are exactly the conditions for **local search** (course topic: optimisation and local search).

### 3.2 Simulated Annealing (SA) – the main technique
SA is inspired by annealing in metallurgy. Hill climbing only accepts improving moves, so it gets trapped in the first **local optimum** it reaches. SA escapes by occasionally accepting **worse** moves, with a probability that shrinks as the "temperature" T falls:

```
if Δ < 0:                 accept                      (improvement)
else:                     accept with prob. exp(−Δ / T)   (Metropolis criterion)
T ← α · T                 (geometric cooling, 0 < α < 1)
```

* **High T** → almost any move is accepted → broad exploration.
* **Low T** → behaves like hill climbing → fine-tuning.

**Parameters used**

| Parameter | Value | Rationale |
|---|---|---|
| Initial temperature T₀ | mean nearest-neighbour edge length | A typical "bad" edge is accepted with probability ≈ 1/e at the start |
| Final temperature T_min | 0.01 | Search has effectively frozen |
| Cooling rate α | 0.995 | Slow cooling, better quality (see §6.4) |
| Moves per temperature | 5·n | Scales effort with problem size |
| Neighbourhood | 2-opt reversal | Removes edge crossings; O(1) delta |
| Start solution | Nearest Neighbor tour | Good starting point; improved by SA |

### 3.3 Alternatives implemented for comparison

| Method | Type | Idea |
|---|---|---|
| **Random tour** | Baseline | Lower bound on quality |
| **Nearest Neighbor (NN)** | Greedy constructive | Always go to the closest unvisited stop. Fast but short-sighted |
| **Hill Climbing (2-opt)** | Local search | Apply improving 2-opt moves until none remain |
| **Hill Climbing + 20 random restarts** | Local search | Repeat from random tours, keep the best (a fair "equal-effort" competitor to SA) |
| **Held-Karp** | Exact DP, O(n²2ⁿ) | Proven optimum for n ≤ 12; used as ground truth |

---

## 4. Implementation (Python)

| File | Purpose |
|---|---|
| `tsp.py` | Instance generator, distance matrices (Euclidean/Haversine), all solvers, exact Held-Karp |
| `benchmark.py` | Runs all experiments, writes CSVs and figures to `results/` |
| `app.py` | Streamlit demo (generate or upload locations, run solvers, view routes, download route) |
| `sample_locations.csv` | Example real-format input (name, lat, lon) |

Libraries: NumPy, pandas, Matplotlib, Streamlit. Everything else (SA, hill climbing, Held-Karp) is written from scratch.

Key code (SA core loop, from `tsp.py`):

```python
while T > T_min:
    for _ in range(iters_per_temp):
        i = rng.randint(1, n - 2); j = rng.randint(i + 1, n - 1)
        delta = _two_opt_delta(tour, D, i, j)
        if delta < 0 or rng.random() < math.exp(-delta / T):
            tour[i:j+1] = reversed(tour[i:j+1])
            cur_len += delta
            if cur_len < best_len: best_len, best_tour = cur_len, tour[:]
    T *= alpha
```

---

## 5. Dataset and Test-Case Preparation

No public dataset is required; instances are generated reproducibly (fixed seeds) so every result can be re-created.

| Test set | Description | Purpose |
|---|---|---|
| **Uniform** | n customers uniformly random in a 100 × 100 area, depot at centre | Standard TSP benchmark style |
| **Clustered** | Customers grouped around ⌊n/15⌋ neighbourhood centres (Gaussian spread) | Mimics real urban delivery patterns |
| **Small (n = 12)** | 10 random instances | Exact optimum computable → measure true optimality gap |
| **Scaling** | n = 10, 25, 50, 100, 150, 200 (5 seeds each, both patterns) | Scalability study |
| **Real-format CSV** | `sample_locations.csv` (name, lat, lon) | Shows Haversine/real-world input path |

---

## 6. Performance Evaluation

**Metrics**

1. **Route length** (lower is better).
2. **Improvement over Nearest Neighbor (%)** = (L_NN − L) / L_NN × 100.
3. **Optimality gap (%)** = (L − L_opt) / L_opt × 100 (n = 12 only).
4. **Runtime** (seconds, single CPU thread, pure Python).
5. **SA acceptance rate** and convergence curve.

All numbers below were produced by `python benchmark.py` (raw CSVs in `results/`).

### 6.1 Experiment 1 – Optimality gap (n = 12, 10 instances)

| Method | Mean length | Mean gap | Worst gap | Runtime (s) |
|---|---|---|---|---|
| Optimal (Held-Karp) | 323.97 | 0.00 % | 0.00 % | 0.051 |
| **Simulated Annealing** | 323.97 | **0.00 %** | **0.00 %** | 0.219 |
| Hill Climbing (20 restarts) | 323.97 | 0.00 % | 0.00 % | 0.003 |
| Hill Climbing (from NN) | 327.94 | 1.25 % | 6.56 % | <0.001 |
| Nearest Neighbor | 345.19 | 6.57 % | 24.09 % | <0.001 |
| Random | 619.25 | 91.18 % | 119.27 % | <0.001 |

SA found the **true optimum on all 10 instances**. Greedy NN can be as much as 24 % above optimal on a single instance.

### 6.2 Experiment 2 – Scaling (mean over 5 instances per size)

**Route length – uniform customers**

| n | NN | Hill Climbing (from NN) | Hill Climbing (20 restarts) | **Simulated Annealing** |
|---|---|---|---|---|
| 10 | 328.2 | 284.7 | 284.7 | **284.7** |
| 25 | 500.7 | 445.0 | 431.1 | **430.6** |
| 50 | 682.3 | 595.2 | 574.1 | **569.7** |
| 100 | 953.0 | 842.8 | 814.0 | **803.9** |
| 150 | 1204.5 | 1002.6 | 1011.6 | **980.8** |
| 200 | 1358.0 | 1159.9 | 1152.3 | **1114.5** |

**Improvement over Nearest Neighbor (%)**

| n | HC (from NN) | HC (20 restarts) | **SA** | | SA – clustered |
|---|---|---|---|---|---|
| 10 | 13.0 | 13.0 | 13.0 | | 7.0 |
| 25 | 11.1 | 13.8 | 13.9 | | 13.4 |
| 50 | 12.6 | 15.7 | 16.4 | | 17.0 |
| 100 | 11.5 | 14.6 | 15.6 | | **20.5** |
| 150 | 16.7 | 16.0 | 18.5 | | 21.3 |
| 200 | 14.5 | 15.1 | 17.9 | | 16.3 |

(Clustered-pattern HC results: 100 stops → 16.0 % from NN, 18.6 % with restarts; 200 stops → 12.2 % and 13.9 %. Full tables are in `results/exp2_summary_*.csv`.)

**Runtime (s), uniform:** SA takes 0.19 s (n = 10), 1.55 s (n = 100) and 2.89 s (n = 200); HC with restarts takes 0.47 s (n = 100) and 2.13 s (n = 200); NN is under 0.01 s throughout.

![Routes](results/fig_routes_n100.png)
*Figure 1 – Routes for a 100-stop clustered instance: NN 506.4 → Hill Climbing 490.5 → Simulated Annealing 461.1 (−8.9 % vs NN on this instance).*

![Scaling uniform](results/fig_scaling_uniform.png)
*Figure 2 – Quality and runtime versus problem size (uniform).*

### 6.3 Experiment 3 – Convergence

![Convergence](results/fig_sa_convergence.png)
*Figure 3 – SA best-so-far length versus temperature step. The curve falls steeply as the temperature drops and then flattens as the search freezes. Overall acceptance rate was ≈ 0.9 %, i.e. most proposed moves are rejected, which is typical of a well-cooled run.*

### 6.4 Experiment 4 – Cooling-rate sensitivity (n = 100, 5 instances)

| α | Mean length | Improvement vs NN | Runtime (s) |
|---|---|---|---|
| 0.90 | 843.8 | 16.3 % | 0.07 |
| 0.95 | 834.0 | 17.2 % | 0.14 |
| 0.98 | 807.2 | 19.9 % | 0.36 |
| 0.99 | 805.1 | 20.1 % | 0.73 |
| 0.995 | 801.7 | 20.4 % | 1.50 |

Slower cooling gives better routes at the cost of time, with diminishing returns beyond α ≈ 0.98–0.99.

![Sensitivity](results/fig_sa_sensitivity.png)

---

## 7. Comparison and Discussion

| Aspect | Nearest Neighbor | Hill Climbing | Simulated Annealing |
|---|---|---|---|
| Quality | Weakest (7–24 % above optimum at n = 12) | Good, stuck in local optima | **Best at every size ≥ 25** |
| Speed | Instant | Very fast from NN | Slowest of the three (seconds) |
| Escapes local optima | No | No (needs restarts) | **Yes** (probabilistic uphill moves) |
| Tuning | None | None | T₀, α, moves/temperature |
| Determinism | Yes | Yes (given start) | No (seeded here for reproducibility) |

**Observations**

* Hill climbing from the NN tour improves it by about 11–18 % almost for free, but stops at the first local optimum.
* Restarts help hill climbing, but the benefit is inconsistent and cost grows linearly with the number of restarts. SA was better than 20-restart hill climbing at all sizes from 25 to 200 customers on average, with the gap widening for larger problems (e.g. 980.8 vs 1011.6 at n = 150).
* On small instances (n ≤ 12) all of SA, restarted hill climbing and the exact solver agree, so the extra effort of SA is only justified for larger or harder instances.
* Clustered instances show larger gains for SA (up to 21 %), because greedy NN makes costly long "return trips" between clusters that SA can untangle.
* SA is a **heuristic**: it gives no optimality guarantee. Held-Karp is only feasible up to about n = 15, so for larger n the true gap is unknown. Literature suggests well-tuned SA is typically within a few percent of optimal.

**Limitations**

* Pure Python limits speed (≈ 3 s for 200 stops). A NumPy/Numba or C++ implementation would be 10–100× faster.
* Only a single vehicle, no capacities, time windows or traffic. Distances are straight-line, not road distances.
* Results use synthetic instances; 5–10 random instances per setting give indicative, not statistically exhaustive, evidence.

---

## 8. Conclusion

Delivery routing was formulated as a TSP and solved with Simulated Annealing using 2-opt moves and geometric cooling. Against a greedy Nearest Neighbor baseline, SA shortened routes by roughly **13–21 %** for 25–200 stops (clustered 100-stop instances: about 20 % on average), consistently beat hill climbing with random restarts as problem size grew, and reached the **proven optimum on all ten 12-stop instances**. The trade-off is a few seconds of runtime and a small number of parameters to tune. The Streamlit prototype lets a user upload real latitude/longitude locations and obtain an optimised delivery order within seconds.

**Future work:** real road distances (OpenStreetMap/OSRM), multiple vehicles with capacities (VRP), time windows, Or-opt moves and reheating, comparison with Genetic Algorithms and Google OR-Tools, dynamic re-routing for new orders.

---

## 9. Demonstration of the Working Prototype

```bash
pip install -r requirements.txt
python benchmark.py --quick     # reproduce results (≈ 2 min); omit --quick for the full run
streamlit run app.py            # launch interactive demo
```

**Demo script (5 minutes)**

1. Generate 60 clustered stops → press *Optimise routes*.
2. Show the three route maps side by side and the metrics table (NN vs HC vs SA).
3. Show the convergence curve and explain how worse moves are accepted early on.
4. Change α from 0.90 to 0.995 and show the quality/time trade-off.
5. Upload `sample_locations.csv` (real lat/lon), download the optimised delivery order.
6. Set stops to 12 to show SA matching the exact Held-Karp optimum.

---

## References

1. Kirkpatrick, S., Gelatt, C. D., Vecchi, M. P. (1983). *Optimization by Simulated Annealing.* Science, 220(4598).
2. Russell, S., Norvig, P. *Artificial Intelligence: A Modern Approach* – local search chapter.
3. Croes, G. A. (1958). *A method for solving traveling-salesman problems.* Operations Research, 6(6) (2-opt).
4. Held, M., Karp, R. M. (1962). *A dynamic programming approach to sequencing problems.* SIAM Journal, 10(1).
