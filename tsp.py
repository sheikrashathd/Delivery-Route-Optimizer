"""
tsp.py - Core library for the Delivery Route Optimizer.

Problem : Single-vehicle delivery routing = Travelling Salesman Problem (TSP).
          Start at the depot (index 0), visit every customer exactly once,
          return to the depot, minimise total distance.

Solvers : random_tour          - naive baseline
          nearest_neighbor     - greedy constructive heuristic
          hill_climbing        - 2-opt local search (+ optional random restarts)
          simulated_annealing  - 2-opt moves + Metropolis acceptance (main method)
          held_karp            - exact dynamic programming (n <= ~15), used as ground truth
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# 1. Instance generation and distance computation
# --------------------------------------------------------------------------
def generate_instance(n: int, seed: int = 0, kind: str = "uniform", size: float = 100.0) -> np.ndarray:
    """Return an (n, 2) array of coordinates. Index 0 is the depot.

    kind = "uniform"   : customers spread uniformly over a size x size area
    kind = "clustered" : customers grouped around a few neighbourhood centres
                         (closer to real city delivery patterns)
    """
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        pts = rng.uniform(0, size, (n, 2))
    elif kind == "clustered":
        k = max(2, n // 15)
        centres = rng.uniform(0.15 * size, 0.85 * size, (k, 2))
        labels = rng.integers(0, k, n)
        pts = centres[labels] + rng.normal(0, 0.06 * size, (n, 2))
        pts = np.clip(pts, 0, size)
    else:
        raise ValueError("kind must be 'uniform' or 'clustered'")
    pts[0] = (size / 2, size / 2)  # depot in the middle
    return pts


def euclidean_matrix(coords: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def haversine_matrix(latlon: np.ndarray) -> np.ndarray:
    """Great-circle distance matrix in km for an (n, 2) array of [lat, lon] degrees."""
    lat = np.radians(latlon[:, 0])[:, None]
    lon = np.radians(latlon[:, 1])[:, None]
    dlat = lat - lat.T
    dlon = lon - lon.T
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def tour_length(tour: list[int], D: np.ndarray) -> float:
    """Length of the closed tour (returns to the start)."""
    return float(sum(D[tour[i], tour[(i + 1) % len(tour)]] for i in range(len(tour))))


# --------------------------------------------------------------------------
# 2. Result container
# --------------------------------------------------------------------------
@dataclass
class Result:
    name: str
    tour: list[int]
    length: float
    runtime: float
    history: list[float] = field(default_factory=list)  # best length over time (for convergence plots)
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# 3. Baselines
# --------------------------------------------------------------------------
def random_tour(D: np.ndarray, seed: int = 0) -> Result:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    rest = list(range(1, len(D)))
    rng.shuffle(rest)
    tour = [0] + rest
    return Result("Random", tour, tour_length(tour, D), time.perf_counter() - t0)


def nearest_neighbor(D: np.ndarray, start: int = 0) -> Result:
    """Greedy: always drive to the closest unvisited customer."""
    t0 = time.perf_counter()
    n = len(D)
    unvisited = set(range(n)) - {start}
    tour = [start]
    while unvisited:
        cur = tour[-1]
        nxt = min(unvisited, key=lambda j: D[cur, j])
        tour.append(nxt)
        unvisited.remove(nxt)
    return Result("Nearest Neighbor", tour, tour_length(tour, D), time.perf_counter() - t0)


# --------------------------------------------------------------------------
# 4. Neighbourhood: 2-opt move (reverse a segment) with O(1) delta evaluation
# --------------------------------------------------------------------------
def _two_opt_delta(tour: list[int], D: np.ndarray, i: int, j: int) -> float:
    """Change in tour length if tour[i..j] is reversed (1 <= i < j <= n-1)."""
    n = len(tour)
    a, b = tour[i - 1], tour[i]
    c, d = tour[j], tour[(j + 1) % n]
    return D[a, c] + D[b, d] - D[a, b] - D[c, d]


# --------------------------------------------------------------------------
# 5. Hill climbing (2-opt local search)
# --------------------------------------------------------------------------
def hill_climbing(D: np.ndarray, init: list[int] | None = None, restarts: int = 1,
                  seed: int = 0, name: str = "Hill Climbing") -> Result:
    """First-improvement 2-opt local search until a local optimum is reached.

    With restarts > 1, each restart begins from a fresh random tour and the best
    local optimum is returned. With init given, restart 1 starts from `init`.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    n = len(D)
    best_tour, best_len = None, math.inf
    history: list[float] = []

    for r in range(restarts):
        if r == 0 and init is not None:
            tour = list(init)
        else:
            rest = list(range(1, n))
            rng.shuffle(rest)
            tour = [0] + rest
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    if _two_opt_delta(tour, D, i, j) < -1e-9:
                        tour[i:j + 1] = reversed(tour[i:j + 1])
                        improved = True
        L = tour_length(tour, D)
        if L < best_len:
            best_len, best_tour = L, tour[:]
        history.append(best_len)

    return Result(name, best_tour, best_len, time.perf_counter() - t0, history,
                  {"restarts": restarts})


# --------------------------------------------------------------------------
# 6. Simulated annealing
# --------------------------------------------------------------------------
def simulated_annealing(D: np.ndarray, init: list[int] | None = None, T0: float | None = None,
                        alpha: float = 0.995, T_min: float = 1e-2, iters_per_temp: int | None = None,
                        seed: int = 0, name: str = "Simulated Annealing") -> Result:
    """Simulated annealing with 2-opt neighbourhood and geometric cooling.

    Acceptance rule (Metropolis):  accept a worse move with probability exp(-delta / T).
    T0 defaults to the mean nearest-neighbour edge length * 1.0, so that early on a
    typical bad edge is accepted with probability ~ 1/e.  iters_per_temp defaults to 5*n.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    n = len(D)

    if init is None:
        rest = list(range(1, n))
        rng.shuffle(rest)
        tour = [0] + rest
    else:
        tour = list(init)

    if T0 is None:
        nn_edges = np.sort(D + np.diag([np.inf] * n), axis=1)[:, 0]
        T0 = float(nn_edges.mean()) * 1.0
    if iters_per_temp is None:
        iters_per_temp = 5 * n

    cur_len = tour_length(tour, D)
    best_tour, best_len = tour[:], cur_len
    history = [best_len]
    T = T0
    accepted = tried = 0

    while T > T_min:
        for _ in range(iters_per_temp):
            i = rng.randint(1, n - 2)
            j = rng.randint(i + 1, n - 1)
            delta = _two_opt_delta(tour, D, i, j)
            tried += 1
            if delta < 0 or rng.random() < math.exp(-delta / T):
                tour[i:j + 1] = reversed(tour[i:j + 1])
                cur_len += delta
                accepted += 1
                if cur_len < best_len - 1e-12:
                    best_len, best_tour = cur_len, tour[:]
        history.append(best_len)
        T *= alpha

    best_len = tour_length(best_tour, D)  # remove floating-point drift
    return Result(name, best_tour, best_len, time.perf_counter() - t0, history,
                  {"T0": T0, "alpha": alpha, "iters_per_temp": iters_per_temp,
                   "acceptance_rate": accepted / max(tried, 1)})


# --------------------------------------------------------------------------
# 7. Exact solver (ground truth for small instances)
# --------------------------------------------------------------------------
def held_karp(D: np.ndarray) -> Result:
    """Exact TSP by dynamic programming, O(n^2 * 2^n). Practical up to n ~ 15."""
    t0 = time.perf_counter()
    n = len(D)
    if n > 16:
        raise ValueError("Held-Karp is only practical for n <= 16")
    m = n - 1  # customers 1..n-1 mapped to bits 0..m-1
    FULL = 1 << m
    INF = float("inf")
    dp = np.full((FULL, m), INF)
    parent = np.full((FULL, m), -1, dtype=int)
    for j in range(m):
        dp[1 << j, j] = D[0, j + 1]
    for mask in range(1, FULL):
        for j in range(m):
            if not (mask >> j) & 1 or dp[mask, j] == INF:
                continue
            for k in range(m):
                if (mask >> k) & 1:
                    continue
                nm = mask | (1 << k)
                cand = dp[mask, j] + D[j + 1, k + 1]
                if cand < dp[nm, k]:
                    dp[nm, k] = cand
                    parent[nm, k] = j
    last = min(range(m), key=lambda j: dp[FULL - 1, j] + D[j + 1, 0])
    best = dp[FULL - 1, last] + D[last + 1, 0]
    # reconstruct
    tour, mask, j = [], FULL - 1, last
    while j != -1:
        tour.append(j + 1)
        pj = parent[mask, j]
        mask ^= 1 << j
        j = pj
    tour = [0] + tour[::-1]
    return Result("Optimal (Held-Karp)", tour, float(best), time.perf_counter() - t0)


# --------------------------------------------------------------------------
# 8. Convenience: run every method on one instance
# --------------------------------------------------------------------------
def run_all(D: np.ndarray, seed: int = 0, sa_alpha: float = 0.995, sa_iters: int | None = None,
            hc_restarts: int = 20, include_exact: bool = False) -> dict[str, Result]:
    out: dict[str, Result] = {}
    out["Random"] = random_tour(D, seed)
    nn = nearest_neighbor(D)
    out["Nearest Neighbor"] = nn
    out["Hill Climbing (from NN)"] = hill_climbing(D, init=nn.tour, restarts=1, seed=seed,
                                                    name="Hill Climbing (from NN)")
    out[f"Hill Climbing ({hc_restarts} restarts)"] = hill_climbing(
        D, restarts=hc_restarts, seed=seed, name=f"Hill Climbing ({hc_restarts} restarts)")
    out["Simulated Annealing"] = simulated_annealing(D, init=nn.tour, alpha=sa_alpha,
                                                      iters_per_temp=sa_iters, seed=seed)
    if include_exact and len(D) <= 15:
        out["Optimal (Held-Karp)"] = held_karp(D)
    return out
