"""
benchmark.py - Reproduces every table and figure used in REPORT.md.

Usage:
    python benchmark.py            # full run (about 10-15 minutes)
    python benchmark.py --quick    # reduced run (about 2 minutes)

Outputs go to ./results/
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tsp import (euclidean_matrix, generate_instance, held_karp, hill_climbing,
                 nearest_neighbor, random_tour, run_all, simulated_annealing)

OUT = "results"
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- plotting helpers
def plot_route(ax, coords, tour, title):
    pts = coords[tour + [tour[0]]]
    ax.plot(pts[:, 0], pts[:, 1], "-", lw=1.2, color="#2a6fdb", zorder=1)
    ax.scatter(coords[1:, 0], coords[1:, 1], s=14, color="#444", zorder=2)
    ax.scatter(*coords[0], s=120, marker="*", color="#d62728", zorder=3, label="Depot")
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


# ---------------------------------------------------------------- experiment 1
def exp_optimality(seeds: int):
    """n = 12: compare every method with the proven optimum."""
    rows = []
    for s in range(seeds):
        D = euclidean_matrix(generate_instance(12, seed=s))
        res = run_all(D, seed=s, hc_restarts=20, include_exact=True)
        opt = res["Optimal (Held-Karp)"].length
        for name, r in res.items():
            rows.append(dict(seed=s, method=name, length=r.length, gap_pct=100 * (r.length - opt) / opt,
                             runtime=r.runtime))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp1_optimality_gap.csv", index=False)
    summ = df.groupby("method").agg(mean_length=("length", "mean"), mean_gap_pct=("gap_pct", "mean"),
                                    max_gap_pct=("gap_pct", "max"), mean_runtime_s=("runtime", "mean"))
    summ.to_csv(f"{OUT}/exp1_summary.csv")
    print("\n=== Experiment 1: optimality gap, n=12 ===\n", summ.round(3))
    return summ


# ---------------------------------------------------------------- experiment 2
def exp_scaling(sizes, seeds: int, kind: str):
    rows = []
    for n in sizes:
        for s in range(seeds):
            D = euclidean_matrix(generate_instance(n, seed=100 + s, kind=kind))
            res = run_all(D, seed=s, hc_restarts=20)
            nn_len = res["Nearest Neighbor"].length
            for name, r in res.items():
                rows.append(dict(kind=kind, n=n, seed=s, method=name, length=r.length,
                                 improve_vs_nn_pct=100 * (nn_len - r.length) / nn_len, runtime=r.runtime))
        print(f"  [{kind}] n={n} done")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp2_scaling_{kind}.csv", index=False)
    summ = (df.groupby(["n", "method"])
              .agg(mean_length=("length", "mean"), improve_vs_nn_pct=("improve_vs_nn_pct", "mean"),
                   mean_runtime_s=("runtime", "mean")).reset_index())
    summ.to_csv(f"{OUT}/exp2_summary_{kind}.csv", index=False)
    print(f"\n=== Experiment 2: scaling ({kind}) ===")
    print(summ.pivot(index="n", columns="method", values="mean_length").round(1))
    print(summ.pivot(index="n", columns="method", values="improve_vs_nn_pct").round(2))
    return df, summ


def plot_scaling(summ: pd.DataFrame, kind: str):
    methods = [m for m in summ.method.unique() if m != "Random"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for m in methods:
        d = summ[summ.method == m]
        axes[0].plot(d.n, d.improve_vs_nn_pct, "o-", label=m)
        axes[1].plot(d.n, d.mean_runtime_s, "o-", label=m)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_xlabel("Number of stops (n)"); axes[0].set_ylabel("Route improvement over Nearest Neighbor (%)")
    axes[0].set_title(f"Solution quality ({kind} customers)")
    axes[1].set_xlabel("Number of stops (n)"); axes[1].set_ylabel("Runtime (s)"); axes[1].set_yscale("log")
    axes[1].set_title("Computation time")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=.3); axes[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_scaling_{kind}.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- experiment 3
def exp_visual_and_convergence(n=100, seed=7):
    coords = generate_instance(n, seed=seed, kind="clustered")
    D = euclidean_matrix(coords)
    nn = nearest_neighbor(D)
    hc = hill_climbing(D, init=nn.tour, name="Hill Climbing")
    sa = simulated_annealing(D, init=nn.tour, seed=seed)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    plot_route(axes[0], coords, nn.tour, f"Nearest Neighbor\nlength = {nn.length:.1f}")
    plot_route(axes[1], coords, hc.tour, f"Hill Climbing (2-opt)\nlength = {hc.length:.1f}")
    plot_route(axes[2], coords, sa.tour, f"Simulated Annealing\nlength = {sa.length:.1f}")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_routes_n100.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sa.history, color="#2a6fdb")
    ax.axhline(nn.length, color="gray", ls="--", label=f"Nearest Neighbor ({nn.length:.0f})")
    ax.axhline(hc.length, color="orange", ls="--", label=f"Hill Climbing ({hc.length:.0f})")
    ax.set_xlabel("Temperature step"); ax.set_ylabel("Best route length so far")
    ax.set_title("Simulated Annealing convergence (n=100, clustered)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_sa_convergence.png", dpi=150); plt.close(fig)

    print(f"\n=== Experiment 3: n=100 clustered ===\nNN={nn.length:.1f}  HC={hc.length:.1f}  SA={sa.length:.1f}"
          f"  SA acceptance rate={sa.extra['acceptance_rate']:.3f}")


# ---------------------------------------------------------------- experiment 4
def exp_sensitivity(n=100, seeds=5):
    rows = []
    for alpha in [0.90, 0.95, 0.98, 0.99, 0.995]:
        for s in range(seeds):
            D = euclidean_matrix(generate_instance(n, seed=200 + s))
            nn = nearest_neighbor(D)
            r = simulated_annealing(D, init=nn.tour, alpha=alpha, seed=s)
            rows.append(dict(alpha=alpha, seed=s, length=r.length, runtime=r.runtime,
                             improve_vs_nn_pct=100 * (nn.length - r.length) / nn.length))
    df = pd.DataFrame(rows)
    summ = df.groupby("alpha").agg(mean_length=("length", "mean"), improve_vs_nn_pct=("improve_vs_nn_pct", "mean"),
                                   mean_runtime_s=("runtime", "mean")).reset_index()
    summ.to_csv(f"{OUT}/exp4_sa_cooling_sensitivity.csv", index=False)
    print("\n=== Experiment 4: SA cooling-rate sensitivity (n=100) ===\n", summ.round(3))

    fig, ax1 = plt.subplots(figsize=(6.5, 4))
    ax1.plot(summ.alpha, summ.improve_vs_nn_pct, "o-", color="#2a6fdb")
    ax1.set_xlabel("Cooling rate alpha"); ax1.set_ylabel("Improvement over NN (%)", color="#2a6fdb")
    ax2 = ax1.twinx(); ax2.plot(summ.alpha, summ.mean_runtime_s, "s--", color="#d62728")
    ax2.set_ylabel("Runtime (s)", color="#d62728")
    ax1.set_title("Effect of cooling rate on SA (n=100)"); ax1.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_sa_sensitivity.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = 3 if a.quick else 10
    sizes = [10, 25, 50, 100] if a.quick else [10, 25, 50, 100, 150, 200]

    exp_optimality(seeds=seeds)
    for kind in ["uniform", "clustered"]:
        _, summ = exp_scaling(sizes, seeds=min(seeds, 5), kind=kind)
        plot_scaling(summ, kind)
    exp_visual_and_convergence()
    exp_sensitivity(seeds=3 if a.quick else 5)
    print("\nAll results saved in ./results/")
