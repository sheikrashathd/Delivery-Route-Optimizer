"""
app.py - Interactive demo of the Delivery Route Optimizer.

Run:  streamlit run app.py
"""
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from tsp import (euclidean_matrix, generate_instance, haversine_matrix, held_karp,
                 hill_climbing, nearest_neighbor, simulated_annealing, tour_length)

st.set_page_config(page_title="Delivery Route Optimizer", layout="wide")
st.title("Delivery Route Optimizer")
st.caption("Travelling Salesman Problem solved with Nearest Neighbor, Hill Climbing (2-opt) "
           "and Simulated Annealing")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("1. Delivery locations")
    source = st.radio("Source", ["Generate random", "Upload CSV (lat, lon)"])
    unit = "units"
    if source == "Generate random":
        n = st.slider("Number of stops (incl. depot)", 8, 200, 60)
        kind = st.selectbox("Customer pattern", ["clustered", "uniform"])
        seed = st.number_input("Random seed", 0, 9999, 7)
        coords = generate_instance(n, int(seed), kind)
        D = euclidean_matrix(coords)
        labels = ["Depot"] + [f"C{i}" for i in range(1, n)]
    else:
        f = st.file_uploader("CSV with columns: name, lat, lon (first row = depot)", type="csv")
        if f is None:
            st.info("Upload a file, or use sample_locations.csv from the project folder.")
            st.stop()
        df = pd.read_csv(f)
        if not {"lat", "lon"}.issubset(df.columns):
            st.error("CSV must contain 'lat' and 'lon' columns.")
            st.stop()
        latlon = df[["lat", "lon"]].to_numpy(float)
        D = haversine_matrix(latlon)
        coords = np.column_stack([latlon[:, 1], latlon[:, 0]])  # x = lon, y = lat for plotting
        labels = df["name"].tolist() if "name" in df.columns else [f"P{i}" for i in range(len(df))]
        n, unit = len(df), "km"

    st.header("2. Simulated annealing")
    alpha = st.select_slider("Cooling rate (alpha)", [0.90, 0.95, 0.98, 0.99, 0.995], value=0.995)
    mult = st.select_slider("Moves per temperature (x n)", [1, 2, 5, 10], value=5)
    run = st.button("Optimise routes", type="primary")

if not run:
    st.info("Choose settings in the sidebar and press **Optimise routes**.")
    st.stop()

# ------------------------------------------------------------------ solve
with st.spinner("Solving..."):
    nn = nearest_neighbor(D)
    hc = hill_climbing(D, init=nn.tour)
    hcr = hill_climbing(D, restarts=20, name="Hill Climbing (20 restarts)")
    sa = simulated_annealing(D, init=nn.tour, alpha=alpha, iters_per_temp=mult * n)
    results = [nn, hc, hcr, sa]
    if n <= 13:
        results.append(held_karp(D))

# ------------------------------------------------------------------ metrics
table = pd.DataFrame([{
    "Method": r.name,
    f"Route length ({unit})": round(r.length, 2),
    "Improvement vs NN (%)": round(100 * (nn.length - r.length) / nn.length, 2),
    "Runtime (s)": round(r.runtime, 3),
} for r in results])

best = min(results, key=lambda r: r.length)
c1, c2, c3 = st.columns(3)
c1.metric("Nearest Neighbor", f"{nn.length:.1f} {unit}")
c2.metric("Simulated Annealing", f"{sa.length:.1f} {unit}",
          f"-{100 * (nn.length - sa.length) / nn.length:.1f}% vs NN", delta_color="inverse")
c3.metric("Best method", best.name)
st.dataframe(table, width="stretch", hide_index=True)

# ------------------------------------------------------------------ plots
def draw(ax, r, title):
    pts = coords[r.tour + [r.tour[0]]]
    ax.plot(pts[:, 0], pts[:, 1], "-", lw=1.2, color="#2a6fdb")
    ax.scatter(coords[1:, 0], coords[1:, 1], s=14, color="#444")
    ax.scatter(*coords[0], s=140, marker="*", color="#d62728")
    ax.set_title(f"{title}\n{r.length:.1f} {unit}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


fig, axes = plt.subplots(1, 3, figsize=(15, 5))
draw(axes[0], nn, "Nearest Neighbor")
draw(axes[1], hc, "Hill Climbing (2-opt)")
draw(axes[2], sa, "Simulated Annealing")
st.pyplot(fig)

col_a, col_b = st.columns(2)
with col_a:
    fig2, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(sa.history, color="#2a6fdb")
    ax.axhline(nn.length, color="gray", ls="--", label="Nearest Neighbor")
    ax.set_xlabel("Temperature step"); ax.set_ylabel("Best length"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("SA convergence")
    st.pyplot(fig2)
with col_b:
    st.subheader("Optimised delivery order")
    order = pd.DataFrame({"Stop #": range(len(sa.tour) + 1),
                          "Location": [labels[i] for i in sa.tour] + [labels[0]]})
    st.dataframe(order, hide_index=True, height=300)
    buf = io.StringIO(); order.to_csv(buf, index=False)
    st.download_button("Download route (CSV)", buf.getvalue(), "optimised_route.csv", "text/csv")
