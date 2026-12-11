"""Run the full experiment and write results/results.json plus report figures.

python scripts/run.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from terrain_risk.dem import load_tile  # noqa: E402
from terrain_risk.maps import build_coarse, slope_deg  # noqa: E402
from terrain_risk.model import fit_quantile_sampled, predict  # noqa: E402
from terrain_risk.planner import build_graph, path_to_meters, score_path, shortest_path  # noqa: E402

LIMIT = 25.0      # degrees; steeper 1 m ground counts as unsafe
CELL = 10         # coarse map resolution in meters
Q = 0.9           # quantile the model aims at
N_PAIRS = 300
MIN_DIST = 800.0  # meters between start and goal
SEED = 7


def sample_pairs(cm, n, rng):
    h, w = cm.slope.shape
    good = np.flatnonzero(((cm.true_unsafe_frac == 0) & (cm.slope < LIMIT * 0.6)).ravel())
    pairs = []
    while len(pairs) < n:
        a, b = rng.choice(good, 2, replace=False)
        ra, ca, rb, cb = a // w, a % w, b // w, b % w
        if CELL * np.hypot(ra - rb, ca - cb) >= MIN_DIST:
            pairs.append((int(a), int(b)))
    return pairs


def run_direction(train_name, test_name, figs=False):
    z_tr, z_te = load_tile(train_name), load_tile(test_name)
    cm_tr = build_coarse(z_tr, CELL, LIMIT)
    cm_te = build_coarse(z_te, CELL, LIMIT)
    beta = fit_quantile_sampled(cm_tr.features(), cm_tr.true_p95.ravel(), Q, n=3000, seed=SEED)
    pred = predict(beta, cm_te.features()).reshape(cm_te.slope.shape)

    true = cm_te.true_p95
    danger = true > LIMIT
    model_stats = {
        "cells": int(true.size),
        "danger_cells": int(danger.sum()),
        "coverage_pred_ge_true": float((pred >= true).mean()),
        "danger_flagged_by_coarse_slope": float((cm_te.slope[danger] > LIMIT).mean()) if danger.any() else None,
        "danger_flagged_by_model": float((pred[danger] > LIMIT).mean()) if danger.any() else None,
        "safe_cells_blocked_by_model": float((pred[~danger] > LIMIT).mean()),
        "safe_cells_blocked_by_coarse": float((cm_te.slope[~danger] > LIMIT).mean()),
        "beta": [float(b) for b in beta],
        "feature_names": ["intercept", "coarse_slope_deg", "roughness_deg", "range_per_cell"],
    }

    unsafe_fine = slope_deg(z_te, 1.0) > LIMIT
    maps = {"coarse_slope": cm_te.slope, "learned_p95": pred, "oracle_p95": true}
    rng = np.random.default_rng(SEED)
    pairs = sample_pairs(cm_te, N_PAIRS, rng)
    w = cm_te.slope.shape[1]
    per = {}
    example_paths = {}
    for name, s in maps.items():
        g = build_graph(s, CELL, LIMIT)
        rows = []
        for i, (a, b) in enumerate(pairs):
            p = shortest_path(g, a, b)
            if p is None:
                rows.append(None)
                continue
            pts = path_to_meters(p, w, CELL)
            rows.append(score_path(pts, unsafe_fine))
            example_paths.setdefault(name, {})[i] = pts
        per[name] = rows

    # compare on pairs every planner reached, so lengths are like for like
    both = [i for i in range(len(pairs)) if all(per[n][i] is not None for n in maps)]
    summary = {}
    for name in maps:
        r = [per[name][i] for i in both]
        L = np.array([x["length_m"] for x in r]); U = np.array([x["unsafe_m"] for x in r])
        summary[name] = {
            "reached": int(sum(x is not None for x in per[name])),
            "mean_length_m": float(L.mean()),
            "mean_unsafe_m": float(U.mean()),
            "median_unsafe_m": float(np.median(U)),
            "unsafe_m_per_km": float(U.sum() / L.sum() * 1000),
            "share_paths_ge_10m_unsafe": float((U >= 10).mean()),
        }
    out = {
        "train_tile": train_name, "test_tile": test_name,
        "pairs": len(pairs), "compared_pairs": len(both),
        "model": model_stats, "planners": summary,
    }
    if figs:
        # show the 3 routes where the 10 m planner crossed the most unsafe ground
        worst = sorted(both, key=lambda i: -per["coarse_slope"][i]["unsafe_m"])[:3]
        shown = {n: [example_paths[n][i] for i in worst] for n in maps}
        make_figs(z_te, cm_te, pred, unsafe_fine, shown)
    return out


def make_figs(z, cm, pred, unsafe_fine, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    site = ROOT / "site"
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(cm.slope, cmap="magma", vmin=0, vmax=40)
    ax[0].set_title("Planner sees: 10 m slope")
    ax[1].imshow(pred, cmap="magma", vmin=0, vmax=40)
    ax[1].set_title("Model's guess (hidden steepness)")
    im = ax[2].imshow(cm.true_p95, cmap="magma", vmin=0, vmax=40)
    ax[2].set_title("Truth: steepest 5% at 1 m")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.8, label="slope (degrees)")
    fig.savefig(site / "maps.png", dpi=90, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(unsafe_fine, cmap="Greys", extent=(0, unsafe_fine.shape[1], unsafe_fine.shape[0], 0))
    colors = {"coarse_slope": "tab:red", "learned_p95": "tab:blue", "oracle_p95": "tab:green"}
    labels = {"coarse_slope": "plans on 10 m slope", "learned_p95": "plans on model's guess", "oracle_p95": "plans on truth (ceiling)"}
    for name, ps in paths.items():
        for j, p in enumerate(ps):
            p = np.array(p)
            ax.plot(p[:, 1], p[:, 0], color=colors[name], lw=1.6, label=labels[name] if j == 0 else None)
    ax.set_title("Example routes. Black = 1 m ground steeper than 25 degrees")
    ax.set_xlabel("meters"); ax.set_ylabel("meters")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(site / "routes.png", dpi=90, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    results = {
        "settings": {"limit_deg": LIMIT, "cell_m": CELL, "quantile": Q, "pairs": N_PAIRS,
                     "min_dist_m": MIN_DIST, "seed": SEED},
        "runs": [run_direction("train", "test", figs=True), run_direction("test", "train")],
    }
    results["seconds"] = round(time.time() - t0, 1)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
