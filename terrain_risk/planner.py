"""Grid planner on the coarse map, and scoring of paths on the 1 m truth."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def build_graph(slope_used: np.ndarray, cell: float, limit_deg: float, weight: float = 2.0):
    """8-connected graph. Cells whose slope is over the limit are not entered.

    Edge cost = distance * (1 + weight * s / limit), with s the mean of the two
    cells' slopes, so the planner prefers flatter ground but still takes it if
    the detour is long.
    """
    h, w = slope_used.shape
    ok = slope_used <= limit_deg
    idx = np.arange(h * w).reshape(h, w)
    rows, cols, vals = [], [], []
    for dy, dx in NEIGHBORS:
        y0, y1 = max(0, -dy), min(h, h - dy)
        x0, x1 = max(0, -dx), min(w, w - dx)
        a = (slice(y0, y1), slice(x0, x1))
        b = (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))
        m = ok[a] & ok[b]
        s = 0.5 * (slope_used[a] + slope_used[b])
        d = cell * np.hypot(dy, dx)
        cost = d * (1 + weight * s / limit_deg)
        rows.append(idx[a][m]); cols.append(idx[b][m]); vals.append(cost[m])
    rows, cols, vals = map(np.concatenate, (rows, cols, vals))
    return coo_matrix((vals, (rows, cols)), shape=(h * w, h * w)).tocsr()


def shortest_path(graph, start: int, goal: int):
    dist, pred = dijkstra(graph, indices=start, return_predecessors=True)
    if not np.isfinite(dist[goal]):
        return None
    path = [goal]
    while path[-1] != start:
        path.append(pred[path[-1]])
    return path[::-1]


def path_to_meters(path, width: int, cell: int) -> np.ndarray:
    """Cell indices -> (x, y) of cell centers in meters (row/col order)."""
    p = np.asarray(path)
    r, c = p // width, p % width
    return np.stack([(r + 0.5) * cell, (c + 0.5) * cell], 1)


def score_path(pts: np.ndarray, unsafe_fine: np.ndarray, step: float = 0.5) -> dict:
    """Walk the path at `step` meters on the 1 m grid and measure unsafe exposure."""
    seg = np.diff(pts, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    total = float(seglen.sum())
    if total == 0:
        return {"length_m": 0.0, "unsafe_m": 0.0}
    samples, weights = [], []
    for p0, d, L in zip(pts[:-1], seg, seglen):
        n = max(1, int(np.ceil(L / step)))
        t = ((np.arange(n) + 0.5) / n)[:, None]  # midpoints of n equal pieces
        samples.append(p0 + t * d)
        weights.append(np.full(n, L / n))
    s, wts = np.concatenate(samples), np.concatenate(weights)
    r = np.clip(s[:, 0].astype(int), 0, unsafe_fine.shape[0] - 1)
    c = np.clip(s[:, 1].astype(int), 0, unsafe_fine.shape[1] - 1)
    return {"length_m": total, "unsafe_m": float((unsafe_fine[r, c] * wts).sum())}
