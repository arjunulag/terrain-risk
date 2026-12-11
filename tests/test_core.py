import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from terrain_risk.maps import build_coarse, slope_deg  # noqa: E402
from terrain_risk.model import fit_quantile  # noqa: E402
from terrain_risk.planner import build_graph, path_to_meters, score_path, shortest_path  # noqa: E402


def test_slope_of_known_ramp():
    y, x = np.mgrid[0:50, 0:50].astype(float)
    z = x * np.tan(np.radians(30))
    assert np.allclose(slope_deg(z, 1.0), 30, atol=1e-6)


def test_coarse_map_hides_a_small_step():
    # flat ground with a 2 m wide steep ditch: invisible at 10 m, obvious at 1 m
    z = np.zeros((100, 100))
    z[:, 50:52] = -3.0
    cm = build_coarse(z, cell=10, limit_deg=25)
    assert cm.true_p95[:, 5].min() > 25
    assert cm.slope[:, 5].max() < cm.true_p95[:, 5].min()
    assert cm.resid_std[:, 5].min() > cm.resid_std[:, 0].max()


def test_quantile_regression_recovers_line():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 400)
    y = 2 + 3 * x + rng.normal(0, 1, 400)
    X = np.stack([np.ones_like(x), x], 1)
    b50 = fit_quantile(X, y, 0.5)
    b90 = fit_quantile(X, y, 0.9)
    assert abs(b50[1] - 3) < 0.2
    assert b90[0] > b50[0]  # higher quantile shifts the line up
    assert 0.85 < (y <= X @ b90).mean() < 0.95


def test_planner_avoids_blocked_cells():
    s = np.zeros((10, 10))
    s[2:8, 5] = 40  # a wall with gaps at the top and bottom
    g = build_graph(s, 10.0, 25.0)
    p = shortest_path(g, 5 * 10 + 0, 5 * 10 + 9)
    assert p is not None
    assert all(not (2 <= i // 10 < 8 and i % 10 == 5) for i in p)


def test_planner_no_path_when_walled_off():
    s = np.zeros((10, 10))
    s[:, 5] = 40
    g = build_graph(s, 10.0, 25.0)
    assert shortest_path(g, 0, 9) is None


def test_score_path_measures_unsafe_meters():
    unsafe = np.zeros((100, 100), bool)
    unsafe[:, 40:50] = True  # a 10 m wide band
    pts = path_to_meters([5 * 10 + c for c in range(10)], 10, 10)  # straight east along row 5
    r = score_path(pts, unsafe)
    assert abs(r["length_m"] - 90) < 1e-9
    assert abs(r["unsafe_m"] - 10) < 0.6
