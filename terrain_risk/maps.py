"""Turn a 1 m elevation grid into the coarse map a long-range planner would see.

The planner only gets one cell per `cell` x `cell` meters (10 m by default,
the resolution of the national 1/3 arc-second DEM). For each coarse cell we keep
what a 2.5D elevation map usually stores, plus the "truth" we score against.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def slope_deg(z: np.ndarray, spacing: float) -> np.ndarray:
    """Slope in degrees from an elevation grid (central differences)."""
    gy, gx = np.gradient(z, spacing)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def _blocks(a: np.ndarray, k: int) -> np.ndarray:
    h, w = a.shape
    h2, w2 = h // k, w // k
    return a[: h2 * k, : w2 * k].reshape(h2, k, w2, k).swapaxes(1, 2).reshape(h2, w2, k * k)


@dataclass
class CoarseMap:
    cell: int
    mean_z: np.ndarray      # mean elevation per cell
    slope: np.ndarray       # slope of the coarse surface (what a coarse DEM shows)
    resid_std: np.ndarray   # std of elevation after removing a best-fit plane (roughness)
    z_range: np.ndarray     # max - min elevation inside the cell
    true_p95: np.ndarray    # 95th percentile of the 1 m slope inside the cell (hidden)
    true_unsafe_frac: np.ndarray  # share of 1 m pixels steeper than the limit (hidden)

    def features(self) -> np.ndarray:
        """Features the planner is allowed to use (no hidden truth)."""
        rough = np.degrees(np.arctan(self.resid_std / 1.0))
        return np.stack(
            [np.ones_like(self.slope), self.slope, rough, self.z_range / self.cell],
            axis=-1,
        ).reshape(-1, 4)


def build_coarse(z: np.ndarray, cell: int = 10, limit_deg: float = 25.0) -> CoarseMap:
    fine_slope = slope_deg(z, 1.0)
    zb = _blocks(z, cell)
    mean_z = zb.mean(-1)
    # best-fit plane per cell by least squares, residual std = roughness
    yy, xx = np.mgrid[0:cell, 0:cell]
    A = np.stack([np.ones(cell * cell), xx.ravel(), yy.ravel()], 1).astype(float)
    pinv = np.linalg.pinv(A)
    coef = zb @ pinv.T
    resid = zb - coef @ A.T
    sb = _blocks(fine_slope, cell)
    return CoarseMap(
        cell=cell,
        mean_z=mean_z,
        slope=slope_deg(mean_z, float(cell)),
        resid_std=resid.std(-1),
        z_range=zb.max(-1) - zb.min(-1),
        true_p95=np.percentile(sb, 95, axis=-1),
        true_unsafe_frac=(sb > limit_deg).mean(-1),
    )
