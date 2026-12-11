"""Download and cache 1 m bare-earth elevation tiles from the USGS 3DEP service."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np

SERVICE = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
UTM10N = 26910  # NAD83 / UTM zone 10N, units are meters
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Two 2 km x 2 km tiles of open shrub-steppe ridge country west of Ellensburg, WA.
# Tile "train" fits the hidden-slope model; tile "test" is only used for evaluation.
TILES = {
    "train": (669000, 5201000),
    "test": (672000, 5198000),
}
TILE_M = 2000  # tile edge in meters (1 m pixels)


def _get(url: str, timeout: int = 120) -> bytes:
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # the public server returns 502s now and then
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"download failed after retries: {last}")


def fetch_tile(name: str) -> Path:
    """Download one tile as a float32 GeoTIFF (cached under data/)."""
    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / f"{name}.tif"
    if out.exists():
        return out
    x0, y0 = TILES[name]
    bbox = f"{x0},{y0},{x0 + TILE_M},{y0 + TILE_M}"
    url = (
        f"{SERVICE}?bbox={bbox}&bboxSR={UTM10N}&imageSR={UTM10N}"
        f"&size={TILE_M},{TILE_M}&format=tiff&pixelType=F32&f=json"
    )
    meta = json.loads(_get(url))
    out.write_bytes(_get(meta["href"]))
    return out


def load_tile(name: str) -> np.ndarray:
    """Return the elevation grid in meters, row 0 = north edge, 1 m spacing."""
    import tifffile

    z = tifffile.imread(fetch_tile(name)).astype(np.float64)
    if z.ndim == 3:
        z = z[..., 0]
    if not np.isfinite(z).all() or (z < -1000).any():
        raise ValueError(f"tile {name} has missing elevation values")
    return z
