# terrain-risk

A test of how much dangerous ground a long-range route planner misses when it only has a 10 m elevation map, and whether a small model can guess the hidden steep spots back.

## Why I built this

Most public terrain maps are coarse. A 10 m cell can look like a gentle slope while hiding a 2 m deep gully or a cut bank inside it. I wanted to know how often that actually matters for a ground vehicle choosing a route, using real terrain instead of a made-up grid. I also wanted to try a simple fix: when you can't see the fine detail, predict a high percentile of it instead of the average, so the planner leans toward caution.

## What it does

1. Downloads two 2 km x 2 km tiles of real 1 m bare-earth lidar elevation (USGS 3DEP) from the ridges west of Ellensburg, WA.
2. Makes the 10 m map a planner would see: mean elevation, slope, and roughness for each cell.
3. Marks the truth at 1 m: any ground steeper than 25 degrees counts as unsafe.
4. Fits a linear quantile regression on one tile that guesses the steepest 5% of each cell (its 95th-percentile slope) from the 10 m features.
5. On the other tile, plans 300 routes (start and goal at least 800 m apart) three ways: on the 10 m slope, on the model's guess, and on the true value (a ceiling). Then it drives each route at 0.5 m steps over the 1 m truth and counts the meters spent on unsafe ground.

## Results

Train on the steep tile, test on the gentler one (299 routes that all three planners could finish):

| Planner uses | Unsafe meters per km | Routes with 10 m or more unsafe | Mean route length |
|---|---|---|---|
| 10 m slope | 5.32 | 31.8% | 1,435 m |
| Model's guess | 0.46 | 0.3% | 1,450 m |
| True 95th-percentile slope (ceiling) | 0.39 | 0.0% | 1,451 m |

- On the test tile, 2,188 of 40,000 cells hide steep ground (95th-percentile slope over 25 degrees). The 10 m slope flags only 21% of them. The model flags 93%, and wrongly blocks 1.5% of the safe cells.
- Planning on the model's guess cut unsafe meters per km about 11.5x, and routes got about 1% longer.

The other direction (train on the gentle tile, test on the steep one) is harder. Unsafe meters per km dropped from 2.72 to 0.23, but the model blocked 9% of safe cells, so only 94 routes were possible instead of 113 with the 10 m slope. A model trained on gentle ground is too cautious on steep ground.

All numbers are in `results/results.json` and `results/run_log.txt`.

## Limitations

- Slope is the only hazard. Real off-road risk also comes from rocks, mud, water, vegetation and the vehicle itself. Bare-earth lidar removes vegetation on purpose.
- The 25 degree limit is a round number I picked, not a real vehicle's spec.
- Two tiles from one region. I haven't tested other terrain types.
- The 1 m "truth" is itself smoothed. Anything smaller than about a meter is invisible to all three planners.
- The planner is plain Dijkstra on an 8-connected grid. No vehicle dynamics, no replanning.
- Everything ran on my laptop (about 40 seconds for the full run once the tiles are cached).

## How to run it

```
pip install -r requirements.txt
python -m pytest -q
python scripts/run.py
```

The first run downloads about 34 MB of elevation data into `data/`. Figures go to `site/`.

## Data and privacy

Elevation data comes from the USGS 3D Elevation Program, which is public domain. No personal data is used.
