# Multi-Series Panel API (`ConformalForecast`)

`ConformalForecast` provides drop-in multi-series forecasting ergonomics inspired by Nixtla's `StatsForecast` — supporting plain Python `dict`s, 2D `numpy.ndarray`s, and optional long-format `(unique_id, ds, y)` `pandas.DataFrame`s with zero heavy transitive dependencies.

## Key Features

- **Zero-Bloat Inputs:** Pass `{uid: np.ndarray}`, a `(n_series, T)` NumPy matrix, or a `pandas.DataFrame` with `unique_id`, `ds`, and `y` columns (plus optional exogenous columns via `X_df`).
- **One-Step or Two-Step Workflow:** Call `cf.forecast(df, h=12, level=[80, 90, 95])` directly, or `cf.fit(df)` followed by `cf.predict(h=12, level=[80, 90, 95])`.
- **Thread-Safe Parallelism (`n_jobs`):** Automatically warms up optional Numba JIT caches on the main thread before fanning out across worker threads.

## Quick Example (Dict, NumPy & Pandas)

```python
import numpy as np
from conformalforecasting import (
    ConformalAutoARIMA,
    ConformalAutoForecast,
    ConformalForecast,
)

rng = np.random.default_rng(7)
t = np.arange(72, dtype=float)
y_a = 100.0 + 0.5 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0, 2.0, 72)
y_b = 50.0 + 0.2 * t + 6.0 * np.cos(2.0 * np.pi * t / 12.0) + rng.normal(0, 1.5, 72)

panel = ConformalForecast(
    models=[
        ConformalAutoForecast(season_length=12),
        ConformalAutoARIMA(season_length=12),
    ],
    freq="MS",
    n_jobs=2,
)

# 1. Plain Python dict (zero pandas required)
res_dict = panel.forecast({"SKU_A": y_a, "SKU_B": y_b}, h=6, level=[80, 90])
assert set(res_dict.keys()) == {"SKU_A", "SKU_B"}
assert res_dict["SKU_A"]["ConformalAutoForecast"].predictions.shape == (6,)

# 2. 2D NumPy matrix
res_np = panel.forecast(np.vstack([y_a, y_b]), h=6, level=90)
assert set(res_np.keys()) == {0, 1}
```
