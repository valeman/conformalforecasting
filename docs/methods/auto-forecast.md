# ConformalAutoForecast

`ConformalAutoForecast` is the flagship unified forecaster of `conformalforecasting`. It profiles every time series strictly causally and routes it to the optimal distribution-free conformal architecture:

- **Dormant / Flat-Plateau Series:** Detects extended trailing plateaus (such as discontinued SKUs or flatlined sensors) and emits exact plateau forecasts with tight recency-weighted empirical bands.
- **Intermittent Non-Negative Series:** Uses an active-window intermittency detector (ignoring pre-launch leading zeros) to route sparse count demand to our obsolescence-aware **Conformal Hurdle** ensemble (`CrostonSBA + TSB + IMAPA`).
- **Short / Yearly Series ($m = 1, n < 60$):** Runs a compiled causal **Damped-Trend Holt + Log-Holt + SES** conformal engine with finite-sample conformal quantiles.
- **Dense, Seasonal & Multi-Seasonal Series:** Combines **five orthogonal conformal families** — `ConformalAutoTBATS`, `ConformalAutoMFLES`, `ConformalAutoTheta`, `ConformalAutoARIMA`, and a compiled analytical multi-step **`FastETS`** state-space engine — via **robust median-blended quantile aggregation** (55% weighted mean + 45% median) with monotone Chernozhukov rearrangement (**0.00% crossings**).
- **Exogenous Covariates (`X` / `X_future`):** Supports optional calendar, holiday, promotion, SNAP, or macro regressors via a causal log-linear Ridge de-calendarizer.

## Quick Example

```python
import numpy as np
from conformalforecasting import ConformalAutoForecast

rng = np.random.default_rng(0)
t = np.arange(96, dtype=float)
promo = (t % 12 == 11).astype(float)
y = 120.0 + 0.5 * t + 14.0 * np.sin(2.0 * np.pi * t / 12.0) + 18.0 * promo + rng.normal(0, 3.0, 96)

X_tr = promo[:, None]
X_fu = ((np.arange(96, 108) % 12) == 11).astype(float)[:, None]

model = ConformalAutoForecast(season_length=12).fit(y, X=X_tr)
fc = model.forecast(h=12, level=[80, 90, 95], X_future=X_fu)

assert fc.predictions.shape == (12,)
assert fc.intervals.shape == (12, 2, 3)
assert np.all(fc.intervals[:, 0, 2] <= fc.intervals[:, 1, 2])
```

## Full Quantile Fan

```python
qs = (0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995)
point, q_grid = model.forecast_quantiles(h=12, quantiles=qs, X_future=X_fu)
assert q_grid.shape == (12, 9)
assert np.all(np.diff(q_grid, axis=1) >= -1e-9)
```
