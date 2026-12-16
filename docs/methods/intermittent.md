# Conformal Intermittent & Renewal Demand Suite (7 Models + Auto)

Standard symmetric prediction intervals break down catastrophically on sparse retail and spare-parts demand (falling to **69.9%–70.8%** empirical 95% coverage in `statsforecast`, and under-covering cumulative lead-time demand). `conformalforecasting` ships a complete **Conformal Hurdle + Exact Discrete Negative-Binomial Renewal + Block-Conformal Cumulative Lead-Time** suite with NumPy as the sole hard dependency:

- `ConformalCrostonClassic` — Classical Croston (1972) with Conformal Hurdle & Lead-Time quantiles
- `ConformalCrostonOptimized` — Optimized-smoothing Croston with Syntetos–Boylan correction
- `ConformalCrostonSBA` — Syntetos–Boylan Approximation (2005)
- `ConformalTSB` — Teunter–Syntetos–Babai (2011) obsolescence-aware probability decay
- `ConformalADIDA` — Aggregate–Disaggregate Intermittent Demand Approach (2011)
- `ConformalIMAPA` — Multiple Aggregation Prediction Algorithm (2015)
- `ConformalRenewal` — Exact closed-form $O(H^2)$ Discrete Negative-Binomial Renewal DP with recency-adaptive right-censored arrival estimation, continuous Bayesian survival, and Block-Conformal lead-time calibration
- `ConformalAutoIntermittent` — Flagship causal multi-origin pinball-loss CV Hedge ensemble across Croston-SBA, survival-aware TSB, Exact NB Renewal, self-exciting Markov–Hawkes clustering, and causally-gated damped trend

## Quick Example (Per-Step & Cumulative Lead-Time Demand)

```python
import numpy as np
from conformalforecasting import (
    ConformalAutoIntermittent,
    ConformalCrostonSBA,
    ConformalIMAPA,
    ConformalRenewal,
    ConformalTSB,
)

rng = np.random.default_rng(6)
mask = rng.random(120) < 0.25
y = np.where(mask, rng.poisson(3.0, 120).astype(float) + 1.0, 0.0)

auto_int = ConformalAutoIntermittent(season_length=7).fit(y)
fc = auto_int.forecast(h=14, level=[80, 90, 95])
point, q_grid = auto_int.forecast_quantiles(h=14, quantiles=(0.05, 0.5, 0.95))

assert fc.predictions.shape == (14,)
assert np.all(fc.predictions >= 0.0)
assert np.all(fc.intervals[:, 0, 2] >= 0.0)
assert np.all(np.diff(q_grid, axis=1) >= -1e-9)

# Cumulative demand over frequency-multiple lead times (1D, 3D, 1W, 2W)
ren = ConformalRenewal(season_length=7).fit(y)
lt_forecasts = ren.forecast_lead_times([1, 3, 7, 14], quantiles=(0.05, 0.5, 0.90, 0.95))
for L, (d_hat, q_cum) in lt_forecasts.items():
    assert d_hat >= 0.0 and np.all(np.diff(q_cum) >= -1e-9)

sba = ConformalCrostonSBA().fit(y).forecast(h=14, level=95)
tsb = ConformalTSB().fit(y).forecast_cumulative(lead_time=14, level=95)
imapa = ConformalIMAPA().fit(y).forecast(h=14, level=95)
assert np.all(sba.lower <= sba.upper) and np.all(imapa.lower <= imapa.upper)
assert np.all(tsb.lower <= tsb.upper)
```
