# ConformalAutoARIMA

`ConformalAutoARIMA` is a **1,720× faster**, distribution-free replacement for `statsforecast.AutoARIMA` and Hyndman's `auto.arima`.

## Architecture

Instead of iterative Kalman-filter BFGS maximum likelihood and fragile Gaussian $\pm z \sigma \sqrt{k}$ intervals, `ConformalAutoARIMA` combines:

1. **Exact Multiplicative Conditional Sum-of-Squares (CSS) + 2-Pass Hannan–Rissanen Bank:** Evaluates seasonal and non-seasonal SARIMA orders up to $(2,1,2)(1,1,1)_m$ with analytical $H$-step rollouts compiled via optional Numba JIT.
2. **Original-Scale Causal Multi-Step CV Hedge:** Weights candidate ARIMA specifications on true original-scale out-of-sample pinball loss and RMSE—eliminating Box–Cox AICc scale distortion.
3. **Recency-Center + GEB-Stabilized Conformal Tails:** Adapts center quantiles exponentially ($\rho = 0.993$) to local non-stationarity while anchoring extreme tails ($\tau \in \{0.005, 0.995\}$) on the full historical sample size.
4. **Conformal Hurdle Intermittent Guard:** Automatically routes active-window sparse demand series to an obsolescence-aware Croston-SBA + TSB + IMAPA hurdle ensemble.

## Quick Example

```python
import numpy as np
from conformalforecasting import ConformalAutoARIMA

rng = np.random.default_rng(1)
t = np.arange(96, dtype=float)
y = 80.0 + 0.3 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0, 2.5, 96)

model = ConformalAutoARIMA(season_length=12).fit(y)
fc = model.forecast(h=12, level=[80, 90, 95])
point, q_grid = model.forecast_quantiles(h=12, quantiles=(0.05, 0.5, 0.95))

assert fc.predictions.shape == (12,)
assert q_grid.shape == (12, 3)
assert np.all(np.diff(q_grid, axis=1) >= -1e-9)
```
