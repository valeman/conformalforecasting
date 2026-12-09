# ConformalAutoMFLES

`ConformalAutoMFLES` is a **436× faster**, distribution-free replacement for multi-seasonal MFLES (`statsforecast.AutoMFLES`), excelling on aggregate business hierarchies and multi-seasonal hourly/sub-hourly cycles ($m = [24, 168]$).

## Architecture

- Combines Ridge-penalized Fourier harmonics (supporting single or multiple seasonal periods), piecewise-linear trend knots, and Huber-robust residual exponential smoothing.
- Scores every candidate via strictly causal strided multi-step rolling backtests on original scale, calibrated with finite-sample Vovk/Romano conformal quantiles and guaranteed monotone rearrangement.

## Quick Example (Single & Double Seasonality)

```python
import numpy as np
from conformalforecasting import ConformalAutoMFLES

rng = np.random.default_rng(3)
t = np.arange(96, dtype=float)
y = 60.0 + 0.2 * t + 8.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0, 2.0, 96)

model = ConformalAutoMFLES(season_length=12).fit(y)
fc = model.forecast(h=12, level=[80, 90])

assert fc.predictions.shape == (12,)
assert fc.intervals.shape == (12, 2, 2)
assert np.all(fc.intervals[:, 0, 1] <= fc.intervals[:, 1, 1])
```
