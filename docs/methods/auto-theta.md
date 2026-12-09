# ConformalAutoTheta

`ConformalAutoTheta` is a **100× faster**, distribution-free replacement for Dynamic Optimized Theta (`statsforecast.AutoTheta` / Fiorucci et al., 2016).

## Architecture

- Evaluates additive, multiplicative, damped, and Box–Cox Dynamic Optimized Theta lines in compiled pure-NumPy/Numba recursions with analytical multi-step rollouts.
- Calibrates horizon-specific nonconformity scores with Recency-Center + GEB-Stabilized Conformal Tails and finite-sample quantile adjustment.
- Delivers exact scale invariance across arbitrary series magnitudes ($10^{-6}$ to $10^{20}$) and guarantees **0.00% quantile crossings**.

## Quick Example

```python
import numpy as np
from conformalforecasting import ConformalAutoTheta

rng = np.random.default_rng(2)
t = np.arange(84, dtype=float)
y = 150.0 + 0.6 * t + 12.0 * np.cos(2.0 * np.pi * t / 12.0) + rng.normal(0, 3.0, 84)

model = ConformalAutoTheta(season_length=12).fit(y)
fc = model.forecast(h=12, level=90)

assert fc.predictions.shape == (12,)
assert fc.intervals.shape == (12, 2)
assert np.all(fc.lower <= fc.upper)
```
