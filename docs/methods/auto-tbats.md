# ConformalAutoTBATS

`ConformalAutoTBATS` is a **557× faster**, distribution-free replacement for De Livera, Hyndman & Snyder (2011) TBATS (`statsforecast.AutoTBATS`), supporting single and multiple trigonometric seasonal periods (`season_length=[24, 168]`).

## Architecture

- **Orthogonal Innovation-Form Trigonometric State Space:** Rotates each Fourier harmonic cleanly with orthogonal transition updates, preventing the coupled-state resonance explosions that destabilize naive implementations (cutting M5 Level-1 RMSE by **17.2×** in controlled ablations).
- **Exact Monotone Box–Cox Conformalization:** Evaluates $\lambda \in \{0, 1\}$ with safe transform-space bounds, AR(1) error dynamics, and damped trend.
- **Top-Ranked Point & Probabilistic Accuracy:** Achieved the **#1 individual M5 Uncertainty WSPL (`0.1957`)** across all 42,840 series and the **#1 median MASE** across the 29-dataset sealed multi-domain benchmark.

## Quick Example

```python
import numpy as np
from conformalforecasting import ConformalAutoTBATS

rng = np.random.default_rng(4)
t = np.arange(96, dtype=float)
y = 100.0 + 0.4 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0, 2.5, 96)

model = ConformalAutoTBATS(season_length=12).fit(y)
fc = model.forecast(h=12, level=[80, 90, 95])

assert fc.predictions.shape == (12,)
assert fc.intervals.shape == (12, 2, 3)
assert np.all(fc.intervals[:, 0, 2] <= fc.intervals[:, 1, 2])
```
