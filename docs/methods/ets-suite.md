# ConformalETS & Decomposition Suite (11 Models)

`conformalforecasting` includes a complete, distribution-free replacement for every method in Hyndman's exponential smoothing & seasonal decomposition ecosystem:

| Model | Replaces | Key Capabilities |
|---|---|---|
| `ConformalAutoETS` | `forecast::ets` / `AutoETS` | Dual-scale pinball Hedge across additive, multiplicative, damped, Box–Cox, phase-vol, STL, and AR-residual ETS experts |
| `ConformalSES` | `ses` / `ETS(A/M,N,N)` | Simple exponential smoothing with local volatility conformal bands |
| `ConformalHolt` | `holt` / `ETS(A/M,A,N)` | Linear trend exponential smoothing |
| `ConformalDampedHolt` | `holt(damped=TRUE)` | Damped trend + log-space conformal smoothing |
| `ConformalHoltWinters` | `hw(seasonal="additive")` | Additive seasonal Holt–Winters |
| `ConformalMultHoltWinters` | `hw(seasonal="multiplicative")` | Multiplicative relative-error conformal Holt–Winters |
| `ConformalSTLF` | `stlf` | Strictly causal seasonal-trend decomposition + damped ETS |
| `ConformalMSTL` | `mstl` | Strictly causal multi-seasonal decomposition (`seasonal_periods=[24, 168]`) |
| `ConformalTheta` | `thetaf` | Classical Theta line with conformal volatility intervals |
| `ConformalTBATS` | `tbats` | Online Fourier + AR state-space conformal smoother |
| `ConformalTSB` | `tsb` | Teunter–Syntetos–Babai obsolescence-aware intermittent smoother |

All 11 classes support both **non-mutating multi-step `forecast(h, level=...)`** and **strictly causal online streaming via `run(y_test, alpha=0.1)` / `update(y_new)`**.

## Quick Example

```python
import numpy as np
from conformalforecasting import ConformalAutoETS, ConformalHoltWinters, ConformalMSTL

rng = np.random.default_rng(5)
t = np.arange(84, dtype=float)
y = 100.0 + 0.3 * t + 12.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0, 2.0, 84)

# Multi-step forecast (non-mutating)
ets = ConformalAutoETS(seasonal_period=12).fit(y[:72])
fc = ets.forecast(h=6, level=[80, 90])
assert fc.predictions.shape == (6,)
assert fc.intervals.shape == (6, 2, 2)

# Strictly causal streaming replay
stream = ets.run(y[72:], alpha=0.1, batch_size=1)
assert stream.predictions.shape == (12,)
assert 0.0 <= stream.coverage <= 1.0

# Individual replacers
hw = ConformalHoltWinters(seasonal_period=12).fit(y[:72]).forecast(h=6, level=90)
mstl = ConformalMSTL(seasonal_periods=[12]).fit(y[:72]).forecast(h=6, level=90)
assert np.all(hw.lower <= hw.upper) and np.all(mstl.lower <= mstl.upper)
```
