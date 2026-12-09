# Getting Started

## Installation

`conformalforecasting` requires Python 3.10+ and has **`numpy>=1.22`** as its sole hard dependency:

```bash
pip install conformalforecasting
```

For production throughput (**100×–1,720×** speedups via compiled Numba kernels) and optional `pandas` panel DataFrame support:

```bash
pip install "conformalforecasting[fast]"   # NumPy + Numba
pip install "conformalforecasting[all]"    # NumPy + Numba + pandas
```

## Core API Patterns

Every forecaster in `conformalforecasting` follows a clean, scikit-learn-compatible interface (`get_params`, `set_params`, `clone`, `pickle`, and `deepcopy`):

### 1. Multi-Step Prediction Intervals (`forecast`)

Calling `forecast(h, level=...)` is **non-mutating**—it never alters fitted state, so you can call it repeatedly at different horizons or confidence levels:

```python
import numpy as np
from conformalforecasting import ConformalAutoForecast

rng = np.random.default_rng(42)
t = np.arange(96, dtype=float)
y = 200.0 + 0.8 * t + 18.0 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 5.0, 96)

model = ConformalAutoForecast(season_length=12).fit(y)

# Single confidence level -> intervals shape (h, 2)
res90 = model.forecast(h=12, level=90)
print("Point:", res90.predictions[:3].round(2))
print("90% lower:", res90.lower[:3].round(2))
print("90% upper:", res90.upper[:3].round(2))

# Multiple confidence levels -> intervals shape (h, 2, n_levels)
res_multi = model.forecast(h=12, level=[80, 90, 95])
print("Intervals shape:", res_multi.intervals.shape)  # (12, 2, 3)
```

### 2. Full Arbitrary Quantile Fans (`forecast_quantiles`)

All five `ConformalAuto*` models and all six intermittent models expose `forecast_quantiles(h, quantiles=...)`, returning `(point, q_grid)` with guaranteed monotone non-crossing columns:

```python
quantiles = (0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995)
point, q_grid = model.forecast_quantiles(h=12, quantiles=quantiles)
assert q_grid.shape == (12, 9)
```

### 3. Exogenous Covariates (`X` and `X_future`)

Pass calendar indicators, holiday flags, SNAP/promo features, or macro regressors directly via `fit(y, X=X_train)` and `forecast(h, X_future=X_fut)`:

```python
X_train = np.column_stack([(np.arange(96) % 12 == 11).astype(float)])  # December promo flag
X_future = np.column_stack([(np.arange(96, 108) % 12 == 11).astype(float)])

model_x = ConformalAutoForecast(season_length=12).fit(y, X=X_train)
fc_x = model_x.forecast(h=12, level=[80, 90], X_future=X_future)
```

### 4. Streaming / Rolling-Origin Evaluation (`run` & `update`)

The ETS family (`ConformalAutoETS`, `ConformalSES`, `ConformalMSTL`, etc.) also supports strictly causal streaming replay via `run(y_test, alpha=0.1, batch_size=1)` and incremental `update(y_new)`:

```python
from conformalforecasting import ConformalAutoETS

ets = ConformalAutoETS(seasonal_period=12).fit(y[:72])
stream = ets.run(y[72:], alpha=0.1, batch_size=1)
print(f"Empirical 90% coverage: {stream.coverage:.1%}")
```

## Migrating from `statsforecast`

`ConformalForecast` accepts the exact same long-format `(unique_id, ds, y)` `pandas.DataFrame` schema as `StatsForecast`—without `pyarrow`, `fugue`, or `statsmodels`:

```python
# Before (statsforecast)
# sf = StatsForecast(models=[AutoARIMA(season_length=12), AutoETS(season_length=12)], freq="MS")
# preds = sf.forecast(df=df, h=12, level=[80, 90, 95])

# After (conformalforecasting)
from conformalforecasting import ConformalForecast, ConformalAutoARIMA, ConformalAutoETS

cf = ConformalForecast(
    models=[ConformalAutoARIMA(season_length=12), ConformalAutoETS(seasonal_period=12)],
    freq="MS",
    n_jobs=4,
)
preds = cf.forecast(df, h=12, level=[80, 90, 95])
```

## Which Model Should I Pick?

| Scenario | Recommended Model |
|---|---|
| General-purpose automatic forecasting (unknown regime) | `ConformalAutoForecast` |
| High-throughput seasonal panels / ARIMA workloads | `ConformalAutoARIMA` |
| Complex or multi-seasonal cycles (`m=[24, 168]`) | `ConformalAutoTBATS`, `ConformalAutoMFLES`, or `ConformalMSTL` |
| Classical Hyndman ETS state-space / streaming updates | `ConformalAutoETS` (or `ConformalSES`, `ConformalHolt`, `ConformalHoltWinters`) |
| Sparse / intermittent retail & spare-parts demand | `ConformalAutoIntermittent` (or `ConformalCrostonSBA`, `ConformalIMAPA`, `ConformalTSB`) |
| Ultra-fast lightweight baseline | `ConformalAutoTheta` |
