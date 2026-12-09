# ConformalForecasting

**Blazing-fast, distribution-free probabilistic time-series forecasting — 22 conformal statistical forecasters behind one clean, zero-bloat Python API.**

`conformalforecasting` replaces classical parametric statistical suites (`statsforecast`, Hyndman's `forecast` / `fable`) with strictly causal, distribution-free conformal engines that require **only `numpy>=1.22`** as a hard dependency (with optional `numba>=0.59` for **100×–1,720×** speedups and optional `pandas` for drop-in multi-series DataFrame panels).

![Sealed 29-Dataset Friedman-Nemenyi Podium and Coverage](img/sealed_29ds_podium.png)

## Why ConformalForecasting?

- **Sweeps the Podium Across 30 Real-World Public Datasets:** On a blind held-out benchmark of **312 untouched series across 29 Monash & ETT/LTSF datasets**, `ConformalAutoForecast`, `ConformalAutoARIMA`, and `ConformalAutoTBATS` take **#1, #2, and #3** in exact midrank Friedman–Nemenyi rankings across sWIS ($\chi^2 = 318.36, p = 7.24 \times 10^{-65}$), sPL9, and MASE with **0.0% failures** and **88.2%–91.1%** empirical 90% coverage—with both #1 and #2 statistically beating `sf.AutoETS` by more than $\mathrm{CD}_{0.05}$, while `statsforecast` AutoARIMA/AutoMFLES/AutoTBATS time out on **53.5%–70.5%** of series.
- **M5 Competition Breakthrough (All 42,840 Series):** `ConformalAutoForecast + Calendar X` runs all 42,840 official M5 series in **298.4 s on 6 CPU cores**, closing **61.8%** of the Accuracy WRMSSE gap and **55.1%** of the Uncertainty WSPL gap to Kaggle Top-50 ML winners with zero gradient boosting or deep learning.
- **6-for-6 Intermittent Demand Sweep:** Cuts WSPL by **-18.7% to -22.6%** over `statsforecast` across every intermittent model (`CrostonClassic`, `CrostonOptimized`, `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA`) and rescues 95% coverage from **69.9%–70.8%** to **94.7%–95.4%** in **<0.65 ms/series**.
- **Guaranteed Non-Crossing Quantiles:** Every multi-step interval and quantile fan applies monotone Chernozhukov rearrangement (**0.00% quantile crossings**).

## Install in 5 Seconds

```bash
# Pure NumPy (zero heavy dependencies)
pip install conformalforecasting

# Recommended: with Numba JIT acceleration
pip install "conformalforecasting[fast]"

# Full stack (Numba + optional pandas panel support)
pip install "conformalforecasting[all]"
```

## 3-Line Quickstart

```python
import numpy as np
from conformalforecasting import ConformalAutoForecast

t = np.arange(120, dtype=float)
y = 100.0 + 0.5 * t + 15.0 * np.sin(2 * np.pi * t / 12) + np.random.default_rng(0).normal(0, 4.0, 120)

fc = ConformalAutoForecast(season_length=12).fit(y).forecast(h=12, level=[80, 90, 95])
print(fc.predictions.round(2))
```

## Complete Model Inventory (22 Forecasters)

| Family | Models | Page |
|---|---|---|
| **Unified Auto** | `ConformalAutoForecast` | [ConformalAutoForecast](methods/auto-forecast.md) |
| **Auto Statistical** | `ConformalAutoARIMA`, `ConformalAutoTheta`, `ConformalAutoMFLES`, `ConformalAutoTBATS` | [AutoARIMA](methods/auto-arima.md) · [AutoTheta](methods/auto-theta.md) · [AutoMFLES](methods/auto-mfles.md) · [AutoTBATS](methods/auto-tbats.md) |
| **ETS & Decomposition** | `ConformalAutoETS`, `ConformalSES`, `ConformalHolt`, `ConformalDampedHolt`, `ConformalHoltWinters`, `ConformalMultHoltWinters`, `ConformalSTLF`, `ConformalMSTL`, `ConformalTheta`, `ConformalTBATS`, `ConformalTSB` | [ConformalETS Suite](methods/ets-suite.md) |
| **Intermittent Demand** | `ConformalCrostonClassic`, `ConformalCrostonOptimized`, `ConformalCrostonSBA`, `ConformalADIDA`, `ConformalIMAPA`, `ConformalAutoIntermittent` | [Intermittent Suite](methods/intermittent.md) |
| **Multi-Series Panels** | `ConformalForecast` | [Panel API](methods/panel.md) |

## Next Steps

- New to the library? Start with [Getting Started](getting-started.md).
- Migrating from Nixtla's `StatsForecast`? Jump straight to the [Panel API](methods/panel.md).
- Want the math behind Recency-Center + GEB-Stabilized Tails and Barber et al. (2023)? Read [Mathematical Foundations](theory.md).
- Inspect full M5 + 29-dataset statistical tests in [Benchmarks](benchmarks.md) or browse the [API Reference](api.md).
