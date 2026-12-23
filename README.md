<div align="center">

> **Official Conformal Prediction Hub:** **[ConformalPrediction.com](https://conformalprediction.com/)** — Books, Blazing-Fast `pyconformal` & `conformalforecasting`, Guides, 24-Question FAQ, Audited Literature Directory (`/awesome/`) & Live Benchmarks ([ConformalBenchmark.org](https://conformalbenchmark.org/)).  
> **Free 28-Page Book Samplers:** [Probabilistic Forecasting with Conformal Prediction in Python ↓](https://conformalprediction.com/samples/probabilistic-forecasting-with-conformal-prediction-sample.pdf) · [Applied Conformal Prediction ↓](https://conformalprediction.com/samples/applied-conformal-prediction-sample.pdf)


# ConformalForecasting

**Blazing-Fast, Distribution-Free Probabilistic Time-Series Forecasting**

[![PyPI version](https://img.shields.io/pypi/v/conformalforecasting.svg?color=0072B2)](https://pypi.org/project/conformalforecasting/)
[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-009E73.svg)](https://valeman.github.io/conformalforecasting/)
[![Python 3.10–3.14](https://img.shields.io/pypi/pyversions/conformalforecasting.svg)](https://pypi.org/project/conformalforecasting/)
[![License: MIT](https://img.shields.io/badge/License-MIT-009E73.svg)](LICENSE)
[![CI](https://github.com/valeman/conformalforecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/valeman/conformalforecasting/actions/workflows/tests.yml)

**23 distribution-free conformal statistical forecasters — replacing AutoETS, AutoARIMA, AutoTheta, AutoMFLES, AutoTBATS, MSTL, and intermittent/renewal demand suites with pure NumPy as the sole hard dependency.**

*100×–1,720× faster · 0.0% failures across 30 public datasets · 0.00% quantile crossings · Exact empirical coverage · [Read the Docs →](https://valeman.github.io/conformalforecasting/)*

<br>

<img src="https://raw.githubusercontent.com/valeman/conformalforecasting/main/assets/sealed_29ds_podium.png" alt="ConformalForecasting Sealed 29-Dataset Friedman-Nemenyi Podium and Coverage" width="96%">

</div>

---

## Why ConformalForecasting?

Classical statistical forecasting libraries (`statsforecast`, Hyndman's `forecast` / `fable`) suffer from three structural bottlenecks in modern production forecasting:

1. **Slow iterative MLE & timeouts:** `statsforecast.AutoARIMA`, `AutoMFLES`, and `AutoTBATS` time out or fail on **53.5%–70.5%** of diverse real-world series under a 15 s/series budget.
2. **Broken Gaussian prediction intervals:** Parametric `±z·σ√k` intervals systematically under-cover on skewed, heavy-tailed, seasonal, and intermittent demand series (dropping to **69.9%–83.4%** on nominal 90%–95% targets).
3. **Heavy dependency stacks:** Transitive C++/Arrow/Fugue dependencies complicate lightweight deployments and serverless containers.

**ConformalForecasting** solves all three from first principles:

- **23 production conformal models in one unified package:** Flagship `ConformalAutoForecast`, `ConformalAutoARIMA`, `ConformalAutoTheta`, `ConformalAutoMFLES`, `ConformalAutoTBATS`, all 10 Hyndman ETS & decomposition replacers (`ConformalAutoETS`, `ConformalSES`, `ConformalHolt`, `ConformalDampedHolt`, `ConformalHoltWinters`, `ConformalMultHoltWinters`, `ConformalSTLF`, `ConformalMSTL`, `ConformalTheta`, `ConformalTBATS`), and the complete 8-model intermittent & renewal demand suite (`ConformalCrostonClassic`, `ConformalCrostonOptimized`, `ConformalCrostonSBA`, `ConformalTSB`, `ConformalADIDA`, `ConformalIMAPA`, `ConformalRenewal`, `ConformalAutoIntermittent`) with cumulative lead-time forecasting (`forecast_cumulative()`, `forecast_lead_times()`, `fva_lead_time()`).
- **Analytical Neural-Basis Conformal Forecasters (`ConformalNBEATS`, `ConformalNHITS`):** Pure-NumPy, zero-PyTorch closed-form realizations of N-BEATS (Oreshkin et al., ICLR 2020) and N-HiTS (Challu et al., AAAI 2023) with native direct $k$-step conformal pools and online ACI (`-22.5%` WIS, `-24.1%` MASE, `-83.4%` fewer miscalibrated datasets, and `~670×` faster than the 180-model PyTorch N-BEATS ensemble; `0.226s` median CPU across 128 blind UCFB Sealed Lockbox datasets with `0` faults).
- **Recency-Center + GEB-Stabilized Conformal Tails:** Combines exponentially recency-weighted nonconformity scores at center quantiles (minimizing total-variation drift under non-stationarity via Barber et al., 2023) with full-history empirical stabilization at extreme tails (95%–99.5%) and isotonic rearrangement (**0.00% quantile crossings guaranteed**).
- **Conformal Hurdle Intermittent Demand Routing:** Automatically detects active-window intermittency and SKU obsolescence without hurting trending, leading-zero, or dense seasonal series.
- **Zero-bloat architecture:** Pure `numpy>=1.22` is the sole hard dependency; optional `numba>=0.59` (`[fast]`) unlocks compiled kernels, and optional `pandas` (`[pandas]`) or `polars` (`[polars]`) enables drop-in long-format `(unique_id, ds, y)` panel forecasting, rolling-origin `cross_validation()`, and `evaluate()`.

---

## Installation

```bash
# Lightweight pure-NumPy install (zero heavy dependencies)
pip install conformalforecasting

# Recommended: with Numba JIT acceleration (100x-1,720x speedups)
pip install "conformalforecasting[fast]"

# With optional pandas + Polars DataFrame panel support
pip install "conformalforecasting[all]"
```

---

## Quickstart

### 1. Single-Series Forecasting (3 Lines of Code)

```python
import numpy as np
from conformalforecasting import ConformalAutoForecast

# Monthly seasonal demand
t = np.arange(120, dtype=float)
y = 100.0 + 0.5 * t + 15.0 * np.sin(2 * np.pi * t / 12) + np.random.default_rng(0).normal(0, 4.0, 120)

model = ConformalAutoForecast(season_length=12).fit(y)
fc = model.forecast(h=12, level=[80, 90, 95])

print("Point forecast:", fc.predictions.round(2))
print("90% lower:", fc.intervals[:, 0, 1].round(2))
print("90% upper:", fc.intervals[:, 1, 1].round(2))
```

### 2. Multi-Series Panel Forecasting, Cross-Validation & Evaluation (pandas / Polars / Dict)

`ConformalForecast` works natively with plain Python dicts, 2D NumPy arrays, **`pandas.DataFrame`**, or **`polars.DataFrame`** panels in standard `(unique_id, ds, y)` format:

```python
from conformalforecasting import (
    ConformalForecast,
    ConformalAutoForecast,
    ConformalAutoARIMA,
    ConformalAutoETS,
    ConformalAutoTBATS,
    evaluate,
)

cf = ConformalForecast(
    models=[
        ConformalAutoForecast(season_length=12),
        ConformalAutoARIMA(season_length=12),
        ConformalAutoETS(seasonal_period=12),
        ConformalAutoTBATS(season_length=12),
    ],
    freq="MS",
    n_jobs=4,
)

# Works with pandas DataFrame, Polars DataFrame, OR dict {uid: array}
forecasts = cf.forecast(df, h=12, level=[80, 90, 95])

# Strictly causal rolling-origin cross-validation + probabilistic evaluation
cv = cf.cross_validation(df, h=12, step_size=6, n_windows=3, level=[80, 90, 95])
scores = evaluate(cv, train_df=df, season_length=12)  # MAE, RMSE, sMAPE, MASE, WIS, CRPS, cov_80/90/95
```

### 3. Exogenous Calendar / Promo Covariates & Full Quantile Fans

```python
from conformalforecasting import ConformalAutoForecast

model = ConformalAutoForecast(season_length=7).fit(y_train, X=X_train)
point, q_grid = model.forecast_quantiles(
    h=28,
    quantiles=(0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995),
    X_future=X_future,
)
```

---

## Verified Benchmarks

### 1. Full-Corpus 2,782-Dataset Online Streaming Benchmark (11 Quantile Levels, 0 Failures)

Evaluated strictly causally across **2,782 common real-world datasets** spanning **4 collections weighted equally at 25% each** (2,652 BOOM telemetry datasets, 56 LOTSA/classic datasets, 46 TIME datasets, and 28 fev/GiftEval/Chronos datasets) — sweeping **#1 through #6 out of 84 forecasting and conformal methods** with **0 failed, 0 NaN, 0 refused, and 0 infinite series** across all six models (clipped [0.01, 100] geometric-mean WIS, 2,000-draw paired bootstrap 95% CIs):

| Rank | Model | Rel. WIS vs Split (95% CI) | Rel. WIS vs Laplace (95% CI) | Win % vs Laplace | MAE / Laplace | W90 / Laplace | Cov95 / Cov90 | Zero-BOOM Core (130 ds) vs Laplace | Faults / NaN |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **ConformalAutoETS** | **0.576** [0.524, 0.624] | **0.626** [0.575, 0.676] | **90.1%** | **0.557×** | **0.349×** | 93.2% / 89.8% | **0.645** (99.2% wins) | **0 / 0** |
| **2** | **ConformalAutoForecast** | **0.601** [0.549, 0.650] | **0.650** [0.596, 0.699] | **90.7%** | **0.653×** | **0.509×** | **95.2% / 91.1%** | **0.645** (96.9% wins) | **0 / 0** |
| **3** | **ConformalAutoARIMA** | **0.610** [0.558, 0.658] | **0.660** [0.607, 0.714] | **90.6%** | **0.655×** | **0.518×** | **95.1% / 91.0%** | **0.658** (96.2% wins) | **0 / 0** |
| **4** | **ConformalAutoTheta** | **0.624** [0.572, 0.674] | **0.676** [0.618, 0.728] | **85.0%** | **0.673×** | **0.574×** | **95.1% / 90.9%** | **0.672** (96.2% wins) | **0 / 0** |
| **5** | **ConformalAutoMFLES** | **0.634** [0.579, 0.685] | **0.688** [0.637, 0.739] | **89.3%** | **0.704×** | **0.532×** | **95.0% / 90.9%** | **0.678** (96.2% wins) | **0 / 0** |
| **6** | **ConformalAutoTBATS** | **0.654** [0.596, 0.709] | **0.708** [0.649, 0.760] | **84.0%** | **0.692×** | **0.574×** | **95.2% / 91.0%** | **0.710** (93.1% wins) | **0 / 0** |
| — | Laplace (skaters) | 0.912 [0.821, 1.004] | 1.000 [1.000, 1.000] | — | 1.000× | 1.000× | 94.8% / 91.3% | 1.000 | 0 / 0 |
| — | SplitConformal | 1.000 [1.000, 1.000] | 1.097 [0.993, 1.210] | 35.4% | 1.332× | 0.997× | 92.5% / 87.5% | 1.018 | 0 / 0 |

*Live dual-horizon leaderboard (Track A 336 units across 7 equal-weight pillars & Track B 242 multi-step views / 2,534 windows, where `ConformalAutoForecast`, `ConformalAutoARIMA`, and `ConformalAutoETS` rank #1–#3 on Track A and #1–#4 open-source on Track B): [conformalbenchmark.org](https://conformalbenchmark.org).*

---

### 2. Multi-Domain Held-Out Multi-Step Benchmark (29 Datasets, 312 Untouched Series)

Evaluated blind across **312 completely untouched held-out test series** spanning **29 real-world public datasets** (Monash Forecasting Archive + ETT/LTSF across 9 domains and 7 frequencies from half-hourly to yearly; 15 s/series budget vs. `statsforecast 2.1.1`):

| Model | Completed | Fail % | Med MASE | Med sPL9 | Med sWIS | Cov90 (target 90%) | Cov95 (target 95%) | Mean ms | Friedman sWIS Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ConformalAutoForecast** | **312 / 312** | **0.0%** | **0.7524** | **0.1350** | **0.3336** | **91.1%** | **93.7%** | **245.8** | **#1 (3.445)** |
| **ConformalAutoARIMA** | **312 / 312** | **0.0%** | 0.7642 | 0.1377 | 0.3395 | **90.7%** | **93.2%** | **59.5** | **#2 (3.611)** |
| **ConformalAutoTBATS** | **312 / 312** | **0.0%** | 0.7560 | 0.1354 | 0.3340 | **88.2%** | 91.9% | **54.7** | **#3 (3.870)** |
| `sf.AutoETS` | 308 / 312 | 1.3% | 0.8028 | 0.1381 | 0.3453 | 87.2% | 90.4% | 3,079.5 | #4 (4.401) |
| ConformalAutoTheta | **312 / 312** | **0.0%** | 0.8445 | 0.1440 | 0.3576 | 87.3% | 90.9% | **36.6** | #5 (4.492) |
| `sf.AutoTheta` | 311 / 312 | 0.3% | 0.8393 | 0.1475 | 0.3681 | 84.6% | 88.0% | 1,087.2 | #6 (4.710) |
| ConformalAutoMFLES | **312 / 312** | **0.0%** | 0.8277 | 0.1584 | 0.3933 | 86.5% | 90.1% | **85.8** | #7 (5.137) |
| `sf.SeasonalNaive` | 312 / 312 | 0.0% | 1.0525 | 0.1689 | 0.4224 | 85.1% | 89.1% | 11.1 | #8 (6.336) |
| `sf.AutoARIMA`\* | 145 / 312 | **53.5%** | 0.7773\* | 0.1323\* | 0.3295\* | 81.2%\* | 86.4%\* | 5,636.2 | — |
| `sf.AutoMFLES`\* | 112 / 312 | **64.1%** | 1.0051\* | 0.1577\* | 0.3826\* | 77.1%\* | 79.4%\* | 3,463.1 | — |
| `sf.AutoTBATS`\* | 92 / 312 | **70.5%** | 0.7594\* | 0.1249\* | 0.3124\* | 83.4%\* | 87.3%\* | 8,669.8 | — |

*\*Survivorship-biased subset (excludes the 53.5%–70.5% harder series where these baselines failed or timed out). Exact midrank Friedman test on N = 307 common series: sWIS χ² = 318.36, p = 7.24 × 10⁻⁶⁵, Nemenyi CD₀.₀₅ = 0.599 — **#1 `ConformalAutoForecast` (3.445)** and **#2 `ConformalAutoARIMA` (3.611)** both beat **#4 `sf.AutoETS` (4.401)** by more than CD₀.₀₅, and sweep #1–#3 on sPL9 and MASE as well. On strict paired Wilcoxon intersections, `ConformalAutoForecast` beats `sf.AutoETS` on **20 / 29 datasets** (61.0% sWIS win, p = 5.5 × 10⁻⁵; 55.8% MASE win, p = 0.014; 12.5× faster; non-flat N = 292 gm_sWIS = 0.9084, p = 1.8 × 10⁻³), `sf.AutoTheta` (22 / 29 datasets, p = 3.5 × 10⁻¹⁰), and `sf.SeasonalNaive` (28 / 29 datasets, p = 3.3 × 10⁻²⁸).*

---

### 3. Complete Official M5 Competition (All 42,840 Series, L1–L12, H = 28, 9 Quantiles)

Evaluated across **all 42,840 official Walmart M5 series** (1.20 million test forecasts, zero NaNs, 0.00% quantile crossings) against all 24 official M5 organizers' baselines and the Kaggle Top-50 ML winners:

| Model | 6-Core Time | Covariates | Accuracy WRMSSE | Uncertainty WSPL | Beats Kaggle Top-50 (L10 / L11 / L12) | Gap Closed to Rank-50 (Acc / Unc) |
|---|---:|---|---:|---:|---:|---:|
| Official M5 `ARIMA_bu` / `ARIMA` | — | None | 0.9075 | 0.2046 | — | — |
| Official M5 `ES_bu` / `ETS` (#1 Org.) | — | None | 0.6710 | 0.2059 | — | 0.0% / 0.0% |
| Official M5 `ESX` / `ARIMAX` | — | Exog | 0.6791 / 0.6906 | — | — | — |
| **ConformalAutoARIMA** | **71.4 s** | None | **0.6698** | 0.1979 | **24 / 28 / 39** | 1.3% / 29.7% |
| **ConformalAutoTheta** | 130.5 s | None | 0.6723 | 0.1975 | 21 / 13 / 10 | — / 31.2% |
| **ConformalAutoMFLES** | 327.6 s | None | **0.6688** | 0.1973 | 14 / 8 / 8 | 2.3% / 32.0% |
| **ConformalAutoETS** | 340.9 s | None | **0.6681** | 0.1963 | 21 / 19 / 12 | 3.1% / 35.7% |
| **ConformalAutoTBATS** | 106.7 s | None | 0.6887 | **0.1957** | 19 / 13 / 9 | — / 37.9% |
| **ConformalAutoForecast + Calendar X** | **298.4 s** | **Cal. X** | **0.6123** | **0.1905** | **20 / 25 / 27** | **61.8% / 55.1%** |
| *Kaggle Rank-50 ML Winner (ref.)* | *Hours+* | *ML + All X* | *0.5760* | *0.1790* | *ref.* | *100% / 100%* |

---

### 4. Large-Scale 23-Dataset Intermittent & Multi-Lead-Time Benchmark (7,273 Series, 29,092 Forecasts/Model)

Evaluated across **23 real-world intermittent/sparse/lumpy datasets** spanning 11 domains (industrial spare parts, M5 Walmart, UCI Online Retail I & II, VN1 supply chain, FreshRetailNet-50K, B2B-Parts-Rec, Australian PBS, Monash/LOTSA) and 4 frequency-multiple cumulative lead times, normalized to 1972 `Classical_Croston = 1.000` (positive FVA% = improvement over Croston):

| Rank | Model | Track 2 Rel. wQL (↓) | FVA% (↑) | Track 1 CumRMSSE (↓) | Rel. SPEC (↓) | CSL95 / Cov90 | Short95 | Faults | Med ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`ConformalAutoIntermittent`** | **`0.714`** | **`+28.6%`** | `0.843` (`+15.8%`) | `0.697` | `90.0% / 82.8%` | `6.59%` | **`0`** | `48.3` |
| **2** | **`ConformalCrostonOptimized`** | **`0.744`** | **`+25.6%`** | **`0.834`** (**`+16.6%`**) | **`0.660`** | `88.9% / 83.0%` | `6.72%` | **`0`** | **`2.8`** |
| **3** | **`ConformalRenewal`** | **`0.749`** | **`+25.1%`** | `0.889` (`+11.1%`) | `0.740` | `88.9% / 81.8%` | `8.25%` | **`0`** | `6.8` |
| **4** | **`ConformalTSB`** | **`0.756`** | **`+24.4%`** | `0.850` (`+15.0%`) | `0.767` | `89.5% / 82.9%` | `7.41%` | **`0`** | **`2.1`** |
| **5** | **`ConformalIMAPA`** | **`0.759`** | **`+24.1%`** | `0.844` (`+15.6%`) | `0.772` | `89.2% / 82.7%` | `7.47%` | **`0`** | `2.2` |
| **6** | **`ConformalCrostonClassic`** | **`0.769`** | **`+23.1%`** | `0.881` (`+11.9%`) | `0.773` | **`90.5% / 83.8%`** | **`6.32%`** | **`0`** | **`2.0`** |
| **7** | **`ConformalADIDA`** | **`0.782`** | **`+21.8%`** | `0.886` (`+11.4%`) | `0.778` | `88.5% / 82.1%` | `8.02%` | **`0`** | **`2.0`** |
| **8** | **`ConformalCrostonSBA`** | **`0.784`** | **`+21.6%`** | `0.913` (`+8.7%`) | `0.743` | `88.7% / 82.5%` | `6.72%` | **`0`** | `2.3` |
| 9 | Amazon `DeepRenewal_Exact` | `0.825` | `+17.5%` | `1.011` (`-1.1%`) | `0.891` | `90.4% / 84.4%` | `7.77%` | `0` | `37.4` |
| 10–12 | `statsforecast` `IMAPA / TSB / ADIDA` | `0.858–0.877` | `+12.3–14.2%` | `0.896–0.910` | `0.814–0.850` | `82.7–84.2% / 68.5–69.8%` | `11.59–13.14%` | `0` | `0.4` |
| 13–14 | Amazon `DeepRenewal_Hybrid / Flat` | `0.934–0.946` | `+5.4–6.6%` | `1.020–1.027` (`-1.9 to -2.7%`) | `0.968–0.980` | `87.8% / 74.9–75.4%` | `10.34%` | `0` | `37.4` |
| 16 | `Classical_Croston` (1972 anchor) | `1.000` | `+0.0%` | `1.000` (`+0.0%`) | `1.000` | `89.3% / 78.5%` | `17.05%` | `0` | `0.4` |

*All 8 `conformalforecasting` intermittent models sweep #1–#8 on Track 2 (and #1–#8 on the 50% held-out lockbox) with `0` faults, while all 3 Amazon `DeepRenewal` neural variants post negative FVA (`-1.1%` to `-2.7%`; `-3.4%` to `-7.1%` on lockbox) against 1972 Croston on cumulative lead-time RMSSE.*

---

## Complete Model Catalog (23 Forecasters)

| Family | Models Included | Replaces |
|---|---|---|
| **Unified Auto** | `ConformalAutoForecast` | Automatic model selection + exogenous covariates |
| **Auto Statistical** | `ConformalAutoARIMA`, `ConformalAutoTheta`, `ConformalAutoMFLES`, `ConformalAutoTBATS` | `statsforecast` / `forecast` AutoARIMA, AutoTheta, AutoMFLES, AutoTBATS |
| **ETS & Decomposition** | `ConformalAutoETS`, `ConformalSES`, `ConformalHolt`, `ConformalDampedHolt`, `ConformalHoltWinters`, `ConformalMultHoltWinters`, `ConformalSTLF`, `ConformalMSTL`, `ConformalTheta`, `ConformalTBATS` | Hyndman `ets`, `ses`, `holt`, `hw`, `stlf`, `mstl`, `thetaf`, `tbats` |
| **Intermittent & Renewal** | `ConformalCrostonClassic`, `ConformalCrostonOptimized`, `ConformalCrostonSBA`, `ConformalTSB`, `ConformalADIDA`, `ConformalIMAPA`, `ConformalRenewal`, `ConformalAutoIntermittent` | `statsforecast` Croston/SBA/TSB/ADIDA/IMAPA & GluonTS DeepRenewal |
| **Panel Runner** | `ConformalForecast` | `StatsForecast` multi-series panel interface |

---

## Companion Packages & Papers

- **Conformal Prediction Empirical Study (50,143 series, 66 configurations):** Manokhin, Nurmatov, Sreenivas, & Liang (2026), [doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782)
- **Unified Ecosystem (`pyconformal`):** [github.com/valeman/pyconformal](https://github.com/valeman/pyconformal)
- **Standalone Research Repositories & Papers:** [conformal-ets](https://github.com/valeman/conformal-ets) · [ConformalAutoARIMA](https://github.com/valeman/ConformalAutoARIMA) · [ConformalAutoTheta](https://github.com/valeman/ConformalAutoTheta) · [ConformalAutoMFLES](https://github.com/valeman/ConformalAutoMFLES) · [ConformalAutoTBATS](https://github.com/valeman/ConformalAutoTBATS)

---

## Citation

```bibtex
@software{manokhin2026conformalforecasting,
  author  = {Manokhin, Valery},
  title   = {ConformalForecasting: Blazing-Fast Distribution-Free Probabilistic Time-Series Forecasting},
  year    = {2026},
  url     = {https://github.com/valeman/conformalforecasting},
  version = {0.4.0}
}
```

## License

MIT License — see [LICENSE](LICENSE).
