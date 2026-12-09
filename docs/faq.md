# Frequently Asked Questions

## How does `conformalforecasting` relate to `pyconformal`?

- **`conformalforecasting`** is the dedicated, zero-bloat forecasting library focused exclusively on **22 distribution-free conformal time-series forecasters** (`AutoForecast`, `AutoARIMA`, `AutoTheta`, `AutoMFLES`, `AutoTBATS`, the complete 11-model Hyndman `ETS`/`MSTL` suite, and all 6 intermittent demand models) plus the drop-in `ConformalForecast` panel runner.
- **`pyconformal`** is the broader general-purpose conformal prediction library covering tabular regression, classification, Venn–Abers probability calibration, survival analysis, causal inference, object detection, anomaly detection, LLMs, and time-series conformal trackers.

## Do I need Numba or pandas installed?

No. Pure **`numpy>=1.22`** is the sole hard dependency, so `pip install conformalforecasting` works anywhere Python runs (including lightweight containers and Python 3.10–3.14). Installing `pip install "conformalforecasting[fast]"` adds optional `numba>=0.59` for **100×–1,720×** speedups, and `[pandas]` / `[all]` adds optional DataFrame support for `ConformalForecast`.

## Why did the first Numba call take a few seconds?

Numba compiles `@njit(cache=True)` kernels on the very first run and caches the compiled machine code on disk. Every subsequent call runs at full native C speed (~10–90 ms/series). When using `ConformalForecast(..., n_jobs=4)`, the panel runner automatically warms up on the first series on the main thread before fanning out across worker threads.

## Are `forecast()` and `forecast_quantiles()` safe to call repeatedly?

Yes. Both methods are strictly **non-mutating**: calling `forecast(h=12)` followed by `forecast(h=24, level=[80, 95])` never alters fitted state or corrupts subsequent streaming `update()` / `run()` calls.

## Do prediction intervals ever cross?

No. Every multi-level interval and quantile fan passes through monotone Chernozhukov rearrangement across all quantile levels, guaranteeing **0.00% quantile crossings** across all 22 models.

## Can I pass calendar holidays, promotions, or SNAP features?

Yes. All five `ConformalAuto*` models (`ConformalAutoForecast`, `ConformalAutoARIMA`, `ConformalAutoTheta`, `ConformalAutoMFLES`, `ConformalAutoTBATS`) accept `fit(y, X=X_train)` and `forecast(h, X_future=X_fut)` (or `X_df` in `ConformalForecast`), applying a strictly causal log-linear Ridge de-calendarizer.

## How are intermittent and discontinued SKUs handled?

`ConformalAutoForecast` and `ConformalAutoARIMA` automatically run a strictly causal active-window intermittency detector (ignoring leading pre-launch zeros such as newly launched products or cumulative epidemic curves) and route sparse series to our obsolescence-aware **Conformal Hurdle** ensemble (`CrostonSBA + TSB + IMAPA`). Dead SKUs or flatlined sensors with extended trailing constant plateaus are detected cleanly without hurting active intermittent items.
