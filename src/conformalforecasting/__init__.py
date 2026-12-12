"""ConformalForecasting: Fast, distribution-free probabilistic time-series forecasting.

A unified, zero-bloat replacement for classical statistical forecasting suites
(``statsforecast``, Hyndman's ``forecast`` / ``fable``), pairing blazing-fast
pure-NumPy / optional Numba statistical engines with distribution-free
conformal prediction intervals that never cross and require zero parametric
Gaussianity assumptions.

Quickstart
----------
Single series::

    from conformalforecasting import ConformalAutoForecast

    fc = ConformalAutoForecast(season_length=12).fit(y_train)
    res = fc.forecast(h=12, level=[80, 90, 95])

Multi-series panel (dict, 2D NumPy array, or optional pandas DataFrame)::

    from conformalforecasting import ConformalForecast, ConformalAutoForecast, ConformalAutoARIMA

    cf = ConformalForecast(
        models=[ConformalAutoForecast(season_length=12), ConformalAutoARIMA(season_length=12)],
        freq="MS",
        n_jobs=4,
    )
    preds = cf.forecast(df, h=12, level=[80, 90, 95])
"""

from __future__ import annotations

from conformalforecasting._base import UnivariateResult
from conformalforecasting.auto import (
    ConformalAutoARIMA,
    ConformalAutoForecast,
    ConformalAutoMFLES,
    ConformalAutoTBATS,
    ConformalAutoTheta,
)
from conformalforecasting.ets import (
    ConformalAutoETS,
    ConformalDampedHolt,
    ConformalHolt,
    ConformalHoltWinters,
    ConformalMSTL,
    ConformalMultHoltWinters,
    ConformalSES,
    ConformalSTLF,
    ConformalTBATS,
    ConformalTheta,
    ConformalTSB,
    ForecastResult,
)
from conformalforecasting.intermittent import (
    ConformalADIDA,
    ConformalAutoIntermittent,
    ConformalCrostonClassic,
    ConformalCrostonOptimized,
    ConformalCrostonSBA,
    ConformalIMAPA,
)
from conformalforecasting.metrics import (
    coverage,
    crps,
    evaluate,
    interval_score,
    mae,
    mase,
    pinball_loss,
    rmse,
    smape,
    wis,
)
from conformalforecasting.panel import ConformalForecast

__version__ = "0.3.1"

__all__ = [
    "__version__",
    # Panel runner, evaluation & result types
    "ConformalForecast",
    "ForecastResult",
    "UnivariateResult",
    "evaluate",
    "mae",
    "rmse",
    "smape",
    "mase",
    "coverage",
    "interval_score",
    "pinball_loss",
    "wis",
    "crps",
    # Flagship unified & Auto* family (5 models)
    "ConformalAutoForecast",
    "ConformalAutoARIMA",
    "ConformalAutoTheta",
    "ConformalAutoMFLES",
    "ConformalAutoTBATS",
    # Complete Hyndman ETS & Decomposition family (11 models)
    "ConformalAutoETS",
    "ConformalSES",
    "ConformalHolt",
    "ConformalDampedHolt",
    "ConformalHoltWinters",
    "ConformalMultHoltWinters",
    "ConformalSTLF",
    "ConformalMSTL",
    "ConformalTheta",
    "ConformalTBATS",
    "ConformalTSB",
    # Complete Intermittent Demand family (6 models)
    "ConformalCrostonClassic",
    "ConformalCrostonOptimized",
    "ConformalCrostonSBA",
    "ConformalADIDA",
    "ConformalIMAPA",
    "ConformalAutoIntermittent",
]
