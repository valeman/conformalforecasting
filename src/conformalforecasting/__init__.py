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
    ForecastResult,
)
from conformalforecasting.intermittent import (
    ConformalADIDA,
    ConformalAutoIntermittent,
    ConformalCrostonClassic,
    ConformalCrostonOptimized,
    ConformalCrostonSBA,
    ConformalIMAPA,
    ConformalRenewal,
    ConformalTSB,
)
from conformalforecasting.metrics import (
    coverage,
    crps,
    evaluate,
    fva_lead_time,
    interval_score,
    mae,
    mase,
    pinball_loss,
    rmse,
    smape,
    wis,
)
from conformalforecasting.nbeats import (
    ConformalNBEATS,
    ConformalNBEATSConfig,
    ConformalNHITS,
    ConformalNHITSConfig,
)
from conformalforecasting.mssa import (
    ConformalMSSA,
    ConformalSSA,
    MSSAForecastResult,
    MSSAImputeResult,
)
from conformalforecasting.causal_audit import (
    CausalAuditCheck,
    CausalConformalCertificate,
    audit_batch_counterfactual,
    audit_calibration_causality,
    audit_martingale_impossibility,
    audit_prefix_causality,
    certify_causal_conformal,
)
from conformalforecasting.panel import ConformalForecast
from conformalforecasting.scum import ConformalAutoCES, ConformalSCUM

__version__ = "0.4.1"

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
    "fva_lead_time",
    # Flagship unified & Auto* family (7 models)
    "ConformalAutoForecast",
    "ConformalAutoARIMA",
    "ConformalAutoTheta",
    "ConformalAutoMFLES",
    "ConformalAutoTBATS",
    "ConformalAutoCES",
    "ConformalSCUM",
    # Complete Hyndman ETS & Decomposition family (10 models)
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
    # Complete Intermittent & Renewal Demand family (8 models)
    "ConformalCrostonClassic",
    "ConformalCrostonOptimized",
    "ConformalCrostonSBA",
    "ConformalTSB",
    "ConformalADIDA",
    "ConformalIMAPA",
    "ConformalRenewal",
    "ConformalAutoIntermittent",
    # Analytical Neural-Basis Conformal family (N-BEATS / N-HiTS, pure NumPy)
    "ConformalNBEATS",
    "ConformalNBEATSConfig",
    "ConformalNHITS",
    "ConformalNHITSConfig",
    # Conformal Singular Spectrum Analysis family (Univariate & Multivariate SSA, pure NumPy)
    "ConformalMSSA",
    "ConformalSSA",
    "MSSAForecastResult",
    "MSSAImputeResult",
    # Causal Conformal Forecasting certification & temporal leakage audit suite
    "CausalAuditCheck",
    "CausalConformalCertificate",
    "audit_prefix_causality",
    "audit_batch_counterfactual",
    "audit_martingale_impossibility",
    "audit_calibration_causality",
    "certify_causal_conformal",
]
