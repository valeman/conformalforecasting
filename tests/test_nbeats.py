"""Tests for ConformalNBEATS & ConformalNHITS in conformalforecasting."""
from __future__ import annotations

import numpy as np

from conformalforecasting import (
    ConformalForecast,
    ConformalNBEATS,
    ConformalNBEATSConfig,
    ConformalNHITS,
    ConformalNHITSConfig,
    ForecastResult,
)


def _synthetic_series(n: int = 220, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return 25.0 + 0.05 * t + 4.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.7, n)


def test_causality_and_monotonicity() -> None:
    y = _synthetic_series()
    y_corrupt = y.copy()
    y_corrupt[160:] += 1e6

    for cls in (ConformalNBEATS, ConformalNHITS):
        m1 = cls().fit(y[:160])
        m2 = cls().fit(y_corrupt[:160])
        o1 = m1.predict_quantiles(horizon=12)
        o2 = m2.predict_quantiles(horizon=12)
        assert np.max(np.abs(o1["quantiles"] - o2["quantiles"])) == 0.0
        assert np.all(np.isfinite(o1["point"]))
        assert np.all(np.isfinite(o1["quantiles"]))
        assert np.all(np.diff(o1["quantiles"], axis=1) >= -1e-12)


def test_forecast_result_and_panel_integration() -> None:
    y = _synthetic_series()
    for cls in (ConformalNBEATS, ConformalNHITS):
        res = cls().fit(y[:180]).forecast(h=12, level=[80, 95])
        assert isinstance(res, ForecastResult)
        assert res.predictions.shape == (12,)
        assert res.intervals.shape == (12, 2, 2)
        assert np.all(res.intervals[:, 0, :] <= res.intervals[:, 1, :] + 1e-12)
        assert np.all(np.isfinite(res.predictions))

        # Streaming online API
        m = cls().fit(y[:180])
        for v in y[180:190]:
            pt = m.predict()
            lo, hi = m.predict_interval(alpha=0.05)
            assert np.isfinite(pt) and np.isfinite(lo) and np.isfinite(hi)
            assert lo <= hi + 1e-12
            m.update(float(v))

    # Multi-series ConformalForecast panel runner compatibility
    panel = {"s1": y[:180], "s2": _synthetic_series(180, seed=7)}
    cf = ConformalForecast(models=[ConformalNBEATS(), ConformalNHITS()])
    preds = cf.forecast(panel, h=6, level=[80, 95])
    assert "s1" in preds and "s2" in preds
    assert "ConformalNBEATS" in preds["s1"] and "ConformalNHITS" in preds["s1"]
    assert preds["s1"]["ConformalNBEATS"].predictions.shape == (6,)
    assert preds["s2"]["ConformalNHITS"].intervals.shape == (6, 2, 2)


def test_edge_cases() -> None:
    for cls, cfg_cls in ((ConformalNBEATS, ConformalNBEATSConfig), (ConformalNHITS, ConformalNHITSConfig)):
        assert isinstance(cfg_cls(), cfg_cls)
        for y in (np.zeros(40), np.full(50, 7.5), np.arange(15, dtype=float)):
            res = cls().fit(y).forecast(h=4, alpha=0.05)
            assert np.all(np.isfinite(res.predictions))
            assert np.all(np.isfinite(res.intervals))
            assert np.all(res.intervals[:, 0] <= res.intervals[:, 1] + 1e-12)
