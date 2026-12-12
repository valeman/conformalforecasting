"""Tests for conformalforecasting v0.3.0: cross_validation(), evaluate(), and Polars support."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from conformalforecasting import (
    ConformalAutoARIMA,
    ConformalAutoETS,
    ConformalAutoTheta,
    ConformalForecast,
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


def _make_series(n: int = 96, m: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return 100.0 + 0.2 * t + 10.0 * np.sin(2.0 * np.pi * t / m) + rng.normal(0.0, 1.5, size=n)


def test_standalone_metrics():
    y = np.array([10.0, 12.0, 14.0, 16.0])
    p = np.array([10.5, 11.5, 14.5, 15.5])
    lo = p - 2.0
    hi = p + 2.0
    assert np.isclose(mae(y, p), 0.5)
    assert np.isclose(rmse(y, p), 0.5)
    assert smape(y, p) > 0.0
    assert np.isclose(mase(y, p, np.array([2.0, 4.0, 6.0, 8.0]), season_length=1), 0.25)
    assert np.isclose(coverage(y, lo, hi), 1.0)
    assert np.isclose(interval_score(y, lo, hi, alpha=0.1), 4.0)
    assert np.isclose(pinball_loss(y, p, q=0.5), 0.25)
    iv = np.stack([lo, hi], axis=1)
    assert wis(y, iv, p, alphas=[0.1]) > 0.0
    Q = np.column_stack([lo, p, hi])
    assert crps(y, Q, [0.05, 0.5, 0.95]) > 0.0


def test_cross_validation_and_evaluate_dict_and_pandas():
    y1 = _make_series(84, 12, seed=1)
    y2 = _make_series(84, 12, seed=2)
    cf = ConformalForecast(
        models=[ConformalAutoETS(seasonal_period=12), ConformalAutoTheta(season_length=12)],
        freq="MS",
        n_jobs=2,
    )

    # 1. Dict input -> dict CV + dict evaluate
    cv_dict = cf.cross_validation({"s1": y1, "s2": y2}, h=6, step_size=6, n_windows=2, level=(80, 95))
    assert set(cv_dict.keys()) == {"s1", "s2"}
    assert len(cv_dict["s1"]) == 2
    ev_dict = cf.evaluate(cv_dict, train_df={"s1": y1[:72], "s2": y2[:72]}, season_length=12)
    assert set(ev_dict.keys()) == {"ConformalAutoETS", "ConformalAutoTheta"}
    for m, scores in ev_dict.items():
        for k in ("mae", "rmse", "smape", "mase", "wis", "crps", "cov_80", "cov_95"):
            assert np.isfinite(scores[k]), f"Non-finite {k} for {m}"
        assert 0.0 <= scores["cov_80"] <= 1.0 and 0.0 <= scores["cov_95"] <= 1.0

    # 2. Pandas DataFrame input -> pandas CV + pandas evaluate
    ds = pd.date_range("2020-01-01", periods=84, freq="MS")
    pdf = pd.DataFrame(
        {
            "unique_id": ["s1"] * 84 + ["s2"] * 84,
            "ds": list(ds) * 2,
            "y": np.concatenate([y1, y2]),
        }
    )
    cv_pd = cf.cross_validation(pdf, h=6, step_size=6, n_windows=2, level=(80, 90, 95))
    assert isinstance(cv_pd, pd.DataFrame)
    assert len(cv_pd) == 2 * 2 * 6
    assert {"unique_id", "ds", "cutoff", "y", "ConformalAutoETS", "ConformalAutoETS-lo-90", "ConformalAutoETS-hi-90"} <= set(cv_pd.columns)
    assert (cv_pd["ConformalAutoETS-lo-95"] <= cv_pd["ConformalAutoETS-hi-95"] + 1e-9).all()

    ev_pd = evaluate(cv_pd, train_df=pdf, season_length=12)
    assert isinstance(ev_pd, pd.DataFrame)
    assert len(ev_pd) == 2
    assert {"model", "mae", "rmse", "mase", "wis", "crps", "cov_80", "cov_90", "cov_95"} <= set(ev_pd.columns)


def test_cross_validation_strict_causality():
    y = _make_series(72, 12, seed=9)
    y_pert = y.copy()
    y_pert[-6:] += 1e5  # Perturb only the final test window
    cf = ConformalForecast(models=[ConformalAutoARIMA(season_length=12)])
    cv1 = cf.cross_validation({"s1": y}, h=6, n_windows=1, level=(90,))
    cv2 = cf.cross_validation({"s1": y_pert}, h=6, n_windows=1, level=(90,))
    np.testing.assert_allclose(
        cv1["s1"][0]["forecasts"]["ConformalAutoARIMA"].predictions,
        cv2["s1"][0]["forecasts"]["ConformalAutoARIMA"].predictions,
    )
    np.testing.assert_allclose(
        cv1["s1"][0]["forecasts"]["ConformalAutoARIMA"].intervals,
        cv2["s1"][0]["forecasts"]["ConformalAutoARIMA"].intervals,
    )


def test_polars_panel_forecast_cv_and_evaluate():
    pl = pytest.importorskip("polars")
    y1 = _make_series(84, 12, seed=3)
    y2 = _make_series(84, 12, seed=4)
    start = dt.date(2020, 1, 1)
    dates = [dt.date(start.year + (start.month - 1 + i) // 12, (start.month - 1 + i) % 12 + 1, 1) for i in range(84)]

    pl_df = pl.DataFrame(
        {
            "unique_id": ["s1"] * 84 + ["s2"] * 84,
            "ds": dates * 2,
            "y": np.concatenate([y1, y2]).tolist(),
        }
    )

    cf = ConformalForecast(
        models=[ConformalAutoETS(seasonal_period=12), ConformalAutoTheta(season_length=12)],
        freq="MS",
        n_jobs=2,
    )

    # 1. Polars forecast()
    preds = cf.forecast(pl_df, h=6, level=(80, 95))
    assert isinstance(preds, pl.DataFrame)
    assert preds.height == 12
    assert {"unique_id", "ds", "ConformalAutoETS", "ConformalAutoETS-lo-95", "ConformalAutoETS-hi-95"} <= set(preds.columns)
    assert preds["ds"].dtype == pl.Date

    # 2. Polars fit() + predict()
    preds2 = cf.fit(pl_df).predict(h=6, level=(80, 95))
    assert isinstance(preds2, pl.DataFrame)
    assert preds2.height == 12

    # 3. Polars cross_validation() + evaluate()
    cv_pl = cf.cross_validation(pl_df, h=6, step_size=6, n_windows=2, level=(80, 95))
    assert isinstance(cv_pl, pl.DataFrame)
    assert cv_pl.height == 24
    ev_pl = evaluate(cv_pl, train_df=pl_df, season_length=12)
    assert isinstance(ev_pl, pl.DataFrame)
    assert ev_pl.height == 2
    assert {"model", "mae", "rmse", "mase", "wis", "crps", "cov_80", "cov_95"} <= set(ev_pl.columns)
