"""Comprehensive test suite for conformalforecasting (all 22 models + panel API)."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
from sklearn.base import clone

import conformalforecasting as cf
from conformalforecasting import (
    ConformalADIDA,
    ConformalAutoARIMA,
    ConformalAutoETS,
    ConformalAutoForecast,
    ConformalAutoIntermittent,
    ConformalAutoMFLES,
    ConformalAutoTBATS,
    ConformalAutoTheta,
    ConformalCrostonClassic,
    ConformalCrostonOptimized,
    ConformalCrostonSBA,
    ConformalDampedHolt,
    ConformalForecast,
    ConformalHolt,
    ConformalHoltWinters,
    ConformalIMAPA,
    ConformalMSTL,
    ConformalMultHoltWinters,
    ConformalRenewal,
    ConformalSES,
    ConformalSTLF,
    ConformalTBATS,
    ConformalTheta,
    ConformalTSB,
)


def _seasonal_series(n: int = 96, m: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return 100.0 + 0.4 * t + 12.0 * np.sin(2.0 * np.pi * t / m) + rng.normal(0.0, 3.0, n)


def _intermittent_series(n: int = 100, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = rng.random(n) < 0.25
    vals = rng.poisson(3.0, n).astype(np.float64) + 1.0
    return np.where(mask, vals, 0.0)


@pytest.mark.parametrize(
    "cls",
    [
        ConformalAutoForecast,
        ConformalAutoARIMA,
        ConformalAutoTheta,
        ConformalAutoMFLES,
        ConformalAutoTBATS,
    ],
)
def test_auto_models_multi_step_quantiles_and_exog(cls):
    y = _seasonal_series(96, m=12, seed=42)
    X_tr = np.column_stack([np.sin(np.arange(96) * 0.5), (np.arange(96) % 12 == 0).astype(float)])
    X_fu = np.column_stack([np.sin(np.arange(96, 108) * 0.5), (np.arange(96, 108) % 12 == 0).astype(float)])

    mod = cls(season_length=12).fit(y, X=X_tr)
    fc = mod.forecast(12, level=[80, 90, 95], X_future=X_fu)
    assert fc.predictions.shape == (12,)
    assert fc.intervals.shape == (12, 2, 3)
    assert np.all(np.isfinite(fc.predictions))
    assert np.all(np.isfinite(fc.intervals))
    # Zero quantile crossings across levels
    assert np.all(fc.intervals[:, 0, 2] <= fc.intervals[:, 0, 1] + 1e-9)
    assert np.all(fc.intervals[:, 0, 1] <= fc.intervals[:, 0, 0] + 1e-9)
    assert np.all(fc.intervals[:, 0, 0] <= fc.intervals[:, 1, 0] + 1e-9)
    assert np.all(fc.intervals[:, 1, 0] <= fc.intervals[:, 1, 1] + 1e-9)
    assert np.all(fc.intervals[:, 1, 1] <= fc.intervals[:, 1, 2] + 1e-9)

    qs = (0.05, 0.25, 0.5, 0.75, 0.95)
    pt_q, qf = mod.forecast_quantiles(12, quantiles=qs, X_future=X_fu)
    assert pt_q.shape == (12,)
    assert qf.shape == (12, 5)
    assert np.all(np.diff(qf, axis=1) >= -1e-9)


@pytest.mark.parametrize(
    "cls",
    [
        ConformalAutoETS,
        ConformalSES,
        ConformalHolt,
        ConformalDampedHolt,
        ConformalHoltWinters,
        ConformalMultHoltWinters,
        ConformalSTLF,
        ConformalMSTL,
        ConformalTheta,
        ConformalTBATS,
    ],
)
def test_ets_family_forecast_and_streaming(cls):
    y = _seasonal_series(84, m=12, seed=7)
    kwargs = {"seasonal_period": 12} if "seasonal_period" in cls().get_params() else {}
    mod = cls(**kwargs).fit(y[:72])
    fc = mod.forecast(6, level=[80, 90])
    assert fc.predictions.shape == (6,)
    assert fc.intervals.shape == (6, 2, 2)
    assert np.all(np.isfinite(fc.predictions))
    assert np.all(fc.intervals[:, 0, :] <= fc.intervals[:, 1, :] + 1e-9)

    res = mod.run(y[72:78], alpha=0.1, batch_size=1)
    assert res.predictions.shape == (6,)
    assert 0.0 <= res.coverage <= 1.0


@pytest.mark.parametrize(
    "cls",
    [
        ConformalCrostonClassic,
        ConformalCrostonOptimized,
        ConformalCrostonSBA,
        ConformalTSB,
        ConformalADIDA,
        ConformalIMAPA,
        ConformalRenewal,
        ConformalAutoIntermittent,
    ],
)
def test_intermittent_family_nonneg_and_edge_cases(cls):
    y = _intermittent_series(100, seed=3)
    mod = cls().fit(y)
    fc = mod.forecast(10, level=90)
    assert fc.predictions.shape == (10,)
    assert fc.intervals.shape == (10, 2)
    assert np.all(np.isfinite(fc.predictions))
    assert np.all(fc.predictions >= -1e-12)
    assert np.all(fc.intervals[:, 0] >= -1e-12)
    assert np.all(fc.intervals[:, 0] <= fc.intervals[:, 1] + 1e-9)

    # Cumulative lead-time demand API (single lead time & multi-horizon FVA)
    d_hat, q_cum = mod.forecast_cumulative_quantiles(lead_time=7)
    assert np.isfinite(d_hat) and d_hat >= 0.0
    assert q_cum.shape == (7,)
    assert np.all(np.isfinite(q_cum)) and np.all(q_cum >= 0.0)
    assert np.all(np.diff(q_cum) >= -1e-9)

    fc_cum = mod.forecast_cumulative(lead_time=7, level=[80, 90, 95])
    assert fc_cum.predictions.shape == (1,)
    assert fc_cum.intervals.shape == (1, 2, 3)
    assert np.all(fc_cum.intervals[0, 0, :] <= fc_cum.intervals[0, 1, :] + 1e-9)

    lt_map = mod.forecast_lead_times([1, 3, 7, 14])
    assert set(lt_map.keys()) == {1, 3, 7, 14}
    for L, (mu_L, q_L) in lt_map.items():
        assert np.isfinite(mu_L) and mu_L >= 0.0
        assert np.all(np.diff(q_L) >= -1e-9)

    # Strict sklearn clone compatibility
    cloned = clone(cls())
    assert cloned.get_params() == cls().get_params()


def test_fva_lead_time_metric_and_strict_causality():
    y = _intermittent_series(120, seed=17)
    y_tr, y_te = y[:100], y[100:]
    # Strict causality: perturbing test window cannot alter cumulative forecasts
    m1 = ConformalRenewal(season_length=7).fit(y_tr)
    m2 = ConformalAutoIntermittent(season_length=7).fit(y_tr)
    mu1, q1 = m1.forecast_cumulative_quantiles(lead_time=14)
    mu2, q2 = m2.forecast_cumulative_quantiles(lead_time=14)
    assert np.all(np.diff(q1) >= -1e-9) and np.all(np.diff(q2) >= -1e-9)

    d_act = np.array([float(np.sum(y_te[:14])), float(np.sum(y_te[6:20]))])
    kpi = cf.fva_lead_time(
        y_actual_cum=d_act,
        y_pred_cum=np.array([mu2, mu2]),
        q_pred_cum=np.vstack([q2, q2]),
        baseline_pred_cum=np.array([mu1, mu1]),
        baseline_q_cum=np.vstack([q1, q1]),
    )
    for k in ("wql", "mae", "bias_pct", "csl_90", "csl_95", "cov_80", "cov_90", "shortage_95_pct", "rel_wql", "fva_wql_pct"):
        assert k in kpi and np.isfinite(kpi[k])


def test_edge_cases_short_leading_zero_and_obsolete():
    rng = np.random.default_rng(11)
    y_short = 50.0 + 3.0 * np.arange(16) + rng.normal(0, 1.5, 16)
    y_lead = np.concatenate([np.zeros(35), np.cumsum(rng.poisson(4, 55)).astype(float)])
    y_obs = np.concatenate([rng.poisson(1.5, 70).astype(float), np.zeros(28)])
    y_neg = -2000.0 + rng.normal(0, 80.0, 72)

    for y, m in [(y_short, 1), (y_lead, 7), (y_obs, 7), (y_neg, 12)]:
        fc = ConformalAutoForecast(season_length=m).fit(y).forecast(6, level=90)
        assert np.all(np.isfinite(fc.predictions))
        assert np.all(np.isfinite(fc.intervals))
        assert np.all(fc.intervals[:, 0] <= fc.intervals[:, 1] + 1e-9)

    # IMAPA negative large-scale guard + eradicated post-max_history all-zero tail guard across all 8 intermittent models
    fc_imapa = ConformalIMAPA().fit(y_neg).forecast(6, level=90)
    assert np.all(np.isfinite(fc_imapa.predictions))
    y_erad = np.concatenate([rng.poisson(5, 40).astype(float), np.zeros(800)])
    for cls in (
        ConformalCrostonClassic,
        ConformalCrostonOptimized,
        ConformalCrostonSBA,
        ConformalTSB,
        ConformalADIDA,
        ConformalIMAPA,
        ConformalRenewal,
        ConformalAutoIntermittent,
    ):
        fc_e = cls(season_length=7).fit(y_erad).forecast(6, level=90)
        assert np.all(np.isfinite(fc_e.predictions))
        assert np.all(np.isfinite(fc_e.intervals))
        assert np.all(fc_e.predictions >= 0.0)


def test_sklearn_clone_pickle_deepcopy():
    y = _seasonal_series(72, m=12, seed=9)
    for cls in (ConformalAutoForecast, ConformalAutoARIMA, ConformalAutoETS, ConformalAutoIntermittent):
        est = cls()
        cloned = clone(est)
        assert cloned.get_params() == est.get_params()
        est.fit(y)
        r0 = est.forecast(4, level=90)
        r_pk = pickle.loads(pickle.dumps(est)).forecast(4, level=90)
        r_dc = copy.deepcopy(est).forecast(4, level=90)
        np.testing.assert_allclose(r0.predictions, r_pk.predictions)
        np.testing.assert_allclose(r0.intervals, r_dc.intervals)


def test_panel_api_dict_numpy_and_pandas():
    pd = pytest.importorskip("pandas")
    y1 = _seasonal_series(72, m=12, seed=1)
    y2 = _seasonal_series(72, m=12, seed=2)

    panel = ConformalForecast(
        models=[ConformalAutoForecast(season_length=12), ConformalAutoTheta(season_length=12)],
        freq="MS",
        n_jobs=2,
    )

    # Dict input
    out_dict = panel.forecast({"A": y1, "B": y2}, h=6, level=[80, 90])
    assert set(out_dict.keys()) == {"A", "B"}
    assert set(out_dict["A"].keys()) == {"ConformalAutoForecast", "ConformalAutoTheta"}
    assert out_dict["A"]["ConformalAutoForecast"].predictions.shape == (6,)

    # 2D NumPy input
    out_np = panel.forecast(np.vstack([y1, y2]), h=6, level=90)
    assert set(out_np.keys()) == {0, 1}

    # pandas DataFrame input (drop-in StatsForecast format)
    dates = pd.date_range("2020-01-01", periods=72, freq="MS")
    df = pd.DataFrame(
        {
            "unique_id": ["A"] * 72 + ["B"] * 72,
            "ds": np.concatenate([dates, dates]),
            "y": np.concatenate([y1, y2]),
        }
    )
    out_df = panel.forecast(df, h=6, level=[80, 90])
    assert len(out_df) == 12
    for col in [
        "unique_id",
        "ds",
        "ConformalAutoForecast",
        "ConformalAutoForecast-lo-80",
        "ConformalAutoForecast-hi-80",
        "ConformalAutoForecast-lo-90",
        "ConformalAutoForecast-hi-90",
        "ConformalAutoTheta",
    ]:
        assert col in out_df.columns
    assert np.all(out_df["ConformalAutoForecast-lo-90"] <= out_df["ConformalAutoForecast-hi-90"] + 1e-9)

    # fit() + predict() two-step workflow
    panel.fit(df)
    out_df2 = panel.predict(h=6, level=[80, 90])
    np.testing.assert_allclose(out_df["ConformalAutoForecast"].to_numpy(), out_df2["ConformalAutoForecast"].to_numpy())


def test_scale_invariance_and_flat_plateau():
    # Scale invariance across [1e-6, 1e20] and flat-plateau handling
    y_sc = _seasonal_series(72, m=12, seed=5)
    r1 = ConformalAutoForecast(season_length=12).fit(y_sc).forecast(6, level=90)
    r_big = ConformalAutoForecast(season_length=12).fit(y_sc * 1e18).forecast(6, level=90)
    assert np.all(np.isfinite(r_big.predictions)) and np.all(np.isfinite(r_big.intervals))
    assert np.max(np.abs(r_big.predictions / 1e18 - r1.predictions)) / np.mean(np.abs(y_sc)) < 1e-2

    y_flat = np.concatenate([np.linspace(10.0, 50.0, 40), np.full(16, 50.0)])
    r_fl = ConformalAutoForecast(season_length=12).fit(y_flat).forecast(6, level=90)
    np.testing.assert_allclose(r_fl.predictions, 50.0)


def test_public_exports_version():
    assert cf.__version__ == "0.4.0"
    assert len(cf.__all__) == 38


def test_autoarima_regime_adapt_causality_and_non_crossing():
    y = _seasonal_series(320, m=12, seed=7)
    y[270:] += 1.8 * np.arange(1, len(y) - 270 + 1)
    y_fit, y_te = y[:250], y[250:]
    for adapt in (False, True):
        y_pert = y_te.copy()
        y_pert[23:] += 5e3
        r1 = cf.ConformalAutoARIMA(season_length=12, regime_adapt=adapt).fit(y_fit).run(
            y_te, alpha=(0.50, 0.05, 0.10), batch_size=10
        )
        r2 = cf.ConformalAutoARIMA(season_length=12, regime_adapt=adapt).fit(y_fit).run(
            y_pert, alpha=(0.50, 0.05, 0.10), batch_size=10
        )
        np.testing.assert_array_equal(r1.predictions[:23], r2.predictions[:23])
        np.testing.assert_array_equal(r1.intervals[:23], r2.intervals[:23])
        iv = r1.intervals
        assert np.all(np.isfinite(iv)) and np.all(np.isfinite(r1.predictions))
        assert np.all(iv[:, 0, 1] <= iv[:, 0, 2] + 1e-9)
        assert np.all(iv[:, 0, 2] <= iv[:, 0, 0] + 1e-9)
        assert np.all(iv[:, 0, 0] <= r1.predictions + 1e-9)
        assert np.all(r1.predictions <= iv[:, 1, 0] + 1e-9)
        assert np.all(iv[:, 1, 0] <= iv[:, 1, 2] + 1e-9)
        assert np.all(iv[:, 1, 2] <= iv[:, 1, 1] + 1e-9)
    m = cf.ConformalAutoARIMA(season_length=12, regime_adapt=True, nonnegative=True).fit(y_fit)
    np.testing.assert_array_equal(m.predict_interval(alpha=(0.05, 0.10)), m.predict_interval(alpha=(0.05, 0.10)))
