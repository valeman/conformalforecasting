"""Unit tests and strict NaN-poisoning causality tests for ConformalAutoCES and ConformalSCUM."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
from sklearn.base import clone

import conformalforecasting as cf
from conformalforecasting import (
    ConformalAutoCES,
    ConformalForecast,
    ConformalSCUM,
)


def _seasonal_series(n: int = 96, m: int = 12, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return 100.0 + 0.5 * t + 14.0 * np.sin(2.0 * np.pi * t / m) + rng.normal(0.0, 2.5, n)


def _intermittent_series(n: int = 120, p_occ: float = 0.25, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    occ = rng.random(n) < p_occ
    sz = rng.poisson(4.0, n).astype(np.float64) + 1.0
    return np.where(occ, sz, 0.0)


# ----------------------------------------------------------- ConformalAutoCES tests


@pytest.mark.parametrize("model", ["Z", "N", "S", "P", "F"])
def test_autoces_variants_and_non_crossing(model: str):
    y = _seasonal_series(96, m=12, seed=10)
    mod = ConformalAutoCES(season_length=12, model=model).fit(y)
    fc = mod.forecast(12, level=[80, 90, 95])
    assert fc.predictions.shape == (12,)
    assert fc.intervals.shape == (12, 2, 3)
    assert np.all(np.isfinite(fc.predictions))
    assert np.all(np.isfinite(fc.intervals))
    # Strict isotonic non-crossing across all levels
    assert np.all(fc.intervals[:, 0, 2] <= fc.intervals[:, 0, 1] + 1e-9)
    assert np.all(fc.intervals[:, 0, 1] <= fc.intervals[:, 0, 0] + 1e-9)
    assert np.all(fc.intervals[:, 0, 0] <= fc.predictions + 1e-9)
    assert np.all(fc.predictions <= fc.intervals[:, 1, 0] + 1e-9)
    assert np.all(fc.intervals[:, 1, 0] <= fc.intervals[:, 1, 1] + 1e-9)
    assert np.all(fc.intervals[:, 1, 1] <= fc.intervals[:, 1, 2] + 1e-9)
    assert mod.selected_model_ in ("N", "S", "P", "F")


def test_autoces_tracks_linear_and_seasonal_patterns():
    # Pure linear trend + mild noise: CES should track upward trajectory accurately
    rng = np.random.default_rng(1)
    t = np.arange(80, dtype=np.float64)
    y_tr = 20.0 + 1.5 * t + rng.normal(0.0, 0.5, 80)
    fc_tr = ConformalAutoCES(season_length=1, model="Z").fit(y_tr[:68]).forecast(12, level=90)
    mae_tr = float(np.mean(np.abs(y_tr[68:] - fc_tr.predictions)))
    assert mae_tr < 5.0, f"CES linear trend MAE too high: {mae_tr}"

    # Strong seasonal sine: AICc should select a seasonal variant (S/P/F)
    y_sea = _seasonal_series(108, m=12, seed=2)
    ces_sea = ConformalAutoCES(season_length=12, model="Z").fit(y_sea[:96])
    fc_sea = ces_sea.forecast(12, level=90)
    assert ces_sea.selected_model_ in ("S", "P", "F")
    mae_sea = float(np.mean(np.abs(y_sea[96:] - fc_sea.predictions)))
    assert mae_sea < 8.0, f"CES seasonal MAE too high: {mae_sea}"


def test_autoces_exog_streaming_clone_pickle():
    y = _seasonal_series(84, m=12, seed=5)
    X_tr = np.column_stack([np.sin(np.arange(72) * 0.4), (np.arange(72) % 12 == 0).astype(float)])
    X_fu = np.column_stack([np.sin(np.arange(72, 84) * 0.4), (np.arange(72, 84) % 12 == 0).astype(float)])
    mod = ConformalAutoCES(season_length=12, model="Z")
    cloned = clone(mod)
    assert cloned.get_params() == mod.get_params()

    mod.fit(y[:72], X=X_tr)
    fc = mod.forecast(12, level=[80, 90], X_future=X_fu)
    assert fc.predictions.shape == (12,)
    assert np.all(np.isfinite(fc.predictions))

    # Pickle / deepcopy
    m_plain = ConformalAutoCES(season_length=12).fit(y[:72])
    r0 = m_plain.forecast(6, level=90)
    r_pk = pickle.loads(pickle.dumps(m_plain)).forecast(6, level=90)
    r_dc = copy.deepcopy(m_plain).forecast(6, level=90)
    np.testing.assert_allclose(r0.predictions, r_pk.predictions)
    np.testing.assert_allclose(r0.intervals, r_dc.intervals)

    # Streaming run
    res = m_plain.run(y[72:78], alpha=0.1, batch_size=2)
    assert res.predictions.shape == (6,)
    assert 0.0 <= res.coverage <= 1.0


# ----------------------------------------------------------- ConformalSCUM tests


@pytest.mark.parametrize("mode", ["classic", "vn1", "intermittent", "auto"])
def test_scum_modes_non_crossing_and_shapes(mode: str):
    y = _intermittent_series(120, p_occ=0.28, seed=11) if mode in ("vn1", "intermittent") else _seasonal_series(108, m=12, seed=12)
    m = 7 if mode in ("vn1", "intermittent") else 12
    mod = ConformalSCUM(mode=mode, season_length=m).fit(y)
    fc = mod.forecast(12, level=[80, 90, 95])

    assert fc.predictions.shape == (12,)
    assert fc.intervals.shape == (12, 2, 3)
    assert np.all(np.isfinite(fc.predictions))
    assert np.all(np.isfinite(fc.intervals))
    # Strict isotonic non-crossing across 80%, 90%, 95%
    assert np.all(fc.intervals[:, 0, 2] <= fc.intervals[:, 0, 1] + 1e-9)
    assert np.all(fc.intervals[:, 0, 1] <= fc.intervals[:, 0, 0] + 1e-9)
    assert np.all(fc.intervals[:, 0, 0] <= fc.predictions + 1e-9)
    assert np.all(fc.predictions <= fc.intervals[:, 1, 0] + 1e-9)
    assert np.all(fc.intervals[:, 1, 0] <= fc.intervals[:, 1, 1] + 1e-9)
    assert np.all(fc.intervals[:, 1, 1] <= fc.intervals[:, 1, 2] + 1e-9)

    if mode in ("vn1", "intermittent"):
        assert np.all(fc.predictions >= -1e-12)
        assert np.all(fc.intervals >= -1e-12)

    qs = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
    pt_q, qf = mod.forecast_quantiles(12, quantiles=qs)
    assert pt_q.shape == (12,)
    assert qf.shape == (12, len(qs))
    assert np.all(np.diff(qf, axis=1) >= -1e-9)


def test_scum_classic_members_and_fast_mfles_options():
    y = _seasonal_series(108, m=12, seed=3)
    m_full = ConformalSCUM(mode="classic", season_length=12).fit(y)
    names_full, mat_full = m_full.forecast_members(6)
    assert set(names_full) == {"ETS", "ARIMA", "Theta", "CES"}
    assert mat_full.shape == (4, 6)

    m_plus = ConformalSCUM(mode="classic", season_length=12, include_mfles=True).fit(y)
    names_plus, mat_plus = m_plus.forecast_members(6)
    assert set(names_plus) == {"ETS", "ARIMA", "Theta", "CES", "MFLES"}
    assert mat_plus.shape == (5, 6)

    m_fast = ConformalSCUM(mode="classic", season_length=12, fast=True).fit(y)
    names_fast, mat_fast = m_fast.forecast_members(6)
    assert set(names_fast) == {"ETS", "Theta", "CES", "MFLES"}
    assert mat_fast.shape == (4, 6)


def test_scum_vn1_members_deadband_and_obsolescence():
    y_int = _intermittent_series(120, p_occ=0.25, seed=9)
    m_vn1 = ConformalSCUM(mode="vn1", season_length=52).fit(y_int)
    names, mat = m_vn1.forecast_members(13)
    assert set(names) == {"SES", "ADIDA", "IMAPA", "TSB", "CrostonSBA", "Renewal"}
    assert mat.shape == (6, 13)

    # Obsolescence guard: 30 trailing zeros -> zero point forecast
    y_obs = np.concatenate([_intermittent_series(80, p_occ=0.4, seed=4), np.zeros(30)])
    fc_obs = ConformalSCUM(mode="vn1", obsolescence_window=26).fit(y_obs).forecast(13, level=[80, 90, 95])
    np.testing.assert_array_equal(fc_obs.predictions, 0.0)
    assert np.all(fc_obs.intervals >= 0.0)

    # Deadband guard: ultra-sparse series with tiny raw rate < 0.1 snapped to 0
    y_sparse = np.zeros(100, dtype=np.float64)
    y_sparse[10] = 1.0
    y_sparse[60] = 1.0
    fc_sp = ConformalSCUM(mode="vn1", deadband=0.1, obsolescence_window=0).fit(y_sparse).forecast(6, level=90)
    np.testing.assert_array_equal(fc_sp.predictions, 0.0)


def test_scum_auto_soft_regime_blending():
    # Continuous -> w_int == 0
    y_cont = _seasonal_series(96, m=12, seed=1)
    m_cont = ConformalSCUM(mode="auto", season_length=12).fit(y_cont)
    assert m_cont.regime_weight_ == 0.0

    # Mildly intermittent / erratic (zero_frac ~ 0.25, ADI ~ 1.33) -> smooth blend in (0, 1)
    y_mid = _intermittent_series(120, p_occ=0.75, seed=2)
    m_mid = ConformalSCUM(mode="auto", season_length=12).fit(y_mid)
    assert 0.0 < m_mid.regime_weight_ < 1.0
    fc_mid = m_mid.forecast(6, level=[80, 90])
    assert np.all(np.isfinite(fc_mid.predictions))
    assert np.all(fc_mid.predictions >= 0.0)

    # Strongly intermittent / lumpy -> w_int == 1.0
    y_lump = _intermittent_series(120, p_occ=0.20, seed=3)
    m_lump = ConformalSCUM(mode="auto", season_length=12).fit(y_lump)
    assert m_lump.regime_weight_ == 1.0

    # Signed negative continuous series -> w_int == 0.0, allows negative forecasts
    y_neg = -50.0 + np.random.default_rng(8).normal(0.0, 5.0, 80)
    m_neg = ConformalSCUM(mode="auto", season_length=1).fit(y_neg)
    assert m_neg.regime_weight_ == 0.0
    fc_neg = m_neg.forecast(6, level=90)
    assert np.all(fc_neg.predictions < 0.0)


def test_scum_cumulative_lead_time_and_fva():
    y = _intermittent_series(140, p_occ=0.30, seed=17)
    y_tr, y_te = y[:120], y[120:]
    m = ConformalSCUM(mode="vn1", season_length=7).fit(y_tr)

    fc_lt = m.forecast_lead_time(L=13, level=[80, 90, 95])
    assert fc_lt.predictions.shape == (1,)
    assert fc_lt.intervals.shape == (1, 2, 3)
    assert np.all(np.isfinite(fc_lt.intervals))
    assert fc_lt.predictions[0] >= 0.0
    assert fc_lt.intervals[0, 0, 2] <= fc_lt.intervals[0, 0, 1] + 1e-9
    assert fc_lt.intervals[0, 0, 1] <= fc_lt.intervals[0, 0, 0] + 1e-9
    assert fc_lt.intervals[0, 0, 0] <= fc_lt.predictions[0] + 1e-9
    assert fc_lt.predictions[0] <= fc_lt.intervals[0, 1, 0] + 1e-9
    assert fc_lt.intervals[0, 1, 0] <= fc_lt.intervals[0, 1, 1] + 1e-9
    assert fc_lt.intervals[0, 1, 1] <= fc_lt.intervals[0, 1, 2] + 1e-9

    d_hat, q_cum = m.forecast_lead_time_quantiles(lead_time=13)
    assert np.isfinite(d_hat) and d_hat >= 0.0
    assert q_cum.shape == (7,)
    assert np.all(np.diff(q_cum) >= -1e-9)

    lt_map = m.forecast_lead_times([1, 4, 13])
    assert set(lt_map.keys()) == {1, 4, 13}

    d_act = np.array([float(np.sum(y_te[:13])), float(np.sum(y_te[7:20]))])
    kpi = cf.fva_lead_time(
        y_actual_cum=d_act,
        y_pred_cum=np.array([d_hat, d_hat]),
        q_pred_cum=np.vstack([q_cum, q_cum]),
    )
    for k in ("wql", "mae", "bias_pct", "csl_90", "csl_95", "cov_80", "cov_90"):
        assert k in kpi and np.isfinite(kpi[k])


def test_scum_panel_clone_pickle_and_edge_cases():
    y1 = _seasonal_series(84, m=12, seed=1)
    y2 = _intermittent_series(84, p_occ=0.25, seed=2)
    panel = ConformalForecast(
        models=[
            ConformalSCUM(mode="auto", season_length=12),
            ConformalAutoCES(season_length=12),
        ],
        n_jobs=2,
    )
    out = panel.forecast({"smooth": y1, "intermittent": y2}, h=6, level=[80, 90])
    assert set(out.keys()) == {"smooth", "intermittent"}
    assert set(out["smooth"].keys()) == {"ConformalSCUM", "ConformalAutoCES"}
    assert out["intermittent"]["ConformalSCUM"].predictions.shape == (6,)

    # Clone, pickle, deepcopy
    est = ConformalSCUM(mode="vn1", season_length=7)
    assert clone(est).get_params() == est.get_params()
    est.fit(y2)
    r0 = est.forecast(6, level=90)
    r_pk = pickle.loads(pickle.dumps(est)).forecast(6, level=90)
    r_dc = copy.deepcopy(est).forecast(6, level=90)
    np.testing.assert_allclose(r0.predictions, r_pk.predictions)
    np.testing.assert_allclose(r0.intervals, r_dc.intervals)

    # Edge cases: all-zero, constant, very short
    for y_edge in (np.zeros(50), np.full(50, 7.0), np.array([1.0, 2.0, 0.0, 3.0, 1.0, 0.0, 2.0, 4.0])):
        fc_e = ConformalSCUM(mode="auto").fit(y_edge).forecast(4, level=[80, 90])
        assert np.all(np.isfinite(fc_e.predictions))
        assert np.all(np.isfinite(fc_e.intervals))
        assert np.all(fc_e.intervals[:, 0, :] <= fc_e.intervals[:, 1, :] + 1e-9)


# ----------------------------------------------------------- Strict NaN-Poisoning Prefix Causality


@pytest.mark.parametrize(
    "factory,y_fn",
    [
        (lambda: ConformalAutoCES(season_length=12, model="Z"), lambda: _seasonal_series(96, m=12, seed=21)),
        (lambda: ConformalSCUM(mode="classic", season_length=12, fast=True), lambda: _seasonal_series(96, m=12, seed=22)),
        (lambda: ConformalSCUM(mode="vn1", season_length=7), lambda: _intermittent_series(110, p_occ=0.25, seed=23)),
        (lambda: ConformalSCUM(mode="auto", season_length=12), lambda: _seasonal_series(96, m=12, seed=24)),
    ],
)
def test_strict_prefix_noninterference_and_nan_poison_causality(factory, y_fn):
    """Hardware-level causality verification via +500 perturbation and IEEE-754 NaN poisoning."""
    y = y_fn()
    y_fit = y[:-10]
    b_clean = y[-10:].copy()
    alphas = (0.05, 0.10, 0.20)

    mod = factory().fit(y_fit)
    lo0, hi0, pt0 = mod._forecast(b_clean, alphas)
    assert np.all(np.isfinite(pt0)) and np.all(np.isfinite(lo0)) and np.all(np.isfinite(hi0))

    for k in (0, 1, 4, 8):
        # 1. Perturb future suffix [k:] by +500.0 -> positions [0..k] MUST be bit-identical
        b_pert = b_clean.copy()
        b_pert[k:] += 500.0
        lo1, hi1, pt1 = mod._forecast(b_pert, alphas)
        diff = max(
            float(np.max(np.abs(pt0[: k + 1] - pt1[: k + 1]))),
            float(np.max(np.abs(lo0[: k + 1] - lo1[: k + 1]))),
            float(np.max(np.abs(hi0[: k + 1] - hi1[: k + 1]))),
        )
        assert diff == 0.0, f"LOOK-AHEAD LEAK in {type(mod).__name__} at k={k}: diff={diff}"

        # 2. IEEE-754 NaN-poison future suffix [k:] -> positions [0..k] MUST stay finite & bit-identical
        b_nan = b_clean.copy()
        b_nan[k:] = np.nan
        lo2, hi2, pt2 = mod._forecast(b_nan, alphas)
        assert np.all(np.isfinite(pt2[: k + 1]))
        assert np.all(np.isfinite(lo2[: k + 1]))
        assert np.all(np.isfinite(hi2[: k + 1]))
        ndiff = max(
            float(np.max(np.abs(pt0[: k + 1] - pt2[: k + 1]))),
            float(np.max(np.abs(lo0[: k + 1] - lo2[: k + 1]))),
            float(np.max(np.abs(hi0[: k + 1] - hi2[: k + 1]))),
        )
        assert ndiff == 0.0, f"NaN-POISON LEAK in {type(mod).__name__} at k={k}: diff={ndiff}"

    # 3. Streaming run() future perturbation non-interference
    y_pert = b_clean.copy()
    y_pert[5:] += 5000.0
    r_clean = factory().fit(y_fit).run(b_clean, alpha=(0.05, 0.10), batch_size=3)
    r_pert = factory().fit(y_fit).run(y_pert, alpha=(0.05, 0.10), batch_size=3)
    np.testing.assert_array_equal(r_clean.predictions[:5], r_pert.predictions[:5])
    np.testing.assert_array_equal(r_clean.intervals[:5], r_pert.intervals[:5])
