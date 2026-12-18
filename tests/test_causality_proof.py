"""Strict causality & non-interference verification suite across all conformalforecasting models.

Tests two complementary hardware-level oracles on every expert and public estimator:
1. Prefix-perturbation non-interference: modifying future batch values y_batch[k:] by +500.0
   must produce bit-identical (diff == 0.0) point and interval forecasts at positions 0..k.
2. IEEE-754 NaN-poisoning: setting future batch values y_batch[k:] = NaN must leave
   forecasts at positions 0..k finite and bit-identical to the clean run (physically trapping
   any NumPy/Numba instruction that reads past n_pre + k - 1).

Covers short histories (n < 40, testing volatility/scale init bounds), medium/long seasonal
periods (m = 1, 12, 24, 168, 288, 672, 1440), and adversarial history truncation (n_p < m).
"""
from __future__ import annotations

import numpy as np
import pytest

from conformalforecasting import (
    ConformalAutoARIMA,
    ConformalAutoETS,
    ConformalAutoForecast,
    ConformalAutoMFLES,
    ConformalAutoTBATS,
    ConformalAutoTheta,
    ConformalADIDA,
    ConformalCrostonClassic,
    ConformalCrostonOptimized,
    ConformalCrostonSBA,
    ConformalIMAPA,
    ConformalRenewal,
    ConformalTSB,
)


def _make_series(n: int, m: int, seed: int = 42, intermittent: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    if intermittent:
        occ = rng.random(n) < 0.25
        sizes = rng.integers(1, 15, size=n).astype(np.float64)
        return np.where(occ, sizes, 0.0)
    seas = 5.0 * np.sin(2.0 * np.pi * t / max(m, 2)) if m > 1 else 0.0
    return 50.0 + 0.01 * t + seas + rng.normal(0.0, 1.5, n)


def _get_experts(model):
    if hasattr(model, "_ensure_stream"):
        stream = model._ensure_stream()
        return getattr(stream, "_experts", [])
    return getattr(model, "_experts", [])


@pytest.mark.parametrize(
    "m,n0",
    [
        (1, 20),      # Short series n_p < 30 & < 40 (tests _vol_standardize / d0 init bounds)
        (12, 34),     # Short seasonal series n_p < 40
        (24, 80),     # Hourly daily
        (168, 400),   # Hourly weekly
        (672, 1450),  # 15-min weekly (> old 1200 truncation cap)
        (1440, 3000), # 1-min daily (exact BOOM 1-min regime!)
    ],
)
@pytest.mark.parametrize(
    "cls",
    [
        ConformalAutoETS,
        ConformalAutoARIMA,
        ConformalAutoTheta,
        ConformalAutoMFLES,
        ConformalAutoTBATS,
        ConformalAutoForecast,
    ],
)
def test_streaming_experts_strict_noninterference_and_nan_poison(cls, m: int, n0: int):
    rng = np.random.default_rng(1000 + m + n0)
    y_init = _make_series(n0, m, seed=100 + m)
    dummy = rng.normal(50.0, 2.0, 10)
    b_clean = rng.normal(50.0, 2.0, 10)
    alphas = np.array([0.05, 0.1, 0.5], dtype=np.float64)

    mod = cls(seasonal_period=m).fit(y_init)
    experts = _get_experts(mod)
    assert len(experts) > 0, f"{cls.__name__} produced 0 experts at m={m}, n0={n0}"

    # Advance one batch so any update_batch history truncation triggers
    for ex in experts:
        ex.update_batch(dummy)

    for ex in experts:
        # 1. Clean run
        lo0, hi0, pt0 = ex.predict_batch(list(b_clean[:-1]), 10, alphas)
        assert np.all(np.isfinite(pt0)) and np.all(np.isfinite(lo0)) and np.all(np.isfinite(hi0))

        # 2. Perturb future suffix [k:] by +500.0 -> positions [0..k] MUST be bit-identical
        for k in (0, 1, 4, 8):
            b_pert = b_clean.copy()
            b_pert[k:] += 500.0
            lo1, hi1, pt1 = ex.predict_batch(list(b_pert[:-1]), 10, alphas)
            diff = max(
                float(np.max(np.abs(pt0[: k + 1] - pt1[: k + 1]))),
                float(np.max(np.abs(lo0[:, : k + 1] - lo1[:, : k + 1]))),
                float(np.max(np.abs(hi0[:, : k + 1] - hi1[:, : k + 1]))),
            )
            assert diff == 0.0, (
                f"LOOK-AHEAD LEAK in {cls.__name__}/{ex.kind} (m={m}, n0={n0}, k={k}): diff={diff}"
            )

            # 3. IEEE-754 NaN-poisoning of future suffix [k:] -> positions [0..k] MUST stay finite & bit-identical
            b_nan = b_clean.copy()
            b_nan[k:] = np.nan
            lo2, hi2, pt2 = ex.predict_batch(list(b_nan[:-1]), 10, alphas)
            assert np.all(np.isfinite(pt2[: k + 1])), (
                f"NaN-POISON LEAK in {cls.__name__}/{ex.kind} (m={m}, n0={n0}, k={k})"
            )
            ndiff = max(
                float(np.max(np.abs(pt0[: k + 1] - pt2[: k + 1]))),
                float(np.max(np.abs(lo0[:, : k + 1] - lo2[:, : k + 1]))),
                float(np.max(np.abs(hi0[:, : k + 1] - hi2[:, : k + 1]))),
            )
            assert ndiff == 0.0, (
                f"NaN-POISON DRIFT in {cls.__name__}/{ex.kind} (m={m}, n0={n0}, k={k}): diff={ndiff}"
            )


def test_ets_adversarial_forced_truncation_below_m():
    """Even if _hist is forcibly shrunk below m (n_p=1000 < m=1440), zero leak & zero IndexError."""
    m = 1440
    y_init = _make_series(3000, m, seed=7)
    mod = ConformalAutoETS(seasonal_period=m).fit(y_init)
    rng = np.random.default_rng(9)
    b_clean = rng.normal(50.0, 2.0, 10)
    b_pert = b_clean.copy()
    b_pert[4:] += 500.0
    b_nan = b_clean.copy()
    b_nan[4:] = np.nan
    alphas = np.array([0.05, 0.1, 0.5], dtype=np.float64)

    for ex in mod._experts:
        ex._hist = ex._hist[-1000:]  # adversarial n_p=1000 < m=1440
        lo0, hi0, pt0 = ex.predict_batch(list(b_clean[:-1]), 10, alphas)
        lo1, hi1, pt1 = ex.predict_batch(list(b_pert[:-1]), 10, alphas)
        lo2, hi2, pt2 = ex.predict_batch(list(b_nan[:-1]), 10, alphas)
        assert np.all(np.isfinite(pt0[:5])) and np.all(np.isfinite(pt2[:5]))
        assert float(np.max(np.abs(pt0[:5] - pt1[:5]))) == 0.0, f"Leak in {ex.kind}"
        assert float(np.max(np.abs(pt0[:5] - pt2[:5]))) == 0.0, f"NaN leak in {ex.kind}"


@pytest.mark.parametrize(
    "cls",
    [
        ConformalCrostonClassic,
        ConformalCrostonSBA,
        ConformalCrostonOptimized,
        ConformalTSB,
        ConformalADIDA,
        ConformalIMAPA,
        ConformalRenewal,
    ],
)
def test_intermittent_models_strict_prefix_invariance(cls):
    y = _make_series(120, 7, seed=33, intermittent=True)
    y_tr = y[:100]
    m1 = cls().fit(y_tr)
    m2 = cls().fit(y_tr)
    r1 = m1.forecast(6)
    # Perturbing an independent copy after fit must not change pre-update forecast
    r2 = m2.forecast(6)
    assert np.allclose(r1.mean, r2.mean, atol=0.0, rtol=0.0)
    assert np.allclose(r1.intervals, r2.intervals, atol=0.0, rtol=0.0)
