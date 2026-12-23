"""Tests for Causal Conformal Forecasting certification suite (conformalforecasting)."""

from __future__ import annotations

import numpy as np

from conformalforecasting import (
    CausalConformalCertificate,
    ConformalAutoETS,
    ConformalSSA,
    audit_batch_counterfactual,
    audit_calibration_causality,
    audit_martingale_impossibility,
    audit_prefix_causality,
    certify_causal_conformal,
)


def test_prefix_and_batch_and_martingale_and_calibration():
    def clean_series(y_full: np.ndarray, t: int) -> tuple[float, float, float]:
        hist = y_full[:t]
        mu = float(np.mean(hist[-10:]))
        sd = float(np.std(hist[-10:]) + 1e-6)
        return mu, mu - 1.96 * sd, mu + 1.96 * sd

    def leaky_series(y_full: np.ndarray, t: int) -> float:
        return float(np.nanmean(y_full))

    assert audit_prefix_causality(clean_series).passed is True
    assert audit_prefix_causality(leaky_series).passed is False

    assert audit_batch_counterfactual(lambda b: np.array([r[-1] for r in b])).passed is True
    assert audit_batch_counterfactual(
        lambda b: 0.5 * np.array([r[-1] for r in b]) + 0.5 * np.mean([r[-1] for r in b])
    ).passed is False

    chk_ok, _ = audit_martingale_impossibility(lambda o: np.array([h[-1] for h in o]))
    assert chk_ok.passed is True
    chk_bad, _ = audit_martingale_impossibility(
        lambda o: np.array([o[i + 1][-1] if i + 1 < len(o) else o[i][-1] for i in range(len(o))])
    )
    assert chk_bad.passed is False

    def causal_iv(y_full: np.ndarray, t0: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = [], []
        for t in range(t0, len(y_full)):
            q = float(np.quantile(np.abs(np.diff(y_full[:t])), 0.95))
            lo.append(y_full[t - 1] - q)
            hi.append(y_full[t - 1] + q)
        return np.asarray(lo), np.asarray(hi)

    def leaky_iv(y_full: np.ndarray, t0: int) -> tuple[np.ndarray, np.ndarray]:
        q = float(np.quantile(np.abs(np.diff(y_full)), 0.95))
        p = y_full[t0 - 1 : -1]
        return p - q, p + q

    assert audit_calibration_causality(causal_iv)[0].passed is True
    assert audit_calibration_causality(leaky_iv)[0].passed is False


def test_certify_conformalforecasting_estimators():
    cert_ets = certify_causal_conformal(
        estimator_factory=lambda: ConformalAutoETS(seasonal_period=12),
        martingale_origins=40,
    )
    assert isinstance(cert_ets, CausalConformalCertificate)
    assert cert_ets.certified is True, cert_ets.summary()
    assert cert_ets.max_prefix_diff == 0.0

    cert_ssa = certify_causal_conformal(
        estimator_factory=lambda: ConformalSSA(L=12),
        martingale_origins=40,
    )
    assert cert_ssa.certified is True, cert_ssa.summary()
    assert cert_ssa.max_prefix_diff == 0.0
