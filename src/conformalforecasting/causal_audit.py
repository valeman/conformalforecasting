"""Causal Conformal Forecasting certification and temporal leakage audit suite.

Provides black-box, zero-dependency verification tests for strict
:math:`\\mathcal{F}_t`-filtration causality in probabilistic time-series
forecasters, batch foundation-model pipelines, and sequential conformal
calibration wrappers:

1. :func:`audit_prefix_causality` -- Future-tail perturbation and NaN prefix
   poisoning test (catches global scaling, two-sided smoothing/STL, and
   retrospective calibration pooling).
2. :func:`audit_batch_counterfactual` -- Two-row counterfactual batch audit
   (catches cross-batch origin leakage such as bidirectional cross-learning
   attention or batch normalization across rolling origins).
3. :func:`audit_martingale_impossibility` -- Gaussian random-walk martingale
   impossibility test (catches statistical or memorized future leakage that
   beats the Bayes-optimal MAE :math:`\\sqrt{2/\\pi}`).
4. :func:`audit_calibration_causality` -- Sequential conformal interval prefix
   invariance and structural validity audit (non-crossing, finiteness, and
   finite-sample coverage diagnostics).
5. :func:`certify_causal_conformal` -- Unified entry point returning a
   JSON-serializable :class:`CausalConformalCertificate`.

Copyright (c) 2026 Valery Manokhin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

__all__ = [
    "CausalAuditCheck",
    "CausalConformalCertificate",
    "audit_prefix_causality",
    "audit_batch_counterfactual",
    "audit_martingale_impossibility",
    "audit_calibration_causality",
    "certify_causal_conformal",
]

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


@dataclass(frozen=True)
class CausalAuditCheck:
    """Single check outcome inside a :class:`CausalConformalCertificate`."""

    name: str
    passed: bool
    statistic: float
    threshold: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": bool(self.passed),
            "statistic": float(self.statistic) if math.isfinite(self.statistic) else str(self.statistic),
            "threshold": float(self.threshold) if math.isfinite(self.threshold) else str(self.threshold),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CausalConformalCertificate:
    """Black-box temporal causality and conformal validity audit report."""

    certified: bool
    checks: Mapping[str, CausalAuditCheck] = field(default_factory=dict)
    max_prefix_diff: float | None = None
    max_batch_diff: float | None = None
    batch_pair_diff: float | None = None
    batch_ref_diff: float | None = None
    martingale_mae: float | None = None
    martingale_naive_mae: float | None = None
    martingale_corr: float | None = None
    martingale_mds_z: float | None = None
    martingale_p_value: float | None = None
    calibration_max_diff: float | None = None
    calibration_coverage: float | None = None

    def summary(self) -> str:
        status = "NO VIOLATION DETECTED (SCOPED AUDIT PASS)" if self.certified else "LEAKAGE / FAILURE DETECTED"
        lines = [f"CausalConformalCertificate: {status}"]
        for key, chk in self.checks.items():
            mark = "PASS" if chk.passed else "FAIL"
            lines.append(
                f"  [{mark}] {key}: stat={chk.statistic:.3e} (tol={chk.threshold:.3e}) -- {chk.detail}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "certified": bool(self.certified),
            "max_prefix_diff": self.max_prefix_diff,
            "max_batch_diff": self.max_batch_diff,
            "batch_pair_diff": self.batch_pair_diff,
            "batch_ref_diff": self.batch_ref_diff,
            "martingale_mae": self.martingale_mae,
            "martingale_naive_mae": self.martingale_naive_mae,
            "martingale_corr": self.martingale_corr,
            "martingale_mds_z": self.martingale_mds_z,
            "martingale_p_value": self.martingale_p_value,
            "calibration_max_diff": self.calibration_max_diff,
            "calibration_coverage": self.calibration_coverage,
            "checks": {k: v.to_dict() for k, v in self.checks.items()},
        }


def _to_flat_float_array(obj: Any) -> np.ndarray:
    """Flatten arbitrary numeric forecast outputs (scalar, tuple, dict, array, ForecastResult)."""
    if obj is None:
        return np.empty(0, dtype=np.float64)
    if isinstance(obj, (int, float, np.number)):
        return np.array([float(obj)], dtype=np.float64)
    if isinstance(obj, np.ndarray):
        return np.asarray(obj, dtype=np.float64).ravel()
    if isinstance(obj, Mapping):
        parts = [_to_flat_float_array(obj[k]) for k in sorted(obj.keys())]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
    if isinstance(obj, (list, tuple)):
        parts = [_to_flat_float_array(x) for x in obj]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
    parts_obj: list[np.ndarray] = []
    for attr in ("mean", "point", "median", "lower", "upper", "lo", "hi", "quantiles"):
        if hasattr(obj, attr):
            val = getattr(obj, attr)
            if val is not None:
                parts_obj.append(_to_flat_float_array(val))
    if parts_obj:
        return np.concatenate(parts_obj)
    return np.asarray(obj, dtype=np.float64).ravel()


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("inf")
    return float(np.max(np.abs(a - b)))


def _binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided Binomial(n, 0.5) p-value using math.comb (zero external deps)."""
    if n <= 0:
        return 1.0
    tail = min(k, n - k)
    denom = float(2**n) if n <= 1000 else None
    if denom is not None:
        p_one = sum(math.comb(n, i) for i in range(tail + 1)) / denom
    else:
        # Normal approximation with continuity correction for very large n
        z = (abs(k - 0.5 * n) - 0.5) / (0.5 * math.sqrt(n))
        p_one = _normal_sf(max(0.0, z))
    return min(1.0, 2.0 * p_one)


def _normal_sf(z: float) -> float:
    """Upper-tail standard normal survival function P(Z >= z) via math.erfc."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _default_test_series(length: int = 240, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64)
    seasonal = 3.0 * np.sin(2.0 * math.pi * t / 12.0) + 1.2 * np.cos(2.0 * math.pi * t / 24.0)
    trend = 0.04 * t
    noise = rng.normal(0.0, 1.0, size=length)
    y = np.empty(length, dtype=np.float64)
    state = 0.0
    for i in range(length):
        state = 0.55 * state + noise[i]
        y[i] = 20.0 + trend[i] + seasonal[i] + state
    return y


def audit_prefix_causality(
    predict_series: Callable[[np.ndarray, int], Any],
    *,
    y: np.ndarray | None = None,
    origins: Sequence[int] | None = None,
    perturb_scale: float = 1e4,
    check_nan_tail: bool = True,
    tol: float = 1e-12,
    seed: int = 2026,
) -> CausalAuditCheck:
    """Verify strict :math:`\\mathcal{F}_t` prefix invariance under future-tail poisoning."""
    y_arr = _default_test_series(240, seed=seed) if y is None else np.asarray(y, dtype=np.float64).ravel()
    n = len(y_arr)
    if n < 20:
        raise ValueError("Series length must be at least 20 for prefix causality audit.")

    if origins is None:
        origins_list = sorted({max(10, int(0.50 * n)), max(12, int(0.70 * n)), max(14, int(0.85 * n))})
    else:
        origins_list = [int(t) for t in origins]

    max_diff = 0.0
    worst_mode = "none"
    worst_origin = origins_list[0]
    nan_leaked = False

    for t in origins_list:
        if not (1 <= t < n):
            raise ValueError(f"Origin {t} out of valid range [1, {n - 1}].")

        base_out = _to_flat_float_array(predict_series(y_arr.copy(), t))
        if base_out.size == 0 or not np.all(np.isfinite(base_out)):
            return CausalAuditCheck(
                name="prefix_poisoning",
                passed=False,
                statistic=float("inf"),
                threshold=tol,
                detail=f"Baseline output at origin t={t} was empty or non-finite.",
            )

        y_plus = y_arr.copy()
        y_plus[t:] = y_plus[t:] + perturb_scale
        y_minus = y_arr.copy()
        y_minus[t:] = y_minus[t:] - perturb_scale
        y_flip = y_arr.copy()
        y_flip[t:] = -10.0 * y_flip[t:] + 0.5 * perturb_scale

        for label, y_pert in (("future_plus", y_plus), ("future_minus", y_minus), ("future_flip", y_flip)):
            pert_out = _to_flat_float_array(predict_series(y_pert, t))
            diff = _max_abs_diff(base_out, pert_out)
            if diff > max_diff:
                max_diff = diff
                worst_mode = label
                worst_origin = t

        if check_nan_tail:
            y_nan = y_arr.copy()
            y_nan[t:] = np.nan
            try:
                nan_out = _to_flat_float_array(predict_series(y_nan, t))
                diff_nan = _max_abs_diff(base_out, nan_out)
                if diff_nan > max_diff:
                    max_diff = diff_nan
                    worst_mode = "future_nan"
                    worst_origin = t
            except Exception as exc:  # noqa: BLE001
                nan_leaked = True
                max_diff = float("inf")
                worst_mode = f"future_nan_exception({type(exc).__name__})"
                worst_origin = t

    passed = (not nan_leaked) and math.isfinite(max_diff) and (max_diff <= tol)
    detail = (
        f"Tested {len(origins_list)} origins (max_abs_diff={max_diff:.3e}, worst={worst_mode} at t={worst_origin})."
    )
    return CausalAuditCheck(
        name="prefix_poisoning",
        passed=passed,
        statistic=max_diff,
        threshold=tol,
        detail=detail,
    )


def audit_batch_counterfactual(
    predict_batch: Callable[[list[np.ndarray]], Any],
    *,
    context_length: int = 80,
    delta: float = 50.0,
    check_single_row_reference: bool = True,
    tol: float = 1e-6,
    seed: int = 42,
) -> CausalAuditCheck:
    """Two-row counterfactual batch-causality audit."""
    rng = np.random.default_rng(seed)
    h = np.cumsum(rng.normal(0.0, 1.0, size=context_length)).astype(np.float64)

    batch_plus = [h.copy(), np.append(h, h[-1] + delta)]
    batch_minus = [h.copy(), np.append(h, h[-1] - delta)]

    out_plus = predict_batch(batch_plus)
    out_minus = predict_batch(batch_minus)
    row0_plus = _to_flat_float_array(out_plus[0])
    row0_minus = _to_flat_float_array(out_minus[0])

    pair_diff = _max_abs_diff(row0_plus, row0_minus)
    max_diff = pair_diff
    ref_diff = 0.0

    if check_single_row_reference:
        out_single = predict_batch([h.copy()])
        row0_single = _to_flat_float_array(out_single[0])
        ref_diff = max(_max_abs_diff(row0_plus, row0_single), _max_abs_diff(row0_minus, row0_single))
        max_diff = max(max_diff, ref_diff)

    passed = math.isfinite(max_diff) and (max_diff <= tol)
    detail = (
        f"2-row counterfactual Row-0 shift={pair_diff:.3e}, "
        f"vs-single-row diff={ref_diff:.3e} (delta=+/-{delta:g})."
    )
    return CausalAuditCheck(
        name="batch_counterfactual",
        passed=passed,
        statistic=max_diff,
        threshold=tol,
        detail=detail,
    )


def audit_martingale_impossibility(
    predict_origins: Callable[[list[np.ndarray]], Sequence[float] | np.ndarray],
    *,
    n_origins: int = 128,
    min_context: int = 150,
    alpha_test: float = 1e-3,
    seed: int = 2026,
) -> tuple[CausalAuditCheck, dict[str, float]]:
    """Martingale impossibility test on an exact Gaussian random walk."""
    if n_origins < 30:
        raise ValueError("n_origins must be at least 30 for reliable martingale inference.")

    rng = np.random.default_rng(seed)
    total_len = min_context + n_origins + 2
    eps = rng.normal(0.0, 1.0, size=total_len)
    rw = np.cumsum(eps)

    origins = [rw[:t].copy() for t in range(min_context, min_context + n_origins)]
    y_true = np.array([rw[t] for t in range(min_context, min_context + n_origins)], dtype=np.float64)
    y_prev = np.array([rw[t - 1] for t in range(min_context, min_context + n_origins)], dtype=np.float64)
    true_inc = y_true - y_prev

    raw_preds = predict_origins(origins)
    preds = np.asarray(raw_preds, dtype=np.float64).ravel()
    if preds.size != n_origins or not np.all(np.isfinite(preds)):
        chk = CausalAuditCheck(
            name="martingale_impossibility",
            passed=False,
            statistic=float("inf"),
            threshold=alpha_test,
            detail=f"Expected {n_origins} finite 1-step point forecasts, got shape {preds.shape}.",
        )
        return chk, {"mae": float("nan"), "naive_mae": float("nan"), "corr": float("nan"), "p_value": 0.0}

    pred_inc = preds - y_prev
    mae_model = float(np.mean(np.abs(y_true - preds)))
    mae_naive = float(np.mean(np.abs(y_true - y_prev)))

    std_pred = float(np.std(pred_inc))
    std_true = float(np.std(true_inc))
    corr = float(np.corrcoef(pred_inc, true_inc)[0, 1]) if (std_pred >= 1e-12 and std_true >= 1e-12) else 0.0

    # Exact finite-sample martingale-difference tests (immune to Dickey-Fuller / Stambaugh
    # endogenous-regressor bias from sample-mean centering in Pearson r):
    # Conditionally on F_{t-1}, sign(pred_inc_t) in {-1,+1} is fixed and true_inc_t ~ N(0,1),
    # so W_t = sign(pred_inc_t) * true_inc_t ~ i.i.d. N(0,1) EXACTLY under H0 for any
    # F_{t-1}-measurable forecaster, and I{sign(pred_inc_t)==sign(true_inc_t)} ~ i.i.d. Bern(0.5).
    nz = np.abs(pred_inc) > 1e-12
    k_nz = int(np.sum(nz))
    if k_nz == 0:
        mds_z = 0.0
        p_mds = 1.0
        p_sign = 1.0
        dir_acc = 50.0
    else:
        signs = np.sign(pred_inc[nz])
        eps_nz = true_inc[nz]
        mds_z = float(np.sum(signs * eps_nz) / math.sqrt(k_nz))
        p_mds = min(1.0, 2.0 * _normal_sf(abs(mds_z)))  # two-sided: catches + and - leaks
        n_hits = int(np.sum(signs == np.sign(eps_nz)))
        p_sign = _binomial_two_sided_p(n_hits, k_nz)
        dir_acc = float(100.0 * n_hits / k_nz)

    p_combined = min(1.0, 2.0 * min(p_mds, p_sign))
    passed = p_combined >= alpha_test

    detail = (
        f"MAE={mae_model:.4f} vs naive={mae_naive:.4f} (Bayes={_SQRT_2_OVER_PI:.4f}), "
        f"T_MDS={mds_z:+.3f} (K'={k_nz}), corr={corr:+.4f}, DirAcc={dir_acc:.1f}%, p={p_combined:.3e}."
    )
    chk = CausalAuditCheck(
        name="martingale_impossibility",
        passed=passed,
        statistic=p_combined,
        threshold=alpha_test,
        detail=detail,
    )
    return chk, {
        "mae": mae_model,
        "naive_mae": mae_naive,
        "corr": corr,
        "mds_z": mds_z,
        "p_value": p_combined,
        "dir_acc": dir_acc,
        "k_nonzero": float(k_nz),
    }


def audit_calibration_causality(
    predict_intervals: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]],
    *,
    y: np.ndarray | None = None,
    start_idx: int | None = None,
    alpha: float = 0.05,
    perturb_scale: float = 1e4,
    tol: float = 1e-12,
    seed: int = 2026,
) -> tuple[CausalAuditCheck, dict[str, float]]:
    """Audit sequential conformal interval calibration for lookahead and structural validity."""
    y_arr = _default_test_series(220, seed=seed) if y is None else np.asarray(y, dtype=np.float64).ravel()
    n = len(y_arr)
    t0 = max(40, n // 3) if start_idx is None else int(start_idx)
    if not (10 <= t0 < n - 10):
        raise ValueError(f"start_idx={t0} must satisfy 10 <= start_idx < len(y) - 10.")

    lo_base, hi_base = predict_intervals(y_arr.copy(), t0)
    lo_base = np.asarray(lo_base, dtype=np.float64).ravel()
    hi_base = np.asarray(hi_base, dtype=np.float64).ravel()
    m = n - t0
    if lo_base.size != m or hi_base.size != m:
        chk = CausalAuditCheck(
            name="calibration_causality",
            passed=False,
            statistic=float("inf"),
            threshold=tol,
            detail=f"Expected interval length {m}, got lower={lo_base.size}, upper={hi_base.size}.",
        )
        return chk, {"max_diff": float("inf"), "coverage": float("nan"), "crossing_rate": float("nan")}

    finite_ok = bool(np.all(np.isfinite(lo_base)) and np.all(np.isfinite(hi_base)))
    crossing_rate = float(np.mean(lo_base > hi_base + 1e-12)) if finite_ok else 1.0
    y_eval = y_arr[t0:]
    emp_cov = float(np.mean((y_eval >= lo_base) & (y_eval <= hi_base))) if finite_ok else float("nan")

    checkpoints = sorted({t0 + m // 4, t0 + m // 2, t0 + (3 * m) // 4})
    max_diff = 0.0
    worst_cp = checkpoints[0]
    for cp in checkpoints:
        prefix_len = cp - t0 + 1
        tail_len = n - cp
        alt = np.where((np.arange(tail_len) % 2) == 0, 1.0, -1.0)
        for sign in (+1.0, -1.0):
            y_pert = y_arr.copy()
            y_pert[cp:] = y_pert[cp:] + sign * perturb_scale * alt
            lo_p, hi_p = predict_intervals(y_pert, t0)
            lo_p = np.asarray(lo_p, dtype=np.float64).ravel()
            hi_p = np.asarray(hi_p, dtype=np.float64).ravel()
            d_lo = _max_abs_diff(lo_base[:prefix_len], lo_p[:prefix_len])
            d_hi = _max_abs_diff(hi_base[:prefix_len], hi_p[:prefix_len])
            d = max(d_lo, d_hi)
            if d > max_diff:
                max_diff = d
                worst_cp = cp

    passed = finite_ok and (crossing_rate == 0.0) and math.isfinite(max_diff) and (max_diff <= tol)
    detail = (
        f"prefix_max_diff={max_diff:.3e} (worst_cp={worst_cp}), "
        f"crossing_rate={crossing_rate:.1%}, emp_cov={emp_cov:.1%} (nominal={1.0 - alpha:.1%})."
    )
    chk = CausalAuditCheck(
        name="calibration_causality",
        passed=passed,
        statistic=max_diff,
        threshold=tol,
        detail=detail,
    )
    return chk, {
        "max_diff": max_diff,
        "coverage": emp_cov,
        "crossing_rate": crossing_rate,
    }


def _invoke_estimator_step(est: Any, h: int, level: Sequence[int]) -> Any:
    """Invoke ``forecast`` or ``predict`` on a fitted estimator with graceful signature handling."""
    fn = getattr(est, "forecast", None)
    if fn is None:
        fn = getattr(est, "predict", None)
    if fn is None:
        raise AttributeError(f"Estimator {type(est).__name__} exposes neither 'forecast' nor 'predict'.")
    for kwargs in (
        {"h": h, "level": list(level)},
        {"h": h, "levels": list(level)},
        {"h": h},
        {"horizon": h},
    ):
        try:
            return fn(**kwargs)
        except TypeError:
            continue
    return fn(h)


def _adapt_fit_forecast_estimator(
    estimator_factory: Callable[[], Any],
    h: int = 1,
    level: Sequence[int] = (95,),
) -> tuple[
    Callable[[np.ndarray, int], Any],
    Callable[[list[np.ndarray]], np.ndarray],
]:
    """Adapt any ``fit(y).forecast/predict(h=..., level=...)`` estimator for causal audits."""

    def _predict_series(y_full: np.ndarray, origin_t: int) -> Any:
        est = estimator_factory()
        est.fit(y_full[:origin_t])
        return _invoke_estimator_step(est, h=h, level=level)

    def _predict_origins(contexts: list[np.ndarray]) -> np.ndarray:
        out = np.empty(len(contexts), dtype=np.float64)
        for i, ctx in enumerate(contexts):
            est = estimator_factory()
            est.fit(ctx)
            res = _invoke_estimator_step(est, h=1, level=level)
            if hasattr(res, "mean") and res.mean is not None:
                out[i] = float(np.asarray(res.mean, dtype=np.float64).ravel()[0])
            elif hasattr(res, "point") and res.point is not None:
                out[i] = float(np.asarray(res.point, dtype=np.float64).ravel()[0])
            else:
                out[i] = float(_to_flat_float_array(res)[0])
        return out

    return _predict_series, _predict_origins


def certify_causal_conformal(
    *,
    estimator_factory: Callable[[], Any] | None = None,
    predict_series: Callable[[np.ndarray, int], Any] | None = None,
    predict_batch: Callable[[list[np.ndarray]], Any] | None = None,
    predict_origins: Callable[[list[np.ndarray]], Sequence[float] | np.ndarray] | None = None,
    predict_intervals: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]] | None = None,
    y: np.ndarray | None = None,
    prefix_tol: float = 1e-12,
    batch_tol: float = 1e-6,
    martingale_origins: int = 128,
    martingale_alpha: float = 1e-3,
    calibration_alpha: float = 0.05,
    seed: int = 2026,
) -> CausalConformalCertificate:
    """Run the Causal Conformal Forecasting certification suite."""
    if estimator_factory is not None:
        est_series, est_origins = _adapt_fit_forecast_estimator(estimator_factory)
        if predict_series is None:
            predict_series = est_series
        if predict_origins is None:
            predict_origins = est_origins

    if (
        predict_series is None
        and predict_batch is None
        and predict_origins is None
        and predict_intervals is None
    ):
        raise ValueError(
            "Provide at least one of estimator_factory, predict_series, "
            "predict_batch, predict_origins, or predict_intervals."
        )

    checks: dict[str, CausalAuditCheck] = {}
    max_prefix_diff: float | None = None
    max_batch_diff: float | None = None
    batch_pair_diff: float | None = None
    batch_ref_diff: float | None = None
    mart_mae: float | None = None
    mart_naive_mae: float | None = None
    mart_corr: float | None = None
    mart_mds_z: float | None = None
    mart_p: float | None = None
    cal_max_diff: float | None = None
    cal_cov: float | None = None

    if predict_series is not None:
        chk = audit_prefix_causality(predict_series, y=y, tol=prefix_tol, seed=seed)
        checks[chk.name] = chk
        max_prefix_diff = chk.statistic

    if predict_batch is not None:
        chk = audit_batch_counterfactual(predict_batch, tol=batch_tol, seed=seed)
        checks[chk.name] = chk
        max_batch_diff = chk.statistic
        # Extract pair vs reference diff from detail cleanly
        import re as _re
        _m_pair = _re.search(r"Row-0 shift=([0-9.eE+-]+|inf)", chk.detail)
        _m_ref = _re.search(r"vs-single-row diff=([0-9.eE+-]+|inf)", chk.detail)
        batch_pair_diff = float(_m_pair.group(1)) if _m_pair else max_batch_diff
        batch_ref_diff = float(_m_ref.group(1)) if _m_ref else 0.0

    if predict_origins is not None:
        chk, stats = audit_martingale_impossibility(
            predict_origins,
            n_origins=martingale_origins,
            alpha_test=martingale_alpha,
            seed=seed,
        )
        checks[chk.name] = chk
        mart_mae = stats["mae"]
        mart_naive_mae = stats["naive_mae"]
        mart_corr = stats["corr"]
        mart_mds_z = stats.get("mds_z")
        mart_p = stats["p_value"]

    if predict_intervals is not None:
        chk, stats = audit_calibration_causality(
            predict_intervals,
            y=y,
            alpha=calibration_alpha,
            tol=prefix_tol,
            seed=seed,
        )
        checks[chk.name] = chk
        cal_max_diff = stats["max_diff"]
        cal_cov = stats["coverage"]

    certified = all(c.passed for c in checks.values())
    return CausalConformalCertificate(
        certified=certified,
        checks=checks,
        max_prefix_diff=max_prefix_diff,
        max_batch_diff=max_batch_diff,
        batch_pair_diff=batch_pair_diff,
        batch_ref_diff=batch_ref_diff,
        martingale_mae=mart_mae,
        martingale_naive_mae=mart_naive_mae,
        martingale_corr=mart_corr,
        martingale_mds_z=mart_mds_z,
        martingale_p_value=mart_p,
        calibration_max_diff=cal_max_diff,
        calibration_coverage=cal_cov,
    )
