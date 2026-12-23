"""ConformalSCUM & ConformalAutoCES: Distribution-free SCUM and Complex Exponential Smoothing.

Pure NumPy with optional Numba JIT acceleration (zero ``statsforecast``,
``statsmodels``, ``scipy``, or ``R`` dependencies). Implements:

* :class:`ConformalAutoCES` — Fast Complex Exponential Smoothing
  (Svetunkov & Kourentzes 2018) supporting non-seasonal (``"N"``), simple
  seasonal (``"S"``), partial seasonal (``"P"``), full complex seasonal
  (``"F"``), and automatic AICc model selection (``"Z"``) with strictly causal
  rolling-origin conformal prediction intervals.
* :class:`ConformalSCUM` — Conformal Simple Combination of Univariate Models
  (Petropoulos & Svetunkov 2020 + VN1 intermittent supply-chain champion) with:

  - ``mode="classic"``: M4 SCUM median across ETS, ARIMA, Dynamic Optimized
    Theta, and AutoCES (with optional ``fast=True`` / ``include_mfles=True``).
  - ``mode="vn1"`` / ``mode="intermittent"``: VN1 Supply-Chain SCUM median
    across SES, ADIDA, IMAPA, TSB, Croston-SBA, and Discrete NB Renewal with
    optional integer deadband and trailing-zero obsolescence guard.
  - ``mode="auto"``: Soft-regime universal SCUM that smoothly pools continuous
    and intermittent members via causal Syntetos-Boylan ``ADI`` / ``zero_frac``
    weighted medians without hard class-switching cliffs.
  - **Ensemble-Disagreement Normalized Conformal Calibration**:
    strictly causal rolling-origin calibration using
    :math:`r_{t,h} = (y_{t+h} - \\hat{y}_{t+h}^{\\text{SCUM}}) /
    \\max(\\text{IQR}_k(\\hat{y}_{t+h}^{(k)}), \\sigma_{\\text{floor}})`,
    asymmetric finite-sample conformal quantiles, isotonic non-crossing
    rearrangement across all coverage levels, positivity guard, and
    **Cumulative Lead-Time Conformal Calibration** via
    :meth:`ConformalSCUM.forecast_lead_time`.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from conformalforecasting._base import _levels, _series
from conformalforecasting.auto import (
    _ConformalAutoBase,
    _allow_log_transform,
    _boxcox_fwd_nb,
    _boxcox_inv_arr,
    _damped_holt_short_conformal,
    _fit_airline_css_nb,
    _fit_fast_ets_ms_nb,
    _fit_fast_theta_ms_nb,
    _flat_plateau_conformal,
    _is_flat_plateau,
    _mfles_backtest_ms_nb,
    _sarima_hr_ms_nb,
)
from conformalforecasting.ets import ForecastResult
from conformalforecasting.intermittent import (
    _adida_core_nb,
    _croston_core_nb,
    _exact_nb_renewal_probs_nb,
    _fit_size_level_nb,
    _tsb_core_nb,
)

__all__ = [
    "ConformalAutoCES",
    "ConformalSCUM",
    "ForecastResult",
]

try:
    import numba as _nb

    _HAS_NUMBA = True

    def _njit(**kw: Any):
        return _nb.njit(**kw)
except Exception:
    _HAS_NUMBA = False

    def _njit(**kw: Any):
        def _dec(fn):
            return fn

        return _dec


# ----------------------------------------------------------- Stability & quantile utilities


@_njit(cache=True, error_model="numpy")
def _eig2x2_max_abs(a11: float, a12: float, a21: float, a22: float) -> float:
    """Exact spectral radius of a real 2x2 matrix."""
    tr = a11 + a22
    det = a11 * a22 - a12 * a21
    disc = tr * tr - 4.0 * det
    if disc >= 0.0:
        s = math.sqrt(disc)
        l1 = abs(0.5 * (tr + s))
        l2 = abs(0.5 * (tr - s))
        return l1 if l1 > l2 else l2
    # Complex conjugate eigenvalues: |lambda|^2 = (tr/2)^2 + (-disc)/4 = det
    return math.sqrt(det) if det > 0.0 else 0.0


@_njit(cache=True, error_model="numpy")
def _ces_pair_stable(a0: float, a1: float, variant: int) -> bool:
    """Check strict filter invertibility (spectral radius of D = F - g w' < 0.995)."""
    if variant == 0:
        # Complex complement (1 - alpha) = (1 - a0) - i*a1
        # F = [[1, a1], [0, 1 - a0]], g = [a0 - a1, a0 + a1]
        # D = F - g w' = [[1 - a0 + a1, a1], [-(a0 + a1), 1 - a0]]
        d11 = 1.0 - a0 + a1
        d12 = a1
        d21 = -(a0 + a1)
        d22 = 1.0 - a0
        f_rad = _eig2x2_max_abs(1.0, a1, 0.0, 1.0 - a0)
        if f_rad > 1.02:
            return False
    else:
        # Coupled Svetunkov-Kourentzes complement (1 - a0) + i*(1 - a1)
        # F = [[1, -(1 - a1)], [1, 1 - a0]], g = [a0 - a1, a0 + a1]
        # D = [[1 - a0 + a1, -(1 - a1)], [1 - a0 - a1, 1 - a0]]
        d11 = 1.0 - a0 + a1
        d12 = -(1.0 - a1)
        d21 = 1.0 - a0 - a1
        d22 = 1.0 - a0
        f_rad = _eig2x2_max_abs(1.0, -(1.0 - a1), 1.0, 1.0 - a0)
        if f_rad > 1.04:
            return False
    return _eig2x2_max_abs(d11, d12, d21, d22) < 0.992


def _asymmetric_conformal_quantiles(residuals: np.ndarray, qs: np.ndarray, n_eff: float | None = None) -> np.ndarray:
    """Exact finite-sample asymmetric split-conformal quantiles for a 1D residual array.

    For sorted residuals ``r_(1) <= ... <= r_(M)``:
      * Lower tail ``tau < 0.5`` uses order statistic ``max(1, floor((n_eff + 1) * tau))``
        mapped onto ``[0, M - 1]``.
      * Upper tail ``tau > 0.5`` uses order statistic ``min(n_eff, ceil((n_eff + 1) * tau))``
        mapped onto ``[0, M - 1]``.
      * Center ``tau == 0.5`` uses the empirical median.
    """
    r = np.asarray(residuals, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]
    nq = len(qs)
    if r.size == 0:
        return np.zeros(nq, dtype=np.float64)
    r.sort()
    m = r.size
    eff = float(m) if (n_eff is None or n_eff >= float(m)) else max(2.0, float(n_eff))
    out = np.empty(nq, dtype=np.float64)
    for i in range(nq):
        tau = float(qs[i])
        if abs(tau - 0.5) < 1e-12:
            mid = m // 2
            out[i] = r[mid] if (m % 2 == 1) else 0.5 * (r[mid - 1] + r[mid])
        elif tau < 0.5:
            p_adj = max(0.0, math.floor((eff + 1.0) * tau) / eff)
            idx = max(0, min(m - 1, int(math.floor(p_adj * m)) - (1 if p_adj >= 1.0 else 0)))
            if eff == float(m):
                k = int(math.floor((m + 1) * tau))
                idx = max(0, min(m - 1, k - 1))
            out[i] = r[idx]
        else:
            p_adj = min(1.0, math.ceil((eff + 1.0) * tau) / eff)
            if eff == float(m):
                k = int(math.ceil((m + 1) * tau))
                idx = max(0, min(m - 1, k - 1))
            else:
                pos = p_adj * (m - 1)
                idx = max(0, min(m - 1, int(math.ceil(pos))))
            out[i] = r[idx]
    return out


def _weighted_median_1d(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted median of 1D values with non-negative weights."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(v) & (w > 0.0)
    if not np.any(mask):
        return 0.0
    v = v[mask]
    w = w[mask]
    if v.size == 1:
        return float(v[0])
    order = np.argsort(v)
    vs = v[order]
    ws = w[order]
    cw = np.cumsum(ws)
    half = 0.5 * cw[-1]
    idx = int(np.searchsorted(cw, half))
    if idx >= vs.size:
        idx = vs.size - 1
    if idx > 0 and abs(cw[idx - 1] - half) < 1e-12:
        return float(0.5 * (vs[idx - 1] + vs[idx]))
    return float(vs[idx])


def _weighted_median_axis0(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute weighted median along axis 0 of a (K, ...) array."""
    K = mat.shape[0]
    w = np.asarray(weights, dtype=np.float64).ravel()
    if np.allclose(w, w[0], rtol=1e-9, atol=1e-12):
        return np.median(mat, axis=0)
    flat = mat.reshape(K, -1)
    n_cols = flat.shape[1]
    out = np.empty(n_cols, dtype=np.float64)
    for c in range(n_cols):
        out[c] = _weighted_median_1d(flat[:, c], w)
    return out.reshape(mat.shape[1:])


def _iqr_axis0(mat: np.ndarray) -> np.ndarray:
    """Interquartile range Q_75 - Q_25 along axis 0 of a (K, ...) array."""
    if mat.shape[0] <= 1:
        return np.zeros(mat.shape[1:], dtype=np.float64)
    q75 = np.quantile(mat, 0.75, axis=0)
    q25 = np.quantile(mat, 0.25, axis=0)
    return np.maximum(q75 - q25, 0.0)


def _causal_prefix_scale(y: np.ndarray, t: int) -> float:
    """Strictly causal innovation scale computed ONLY from y[:t]."""
    sub = y[:t]
    n = sub.size
    if n <= 1:
        return 1.0
    diffs = np.abs(np.diff(sub))
    mad_diff = float(np.mean(diffs))
    dev_mean = float(np.mean(np.abs(sub - float(np.mean(sub)))))
    sc = 0.5 * mad_diff + 0.5 * dev_mean
    if np.isfinite(sc) and sc > 1e-8:
        return sc
    sd = float(np.std(sub))
    if np.isfinite(sd) and sd > 1e-8:
        return sd
    nz = np.abs(sub[sub != 0.0])
    if nz.size > 0:
        return max(0.1 * float(np.mean(nz)), 1e-6)
    return 1.0


# ----------------------------------------------------------- Part 1: Fast Pure-NumPy/Numba AutoCES


@_njit(cache=True, error_model="numpy")
def _ces_core_nb(
    y: np.ndarray,
    m: int,
    sea_code: int,
    variant: int,
    a0: float,
    a1: float,
    b0: float,
    b1: float,
    H: int,
    use_scale: bool,
):
    """Complex Exponential Smoothing state-space filter and multi-step rollout.

    sea_code:
      0 = N (non-seasonal)
      1 = S (simple seasonal at lag m)
      2 = P (partial seasonal: complex core + real additive seasonal)
      3 = F (full seasonal: complex core + complex seasonal pair)
    """
    n = len(y)
    f_out = np.zeros(max(H, 1), dtype=np.float64)
    if not _ces_pair_stable(a0, a1, variant):
        return f_out, np.zeros((1, max(H, 1))), np.zeros((1, max(H, 1))), np.ones(1), 0, 1.0, 0, 1e30, False
    if sea_code == 3:
        if not _ces_pair_stable(b0, b1, 0):
            return f_out, np.zeros((1, max(H, 1))), np.zeros((1, max(H, 1))), np.ones(1), 0, 1.0, 0, 1e30, False
    elif sea_code == 2:
        if b0 < 0.0 or b0 > 0.95:
            return f_out, np.zeros((1, max(H, 1))), np.zeros((1, max(H, 1))), np.ones(1), 0, 1.0, 0, 1e30, False

    m_eff = m if (m > 1 and sea_code > 0) else 1
    if sea_code > 0 and n < 2 * m_eff + 4:
        return f_out, np.zeros((1, max(H, 1))), np.zeros((1, max(H, 1))), np.ones(1), 0, 1.0, 0, 1e30, False

    # Causal state initialization using initial observations
    k0 = min(n, max(4, m_eff))
    mu0 = 0.0
    for i in range(k0):
        mu0 += y[i]
    mu0 /= max(k0, 1)

    l_buf = np.zeros(m_eff, dtype=np.float64)
    c_buf = np.zeros(m_eff, dtype=np.float64)
    s0_buf = np.zeros(m_eff, dtype=np.float64)
    s1_buf = np.zeros(m_eff, dtype=np.float64)

    l = mu0
    c = 0.0
    if sea_code == 0:
        if variant == 0:
            slope = (y[k0 - 1] - y[0]) / max(float(k0 - 1), 1.0)
            c = slope / a1 if abs(a1) > 0.05 else 0.0
        else:
            c = mu0 / max(a0, 0.25)
    elif sea_code == 1:
        k_cyc = 2 if n >= 2 * m_eff else 1
        for j in range(m_eff):
            acc = 0.0
            for cy in range(k_cyc):
                acc += y[cy * m_eff + j]
            lj = acc / k_cyc
            l_buf[j] = lj
            if variant == 0:
                if k_cyc >= 2 and abs(a1) > 0.05:
                    c_buf[j] = (y[m_eff + j] - y[j]) / a1
                else:
                    c_buf[j] = 0.0
            else:
                c_buf[j] = lj / max(a0, 0.25)
    else:
        # P or F: initialize seasonal offsets from first 2 cycles, zero-mean
        mu2 = 0.0
        for i in range(2 * m_eff):
            mu2 += y[i]
        mu2 /= 2.0 * m_eff
        l = mu2
        if variant == 0:
            s_c1 = 0.0
            s_c2 = 0.0
            for j in range(m_eff):
                s_c1 += y[j]
                s_c2 += y[m_eff + j]
            slope = (s_c2 - s_c1) / float(m_eff * m_eff)
            c = slope / a1 if abs(a1) > 0.05 else 0.0
        else:
            c = mu2 / max(a0, 0.25)
        sm = 0.0
        for j in range(m_eff):
            v = 0.5 * (y[j] + y[m_eff + j]) - mu2
            s0_buf[j] = v
            sm += v
        sm /= m_eff
        for j in range(m_eff):
            s0_buf[j] -= sm
            s1_buf[j] = 0.0

    # Warm-up length and recent-tail evaluation window for non-stationary regime selection
    t_warm = max(2 * m_eff if sea_code > 0 else 8, 10)
    if t_warm >= n - 2:
        t_warm = max(2, n // 3)
    tail_span = n // 2 if (n // 2) < 180 else 180
    t_eval = n - tail_span
    if t_eval < t_warm:
        t_eval = t_warm
    if t_eval >= n - 2:
        t_eval = t_warm
    n_rec_max = max(0, n - H - t_warm + 1) if H > 0 else 0
    z_mat = np.empty((max(n_rec_max, 1), max(H, 1)), dtype=np.float64)
    f_mat = np.empty((max(n_rec_max, 1), max(H, 1)), dtype=np.float64)
    sc_hist = np.empty(max(n_rec_max, 1), dtype=np.float64)

    # Causal innovation scale initialization
    d0 = 0.0
    c_d = min(n, 30)
    for i in range(1, c_d):
        d0 += abs(y[i] - y[i - 1])
    sc_e = max(d0 / max(c_d - 1, 1), 1e-4)
    nz_sum = 0.0
    nz_cnt = 0
    loss_1 = 0.0
    n_loss = 0
    rec_i = 0

    # Working buffers for multi-step rollout
    l_sim = np.empty(m_eff, dtype=np.float64)
    c_sim = np.empty(m_eff, dtype=np.float64)
    s0_sim = np.empty(m_eff, dtype=np.float64)
    s1_sim = np.empty(m_eff, dtype=np.float64)

    y_scale_bound = 1.0
    for i in range(n):
        av = abs(y[i])
        if av > y_scale_bound:
            y_scale_bound = av
    hard_cap = 1e6 * y_scale_bound + 1e6

    for t in range(n):
        nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
        sc_floor = max(1e-8 * nz_mean, 1e-10)
        sc_cur = (sc_e if sc_e > sc_floor else sc_floor) if use_scale else 1.0

        # Strictly causal multi-step rollout BEFORE observing y[t]
        if H > 0 and t >= t_warm and t <= n - H and rec_i < n_rec_max:
            sc_hist[rec_i] = sc_cur
            if sea_code == 0:
                lf = l
                cf = c
                for k in range(H):
                    fk = lf
                    if not np.isfinite(fk) or abs(fk) > hard_cap:
                        return f_out, z_mat, f_mat, sc_hist, 0, sc_cur, t_warm, 1e30, False
                    f_mat[rec_i, k] = fk
                    zv = (y[t + k] - fk) / sc_cur
                    z_mat[rec_i, k] = 15.0 if zv > 15.0 else (-15.0 if zv < -15.0 else zv)
                    if variant == 0:
                        ln = lf + a1 * cf
                        cn = (1.0 - a0) * cf
                    else:
                        ln = lf - (1.0 - a1) * cf
                        cn = lf + (1.0 - a0) * cf
                    lf, cf = ln, cn
            elif sea_code == 1:
                for j in range(m_eff):
                    l_sim[j] = l_buf[j]
                    c_sim[j] = c_buf[j]
                for k in range(H):
                    idx = (t + k) % m_eff
                    fk = l_sim[idx]
                    if not np.isfinite(fk) or abs(fk) > hard_cap:
                        return f_out, z_mat, f_mat, sc_hist, 0, sc_cur, t_warm, 1e30, False
                    f_mat[rec_i, k] = fk
                    zv = (y[t + k] - fk) / sc_cur
                    z_mat[rec_i, k] = 15.0 if zv > 15.0 else (-15.0 if zv < -15.0 else zv)
                    if variant == 0:
                        ln = l_sim[idx] + a1 * c_sim[idx]
                        cn = (1.0 - a0) * c_sim[idx]
                    else:
                        ln = l_sim[idx] - (1.0 - a1) * c_sim[idx]
                        cn = l_sim[idx] + (1.0 - a0) * c_sim[idx]
                    l_sim[idx] = ln
                    c_sim[idx] = cn
            else:
                lf = l
                cf = c
                for j in range(m_eff):
                    s0_sim[j] = s0_buf[j]
                    s1_sim[j] = s1_buf[j]
                for k in range(H):
                    idx = (t + k) % m_eff
                    fk = lf + s0_sim[idx]
                    if not np.isfinite(fk) or abs(fk) > hard_cap:
                        return f_out, z_mat, f_mat, sc_hist, 0, sc_cur, t_warm, 1e30, False
                    f_mat[rec_i, k] = fk
                    zv = (y[t + k] - fk) / sc_cur
                    z_mat[rec_i, k] = 15.0 if zv > 15.0 else (-15.0 if zv < -15.0 else zv)
                    if variant == 0:
                        ln = lf + a1 * cf
                        cn = (1.0 - a0) * cf
                    else:
                        ln = lf - (1.0 - a1) * cf
                        cn = lf + (1.0 - a0) * cf
                    lf, cf = ln, cn
                    if sea_code == 3:
                        sn0 = s0_sim[idx] + b1 * s1_sim[idx]
                        sn1 = (1.0 - b0) * s1_sim[idx]
                        s0_sim[idx] = sn0
                        s1_sim[idx] = sn1
            rec_i += 1

        # One-step prediction and innovation
        idx_t = t % m_eff
        if sea_code == 0:
            mu = l
        elif sea_code == 1:
            mu = l_buf[idx_t]
        else:
            mu = l + s0_buf[idx_t]

        if not np.isfinite(mu) or abs(mu) > hard_cap:
            return f_out, z_mat, f_mat, sc_hist, 0, sc_cur, t_warm, 1e30, False

        e = y[t] - mu
        if t >= t_eval:
            loss_1 += e * e
            n_loss += 1

        # Robust innovation clipping to prevent outlier state explosion
        sc_h = sc_e if sc_e > sc_floor else sc_floor
        cap = 6.0 * sc_h
        e_st = cap if e > cap else (-cap if e < -cap else e)
        sc_e = max(0.10 * min(abs(e), 4.0 * sc_h) + 0.90 * sc_e, sc_floor)
        if abs(y[t]) > 0.0:
            nz_sum += abs(y[t])
            nz_cnt += 1

        # State transition
        if sea_code == 0:
            if variant == 0:
                ln = l + a1 * c + (a0 - a1) * e_st
                cn = (1.0 - a0) * c + (a0 + a1) * e_st
            else:
                ln = l - (1.0 - a1) * c + (a0 - a1) * e_st
                cn = l + (1.0 - a0) * c + (a0 + a1) * e_st
            l, c = ln, cn
        elif sea_code == 1:
            lt = l_buf[idx_t]
            ct = c_buf[idx_t]
            if variant == 0:
                l_buf[idx_t] = lt + a1 * ct + (a0 - a1) * e_st
                c_buf[idx_t] = (1.0 - a0) * ct + (a0 + a1) * e_st
            else:
                l_buf[idx_t] = lt - (1.0 - a1) * ct + (a0 - a1) * e_st
                c_buf[idx_t] = lt + (1.0 - a0) * ct + (a0 + a1) * e_st
        elif sea_code == 2:
            if variant == 0:
                ln = l + a1 * c + (a0 - a1) * e_st
                cn = (1.0 - a0) * c + (a0 + a1) * e_st
            else:
                ln = l - (1.0 - a1) * c + (a0 - a1) * e_st
                cn = l + (1.0 - a0) * c + (a0 + a1) * e_st
            l, c = ln, cn
            s0_buf[idx_t] = s0_buf[idx_t] + b0 * e_st
            if idx_t == m_eff - 1:
                sm = 0.0
                for j in range(m_eff):
                    sm += s0_buf[j]
                sm /= m_eff
                for j in range(m_eff):
                    s0_buf[j] -= sm
                l += sm
        else:
            if variant == 0:
                ln = l + a1 * c + (a0 - a1) * e_st
                cn = (1.0 - a0) * c + (a0 + a1) * e_st
            else:
                ln = l - (1.0 - a1) * c + (a0 - a1) * e_st
                cn = l + (1.0 - a0) * c + (a0 + a1) * e_st
            l, c = ln, cn
            st0 = s0_buf[idx_t]
            st1 = s1_buf[idx_t]
            s0_buf[idx_t] = st0 + b1 * st1 + (b0 - b1) * e_st
            s1_buf[idx_t] = (1.0 - b0) * st1 + (b0 + b1) * e_st
            if idx_t == m_eff - 1:
                sm = 0.0
                for j in range(m_eff):
                    sm += s0_buf[j]
                sm /= m_eff
                for j in range(m_eff):
                    s0_buf[j] -= sm
                l += sm

    if n_loss < 2 or not np.isfinite(loss_1):
        return f_out, z_mat, f_mat, sc_hist, 0, 1.0, t_warm, 1e30, False

    nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
    sc_floor = max(1e-8 * nz_mean, 1e-10)
    sc_last = (sc_e if sc_e > sc_floor else sc_floor) if use_scale else 1.0

    # Final H-step forecast from end of training history
    if H > 0:
        if sea_code == 0:
            lf = l
            cf = c
            for k in range(H):
                if not np.isfinite(lf) or abs(lf) > hard_cap:
                    return f_out, z_mat, f_mat, sc_hist, 0, sc_last, t_warm, 1e30, False
                f_out[k] = lf
                if variant == 0:
                    lf, cf = lf + a1 * cf, (1.0 - a0) * cf
                else:
                    lf, cf = lf - (1.0 - a1) * cf, lf + (1.0 - a0) * cf
        elif sea_code == 1:
            for j in range(m_eff):
                l_sim[j] = l_buf[j]
                c_sim[j] = c_buf[j]
            for k in range(H):
                idx = (n + k) % m_eff
                fk = l_sim[idx]
                if not np.isfinite(fk) or abs(fk) > hard_cap:
                    return f_out, z_mat, f_mat, sc_hist, 0, sc_last, t_warm, 1e30, False
                f_out[k] = fk
                if variant == 0:
                    l_sim[idx], c_sim[idx] = l_sim[idx] + a1 * c_sim[idx], (1.0 - a0) * c_sim[idx]
                else:
                    l_sim[idx], c_sim[idx] = (
                        l_sim[idx] - (1.0 - a1) * c_sim[idx],
                        l_sim[idx] + (1.0 - a0) * c_sim[idx],
                    )
        else:
            lf = l
            cf = c
            for j in range(m_eff):
                s0_sim[j] = s0_buf[j]
                s1_sim[j] = s1_buf[j]
            for k in range(H):
                idx = (n + k) % m_eff
                fk = lf + s0_sim[idx]
                if not np.isfinite(fk) or abs(fk) > hard_cap:
                    return f_out, z_mat, f_mat, sc_hist, 0, sc_last, t_warm, 1e30, False
                f_out[k] = fk
                if variant == 0:
                    lf, cf = lf + a1 * cf, (1.0 - a0) * cf
                else:
                    lf, cf = lf - (1.0 - a1) * cf, lf + (1.0 - a0) * cf
                if sea_code == 3:
                    s0_sim[idx], s1_sim[idx] = (
                        s0_sim[idx] + b1 * s1_sim[idx],
                        (1.0 - b0) * s1_sim[idx],
                    )

    return f_out, z_mat, f_mat, sc_hist, rec_i, sc_last, t_warm, loss_1 / float(n_loss), True


@_njit(cache=True, error_model="numpy")
def _fit_ces_spec_nb(y: np.ndarray, m: int, sea_code: int, variant: int, H: int, use_scale: bool):
    """Fast 2-stage grid + coordinate pattern search for a single CES specification."""
    if variant == 0:
        a0_grid = np.array([0.05, 0.18, 0.45, 0.90, 1.35], dtype=np.float64)
        a1_grid = np.array([-0.05, 0.0, 0.05, 0.15, 0.35], dtype=np.float64)
    else:
        a0_grid = np.array([0.90, 1.25, 1.55, 1.85], dtype=np.float64)
        a1_grid = np.array([0.88, 0.98, 1.00, 1.03, 1.08], dtype=np.float64)

    if sea_code == 2:
        b0_grid = np.array([0.04, 0.16, 0.38], dtype=np.float64)
        b1_grid = np.array([0.0], dtype=np.float64)
    elif sea_code == 3:
        b0_grid = np.array([0.08, 0.28], dtype=np.float64)
        b1_grid = np.array([-0.04, 0.0, 0.08], dtype=np.float64)
    else:
        b0_grid = np.array([0.0], dtype=np.float64)
        b1_grid = np.array([0.0], dtype=np.float64)

    best_mse = 1e30
    ba0 = 0.35 if variant == 0 else 1.30
    ba1 = 0.05 if variant == 0 else 1.00
    bb0 = 0.10 if sea_code >= 2 else 0.0
    bb1 = 0.0
    found = False

    # Stage 1: Coarse grid
    for i0 in range(len(a0_grid)):
        a0 = a0_grid[i0]
        for i1 in range(len(a1_grid)):
            a1 = a1_grid[i1]
            if not _ces_pair_stable(a0, a1, variant):
                continue
            for j0 in range(len(b0_grid)):
                b0 = b0_grid[j0]
                for j1 in range(len(b1_grid)):
                    b1 = b1_grid[j1]
                    _, _, _, _, _, _, _, mse, ok = _ces_core_nb(
                        y, m, sea_code, variant, a0, a1, b0, b1, 0, use_scale
                    )
                    if ok and mse < best_mse:
                        best_mse = mse
                        ba0, ba1, bb0, bb1 = a0, a1, b0, b1
                        found = True

    if not found:
        return (
            np.zeros(max(H, 1)),
            np.zeros((1, max(H, 1))),
            np.zeros((1, max(H, 1))),
            np.ones(1),
            0,
            1.0,
            0,
            1e30,
            False,
        )

    # Stage 2: Coordinate pattern search refinement
    steps = np.array([0.12, 0.04, 0.015], dtype=np.float64)
    for si in range(len(steps)):
        st = steps[si]
        for _ in range(2):
            improved = False
            for d_sign in (-1.0, 1.0):
                cand = ba0 + d_sign * st
                _, _, _, _, _, _, _, mse, ok = _ces_core_nb(
                    y, m, sea_code, variant, cand, ba1, bb0, bb1, 0, use_scale
                )
                if ok and mse < best_mse:
                    best_mse = mse
                    ba0 = cand
                    improved = True
            for d_sign in (-1.0, 1.0):
                cand = ba1 + d_sign * st
                _, _, _, _, _, _, _, mse, ok = _ces_core_nb(
                    y, m, sea_code, variant, ba0, cand, bb0, bb1, 0, use_scale
                )
                if ok and mse < best_mse:
                    best_mse = mse
                    ba1 = cand
                    improved = True
            if sea_code >= 2:
                for d_sign in (-1.0, 1.0):
                    cand = bb0 + d_sign * st
                    if 0.0 <= cand <= 0.90:
                        _, _, _, _, _, _, _, mse, ok = _ces_core_nb(
                            y, m, sea_code, variant, ba0, ba1, cand, bb1, 0, use_scale
                        )
                        if ok and mse < best_mse:
                            best_mse = mse
                            bb0 = cand
                            improved = True
            if sea_code == 3:
                for d_sign in (-1.0, 1.0):
                    cand = bb1 + d_sign * st
                    _, _, _, _, _, _, _, mse, ok = _ces_core_nb(
                        y, m, sea_code, variant, ba0, ba1, bb0, cand, 0, use_scale
                    )
                    if ok and mse < best_mse:
                        best_mse = mse
                        bb1 = cand
                        improved = True
            if not improved:
                break

    return _ces_core_nb(y, m, sea_code, variant, ba0, ba1, bb0, bb1, H, use_scale)


def _ces_aicc(mse: float, n_eff: int, k_params: int) -> float:
    if not np.isfinite(mse) or mse >= 1e25 or n_eff <= k_params + 2:
        return 1e30
    sig2 = max(mse, 1e-12)
    return float(n_eff * math.log(sig2) + 2.0 * k_params + (2.0 * k_params * (k_params + 1.0)) / max(n_eff - k_params - 1.0, 1.0))


def _fit_auto_ces_rolling(
    y: np.ndarray,
    H: int,
    m: int,
    model: str = "Z",
    use_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, int, str, bool]:
    """Select and run CES (N/S/P/F/Z) returning point forecast + aligned rolling-origin matrix."""
    n = len(y)
    code_map = {"N": 0, "S": 1, "P": 2, "F": 3}
    mode_u = str(model).strip().upper()
    if mode_u not in ("Z", "N", "S", "P", "F"):
        raise ValueError(f"model must be one of 'Z', 'N', 'S', 'P', 'F', got {model!r}.")

    candidates: list[tuple[str, int, int]] = []
    if mode_u == "Z":
        candidates.append(("N", 0, 0))
        candidates.append(("N", 0, 1))
        if m > 1 and n >= (3 * m if m >= 24 else 2 * m) + H + 4:
            candidates.append(("S", 1, 0))
            candidates.append(("P", 2, 0))
            candidates.append(("P", 2, 1))
        if m > 1 and n >= (4 * m if m >= 24 else 3 * m) + H + 8:
            candidates.append(("F", 3, 0))
    else:
        sc = code_map[mode_u]
        if sc > 0 and (m <= 1 or n < 2 * m + 4):
            sc = 0
            mode_u = "N"
        candidates.append((mode_u, sc, 0))
        if sc in (0, 2):
            candidates.append((mode_u, sc, 1))

    best_ic = 1e30
    best_pack = None
    best_name = "N"

    for cname, sc, var in candidates:
        f_out, z_mat, f_mat, sc_hist, n_rec, sc_last, t_warm, mse, ok = _fit_ces_spec_nb(
            y, m, sc, var, H, use_scale
        )
        if not ok:
            continue
        n_eff = max(1, n - t_warm)
        if sc == 0:
            k_p = 4
        elif sc == 1:
            k_p = 2 + min(m, 12)
        elif sc == 2:
            k_p = 5 + min(m - 1, 12)
        else:
            k_p = 6 + min(2 * (m - 1), 18)
        ic = _ces_aicc(mse, n_eff, k_p)
        if ic < best_ic:
            best_ic = ic
            best_pack = (f_out[:H].copy(), z_mat[:n_rec, :H].copy(), f_mat[:n_rec, :H].copy(), sc_hist[:n_rec].copy(), n_rec, sc_last, t_warm)
            best_name = cname

    if best_pack is None:
        return (
            np.full(H, float(y[-1]) if n > 0 else 0.0, dtype=np.float64),
            np.zeros((0, H), dtype=np.float64),
            np.zeros((0, H), dtype=np.float64),
            np.ones(0, dtype=np.float64),
            0,
            1.0,
            0,
            "N",
            False,
        )
    f_out, z_mat, f_mat, sc_hist, n_rec, sc_last, t_warm = best_pack
    return f_out, z_mat, f_mat, sc_hist, n_rec, sc_last, t_warm, best_name, True


class ConformalAutoCES(_ConformalAutoBase):
    """Conformal Automatic Complex Exponential Smoothing (Svetunkov & Kourentzes 2018).

    Pure-NumPy / optional Numba implementation of Complex Exponential Smoothing
    supporting non-seasonal (``"N"``), simple seasonal (``"S"``), partial
    seasonal (``"P"``), full complex seasonal (``"F"``), and automatic AICc
    selection (``"Z"``), paired with strictly causal rolling-origin asymmetric
    conformal prediction intervals and isotonic non-crossing rearrangement.

    Parameters
    ----------
    season_length : int, default 1
        Seasonal period ``m`` (alias ``seasonal_period`` also accepted).
    model : {"Z", "N", "S", "P", "F"}, default "Z"
        CES seasonal structure: ``"Z"`` selects automatically by AICc.
    alpha : float, default 0.1
        Default miscoverage rate (``0.1`` gives 90% intervals).
    max_history : int, default 730
        Maximum trailing observations used for fitting and conformal calibration.
    nonnegative : bool, default False
        If True, enforce non-negative forecasts and interval bounds.
    seasonal_period : int, optional
        Alias for ``season_length`` for compatibility with ETS classes.
    """

    def __init__(
        self,
        season_length: int = 1,
        model: str = "Z",
        alpha: float = 0.1,
        max_history: int = 730,
        nonnegative: bool = False,
        seasonal_period: int | None = None,
        conformal_rule: str = "split_exact_capped",
    ):
        super().__init__(alpha=alpha, max_history=max_history, nonnegative=nonnegative)
        self.season_length = season_length
        self.model = model
        self.seasonal_period = seasonal_period
        self.conformal_rule = str(conformal_rule)
        self.selected_model_: str = "N"
        self._stream: Any = None

    def _effective_m(self) -> int:
        m = self.season_length if self.seasonal_period is None else self.seasonal_period
        return max(1, int(m))

    def _ensure_stream(self) -> Any:
        if self._stream is None:
            from conformalforecasting._streaming_engines import build_ces_streaming_engine

            self._stream = build_ces_streaming_engine(
                np.asarray(self._history, dtype=np.float64),
                self._effective_m(),
                model=self.model,
                q_rule=self.conformal_rule,
            )
        return self._stream

    def fit(self, y: np.ndarray, X: np.ndarray | None = None) -> "ConformalAutoCES":
        super().fit(y, X=X)
        self._stream = None
        y_arr = np.asarray(self._history, dtype=np.float64)
        y_w = y_arr[-self.max_history :] if len(y_arr) > self.max_history else y_arr
        if len(y_w) >= 12:
            _, _, _, _, _, _, _, sel, _ = _fit_auto_ces_rolling(y_w, 1, self._effective_m(), model=self.model)
            self.selected_model_ = sel
        else:
            self.selected_model_ = "N"
        return self

    def _forecast(self, prefix: np.ndarray, alphas: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._ensure_stream().forecast_batch(prefix, alphas, nonnegative=self.nonnegative)

    def _learn(self, values: np.ndarray) -> None:
        super()._learn(values)
        if self._stream is not None:
            self._stream.learn_batch(values)

    def update(self, values: np.ndarray | float) -> "ConformalAutoCES":
        self._check()
        vals = _series(values, "values")
        self._history.extend(vals.tolist())
        if self._stream is not None:
            self._stream.learn_batch(vals)
        return self

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not np.all(np.isfinite(y)):
            return np.full(h, np.nan, dtype=np.float64), np.full((h, len(qs)), np.nan, dtype=np.float64)
        y_w = y[-self.max_history :] if len(y) > self.max_history else y
        n = len(y_w)
        m = self._effective_m()
        pos = bool(self.nonnegative) or (float(np.min(y_w)) >= 0.0 and self.nonnegative)
        if _is_flat_plateau(y_w, m):
            return _flat_plateau_conformal(y_w, h, qs, float(np.min(y_w)) >= 0.0)
        if n < max(14, h + 6):
            return _damped_holt_short_conformal(y_w, h, qs, float(np.min(y_w)) >= 0.0)

        f_out, z_mat, _, _, n_rec, sc_last, _, sel, ok = _fit_auto_ces_rolling(
            y_w, h, m, model=self.model, use_scale=True
        )
        self.selected_model_ = sel
        if not ok or n_rec < 4:
            return _damped_holt_short_conformal(y_w, h, qs, float(np.min(y_w)) >= 0.0)

        Q = np.empty((h, len(qs)), dtype=np.float64)
        for k in range(h):
            col = z_mat[:, k]
            if n_rec < 16 and h > 1:
                # Pool horizon-scaled normalized residuals when origins are scarce
                pooled = []
                for j in range(h):
                    fac = math.sqrt(float(k + 1) / float(j + 1))
                    pooled.append(z_mat[:, j] * fac)
                col = np.concatenate(pooled)
            q_z = _asymmetric_conformal_quantiles(col, qs)
            Q[k, :] = f_out[k] + sc_last * q_z

        if pos:
            f_out = np.maximum(f_out, 0.0)
            Q = np.maximum(Q, 0.0)
        return f_out, np.sort(Q, axis=1)


# ----------------------------------------------------------- Part 2: Fast Member Rolling-Origin Engines


@_njit(cache=True, error_model="numpy")
def _ses_rolling_nb(y: np.ndarray, H: int):
    """Fast multi-step block-L1 Simple Exponential Smoothing returning (f_out, f_mat_full, valid_start)."""
    n = len(y)
    alphas = np.array([0.03, 0.07, 0.12, 0.18, 0.25], dtype=np.float64)
    k0 = min(n, 6)
    l0 = 0.0
    for i in range(k0):
        l0 += y[i]
    l0 /= max(k0, 1)

    t_warm = max(4, n // 6)
    if t_warm >= n - 1:
        t_warm = 1
    k_ev = min(max(4, H // 2), max(1, n // 4))
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    for i in range(n):
        cs[i + 1] = cs[i] + y[i]

    best_a = 0.12
    best_loss = 1e30
    for ai in range(len(alphas)):
        a = alphas[ai]
        l = l0
        loss = 0.0
        cnt = 0
        for t in range(n):
            if t >= t_warm and t + k_ev <= n:
                y_blk = cs[t + k_ev] - cs[t]
                d = y_blk - l * float(k_ev)
                loss += d if d >= 0.0 else -d
                cnt += 1
            l = a * y[t] + (1.0 - a) * l
        avg = (loss / float(cnt)) if cnt > 0 else 1e30
        if avg < best_loss:
            best_loss = avg
            best_a = a

    yhat = np.empty(n, dtype=np.float64)
    l = l0
    for t in range(n):
        yhat[t] = l
        l = best_a * y[t] + (1.0 - best_a) * l

    f_mat = np.empty((n, H), dtype=np.float64)
    for t in range(n):
        v = yhat[t]
        for k in range(H):
            f_mat[t, k] = v
    f_out = np.full(H, l, dtype=np.float64)
    return f_out, f_mat, max(4, min(t_warm, max(1, n - 1)))


@_njit(cache=True, error_model="numpy")
def _block_l1_score_nb(y: np.ndarray, yhat: np.ndarray, k_ev: int, t_warm: int) -> float:
    """Causal multi-step cumulative-block L1 loss for unbiased rate hyperparameter selection."""
    n = len(y)
    if n - t_warm < k_ev + 1:
        loss = 0.0
        cnt = 0
        for t in range(t_warm, n):
            d = y[t] - yhat[t]
            loss += d if d >= 0.0 else -d
            cnt += 1
        return (loss / float(cnt)) if cnt > 0 else 1e30
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    for i in range(n):
        cs[i + 1] = cs[i] + y[i]
    loss = 0.0
    cnt = 0
    for t in range(t_warm, n - k_ev + 1):
        y_blk = cs[t + k_ev] - cs[t]
        d = y_blk - yhat[t] * float(k_ev)
        loss += d if d >= 0.0 else -d
        cnt += 1
    return (loss / float(cnt)) if cnt > 0 else 1e30


@_njit(cache=True, error_model="numpy")
def _apply_croston_censor_nb(y: np.ndarray, yhat: np.ndarray, alpha_p: float) -> tuple[np.ndarray, float]:
    """Strictly causal right-censored trailing-zero decay for Croston-SBA."""
    n = len(y)
    out = np.empty(n, dtype=np.float64)
    decay = 1.0 - 0.5 * alpha_p
    el = 0
    for t in range(n):
        f_t = yhat[t]
        if el > 1:
            f_t = f_t * (decay ** float(el - 1))
        out[t] = f_t if f_t > 0.0 else 0.0
        if y[t] > 0.0:
            el = 0
        else:
            el += 1
    end_decay = (decay ** float(el)) if el > 0 else 1.0
    return out, end_decay


@_njit(cache=True, error_model="numpy")
def _renewal_rolling_nb(y_pos: np.ndarray, z_arr: np.ndarray, H: int, orig_start: int, t_end: int) -> np.ndarray:
    """Fill Discrete NB Renewal rolling-origin forecasts in a single JIT loop."""
    n = len(y_pos)
    out = np.zeros((n, H), dtype=np.float64)
    for t in range(orig_start, t_end + 1):
        p_t = _exact_nb_renewal_probs_nb(y_pos[:t], H, 0.88, 0.985)
        zt = z_arr[t - 1] if t > 0 else z_arr[0]
        for k in range(H):
            v = p_t[k] * zt
            out[t, k] = v if v > 0.0 else 0.0
    return out


def _intermittent_members_rolling(y: np.ndarray, H: int, max_origins: int) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    """Compute aligned causal rolling-origin forecasts for the 6 VN1 intermittent members.

    Members: SES, ADIDA, IMAPA, TSB, CrostonSBA, Renewal.
    Returns ``(names, f_out_mat (K, H), f_cal_mat (K, n, H), valid_start)``.
    """
    n = len(y)
    y_pos = np.maximum(np.asarray(y, dtype=np.float64), 0.0)
    names = ["SES", "ADIDA", "IMAPA", "TSB", "CrostonSBA", "Renewal"]
    K = len(names)
    f_out_all = np.zeros((K, H), dtype=np.float64)
    f_cal_all = np.zeros((K, n, H), dtype=np.float64)

    nz_cnt = int(np.sum(y_pos > 0.0))
    if nz_cnt == 0:
        return names, f_out_all, f_cal_all, min(max(4, n // 4), max(0, n - H))

    adi = max(1.0, float(n) / float(nz_cnt))
    t_warm = max(4, n // 6)
    if t_warm >= n - 1:
        t_warm = 1
    k_ev = min(max(4, int(round(adi * 2.0))), max(1, n // 4), 12)

    # 1. SES (block-L1 optimized)
    f_ses, m_ses, v_ses = _ses_rolling_nb(y_pos, H)
    f_out_all[0] = np.maximum(f_ses, 0.0)
    f_cal_all[0] = np.maximum(m_ses, 0.0)

    # 2. ADIDA (optimal k = round(ADI), block-L1 optimized)
    k_adida = max(1, min(int(round(adi)), max(1, n // 4)))
    best_l1, best_yh, best_f = 1e30, np.zeros(n), 0.0
    for a in (0.05, 0.10, 0.18, 0.25):
        yh, fl, _ = _adida_core_nb(y_pos, k_adida, a)
        sc = _block_l1_score_nb(y_pos, yh, k_ev, t_warm)
        if sc < best_l1:
            best_l1, best_yh, best_f = sc, yh, fl
    f_out_all[1] = max(0.0, float(best_f))
    f_cal_all[1] = np.maximum(best_yh[:, None], 0.0)

    # 3. IMAPA (average across multiple temporal aggregation levels 1..k_max, block-L1)
    k_max = max(2, min(int(round(adi * 1.5)), max(2, n // 4), 12))
    agg_levels = sorted({1, max(2, k_max // 3), max(2, (2 * k_max) // 3), k_max})
    imapa_yh = np.zeros(n, dtype=np.float64)
    imapa_f = 0.0
    n_lv = 0
    for kk in agg_levels:
        if n // kk < 3:
            continue
        b_l1, b_yh, b_f = 1e30, None, 0.0
        for a in (0.06, 0.12, 0.22):
            yh, fl, _ = _adida_core_nb(y_pos, kk, a)
            sc = _block_l1_score_nb(y_pos, yh, k_ev, t_warm)
            if sc < b_l1:
                b_l1, b_yh, b_f = sc, yh, fl
        if b_yh is not None:
            imapa_yh += np.maximum(b_yh, 0.0)
            imapa_f += max(0.0, float(b_f))
            n_lv += 1
    if n_lv > 0:
        imapa_yh /= float(n_lv)
        imapa_f /= float(n_lv)
    else:
        imapa_yh = f_cal_all[0, :, 0]
        imapa_f = float(f_out_all[0, 0])
    f_out_all[2] = imapa_f
    f_cal_all[2] = imapa_yh[:, None]

    # 4. TSB (block-L1 optimized alpha_d, alpha_p)
    best_tsb_l1, best_tsb_yh, best_tsb_f = 1e30, np.zeros(n), 0.0
    for ad in (0.05, 0.12, 0.22):
        for ap in (0.04, 0.10, 0.20):
            yh, _, _, fl, _, _, _ = _tsb_core_nb(y_pos, ad, ap)
            sc = _block_l1_score_nb(y_pos, yh, k_ev, t_warm)
            if sc < best_tsb_l1:
                best_tsb_l1, best_tsb_yh, best_tsb_f = sc, yh, fl
    f_out_all[3] = max(0.0, float(best_tsb_f))
    f_cal_all[3] = np.maximum(best_tsb_yh[:, None], 0.0)

    # 5. Croston-SBA (block-L1 + strictly causal right-censored trailing-zero decay)
    best_sba_l1, best_sba_yh, best_sba_f = 1e30, np.zeros(n), 0.0
    for az in (0.05, 0.12, 0.22):
        for ap in (0.04, 0.10, 0.20):
            sf = 1.0 - 0.5 * ap
            yh_raw, _, _, fl_raw, _, _ = _croston_core_nb(y_pos, az, ap, sf)
            yh_c, end_dec = _apply_croston_censor_nb(y_pos, yh_raw, ap)
            sc = _block_l1_score_nb(y_pos, yh_c, k_ev, t_warm)
            if sc < best_sba_l1:
                best_sba_l1, best_sba_yh, best_sba_f = sc, yh_c, fl_raw * end_dec
    f_out_all[4] = max(0.0, float(best_sba_f))
    f_cal_all[4] = np.maximum(best_sba_yh[:, None], 0.0)

    # 6. Discrete Negative-Binomial Renewal DP (exact causal horizon-specific rates)
    z_arr, z_last = _fit_size_level_nb(y_pos)
    p_end = _exact_nb_renewal_probs_nb(y_pos, H, 0.88, 0.985)
    f_out_all[5] = np.maximum(p_end * z_last, 0.0)

    # Compute Renewal at calibration origins up to n - 1 so all horizons k=0..H-1 have full causal coverage
    valid_start = max(v_ses, min(10, max(3, n // 6)))
    t_end_all = n - 1
    if t_end_all >= valid_start:
        orig_start = max(valid_start, t_end_all - (max_origins + H) + 1)
        f_cal_all[5] = _renewal_rolling_nb(y_pos, z_arr, H, orig_start, t_end_all)
        if orig_start > valid_start:
            valid_start = orig_start

    return names, f_out_all, f_cal_all, valid_start


def _best_classic_ets_rolling(y: np.ndarray, H: int, m: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Best AICc-selected ETS rolling-origin forecast matrix (f_out[H], f_mat_full[n, H], valid_start, ok)."""
    n = len(y)
    strict_pos = _allow_log_transform(y)
    has_sea = m > 1 and n >= (3 * m if m >= 24 else 2 * m) + H + 6
    specs: list[tuple[int, int, float]] = [(0, 0, 1.0), (1, 0, 1.0)]
    if has_sea:
        specs.extend([(0, 1, 1.0), (1, 1, 1.0)])
    if strict_pos:
        specs.append((1, 0, 0.0))
        if has_sea:
            specs.append((1, 1, 0.0))

    best_err = 1e30
    best_res = None
    for tr_m, sea_m, lam in specs:
        yw = _boxcox_fwd_nb(y, lam)
        f_out, _, f_mat, _, n_rec, _, t_st, ok = _fit_fast_ets_ms_nb(yw, m, tr_m, sea_m, H, True)
        if not ok or n_rec < 4:
            continue
        fo = _boxcox_inv_arr(f_out[:H], lam)
        fm = _boxcox_inv_arr(f_mat[:n_rec, :H], lam)
        if not (np.all(np.isfinite(fo)) and np.all(np.isfinite(fm))):
            continue
        # Evaluate causal rolling-origin MAE on original scale
        y_act = np.array([y[t_st + i : t_st + i + H] for i in range(n_rec)], dtype=np.float64)
        err = float(np.mean(np.abs(y_act - fm)))
        if err < best_err:
            best_err = err
            best_res = (fo, fm, t_st, n_rec)

    if best_res is None:
        return np.zeros(H), np.zeros((n, H)), n, False
    fo, fm, t_st, n_rec = best_res
    full = np.zeros((n, H), dtype=np.float64)
    end_idx = min(n, t_st + n_rec)
    cnt = end_idx - t_st
    full[t_st:end_idx] = fm[:cnt]
    return fo, full, t_st, True


def _best_classic_theta_rolling(y: np.ndarray, H: int, m: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Best Dynamic Optimized Theta (DOTM/OTM) rolling-origin forecast matrix."""
    n = len(y)
    strict_pos = _allow_log_transform(y)
    has_sea = m > 1 and n >= (3 * m if m >= 24 else 2 * m) + H + 6
    specs: list[tuple[int, bool, float, float, float]] = [
        (0, True, 1.00, 0.0, 1.0),
        (0, True, 0.90, 0.0, 1.0),
    ]
    if has_sea:
        specs.extend([
            (1, True, 1.00, 0.0, 1.0),
            (1, True, 0.90, 0.0, 1.0),
        ])
        if strict_pos:
            specs.append((2, True, 0.90, 0.0, 1.0))

    best_err = 1e30
    best_res = None
    for sea_m, dyn, phi, hk, lam in specs:
        yw = _boxcox_fwd_nb(y, lam)
        f_out, _, f_mat, _, n_rec, _, _, ok = _fit_fast_theta_ms_nb(yw, m, sea_m, dyn, phi, hk, H, True)
        if not ok or n_rec < 4:
            continue
        t_st = n - H - n_rec
        if t_st < 0:
            continue
        fo = _boxcox_inv_arr(f_out[:H], lam)
        fm = _boxcox_inv_arr(f_mat[:n_rec, :H], lam)
        if not (np.all(np.isfinite(fo)) and np.all(np.isfinite(fm))):
            continue
        y_act = np.array([y[t_st + i : t_st + i + H] for i in range(n_rec)], dtype=np.float64)
        err = float(np.mean(np.abs(y_act - fm)))
        if err < best_err:
            best_err = err
            best_res = (fo, fm, t_st, n_rec)

    if best_res is None:
        return np.zeros(H), np.zeros((n, H)), n, False
    fo, fm, t_st, n_rec = best_res
    full = np.zeros((n, H), dtype=np.float64)
    end_idx = min(n, t_st + n_rec)
    cnt = end_idx - t_st
    full[t_st:end_idx] = fm[:cnt]
    return fo, full, t_st, True


def _best_classic_arima_rolling(y: np.ndarray, H: int, m: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Best AutoARIMA (CSS Airline + Hannan-Rissanen SARIMA) rolling-origin forecast matrix."""
    n = len(y)
    strict_pos = _allow_log_transform(y)
    has_sea = m > 1 and n >= 2 * m + H + 10

    best_err = 1e30
    best_res = None

    css_specs: list[tuple[int, int, bool, bool, float, float]] = [
        (1, 0, True, True, 0.0, 1.0),
        (1, 0, True, False, 4.5, 1.0),
    ]
    if has_sea:
        css_specs.extend([
            (1, 1, False, False, 0.0, 1.0),
            (1, 1, True, False, 0.0, 1.0),
            (0, 1, True, True, 0.0, 1.0),
        ])
        if strict_pos:
            css_specs.append((1, 1, False, False, 0.0, 0.0))

    for d_o, D_o, use_ar, use_dr, hk, lam in css_specs:
        yw = _boxcox_fwd_nb(y, lam)
        f_out, _, f_mat, _, n_rec, _, t_st, ok = _fit_airline_css_nb(yw, m, d_o, D_o, use_ar, use_dr, hk, H, True)
        if not ok or n_rec < 4 or t_st < 0:
            continue
        fo = _boxcox_inv_arr(f_out[:H], lam)
        fm = _boxcox_inv_arr(f_mat[:n_rec, :H], lam)
        if not (np.all(np.isfinite(fo)) and np.all(np.isfinite(fm))):
            continue
        end_i = min(n - H, t_st + n_rec - 1)
        cnt = end_i - t_st + 1
        if cnt < 4:
            continue
        y_act = np.array([y[t_st + i : t_st + i + H] for i in range(cnt)], dtype=np.float64)
        err = float(np.mean(np.abs(y_act - fm[:cnt])))
        if err < best_err:
            best_err = err
            best_res = (fo, fm[:cnt], t_st, cnt)

    # Also evaluate Hannan-Rissanen ARMA(2,1) / seasonal ARMA
    hr_specs: list[tuple[int, int, int, int, int, int, bool]] = [
        (2, 0, 1, 0, 0, 0, True),
        (2, 1, 1, 0, 0, 0, True),
    ]
    if has_sea:
        hr_specs.append((1, 1, 1, 1, 1, 0, False))
    for p, d_o, q, P, D_o, Q_o, inc_c in hr_specs:
        f_out, _, f_mat, _, n_rec, _, t_st, ok = _sarima_hr_ms_nb(
            y, m, p, d_o, q, P, D_o, Q_o, inc_c, 0.1, 4.5, H, True
        )
        if not ok or n_rec < 4 or t_st < 0:
            continue
        fo = f_out[:H]
        fm = f_mat[:n_rec, :H]
        if not (np.all(np.isfinite(fo)) and np.all(np.isfinite(fm))):
            continue
        end_i = min(n - H, t_st + n_rec - 1)
        cnt = end_i - t_st + 1
        if cnt < 4:
            continue
        y_act = np.array([y[t_st + i : t_st + i + H] for i in range(cnt)], dtype=np.float64)
        err = float(np.mean(np.abs(y_act - fm[:cnt])))
        if err < best_err:
            best_err = err
            best_res = (fo.copy(), fm[:cnt].copy(), t_st, cnt)

    if best_res is None:
        return np.zeros(H), np.zeros((n, H)), n, False
    fo, fm, t_st, cnt = best_res
    full = np.zeros((n, H), dtype=np.float64)
    full[t_st : t_st + cnt] = fm
    return fo, full, t_st, True


def _best_classic_mfles_rolling(y: np.ndarray, H: int, m: int, max_origins: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Fast AutoMFLES rolling-origin forecast matrix aligned to dense indices."""
    n = len(y)
    periods = np.array([m if m >= 2 else 1], dtype=np.int64)
    k_h = np.array([min(4, m // 2) if m >= 2 else 0], dtype=np.int64)
    best_err = 1e30
    best_pack = None
    for tr_mode in (0, 1):
        f_out, _, f_mat, _, n_rec, _, orig_idx, ok = _mfles_backtest_ms_nb(
            y, periods, k_h, tr_mode, 1.0, 0.25, H, True
        )
        if not ok or n_rec < 4:
            continue
        fo = f_out[:H]
        fm = f_mat[:n_rec, :H]
        oi = orig_idx[:n_rec]
        if not (np.all(np.isfinite(fo)) and np.all(np.isfinite(fm))):
            continue
        y_act = np.array([y[int(t0) : int(t0) + H] for t0 in oi], dtype=np.float64)
        err = float(np.mean(np.abs(y_act - fm)))
        if err < best_err:
            best_err = err
            best_pack = (fo.copy(), fm.copy(), oi.copy())
    if best_pack is None:
        return np.zeros(H), np.zeros((n, H)), n, False
    fo, fm, oi = best_pack
    full = np.full((n, H), np.nan, dtype=np.float64)
    for i, t0 in enumerate(oi):
        if 0 <= int(t0) < n:
            full[int(t0)] = fm[i]
    # Forward-fill sparse gaps between sampled origins for dense alignment if needed
    valid_start = int(oi[0])
    last_v = fm[0]
    for t in range(valid_start, n):
        if np.isnan(full[t, 0]):
            full[t] = last_v
        else:
            last_v = full[t]
    return fo, full, valid_start, True


def _classic_members_rolling(
    y: np.ndarray,
    H: int,
    m: int,
    fast: bool = False,
    include_mfles: bool = False,
    max_origins: int = 80,
) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    """Compute aligned causal rolling-origin forecasts for Classic M4 SCUM members.

    Members: ETS, ARIMA (or MFLES when ``fast=True``), Theta (DOTM), CES
    (plus MFLES when ``include_mfles=True``).
    """
    n = len(y)
    names: list[str] = []
    f_outs: list[np.ndarray] = []
    f_cals: list[np.ndarray] = []
    v_starts: list[int] = []

    # 1. ETS
    fo, fc, vs, ok = _best_classic_ets_rolling(y, H, m)
    if ok:
        names.append("ETS")
        f_outs.append(fo)
        f_cals.append(fc)
        v_starts.append(vs)

    # 2. ARIMA (full mode) or MFLES (fast mode)
    if not fast:
        fo, fc, vs, ok = _best_classic_arima_rolling(y, H, m)
        if ok:
            names.append("ARIMA")
            f_outs.append(fo)
            f_cals.append(fc)
            v_starts.append(vs)

    # 3. Dynamic Optimized Theta
    fo, fc, vs, ok = _best_classic_theta_rolling(y, H, m)
    if ok:
        names.append("Theta")
        f_outs.append(fo)
        f_cals.append(fc)
        v_starts.append(vs)

    # 4. AutoCES
    fo_c, _, fm_c, _, n_rec_c, _, t_w_c, _, ok_c = _fit_auto_ces_rolling(y, H, m, model="Z", use_scale=True)
    if ok_c and n_rec_c >= 4:
        full_c = np.zeros((n, H), dtype=np.float64)
        end_c = min(n, t_w_c + n_rec_c)
        cnt_c = end_c - t_w_c
        full_c[t_w_c:end_c] = fm_c[:cnt_c]
        names.append("CES")
        f_outs.append(fo_c[:H])
        f_cals.append(full_c)
        v_starts.append(t_w_c)

    # 5. Optional MFLES (always included in fast=True, or when include_mfles=True)
    if fast or include_mfles:
        fo, fc, vs, ok = _best_classic_mfles_rolling(y, H, m, max_origins)
        if ok:
            names.append("MFLES")
            f_outs.append(fo)
            f_cals.append(fc)
            v_starts.append(vs)

    if not names:
        # Ultra-short fallback: SES
        fo, fc, vs = _ses_rolling_nb(y, H)
        return ["SES"], fo[None, :], fc[None, :, :], vs

    # Align valid_start cleanly across members (use max valid_start that still leaves origins)
    t_end = n - H
    v_common = max(v_starts)
    if v_common > t_end - 3:
        # Keep members with earliest coverage so we preserve enough calibration origins
        v_common = min(v_starts)
        keep_idx = [i for i, vs in enumerate(v_starts) if vs <= max(v_common + 6, t_end - 4)]
        if keep_idx:
            names = [names[i] for i in keep_idx]
            f_outs = [f_outs[i] for i in keep_idx]
            f_cals = [f_cals[i] for i in keep_idx]
            v_common = max(v_starts[i] for i in keep_idx)

    return names, np.stack(f_outs, axis=0), np.stack(f_cals, axis=0), v_common


def _causal_intermittency_weight(y: np.ndarray, m: int = 1) -> float:
    """Compute smooth soft-regime intermittency weight w_int in [0, 1] causally.

    Returns 0.0 for continuous / signed series, 1.0 for clearly intermittent /
    lumpy series, and a smooth logistic blend around the Syntetos-Boylan
    boundary (ADI = 1.32, zero_frac ~ 0.20) for erratic / borderline series.
    High-frequency non-negative integer count series with short seasonal history
    (e.g. weekly retail m=52 with < 4 years) also receive a soft blend so
    intermittent/level experts stabilize high-frequency seasonal noise.
    """
    if y.size == 0 or float(np.min(y)) < 0.0:
        return 0.0
    nz = np.flatnonzero(y > 0.0)
    if nz.size == 0:
        return 1.0
    # Active window after first non-zero (ignores pre-launch leading zeros)
    y_act = y[int(nz[0]) :]
    n_act = y_act.size
    if n_act < 6:
        return 0.5 if float(np.mean(y_act <= 0.0)) > 0.0 else 0.0
    zf = float(np.mean(y_act <= 0.0))
    n_nz = int(np.sum(y_act > 0.0))
    adi = float(n_act) / max(float(n_nz), 1.0)
    if zf >= 0.45 or adi >= 2.0:
        return 1.0
    if zf < 0.05 and adi < 1.05:
        # Check for short-history high-frequency integer count demand (e.g. weekly m=52 retail)
        is_int_counts = bool(np.all(np.abs(y_act - np.round(y_act)) < 1e-6))
        if m >= 24 and is_int_counts and n_act < 4 * m:
            return 0.65
        return 0.0
    # Smooth logistic transition centered on Syntetos-Boylan ADI = 1.32
    z_logit = 5.0 * (math.log(max(adi, 1.0)) - math.log(1.32))
    w_adi = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_logit))))
    return float(np.clip(w_adi, 0.15, 0.85))


# ----------------------------------------------------------- Part 3: ConformalSCUM


class ConformalSCUM(_ConformalAutoBase):
    """Conformal Simple Combination of Univariate Models (M4 SCUM + VN1 Champion).

    Combines Petropoulos & Svetunkov (2020) median ensemble forecasting with
    strictly causal **Ensemble-Disagreement Normalized Conformal Calibration**:

    .. math::

        r_{t,h} = \\frac{y_{t+h} - \\hat{y}_{t+h}^{\\text{SCUM}}}
                  {\\max\\big(\\text{IQR}_k(\\hat{y}_{t+h}^{(k)}),\\; \\sigma_{\\text{floor}}(t)\\big)}

    paired with finite-sample asymmetric conformal quantiles, isotonic
    non-crossing rearrangement across all coverage levels, positivity guard for
    non-negative demand, and **Cumulative Lead-Time Conformal Calibration**
    (:meth:`forecast_lead_time`).

    Parameters
    ----------
    mode : {"auto", "classic", "vn1", "intermittent"}, default "auto"
        * ``"classic"``: M4 SCUM median of ETS, ARIMA, Dynamic Optimized Theta,
          and AutoCES (or MFLES when ``fast=True`` / ``include_mfles=True``).
        * ``"vn1"`` / ``"intermittent"``: VN1 supply-chain SCUM median of SES,
          ADIDA, IMAPA, TSB, Croston-SBA, and Discrete NB Renewal with integer
          deadband and trailing-zero obsolescence guard.
        * ``"auto"``: Soft-regime universal SCUM that smoothly pools continuous
          and intermittent members using causal Syntetos-Boylan ``ADI`` and
          ``zero_frac`` without brittle hard switching.
    season_length : int, default 1
        Seasonal period ``m`` (alias ``seasonal_period`` also accepted).
    alpha : float, default 0.1
        Default miscoverage rate (``0.1`` gives 90% prediction intervals).
    max_history : int, default 730
        Maximum trailing history length used for fitting and calibration.
    nonnegative : bool or None, default None
        If ``True``, clamp forecasts and intervals at ``0.0``. When ``None``,
        defaults to ``True`` for ``"vn1"``/``"intermittent"`` (and non-negative
        intermittent series in ``"auto"``), and ``False`` otherwise.
    seasonal_period : int, optional
        Alias for ``season_length``.
    fast : bool, default False
        In ``"classic"`` (or continuous ``"auto"``) mode, replace the full
        Box-Cox CSS+HR SARIMA sweep with fast ``MFLES`` for high-throughput
        panels.
    include_mfles : bool, default False
        If ``True`` (and ``fast=False``), append ``MFLES`` as a 5th classic
        member alongside ETS, ARIMA, Theta, and CES.
    deadband : float or None, default None
        Small-forecast deadband snapping ``0 <= y_hat < deadband`` to ``0.0``
        on unit/count-scale non-negative series. When ``None``, defaults to
        ``0.1`` in ``"vn1"``/``"intermittent"`` (and intermittent ``"auto"``)
        and ``0.0`` in ``"classic"``.
    obsolescence_window : int or None, default None
        Trailing consecutive-zero window triggering zero point forecasts on
        dormant/obsolete SKUs. When ``None``, defaults to ``26`` in
        ``"vn1"``/``"intermittent"`` (and intermittent ``"auto"``) and ``0``
        (off) in ``"classic"``.
    sigma_floor_frac : float, default 1.0
        Causal innovation-scale floor multiplier :math:`c_{\\text{floor}}` in
        :math:`\\sigma_{\\text{floor}}(t) = \\max(c_{\\text{floor}} \\hat{s}_t, 10^{-6})`.
    max_cal_origins : int, default 80
        Maximum trailing rolling calibration origins retained per series.
    """

    def __init__(
        self,
        mode: str = "auto",
        season_length: int = 1,
        alpha: float = 0.1,
        max_history: int = 730,
        nonnegative: bool | None = None,
        seasonal_period: int | None = None,
        fast: bool = False,
        include_mfles: bool = False,
        deadband: float | None = None,
        obsolescence_window: int | None = None,
        sigma_floor_frac: float = 1.0,
        max_cal_origins: int = 80,
    ):
        mode_l = str(mode).strip().lower()
        if mode_l not in ("auto", "classic", "vn1", "intermittent"):
            raise ValueError(f"mode must be 'auto', 'classic', 'vn1', or 'intermittent', got {mode!r}.")
        nn_base = bool(nonnegative) if nonnegative is not None else (mode_l in ("vn1", "intermittent"))
        super().__init__(alpha=alpha, max_history=max_history, nonnegative=nn_base)
        self.mode = mode
        self._mode_norm = mode_l
        self.season_length = season_length
        self.seasonal_period = seasonal_period
        self.nonnegative = nonnegative
        self.fast = fast
        self.include_mfles = include_mfles
        self.deadband = deadband
        self.obsolescence_window = obsolescence_window
        self.sigma_floor_frac = sigma_floor_frac
        self.max_cal_origins = max_cal_origins
        self.regime_weight_: float = 0.0
        self.member_names_: tuple[str, ...] = ()
        self._cal_cache: dict[tuple[int, int, float, float], tuple[Any, ...]] = {}

    def _effective_m(self) -> int:
        m = self.season_length if self.seasonal_period is None else self.seasonal_period
        return max(1, int(m))

    def _effective_nonneg(self, y: np.ndarray, w_int: float) -> bool:
        if self.nonnegative is not None:
            return bool(self.nonnegative)
        if self.mode in ("vn1", "intermittent"):
            return True
        if self.mode == "auto" and w_int > 0.0 and float(np.min(y)) >= 0.0:
            return True
        return False

    def _effective_deadband(self, y: np.ndarray, w_int: float) -> float:
        if self.deadband is not None:
            return max(0.0, float(self.deadband))
        if self.mode in ("vn1", "intermittent") or (self.mode == "auto" and w_int >= 0.5):
            # Only apply unit-count deadband on count/unit-scale non-negative series
            nz = y[y > 0.0]
            if nz.size > 0 and float(np.max(nz)) >= 1.0 and float(np.min(y)) >= 0.0:
                return 0.1
        return 0.0

    def _effective_obsolescence(self, w_int: float) -> int:
        if self.obsolescence_window is not None:
            return max(0, int(self.obsolescence_window))
        if self.mode in ("vn1", "intermittent") or (self.mode == "auto" and w_int >= 0.5):
            return 26
        return 0

    def _build_aligned_ensemble(
        self, y: np.ndarray, H: int
    ) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, int, float]:
        """Build aligned member forecasts + rolling calibration tensor for horizon H.

        Returns
        -------
        names : list[str]
        weights : np.ndarray of shape (K,)
        f_out_members : np.ndarray of shape (K, H)
        f_cal_members : np.ndarray of shape (K, n, H)
        valid_start : int
        w_int : float
        """
        n = len(y)
        m = self._effective_m()

        if self._mode_norm in ("vn1", "intermittent"):
            w_int = 1.0
        elif self._mode_norm == "classic":
            w_int = 0.0
        else:
            w_int = _causal_intermittency_weight(y, m)

        if w_int >= 0.999:
            names, f_out, f_cal, v_start = _intermittent_members_rolling(y, H, self.max_cal_origins)
            weights = np.full(len(names), 1.0 / len(names), dtype=np.float64)
            return names, weights, f_out, f_cal, v_start, w_int

        if w_int <= 0.001:
            names, f_out, f_cal, v_start = _classic_members_rolling(
                y, H, m, fast=self.fast, include_mfles=self.include_mfles, max_origins=self.max_cal_origins
            )
            weights = np.full(len(names), 1.0 / len(names), dtype=np.float64)
            return names, weights, f_out, f_cal, v_start, w_int

        # Soft-regime auto blend: smoothly pool continuous + intermittent members
        c_names, c_out, c_cal, c_vs = _classic_members_rolling(
            y, H, m, fast=self.fast, include_mfles=self.include_mfles, max_origins=self.max_cal_origins
        )
        i_names, i_out, i_cal, i_vs = _intermittent_members_rolling(y, H, self.max_cal_origins)
        names = c_names + i_names
        f_out = np.concatenate([c_out, i_out], axis=0)
        f_cal = np.concatenate([c_cal, i_cal], axis=0)
        w_c = np.full(len(c_names), (1.0 - w_int) / max(len(c_names), 1), dtype=np.float64)
        w_i = np.full(len(i_names), w_int / max(len(i_names), 1), dtype=np.float64)
        weights = np.concatenate([w_c, w_i], axis=0)
        v_start = max(c_vs, i_vs)
        if v_start > n - H - 3:
            v_start = min(c_vs, i_vs)
        return names, weights, f_out, f_cal, v_start, w_int

    def _apply_guards(self, pred: np.ndarray, y_prefix: np.ndarray, nonneg: bool, deadband: float, obs_win: int) -> np.ndarray:
        """Apply positivity, deadband, and trailing-zero obsolescence guard causally."""
        out = np.asarray(pred, dtype=np.float64).copy()
        if nonneg:
            out = np.maximum(out, 0.0)
        if obs_win > 0 and y_prefix.size >= obs_win:
            if float(np.max(y_prefix[-obs_win:])) <= 0.0:
                out[:] = 0.0
                return out
        if deadband > 0.0 and nonneg:
            out = np.where(out < deadband, 0.0, out)
        return out

    def _compute_scum_point_and_calibration(
        self, y_w: np.ndarray, H: int
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        bool,
        float,
        int,
    ]:
        """Compute SCUM point forecast, test member forecasts, and aligned calibration origins."""
        n = len(y_w)
        cache_key = (n, H, float(y_w[0]) if n else 0.0, float(y_w[-1]) if n else 0.0)
        cached = self._cal_cache.get(cache_key)
        if cached is not None and np.array_equal(cached[-1], y_w):
            return cached[:-1]

        names, weights, f_out_m, f_cal_m, v_start, w_int = self._build_aligned_ensemble(y_w, H)
        self.regime_weight_ = float(w_int)
        self.member_names_ = tuple(names)

        nonneg = self._effective_nonneg(y_w, w_int)
        deadband = self._effective_deadband(y_w, w_int)
        obs_win = self._effective_obsolescence(w_int)

        if nonneg:
            f_out_m = np.maximum(f_out_m, 0.0)
            f_cal_m = np.maximum(f_cal_m, 0.0)

        # Test point forecast & disagreement IQR
        pt_raw = _weighted_median_axis0(f_out_m, weights)
        pt = self._apply_guards(pt_raw, y_w, nonneg, deadband, obs_win)
        iqr_test = _iqr_axis0(f_out_m)

        # Select strictly causal rolling calibration origins:
        # Pure intermittent members populate all origins up to n - 1 (horizon-complete);
        # Classic multi-step state-space kernels populate complete H-step origins up to n - H.
        max_orig = max(8, int(self.max_cal_origins))
        t_end_step = (n - 1) if w_int >= 0.999 else (n - H)
        if t_end_step < v_start or t_end_step < 4:
            origins_all = np.empty(0, dtype=np.int64)
        else:
            start_eff = max(v_start, 4, (n - H) - max_orig + 1)
            origins_all = np.arange(start_eff, t_end_step + 1, dtype=np.int64)

        M_all = origins_all.size
        K = f_out_m.shape[0]
        if M_all == 0:
            M_cal = np.empty((K, 0, H), dtype=np.float64)
            P_cal = np.empty((0, H), dtype=np.float64)
            Y_cal = np.empty((0, H), dtype=np.float64)
            scales_cal = np.empty(0, dtype=np.float64)
        else:
            M_cal = f_cal_m[:, origins_all, :]  # (K, M_all, H)
            P_raw = _weighted_median_axis0(M_cal, weights)  # (M_all, H)
            P_cal = np.maximum(P_raw, 0.0) if nonneg else P_raw.copy()
            if deadband > 0.0 and nonneg:
                P_cal = np.where(P_cal < deadband, 0.0, P_cal)
            if obs_win > 0:
                # Vectorized causal trailing-zero count at each origin t
                nz_flags = (y_w > 0.0).astype(np.int64)
                cs_nz = np.concatenate([[0], np.cumsum(nz_flags)])
                for j in range(M_all):
                    t = int(origins_all[j])
                    if t >= obs_win and (cs_nz[t] - cs_nz[t - obs_win]) == 0:
                        P_cal[j, :] = 0.0
            Y_cal = np.full((M_all, H), np.nan, dtype=np.float64)
            for j in range(M_all):
                t = int(origins_all[j])
                h_avail = min(H, n - t)
                if h_avail > 0:
                    Y_cal[j, :h_avail] = y_w[t : t + h_avail]
            scales_cal = np.full(M_all, _causal_prefix_scale(y_w, n), dtype=np.float64)

        res = (pt, f_out_m, iqr_test, M_cal, P_cal, Y_cal, scales_cal, nonneg, deadband, obs_win, w_int)
        if len(self._cal_cache) > 4:
            self._cal_cache.clear()
        self._cal_cache[cache_key] = (*res, y_w.copy())
        return res

    def fit(self, y: np.ndarray, X: np.ndarray | None = None) -> "ConformalSCUM":
        super().fit(y, X=X)
        self._cal_cache = {}
        y_arr = np.asarray(self._history, dtype=np.float64)
        y_w = y_arr[-self.max_history :] if len(y_arr) > self.max_history else y_arr
        if self._mode_norm in ("vn1", "intermittent"):
            self.regime_weight_ = 1.0
        elif self._mode_norm == "classic":
            self.regime_weight_ = 0.0
        else:
            self.regime_weight_ = _causal_intermittency_weight(y_w, self._effective_m())
        return self

    def _learn(self, values: np.ndarray) -> None:
        super()._learn(values)
        self._cal_cache = {}

    def update(self, values: np.ndarray | float) -> "ConformalSCUM":
        super().update(values)
        self._cal_cache = {}
        return self

    def forecast_members(self, h: int) -> tuple[tuple[str, ...], np.ndarray]:
        """Return ``(member_names, member_point_forecasts)`` of shape ``(K, h)``."""
        self._check()
        h_int = int(h)
        if h_int < 1:
            raise ValueError("h must be >= 1.")
        y_arr = np.asarray(self._history, dtype=np.float64)
        y_w = y_arr[-self.max_history :] if len(y_arr) > self.max_history else y_arr
        cache_key = (y_w.size, h_int, float(y_w[0]) if y_w.size else 0.0, float(y_w[-1]) if y_w.size else 0.0)
        cached = self._cal_cache.get(cache_key)
        if cached is not None:
            return self.member_names_, cached[1].copy()
        names, _, f_out_m, _, _, w_int = self._build_aligned_ensemble(y_w, h_int)
        if self._effective_nonneg(y_w, w_int):
            f_out_m = np.maximum(f_out_m, 0.0)
        return tuple(names), f_out_m

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not np.all(np.isfinite(y)):
            return np.full(h, np.nan, dtype=np.float64), np.full((h, len(qs)), np.nan, dtype=np.float64)
        y_w = y[-self.max_history :] if len(y) > self.max_history else y
        n = len(y_w)
        m = self._effective_m()
        pos_data = float(np.min(y_w)) >= 0.0

        # Constant/all-zero fast guard
        if n == 0:
            return np.zeros(h, dtype=np.float64), np.zeros((h, len(qs)), dtype=np.float64)
        if float(np.ptp(y_w)) <= 1e-12:
            v = max(0.0, float(y_w[-1])) if (self.nonnegative or self.mode in ("vn1", "intermittent")) else float(y_w[-1])
            return np.full(h, v, dtype=np.float64), np.full((h, len(qs)), v, dtype=np.float64)

        if self.mode == "classic" and _is_flat_plateau(y_w, m):
            return _flat_plateau_conformal(y_w, h, qs, pos_data)

        if self._mode_norm == "classic" and n < max(10, h + 4):
            # Very short continuous series fallback
            pt_fb, Q_fb = _damped_holt_short_conformal(y_w, h, qs, pos_data)
            return pt_fb, np.sort(Q_fb, axis=1)
        if n < 4:
            v = float(np.mean(y_w))
            if self._mode_norm in ("vn1", "intermittent") or pos_data:
                v = max(0.0, v)
            q_emp = _asymmetric_conformal_quantiles(y_w - v, qs)
            Q_s = v + q_emp[None, :]
            if self._mode_norm in ("vn1", "intermittent") or pos_data:
                Q_s = np.maximum(Q_s, 0.0)
            return np.full(h, v, dtype=np.float64), np.sort(np.repeat(Q_s, h, axis=0), axis=1)

        pt, f_out_m, iqr_test, M_cal, P_cal, Y_cal, scales_cal, nonneg, _, _, w_int = self._compute_scum_point_and_calibration(
            y_w, h
        )
        M = P_cal.shape[0]
        s_train = _causal_prefix_scale(y_w, n)
        sf_frac = max(0.05, float(self.sigma_floor_frac))
        sigma_floor = max(sf_frac * s_train, 1e-6)
        denom_test = np.minimum(np.maximum(iqr_test, sigma_floor), 2.5 * sigma_floor)

        if M < 4:
            # Short series (<4 rolling origins): calibrate from empirical residuals against pt[0]
            res_fb = y_w - pt[0]
            q_d = _asymmetric_conformal_quantiles(res_fb, qs)
            Q = pt[:, None] + q_d[None, :]
            if nonneg:
                pt = np.maximum(pt, 0.0)
                Q = np.maximum(Q, 0.0)
            return pt, np.sort(Q, axis=1)

        # Ensemble-Disagreement Normalized Residuals:
        # r_{t,h} = (y_{t+h} - y_hat^{SCUM}_{t+h}) / max(IQR_k(y_hat^{(k)}_{t+h}), sigma_floor)
        iqr_cal = _iqr_axis0(M_cal)  # (M, h)
        denom_cal = np.minimum(np.maximum(iqr_cal, sigma_floor), 2.5 * sigma_floor)
        r_cal = (Y_cal - P_cal) / denom_cal  # (M, h), NaN where t + k >= n

        # For stationary-rate intermittent demand, pool valid causal normalized residuals
        # across horizons so short/sparse series achieve exact finite-sample coverage without noise.
        Q = np.empty((h, len(qs)), dtype=np.float64)
        if w_int >= 0.5:
            valid_r = r_cal[np.isfinite(r_cal)]
            q_r_pool = _asymmetric_conformal_quantiles(valid_r, qs)
            for k in range(h):
                Q[k, :] = pt[k] + denom_test[k] * q_r_pool
        else:
            for k in range(h):
                col = r_cal[:, k]
                col = col[np.isfinite(col)]
                if col.size < 16 and h > 1:
                    pooled = []
                    for j in range(h):
                        cj = r_cal[:, j]
                        cj = cj[np.isfinite(cj)]
                        if cj.size > 0:
                            pooled.append(cj * math.sqrt(float(k + 1) / float(j + 1)))
                    if pooled:
                        col = np.concatenate(pooled)
                q_r = _asymmetric_conformal_quantiles(col, qs)
                Q[k, :] = pt[k] + denom_test[k] * q_r

        if nonneg:
            pt = np.maximum(pt, 0.0)
            Q = np.maximum(Q, 0.0)
        # Isotonic non-crossing rearrangement across all quantile levels
        Q = np.sort(Q, axis=1)
        return pt, Q

    def forecast_lead_time_quantiles(
        self,
        lead_time: int,
        quantiles: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95),
    ) -> tuple[float, np.ndarray]:
        """Cumulative Lead-Time Conformal Calibration for :math:`D_L = \\sum_{h=1}^L y_{n+h}`.

        Calibrates directly on strictly causal rolling-origin cumulative sum
        residuals normalized by cumulative ensemble disagreement:

        .. math::

            R_{t,L} = \\frac{D_{t,L} - \\hat{D}_{t,L}^{\\text{SCUM}}}
                      {\\max\\big(\\text{IQR}_k(\\hat{D}_{t,L}^{(k)}),\\; \\sigma_{\\text{floor}, L}(t)\\big)}

        Parameters
        ----------
        lead_time : int
            Cumulative lead time ``L >= 1``.
        quantiles : sequence of float
            Quantile levels strictly in ``(0, 1)``.

        Returns
        -------
        tuple[float, np.ndarray]
            ``(point_cum, q_cum)`` where ``point_cum`` is the cumulative SCUM
            point forecast and ``q_cum`` has shape ``(len(quantiles),)``.
        """
        self._check()
        L = int(lead_time)
        if L < 1:
            raise ValueError("lead_time must be >= 1.")
        qs = np.asarray(quantiles, dtype=np.float64).ravel()
        if qs.size == 0 or np.any((qs <= 0.0) | (qs >= 1.0)):
            raise ValueError("quantiles must lie strictly in (0, 1).")

        order = np.argsort(qs)
        qs_sorted = qs[order]

        y_arr = np.asarray(self._history, dtype=np.float64)
        y_w = y_arr[-self.max_history :] if len(y_arr) > self.max_history else y_arr
        n = len(y_w)
        nonneg_default = self._effective_nonneg(y_w, self.regime_weight_)

        if n == 0:
            return 0.0, np.zeros(qs.size, dtype=np.float64)
        if float(np.ptp(y_w)) <= 1e-12:
            v = max(0.0, float(y_w[-1])) if nonneg_default else float(y_w[-1])
            return float(L * v), np.full(qs.size, float(L * v), dtype=np.float64)

        if n < 4:
            pt_s, Q_s = self._forecast_quantiles_impl(y_w, L, qs_sorted)
            d_hat = float(np.sum(pt_s))
            q_sorted = np.sort(np.sum(Q_s, axis=0))
            if nonneg_default:
                d_hat = max(0.0, d_hat)
                q_sorted = np.maximum(q_sorted, 0.0)
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            return d_hat, q_sorted[inv]

        pt, f_out_m, _, M_cal, P_cal, Y_cal, _, nonneg, _, _, _ = self._compute_scum_point_and_calibration(
            y_w, L
        )
        d_hat = float(np.sum(pt))
        d_members_test = np.sum(f_out_m, axis=1)  # (K,)
        iqr_cum_test = float(_iqr_axis0(d_members_test))

        s_train = _causal_prefix_scale(y_w, n)
        sf_frac = max(0.05, float(self.sigma_floor_frac))
        sigma_floor_L = max(sf_frac * math.sqrt(float(L)) * s_train, 1e-6)
        denom_test = min(max(iqr_cum_test, sigma_floor_L), 2.2 * sigma_floor_L)

        # Keep only complete L-step origins where all L targets are strictly inside y_w
        complete_mask = np.all(np.isfinite(Y_cal), axis=1)
        M = int(np.sum(complete_mask))
        if M < 4:
            # Short series (<4 complete L-step origins): scale sub-blocks or 1-step residuals
            if n >= L:
                cs = np.concatenate([[0.0], np.cumsum(y_w)])
                blk = cs[L:] - cs[:-L]
                err_blk = blk - d_hat
                n_eff_blk = max(2.0, float(blk.size) / max(math.sqrt(float(L)), 1.0))
                q_r = _asymmetric_conformal_quantiles(err_blk, qs_sorted, n_eff=n_eff_blk)
                q_sorted = d_hat + q_r
            else:
                res_1 = y_w - (d_hat / float(L))
                q_1 = _asymmetric_conformal_quantiles(res_1, qs_sorted)
                q_sorted = d_hat + math.sqrt(float(L)) * q_1
        else:
            d_act_cal = np.sum(Y_cal[complete_mask], axis=1)  # (M,)
            d_pred_cal = np.sum(P_cal[complete_mask], axis=1)  # (M,)
            d_mem_cal = np.sum(M_cal[:, complete_mask, :], axis=2)  # (K, M)
            iqr_cum_cal = _iqr_axis0(d_mem_cal)  # (M,)
            denom_cal = np.minimum(np.maximum(iqr_cum_cal, sigma_floor_L), 2.2 * sigma_floor_L)
            r_cum = (d_act_cal - d_pred_cal) / denom_cal
            # Finite-sample conformal quantiles on cumulative residuals
            q_r = _asymmetric_conformal_quantiles(r_cum, qs_sorted)
            q_sorted = d_hat + denom_test * q_r

        if nonneg:
            d_hat = max(0.0, d_hat)
            q_sorted = np.maximum(q_sorted, 0.0)
        q_sorted = np.sort(q_sorted)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return d_hat, q_sorted[inv]

    def forecast_lead_time(
        self,
        L: int,
        level: Sequence[float] | float | None = None,
        alpha: float | Sequence[float] | None = None,
    ) -> ForecastResult:
        """Forecast cumulative lead-time demand :math:`D_L = \\sum_{h=1}^L y_{n+h}`.

        Returns a :class:`ForecastResult` with ``predictions`` of shape ``(1,)``
        and ``intervals`` of shape ``(1, 2)`` (single level) or ``(1, 2, A)``
        (multiple levels), calibrated directly on causal rolling-origin
        cumulative sum residuals normalized by cumulative ensemble disagreement.
        """
        self._check()
        if level is not None:
            lv = [float(x) for x in (level if np.ndim(level) > 0 else [level])]
            if any(not (0.0 < x < 100.0) for x in lv):
                raise ValueError("level values must be strictly between 0 and 100.")
            alpha_arg: float | Sequence[float] = [1.0 - x / 100.0 for x in lv]
            if np.ndim(level) == 0:
                alpha_arg = alpha_arg[0]
        else:
            alpha_arg = self.alpha if alpha is None else alpha

        al, single = _levels(alpha_arg, self.alpha)
        qs, pairs, _ = self._alphas_to_quantiles(al)
        d_hat, q_cum = self.forecast_lead_time_quantiles(lead_time=L, quantiles=qs)
        pt = np.array([d_hat], dtype=np.float64)
        iv = np.empty((1, 2, len(al)), dtype=np.float64)
        for j, (li, hi) in enumerate(pairs):
            iv[0, 0, j] = min(float(q_cum[li]), d_hat)
            iv[0, 1, j] = max(float(q_cum[hi]), d_hat)
        if single:
            return ForecastResult(predictions=pt, intervals=iv[:, :, 0], alphas=al)
        return ForecastResult(predictions=pt, intervals=iv, alphas=al)

    # Aliases matching intermittent.py cumulative lead-time API
    def forecast_cumulative(
        self,
        lead_time: int,
        alpha: float | Sequence[float] | None = None,
        level: Sequence[float] | float | None = None,
    ) -> ForecastResult:
        """Alias for :meth:`forecast_lead_time` matching intermittent forecasters."""
        return self.forecast_lead_time(L=lead_time, level=level, alpha=alpha)

    def forecast_cumulative_quantiles(
        self,
        lead_time: int,
        quantiles: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95),
    ) -> tuple[float, np.ndarray]:
        """Alias for :meth:`forecast_lead_time_quantiles` matching intermittent forecasters."""
        return self.forecast_lead_time_quantiles(lead_time=lead_time, quantiles=quantiles)

    def forecast_lead_times(
        self,
        lead_times: Sequence[int],
        quantiles: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95),
    ) -> dict[int, tuple[float, np.ndarray]]:
        """Forecast cumulative lead-time quantiles across multiple lead times."""
        self._check()
        return {int(L): self.forecast_lead_time_quantiles(int(L), quantiles=quantiles) for L in lead_times}
