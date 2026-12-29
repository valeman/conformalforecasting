"""Conformal Exponential Smoothing replacers for the complete Hyndman ES family.

Pure NumPy with optional Numba JIT acceleration (zero ``statsmodels``,
``statsforecast``, ``scipy``, or ``R`` dependencies). Every forecaster follows
the :class:`~pyconformal.univariate._Univariate` streaming interface
(``fit(y)``, ``predict()``, ``predict_interval(alpha)``, ``update(values)``,
``run(y, alpha, batch_size)``) plus non-mutating multi-step
``forecast(h, alpha=..., level=...)``.

Classes
-------
* :class:`ConformalAutoETS` — Automatic Conformal ETS combining additive,
  multiplicative, damped-trend, Box-Cox (log / sqrt), STL+ETS, phase-volatility
  seasonal, multi-lag AR-residual ETS, Theta, TBATS, and TSB experts via online
  pinball Hedge with dual-scale forgetting and zero-loss dominance gating.
* :class:`ConformalSES` — Conformal Simple Exponential Smoothing (ETS(A/M,N,N)).
* :class:`ConformalHolt` — Conformal Holt linear trend (ETS(A/M,A,N)).
* :class:`ConformalDampedHolt` — Conformal damped-trend Holt (ETS(A/M,Ad,N)).
* :class:`ConformalHoltWinters` — Conformal additive Holt-Winters (ETS(A,Ad,A)).
* :class:`ConformalMultHoltWinters` — Conformal multiplicative Holt-Winters
  (ETS(M,Ad,M)).
* :class:`ConformalSTLF` — Conformal STL decomposition + damped ETS
  (replaces ``stlf(method="ets")``).
* :class:`ConformalTheta` — Conformal Dynamic Theta (Hyndman & Billah 2003).
* :class:`ConformalTBATS` — Conformal Fourier-harmonic multiple-seasonality
  TBATS (De Livera, Hyndman & Snyder 2011).
* :class:`ConformalTSB` — Conformal Teunter-Syntetos-Babai intermittent demand
  exponential smoothing (Teunter, Syntetos & Babai 2011).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from conformalforecasting._base import _levels, _series, _Univariate

__all__ = [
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
    "ForecastResult",
]

try:
    import numba as _nb

    def _njit(**kw: Any):
        return _nb.njit(**kw)
except Exception:
    def _njit(**kw: Any):
        def _dec(fn):
            return fn
        return _dec


@dataclass
class ForecastResult:
    """Multi-step forecast output returned by ``forecast(h, ...)``.

    Attributes
    ----------
    predictions : np.ndarray
        Point forecasts of shape ``(h,)``.
    intervals : np.ndarray
        Prediction intervals of shape ``(h, 2)`` for a single miscoverage level
        or ``(h, 2, A)`` for multiple levels.
    alphas : tuple[float, ...]
        Miscoverage levels corresponding to the columns of ``intervals``.
    """

    predictions: np.ndarray
    intervals: np.ndarray
    alphas: tuple[float, ...]

    @property
    def mean(self) -> np.ndarray:
        """Alias for ``predictions`` (Hyndman / statsforecast convention)."""
        return self.predictions

    @property
    def lower(self) -> np.ndarray:
        """Lower bounds of shape ``(h,)`` or ``(h, A)``."""
        return self.intervals[:, 0]

    @property
    def upper(self) -> np.ndarray:
        """Upper bounds of shape ``(h,)`` or ``(h, A)``."""
        return self.intervals[:, 1]


# ----------------------------------------------------------- Numba / NumPy kernels


@_njit(cache=True, error_model="numpy")
def _ets_filter_nb(y, m, err_t, tr_t, sea_t, alpha, beta, gamma, phi, huber_k, ar_phi, n_pre=-1):
    n = len(y)
    n_init = n if (n_pre <= 0 or n_pre > n) else n_pre
    yhat = np.empty(n, dtype=np.float64)
    err_raw = np.empty(n, dtype=np.float64)
    err_rel = np.empty(n, dtype=np.float64)
    s_buf = np.zeros(max(m, 1), dtype=np.float64)

    k0 = min(n_init, max(m, 4))
    l = 0.0
    for i in range(k0):
        l += y[i]
    l /= max(k0, 1)

    if tr_t == 0:
        b = 0.0
    elif tr_t == 1 or tr_t == 2:
        if m > 1 and n_init >= 2 * m:
            s1 = 0.0
            s2 = 0.0
            for j in range(m):
                s1 += y[j]
                s2 += y[m + j]
            b = (s2 - s1) / (m * m)
        else:
            b = (y[min(n_init - 1, k0 - 1)] - y[0]) / max(k0 - 1, 1)
    else:
        y0_pos = y[0] if abs(y[0]) > 1e-8 else 1e-8
        rat = y[min(n_init - 1, k0 - 1)] / y0_pos
        if rat <= 0.05 or rat >= 20.0 or not np.isfinite(rat):
            b = 1.0
        else:
            b = min(1.35, max(0.75, rat ** (1.0 / max(k0 - 1, 1))))

    if sea_t == 1 and m > 1:
        k_cyc = 2 if n_init >= 2 * m else 1
        for j in range(m):
            acc = 0.0
            cnt = 0
            for c in range(k_cyc):
                idx_c = c * m + j
                if idx_c < n_init:
                    acc += y[idx_c]
                    cnt += 1
            s_buf[j] = (acc / cnt - l) if cnt > 0 else 0.0
        sm = 0.0
        for j in range(m):
            sm += s_buf[j]
        sm /= m
        for j in range(m):
            s_buf[j] -= sm
    elif sea_t == 2 and m > 1:
        l_safe = l if abs(l) > 1e-8 else 1.0
        for j in range(m):
            val = (y[j] / l_safe) if j < n_init else 1.0
            if val < 0.1 or val > 10.0 or not np.isfinite(val):
                val = 1.0
            s_buf[j] = val
        sm = 0.0
        for j in range(m):
            sm += s_buf[j]
        sm = sm / m if sm > 1e-8 else 1.0
        for j in range(m):
            s_buf[j] /= sm
    else:
        for j in range(len(s_buf)):
            s_buf[j] = 1.0 if sea_t == 2 else 0.0

    d0 = 0.0
    for i in range(1, min(n_init, 30)):
        d0 += abs(y[i] - y[i - 1])
    sc_e = max(d0 / max(min(n_init, 30) - 1, 1), 1e-9)

    loss_val = 0.0
    e_prev = 0.0
    for t in range(n):
        idx = t % m if m > 1 else 0
        s_t = s_buf[idx]
        if tr_t == 0:
            lt = l
        elif tr_t == 1:
            lt = l + b
        elif tr_t == 2:
            lt = l + phi * b
        elif tr_t == 3:
            lt = l * b
        else:
            lt = l * (b ** phi)

        mu_base = lt if sea_t == 0 else (lt + s_t if sea_t == 1 else lt * s_t)
        mu = mu_base + ar_phi * e_prev
        if not np.isfinite(mu) or abs(mu) > 1e14:
            if t < n_init:
                return yhat, err_raw, err_rel, 1e30, False
            mu = l if np.isfinite(l) else y[n_init - 1]
            mu_base = mu

        yhat[t] = mu
        yt = y[t]
        if not np.isfinite(yt):
            err_raw[t] = 0.0
            err_rel[t] = 0.0
            e_prev = 0.0
            continue
        e = yt - mu
        e_base = yt - mu_base
        err_raw[t] = e
        mu_denom = abs(mu) if abs(mu) > 1e-6 else 1e-6
        er = min(10.0, max(-10.0, e / mu_denom))
        err_rel[t] = er

        if t >= (m if (sea_t > 0 and n_init > 2 * m) else 2):
            ev = e if err_t == 0 else er
            if huber_k > 0.0 and err_t == 0:
                delta = 2.5 * sc_e
                aev = abs(ev)
                loss_val += (0.5 * ev * ev) if aev <= delta else (delta * (aev - 0.5 * delta))
            else:
                loss_val += ev * ev

        e_st = e_base
        if huber_k > 0.0:
            cap_e = huber_k * sc_e
            if e_st > cap_e:
                e_st = cap_e
            elif e_st < -cap_e:
                e_st = -cap_e

        ae = min(abs(e_base), 4.0 * sc_e)
        sc_e = max(0.15 * ae + 0.85 * sc_e, 1e-9)
        e_prev = e_st

        l_prev = l
        if sea_t == 0:
            l = lt + alpha * e_st
        elif sea_t == 1:
            l = lt + alpha * e_st
            s_buf[idx] = s_t + gamma * e_st
        else:
            s_den = s_t if abs(s_t) > 1e-4 else (1e-4 if s_t >= 0.0 else -1e-4)
            l = lt + alpha * (e_st / s_den)
            lt_den = lt if abs(lt) > 1e-4 else (1e-4 if lt >= 0.0 else -1e-4)
            s_buf[idx] = min(20.0, max(0.05, s_t + gamma * (e_st / lt_den)))
            if m > 1 and idx == m - 1:
                sm = 0.0
                for j in range(m):
                    sm += s_buf[j]
                sm /= m
                if 0.1 < sm < 10.0:
                    for j in range(m):
                        s_buf[j] /= sm
                    l *= sm

        if tr_t == 1:
            b = b + beta * (l - lt)
        elif tr_t == 2:
            b = phi * b + beta * (l - lt)
        elif tr_t == 3:
            lp = l_prev if abs(l_prev) > 1e-4 else 1e-4
            b = min(2.0, max(0.5, b + beta * (l / lp - b)))
        elif tr_t == 4:
            lp = l_prev if abs(l_prev) > 1e-4 else 1e-4
            bp = b ** phi
            b = min(2.0, max(0.5, bp + beta * (l / lp - bp)))

    return yhat, err_raw, err_rel, loss_val, True


@_njit(cache=True, error_model="numpy")
def _stlf_loop_nb(full, m, s_idx_in, mu0):
    n = len(full)
    s_idx = s_idx_in.copy()
    s_hat = np.empty(n, dtype=np.float64)
    y_adj = np.empty(n, dtype=np.float64)
    l_r = mu0
    for t in range(n):
        ph = t % m
        s_hat[t] = s_idx[ph]
        y_adj[t] = full[t] - s_hat[t]
        if t >= m:
            l_r = 0.15 * y_adj[t] + 0.85 * l_r
            s_idx[ph] = 0.85 * s_idx[ph] + 0.15 * (full[t] - l_r)
    return s_hat, y_adj


@_njit(cache=True, error_model="numpy")
def _phase_vol_loop_nb(eraw, m, flr, ph_sc_in):
    n = len(eraw)
    ph_sc = ph_sc_in.copy()
    z_all = np.empty(n, dtype=np.float64)
    s_all = np.empty(n + 1, dtype=np.float64)
    for t in range(n):
        ph = t % m
        sc = ph_sc[ph] if ph_sc[ph] > flr else flr
        s_all[t] = sc
        zv = eraw[t] / sc
        if zv > 20.0:
            zv = 20.0
        elif zv < -20.0:
            zv = -20.0
        z_all[t] = zv
        ae = abs(eraw[t])
        if ae > 4.0 * sc:
            ae = 4.0 * sc
        nv = 0.20 * ae + 0.80 * sc
        ph_sc[ph] = nv if nv > flr else flr
    return z_all, s_all


@_njit(cache=True, error_model="numpy")
def _seas_es_loop_nb(full, S, n_pre=-1):
    n = len(full)
    n_init = n if (n_pre <= 0 or n_pre > n) else n_pre
    yhat = np.empty(n, dtype=np.float64)
    ph_lvl = np.empty(S, dtype=np.float64)
    mu_pre = 0.0
    for i in range(n_init):
        mu_pre += full[i]
    mu_pre /= max(n_init, 1)
    for j in range(S):
        ph_lvl[j] = full[j] if j < n_init else mu_pre
    for t in range(n):
        ph = t % S
        yhat[t] = ph_lvl[ph]
        if t >= S and np.isfinite(full[t]):
            ph_lvl[ph] = 0.25 * full[t] + 0.75 * ph_lvl[ph]
    return yhat


@_njit(cache=True, error_model="numpy")
def _ets_mar_prefix_nb(e_b, yhat_b, full, lags_arr, sd_e, n_p):
    p = len(lags_arr) + 1
    max_l = 1
    for j in range(len(lags_arr)):
        if lags_arr[j] > max_l:
            max_l = lags_arr[j]
    eye = np.eye(p, dtype=np.float64)
    eye[0, 0] = 0.02
    XtX = np.zeros((p, p), dtype=np.float64)
    Xty = np.zeros(p, dtype=np.float64)
    beta = np.zeros(p, dtype=np.float64)
    feat = np.empty(p, dtype=np.float64)
    feat[0] = 1.0
    yhat = np.empty(n_p, dtype=np.float64)
    e_corr = np.empty(n_p, dtype=np.float64)
    n_s = 0
    for t in range(n_p):
        if t >= max_l and n_s >= p + 4:
            for j in range(len(lags_arr)):
                v = e_b[t - lags_arr[j]] / sd_e
                if v > 10.0:
                    v = 10.0
                elif v < -10.0:
                    v = -10.0
                feat[j + 1] = v
            dot_v = 0.0
            for j in range(p):
                dot_v += feat[j] * beta[j]
            cap_a = 8.0 * sd_e
            if dot_v > cap_a:
                dot_v = cap_a
            elif dot_v < -cap_a:
                dot_v = -cap_a
            adj = dot_v
        else:
            adj = 0.0
        yhat[t] = yhat_b[t] + adj
        e_corr[t] = full[t] - yhat[t]
        if t >= max_l and np.isfinite(e_b[t]):
            for j in range(len(lags_arr)):
                v = e_b[t - lags_arr[j]] / sd_e
                if v > 10.0:
                    v = 10.0
                elif v < -10.0:
                    v = -10.0
                feat[j + 1] = v
            ev = e_b[t]
            cap_e = 10.0 * sd_e
            if ev > cap_e:
                ev = cap_e
            elif ev < -cap_e:
                ev = -cap_e
            for r in range(p):
                Xty[r] = 0.995 * Xty[r] + feat[r] * ev
                for c in range(p):
                    XtX[r, c] = 0.995 * XtX[r, c] + feat[r] * feat[c]
            n_s += 1
            if n_s >= p + 4 and (n_s % 10 == 0 or t == n_p - 1):
                A = XtX + 0.5 * eye
                try:
                    bn = np.linalg.solve(A, Xty)
                    ok_b = True
                    for j in range(p):
                        if not np.isfinite(bn[j]):
                            ok_b = False
                            break
                    if ok_b:
                        beta = bn
                except Exception:
                    pass
    return beta, n_s, yhat, e_corr


@_njit(cache=True, error_model="numpy")
def _tbats_prefix_nb(y_pre, S1, S2, K1, K2, mu0, sd0, flr, sc_init, lv):
    n_p = len(y_pre)
    p = 1 + 2 * K1 + 2 * K2 + 2
    eye = np.eye(p, dtype=np.float64)
    eye[0, 0] = 0.01
    XtX = np.zeros((p, p), dtype=np.float64)
    Xty = np.zeros(p, dtype=np.float64)
    beta = np.zeros(p, dtype=np.float64)
    beta[0] = mu0
    sc = sc_init
    zp = np.empty(n_p, dtype=np.float64)
    nzp = 0
    ns = 0
    f = np.empty(p, dtype=np.float64)
    for t in range(2, n_p):
        f[0] = 1.0
        pos = 1
        for k in range(1, K1 + 1):
            ang = 2.0 * math.pi * k * t / S1
            f[pos] = math.sin(ang)
            f[pos + 1] = math.cos(ang)
            pos += 2
        for k in range(1, K2 + 1):
            ang = 2.0 * math.pi * k * t / S2
            f[pos] = math.sin(ang)
            f[pos + 1] = math.cos(ang)
            pos += 2
        v1 = (y_pre[t - 1] - mu0) / sd0
        f[pos] = 10.0 if v1 > 10.0 else (-10.0 if v1 < -10.0 else v1)
        v2 = (y_pre[t - 2] - mu0) / sd0
        f[pos + 1] = 10.0 if v2 > 10.0 else (-10.0 if v2 < -10.0 else v2)
        if ns >= p + 4:
            jc = 12.0 * (sc if sc > sd0 else sd0)
            dot_v = 0.0
            for j in range(p):
                dot_v += f[j] * beta[j]
            lo_p = y_pre[t - 1] - jc
            hi_p = y_pre[t - 1] + jc
            pr = hi_p if dot_v > hi_p else (lo_p if dot_v < lo_p else dot_v)
            r = y_pre[t] - pr
            den = sc if sc > flr else flr
            zv = r / den
            zp[nzp] = 15.0 if zv > 15.0 else (-15.0 if zv < -15.0 else zv)
            nzp += 1
            ar = abs(r)
            if ar > 4.0 * sc:
                ar = 4.0 * sc
            sc = lv * ar + (1.0 - lv) * sc
        if abs(y_pre[t] - mu0) <= 15.0 * sd0:
            yt = y_pre[t]
            for r_i in range(p):
                Xty[r_i] = 0.995 * Xty[r_i] + f[r_i] * yt
                for c_i in range(p):
                    XtX[r_i, c_i] = 0.995 * XtX[r_i, c_i] + f[r_i] * f[c_i]
        ns += 1
        if ns >= p + 4 and (ns % 12 == 0 or t == n_p - 1):
            A = XtX + 0.5 * eye
            try:
                bn = np.linalg.solve(A, Xty)
                ok_b = True
                for j in range(p):
                    if not np.isfinite(bn[j]):
                        ok_b = False
                        break
                if ok_b:
                    beta = bn
            except Exception:
                pass
    return beta, sc, zp[:nzp]


@_njit(cache=True, error_model="numpy")
def _ets_fit_refined_nb(y, m, err_t, tr_t, sea_t, huber_k, use_ar):
    a_grid = np.array([0.03, 0.15, 0.30, 0.50, 0.72, 0.92])
    b_grid = np.array([0.01, 0.05, 0.15]) if tr_t > 0 else np.array([0.0])
    g_grid = np.array([0.03, 0.15, 0.35, 0.60, 0.85]) if (sea_t > 0 and m > 1) else np.array([0.0])
    p_grid = np.array([0.85, 0.95, 0.98]) if (tr_t == 2 or tr_t == 4) else np.array([1.0])

    best_loss = 1e30
    ba, bb, bg, bp = 0.25, 0.0, 0.0, 1.0
    found = False
    for ia in range(len(a_grid)):
        a = a_grid[ia]
        for ib in range(len(b_grid)):
            b = b_grid[ib]
            if b > a and tr_t > 0:
                continue
            for ig in range(len(g_grid)):
                g = g_grid[ig]
                if sea_t > 0 and g > 1.0 - a:
                    continue
                for ip in range(len(p_grid)):
                    p = p_grid[ip]
                    _, _, _, lv, ok = _ets_filter_nb(y, m, err_t, tr_t, sea_t, a, b, g, p, huber_k, 0.0)
                    if ok and lv < best_loss:
                        best_loss = lv
                        ba, bb, bg, bp = a, b, g, p
                        found = True
    if not found:
        return ba, bb, bg, bp, 0.0, 1e30, False

    for da in (-0.08, 0.08):
        na = ba + da
        if 0.005 <= na <= 0.995 and (tr_t == 0 or bb <= na) and (sea_t == 0 or bg <= 1.0 - na):
            _, _, _, lv, ok = _ets_filter_nb(y, m, err_t, tr_t, sea_t, na, bb, bg, bp, huber_k, 0.0)
            if ok and lv < best_loss:
                best_loss = lv
                ba = na
    if tr_t > 0:
        for db in (-0.05, 0.08):
            nb_v = bb + db
            if 0.001 <= nb_v <= ba:
                _, _, _, lv, ok = _ets_filter_nb(y, m, err_t, tr_t, sea_t, ba, nb_v, bg, bp, huber_k, 0.0)
                if ok and lv < best_loss:
                    best_loss = lv
                    bb = nb_v
    if sea_t > 0 and m > 1:
        for dg in (-0.08, 0.12):
            ng = bg + dg
            if 0.001 <= ng <= 1.0 - ba:
                _, _, _, lv, ok = _ets_filter_nb(y, m, err_t, tr_t, sea_t, ba, bb, ng, bp, huber_k, 0.0)
                if ok and lv < best_loss:
                    best_loss = lv
                    bg = ng

    bar = 0.0
    if use_ar and len(y) >= 24:
        _, eraw, _, _, ok0 = _ets_filter_nb(y, m, err_t, tr_t, sea_t, ba, bb, bg, bp, huber_k, 0.0)
        if ok0:
            s_xy = 0.0
            s_xx = 1e-9
            st_i = m if (sea_t > 0 and len(y) > 2 * m) else 3
            for t in range(st_i + 1, len(y)):
                s_xy += eraw[t - 1] * eraw[t]
                s_xx += eraw[t - 1] * eraw[t - 1]
            r1 = min(0.85, max(-0.70, s_xy / s_xx))
            for cand_ar in (0.5 * r1, r1):
                if abs(cand_ar) >= 0.08:
                    _, _, _, lv, ok = _ets_filter_nb(y, m, err_t, tr_t, sea_t, ba, bb, bg, bp, huber_k, cand_ar)
                    if ok and lv < best_loss * 0.995:
                        best_loss = lv
                        bar = cand_ar
    return ba, bb, bg, bp, bar, best_loss, True


@_njit(cache=True, error_model="numpy")
def _vol_standardize(e_arr, lam, winsor_k, z_clip, floor, n_pre=-1):
    n = len(e_arr)
    n_init = n if (n_pre <= 0 or n_pre > n) else n_pre
    z = np.empty(n, dtype=np.float64)
    s_arr = np.empty(n + 1, dtype=np.float64)
    k0 = min(n_init, 40)
    s0 = 0.0
    for i in range(k0):
        s0 += abs(e_arr[i])
    s = max(s0 / max(k0, 1), floor)
    s_arr[0] = s
    for i in range(n):
        sc = s if s > floor else floor
        v = min(z_clip, max(-z_clip, e_arr[i] / sc))
        z[i] = v
        ar = abs(e_arr[i])
        if winsor_k > 0.0 and ar > winsor_k * sc:
            ar = winsor_k * sc
        s = max(lam * ar + (1.0 - lam) * s, floor)
        s_arr[i + 1] = s
    return z, s_arr


@_njit(cache=True, error_model="numpy")
def _winsorize_2d_nb(Q_step, k_mad):
    nq, K, B = Q_step.shape
    out = Q_step.copy()
    if k_mad <= 0.0 or K < 3:
        return out
    buf = np.empty(K, dtype=np.float64)
    dev = np.empty(K, dtype=np.float64)
    for q in range(nq):
        for t in range(B):
            m = 0
            for k in range(K):
                v = Q_step[q, k, t]
                if np.isfinite(v):
                    buf[m] = v
                    m += 1
            if m < 3:
                continue
            arr = np.sort(buf[:m])
            mid = m // 2
            med = arr[mid] if (m & 1) else 0.5 * (arr[mid - 1] + arr[mid])
            for i in range(m):
                dev[i] = abs(arr[i] - med)
            darr = np.sort(dev[:m])
            sc = darr[mid] if (m & 1) else 0.5 * (darr[mid - 1] + darr[mid])
            if sc <= 0.0:
                p25 = 0.25 * (m - 1)
                i25 = int(p25)
                f25 = p25 - i25
                q25 = arr[i25] + f25 * (arr[min(i25 + 1, m - 1)] - arr[i25])
                p75 = 0.75 * (m - 1)
                i75 = int(p75)
                f75 = p75 - i75
                q75 = arr[i75] + f75 * (arr[min(i75 + 1, m - 1)] - arr[i75])
                sc = (q75 - q25) / 1.349
            if sc > 0.0 and np.isfinite(sc):
                lo_c = med - k_mad * sc
                hi_c = med + k_mad * sc
                for k in range(K):
                    v = Q_step[q, k, t]
                    if np.isfinite(v):
                        if v < lo_c:
                            out[q, k, t] = lo_c
                        elif v > hi_c:
                            out[q, k, t] = hi_c
    return out


@_njit(cache=True, error_model="numpy")
def _wmedian_rows_nb(Q_slice, W_slice):
    nq, K = Q_slice.shape
    out = np.empty(nq, dtype=np.float64)
    vals = np.empty(K, dtype=np.float64)
    wts = np.empty(K, dtype=np.float64)
    for q in range(nq):
        m = 0
        sw = 0.0
        for k in range(K):
            w = W_slice[q, k]
            v = Q_slice[q, k]
            if w > 0.0 and np.isfinite(w) and np.isfinite(v):
                vals[m] = v
                wts[m] = w
                sw += w
                m += 1
        if m == 0 or sw <= 0.0:
            out[q] = 0.0
            continue
        order = np.argsort(vals[:m])
        half = 0.5 * sw
        acc = 0.0
        res = vals[order[m - 1]]
        for i in range(m):
            idx = order[i]
            acc += wts[idx]
            if acc >= half:
                res = vals[idx]
                break
        out[q] = res
    return out


def _detect_season(h: np.ndarray, m_decl: int) -> int:
    n = len(h)
    if m_decl > 1 and n >= 2 * m_decl:
        return int(m_decl)
    if n < 36:
        return 1
    x = h[-min(n, 400):] - np.mean(h[-min(n, 400):])
    den = float(np.dot(x, x))
    if den <= 1e-12:
        return 1
    best_lag, best_acf = 1, 0.25
    for lag in (4, 7, 12, 24, 48, 52, 96, 168):
        if lag < len(x) // 2:
            ac = float(np.dot(x[:-lag], x[lag:]) / den)
            if ac > best_acf:
                best_acf, best_lag = ac, lag
    return best_lag


def _detect_super_season(h: np.ndarray, m_decl: int) -> int:
    n = len(h)
    if n < 48:
        return 1
    w = min(n, 1000)
    x = h[-w:] - np.mean(h[-w:])
    den = float(np.dot(x, x))
    if den <= 1e-12:
        return 1
    cands = ([int(m_decl) * 7, int(m_decl) * 4] if m_decl > 1 else []) + [7, 12, 24, 48, 52, 96, 144, 168]
    seen: set[int] = set()
    best_lag, best_acf = 1, 0.30
    for lag in cands:
        if lag <= 1 or lag in seen or lag > 168 or n < 2 * lag + 4 or lag >= len(x) // 2 + 1:
            continue
        seen.add(lag)
        ac = float(np.dot(x[:-lag], x[lag:]) / den)
        if ac > best_acf + 0.01 or (lag > best_lag and ac >= best_acf - 0.02 and ac > 0.45):
            best_acf, best_lag = ac, lag
    return best_lag


def _causal_mstl_decompose(full: np.ndarray, periods: tuple[int, ...], n_pre: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal sequential multi-seasonal decomposition (shortest period first)."""
    n = len(full)
    n_init = n if (n_pre <= 0 or n_pre > n) else n_pre
    K = len(periods)
    s_bufs: list[np.ndarray] = []
    max_init = min(n_init, 2 * periods[-1])
    rem = full[:max_init].copy()
    for S in periods:
        k_init = min(len(rem), 2 * S)
        mu0 = float(np.mean(rem[:k_init]))
        s_k = np.zeros(S, dtype=np.float64)
        for j in range(S):
            if j + S < k_init:
                s_k[j] = 0.5 * (rem[j] + rem[j + S]) - mu0
            elif j < k_init:
                s_k[j] = rem[j] - mu0
        s_k -= float(np.mean(s_k))
        s_bufs.append(s_k)
        for t in range(len(rem)):
            rem[t] -= s_k[t % S]

    s_hat = np.empty(n, dtype=np.float64)
    y_adj = np.empty(n, dtype=np.float64)
    l_r = float(np.mean(rem[: min(len(rem), 2 * periods[0])]))
    for t in range(n):
        s_tot = 0.0
        for k in range(K):
            s_tot += s_bufs[k][t % periods[k]]
        s_hat[t] = s_tot
        yt = float(full[t])
        y_adj[t] = yt - s_tot
        if t >= periods[0]:
            l_r = 0.15 * y_adj[t] + 0.85 * l_r
        for k in range(K):
            S = periods[k]
            if t >= S:
                ph = t % S
                other_s = s_tot - s_bufs[k][ph]
                s_bufs[k][ph] = 0.85 * s_bufs[k][ph] + 0.15 * (yt - l_r - other_s)
                if ph == S - 1:
                    s_bufs[k] -= float(np.mean(s_bufs[k]))
    return y_adj, s_hat


def _pinball(q: np.ndarray, y: float, tau: np.ndarray) -> np.ndarray:
    d = y - q
    return np.where(d >= 0.0, tau * d, (tau - 1.0) * d)


def _quick_cv_wis(
    yv: np.ndarray,
    l90: np.ndarray,
    h90: np.ndarray,
    l50: np.ndarray,
    h50: np.ndarray,
    pv: np.ndarray,
) -> float:
    w90 = (h90 - l90) + 20.0 * (np.maximum(l90 - yv, 0.0) + np.maximum(yv - h90, 0.0))
    w50 = (h50 - l50) + 4.0 * (np.maximum(l50 - yv, 0.0) + np.maximum(yv - h50, 0.0))
    return float(np.mean(0.5 * np.abs(yv - pv) + 0.05 * w90 + 0.25 * w50))


def _safe_quantile(arr: np.ndarray, q_lv: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return np.zeros(len(q_lv), dtype=np.float64)
    return np.quantile(arr, q_lv)


class _ETSExpert:
    """Strictly causal stateful Conformal ETS expert."""

    def __init__(self, kind: str, **cfg: Any) -> None:
        self.kind = kind
        self.cfg = cfg
        self.cv_wis: float = np.nan
        self._hist: list[float] = []
        self._max_hist: int = 1000
        self._params: Any = None
        self._active: bool = False

    def fit(self, h: np.ndarray) -> bool:
        self._hist = [float(v) for v in h]
        m_cfg = max(
            int(self.cfg.get("m", 1) or 1),
            int(self.cfg.get("S", 1) or 1),
            int(self.cfg.get("m_decl", 1) or 1),
            max((int(p) for p in (self.cfg.get("periods") or (1,))), default=1),
        )
        self._max_hist = max(1000, 2 * m_cfg + 40)
        n_p = len(h)
        if n_p < 6:
            return False
        if self.kind == "ets":
            m = int(self.cfg["m"])
            err_t = int(self.cfg["err_t"])
            tr_t = int(self.cfg["tr_t"])
            sea_t = int(self.cfg["sea_t"])
            tf = str(self.cfg.get("transform", "none"))
            use_ar = bool(self.cfg.get("use_ar", False))
            huber_k = 5.0 if self.cfg.get("huber_state", False) else 0.0
            if sea_t > 0 and (m <= 1 or n_p < 2 * m + 2):
                return False
            if tf == "log":
                if float(np.min(h)) <= 0.0:
                    return False
                lh = np.log(h)
                if float(np.max(lh) - np.min(lh)) > 12.0:
                    return False
                yw = lh
                err_u, sea_u = 0, (1 if sea_t > 0 else 0)
                tr_u = 1 if tr_t == 3 else (2 if tr_t == 4 else tr_t)
                bounds = (float(np.min(lh)) - 3.0, float(np.max(lh)) + 3.0)
            elif tf == "sqrt":
                if float(np.min(h)) < 0.0:
                    return False
                yw = 2.0 * (np.sqrt(np.maximum(h, 0.0)) - 1.0)
                err_u, sea_u = 0, (1 if sea_t > 0 else 0)
                tr_u = 1 if tr_t == 3 else (2 if tr_t == 4 else tr_t)
                bounds = (0.0, 0.0)
            else:
                if (err_t == 1 or tr_t >= 3 or sea_t == 2) and float(np.min(h)) <= 0.0:
                    return False
                yw = h
                err_u, tr_u, sea_u = err_t, tr_t, sea_t
                bounds = (0.0, 0.0)
            ap, bp, gp, phip, arp, _, ok = _ets_fit_refined_nb(yw, m, err_u, tr_u, sea_u, huber_k, use_ar)
            if not ok:
                return False
            self._params = (m, err_u, tr_u, sea_u, tf, huber_k, ap, bp, gp, phip, arp, bounds)
            self._active = True
            self._compute_cv(h)
            return True
        if self.kind == "rw_vol":
            self._active = True
            self._compute_cv(h)
            return True
        if self.kind == "stlf":
            m = int(self.cfg["m"])
            ls = bool(self.cfg.get("log_space", False))
            if m <= 1 or n_p < 2 * m + 6:
                return False
            if ls:
                if float(np.min(h)) <= 0.0:
                    return False
                lh = np.log(h)
                if float(np.max(lh) - np.min(lh)) > 12.0:
                    return False
                yw = lh
                bounds = (float(np.min(lh)) - 3.0, float(np.max(lh)) + 3.0)
            else:
                yw = h
                bounds = (0.0, 0.0)
            s_idx = np.zeros(m, dtype=np.float64)
            mu0 = float(np.mean(yw[: 2 * m]))
            for j in range(m):
                s_idx[j] = 0.5 * (yw[j] + yw[m + j]) - mu0
            s_idx -= float(np.mean(s_idx))
            y_adj = np.empty(n_p, dtype=np.float64)
            l_r = mu0
            for t in range(n_p):
                ph = t % m
                y_adj[t] = yw[t] - s_idx[ph]
                if t >= m:
                    l_r = 0.15 * y_adj[t] + 0.85 * l_r
                    s_idx[ph] = 0.85 * s_idx[ph] + 0.15 * (yw[t] - l_r)
            ap, bp, _, phip, arp, _, ok = _ets_fit_refined_nb(y_adj, 1, 0, 2, 0, 0.0, True)
            if not ok:
                return False
            self._params = (m, ls, ap, bp, phip, arp, bounds)
            self._active = True
            self._compute_cv(h)
            return True
        if self.kind == "phase_vol":
            m = int(self.cfg["m"])
            if m <= 1 or n_p < 3 * m + 4:
                return False
            ap, bp, gp, phip, arp, _, ok = _ets_fit_refined_nb(h, m, 0, 2, 1, 0.0, True)
            if not ok:
                return False
            self._params = (m, ap, bp, gp, phip, arp)
            self._active = True
            self._compute_cv(h)
            return True
        if self.kind == "seas_es":
            S = int(self.cfg["S"])
            if S <= 1 or n_p < 2 * S + 4:
                return False
            self._params = (S,)
            self._active = True
            self._compute_cv(h)
            return True
        if self.kind == "ets_mar":
            m = int(self.cfg["m"])
            if n_p < 20:
                return False
            sea_t = 1 if (m > 1 and n_p >= 2 * m + 4) else 0
            ap, bp, gp, phip, _, _, ok = _ets_fit_refined_nb(h, m if sea_t else 1, 0, 2, sea_t, 0.0, False)
            if not ok:
                return False
            self._params = (m, sea_t, ap, bp, gp, phip)
            self._active = True
            self._compute_cv(h)
            return True
        if self.kind == "theta":
            ls = bool(self.cfg.get("log_space", False))
            if n_p < 8:
                return False
            if ls:
                if float(np.min(h)) <= 0.0:
                    return False
                lh = np.log(h)
                if float(np.max(lh) - np.min(lh)) > 12.0:
                    return False
                yw = lh
                bounds = (float(np.min(lh)) - 3.0, float(np.max(lh)) + 3.0)
            else:
                yw = h
                bounds = (0.0, 0.0)
            t_i = np.arange(n_p, dtype=np.float64)
            tm = float(np.mean(t_i))
            ym = float(np.mean(yw))
            den = float(np.dot(t_i - tm, t_i - tm))
            slope = float(np.dot(t_i - tm, yw - ym) / den) if den > 1e-12 else 0.0
            sd_d = float(np.std(np.diff(yw))) if n_p > 2 else 1.0
            drift = float(np.clip(0.5 * slope, -2.0 * max(sd_d, 1e-9), 2.0 * max(sd_d, 1e-9)))
            ap, _, _, _, _, _, ok = _ets_fit_refined_nb(yw, 1, 0, 0, 0, 0.0, False)
            self._params = (ls, ap if ok else 0.3, drift, bounds)
            self._active = True
            self._compute_cv(h)
            return True
        if self.kind == "tbats":
            m_decl = int(self.cfg["m_decl"])
            m = _detect_season(h, m_decl)
            m_sup = _detect_super_season(h, m_decl)
            if m < 4 and m_sup < 4:
                return False
            S1 = m if m >= 4 else m_sup
            S2 = m_sup if (m_sup > S1 and n_p >= 2 * m_sup + 8) else 1
            if n_p < max(24, S1 + 8) or float(np.std(h)) <= max(1e-12, 1e-6 * float(np.mean(np.abs(h)))):
                return False
            self._params = (S1, S2, float(np.mean(h)), float(np.std(h)))
            self._active = True
            self._compute_cv(h)
            return True
        if self.kind == "mstl":
            raw_p = self.cfg.get("periods")
            ls = bool(self.cfg.get("log_space", False))
            periods = tuple(sorted({int(p) for p in raw_p if int(p) > 1 and n_p >= 2 * int(p) + 4})) if raw_p else ()
            if not periods:
                return False
            if ls:
                if float(np.min(h)) <= 0.0:
                    return False
                lh = np.log(h)
                if float(np.max(lh) - np.min(lh)) > 12.0:
                    return False
                yw = lh
                bounds = (float(np.min(lh)) - 3.0, float(np.max(lh)) + 3.0)
            else:
                yw = h
                bounds = (0.0, 0.0)
            y_adj, _ = _causal_mstl_decompose(yw, periods)
            ap, bp, _, phip, arp, _, ok = _ets_fit_refined_nb(y_adj, 1, 0, 2, 0, 0.0, True)
            if not ok:
                return False
            self._params = (periods, ls, ap, bp, phip, arp, bounds)
            self._active = True
            self._compute_cv(h)
            return True
        if self.kind == "tsb":
            force = bool(self.cfg.get("force", False))
            if n_p < 12 or float(np.min(h)) < -1e-12:
                return False
            zf = float(np.mean(h <= 1e-12))
            if (not force) and (zf < 0.15 or zf > 0.995):
                return False
            self._params = (zf,)
            self._active = True
            self._compute_cv(h)
            return True
        return False

    def _run_on(
        self,
        y_pre: np.ndarray,
        rev_in_batch: list[float],
        B: int,
        alphas: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal batch prediction for ascending ``alphas``."""
        A = len(alphas)
        q_lv = np.concatenate([alphas / 2.0, 1.0 - alphas / 2.0, [0.5]])
        n_p = len(y_pre)
        y_pad = np.empty(B, dtype=np.float64)
        for i in range(B):
            y_pad[i] = rev_in_batch[i] if i < len(rev_in_batch) else (rev_in_batch[-1] if rev_in_batch else y_pre[-1])
        lam_v = 0.25 if n_p < 300 else 0.15

        if self.kind == "ets":
            m, err_u, tr_u, sea_u, tf, huber_k, ap, bp, gp, phip, arp, bounds = self._params
            if tf == "log":
                full = np.concatenate([np.log(np.maximum(y_pre, 1e-9)), np.log(np.maximum(y_pad, 1e-9))])
            elif tf == "sqrt":
                full = np.concatenate([
                    2.0 * (np.sqrt(np.maximum(y_pre, 0.0)) - 1.0),
                    2.0 * (np.sqrt(np.maximum(y_pad, 0.0)) - 1.0),
                ])
            else:
                full = np.concatenate([y_pre, y_pad])
            yhat, eraw, erel, _, ok = _ets_filter_nb(full, m, err_u, tr_u, sea_u, ap, bp, gp, phip, huber_k, arp, n_p)
            if not ok:
                lv = float(y_pre[-1])
                return np.full((A, B), lv), np.full((A, B), lv), np.full(B, lv)
            use_rel = err_u == 1 and tf == "none"
            esrc = erel if use_rel else eraw
            flr = 1e-6 if use_rel else max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(esrc, lam_v, 4.0, 20.0, flr, n_p)
            qv = _safe_quantile(z_all[:n_p][-400:], q_lv)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            mult_b = np.maximum(np.abs(mu_b), 1e-6) if use_rel else np.ones(B, dtype=np.float64)
            wb = mult_b * sc_b
            pt = mu_b + wb * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * wb[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * wb[None, :]
            if tf == "log":
                lo = np.exp(np.clip(lo, bounds[0], bounds[1]))
                hi = np.exp(np.clip(hi, bounds[0], bounds[1]))
                pt = np.exp(np.clip(pt, bounds[0], bounds[1]))
            elif tf == "sqrt":
                lo = np.maximum(0.5 * lo + 1.0, 0.0) ** 2
                hi = np.maximum(0.5 * hi + 1.0, 0.0) ** 2
                pt = np.maximum(0.5 * pt + 1.0, 0.0) ** 2
            return lo, hi, pt

        if self.kind == "rw_vol":
            full = np.concatenate([y_pre, y_pad])
            yhat = np.empty(len(full), dtype=np.float64)
            yhat[0] = full[0]
            yhat[1:] = full[:-1]
            eraw = full - yhat
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            qv = _safe_quantile(z_all[1:n_p][-400:], q_lv)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "stlf":
            m, ls, ap, bp, phip, arp, bounds = self._params
            full = (
                np.concatenate([np.log(np.maximum(y_pre, 1e-9)), np.log(np.maximum(y_pad, 1e-9))])
                if ls
                else np.concatenate([y_pre, y_pad])
            )
            s_idx = np.zeros(m, dtype=np.float64)
            k_init = min(n_p, 2 * m)
            mu0 = float(np.mean(full[:k_init]))
            for j in range(m):
                if j + m < k_init:
                    s_idx[j] = 0.5 * (full[j] + full[m + j]) - mu0
                elif j < k_init:
                    s_idx[j] = full[j] - mu0
            s_idx -= float(np.mean(s_idx))
            s_hat, y_adj = _stlf_loop_nb(full, m, s_idx, mu0)
            yhat_a, eraw, _, _, _ = _ets_filter_nb(y_adj, 1, 0, 2, 0, ap, bp, 0.0, phip, 0.0, arp, n_p)
            yhat = yhat_a + s_hat
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            qv = _safe_quantile(z_all[m:n_p][-400:], q_lv)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            if ls:
                lo = np.exp(np.clip(lo, bounds[0], bounds[1]))
                hi = np.exp(np.clip(hi, bounds[0], bounds[1]))
                pt = np.exp(np.clip(pt, bounds[0], bounds[1]))
            return lo, hi, pt

        if self.kind == "phase_vol":
            m, ap, bp, gp, phip, arp = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat, eraw, _, _, _ = _ets_filter_nb(full, m, 0, 2, 1, ap, bp, gp, phip, 0.0, arp, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            g_sc = max(float(np.mean(np.abs(eraw[m:n_p]))), flr) if n_p > m else flr
            ph_sc = np.full(m, g_sc)
            for ph in range(m):
                vals = np.abs(eraw[m + ph : n_p : m])
                if len(vals) >= 2:
                    ph_sc[ph] = max(0.7 * float(np.mean(vals[: min(6, len(vals))])) + 0.3 * g_sc, flr)
            z_all, s_all = _phase_vol_loop_nb(eraw, m, flr, ph_sc)
            qv = _safe_quantile(z_all[m:n_p][-400:], q_lv)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "seas_es":
            (S,) = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat = _seas_es_loop_nb(full, S, n_p)
            eraw = full - yhat
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            if n_p > S:
                z_all, s_all = _vol_standardize(eraw[S:], 0.15, 4.0, 20.0, flr, n_p - S)
                z_pad = np.concatenate([np.zeros(S), z_all])
                s_pad = np.concatenate([np.full(S, s_all[0]), s_all])
                qv_g = _safe_quantile(z_pad[S:n_p][-400:], q_lv)
            else:
                z_pad, s_pad = _vol_standardize(eraw, 0.15, 4.0, 20.0, flr, n_p)
                qv_g = _safe_quantile(z_pad[:n_p][-400:], q_lv)
            lo = np.empty((A, B))
            hi = np.empty((A, B))
            pt = np.empty(B)
            for idx in range(B):
                t_i = n_p + idx
                ph = t_i % S
                st_ph = S + ((ph - S) % S)
                zk_ph = z_pad[st_ph:n_p:S][-60:]
                if len(zk_ph) >= 4:
                    w_ph = len(zk_ph) / (len(zk_ph) + 8.0)
                    qv = w_ph * _safe_quantile(zk_ph, q_lv) + (1.0 - w_ph) * qv_g
                else:
                    qv = qv_g
                mu = yhat[t_i]
                sc_i = s_pad[t_i]
                pt[idx] = mu + sc_i * float(qv[2 * A])
                lo[:, idx] = mu + sc_i * qv[:A]
                hi[:, idx] = mu + sc_i * qv[A : 2 * A]
            return lo, hi, pt

        if self.kind == "ets_mar":
            m, sea_t, ap, bp, gp, phip = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat_b, e_b, _, _, _ = _ets_filter_nb(full, m if sea_t else 1, 0, 2, sea_t, ap, bp, gp, phip, 0.0, 0.0, n_p)
            lags = [l for l in (1, 2, 3) if l < n_p - 8]
            if not lags:
                lags = [1]
            if m > 1 and n_p >= m + 12 and m not in lags:
                lags.append(m)
            max_l = max(lags)
            p = len(lags) + 1
            sd_e = max(float(np.std(e_b[:n_p])), 1e-12)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            feat = np.empty(p)
            feat[0] = 1.0
            e_corr = np.empty(len(full))
            yhat = np.empty(len(full))
            ckey = (n_p, float(y_pre[0]), float(y_pre[n_p // 2]), float(y_pre[-1]))
            cached = getattr(self, "_mar_cache", None)
            if cached is not None and cached[0] == ckey:
                _, beta, n_s, yhat_pre, e_corr_pre = cached
            else:
                lags_arr = np.asarray(lags, dtype=np.int64)
                beta, n_s, yhat_pre, e_corr_pre = _ets_mar_prefix_nb(e_b, yhat_b, full, lags_arr, sd_e, n_p)
                self._mar_cache = (ckey, beta.copy(), n_s, yhat_pre.copy(), e_corr_pre.copy())
            yhat[:n_p] = yhat_pre
            e_corr[:n_p] = e_corr_pre
            for t in range(n_p, len(full)):
                if t >= max_l and n_s >= p + 4:
                    for j, lg in enumerate(lags):
                        feat[j + 1] = float(np.clip(e_b[t - lg] / sd_e, -10.0, 10.0))
                    adj = float(np.clip(np.dot(feat, beta), -8.0 * sd_e, 8.0 * sd_e))
                else:
                    adj = 0.0
                yhat[t] = yhat_b[t] + adj
                e_corr[t] = float(full[t]) - yhat[t]
            z_all, s_all = _vol_standardize(e_corr, lam_v, 4.0, 20.0, flr, n_p)
            qv = _safe_quantile(z_all[max_l:n_p][-400:], q_lv)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "theta":
            ls, ap, drift, bounds = self._params
            full = (
                np.concatenate([np.log(np.maximum(y_pre, 1e-9)), np.log(np.maximum(y_pad, 1e-9))])
                if ls
                else np.concatenate([y_pre, y_pad])
            )
            yhat, _, _, _, _ = _ets_filter_nb(full, 1, 0, 0, 0, ap, 0.0, 0.0, 1.0, 0.0, 0.0, n_p)
            yhat = yhat + drift
            eraw = full - yhat
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            qv = _safe_quantile(z_all[:n_p][-400:], q_lv)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            if ls:
                lo = np.exp(np.clip(lo, bounds[0], bounds[1]))
                hi = np.exp(np.clip(hi, bounds[0], bounds[1]))
                pt = np.exp(np.clip(pt, bounds[0], bounds[1]))
            return lo, hi, pt

        if self.kind == "tbats":
            S1, S2, mu0, sd0 = self._params
            K1 = min(3, S1 // 2)
            K2 = 2 if S2 > 1 else 0
            p = 1 + 2 * K1 + 2 * K2 + 2
            flr = max(1e-12, 1e-6 * float(np.mean(np.abs(y_pre))))

            def _ft(t_i: int, y1: float, y2: float) -> np.ndarray:
                f = np.empty(p)
                f[0] = 1.0
                pos = 1
                for k in range(1, K1 + 1):
                    ang = 2.0 * np.pi * k * t_i / S1
                    f[pos] = math.sin(ang)
                    f[pos + 1] = math.cos(ang)
                    pos += 2
                for k in range(1, K2 + 1):
                    ang = 2.0 * np.pi * k * t_i / S2
                    f[pos] = math.sin(ang)
                    f[pos + 1] = math.cos(ang)
                    pos += 2
                f[pos] = max(-10.0, min(10.0, (y1 - mu0) / sd0))
                f[pos + 1] = max(-10.0, min(10.0, (y2 - mu0) / sd0))
                return f

            lv = 0.15 if n_p < 200 else 0.10
            ckey = (n_p, float(y_pre[0]), float(y_pre[n_p // 2]), float(y_pre[-1]))
            cached = getattr(self, "_tbats_cache", None)
            if cached is not None and cached[0] == ckey:
                _, beta, sc, zp_arr = cached
            else:
                sc_init = max(float(np.mean(np.abs(np.diff(y_pre[: min(120, n_p)])))), flr)
                beta, sc, zp_raw = _tbats_prefix_nb(y_pre, S1, S2, K1, K2, mu0, sd0, flr, sc_init, lv)
                zp_arr = zp_raw[-400:] if len(zp_raw) > 0 else np.zeros(4)
                self._tbats_cache = (ckey, beta.copy(), sc, zp_arr)
            qv = _safe_quantile(zp_arr, q_lv)
            lo = np.empty((A, B))
            hi = np.empty((A, B))
            pt = np.empty(B)
            cy1, cy2 = float(y_pre[-1]), float(y_pre[-2])
            sc_c = max(sc, flr)
            for idx in range(B):
                if idx > 0:
                    yp = float(y_pad[idx - 1])
                    fp = _ft(n_p + idx - 1, cy1, cy2)
                    jcp = 12.0 * max(sc_c, sd0)
                    prp = float(np.clip(np.dot(fp, beta), cy1 - jcp, cy1 + jcp))
                    sc_c = max(lv * min(abs(yp - prp), 4.0 * sc_c) + (1.0 - lv) * sc_c, flr)
                    cy2, cy1 = cy1, yp
                f = _ft(n_p + idx, cy1, cy2)
                jc = 12.0 * max(sc_c, sd0)
                f1 = float(np.clip(np.dot(f, beta), cy1 - jc, cy1 + jc))
                pt[idx] = f1 + float(qv[2 * A]) * sc_c
                lo[:, idx] = f1 + qv[:A] * sc_c
                hi[:, idx] = f1 + qv[A : 2 * A] * sc_c
            return lo, hi, pt

        if self.kind == "mstl":
            periods, ls, ap, bp, phip, arp, bounds = self._params
            full = (
                np.concatenate([np.log(np.maximum(y_pre, 1e-9)), np.log(np.maximum(y_pad, 1e-9))])
                if ls
                else np.concatenate([y_pre, y_pad])
            )
            y_adj, s_hat = _causal_mstl_decompose(full, periods, n_p)
            yhat_a, eraw, _, _, _ = _ets_filter_nb(y_adj, 1, 0, 2, 0, ap, bp, 0.0, phip, 0.0, arp, n_p)
            yhat = yhat_a + s_hat
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            st_i = periods[0] if n_p > periods[0] + 4 else 0
            qv = _safe_quantile(z_all[st_i:n_p][-400:], q_lv)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            if ls:
                lo = np.exp(np.clip(lo, bounds[0], bounds[1]))
                hi = np.exp(np.clip(hi, bounds[0], bounds[1]))
                pt = np.exp(np.clip(pt, bounds[0], bounds[1]))
            return lo, hi, pt

        # tsb
        (zf,) = self._params
        full = np.concatenate([y_pre, y_pad])
        p_d = max(0.01, 1.0 - zf)
        pos_h = y_pre[y_pre > 1e-12]
        z_d = float(np.mean(pos_h)) if len(pos_h) else 0.0
        yhat = np.empty(len(full))
        for t in range(len(full)):
            yhat[t] = p_d * z_d
            yt = float(full[t]) if np.isfinite(full[t]) else 0.0
            if yt > 1e-12:
                p_d = 0.15 + 0.85 * p_d
                z_d = 0.15 * yt + 0.85 * z_d
            else:
                p_d *= 0.85
        eraw = full - yhat
        qv_e = _safe_quantile(eraw[:n_p][-400:], q_lv)
        qv_y = _safe_quantile(y_pre[-400:], q_lv)
        mu_b = yhat[n_p : n_p + B]
        lo = np.maximum(0.0, 0.5 * (mu_b[None, :] + qv_e[:A, None]) + 0.5 * qv_y[:A, None])
        hi = np.maximum(lo, 0.5 * (mu_b[None, :] + qv_e[A : 2 * A, None]) + 0.5 * qv_y[A : 2 * A, None])
        pt = np.maximum(0.0, 0.5 * mu_b + 0.5 * float(qv_y[2 * A]))
        return lo, hi, pt

    def _compute_cv(self, h: np.ndarray) -> None:
        if len(h) < 12:
            self.cv_wis = np.nan
            return
        kv = int(min(15, max(4, len(h) // 4)))
        p_tr = h[:-kv]
        yv = h[-kv:]
        try:
            lo, hi, pt = self._run_on(p_tr, list(yv[:-1]), kv, np.array([0.1, 0.5], dtype=np.float64))
            self.cv_wis = _quick_cv_wis(yv, lo[0], hi[0], lo[1], hi[1], pt)
        except Exception:
            self.cv_wis = np.nan

    def predict_batch(
        self,
        rev_in_batch: list[float],
        B: int,
        alphas: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo, hi, pt = self._run_on(np.asarray(self._hist, dtype=np.float64), rev_in_batch, B, alphas)
        lo = np.sort(lo, axis=0)
        hi = np.sort(hi, axis=0)[::-1]
        return lo, hi, pt

    def update_batch(self, y_new: np.ndarray) -> None:
        for v in y_new:
            if np.isfinite(v):
                self._hist.append(float(v))
        mh = getattr(self, "_max_hist", 1000)
        if len(self._hist) > mh + 200:
            self._hist = self._hist[-mh:]


# ----------------------------------------------------------- Public forecasters


class ConformalAutoETS(_Univariate):
    """Automatic Conformal Exponential Smoothing (distribution-free AutoETS).

    Fits a rich bank of strictly causal exponential smoothing experts (additive,
    multiplicative, damped-trend, log/sqrt Box-Cox, STL+ETS, phase-volatility
    seasonal, multi-lag AR-residual ETS, Theta, TBATS, and TSB) with local
    volatility-standardized conformal residuals, and aggregates their predictive
    quantiles online via row-normalized pinball Hedge with dual-scale forgetting
    and zero-loss dominance gating.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level (e.g. ``0.1`` for 90% prediction intervals).
    seasonal_period : int, default=1
        Declared seasonal period ``m`` (e.g. ``12`` for monthly, ``24`` for
        hourly, ``4`` for quarterly). When ``1``, seasonality is detected
        automatically via causal autocorrelation.
    discount : float, default=0.85
        Fast exponential forgetting factor for online Hedge weights.
    discount_slow : float, default=0.985
        Slow exponential forgetting factor for dual-scale Hedge memory.
    discount_mix : float, default=0.35
        Mixing weight on the slow-decay Hedge distribution when all active
        experts have positive mean loss.
    eta : float, default=1.5
        Learning rate for online pinball-loss Hedge aggregation.
    wmed_blend : float, default=0.25
        Blend between weighted mean and weighted median across experts.
    winsor_k : float, default=4.0
        MAD-based winsorization threshold across expert quantiles (0 disables).
    prior_n : float, default=8.0
        Effective sample-size weight of the trailing causal CV prior.
    hist_cv_eta : float, default=2.5
        Sharpness of the trailing causal CV prior over experts.
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` when the training series is
        non-negative (automatically relaxed if a negative value arrives).
    """

    _single_method: str = ""

    def __init__(
        self,
        alpha: float = 0.1,
        seasonal_period: int = 1,
        discount: float = 0.85,
        discount_slow: float = 0.985,
        discount_mix: float = 0.35,
        eta: float = 1.5,
        wmed_blend: float = 0.25,
        winsor_k: float = 4.0,
        prior_n: float = 8.0,
        hist_cv_eta: float = 2.5,
        enforce_positivity: bool = True,
    ) -> None:
        super().__init__(alpha=alpha)
        self.seasonal_period = seasonal_period
        self.discount = discount
        self.discount_slow = discount_slow
        self.discount_mix = discount_mix
        self.eta = eta
        self.wmed_blend = wmed_blend
        self.winsor_k = winsor_k
        self.prior_n = prior_n
        self.hist_cv_eta = hist_cv_eta
        self.enforce_positivity = enforce_positivity

    def set_params(self, **params: Any) -> "ConformalAutoETS":
        valid = self.get_params()
        for k, v in params.items():
            if k not in valid:
                raise ValueError(f"Unknown parameter {k!r} for {type(self).__name__}.")
            setattr(self, k, v)
        self._fitted = False
        return self

    def _build_experts(self, h: np.ndarray) -> list[_ETSExpert]:
        m_decl = max(1, int(self.seasonal_period))
        m = _detect_season(h, m_decl)
        m_sup = _detect_super_season(h, m_decl)
        sm = self._single_method
        cands: list[_ETSExpert] = []

        if sm == "ses":
            cands = [_ETSExpert("ets", m=1, err_t=0, tr_t=0, sea_t=0), _ETSExpert("ets", m=1, err_t=1, tr_t=0, sea_t=0)]
        elif sm == "holt":
            cands = [_ETSExpert("ets", m=1, err_t=0, tr_t=1, sea_t=0), _ETSExpert("ets", m=1, err_t=1, tr_t=1, sea_t=0)]
        elif sm == "damped_holt":
            cands = [
                _ETSExpert("ets", m=1, err_t=0, tr_t=2, sea_t=0, use_ar=True),
                _ETSExpert("ets", m=1, err_t=1, tr_t=2, sea_t=0, use_ar=True),
                _ETSExpert("ets", m=1, err_t=0, tr_t=2, sea_t=0, transform="log"),
            ]
        elif sm == "hw_add":
            cands = [
                _ETSExpert("ets", m=m, err_t=0, tr_t=1, sea_t=1 if m > 1 else 0),
                _ETSExpert("ets", m=m, err_t=0, tr_t=2, sea_t=1 if m > 1 else 0),
                _ETSExpert("ets", m=m, err_t=0, tr_t=2, sea_t=1 if m > 1 else 0, use_ar=True),
            ]
        elif sm == "hw_mult":
            cands = [
                _ETSExpert("ets", m=m, err_t=1, tr_t=1, sea_t=2 if m > 1 else 0),
                _ETSExpert("ets", m=m, err_t=1, tr_t=2, sea_t=2 if m > 1 else 0),
                _ETSExpert("ets", m=m, err_t=0, tr_t=1, sea_t=1 if m > 1 else 0, transform="log"),
                _ETSExpert("ets", m=m, err_t=0, tr_t=2, sea_t=1 if m > 1 else 0, transform="log"),
            ]
        elif sm == "stlf":
            if m > 1:
                cands = [
                    _ETSExpert("stlf", m=m, log_space=False),
                    _ETSExpert("stlf", m=m, log_space=True),
                    _ETSExpert("ets", m=1, err_t=0, tr_t=2, sea_t=0, use_ar=True),
                    _ETSExpert("rw_vol"),
                ]
            else:
                cands = [_ETSExpert("ets", m=1, err_t=0, tr_t=2, sea_t=0, use_ar=True)]
        elif sm == "mstl":
            sp = getattr(self, "seasonal_periods", None)
            if sp is not None:
                raw_ps = [int(sp)] if isinstance(sp, int) else [int(p) for p in sp]
                periods = tuple(sorted({p for p in raw_ps if p > 1 and len(h) >= 2 * p + 4}))
            else:
                auto_ps = [p for p in (m, m_sup) if p > 1 and len(h) >= 2 * p + 4]
                periods = tuple(sorted(set(auto_ps)))
            if periods:
                cands = [
                    _ETSExpert("mstl", periods=periods, log_space=False),
                    _ETSExpert("mstl", periods=periods, log_space=True),
                    _ETSExpert("ets", m=1, err_t=0, tr_t=2, sea_t=0, use_ar=True),
                    _ETSExpert("rw_vol"),
                ]
            else:
                cands = [
                    _ETSExpert("ets", m=1, err_t=0, tr_t=2, sea_t=0, use_ar=True),
                    _ETSExpert("ets", m=1, err_t=1, tr_t=2, sea_t=0, use_ar=True),
                ]
        elif sm == "theta":
            cands = [_ETSExpert("theta", log_space=False), _ETSExpert("theta", log_space=True)]
        elif sm == "tbats":
            cands = [_ETSExpert("tbats", m_decl=m_decl), _ETSExpert("ets", m=1, err_t=0, tr_t=2, sea_t=0, use_ar=True)]
        elif sm == "tsb":
            cands = [_ETSExpert("tsb", force=True)]
        else:
            for err_t, tr_t, sea_t in ((0, 0, 0), (0, 2, 0), (0, 2, 1), (1, 0, 0), (1, 2, 0), (1, 4, 0), (1, 2, 1), (1, 2, 2)):
                cands.append(_ETSExpert("ets", m=m, err_t=err_t, tr_t=tr_t, sea_t=sea_t))
            cands.append(_ETSExpert("rw_vol"))
            for err_t, tr_t, sea_t in ((0, 2, 0), (1, 2, 0), (0, 2, 1), (1, 2, 2)):
                cands.append(_ETSExpert("ets", m=m, err_t=err_t, tr_t=tr_t, sea_t=sea_t, use_ar=True, huber_state=True))
            for tr_t, sea_t in ((0, 0), (2, 0), (2, 1)):
                cands.append(_ETSExpert("ets", m=m, err_t=0, tr_t=tr_t, sea_t=sea_t, transform="log", use_ar=(tr_t == 2)))
            for tr_t, sea_t in ((2, 0), (2, 1)):
                cands.append(_ETSExpert("ets", m=m, err_t=0, tr_t=tr_t, sea_t=sea_t, transform="sqrt"))
            if m > 1:
                cands.extend([
                    _ETSExpert("stlf", m=m, log_space=False),
                    _ETSExpert("stlf", m=m, log_space=True),
                    _ETSExpert("phase_vol", m=m),
                    _ETSExpert("seas_es", S=m),
                ])
            cands.append(_ETSExpert("ets_mar", m=m))
            if m_sup > 1 and m_sup != m:
                cands.extend([
                    _ETSExpert("stlf", m=m_sup, log_space=False),
                    _ETSExpert("seas_es", S=m_sup),
                    _ETSExpert("phase_vol", m=m_sup),
                ])
            cands.extend([
                _ETSExpert("theta", log_space=False),
                _ETSExpert("theta", log_space=True),
                _ETSExpert("tbats", m_decl=m_decl),
                _ETSExpert("tsb", force=False),
            ])

        active = [ex for ex in cands if ex.fit(h)]
        if sm == "tbats" and len(active) > 1 and active[0].kind == "tbats":
            active = [active[0]]
        return active

    def fit(self, y) -> "ConformalAutoETS":
        """Fit the exponential smoothing bank on training series ``y``."""
        h = _series(y)
        self._hist_tail = h[-min(len(h), 400):].copy()
        self._fallback_val = float(h[-1])
        self._pos_floor = bool(self.enforce_positivity and len(h) >= 10 and float(np.min(h)) >= 0.0)
        self._const_val = (
            float(h[-1])
            if (len(h) >= 10 and float(np.max(np.abs(np.diff(h[-min(len(h), 200):])))) <= 1e-12)
            else None
        )
        self._hedge: dict[tuple[float, ...], dict[str, np.ndarray]] = {}
        self._last_Q: np.ndarray | None = None
        self._last_key: tuple[float, ...] | None = None
        self._last_taus: np.ndarray | None = None
        self._experts = self._build_experts(h)
        K = max(len(self._experts), 1)
        self._hedge_pt: dict[str, np.ndarray] = {
            "S": np.zeros(K, dtype=np.float64),
            "cnt": np.zeros(K, dtype=np.float64),
            "S_sl": np.zeros(K, dtype=np.float64),
            "cnt_sl": np.zeros(K, dtype=np.float64),
        }
        prior = np.ones(K, dtype=np.float64)
        if self._experts:
            cvs = np.array([ex.cv_wis for ex in self._experts], dtype=np.float64)
            fin = np.isfinite(cvs) & (cvs >= 0.0)
            if np.any(fin):
                best_cv = max(float(np.min(cvs[fin])), 1e-9)
                for ki in range(K):
                    prior[ki] = (
                        math.exp(-float(self.hist_cv_eta) * min(3.0, max(0.0, (cvs[ki] - best_cv) / best_cv)))
                        if fin[ki]
                        else 0.25
                    )
        self._prior = prior
        self._fitted = True
        return self

    def _forecast_impl(
        self,
        rev: list[float],
        B: int,
        alphas: tuple[float, ...],
        record_hedge: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        al_orig = np.asarray(alphas, dtype=np.float64)
        A = len(al_orig)
        order = np.argsort(al_orig)
        al = al_orig[order]
        inv = np.empty_like(order)
        inv[order] = np.arange(A)

        if self._const_val is not None:
            if rev and any(abs(v - self._const_val) > 1e-12 for v in rev):
                if record_hedge:
                    self._const_val = None
            else:
                v_arr = np.full(B, self._const_val, dtype=np.float64)
                return np.tile(v_arr, (A, 1)), np.tile(v_arr, (A, 1)), v_arr

        if not self._experts:
            # Ultra-short history fallback (n < 6): empirical conformal spread around last value
            h = self._hist_tail
            base = np.empty(B, dtype=np.float64)
            base[0] = self._fallback_val
            for i in range(1, B):
                base[i] = rev[i - 1] if (i - 1) < len(rev) else base[i - 1]
            diffs = np.diff(h) if len(h) >= 2 else np.array([0.0])
            q_lv = np.concatenate([al / 2.0, 1.0 - al / 2.0, [0.5]])
            qv = _safe_quantile(diffs, q_lv)
            pt = base + float(qv[2 * A])
            lo_s = np.minimum(base[None, :] + qv[:A, None], pt[None, :])
            hi_s = np.maximum(base[None, :] + qv[A : 2 * A, None], pt[None, :])
            if self._pos_floor:
                pt = np.maximum(pt, 0.0)
                lo_s = np.maximum(lo_s, 0.0)
                hi_s = np.maximum(hi_s, pt[None, :])
            return lo_s[inv], hi_s[inv], pt

        K = len(self._experts)
        nq = 2 * A + 1
        taus = np.concatenate([al / 2.0, 1.0 - al / 2.0, [0.5]])
        Q = np.full((nq, K, B), np.nan, dtype=np.float64)
        for ki, ex in enumerate(self._experts):
            try:
                lo_e, hi_e, pt_e = ex.predict_batch(rev, B, al)
                Q[:A, ki, :] = lo_e
                Q[A : 2 * A, ki, :] = hi_e
                Q[2 * A, ki, :] = pt_e
            except Exception:
                pass
        if float(self.winsor_k) > 0.0 and K >= 3:
            Q = _winsorize_2d_nb(Q, float(self.winsor_k))

        q_key = tuple(round(float(a), 8) for a in al)
        if q_key not in self._hedge:
            hs_new = {
                "S": np.zeros((nq, K), dtype=np.float64),
                "cnt": np.zeros((nq, K), dtype=np.float64),
                "S_sl": np.zeros((nq, K), dtype=np.float64),
                "cnt_sl": np.zeros((nq, K), dtype=np.float64),
            }
            if record_hedge:
                self._hedge[q_key] = hs_new
            hs = hs_new
        else:
            hs = self._hedge[q_key]

        if record_hedge:
            self._last_Q = Q
            self._last_key = q_key
            self._last_taus = taus

        if K == 1:
            lo_t, hi_t, pt_t = Q[:A, 0, :], Q[A : 2 * A, 0, :], Q[2 * A, 0, :]
        else:
            S = hs["S"].copy()
            cnt = hs["cnt"].copy()
            S_sl = hs["S_sl"].copy()
            cnt_sl = hs["cnt_sl"].copy()
            S[2 * A] = self._hedge_pt["S"]
            cnt[2 * A] = self._hedge_pt["cnt"]
            S_sl[2 * A] = self._hedge_pt["S_sl"]
            cnt_sl[2 * A] = self._hedge_pt["cnt_sl"]
            groups = [np.arange(0, A)] * A + [np.arange(A, 2 * A)] * A + [np.array([2 * A])]
            has = cnt > 0
            eta_v = float(self.eta)
            dmix = float(self.discount_mix)
            pn = float(self.prior_n)
            with np.errstate(all="ignore"):
                mean_l = np.where(has, S / np.maximum(cnt, 1e-12), np.inf)
                best_l = mean_l.min(axis=1, keepdims=True)
                pos = np.isfinite(best_l) & (best_l > 0)
                E = np.where(
                    has & pos,
                    (mean_l - best_l) / np.where(pos, best_l, 1.0),
                    np.where(has, np.where(mean_l <= best_l, 0.0, 1e6), np.nan),
                )
                has_sl = cnt_sl > 0
                mean_sl = np.where(has_sl, S_sl / np.maximum(cnt_sl, 1e-12), np.inf)
                best_sl = mean_sl.min(axis=1, keepdims=True)
                pos_sl = np.isfinite(best_sl) & (best_sl > 0)
                E_sl = np.where(
                    has_sl & pos_sl,
                    (mean_sl - best_sl) / np.where(pos_sl, best_sl, 1.0),
                    np.where(has_sl, np.where(mean_sl <= best_sl, 0.0, 1e6), np.nan),
                )
                W = np.empty((nq, K), dtype=np.float64)
                for q in range(nq):
                    g = groups[q]
                    e = E[g]
                    c = cnt[g]
                    m_f = np.isfinite(e)
                    km = m_f.sum(axis=0)
                    ep = np.where(km > 0, np.where(m_f, e, 0.0).sum(axis=0) / np.maximum(km, 1.0), np.inf)
                    cp = np.where(km > 0, np.where(m_f, c, 0.0).sum(axis=0) / np.maximum(km, 1.0), 0.0)
                    wq_f = np.exp(-eta_v * cp * ep)
                    e_s = E_sl[g]
                    c_s = cnt_sl[g]
                    m_s = np.isfinite(e_s)
                    km_s = m_s.sum(axis=0)
                    ep_s = np.where(km_s > 0, np.where(m_s, e_s, 0.0).sum(axis=0) / np.maximum(km_s, 1.0), np.inf)
                    cp_s = np.where(km_s > 0, np.where(m_s, c_s, 0.0).sum(axis=0) / np.maximum(km_s, 1.0), 0.0)
                    wq_s = np.exp(-eta_v * cp_s * ep_s)
                    sf = float(np.sum(np.where(np.isfinite(wq_f), wq_f, 0.0)))
                    ss = float(np.sum(np.where(np.isfinite(wq_s), wq_s, 0.0)))
                    if sf > 0.0 and ss > 0.0 and dmix > 0.0 and bool(np.all(pos[g])):
                        W[q] = (1.0 - dmix) * (wq_f / sf) + dmix * (wq_s / ss)
                    else:
                        W[q] = wq_f
                    if pn > 0.0:
                        W[q] = W[q] * (self._prior ** (pn / (pn + cp)))
            W = np.where(np.isfinite(W), W, 0.0)
            fin = np.isfinite(Q)
            Qz = np.where(fin, Q, 0.0)
            out = np.empty((nq, B), dtype=np.float64)
            wb = float(self.wmed_blend)
            for i in range(B):
                ok = fin[:, :, i]
                ww = W * ok
                sw = ww.sum(axis=1)
                z = sw <= 0
                if np.any(z):
                    ww = np.where(z[:, None], ok * self._prior[None, :], ww)
                    sw = ww.sum(axis=1)
                    z2 = sw <= 0
                    if np.any(z2):
                        ww = np.where(z2[:, None], ok.astype(np.float64), ww)
                        sw = ww.sum(axis=1)
                mv = (ww * Qz[:, :, i]).sum(axis=1) / np.maximum(sw, 1e-12)
                out[:, i] = (1.0 - wb) * mv + wb * _wmedian_rows_nb(Qz[:, :, i], ww) if wb > 0.0 else mv
            lo_t, hi_t, pt_t = out[:A, :], out[A : 2 * A, :], out[2 * A, :]

        lo_s = np.minimum(lo_t, pt_t[None, :])
        hi_s = np.maximum(hi_t, pt_t[None, :])
        if self._pos_floor:
            pt_t = np.maximum(pt_t, 0.0)
            lo_s = np.maximum(lo_s, 0.0)
            hi_s = np.maximum(hi_s, pt_t[None, :])
        lo_s = np.maximum.accumulate(lo_s, axis=0)
        hi_s = np.minimum.accumulate(hi_s, axis=0)
        return lo_s[inv].copy(), hi_s[inv].copy(), pt_t.copy()

    def _forecast(self, prefix: np.ndarray, alphas: tuple[float, ...], n: int):
        rev = [float(v) for v in prefix[: max(n - 1, 0)]]
        return self._forecast_impl(rev, n, alphas, record_hedge=True)

    def _learn(self, v: np.ndarray) -> None:
        if self._pos_floor and np.any(np.isfinite(v) & (v < 0.0)):
            self._pos_floor = False
        if self._const_val is not None and np.any(np.isfinite(v) & (np.abs(v - self._const_val) > 1e-12)):
            self._const_val = None
        if self._last_Q is not None and self._last_key is not None and self._last_taus is not None:
            hs = self._hedge.get(self._last_key)
            if hs is not None:
                Q = self._last_Q
                fin = np.isfinite(Q)
                Qz = np.where(fin, Q, 0.0)
                tc = self._last_taus[:, None]
                S, cnt, S_sl, cnt_sl = hs["S"], hs["cnt"], hs["S_sl"], hs["cnt_sl"]
                d_f = float(self.discount)
                d_s = float(self.discount_slow)
                for i in range(min(len(v), Q.shape[2])):
                    yt = float(v[i])
                    if np.isfinite(yt):
                        ok = fin[:, :, i]
                        loss = np.where(ok, _pinball(Qz[:, :, i], yt, tc), 0.0)
                        den = (loss.sum(axis=1) / np.maximum(ok.sum(axis=1), 1.0))[:, None]
                        loss = np.where(den > 0, loss / np.where(den > 0, den, 1.0), 0.0)
                        S[:] = d_f * S + loss
                        cnt[:] = d_f * cnt + ok
                        S_sl[:] = d_s * S_sl + loss
                        cnt_sl[:] = d_s * cnt_sl + ok
                        pt_row = Q.shape[0] - 1
                        self._hedge_pt["S"][:] = d_f * self._hedge_pt["S"] + loss[pt_row]
                        self._hedge_pt["cnt"][:] = d_f * self._hedge_pt["cnt"] + ok[pt_row]
                        self._hedge_pt["S_sl"][:] = d_s * self._hedge_pt["S_sl"] + loss[pt_row]
                        self._hedge_pt["cnt_sl"][:] = d_s * self._hedge_pt["cnt_sl"] + ok[pt_row]
        for ex in self._experts:
            try:
                ex.update_batch(v)
            except Exception:
                pass
        if len(v):
            self._hist_tail = np.concatenate([self._hist_tail, v])[-400:]
            if np.isfinite(v[-1]):
                self._fallback_val = float(v[-1])
        self._last_Q = None

    def forecast(
        self,
        h: int = 1,
        alpha=None,
        level=None,
    ) -> ForecastResult:
        """Produce ``h``-step-ahead point forecasts and conformal intervals.

        Does **not** mutate fitted state, so calling ``forecast(h)`` leaves
        subsequent ``predict_interval()`` / ``run()`` calls unaffected.

        Parameters
        ----------
        h : int, default=1
            Forecast horizon (positive integer).
        alpha : float or sequence of float, optional
            Miscoverage level(s) in ``(0, 1)``. Mutually exclusive with ``level``.
        level : float or sequence of float, optional
            Confidence level(s) in ``(0, 100)`` (e.g. ``(80, 95)``), converted
            to ``alpha = 1 - level / 100``.
        """
        self._check()
        h = int(h)
        if h < 1:
            raise ValueError("h must be a positive integer.")
        if alpha is not None and level is not None:
            raise ValueError("Pass either alpha or level, not both.")
        if level is not None:
            single = np.ndim(level) == 0
            lv_seq = (float(level),) if single else tuple(float(v) for v in level)
            for lv in lv_seq:
                if not 0.0 < lv < 100.0:
                    raise ValueError("level must be strictly between 0 and 100.")
            al = tuple(1.0 - lv / 100.0 for lv in lv_seq)
        else:
            al, single = _levels(alpha, self.alpha)

        A = len(al)
        if h == 1:
            lo, hi, pt = self._forecast_impl([], 1, al, record_hedge=False)
            iv = np.empty((1, 2, A), dtype=np.float64)
            iv[0, 0, :] = lo[:, 0]
            iv[0, 1, :] = hi[:, 0]
            return ForecastResult(pt.copy(), iv[:, :, 0] if single else iv, al)

        # Multi-step recursive forecast on a shallow state clone (zero mutation of self)
        order = np.argsort(np.asarray(al, dtype=np.float64))
        al_sorted = tuple(float(al[i]) for i in order)
        inv = np.empty_like(order)
        inv[order] = np.arange(A)

        pt_out = np.empty(h, dtype=np.float64)
        lo_out = np.empty((A, h), dtype=np.float64)
        hi_out = np.empty((A, h), dtype=np.float64)
        rev_pts: list[float] = []

        # Step 1 exact conformal interval; steps 2..h expand via horizon-scaled conformal spread
        lo1, hi1, pt1 = self._forecast_impl([], 1, al_sorted, record_hedge=False)
        pt_out[0] = pt1[0]
        lo_out[:, 0] = lo1[:, 0]
        hi_out[:, 0] = hi1[:, 0]
        rev_pts.append(float(pt1[0]))

        half_lo_1 = np.maximum(pt1[0] - lo1[:, 0], 0.0)
        half_hi_1 = np.maximum(hi1[:, 0] - pt1[0], 0.0)

        # Empirical horizon-growth ratio from training history (bounded by sqrt(k) baseline)
        hist = self._hist_tail
        d1 = float(np.mean(np.abs(np.diff(hist)))) if len(hist) >= 3 else 0.0

        for step in range(1, h):
            lo_k, hi_k, pt_k = self._forecast_impl(rev_pts, step + 1, al_sorted, record_hedge=False)
            p_cur = float(pt_k[step])
            pt_out[step] = p_cur
            rev_pts.append(p_cur)
            k_h = step + 1
            if d1 > 1e-12 and len(hist) >= k_h + 12:
                dk = float(np.mean(np.abs(hist[k_h:] - hist[:-k_h])))
                ratio = float(np.clip(dk / d1, 1.0, float(k_h)))
                scale_k = 0.5 * math.sqrt(float(k_h)) + 0.5 * ratio
            else:
                scale_k = math.sqrt(float(k_h))
            w_lo = np.maximum(p_cur - lo_k[:, step], half_lo_1 * scale_k)
            w_hi = np.maximum(hi_k[:, step] - p_cur, half_hi_1 * scale_k)
            lo_step = p_cur - w_lo
            hi_step = p_cur + w_hi
            if self._pos_floor:
                p_cur = max(p_cur, 0.0)
                pt_out[step] = p_cur
                lo_step = np.maximum(lo_step, 0.0)
                hi_step = np.maximum(hi_step, p_cur)
            lo_out[:, step] = np.maximum.accumulate(np.minimum(lo_step, p_cur))
            hi_out[:, step] = np.minimum.accumulate(np.maximum(hi_step, p_cur))

        lo_f = lo_out[inv]
        hi_f = hi_out[inv]
        iv = np.empty((h, 2, A), dtype=np.float64)
        iv[:, 0, :] = lo_f.T
        iv[:, 1, :] = hi_f.T
        return ForecastResult(pt_out, iv[:, :, 0] if single else iv, al)

    @property
    def n_experts_(self) -> int:
        """Number of active exponential smoothing experts selected on ``fit()``."""
        self._check()
        return len(self._experts)


# ----------------------------------------------------------- Individual ES replacers


class ConformalSES(ConformalAutoETS):
    """Conformal Simple Exponential Smoothing replacing SES / ETS(A,N,N) & ETS(M,N,N).

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "ses"

    def __init__(self, alpha: float = 0.1, enforce_positivity: bool = True) -> None:
        super().__init__(alpha=alpha, seasonal_period=1, enforce_positivity=enforce_positivity)


class ConformalHolt(ConformalAutoETS):
    """Conformal Holt linear-trend exponential smoothing replacing ETS(A,A,N) & ETS(M,A,N).

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "holt"

    def __init__(self, alpha: float = 0.1, enforce_positivity: bool = True) -> None:
        super().__init__(alpha=alpha, seasonal_period=1, enforce_positivity=enforce_positivity)


class ConformalDampedHolt(ConformalAutoETS):
    """Conformal damped-trend Holt smoothing replacing ETS(A,Ad,N) & ETS(M,Ad,N).

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "damped_holt"

    def __init__(self, alpha: float = 0.1, enforce_positivity: bool = True) -> None:
        super().__init__(alpha=alpha, seasonal_period=1, enforce_positivity=enforce_positivity)


class ConformalHoltWinters(ConformalAutoETS):
    """Conformal additive Holt-Winters smoothing replacing ETS(A,Ad,A).

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    seasonal_period : int, default=12
        Seasonal period ``m`` (e.g. ``12`` monthly, ``4`` quarterly, ``24`` hourly).
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "hw_add"

    def __init__(
        self,
        alpha: float = 0.1,
        seasonal_period: int = 12,
        enforce_positivity: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, seasonal_period=seasonal_period, enforce_positivity=enforce_positivity)


class ConformalMultHoltWinters(ConformalAutoETS):
    """Conformal multiplicative Holt-Winters smoothing replacing ETS(M,Ad,M).

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    seasonal_period : int, default=12
        Seasonal period ``m``.
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "hw_mult"

    def __init__(
        self,
        alpha: float = 0.1,
        seasonal_period: int = 12,
        enforce_positivity: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, seasonal_period=seasonal_period, enforce_positivity=enforce_positivity)


class ConformalSTLF(ConformalAutoETS):
    """Conformal STL decomposition + damped ETS replacing Hyndman ``stlf(method='ets')``.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    seasonal_period : int, default=12
        Seasonal period ``m``.
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "stlf"

    def __init__(
        self,
        alpha: float = 0.1,
        seasonal_period: int = 12,
        enforce_positivity: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, seasonal_period=seasonal_period, enforce_positivity=enforce_positivity)


class ConformalMSTL(ConformalAutoETS):
    """Conformal Multi-Seasonal-Trend decomposition + damped ETS (Bandara, Hyndman & Bergmeir 2021).

    Replaces Hyndman ``mstl()`` + ETS and ``statsforecast.MSTL`` with strictly
    causal sequential multi-seasonal decomposition (in both linear and log space)
    paired with damped-trend AR(1) ETS and local-volatility conformal intervals.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    seasonal_periods : tuple[int, ...] | list[int] | int | None, default=None
        One or more seasonal periods (e.g. ``(24, 168)`` for hourly daily+weekly
        or ``(7, 365)`` for daily). When ``None``, primary and super-seasonal
        periods are detected automatically via causal autocorrelation.
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "mstl"

    def __init__(
        self,
        alpha: float = 0.1,
        seasonal_periods: tuple[int, ...] | list[int] | int | None = None,
        enforce_positivity: bool = True,
    ) -> None:
        self.seasonal_periods = seasonal_periods
        m_primary = 1
        if isinstance(seasonal_periods, int):
            m_primary = max(1, int(seasonal_periods))
        elif seasonal_periods is not None:
            valid = sorted({int(p) for p in seasonal_periods if int(p) > 1})
            if valid:
                m_primary = valid[0]
        super().__init__(alpha=alpha, seasonal_period=m_primary, enforce_positivity=enforce_positivity)


class ConformalTheta(ConformalAutoETS):
    """Conformal Dynamic Theta smoothing replacing Hyndman-Billah (2003) / DOTM.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "theta"

    def __init__(self, alpha: float = 0.1, enforce_positivity: bool = True) -> None:
        super().__init__(alpha=alpha, seasonal_period=1, enforce_positivity=enforce_positivity)


class ConformalTBATS(ConformalAutoETS):
    """Conformal Fourier-harmonic TBATS replacing De Livera-Hyndman-Snyder (2011) TBATS.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    seasonal_period : int, default=24
        Primary seasonal period ``m`` (secondary super-seasonality is auto-detected).
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "tbats"

    def __init__(
        self,
        alpha: float = 0.1,
        seasonal_period: int = 24,
        enforce_positivity: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, seasonal_period=seasonal_period, enforce_positivity=enforce_positivity)


class ConformalTSB(ConformalAutoETS):
    """Conformal Teunter-Syntetos-Babai (2011) intermittent-demand exponential smoothing.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    enforce_positivity : bool, default=True
        Clamp forecasts and lower bounds at ``0.0`` for non-negative series.
    """

    _single_method = "tsb"

    def __init__(self, alpha: float = 0.1, enforce_positivity: bool = True) -> None:
        super().__init__(alpha=alpha, seasonal_period=1, enforce_positivity=enforce_positivity)
