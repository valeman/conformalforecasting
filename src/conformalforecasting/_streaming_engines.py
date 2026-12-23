"""Fast, strictly causal streaming conformal engines for ConformalAutoARIMA and ConformalAutoMFLES.

Pure NumPy with optional Numba JIT acceleration. Every expert produces strictly
causal 1-step-ahead out-of-sample residuals, standardized by causal local EWMA
volatility (or phase volatility), calibrated with finite-sample conformal
quantiles, and aggregated online via dual-scale pinball-loss Hedge with
MAD-winsorized quantiles, weighted-median blending, and zero-loss dominance gating.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from conformalforecasting.intermittent import _weighted_quantiles_nb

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
def _vol_standardize(e_arr, lam, winsor_k, z_clip, floor, n_pre=-1):
    """Strictly causal dual-timescale EWMA volatility standardization.

    Tracks a winsorized slow EWMA alongside a consecutive-shock gated fast EWMA:
    isolated 1-step spikes remain winsorized (zero stationary bloat), while
    persistent volatility or drift breaks (2+ consecutive shocks > 1.85*s_slow)
    engage the fast scale immediately and calm drops pull scale back smoothly.
    """
    n = len(e_arr)
    n_init = n if (n_pre <= 0 or n_pre > n) else n_pre
    z = np.empty(n, dtype=np.float64)
    s_arr = np.empty(n + 1, dtype=np.float64)
    k0 = min(n_init, 40)
    s0 = 0.0
    for i in range(k0):
        s0 += abs(e_arr[i])
    s_slow = max(s0 / max(k0, 1), floor)
    s_fast = s_slow
    s_eff = s_slow
    s_arr[0] = s_eff
    hi_streak = 0
    lo_streak = 0
    lam_fast = 0.38

    for i in range(n):
        sc = s_eff if s_eff > floor else floor
        v = e_arr[i] / sc
        if v > z_clip:
            v = z_clip
        elif v < -z_clip:
            v = -z_clip
        z[i] = v

        ae_raw = abs(e_arr[i])
        if ae_raw > 1.85 * s_slow:
            hi_streak += 1
        elif hi_streak > 0:
            hi_streak -= 1

        if ae_raw < 0.55 * s_slow:
            lo_streak += 1
        else:
            lo_streak = 0

        ar_s = ae_raw
        if winsor_k > 0.0 and ar_s > winsor_k * s_slow:
            ar_s = winsor_k * s_slow
        s_slow = max(lam * ar_s + (1.0 - lam) * s_slow, floor)

        ref_f = s_fast if s_fast > s_slow else s_slow
        cap_f = (7.0 if hi_streak >= 2 else 2.8) * ref_f
        ar_f = ae_raw if ae_raw < cap_f else cap_f
        s_fast = max(lam_fast * ar_f + (1.0 - lam_fast) * s_fast, floor)

        if hi_streak >= 2 and s_fast > s_slow:
            s_eff = s_fast
        elif lo_streak >= 6 and s_fast < 0.72 * s_slow:
            s_eff = 0.45 * s_slow + 0.55 * s_fast
        else:
            s_eff = s_slow
        s_arr[i + 1] = s_eff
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


# ----------------------------------------------------------- Conformal Quantile Rules

_RECENCY_W_CACHE: dict[tuple[int, float], np.ndarray] = {}
_RECENCY_UNW_CACHE: dict[tuple[bytes, float], np.ndarray] = {}


@_njit(cache=True, error_model="numpy")
def _conformal_quantiles_split_exact_nb(z, q_lv):
    n = len(z)
    m = len(q_lv)
    out = np.empty(m, dtype=np.float64)
    if n == 0:
        for i in range(m):
            out[i] = 0.0
        return out
    zs = np.sort(z)
    med = 0.5 * (zs[n // 2 - 1] + zs[n // 2]) if (n % 2 == 0) else zs[n // 2]
    for i in range(m):
        t = q_lv[i]
        if t > 0.5:
            k = int(math.ceil((n + 1) * t - 1e-12)) - 1
            if k < 0:
                k = 0
            elif k >= n:
                k = n - 1
            out[i] = zs[k]
        elif t < 0.5:
            k = int(math.floor((n + 1) * t + 1e-12)) - 1
            if k < 0:
                k = 0
            elif k >= n:
                k = n - 1
            out[i] = zs[k]
        else:
            out[i] = med
    return out


@_njit(cache=True, error_model="numpy")
def _conformal_quantiles_split_sym_nb(z, q_lv):
    n = len(z)
    m = len(q_lv)
    out = np.empty(m, dtype=np.float64)
    if n == 0:
        for i in range(m):
            out[i] = 0.0
        return out
    zs = np.sort(z)
    med = 0.5 * (zs[n // 2 - 1] + zs[n // 2]) if (n % 2 == 0) else zs[n // 2]
    az = np.empty(n, dtype=np.float64)
    for j in range(n):
        az[j] = abs(z[j] - med)
    az.sort()
    for i in range(m):
        t = q_lv[i]
        if abs(t - 0.5) < 1e-9:
            out[i] = med
        else:
            cov_lv = abs(2.0 * t - 1.0)
            k = int(math.ceil((n + 1) * cov_lv - 1e-12)) - 1
            if k < 0:
                k = 0
            elif k >= n:
                k = n - 1
            rad = az[k]
            out[i] = med + rad if t > 0.5 else med - rad
    return out


@_njit(cache=True, error_model="numpy")
def _tsb_1step_nb(full, p_d, z_d):
    n = len(full)
    yhat = np.empty(n, dtype=np.float64)
    for t in range(n):
        yhat[t] = p_d * z_d
        v = full[t]
        yt = v if np.isfinite(v) else 0.0
        if yt > 1e-12:
            p_d = 0.15 + 0.85 * p_d
            z_d = 0.15 * yt + 0.85 * z_d
        else:
            p_d *= 0.85
    return yhat


@_njit(cache=True, error_model="numpy")
def _hedge_weights_nb(S, cnt, S_sl, cnt_sl, prior, eta_v, dmix, pn):
    nq, K = S.shape
    W = np.empty((nq, K), dtype=np.float64)
    if K == 1:
        for q in range(nq):
            W[q, 0] = 1.0
        return W

    prior_sum = 0.0
    for k in range(K):
        prior_sum += prior[k]
    if prior_sum < 1e-12:
        prior_sum = 1e-12

    E = np.empty((nq, K), dtype=np.float64)
    E_sl = np.empty((nq, K), dtype=np.float64)
    pos = np.empty(nq, dtype=np.bool_)

    for q in range(nq):
        best_l = np.inf
        best_sl = np.inf
        for k in range(K):
            if cnt[q, k] > 0.0:
                c = cnt[q, k] if cnt[q, k] > 1e-12 else 1e-12
                ml = S[q, k] / c
                if ml < best_l:
                    best_l = ml
            if cnt_sl[q, k] > 0.0:
                cs = cnt_sl[q, k] if cnt_sl[q, k] > 1e-12 else 1e-12
                ms = S_sl[q, k] / cs
                if ms < best_sl:
                    best_sl = ms

        is_pos = np.isfinite(best_l) and (best_l > 0.0)
        pos[q] = is_pos
        is_pos_sl = np.isfinite(best_sl) and (best_sl > 0.0)
        for k in range(K):
            if cnt[q, k] > 0.0:
                c = cnt[q, k] if cnt[q, k] > 1e-12 else 1e-12
                ml = S[q, k] / c
                if is_pos:
                    E[q, k] = (ml - best_l) / best_l
                else:
                    E[q, k] = 0.0 if ml <= best_l else 1e6
            else:
                E[q, k] = np.nan

            if cnt_sl[q, k] > 0.0:
                cs = cnt_sl[q, k] if cnt_sl[q, k] > 1e-12 else 1e-12
                ms = S_sl[q, k] / cs
                if is_pos_sl:
                    E_sl[q, k] = (ms - best_sl) / best_sl
                else:
                    E_sl[q, k] = 0.0 if ms <= best_sl else 1e6
            else:
                E_sl[q, k] = np.nan

    # Pool lower quantiles (0..10), median (11), upper quantiles (12..22) — compute 3 groups once!
    g_starts = np.array([0, 11, 12], dtype=np.int64)
    g_ends = np.array([11, 12, nq], dtype=np.int64)
    wq_f = np.empty(K, dtype=np.float64)
    wq_s = np.empty(K, dtype=np.float64)
    cp_arr = np.empty(K, dtype=np.float64)
    row = np.empty(K, dtype=np.float64)

    for gi in range(3):
        gs = g_starts[gi]
        ge = g_ends[gi]
        if gs >= nq:
            continue
        if ge > nq:
            ge = nq

        all_pos = True
        for q in range(gs, ge):
            if not pos[q]:
                all_pos = False
                break

        sf = 0.0
        ss = 0.0
        for k in range(K):
            km = 0
            esum = 0.0
            csum = 0.0
            kms = 0
            essum = 0.0
            cssum = 0.0
            for q in range(gs, ge):
                ev = E[q, k]
                if np.isfinite(ev):
                    km += 1
                    esum += ev
                    csum += cnt[q, k]
                evs = E_sl[q, k]
                if np.isfinite(evs):
                    kms += 1
                    essum += evs
                    cssum += cnt_sl[q, k]

            if km > 0:
                ep = esum / km
                cp = csum / km
                cp_arr[k] = cp
                arg = eta_v * cp * ep
                if arg < 0.0:
                    arg = 0.0
                elif arg > 60.0:
                    arg = 60.0
                wf = math.exp(-arg)
                wq_f[k] = wf
                if np.isfinite(wf):
                    sf += wf
            else:
                cp_arr[k] = 0.0
                wq_f[k] = 0.0

            if kms > 0:
                eps = essum / kms
                cps = cssum / kms
                args = eta_v * cps * eps
                if args < 0.0:
                    args = 0.0
                elif args > 60.0:
                    args = 60.0
                ws = math.exp(-args)
                wq_s[k] = ws
                if np.isfinite(ws):
                    ss += ws
            else:
                wq_s[k] = 0.0

        sw = 0.0
        for k in range(K):
            if sf > 0.0 and ss > 0.0 and dmix > 0.0 and all_pos:
                val = (1.0 - dmix) * (wq_f[k] / sf) + dmix * (wq_s[k] / ss)
            elif sf > 0.0:
                val = wq_f[k] / sf
            else:
                val = prior[k] / prior_sum
            if pn > 0.0 and sf > 0.0:
                val = val * (prior[k] ** (pn / (pn + cp_arr[k])))
            row[k] = val
            if np.isfinite(val):
                sw += val

        if sw > 0.0:
            for k in range(K):
                rv = row[k]
                row[k] = (rv / sw) if np.isfinite(rv) else 0.0
        else:
            for k in range(K):
                row[k] = prior[k] / prior_sum

        for q in range(gs, ge):
            for k in range(K):
                W[q, k] = row[k]

    return W


@_njit(cache=True, error_model="numpy")
def _hedge_learn_batch_nb(S, cnt, S_sl, cnt_sl, Q_all, yw, qs, discount, discount_slow):
    nq, K, B = Q_all.shape
    for t in range(B):
        yt = yw[t]
        if not np.isfinite(yt):
            continue
        for q in range(nq):
            tau = qs[q]
            tau_m1 = tau - 1.0
            for k in range(K):
                S[q, k] *= discount
                cnt[q, k] *= discount
                S_sl[q, k] *= discount_slow
                cnt_sl[q, k] *= discount_slow
                d = yt - Q_all[q, k, t]
                loss = tau * d if d >= 0.0 else tau_m1 * d
                if np.isfinite(loss):
                    S[q, k] += loss
                    cnt[q, k] += 1.0
                    S_sl[q, k] += loss
                    cnt_sl[q, k] += 1.0


def _conformal_quantiles(
    z: np.ndarray,
    q_lv: np.ndarray,
    rule: str = "interp",
    rho: float = 0.995,
    tail_blend: float = 4.0,
) -> np.ndarray:
    """Compute finite conformal quantiles on causal standardized residuals."""
    n = z.size
    if n == 0:
        return np.zeros(len(q_lv), dtype=np.float64)
    if rule == "split_exact_capped":
        return _conformal_quantiles_split_exact_nb(z, q_lv)
    if rule == "interp":
        return np.quantile(z, q_lv)
    if rule == "split_sym":
        return _conformal_quantiles_split_sym_nb(z, q_lv)
    if rule == "recency_geb":
        q_unw = np.quantile(z, q_lv)
        if n < 20:
            return q_unw
        w_key = (n, rho)
        w_rec = _RECENCY_W_CACHE.get(w_key)
        if w_rec is None:
            w_rec = rho ** np.arange(n - 1, -1, -1, dtype=np.float64)
            if len(_RECENCY_W_CACHE) < 1024:
                _RECENCY_W_CACHE[w_key] = w_rec
        q_rec = _weighted_quantiles_nb(z.astype(np.float64, copy=False), w_rec, q_lv.astype(np.float64, copy=False))
        u_key = (q_lv.tobytes(), tail_blend)
        w_unw = _RECENCY_UNW_CACHE.get(u_key)
        if w_unw is None:
            tail_fac = 0.25 / np.maximum(q_lv * (1.0 - q_lv), 0.005)
            w_unw = np.clip((tail_blend * (tail_fac - 1.0)) / (10.0 + tail_blend * (tail_fac - 1.0)), 0.0, 0.95)
            if len(_RECENCY_UNW_CACHE) < 256:
                _RECENCY_UNW_CACHE[u_key] = w_unw
        return w_unw * q_unw + (1.0 - w_unw) * q_rec
    return np.quantile(z, q_lv)


# ----------------------------------------------------------- Numba ARIMA Kernels


@_njit(cache=True, error_model="numpy")
def _sarima_filter_1step_nb(y, m, d, D, phi1, th1, Th1, drift_alpha, huber_k, n_pre=-1):
    """Strictly causal 1-step SARIMA(1,d,1)(0,D,1)_m filter with optional adaptive EWMA drift."""
    n = len(y)
    n_init = n if (n_pre <= 0 or n_pre > n) else n_pre
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)
    eps = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    off = d + D * (m if m > 1 else 0)

    for t in range(n):
        if t < off:
            z[t] = 0.0
        elif d == 1 and D == 0:
            z[t] = y[t] - y[t - 1]
        elif d == 0 and D == 1 and m > 1:
            z[t] = y[t] - y[t - m]
        elif d == 1 and D == 1 and m > 1:
            z[t] = y[t] - y[t - 1] - y[t - m] + y[t - m - 1]
        else:
            z[t] = y[t]

    d0 = 0.0
    c_d = min(n_init, 30)
    for i in range(1, c_d):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(c_d - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    drift_ewma = 0.0
    st = max(off + 1, 1)
    loss = 0.0
    loss_n = 0
    t_warm = max(off + (m if D > 0 and m > 1 else 2), 6)

    for t in range(n):
        if t < st:
            mu = y[t - 1] if t > 0 else y[0]
            yhat[t] = mu
            eraw[t] = y[t] - mu
            continue

        zp = drift_ewma * (1.0 - phi1) if drift_alpha > 0.0 else 0.0
        if phi1 != 0.0 and t - 1 >= off:
            zp += phi1 * z[t - 1]
        if th1 != 0.0:
            zp += th1 * eps[t - 1]
        if D > 0 and m > 1 and Th1 != 0.0 and t >= m:
            zp += Th1 * eps[t - m]
            if th1 != 0.0 and t >= m + 1:
                zp += th1 * Th1 * eps[t - m - 1]

        if d == 0 and D == 0:
            mu = zp
        elif d == 1 and D == 0:
            mu = y[t - 1] + zp
        elif d == 0 and D == 1 and m > 1:
            mu = y[t - m] + zp
        else:
            mu = y[t - 1] + y[t - m] - y[t - m - 1] + zp

        if not np.isfinite(mu) or abs(mu) > 1e14:
            return yhat, eraw, 1e30, False

        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e
        if t >= t_warm:
            loss += e * e
            loss_n += 1

        e_c = e
        if huber_k > 0.0:
            cap = huber_k * max(sc_h, flr)
            if e_c > cap:
                e_c = cap
            elif e_c < -cap:
                e_c = -cap
        eps[t] = e_c

        if drift_alpha > 0.0 and t >= off:
            zt_c = z[t]
            if huber_k > 0.0:
                cap_d = huber_k * max(sc_h, flr)
                if zt_c - drift_ewma > cap_d:
                    zt_c = drift_ewma + cap_d
                elif zt_c - drift_ewma < -cap_d:
                    zt_c = drift_ewma - cap_d
            drift_ewma = drift_alpha * zt_c + (1.0 - drift_alpha) * drift_ewma

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw, loss / max(loss_n, 1), True


@_njit(cache=True, error_model="numpy")
def _fit_sarima_1step_css_nb(y, m, d, D, allow_ar, drift_alpha, huber_k):
    """Fast CSS grid + coordinate refinement for strictly stable 1-step SARIMA."""
    p_grid = np.array([-0.5, 0.0, 0.4, 0.8]) if allow_ar else np.array([0.0])
    t_grid = np.array([-0.85, -0.55, -0.25, 0.0, 0.3])
    T_grid = np.array([-0.80, -0.45, 0.0]) if (D > 0 and m > 1) else np.array([0.0])

    best_l = 1e30
    bp, bt, bT = 0.0, -0.3, 0.0
    found = False
    for ip in range(len(p_grid)):
        p = p_grid[ip]
        for it in range(len(t_grid)):
            th = t_grid[it]
            for iT in range(len(T_grid)):
                Th = T_grid[iT]
                _, _, lv, ok = _sarima_filter_1step_nb(y, m, d, D, p, th, Th, drift_alpha, huber_k)
                if ok and lv < best_l:
                    best_l = lv
                    bp, bt, bT = p, th, Th
                    found = True
    if not found:
        return 0.0, 0.0, 0.0, 1e30, False

    for step in (0.12, 0.05):
        if allow_ar:
            for dp in (-step, step):
                np_v = bp + dp
                if -0.92 <= np_v <= 0.94:
                    _, _, lv, ok = _sarima_filter_1step_nb(y, m, d, D, np_v, bt, bT, drift_alpha, huber_k)
                    if ok and lv < best_l:
                        best_l, bp = lv, np_v
        for dt in (-step, step):
            nt_v = bt + dt
            if -0.94 <= nt_v <= 0.90:
                _, _, lv, ok = _sarima_filter_1step_nb(y, m, d, D, bp, nt_v, bT, drift_alpha, huber_k)
                if ok and lv < best_l:
                    best_l, bt = lv, nt_v
        if D > 0 and m > 1:
            for dT in (-step, step):
                nT_v = bT + dT
                if -0.90 <= nT_v <= 0.85:
                    _, _, lv, ok = _sarima_filter_1step_nb(y, m, d, D, bp, bt, nT_v, drift_alpha, huber_k)
                    if ok and lv < best_l:
                        best_l, bT = lv, nT_v
    return bp, bt, bT, best_l, True


@_njit(cache=True, error_model="numpy")
def _rls_sar_1step_nb(y, lags, diff_d, lam_rls, ridge0, n_pre):
    """Strictly causal Leaky-SPD Online RLS AR(p)/SAR(p) in levels (d=0) or diffs (d=1).

    Guaranteed SPD covariance matrix (directional trace-bounded forgetting — zero windup!).
    Every single residual e[t] = y[t] - yhat[t] is 100% strictly out-of-sample.
    """
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)
    p_lags = len(lags)
    p = 1 + p_lags
    max_lag = 1
    for j in range(p_lags):
        if lags[j] > max_lag:
            max_lag = lags[j]

    z = np.zeros(n, dtype=np.float64)
    if diff_d == 1:
        for t in range(1, n):
            z[t] = y[t] - y[t - 1]
    else:
        for t in range(n):
            z[t] = y[t]

    mu0 = 0.0
    k_init = min(n_pre, max(20, max_lag + 4))
    for t in range(k_init):
        mu0 += z[t]
    mu0 /= max(k_init, 1)
    v0 = 0.0
    for t in range(k_init):
        dv = z[t] - mu0
        v0 += dv * dv
    sd0 = math.sqrt(v0 / max(k_init, 1))
    if sd0 < 1e-12:
        sd0 = 1.0

    p0_diag = np.empty(p, dtype=np.float64)
    p0_diag[0] = 5.0 / max(ridge0, 1e-4)
    for i in range(1, p):
        p0_diag[i] = 1.0 / max(ridge0, 1e-4)
    P = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        P[i, i] = p0_diag[i]
    w = np.zeros(p, dtype=np.float64)
    if diff_d == 0:
        w[0] = mu0
    x = np.empty(p, dtype=np.float64)
    Px = np.empty(p, dtype=np.float64)

    st = diff_d + max_lag
    d0 = 0.0
    for i in range(1, min(n_pre, 30)):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(min(n_pre, 30) - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)
    max_trace = 20.0 * float(np.sum(p0_diag))
    inv_lam = 1.0 / lam_rls

    for t in range(n):
        if t < st:
            mu = y[t - 1] if t > 0 else y[0]
            yhat[t] = mu
            eraw[t] = y[t] - mu
            continue

        x[0] = 1.0
        for j in range(p_lags):
            val = (z[t - lags[j]] - (0.0 if diff_d == 1 else mu0)) / sd0
            if val > 10.0:
                val = 10.0
            elif val < -10.0:
                val = -10.0
            x[1 + j] = val

        pz = 0.0
        for i in range(p):
            pz += w[i] * x[i]

        jcap = 12.0 * max(sc_h, sd0, flr)
        if diff_d == 1:
            if pz > jcap:
                pz = jcap
            elif pz < -jcap:
                pz = -jcap
            mu = y[t - 1] + pz
        else:
            if pz - y[t - 1] > jcap:
                pz = y[t - 1] + jcap
            elif pz - y[t - 1] < -jcap:
                pz = y[t - 1] - jcap
            mu = pz

        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e

        err_z = z[t] - pz
        cap = 5.0 * max(sc_h, flr)
        if err_z > cap:
            err_z = cap
        elif err_z < -cap:
            err_z = -cap

        denom = lam_rls
        for i in range(p):
            s = 0.0
            for j in range(p):
                s += P[i, j] * x[j]
            Px[i] = s
            denom += x[i] * s

        if denom > 1e-10 and np.isfinite(denom):
            inv_d = 1.0 / denom
            for i in range(p):
                w[i] += (Px[i] * inv_d) * err_z
            tr = 0.0
            for i in range(p):
                ki = Px[i] * inv_d
                for j in range(p):
                    P[i, j] = P[i, j] - ki * Px[j]
                tr += P[i, i]
            # Only apply exponential forgetting scale when trace is safely bounded (preserves exact SPD!)
            scale_f = inv_lam if tr * inv_lam < max_trace else 1.0
            if scale_f != 1.0:
                for i in range(p):
                    for j in range(p):
                        P[i, j] *= scale_f
            # Tiny diagonal ridge stabilizer keeps P strictly SPD
            for i in range(p):
                P[i, i] += 1e-8 * p0_diag[i]

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw


# ----------------------------------------------------------- Numba MFLES Streaming Kernels


@_njit(cache=True, error_model="numpy")
def _mfles_orthogonal_es_1step_nb(y, periods, K_arr, alpha, beta, phi, gamma_f, ar_phi, huber_k, n_pre=-1):
    """Pure MFLES-ES: Orthogonal Fourier multi-seasonality + Damped Local Linear Trend + Huber-ES + AR(1).

    Guaranteed unconditionally stable (orthogonal rotation matrices + damped trend + bounded AR).
    ZERO matrix inversion, ZERO covariance windup, ZERO global-regression trend lag!
    """
    n = len(y)
    n_init = n if (n_pre <= 0 or n_pre > n) else n_pre
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)

    n_harm = 0
    for i in range(len(periods)):
        if periods[i] >= 2 and K_arr[i] > 0:
            n_harm += K_arr[i]

    cos_w = np.empty(max(n_harm, 1), dtype=np.float64)
    sin_w = np.empty(max(n_harm, 1), dtype=np.float64)
    ih = 0
    for i in range(len(periods)):
        ms = float(periods[i])
        ks = K_arr[i]
        if ms >= 2.0 and ks > 0:
            for j in range(1, ks + 1):
                om = 2.0 * math.pi * float(j) / ms
                cos_w[ih] = math.cos(om)
                sin_w[ih] = math.sin(om)
                ih += 1

    k0 = min(n_init, 8)
    l = 0.0
    for i in range(k0):
        l += y[i]
    l /= max(k0, 1)
    b = (y[k0 - 1] - y[0]) / max(float(k0 - 1), 1.0) if (beta > 0.0 and k0 >= 2) else 0.0

    s_st = np.zeros(max(n_harm, 1), dtype=np.float64)
    s_star = np.zeros(max(n_harm, 1), dtype=np.float64)
    g_eff = gamma_f / max(float(n_harm), 1.0)

    d0 = 0.0
    c_d = min(n_init, 30)
    for i in range(1, c_d):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(c_d - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    d_err = 0.0
    loss = 0.0
    loss_n = 0
    t_warm = max(10, min(n // 4, 24))

    for t in range(n):
        lt = l + (phi * b if beta > 0.0 else 0.0)
        s_sum = 0.0
        for j in range(n_harm):
            s_sum += s_st[j]
        mu = lt + s_sum + ar_phi * d_err
        if not np.isfinite(mu) or abs(mu) > 1e14:
            return yhat, eraw, 1e30, False
        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e
        if t >= t_warm:
            loss += e * e
            loss_n += 1

        e_c = e
        if huber_k > 0.0:
            cap = huber_k * max(sc_h, flr)
            if e_c > cap:
                e_c = cap
            elif e_c < -cap:
                e_c = -cap

        l = lt + alpha * e_c
        if beta > 0.0:
            b = phi * b + beta * e_c
        d_err = ar_phi * d_err + (1.0 - alpha) * e_c

        for j in range(n_harm):
            sj = s_st[j] + g_eff * e_c
            sjs = s_star[j]
            cw = cos_w[j]
            sw = sin_w[j]
            s_st[j] = sj * cw + sjs * sw
            s_star[j] = -sj * sw + sjs * cw

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw, loss / max(loss_n, 1), True


@_njit(cache=True, error_model="numpy")
def _fit_mfles_es_1step_nb(y, periods, K_arr, use_trend, use_ar, huber_k):
    """Fast grid + refinement for orthogonal MFLES-ES (Fourier + Linear Trend + Huber-ES)."""
    a_grid = np.array([0.05, 0.18, 0.42, 0.72, 0.95])
    b_grid = np.array([0.02, 0.12]) if use_trend else np.array([0.0])
    p_grid = np.array([0.85, 0.96]) if use_trend else np.array([1.0])
    g_grid = np.array([0.08, 0.25]) if (len(periods) > 0 and periods[0] >= 2) else np.array([0.0])
    ar_grid = np.array([0.0, 0.35, 0.70]) if use_ar else np.array([0.0])

    best_l = 1e30
    ba, bb, bp, bg, bar = 0.2, 0.0, 1.0, 0.0, 0.0
    found = False
    for ia in range(len(a_grid)):
        a = a_grid[ia]
        for ib in range(len(b_grid)):
            b = b_grid[ib]
            if use_trend and b > a:
                continue
            for ip in range(len(p_grid)):
                p = p_grid[ip]
                for ig in range(len(g_grid)):
                    g = g_grid[ig]
                    for iar in range(len(ar_grid)):
                        ar = ar_grid[iar]
                        _, _, lv, ok = _mfles_orthogonal_es_1step_nb(y, periods, K_arr, a, b, p, g, ar, huber_k)
                        if ok and lv < best_l:
                            best_l = lv
                            ba, bb, bp, bg, bar = a, b, p, g, ar
                            found = True
    return ba, bb, bp, bg, bar, best_l, found


@_njit(cache=True, error_model="numpy")
def _mfles_diff_fourier_spd_nb(y, periods, K_arr, lam_rls, ridge0, n_pre):
    """Leaky-SPD Differenced Online Fourier + AR(3) MFLES (zero trend lag, guaranteed SPD!)."""
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)

    n_fou = 0
    for s in range(len(periods)):
        if periods[s] >= 2 and K_arr[s] > 0:
            n_fou += 2 * K_arr[s]
    ar_p = 3
    p = 1 + n_fou + ar_p

    omegas = np.empty(max(n_fou // 2, 1), dtype=np.float64)
    oi = 0
    for s in range(len(periods)):
        ms = float(periods[s])
        ks = K_arr[s]
        if ms >= 2.0 and ks > 0:
            for j in range(1, ks + 1):
                omegas[oi] = 2.0 * math.pi * float(j) / ms
                oi += 1
    n_om = oi

    dy = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        dy[t] = y[t] - y[t - 1]

    k_init = min(n_pre, 30)
    d0 = 0.0
    for i in range(1, k_init):
        d0 += abs(dy[i])
    sc_h = max(d0 / max(k_init - 1, 1), 1e-10)
    sd0 = max(sc_h * 1.253, 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    p0_diag = np.empty(p, dtype=np.float64)
    p0_diag[0] = 3.0 / max(ridge0, 1e-4)
    for i in range(1, p):
        p0_diag[i] = 1.0 / max(ridge0, 1e-4)
    P = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        P[i, i] = p0_diag[i]
    w = np.zeros(p, dtype=np.float64)
    x = np.empty(p, dtype=np.float64)
    Px = np.empty(p, dtype=np.float64)
    max_trace = 20.0 * float(np.sum(p0_diag))
    inv_lam = 1.0 / lam_rls
    st = ar_p + 2

    for t in range(n):
        if t < st:
            mu = y[t - 1] if t > 0 else y[0]
            yhat[t] = mu
            eraw[t] = y[t] - mu
            continue

        col = 0
        x[col] = 1.0
        col += 1
        tf = float(t)
        for j in range(n_om):
            ang = omegas[j] * tf
            x[col] = math.sin(ang)
            col += 1
            x[col] = math.cos(ang)
            col += 1
        for j in range(1, ar_p + 1):
            val = dy[t - j] / sd0
            if val > 8.0:
                val = 8.0
            elif val < -8.0:
                val = -8.0
            x[col] = val
            col += 1

        p_dy = 0.0
        for i in range(p):
            p_dy += w[i] * x[i]

        jcap = 10.0 * max(sc_h, flr)
        if p_dy > jcap:
            p_dy = jcap
        elif p_dy < -jcap:
            p_dy = -jcap

        mu = y[t - 1] + p_dy
        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e

        err = dy[t] - p_dy
        cap = 5.0 * max(sc_h, flr)
        if err > cap:
            err = cap
        elif err < -cap:
            err = -cap

        denom = lam_rls
        for i in range(p):
            s = 0.0
            for j in range(p):
                s += P[i, j] * x[j]
            Px[i] = s
            denom += x[i] * s

        if denom > 1e-10 and np.isfinite(denom):
            inv_d = 1.0 / denom
            for i in range(p):
                w[i] += (Px[i] * inv_d) * err
            tr = 0.0
            for i in range(p):
                ki = Px[i] * inv_d
                for j in range(p):
                    P[i, j] = P[i, j] - ki * Px[j]
                tr += P[i, i]
            scale_f = inv_lam if tr * inv_lam < max_trace else 1.0
            if scale_f != 1.0:
                for i in range(p):
                    for j in range(p):
                        P[i, j] *= scale_f
            for i in range(p):
                P[i, i] += 1e-8 * p0_diag[i]

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw


@_njit(cache=True, error_model="numpy")
def _mfles_level_fourier_spd_nb(y, periods, K_arr, ar_p, lam_rls, ridge0, n_pre):
    """Leaky-SPD Level Online Fourier + AR(p) MFLES (centered by running EWMA level so no trend drift!)."""
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)

    n_fou = 0
    for s in range(len(periods)):
        if periods[s] >= 2 and K_arr[s] > 0:
            n_fou += 2 * K_arr[s]
    p = 1 + n_fou + ar_p

    omegas = np.empty(max(n_fou // 2, 1), dtype=np.float64)
    oi = 0
    for s in range(len(periods)):
        ms = float(periods[s])
        ks = K_arr[s]
        if ms >= 2.0 and ks > 0:
            for j in range(1, ks + 1):
                omegas[oi] = 2.0 * math.pi * float(j) / ms
                oi += 1
    n_om = oi

    k_init = min(n_pre, 30)
    mu0 = 0.0
    for i in range(k_init):
        mu0 += y[i]
    mu0 /= max(k_init, 1)
    v0 = 0.0
    for i in range(k_init):
        dv = y[i] - mu0
        v0 += dv * dv
    sd0 = math.sqrt(v0 / max(k_init, 1))
    if sd0 < 1e-12:
        sd0 = 1.0
    d0 = 0.0
    for i in range(1, k_init):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(k_init - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    p0_diag = np.empty(p, dtype=np.float64)
    p0_diag[0] = 5.0 / max(ridge0, 1e-4)
    for i in range(1, p):
        p0_diag[i] = 1.0 / max(ridge0, 1e-4)
    P = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        P[i, i] = p0_diag[i]
    w = np.zeros(p, dtype=np.float64)
    w[0] = mu0
    x = np.empty(p, dtype=np.float64)
    Px = np.empty(p, dtype=np.float64)
    max_trace = 20.0 * float(np.sum(p0_diag))
    inv_lam = 1.0 / lam_rls
    st = max(ar_p + 1, 2)

    for t in range(n):
        if t < st:
            mu = y[t - 1] if t > 0 else y[0]
            yhat[t] = mu
            eraw[t] = y[t] - mu
            continue

        col = 0
        x[col] = 1.0
        col += 1
        tf = float(t)
        for j in range(n_om):
            ang = omegas[j] * tf
            x[col] = math.sin(ang)
            col += 1
            x[col] = math.cos(ang)
            col += 1
        for j in range(1, ar_p + 1):
            val = (y[t - j] - mu0) / sd0
            if val > 10.0:
                val = 10.0
            elif val < -10.0:
                val = -10.0
            x[col] = val
            col += 1

        mu = 0.0
        for i in range(p):
            mu += w[i] * x[i]

        jcap = 12.0 * max(sc_h, sd0, flr)
        if mu - y[t - 1] > jcap:
            mu = y[t - 1] + jcap
        elif mu - y[t - 1] < -jcap:
            mu = y[t - 1] - jcap

        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e

        cap = 5.0 * max(sc_h, flr)
        ec = cap if e > cap else (-cap if e < -cap else e)

        denom = lam_rls
        for i in range(p):
            s = 0.0
            for j in range(p):
                s += P[i, j] * x[j]
            Px[i] = s
            denom += x[i] * s

        if denom > 1e-10 and np.isfinite(denom):
            inv_d = 1.0 / denom
            for i in range(p):
                w[i] += (Px[i] * inv_d) * ec
            tr = 0.0
            for i in range(p):
                ki = Px[i] * inv_d
                for j in range(p):
                    P[i, j] = P[i, j] - ki * Px[j]
                tr += P[i, i]
            scale_f = inv_lam if tr * inv_lam < max_trace else 1.0
            if scale_f != 1.0:
                for i in range(p):
                    for j in range(p):
                        P[i, j] *= scale_f
            for i in range(p):
                P[i, i] += 1e-8 * p0_diag[i]

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw


@_njit(cache=True, error_model="numpy")
def _theta_1step_nb(y, m, sea_mode, theta, dynamic, alpha, phi, huber_k, ar_phi, n_pre=-1):
    """Strictly causal 1-step Fiorucci et al. (2016) STM/OTM/DSTM/DOTM with optional AR(1) error."""
    n = len(y)
    n_init = n if (n_pre <= 0 or n_pre > n) else n_pre
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)
    s_buf = np.zeros(max(m, 1), dtype=np.float64)

    k0 = min(n_init, max(m, 4))
    l0 = 0.0
    for i in range(k0):
        l0 += y[i]
    l0 /= max(k0, 1)

    if sea_mode == 1 and m > 1:
        k_cyc = 2 if n_init >= 2 * m else 1
        for j in range(m):
            acc = 0.0
            cnt = 0
            for c in range(k_cyc):
                idx_c = c * m + j
                if idx_c < n_init:
                    acc += y[idx_c]
                    cnt += 1
            s_buf[j] = (acc / cnt - l0) if cnt > 0 else 0.0
        sm = 0.0
        for j in range(m):
            sm += s_buf[j]
        sm /= m
        for j in range(m):
            s_buf[j] -= sm
    elif sea_mode == 2 and m > 1:
        l_safe = l0 if abs(l0) > 1e-8 else 1.0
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
            s_buf[j] = 1.0 if sea_mode == 2 else 0.0

    l_ses = l0
    sum_x = 0.0
    sum_y = 0.0
    sum_xy = 0.0
    sum_xx = 0.0
    B_t = 0.0
    gamma_s = 0.08
    drift_w = 1.0 - (1.0 / theta)
    one_m_a = 1.0 - alpha
    pow_a = 1.0
    prev_e = 0.0

    d0 = 0.0
    c_d = min(n_init, 30)
    for i in range(1, c_d):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(c_d - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    t_warm = max(2 * m, 12) if (sea_mode > 0 and m > 1) else 8
    loss = 0.0
    loss_n = 0

    for t in range(n):
        idx = t % m if m > 1 else 0
        s_t = s_buf[idx]
        base_lag = (1.0 - pow_a) / max(alpha, 1e-4)
        mu_des = l_ses + drift_w * B_t * base_lag * phi
        mu0 = mu_des if sea_mode == 0 else (mu_des + s_t if sea_mode == 1 else mu_des * s_t)
        mu = mu0 + ar_phi * prev_e
        if not np.isfinite(mu) or abs(mu) > 1e14:
            return yhat, eraw, 1e30, False

        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e
        if t >= t_warm:
            loss += e * e
            loss_n += 1

        e_raw0 = y[t] - mu0
        e_st = e_raw0
        if huber_k > 0.0:
            cap = huber_k * max(sc_h, flr)
            if e_st > cap:
                e_st = cap
            elif e_st < -cap:
                e_st = -cap
        prev_e = e_st
        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

        y_rob = mu0 + e_st
        if sea_mode == 0:
            y_des = y_rob
        elif sea_mode == 1:
            y_des = y_rob - s_t
            s_buf[idx] = s_t + gamma_s * e_st
        else:
            s_den = s_t if abs(s_t) > 1e-4 else 1e-4
            y_des = y_rob / s_den
            l_den = mu_des if abs(mu_des) > 1e-4 else 1e-4
            s_buf[idx] = min(15.0, max(0.08, s_t + gamma_s * (e_st / l_den)))
            if m > 1 and idx == m - 1:
                sm = 0.0
                for j in range(m):
                    sm += s_buf[j]
                sm /= m
                if 0.1 < sm < 10.0:
                    for j in range(m):
                        s_buf[j] /= sm

        if t == 0:
            l_ses = y_des
        else:
            l_ses = alpha * y_des + one_m_a * (l_ses + drift_w * B_t)
        pow_a *= one_m_a

        x_t = float(t)
        sum_x += x_t
        sum_y += y_des
        sum_xy += x_t * y_des
        sum_xx += x_t * x_t
        if t >= 3 and (dynamic or t <= t_warm):
            nt = float(t + 1)
            denom = nt * sum_xx - sum_x * sum_x
            if denom > 1e-9:
                B_new = (nt * sum_xy - sum_x * sum_y) / denom
                if np.isfinite(B_new):
                    B_t = B_new

    return yhat, eraw, loss / max(loss_n, 1), True


@_njit(cache=True, error_model="numpy")
def _fit_theta_1step_nb(y, m, sea_mode, dynamic, phi, huber_k, use_ar):
    """Fast grid + AR refinement for strictly causal 1-step Dynamic Optimized Theta."""
    a_grid = np.array([0.05, 0.18, 0.42, 0.72, 0.94])
    th_grid = np.array([1.25, 2.0, 3.5])
    best_l = 1e30
    ba, bth = 0.25, 2.0
    found = False
    for ia in range(len(a_grid)):
        for it in range(len(th_grid)):
            _, _, lv, ok = _theta_1step_nb(y, m, sea_mode, th_grid[it], dynamic, a_grid[ia], phi, huber_k, 0.0)
            if ok and lv < best_l:
                best_l = lv
                ba = a_grid[ia]
                bth = th_grid[it]
                found = True
    if not found:
        return 0.25, 2.0, 0.0, 1e30, False
    bar = 0.0
    if use_ar and len(y) >= 24:
        for cand_ar in (-0.4, 0.25, 0.55, 0.80):
            _, _, lv, ok = _theta_1step_nb(y, m, sea_mode, bth, dynamic, ba, phi, huber_k, cand_ar)
            if ok and lv < best_l * 0.995:
                best_l = lv
                bar = cand_ar
    return ba, bth, bar, best_l, True


# ----------------------------------------------------------- Shared Online Hedge Streaming Driver


class _StreamExpert:
    """One strictly causal 1-step streaming expert (ARIMA or MFLES family)."""

    def __init__(self, kind: str, q_rule: str = "split_exact_capped", max_hist: int = 650, z_win: int = 400, **cfg: Any) -> None:
        self.kind = kind
        self.q_rule = q_rule
        self.max_hist = int(max_hist)
        self.z_win = int(z_win)
        self.cfg = cfg
        self.cv_wis: float = np.nan
        self._hist_buf: np.ndarray = np.empty(self.max_hist + 128, dtype=np.float64)
        self._hist_len: int = 0
        self._params: Any = None
        self._active: bool = False

    @property
    def _hist(self) -> np.ndarray:
        return self._hist_buf[: self._hist_len]

    def fit(self, h: np.ndarray) -> bool:
        h_tail = np.asarray(h[-self.max_hist :], dtype=np.float64)
        n_p = len(h_tail)
        if n_p > len(self._hist_buf):
            self._hist_buf = np.empty(n_p + 128, dtype=np.float64)
        self._hist_buf[:n_p] = h_tail
        self._hist_len = n_p
        hc = self._hist_buf[:n_p]
        if n_p < 6:
            return False

        if self.kind == "sarima":
            m = int(self.cfg["m"])
            d = int(self.cfg["d"])
            D = int(self.cfg["D"])
            allow_ar = bool(self.cfg["allow_ar"])
            drift_a = float(self.cfg.get("drift_alpha", 0.0))
            huber_k = float(self.cfg.get("huber_k", 0.0))
            tf = str(self.cfg.get("transform", "none"))
            if D > 0 and (m <= 1 or n_p < 2 * m + 4):
                return False
            yw, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            bp, bt, bT, _, ok = _fit_sarima_1step_css_nb(yw, m if D > 0 else 1, d, D, allow_ar, drift_a, huber_k)
            if not ok:
                return False
            self._params = (m if D > 0 else 1, d, D, bp, bt, bT, drift_a, huber_k, tf, bounds)

        elif self.kind == "sarima_phase":
            m = int(self.cfg["m"])
            if m <= 1 or n_p < 2 * m + 4:
                return False
            bp, bt, bT, _, ok = _fit_sarima_1step_css_nb(hc, m, 1, 1, True, 0.0, 5.0)
            if not ok:
                return False
            self._params = (m, bp, bt, bT)

        elif self.kind == "rls_sar":
            lags = np.asarray(self.cfg["lags"], dtype=np.int64)
            diff_d = int(self.cfg["diff_d"])
            lam_rls = float(self.cfg["lam_rls"])
            ridge0 = float(self.cfg["ridge0"])
            tf = str(self.cfg.get("transform", "none"))
            max_l = int(np.max(lags)) if len(lags) else 1
            if n_p < max_l + diff_d + 10:
                return False
            _, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            self._params = (lags, diff_d, lam_rls, ridge0, tf, bounds)

        elif self.kind == "rw_vol":
            self._params = (float(self.cfg.get("lam_v", 0.12)),)

        elif self.kind == "sticky_rw":
            self._params = (int(self.cfg.get("win", 200)),)

        elif self.kind == "mfles_es":
            periods = np.asarray(self.cfg["periods"], dtype=np.int64)
            K_arr = np.asarray(self.cfg["K_arr"], dtype=np.int64)
            use_trend = bool(self.cfg["use_trend"])
            use_ar = bool(self.cfg["use_ar"])
            huber_k = float(self.cfg.get("huber_k", 5.0))
            tf = str(self.cfg.get("transform", "none"))
            yw, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            ba, bb, bp, bg, bar, _, ok = _fit_mfles_es_1step_nb(yw, periods, K_arr, use_trend, use_ar, huber_k)
            if not ok:
                return False
            self._params = (periods, K_arr, ba, bb, bp, bg, bar, huber_k, tf, bounds)

        elif self.kind == "mfles_es_phase":
            m = int(self.cfg["m"])
            if m <= 1 or n_p < 2 * m + 4:
                return False
            periods = np.array([m], dtype=np.int64)
            K_arr = np.array([min(4, m // 2)], dtype=np.int64)
            ba, bb, bp, bg, bar, _, ok = _fit_mfles_es_1step_nb(hc, periods, K_arr, True, True, 5.0)
            if not ok:
                return False
            self._params = (m, periods, K_arr, ba, bb, bp, bg, bar)

        elif self.kind == "level_mfles":
            periods = np.asarray(self.cfg["periods"], dtype=np.int64)
            K_arr = np.asarray(self.cfg["K_arr"], dtype=np.int64)
            ar_p = int(self.cfg["ar_p"])
            lam_rls = float(self.cfg["lam_rls"])
            ridge0 = float(self.cfg["ridge0"])
            tf = str(self.cfg.get("transform", "none"))
            if n_p < max(16, ar_p + 10):
                return False
            _, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            self._params = (periods, K_arr, ar_p, lam_rls, ridge0, tf, bounds)

        elif self.kind == "diff_mfles":
            periods = np.asarray(self.cfg["periods"], dtype=np.int64)
            K_arr = np.asarray(self.cfg["K_arr"], dtype=np.int64)
            lam_rls = float(self.cfg["lam_rls"])
            ridge0 = float(self.cfg["ridge0"])
            tf = str(self.cfg.get("transform", "none"))
            if n_p < 16:
                return False
            _, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            self._params = (periods, K_arr, lam_rls, ridge0, tf, bounds)

        elif self.kind == "theta_1step":
            m = int(self.cfg["m"])
            sea_mode = int(self.cfg["sea_mode"])
            dynamic = bool(self.cfg["dynamic"])
            phi = float(self.cfg["phi"])
            huber_k = float(self.cfg.get("huber_k", 0.0))
            use_ar = bool(self.cfg.get("use_ar", False))
            tf = str(self.cfg.get("transform", "none"))
            if sea_mode > 0 and (m <= 1 or n_p < 2 * m + 4):
                return False
            if sea_mode == 2 and float(np.min(hc)) <= 0.0:
                return False
            yw, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            ba, bth, bar, _, ok = _fit_theta_1step_nb(yw, m if sea_mode > 0 else 1, sea_mode, dynamic, phi, huber_k, use_ar)
            if not ok:
                return False
            self._params = (m if sea_mode > 0 else 1, sea_mode, bth, dynamic, ba, phi, huber_k, bar, tf, bounds)

        elif self.kind == "theta_phase":
            m = int(self.cfg["m"])
            if m <= 1 or n_p < 2 * m + 4:
                return False
            ba, bth, bar, _, ok = _fit_theta_1step_nb(hc, m, 1, True, 0.92, 5.0, True)
            if not ok:
                return False
            self._params = (m, bth, ba, bar)

        elif self.kind == "ces_1step":
            m = int(self.cfg["m"])
            sea_code = int(self.cfg["sea_code"])
            variant = int(self.cfg["variant"])
            huber_k = float(self.cfg.get("huber_k", 5.0))
            use_ar = bool(self.cfg.get("use_ar", True))
            tf = str(self.cfg.get("transform", "none"))
            if sea_code > 0 and (m <= 1 or n_p < (3 * m if sea_code == 3 else 2 * m) + 4):
                return False
            yw, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            ba0, ba1, bb0, bb1, bar, _, ok = _fit_ces_1step_nb(
                yw, m if sea_code > 0 else 1, sea_code, variant, huber_k, use_ar
            )
            if not ok:
                return False
            self._params = (m if sea_code > 0 else 1, sea_code, variant, ba0, ba1, bb0, bb1, huber_k, bar, tf, bounds)

        elif self.kind == "ces_phase":
            m = int(self.cfg["m"])
            sea_code = int(self.cfg.get("sea_code", 2))
            if m <= 1 or n_p < 2 * m + 4:
                return False
            ba0, ba1, bb0, bb1, bar, _, ok = _fit_ces_1step_nb(hc, m, sea_code, 0, 5.0, True)
            if not ok:
                return False
            self._params = (m, sea_code, ba0, ba1, bb0, bb1, bar)

        elif self.kind == "tsb":
            if float(np.min(hc)) < 0.0:
                return False
            zf = float(np.mean(hc <= 1e-12))
            if zf < 0.08 or zf > 0.995:
                return False
            self._params = (zf,)

        else:
            return False

        self._active = True
        self._compute_cv(hc)
        return True

    @staticmethod
    def _transform_fit(h: np.ndarray, tf: str) -> tuple[np.ndarray, tuple[float, float], bool]:
        if tf == "log":
            if float(np.min(h)) <= 0.0:
                return h, (0.0, 0.0), False
            lh = np.log(h)
            if float(np.max(lh) - np.min(lh)) > 12.0:
                return h, (0.0, 0.0), False
            return lh, (float(np.min(lh)) - 3.0, float(np.max(lh)) + 3.0), True
        if tf == "sqrt":
            if float(np.min(h)) < 0.0:
                return h, (0.0, 0.0), False
            return 2.0 * (np.sqrt(np.maximum(h, 0.0)) - 1.0), (0.0, 0.0), True
        return h, (0.0, 0.0), True

    @staticmethod
    def _apply_tf(arr: np.ndarray, tf: str) -> np.ndarray:
        if tf == "log":
            return np.log(np.maximum(arr, 1e-9))
        if tf == "sqrt":
            return 2.0 * (np.sqrt(np.maximum(arr, 0.0)) - 1.0)
        return arr

    @staticmethod
    def _invert_tf(lo: np.ndarray, hi: np.ndarray, pt: np.ndarray, tf: str, bounds: tuple[float, float]):
        if tf == "log":
            return (
                np.exp(np.clip(lo, bounds[0], bounds[1])),
                np.exp(np.clip(hi, bounds[0], bounds[1])),
                np.exp(np.clip(pt, bounds[0], bounds[1])),
            )
        if tf == "sqrt":
            return (
                np.maximum(0.0, 0.5 * lo + 1.0) ** 2,
                np.maximum(0.0, 0.5 * hi + 1.0) ** 2,
                np.maximum(0.0, 0.5 * pt + 1.0) ** 2,
            )
        return lo, hi, pt

    def _run_on(
        self,
        y_pre: np.ndarray,
        rev_in_batch: list[float],
        B: int,
        alphas: np.ndarray,
        q_lv: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        A = len(alphas)
        n_p = len(y_pre)
        if q_lv is None:
            q_lv = np.empty(2 * A + 1, dtype=np.float64)
            half_a = 0.5 * alphas
            q_lv[:A] = half_a
            q_lv[A : 2 * A] = 1.0 - half_a
            q_lv[2 * A] = 0.5
        y_pad = np.empty(B, dtype=np.float64)
        n_rev = len(rev_in_batch)
        if B == 1 and n_rev == 0:
            y_pad[0] = y_pre[-1]
        else:
            for j in range(B):
                if j < n_rev:
                    y_pad[j] = rev_in_batch[j]
                else:
                    y_pad[j] = y_pad[j - 1] if j > 0 else float(y_pre[-1])

        lam_v = 0.15 if n_p < 200 else 0.10

        if self.kind == "sarima":
            m, d, D, bp, bt, bT, drift_a, hk, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw, _, _ = _sarima_filter_1step_nb(full, m, d, D, bp, bt, bT, drift_a, hk, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            st_i = min(n_p - 4, max(d + (2 * m if D > 0 and m > 1 else 0) + 2, 4)) if n_p > 8 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-self.z_win:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "sarima_phase":
            m, bp, bt, bT = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat, eraw, _, _ = _sarima_filter_1step_nb(full, m, 1, 1, bp, bt, bT, 0.0, 5.0, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            g_sc = max(float(np.mean(np.abs(eraw[m:n_p]))), flr) if n_p > m else flr
            ph_sc = np.full(m, g_sc)
            for ph in range(m):
                vals = np.abs(eraw[m + ph : n_p : m])
                if len(vals) >= 2:
                    ph_sc[ph] = max(0.7 * float(np.mean(vals[: min(6, len(vals))])) + 0.3 * g_sc, flr)
            z_all, s_all = _phase_vol_loop_nb(eraw, m, flr, ph_sc)
            qv = _conformal_quantiles(z_all[m:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "rls_sar":
            lags, diff_d, lam_rls, ridge0, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw = _rls_sar_1step_nb(full, lags, diff_d, lam_rls, ridge0, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            max_l = int(np.max(lags)) + diff_d + 4
            st_i = min(n_p - 4, max_l) if n_p > 8 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-self.z_win:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "rw_vol":
            (lv_rw,) = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat = np.empty(len(full), dtype=np.float64)
            yhat[0] = full[0]
            yhat[1:] = full[:-1]
            eraw = full - yhat
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            z_all, s_all = _vol_standardize(eraw[1:], lv_rw, 4.0, 20.0, flr, max(n_p - 1, 1))
            qv = _conformal_quantiles(z_all[: max(n_p - 1, 1)][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p - 1 : n_p - 1 + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "sticky_rw":
            (win,) = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat = np.empty(len(full), dtype=np.float64)
            yhat[0] = full[0]
            yhat[1:] = full[:-1]
            eraw = full - yhat
            k_flat = min(16, n_p)
            if k_flat >= 6 and float(np.ptp(y_pre[-k_flat:])) <= 1e-12 * max(float(np.max(np.abs(y_pre))), 1.0):
                mu_b = yhat[n_p : n_p + B]
                return np.tile(mu_b, (A, 1)), np.tile(mu_b, (A, 1)), mu_b.copy()
            diffs_pre = eraw[1:n_p][-win:]
            qv = _conformal_quantiles(diffs_pre, q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None],
                mu_b[None, :] + qv[A : 2 * A, None],
                mu_b + float(qv[2 * A]),
            )

        if self.kind == "mfles_es":
            periods, K_arr, ba, bb, bp, bg, bar, hk, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw, _, _ = _mfles_orthogonal_es_1step_nb(full, periods, K_arr, ba, bb, bp, bg, bar, hk, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            st_i = min(n_p - 2, 6) if n_p > 8 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "mfles_es_phase":
            m, periods, K_arr, ba, bb, bp, bg, bar = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat, eraw, _, _ = _mfles_orthogonal_es_1step_nb(full, periods, K_arr, ba, bb, bp, bg, bar, 5.0, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            g_sc = max(float(np.mean(np.abs(eraw[m:n_p]))), flr) if n_p > m else flr
            ph_sc = np.full(m, g_sc)
            for ph in range(m):
                vals = np.abs(eraw[m + ph : n_p : m])
                if len(vals) >= 2:
                    ph_sc[ph] = max(0.7 * float(np.mean(vals[: min(6, len(vals))])) + 0.3 * g_sc, flr)
            z_all, s_all = _phase_vol_loop_nb(eraw, m, flr, ph_sc)
            qv = _conformal_quantiles(z_all[m:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "level_mfles":
            periods, K_arr, ar_p, lam_rls, ridge0, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw = _mfles_level_fourier_spd_nb(full, periods, K_arr, ar_p, lam_rls, ridge0, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            st_i = min(n_p - 4, max(ar_p + 6, 10)) if n_p > 12 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "diff_mfles":
            periods, K_arr, lam_rls, ridge0, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw = _mfles_diff_fourier_spd_nb(full, periods, K_arr, lam_rls, ridge0, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            st_i = min(n_p - 4, 10) if n_p > 12 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "theta_1step":
            m, sea_mode, bth, dyn, ba, phi, hk, bar, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw, _, _ = _theta_1step_nb(full, m, sea_mode, bth, dyn, ba, phi, hk, bar, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            st_i = min(n_p - 4, max(2 * m if (sea_mode > 0 and m > 1) else 6, 6)) if n_p > 10 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "theta_phase":
            m, bth, ba, bar = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat, eraw, _, _ = _theta_1step_nb(full, m, 1, bth, True, ba, 0.92, 5.0, bar, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            g_sc = max(float(np.mean(np.abs(eraw[m:n_p]))), flr) if n_p > m else flr
            ph_sc = np.full(m, g_sc)
            for ph in range(m):
                vals = np.abs(eraw[m + ph : n_p : m])
                if len(vals) >= 2:
                    ph_sc[ph] = max(0.7 * float(np.mean(vals[: min(6, len(vals))])) + 0.3 * g_sc, flr)
            z_all, s_all = _phase_vol_loop_nb(eraw, m, flr, ph_sc)
            qv = _conformal_quantiles(z_all[m:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "ces_1step":
            m, sea_code, variant, ba0, ba1, bb0, bb1, huber_k, bar, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw, _, _ = _ces_1step_nb(full, m, sea_code, variant, ba0, ba1, bb0, bb1, huber_k, bar, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr, n_p)
            st_i = min(n_p - 4, max(2 * m if (sea_code > 0 and m > 1) else 8, 8)) if n_p > 12 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "ces_phase":
            m, sea_code, ba0, ba1, bb0, bb1, bar = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat, eraw, _, _ = _ces_1step_nb(full, m, sea_code, 0, ba0, ba1, bb0, bb1, 5.0, bar, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            g_sc = max(float(np.mean(np.abs(eraw[m:n_p]))), flr) if n_p > m else flr
            ph_sc = np.full(m, g_sc)
            for ph in range(m):
                vals = np.abs(eraw[m + ph : n_p : m])
                if len(vals) >= 2:
                    ph_sc[ph] = max(0.7 * float(np.mean(vals[: min(6, len(vals))])) + 0.3 * g_sc, flr)
            z_all, s_all = _phase_vol_loop_nb(eraw, m, flr, ph_sc)
            qv = _conformal_quantiles(z_all[m:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        # tsb
        (zf,) = self._params
        full = np.concatenate([y_pre, y_pad])
        p_d = max(0.01, 1.0 - zf)
        pos_h = y_pre[y_pre > 1e-12]
        z_d = float(np.mean(pos_h)) if len(pos_h) else 0.0
        yhat = _tsb_1step_nb(full, p_d, z_d)
        eraw = full - yhat
        qv_e = _conformal_quantiles(eraw[:n_p][-400:], q_lv, self.q_rule)
        qv_y = _conformal_quantiles(y_pre[-400:], q_lv, self.q_rule)
        mu_b = yhat[n_p : n_p + B]
        lo = np.maximum(0.0, 0.5 * (mu_b[None, :] + qv_e[:A, None]) + 0.5 * qv_y[:A, None])
        hi = np.maximum(lo, 0.5 * (mu_b[None, :] + qv_e[A : 2 * A, None]) + 0.5 * qv_y[A : 2 * A, None])
        pt = np.maximum(0.0, 0.5 * mu_b + 0.5 * float(qv_y[2 * A]))
        return lo, hi, pt

    def _compute_cv(self, h: np.ndarray) -> None:
        if len(h) < 12:
            self.cv_wis = np.nan
            return
        kv = int(min(18, max(4, len(h) // 4)))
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
        q_lv: np.ndarray | None = None,
    ):
        lo, hi, pt = self._run_on(self._hist_buf[: self._hist_len], rev_in_batch, B, alphas, q_lv=q_lv)
        lo = np.sort(lo, axis=0)
        hi = np.sort(hi, axis=0)[::-1]
        return lo, hi, pt

    def update_batch(self, y_new: np.ndarray) -> None:
        arr = np.asarray(y_new, dtype=np.float64)
        n_add = arr.size
        if n_add == 0:
            return
        if n_add == 1:
            v = float(arr.flat[0])
            if np.isfinite(v):
                if self._hist_len >= len(self._hist_buf):
                    new_buf = np.empty(self._hist_len + 128, dtype=np.float64)
                    new_buf[: self._hist_len] = self._hist_buf[: self._hist_len]
                    self._hist_buf = new_buf
                self._hist_buf[self._hist_len] = v
                self._hist_len += 1
        else:
            fin = arr[np.isfinite(arr)]
            m = fin.size
            if m > 0:
                need = self._hist_len + m
                if need > len(self._hist_buf):
                    new_buf = np.empty(max(need + 128, self.max_hist + 128), dtype=np.float64)
                    new_buf[: self._hist_len] = self._hist_buf[: self._hist_len]
                    self._hist_buf = new_buf
                self._hist_buf[self._hist_len : need] = fin
                self._hist_len = need
        if self._hist_len > self.max_hist + 100:
            self._hist_buf[: self.max_hist] = self._hist_buf[self._hist_len - self.max_hist : self._hist_len]
            self._hist_len = self.max_hist


class _OnlineConformalHedge:
    """Exact dual-scale cumulative relative-excess pinball Hedge with CV prior & Q_all batch cache."""

    _HEDGE_ALPHAS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)

    def __init__(
        self,
        discount: float = 0.85,
        discount_slow: float = 0.985,
        discount_mix: float = 0.35,
        eta: float = 1.5,
        wmed_blend: float = 0.25,
        winsor_k: float = 4.0,
        prior_n: float = 8.0,
        hist_cv_eta: float = 2.5,
        q_rule: str = "recency_geb",
        regime_adapt: bool = False,
        pid_kp: float = 0.14,
        pid_ki: float = 0.05,
        pid_revert: float = 0.95,
    ) -> None:
        self.discount = float(discount)
        self.discount_slow = float(discount_slow)
        self.discount_mix = float(discount_mix)
        self.eta = float(eta)
        self.wmed_blend = float(wmed_blend)
        self.winsor_k = float(winsor_k)
        self.prior_n = float(prior_n)
        self.hist_cv_eta = float(hist_cv_eta)
        self.q_rule = str(q_rule)
        self.regime_adapt = bool(regime_adapt)
        self.pid_kp = float(pid_kp)
        self.pid_ki = float(pid_ki)
        self.pid_revert = float(pid_revert)
        self._experts: list[_StreamExpert] = []
        self._S: np.ndarray | None = None
        self._cnt: np.ndarray | None = None
        self._S_sl: np.ndarray | None = None
        self._cnt_sl: np.ndarray | None = None
        self._prior: np.ndarray | None = None
        self._q_grid: np.ndarray | None = None
        self._nonneg_hist: bool = False
        self._scale_mag: float = 1.0
        self._is_rescaled: bool = False
        self._hist_tail: float = 0.0
        self._const_val: float | None = None
        self._last_cache: tuple[Any, np.ndarray, np.ndarray] | None = None
        self._pid_state: dict[float, tuple[float, float, float, float]] = {}
        self._last_pid_raw: tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool] | None = None
        self._alpha_meta_cache: dict[tuple[float, ...], tuple[Any, ...]] = {}

    def fit_experts(self, y_raw: np.ndarray, experts: list[_StreamExpert]) -> "_OnlineConformalHedge":
        y = np.asarray(y_raw, dtype=np.float64).ravel()
        self._nonneg_hist = bool(y.size > 0 and float(np.min(y)) >= 0.0)
        s_mag = float(np.max(np.abs(y))) if y.size else 1.0
        self._is_rescaled = s_mag > 1e5 or (0.0 < s_mag < 1e-2)
        self._scale_mag = s_mag if self._is_rescaled else 1.0
        yw = y / self._scale_mag if self._is_rescaled else y
        self._hist_tail = float(yw[-1]) if yw.size else 0.0
        self._const_val = (
            float(yw[-1])
            if (len(yw) >= 10 and float(np.max(np.abs(np.diff(yw[-min(len(yw), 200):])))) <= 1e-12)
            else None
        )

        max_e = max((ex.max_hist for ex in experts), default=650)
        y_fit = yw[-max_e:] if len(yw) > max_e else yw

        active: list[_StreamExpert] = []
        for ex in experts:
            try:
                if ex.fit(y_fit):
                    active.append(ex)
            except Exception:
                continue
        if not active:
            fb = _StreamExpert("sticky_rw", q_rule=self.q_rule, win=200)
            fb.fit(y_fit)
            active.append(fb)
        self._experts = active

        K = len(active)
        self._q_grid = np.array(
            [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
             0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99],
            dtype=np.float64,
        )
        nq = len(self._q_grid)
        self._S = np.zeros((nq, K), dtype=np.float64)
        self._cnt = np.zeros((nq, K), dtype=np.float64)
        self._S_sl = np.zeros((nq, K), dtype=np.float64)
        self._cnt_sl = np.zeros((nq, K), dtype=np.float64)

        prior = np.ones(K, dtype=np.float64)
        cvs = np.array([e.cv_wis for e in active], dtype=np.float64)
        fin = np.isfinite(cvs) & (cvs >= 0.0)
        if np.any(fin):
            best_cv = max(float(np.min(cvs[fin])), 1e-9)
            for ki in range(K):
                if fin[ki]:
                    prior[ki] = math.exp(-self.hist_cv_eta * min(3.0, max(0.0, (cvs[ki] - best_cv) / best_cv)))
                else:
                    prior[ki] = 0.25
        self._prior = prior
        self._last_cache = None
        self._pid_state = {}
        self._last_pid_raw = None
        self._alpha_meta_cache = {}
        return self

    def _apply_split_pid_batch(
        self,
        lo_raw: np.ndarray,
        hi_raw: np.ndarray,
        pt: np.ndarray,
        al_arr: np.ndarray,
        y_obs: np.ndarray | None,
        nonneg: bool,
        commit: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal zero-drift split-tail Conformal-PID scaling per alpha."""
        B, A = lo_raw.shape
        keys = [round(float(a), 6) for a in al_arr]
        log_lo = np.empty(A, dtype=np.float64)
        log_hi = np.empty(A, dtype=np.float64)
        int_lo = np.empty(A, dtype=np.float64)
        int_hi = np.empty(A, dtype=np.float64)
        for j, k in enumerate(keys):
            ll, lh, il, ih = self._pid_state.get(k, (0.0, 0.0, 0.0, 0.0))
            log_lo[j], log_hi[j], int_lo[j], int_hi[j] = ll, lh, il, ih

        half_a = 0.5 * al_arr
        order_a = np.argsort(al_arr)
        inv_order = np.empty_like(order_a)
        inv_order[order_a] = np.arange(A)

        out_lo = np.empty((B, A), dtype=np.float64)
        out_hi = np.empty((B, A), dtype=np.float64)
        n_obs = 0 if y_obs is None else len(y_obs)

        for t in range(B):
            pt_t = float(pt[t])
            w_lo = np.maximum(pt_t - lo_raw[t], 0.0)
            w_hi = np.maximum(hi_raw[t] - pt_t, 0.0)
            m_lo = np.exp(np.clip(log_lo, -0.45, 0.95))
            m_hi = np.exp(np.clip(log_hi, -0.45, 0.95))

            lo_t = pt_t - m_lo * w_lo
            hi_t = pt_t + m_hi * w_hi
            if nonneg:
                lo_t = np.maximum(lo_t, 0.0)
                hi_t = np.maximum(hi_t, 0.0)

            lo_s = np.maximum.accumulate(np.minimum(lo_t[order_a], pt_t))
            hi_s = np.minimum.accumulate(np.maximum(hi_t[order_a], pt_t))
            lo_t = lo_s[inv_order]
            hi_t = hi_s[inv_order]
            out_lo[t] = lo_t
            out_hi[t] = hi_t

            if t < n_obs:
                yt = float(y_obs[t])
                if np.isfinite(yt):
                    miss_lo = (yt < lo_t).astype(np.float64)
                    miss_hi = (yt > hi_t).astype(np.float64)
                    e_lo = miss_lo - half_a
                    e_hi = miss_hi - half_a
                    int_lo = 0.85 * int_lo + 0.15 * e_lo
                    int_hi = 0.85 * int_hi + 0.15 * e_hi
                    log_lo = np.clip(self.pid_revert * log_lo + self.pid_kp * e_lo + self.pid_ki * int_lo, -0.45, 0.95)
                    log_hi = np.clip(self.pid_revert * log_hi + self.pid_kp * e_hi + self.pid_ki * int_hi, -0.45, 0.95)

        if commit:
            for j, k in enumerate(keys):
                self._pid_state[k] = (float(log_lo[j]), float(log_hi[j]), float(int_lo[j]), float(int_hi[j]))
        return out_lo, out_hi

    def _weights(self) -> np.ndarray:
        return _hedge_weights_nb(
            self._S,
            self._cnt,
            self._S_sl,
            self._cnt_sl,
            self._prior,
            self.eta,
            self.discount_mix,
            self.prior_n,
        )

    def _get_alpha_meta(self, alphas_key: tuple[float, ...]):
        meta = self._alpha_meta_cache.get(alphas_key)
        if meta is not None:
            return meta
        al_arr = np.asarray(alphas_key, dtype=np.float64)
        A = len(al_arr)
        q_set = {0.5}
        for a in alphas_key:
            q_set.add(round(0.5 * a, 10))
            q_set.add(round(1.0 - 0.5 * a, 10))
        qs = np.array(sorted(q_set), dtype=np.float64)
        pairs = []
        lo_pos = np.empty(A, dtype=np.int64)
        hi_pos = np.empty(A, dtype=np.int64)
        for j, a in enumerate(al_arr):
            li = int(np.argmin(np.abs(qs - 0.5 * a)))
            ui = int(np.argmin(np.abs(qs - (1.0 - 0.5 * a))))
            pairs.append((li, ui))
            lo_pos[j] = li
            hi_pos[j] = ui
        med_i = int(np.argmin(np.abs(qs - 0.5)))
        q_lv = np.empty(2 * A + 1, dtype=np.float64)
        q_lv[:A] = 0.5 * al_arr
        q_lv[A : 2 * A] = 1.0 - 0.5 * al_arr
        q_lv[2 * A] = 0.5
        q_idx = np.array([int(np.argmin(np.abs(self._q_grid - q))) for q in qs], dtype=np.int64)
        is_std_grid = bool(len(qs) == len(self._q_grid) and float(np.max(np.abs(qs - self._q_grid))) < 1e-9)
        is_exact_grid_idx = bool(is_std_grid and np.array_equal(q_idx, np.arange(len(self._q_grid), dtype=np.int64)))
        order_a = np.argsort(al_arr)
        is_sorted_a = bool(np.all(order_a == np.arange(A)))
        meta = (al_arr, qs, pairs, lo_pos, hi_pos, med_i, q_idx, q_lv, is_sorted_a, is_std_grid, is_exact_grid_idx)
        self._alpha_meta_cache[alphas_key] = meta
        return meta

    def _collect_Q(self, rev_in_batch: list[float], B: int, alphas: np.ndarray, meta=None):
        if meta is None:
            alphas_key = tuple(float(a) for a in alphas)
            meta = self._get_alpha_meta(alphas_key)
        al_arr, qs, pairs, lo_pos, hi_pos, med_i, _, q_lv, _, _, _ = meta
        nq = len(qs)
        K = len(self._experts)
        Q_all = np.empty((nq, K, B), dtype=np.float64)

        for k, ex in enumerate(self._experts):
            try:
                lo_k, hi_k, pt_k = ex.predict_batch(rev_in_batch, B, al_arr, q_lv=q_lv)
                Q_all[med_i, k, :] = pt_k
                Q_all[lo_pos, k, :] = lo_k
                Q_all[hi_pos, k, :] = hi_k
            except Exception:
                Q_all[:, k, :] = self._hist_tail
        return qs, Q_all, pairs, med_i

    def forecast_batch(self, prefix: np.ndarray, alphas: tuple[float, ...], nonnegative: bool = False):
        B = len(prefix)
        A = len(alphas)
        rev = [float(v) / self._scale_mag for v in prefix[:-1]] if B > 1 else []
        if self._const_val is not None:
            if all(abs(v - self._const_val) <= 1e-12 for v in rev):
                cv = self._const_val * self._scale_mag
                if nonnegative or self._nonneg_hist:
                    cv = max(cv, 0.0)
                self._last_cache = None
                return np.full((B, A), cv), np.full((B, A), cv), np.full(B, cv)

        alphas_key = alphas if isinstance(alphas, tuple) else tuple(float(a) for a in alphas)
        meta = self._get_alpha_meta(alphas_key)
        al_arr, qs, pairs, lo_pos, hi_pos, med_i, q_idx, _, is_sorted_a, is_std_grid, is_exact_grid_idx = meta
        qs, Q_all, pairs, med_i = self._collect_Q(rev, B, al_arr, meta=meta)

        # Cache Q_all for instant reuse by learn_batch when standard 11-alpha grid was evaluated!
        if is_std_grid:
            self._last_cache = ((B, tuple(rev)), qs, Q_all.copy())
        else:
            self._last_cache = None

        if self.winsor_k > 0.0 and len(self._experts) >= 3:
            Q_all = _winsorize_2d_nb(Q_all, self.winsor_k)

        W_full = self._weights()
        W_use = W_full if is_exact_grid_idx else W_full[q_idx]

        if B == 1:
            Q_mean = (W_use * Q_all[:, :, 0]).sum(axis=1)[:, None]
        else:
            Q_mean = np.einsum("qk,qkb->qb", W_use, Q_all)
        if self.wmed_blend > 0.0 and len(self._experts) >= 3:
            Q_med = np.empty_like(Q_mean)
            for b in range(B):
                Q_med[:, b] = _wmedian_rows_nb(Q_all[:, :, b], W_use)
            Q_comb = (1.0 - self.wmed_blend) * Q_mean + self.wmed_blend * Q_med
        else:
            Q_comb = Q_mean

        Q_comb = np.sort(Q_comb, axis=0)
        if self._is_rescaled:
            Q_comb = Q_comb * self._scale_mag
        if nonnegative or self._nonneg_hist:
            Q_comb = np.maximum(Q_comb, 0.0)

        pt = Q_comb[med_i].copy()
        lo = np.minimum(Q_comb[lo_pos].T, pt[:, None])
        hi = np.maximum(Q_comb[hi_pos].T, pt[:, None])
        if is_sorted_a:
            lo = np.maximum.accumulate(lo, axis=1)
            hi = np.minimum.accumulate(hi, axis=1)
            lo = np.minimum(lo, pt[:, None])
            hi = np.maximum(hi, pt[:, None])
        if self.regime_adapt:
            nonneg_flag = bool(nonnegative or self._nonneg_hist)
            self._last_pid_raw = ((B, tuple(rev)), al_arr.copy(), lo.copy(), hi.copy(), pt.copy(), nonneg_flag)
            y_rev_orig = np.asarray(prefix[:-1], dtype=np.float64) if B > 1 else None
            lo, hi = self._apply_split_pid_batch(lo, hi, pt, al_arr, y_rev_orig, nonneg_flag, commit=False)
        else:
            self._last_pid_raw = None
        return lo, hi, pt

    def learn_batch(self, y_new: np.ndarray) -> None:
        yv = np.asarray(y_new, dtype=np.float64).ravel()
        if yv.size == 0:
            return
        if float(np.min(yv)) < 0.0:
            self._nonneg_hist = False
        yw = yv / self._scale_mag if self._is_rescaled else yv
        if self._const_val is not None:
            if np.any(np.abs(yw - self._const_val) > 1e-12):
                self._const_val = None
            else:
                for ex in self._experts:
                    ex.update_batch(yw)
                self._hist_tail = float(yw[-1])
                self._last_cache = None
                self._last_pid_raw = None
                return

        B = len(yw)
        rev = [float(v) for v in yw[:-1]] if B > 1 else []
        key = (B, tuple(rev))

        # Commit strictly causal split-tail PID state using exact raw Hedge outputs from this batch
        if self.regime_adapt:
            if self._last_pid_raw is not None and self._last_pid_raw[0] == key:
                _, al_p, lo_p, hi_p, pt_p, nn_p = self._last_pid_raw
                self._apply_split_pid_batch(lo_p, hi_p, pt_p, al_p, yv, nn_p, commit=True)
            else:
                # Fallback when update() is called directly without preceding forecast_batch()
                al_track = sorted(set(self._HEDGE_ALPHAS.tolist()) | set(self._pid_state.keys()))
                al_arr = np.asarray(al_track, dtype=np.float64)
                qs_p, Q_p, pairs_p, med_p = self._collect_Q(rev, B, al_arr)
                if self.winsor_k > 0.0 and len(self._experts) >= 3:
                    Q_p = _winsorize_2d_nb(Q_p, self.winsor_k)
                W_full = self._weights()
                q_idx = np.array([int(np.argmin(np.abs(self._q_grid - q))) for q in qs_p], dtype=np.int64)
                W_use = W_full[q_idx]
                Q_mean = np.einsum("qk,qkb->qb", W_use, Q_p)
                if self.wmed_blend > 0.0 and len(self._experts) >= 3:
                    Q_med = np.empty_like(Q_mean)
                    for b in range(B):
                        Q_med[:, b] = _wmedian_rows_nb(Q_p[:, :, b], W_use)
                    Q_comb = (1.0 - self.wmed_blend) * Q_mean + self.wmed_blend * Q_med
                else:
                    Q_comb = Q_mean
                Q_comb = np.sort(Q_comb, axis=0)
                if self._is_rescaled:
                    Q_comb = Q_comb * self._scale_mag
                if self._nonneg_hist:
                    Q_comb = np.maximum(Q_comb, 0.0)
                pt_p = Q_comb[med_p].copy()
                lo_p = np.empty((B, len(al_arr)), dtype=np.float64)
                hi_p = np.empty((B, len(al_arr)), dtype=np.float64)
                for j, (li, ui) in enumerate(pairs_p):
                    lo_p[:, j] = np.minimum(Q_comb[li], pt_p)
                    hi_p[:, j] = np.maximum(Q_comb[ui], pt_p)
                self._apply_split_pid_batch(lo_p, hi_p, pt_p, al_arr, yv, self._nonneg_hist, commit=True)
        self._last_pid_raw = None

        if self._last_cache is not None and self._last_cache[0] == key:
            _, qs, Q_all = self._last_cache
        else:
            qs, Q_all, _, _ = self._collect_Q(rev, B, self._HEDGE_ALPHAS)
        self._last_cache = None

        _hedge_learn_batch_nb(
            self._S,
            self._cnt,
            self._S_sl,
            self._cnt_sl,
            Q_all,
            yw,
            qs,
            self.discount,
            self.discount_slow,
        )

        for ex in self._experts:
            ex.update_batch(yw)
        self._hist_tail = float(yw[-1])


# ----------------------------------------------------------- Bank Factories


def build_arima_streaming_engine(
    y: np.ndarray,
    m_decl: int,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
    regime_adapt: bool = False,
) -> _OnlineConformalHedge:
    """Build pure-ARIMA/SARIMA + Online RLS-AR/SAR streaming conformal engine."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)
    m_use = m_decl if (m_decl > 1 and n >= 2 * m_decl + 4) else _detect_season(arr, 1)
    m_sup = _detect_super_season(arr, m_use)
    if m_sup == m_use or n < 2 * m_sup + 4:
        m_sup = 1
    mh = max(650, 2 * max(m_use, m_sup) + 40)

    experts: list[_StreamExpert] = [
        # 1. Pure Sticky-Lattice & Vol-Standardized ARIMA(0,1,0)
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # 2. ARIMA(0,1,1) / IMA(1,1) with & without adaptive drift
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=False, drift_alpha=0.0, huber_k=0.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=False, drift_alpha=0.12, huber_k=5.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=False, drift_alpha=0.04, huber_k=0.0),
        # 3. ARIMA(1,1,1) & ARIMA(1,0,1)
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.0, huber_k=0.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.08, huber_k=5.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=0, D=0, allow_ar=True, drift_alpha=0.05, huber_k=5.0),
        # 4. Online Leaky-SPD RLS AR(p) & ARI(p,1) — 100% out-of-sample conformal residuals!
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3], diff_d=1, lam_rls=0.99, ridge0=0.5),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4, 6], diff_d=1, lam_rls=0.985, ridge0=1.0),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4], diff_d=0, lam_rls=0.99, ridge0=0.5),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4, 6, 8], diff_d=0, lam_rls=0.985, ridge0=1.0),
    ]

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.05, huber_k=5.0, transform="log"),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3], diff_d=1, lam_rls=0.99, ridge0=0.5, transform="log"),
        ])
    elif float(np.min(arr)) >= 0.0:
        experts.append(_StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.0, huber_k=5.0, transform="sqrt"))

    if m_use > 1 and n >= 2 * m_use + 4:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=1, D=1, allow_ar=False, drift_alpha=0.0, huber_k=0.0),
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=1, D=1, allow_ar=True, drift_alpha=0.0, huber_k=5.0),
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=0, D=1, allow_ar=True, drift_alpha=0.04, huber_k=5.0),
            _StreamExpert("sarima_phase", q_rule=q_rule, max_hist=mh, m=m_use),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, m_use, m_use + 1], diff_d=1, lam_rls=0.99, ridge0=1.0),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, m_use], diff_d=0, lam_rls=0.99, ridge0=1.0),
        ])
        if float(np.min(arr)) > 0.0:
            experts.append(_StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=1, D=1, allow_ar=True, drift_alpha=0.0, huber_k=5.0, transform="log"))
    if m_sup > 1 and n >= 2 * m_sup + 4:
        experts.extend([
            _StreamExpert("sarima_phase", q_rule=q_rule, max_hist=mh, m=m_sup),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, m_use if m_use > 1 else 3, m_sup], diff_d=1, lam_rls=0.992, ridge0=1.5),
        ])

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    # 5. Short-window (z_win=45) conformal calibration twins (fast local regime/tail tracking, zero clean WIS cost)
    experts.extend([
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, z_win=45, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.12, huber_k=5.0),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, z_win=45, lags=[1, 2, 3], diff_d=1, lam_rls=0.96, ridge0=0.5),
    ])
    if m_use > 1 and n >= 2 * m_use + 4:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, z_win=45, m=m_use, d=1, D=1, allow_ar=True, drift_alpha=0.0, huber_k=5.0),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, z_win=45, lags=[1, 2, m_use], diff_d=1, lam_rls=0.96, ridge0=1.0),
        ])

    # 6. Opt-in fast-forgetting drift/RLS experts paired with zero-drift split-tail Conformal-PID
    if regime_adapt:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=False, drift_alpha=0.28, huber_k=5.0),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3], diff_d=1, lam_rls=0.93, ridge0=0.5),
        ])
        if m_use > 1 and n >= 2 * m_use + 4:
            experts.append(
                _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=1, D=1, allow_ar=True, drift_alpha=0.22, huber_k=5.0)
            )

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule, regime_adapt=regime_adapt)
    return eng.fit_experts(arr, experts)


def build_mfles_streaming_engine(
    y: np.ndarray,
    periods_decl: np.ndarray,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Build pure-MFLES (Orthogonal Fourier+Linear-Trend+Huber-ES + Leaky-SPD Diff/Level Fourier) streaming engine."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)

    p_valid = [int(p) for p in periods_decl if int(p) >= 2 and n >= 2 * int(p) + 4]
    if not p_valid:
        m_det = _detect_season(arr, 1)
        if m_det > 1 and n >= 2 * m_det + 4:
            p_valid = [m_det]
    if p_valid:
        m_sup = _detect_super_season(arr, p_valid[0])
        if m_sup > 1 and m_sup not in p_valid and n >= 2 * m_sup + 4:
            p_valid.append(m_sup)
    per_arr = np.array(p_valid if p_valid else [1], dtype=np.int64)
    k_lo = np.array([min(3, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    k_hi = np.array([min(6, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    p_none = np.array([1], dtype=np.int64)
    k_none = np.array([0], dtype=np.int64)
    mh = max(650, 2 * int(np.max(per_arr)) + 40)

    experts: list[_StreamExpert] = [
        # 1. Sticky-Lattice & Vol-Standardized MFLES baseline
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # 2. Unconditionally stable Orthogonal Fourier + Damped Linear Trend + Huber-ES (core MFLES-ES!)
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=False, use_ar=True, huber_k=5.0),
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=True, huber_k=5.0),
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=False, huber_k=0.0),
        # 3. Leaky-SPD Differenced & Level Online Fourier+AR MFLES (zero covariance windup!)
        _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, lam_rls=0.985, ridge0=1.0),
        _StreamExpert("level_mfles", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, ar_p=3, lam_rls=0.99, ridge0=1.0),
    ]

    if per_arr[0] >= 2:
        experts.extend([
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=False, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_hi, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=int(per_arr[0])),
            _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, lam_rls=0.99, ridge0=1.5),
            _StreamExpert("level_mfles", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, ar_p=2, lam_rls=0.99, ridge0=1.5),
        ])
        if len(per_arr) >= 2:
            experts.append(_StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=int(per_arr[1])))

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="log"),
            _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, lam_rls=0.99, ridge0=1.5, transform="log"),
        ])

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)


def build_theta_streaming_engine(
    y: np.ndarray,
    m_decl: int,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Build pure Dynamic Optimized Theta (STM/OTM/DSTM/DOTM + seasonal/phase-vol) streaming engine."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)
    m_use = m_decl if (m_decl > 1 and n >= 2 * m_decl + 4) else _detect_season(arr, 1)
    m_sup = _detect_super_season(arr, m_use)
    if m_sup == m_use or n < 2 * m_sup + 4:
        m_sup = 1
    mh = max(650, 2 * max(m_use, m_sup) + 40)

    experts: list[_StreamExpert] = [
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # Non-seasonal STM / OTM / DSTM / DOTM with & without AR(1) & Huber
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=False, phi=1.0, huber_k=0.0, use_ar=False),
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=1.0, huber_k=0.0, use_ar=True),
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.90, huber_k=5.0, use_ar=True),
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.96, huber_k=0.0, use_ar=True),
    ]

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True, transform="log"),
        ])
    elif float(np.min(arr)) >= 0.0:
        experts.append(_StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True, transform="sqrt"))

    if m_use > 1 and n >= 2 * m_use + 4:
        experts.extend([
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=False, phi=1.0, huber_k=0.0, use_ar=False),
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=True, phi=1.0, huber_k=0.0, use_ar=True),
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=True, phi=0.90, huber_k=5.0, use_ar=True),
            _StreamExpert("theta_phase", q_rule=q_rule, max_hist=mh, m=m_use),
        ])
        if float(np.min(arr)) > 0.0:
            experts.extend([
                _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=2, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True),
                _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True, transform="log"),
            ])
    if m_sup > 1 and n >= 2 * m_sup + 4:
        experts.extend([
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_sup, sea_mode=1, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True),
            _StreamExpert("theta_phase", q_rule=q_rule, max_hist=mh, m=m_sup),
        ])

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)


def build_tbats_streaming_engine(
    y: np.ndarray,
    periods_decl: np.ndarray,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Build pure Orthogonal Innovation-Form TBATS (Box-Cox + Multi-Seasonal Trigonometric + AR + Damped Trend) streaming engine."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)

    p_valid = [int(p) for p in periods_decl if int(p) >= 2 and n >= 2 * int(p) + 4]
    if not p_valid:
        m_det = _detect_season(arr, 1)
        if m_det > 1 and n >= 2 * m_det + 4:
            p_valid = [m_det]
    if p_valid:
        m_sup = _detect_super_season(arr, p_valid[0])
        if m_sup > 1 and m_sup not in p_valid and n >= 2 * m_sup + 4:
            p_valid.append(m_sup)
    per_arr = np.array(p_valid if p_valid else [1], dtype=np.int64)
    k_lo = np.array([min(3, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    k_hi = np.array([min(6, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    p_none = np.array([1], dtype=np.int64)
    k_none = np.array([0], dtype=np.int64)
    mh = max(650, 2 * int(np.max(per_arr)) + 40)

    experts: list[_StreamExpert] = [
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # Non-seasonal BATS (damped trend + AR error + Huber)
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=False, use_ar=True, huber_k=0.0),
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=True, huber_k=5.0),
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=False, huber_k=0.0),
    ]

    if per_arr[0] >= 2:
        experts.extend([
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=False, use_ar=True, huber_k=0.0),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_hi, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=int(per_arr[0])),
        ])
        if len(per_arr) >= 2:
            experts.append(_StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=int(per_arr[1])))

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=False, use_ar=True, huber_k=5.0, transform="log"),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="log"),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="sqrt"),
        ])
    elif float(np.min(arr)) >= 0.0:
        experts.append(_StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="sqrt"))

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)


def build_autoforecast_streaming_engine(
    y: np.ndarray,
    periods_decl: np.ndarray,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Unified multi-family streaming engine combining SARIMA, RLS-AR, Theta, MFLES, and Orthogonal TBATS."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)

    p_valid = [int(p) for p in periods_decl if int(p) >= 2 and n >= 2 * int(p) + 4]
    if not p_valid:
        m_det = _detect_season(arr, 1)
        if m_det > 1 and n >= 2 * m_det + 4:
            p_valid = [m_det]
    if p_valid:
        m_sup = _detect_super_season(arr, p_valid[0])
        if m_sup > 1 and m_sup not in p_valid and n >= 2 * m_sup + 4:
            p_valid.append(m_sup)
    per_arr = np.array(p_valid if p_valid else [1], dtype=np.int64)
    m_use = int(per_arr[0])
    k_lo = np.array([min(3, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    p_none = np.array([1], dtype=np.int64)
    k_none = np.array([0], dtype=np.int64)
    mh = max(650, 2 * int(np.max(per_arr)) + 40)

    experts: list[_StreamExpert] = [
        # 1. Sticky-Lattice & Volatility Random Walk
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # 2. SARIMA + Online RLS-AR/SAR family
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=False, drift_alpha=0.08, huber_k=5.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.0, huber_k=0.0),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4], diff_d=1, lam_rls=0.99, ridge0=0.5),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4, 6], diff_d=0, lam_rls=0.985, ridge0=1.0),
        # 3. Dynamic Optimized Theta family
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True),
        # 4. Orthogonal TBATS / MFLES-ES + Differenced Fourier family
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=True, huber_k=5.0),
        _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, lam_rls=0.985, ridge0=1.0),
        _StreamExpert("level_mfles", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, ar_p=3, lam_rls=0.99, ridge0=1.0),
    ]

    if m_use >= 2 and n >= 2 * m_use + 4:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=1, D=1, allow_ar=True, drift_alpha=0.0, huber_k=5.0),
            _StreamExpert("sarima_phase", q_rule=q_rule, max_hist=mh, m=m_use),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, m_use, m_use + 1], diff_d=1, lam_rls=0.99, ridge0=1.0),
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=m_use),
            _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, lam_rls=0.99, ridge0=1.5),
        ])
        if len(per_arr) >= 2:
            experts.append(_StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, m_use, int(per_arr[1])], diff_d=1, lam_rls=0.992, ridge0=1.5))

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use if m_use > 1 else 1, d=1, D=1 if m_use > 1 else 0, allow_ar=True, drift_alpha=0.0, huber_k=5.0, transform="log"),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="log"),
        ])

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)


@_njit(cache=True, error_model="numpy")
def _ces_eig2_nb(a11: float, a12: float, a21: float, a22: float) -> float:
    tr = a11 + a22
    det = a11 * a22 - a12 * a21
    disc = tr * tr - 4.0 * det
    if disc >= 0.0:
        s = math.sqrt(disc)
        l1 = abs(0.5 * (tr + s))
        l2 = abs(0.5 * (tr - s))
        return l1 if l1 > l2 else l2
    return math.sqrt(det) if det > 0.0 else 0.0


@_njit(cache=True, error_model="numpy")
def _ces_stable_nb(a0: float, a1: float, variant: int) -> bool:
    if variant == 0:
        if _ces_eig2_nb(1.0, a1, 0.0, 1.0 - a0) > 1.01:
            return False
        d11, d12, d21, d22 = 1.0 - a0 + a1, a1, -(a0 + a1), 1.0 - a0
    else:
        if _ces_eig2_nb(1.0, -(1.0 - a1), 1.0, 1.0 - a0) > 1.01:
            return False
        d11, d12, d21, d22 = 1.0 - a0 + a1, -(1.0 - a1), 1.0 - (a0 + a1), 1.0 - a0
    return _ces_eig2_nb(d11, d12, d21, d22) < 0.992


@_njit(cache=True, error_model="numpy")
def _ces_1step_nb(
    y: np.ndarray,
    m: int,
    sea_code: int,
    variant: int,
    a0: float,
    a1: float,
    b0: float,
    b1: float,
    huber_k: float,
    ar_phi: float,
    n_fit: int,
):
    """Strictly causal 1-step Complex Exponential Smoothing filter (N/S/P/F) with optional AR(1) residual."""
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)
    if n == 0 or not _ces_stable_nb(a0, a1, variant):
        return yhat, eraw, 1e30, False
    if sea_code == 3 and not _ces_stable_nb(b0, b1, 0):
        return yhat, eraw, 1e30, False

    m_eff = m if (sea_code > 0 and m > 1 and n >= 2 * m) else 1
    if sea_code > 0 and m_eff == 1:
        sea_code = 0

    k0 = min(n, max(6, m_eff))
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
                c_buf[j] = ((y[m_eff + j] - y[j]) / a1) if (k_cyc >= 2 and abs(a1) > 0.05) else 0.0
            else:
                c_buf[j] = lj / max(a0, 0.25)
    else:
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

    d0 = 0.0
    cd = min(n_fit, 30)
    for i in range(1, cd):
        d0 += abs(y[i] - y[i - 1])
    sc_e = max(d0 / max(cd - 1, 1), 1e-6)
    y_max = 1.0
    for i in range(n_fit):
        av = abs(y[i])
        if av > y_max:
            y_max = av
    hard_cap = 1e6 * y_max + 1e6

    t_warm = max(2 * m_eff if sea_code > 0 else 6, 8)
    if t_warm >= n_fit - 2:
        t_warm = max(2, n_fit // 3)
    tail_span = n_fit // 2 if (n_fit // 2) < 180 else 180
    t_eval = n_fit - tail_span
    if t_eval < t_warm:
        t_eval = t_warm

    loss = 0.0
    n_loss = 0
    e_prev = 0.0
    for t in range(n):
        idx_t = t % m_eff
        if sea_code == 0:
            base = l
        elif sea_code == 1:
            base = l_buf[idx_t]
        else:
            base = l + s0_buf[idx_t]

        mu = base + ar_phi * e_prev
        if not np.isfinite(mu) or abs(mu) > hard_cap:
            return yhat, eraw, 1e30, False

        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e
        if t < n_fit and t >= t_eval:
            loss += e * e
            n_loss += 1

        e_base = y[t] - base
        if huber_k > 0.0:
            cap = huber_k * sc_e
            e_st = cap if e_base > cap else (-cap if e_base < -cap else e_base)
            e_prev = cap if e_base > cap else (-cap if e_base < -cap else e_base)
        else:
            cap = 6.0 * sc_e
            e_st = cap if e_base > cap else (-cap if e_base < -cap else e_base)
            e_prev = e_st
        sc_e = max(0.10 * min(abs(e_base), 4.0 * sc_e) + 0.90 * sc_e, 1e-8)

        if sea_code == 0:
            if variant == 0:
                l, c = l + a1 * c + (a0 - a1) * e_st, (1.0 - a0) * c + (a0 + a1) * e_st
            else:
                l, c = l - (1.0 - a1) * c + (a0 - a1) * e_st, l + (1.0 - a0) * c + (a0 + a1) * e_st
        elif sea_code == 1:
            lt, ct = l_buf[idx_t], c_buf[idx_t]
            if variant == 0:
                l_buf[idx_t] = lt + a1 * ct + (a0 - a1) * e_st
                c_buf[idx_t] = (1.0 - a0) * ct + (a0 + a1) * e_st
            else:
                l_buf[idx_t] = lt - (1.0 - a1) * ct + (a0 - a1) * e_st
                c_buf[idx_t] = lt + (1.0 - a0) * ct + (a0 + a1) * e_st
        elif sea_code == 2:
            if variant == 0:
                l, c = l + a1 * c + (a0 - a1) * e_st, (1.0 - a0) * c + (a0 + a1) * e_st
            else:
                l, c = l - (1.0 - a1) * c + (a0 - a1) * e_st, l + (1.0 - a0) * c + (a0 + a1) * e_st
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
                l, c = l + a1 * c + (a0 - a1) * e_st, (1.0 - a0) * c + (a0 + a1) * e_st
            else:
                l, c = l - (1.0 - a1) * c + (a0 - a1) * e_st, l + (1.0 - a0) * c + (a0 + a1) * e_st
            st0, st1 = s0_buf[idx_t], s1_buf[idx_t]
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

    if n_loss < 2 or not np.isfinite(loss):
        return yhat, eraw, 1e30, False
    return yhat, eraw, loss / float(n_loss), True


@_njit(cache=True, error_model="numpy")
def _fit_ces_1step_nb(y: np.ndarray, m: int, sea_code: int, variant: int, huber_k: float, use_ar: bool):
    """Fast 2-stage recent-tail MSE parameter fit for 1-step streaming CES."""
    n = len(y)
    if variant == 0:
        a0_grid = np.array([0.08, 0.25, 0.55, 0.90, 1.30], dtype=np.float64)
        a1_grid = np.array([-0.04, 0.0, 0.04, 0.14], dtype=np.float64)
    else:
        a0_grid = np.array([0.95, 1.30, 1.65], dtype=np.float64)
        a1_grid = np.array([0.92, 1.00, 1.06], dtype=np.float64)

    if sea_code == 2:
        b0_grid = np.array([0.05, 0.18, 0.38], dtype=np.float64)
        b1_grid = np.array([0.0], dtype=np.float64)
    elif sea_code == 3:
        b0_grid = np.array([0.08, 0.26], dtype=np.float64)
        b1_grid = np.array([-0.03, 0.0, 0.06], dtype=np.float64)
    else:
        b0_grid = np.array([0.0], dtype=np.float64)
        b1_grid = np.array([0.0], dtype=np.float64)

    best_mse = 1e30
    ba0 = 0.30 if variant == 0 else 1.30
    ba1 = 0.0 if variant == 0 else 1.00
    bb0 = 0.10 if sea_code >= 2 else 0.0
    bb1 = 0.0
    found = False
    for i0 in range(len(a0_grid)):
        a0 = a0_grid[i0]
        for i1 in range(len(a1_grid)):
            a1 = a1_grid[i1]
            if not _ces_stable_nb(a0, a1, variant):
                continue
            for j0 in range(len(b0_grid)):
                b0 = b0_grid[j0]
                for j1 in range(len(b1_grid)):
                    b1 = b1_grid[j1]
                    _, _, mse, ok = _ces_1step_nb(y, m, sea_code, variant, a0, a1, b0, b1, huber_k, 0.0, n)
                    if ok and mse < best_mse:
                        best_mse = mse
                        ba0, ba1, bb0, bb1 = a0, a1, b0, b1
                        found = True
    if not found:
        return ba0, ba1, bb0, bb1, 0.0, 1e30, False

    steps = np.array([0.10, 0.03], dtype=np.float64)
    for si in range(len(steps)):
        st = steps[si]
        for d_sign in (-1.0, 1.0):
            cand = ba0 + d_sign * st
            _, _, mse, ok = _ces_1step_nb(y, m, sea_code, variant, cand, ba1, bb0, bb1, huber_k, 0.0, n)
            if ok and mse < best_mse:
                best_mse = mse
                ba0 = cand
        for d_sign in (-1.0, 1.0):
            cand = ba1 + d_sign * st
            _, _, mse, ok = _ces_1step_nb(y, m, sea_code, variant, ba0, cand, bb0, bb1, huber_k, 0.0, n)
            if ok and mse < best_mse:
                best_mse = mse
                ba1 = cand
        if sea_code >= 2:
            for d_sign in (-1.0, 1.0):
                cand = bb0 + d_sign * st
                if 0.0 <= cand <= 0.90:
                    _, _, mse, ok = _ces_1step_nb(y, m, sea_code, variant, ba0, ba1, cand, bb1, huber_k, 0.0, n)
                    if ok and mse < best_mse:
                        best_mse = mse
                        bb0 = cand

    bar = 0.0
    if use_ar:
        ar_grid = np.array([-0.35, -0.18, 0.0, 0.18, 0.35, 0.55], dtype=np.float64)
        for ai in range(len(ar_grid)):
            phi = ar_grid[ai]
            _, _, mse, ok = _ces_1step_nb(y, m, sea_code, variant, ba0, ba1, bb0, bb1, huber_k, phi, n)
            if ok and mse < best_mse:
                best_mse = mse
                bar = phi
    return ba0, ba1, bb0, bb1, bar, best_mse, True


def build_ces_streaming_engine(
    y: np.ndarray,
    m_decl: int,
    model: str = "Z",
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Build pure Complex Exponential Smoothing (N/S/P/F/Z) streaming engine with causal Hedge calibration."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)
    mode_u = str(model).strip().upper()
    m_use = _detect_season(arr, int(m_decl)) if mode_u != "N" else 1
    m_sup = _detect_super_season(arr, m_use) if (mode_u == "Z" and m_use > 1) else 1
    mh = max(650, 2 * max(m_use, m_sup, 1) + 40)

    experts: list[_StreamExpert] = [
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
    ]

    if mode_u in ("Z", "N"):
        experts.extend([
            _StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=1, sea_code=0, variant=0, huber_k=0.0, use_ar=False),
            _StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=1, sea_code=0, variant=0, huber_k=5.0, use_ar=True),
            _StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=1, sea_code=0, variant=1, huber_k=5.0, use_ar=True),
        ])
        if float(np.min(arr)) > 0.0:
            experts.append(
                _StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=1, sea_code=0, variant=0, huber_k=5.0, use_ar=True, transform="log")
            )
        elif float(np.min(arr)) >= 0.0:
            experts.append(
                _StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=1, sea_code=0, variant=0, huber_k=5.0, use_ar=True, transform="sqrt")
            )

    if m_use > 1 and n >= 2 * m_use + 4:
        if mode_u in ("Z", "S"):
            experts.append(_StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_code=1, variant=0, huber_k=5.0, use_ar=True))
        if mode_u in ("Z", "P"):
            experts.extend([
                _StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_code=2, variant=0, huber_k=0.0, use_ar=False),
                _StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_code=2, variant=0, huber_k=5.0, use_ar=True),
                _StreamExpert("ces_phase", q_rule=q_rule, max_hist=mh, m=m_use, sea_code=2),
            ])
            if float(np.min(arr)) > 0.0:
                experts.append(
                    _StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_code=2, variant=0, huber_k=5.0, use_ar=True, transform="log")
                )
        if mode_u in ("Z", "F") and n >= 3 * m_use + 4:
            experts.append(_StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_code=3, variant=0, huber_k=5.0, use_ar=True))

    if m_sup > 1 and n >= 2 * m_sup + 4 and mode_u == "Z":
        experts.extend([
            _StreamExpert("ces_1step", q_rule=q_rule, max_hist=mh, m=m_sup, sea_code=2, variant=0, huber_k=5.0, use_ar=True),
            _StreamExpert("ces_phase", q_rule=q_rule, max_hist=mh, m=m_sup, sea_code=2),
        ])

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)
