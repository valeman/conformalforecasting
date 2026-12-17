"""Fast, distribution-free conformal forecasters for intermittent demand.

Pure NumPy with optional Numba JIT acceleration (zero ``statsforecast``,
``statsmodels``, or ``scipy`` dependencies). Combines **Conformal Hurdle
Predictive Quantiles**, **Empirical Bayes (EB)** seasonal/tail shrinkage,
exact **Discrete Negative-Binomial Renewal Dynamic Programming**, and
**Block-Conformal Cumulative Lead-Time Calibration** for both per-step and
cumulative demand over lead time :math:`D_L = \\sum_{k=1}^L y_{n+k}`.

Classes
-------
* :class:`ConformalCrostonClassic` — Croston (1972) with Conformal Hurdle & Lead-Time Quantiles.
* :class:`ConformalCrostonOptimized` — Causal SSE-optimized Croston with SBA bias correction.
* :class:`ConformalCrostonSBA` — Syntetos & Boylan (2005) approximation.
* :class:`ConformalTSB` — Teunter–Syntetos–Babai (2011) obsolescence-aware smoothing.
* :class:`ConformalADIDA` — Aggregate–Disaggregate Intermittent Demand (Nikolopoulos et al. 2011).
* :class:`ConformalIMAPA` — Multiple Aggregation Prediction Algorithm (Syntetos et al. 2015).
* :class:`ConformalRenewal` — Exact closed-form :math:`O(H^2)` Discrete Negative-Binomial
  Renewal DP with recency-adaptive right-censored arrival estimation, continuous Bayesian
  survival attenuation, dual-channel seasonal EB, and Block-Conformal lead-time calibration.
* :class:`ConformalAutoIntermittent` — Flagship causal multi-origin pinball-loss CV Hedge
  ensemble across Croston-SBA, survival-aware TSB, Exact NB Renewal, self-exciting
  Markov–Hawkes clustering, and causally-gated damped trend for non-stationary counts.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from conformalforecasting._base import UnivariateResult, _levels, _series, _Univariate
from conformalforecasting.ets import ForecastResult

__all__ = [
    "ConformalCrostonClassic",
    "ConformalCrostonOptimized",
    "ConformalCrostonSBA",
    "ConformalTSB",
    "ConformalADIDA",
    "ConformalIMAPA",
    "ConformalRenewal",
    "ConformalAutoIntermittent",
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


if _HAS_NUMBA:

    @_njit(cache=True, error_model="numpy")
    def _vec_quantiles_nb(vec, qs):
        n = len(vec)
        if n == 0:
            return np.zeros(len(qs), dtype=np.float64)
        buf = vec.copy()
        buf.sort()
        nq = len(qs)
        out = np.empty(nq, dtype=np.float64)
        for qi in range(nq):
            q = qs[qi]
            if q <= 0.0:
                out[qi] = buf[0]
            elif q >= 1.0:
                out[qi] = buf[n - 1]
            else:
                pos = q * (n - 1)
                lo = int(pos)
                hi = lo + 1 if lo + 1 < n else lo
                frac = pos - lo
                out[qi] = buf[lo] * (1.0 - frac) + buf[hi] * frac
        return out

    @_njit(cache=True, error_model="numpy")
    def _weighted_quantiles_nb(vals, weights, qs):
        n = len(vals)
        nq = len(qs)
        if n == 0:
            return np.zeros(nq, dtype=np.float64)
        idx = np.argsort(vals)
        s_v = np.empty(n, dtype=np.float64)
        s_w = np.empty(n, dtype=np.float64)
        tot = 0.0
        for i in range(n):
            s_v[i] = vals[idx[i]]
            wi = weights[idx[i]]
            s_w[i] = wi
            tot += wi
        if tot <= 1e-12:
            return _vec_quantiles_nb(vals, qs)
        cdf = np.empty(n, dtype=np.float64)
        acc = 0.0
        for i in range(n):
            acc += s_w[i] / tot
            cdf[i] = acc
        out = np.empty(nq, dtype=np.float64)
        for qi in range(nq):
            q = qs[qi]
            if q <= cdf[0]:
                out[qi] = s_v[0]
            elif q >= cdf[n - 1]:
                out[qi] = s_v[n - 1]
            else:
                lo = 0
                hi = n - 1
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    if cdf[mid] < q:
                        lo = mid
                    else:
                        hi = mid
                denom = max(cdf[hi] - cdf[lo], 1e-12)
                frac = (q - cdf[lo]) / denom
                out[qi] = s_v[lo] * (1.0 - frac) + s_v[hi] * frac
        return out

else:

    def _vec_quantiles_nb(vec, qs):
        if len(vec) == 0:
            return np.zeros(len(qs), dtype=np.float64)
        return np.quantile(vec, np.clip(qs, 0.0, 1.0)).astype(np.float64, copy=False)

    def _weighted_quantiles_nb(vals, weights, qs):
        if len(vals) == 0:
            return np.zeros(len(qs), dtype=np.float64)
        order = np.argsort(vals)
        sv = vals[order]
        sw = weights[order]
        tot = float(sw.sum())
        if tot <= 1e-12:
            return _vec_quantiles_nb(vals, qs)
        cdf = np.cumsum(sw) / tot
        return np.interp(np.clip(qs, 0.0, 1.0), cdf, sv).astype(np.float64, copy=False)


@_njit(cache=True, error_model="numpy")
def _croston_core_nb(y, alpha_z, alpha_p, sba_factor):
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    z_arr = np.empty(n, dtype=np.float64)
    p_arr = np.empty(n, dtype=np.float64)
    z = 1.0
    first_pos = -1
    for i in range(n):
        if y[i] > 0.0:
            z = y[i]
            first_pos = i
            break
    if first_pos < 0:
        return np.zeros(n), np.zeros(n), np.zeros(n), 0.0, 0.0, 1e30

    pos_c = 0
    last_p = first_pos
    sum_int = 0.0
    for i in range(first_pos, min(n, first_pos + 60)):
        if y[i] > 0.0:
            if pos_c > 0:
                sum_int += float(i - last_p)
            last_p = i
            pos_c += 1
    p_int = (
        max(1.0, sum_int / max(pos_c - 1, 1))
        if pos_c >= 2
        else max(1.0, float(min(n, 60)) / max(pos_c, 1))
    )

    q_cnt = 1.0
    sse = 0.0
    t_warm = max(first_pos + 14, n // 6)
    for t in range(n):
        f = sba_factor * (z / max(p_int, 1.0))
        yhat[t] = f
        z_arr[t] = z
        p_arr[t] = min(1.0, max(0.001, 1.0 / max(p_int, 1.0)))
        if t >= t_warm:
            e = y[t] - f
            sse += e * e
        if y[t] > 0.0:
            z = alpha_z * y[t] + (1.0 - alpha_z) * z
            p_int = alpha_p * q_cnt + (1.0 - alpha_p) * p_int
            q_cnt = 1.0
        else:
            q_cnt += 1.0
    f_out = sba_factor * (z / max(p_int, 1.0))
    p_out = min(1.0, max(0.001, 1.0 / max(p_int, 1.0)))
    return yhat, z_arr, p_arr, f_out, p_out, sse


@_njit(cache=True, error_model="numpy")
def _optimize_croston_block_l1_nb(y):
    """Causal multi-step cumulative-block L1 tuning of (alpha_z, alpha_p, sba_factor)."""
    n = len(y)
    nz_cnt = 0
    for i in range(n):
        if y[i] > 0.0:
            nz_cnt += 1
    if nz_cnt == 0:
        return 0.1, 0.1, 0.95
    adi = int(round(float(n) / float(nz_cnt)))
    if adi < 1:
        adi = 1
    k_ev = adi * 2
    if k_ev < 4:
        k_ev = 4
    if k_ev > 12:
        k_ev = 12
    max_k = n // 4
    if max_k < 1:
        max_k = 1
    if k_ev > max_k:
        k_ev = max_k

    t_warm = n // 4
    if t_warm < 14:
        t_warm = 14
    if n - t_warm < k_ev + 4:
        return 0.1, 0.1, 0.95

    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    for i in range(n):
        cs[i + 1] = cs[i] + y[i]

    az_grid = np.array([0.05, 0.12, 0.25, 0.45], dtype=np.float64)
    ap_grid = np.array([0.03, 0.08, 0.16, 0.30], dtype=np.float64)
    best_loss = 1e300
    best_az = 0.1
    best_ap = 0.1
    best_sf = 0.95

    for ai in range(4):
        az = az_grid[ai]
        for pi in range(4):
            ap = ap_grid[pi]
            sf = 1.0 - 0.5 * ap
            yhat, _, _, _, _, _ = _croston_core_nb(y, az, ap, sf)
            loss = 0.0
            cnt = 0
            el = 0
            decay_base = 1.0 - 0.5 * ap
            for t in range(n - k_ev + 1):
                if y[t] > 0.0:
                    el = 0
                else:
                    el += 1
                if t >= t_warm:
                    f_t = yhat[t]
                    if el > 0:
                        f_t = f_t * (decay_base ** float(el))
                    y_blk = cs[t + k_ev] - cs[t]
                    d = y_blk - f_t * float(k_ev)
                    loss += d if d >= 0.0 else -d
                    cnt += 1
            if cnt > 0:
                avg = loss / float(cnt)
                if avg < best_loss:
                    best_loss = avg
                    best_az = az
                    best_ap = ap
                    best_sf = sf
    return best_az, best_ap, best_sf


def _croston_right_censored(
    y: np.ndarray,
    alpha_z: float,
    alpha_p: float,
    sba_factor: float,
    obs_prior: float = 0.02,
    obs_rate: float = 0.04,
) -> tuple[np.ndarray, float, float, float]:
    """Right-censored Bayesian-survival Croston / SBA rate & arrival probability."""
    n = len(y)
    nz = np.flatnonzero(y > 0.0)
    if len(nz) == 0:
        return np.ones(n, dtype=np.float64), 0.0, 0.001, 1.0
    _, z_arr, _, f_raw, p_raw, _ = _croston_core_nb(y, alpha_z, alpha_p, sba_factor)
    p_int = max(1.0 / max(p_raw, 1e-4), 1.0)
    z_cur = f_raw / max(sba_factor * p_raw, 1e-6)
    elapsed = int(n - 1 - int(nz[-1]))
    if elapsed <= 0:
        return z_arr, max(0.0, f_raw), min(1.0, max(0.001, p_raw)), max(z_cur, 1e-6)

    p_occ = min(0.995, max(0.002, 1.0 / p_int))
    log_surv_act = float(elapsed) * math.log(max(1.0 - p_occ, 1e-9))
    eff_e = max(0.0, float(elapsed) - 0.5 * p_int)
    p_dead_prior = min(0.5, obs_prior + (1.0 - math.exp(-obs_rate * eff_e / p_int)) * 0.45)
    surv_act = math.exp(max(-40.0, log_surv_act * 0.65))
    w_active = ((1.0 - p_dead_prior) * surv_act) / max((1.0 - p_dead_prior) * surv_act + p_dead_prior, 1e-12)
    p_eff = max(p_int, (1.0 - alpha_p) * p_int + alpha_p * (float(elapsed) + 1.0))
    f_cens = sba_factor * (z_cur / p_eff) * w_active
    p_out = min(1.0, max(0.001, (1.0 / p_eff) * w_active))
    return z_arr, max(0.0, f_cens), p_out, max(z_cur, 1e-6)


@_njit(cache=True, error_model="numpy")
def _tsb_core_nb(y, alpha_d, alpha_p):
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    z_arr = np.empty(n, dtype=np.float64)
    p_arr = np.empty(n, dtype=np.float64)
    pos_c = 0
    pos_s = 0.0
    k0 = min(n, 60)
    for i in range(k0):
        if y[i] > 0.0:
            pos_c += 1
            pos_s += y[i]
    p_d = max(0.01, pos_c / max(k0, 1)) if pos_c > 0 else 0.05
    z_d = (pos_s / pos_c) if pos_c > 0 else 1.0

    sse = 0.0
    t_warm = max(14, n // 6)
    for t in range(n):
        f = p_d * z_d
        yhat[t] = f
        z_arr[t] = z_d
        p_arr[t] = p_d
        if t >= t_warm:
            e = y[t] - f
            sse += e * e
        if y[t] > 0.0:
            p_d = alpha_p + (1.0 - alpha_p) * p_d
            z_d = alpha_d * y[t] + (1.0 - alpha_d) * z_d
        else:
            p_d = (1.0 - alpha_p) * p_d
    return yhat, z_arr, p_arr, p_d * z_d, p_d, z_d, sse


@_njit(cache=True, error_model="numpy")
def _adida_core_nb(y, agg_k, alpha):
    n = len(y)
    k = max(1, agg_k)
    n_blk = n // k
    if n_blk < 3:
        mu = 0.0
        for i in range(n):
            mu += y[i]
        mu /= max(n, 1)
        return np.full(n, mu), mu, 1e30

    rem = n - n_blk * k
    blks = np.empty(n_blk, dtype=np.float64)
    for b in range(n_blk):
        s = 0.0
        st = rem + b * k
        for j in range(k):
            s += y[st + j]
        blks[b] = s

    l = blks[0]
    yhat = np.empty(n, dtype=np.float64)
    for i in range(rem):
        yhat[i] = l / k
    sse = 0.0
    t_warm = max(14, n // 6)
    for b in range(n_blk):
        f_per_step = l / k
        st = rem + b * k
        for j in range(k):
            t = st + j
            yhat[t] = f_per_step
            if t >= t_warm:
                e = y[t] - f_per_step
                sse += e * e
        l = alpha * blks[b] + (1.0 - alpha) * l
    return yhat, l / k, sse


@_njit(cache=True, error_model="numpy")
def _geb_phase_factors_nb(y, m, shrink_k):
    """Causal Gamma-Poisson Empirical Bayes (GEB) seasonal/weekday demand multipliers."""
    n = len(y)
    if m <= 1 or n < 4 * m:
        return np.ones(max(m, 1), dtype=np.float64)
    w_len = min(n, 364)
    st = n - w_len
    tot = 0.0
    for t in range(st, n):
        tot += y[t]
    g_mean = tot / w_len
    if g_mean <= 1e-8:
        return np.ones(m, dtype=np.float64)

    ph_sum = np.zeros(m, dtype=np.float64)
    ph_cnt = np.zeros(m, dtype=np.float64)
    for t in range(st, n):
        ph = t % m
        ph_sum[ph] += y[t]
        ph_cnt[ph] += 1.0

    fac = np.ones(m, dtype=np.float64)
    for j in range(m):
        post_mean = (ph_sum[j] + shrink_k * g_mean) / (ph_cnt[j] + shrink_k)
        fac[j] = min(2.5, max(0.35, post_mean / g_mean))
    fm = 0.0
    for j in range(m):
        fm += fac[j]
    fm /= m
    for j in range(m):
        fac[j] /= fm
    return fac


@_njit(cache=True, error_model="numpy")
def _fit_size_level_nb(y):
    """Causal SSE-optimal exponential smoothing for strictly positive demand sizes."""
    n = len(y)
    pos_cnt = 0
    for t in range(n):
        if y[t] > 0.0:
            pos_cnt += 1
    if pos_cnt == 0:
        return np.ones(n, dtype=np.float64), 1.0
    pos = np.empty(pos_cnt, dtype=np.float64)
    k = 0
    for t in range(n):
        if y[t] > 0.0:
            pos[k] = y[t]
            k += 1

    best_a = 0.12
    best_err = 1e30
    alphas = np.array([0.05, 0.12, 0.25, 0.45], dtype=np.float64)
    for ai in range(4):
        az = alphas[ai]
        z = pos[0]
        err = 0.0
        for i in range(1, pos_cnt):
            d = pos[i] - z
            err += d * d
            z = az * pos[i] + (1.0 - az) * z
        if err < best_err:
            best_err = err
            best_a = az

    z_arr = np.empty(n, dtype=np.float64)
    z = pos[0]
    for t in range(n):
        z_arr[t] = z
        if y[t] > 0.0:
            z = best_a * y[t] + (1.0 - best_a) * z
    return z_arr, max(z, 1e-5)


@_njit(cache=True, error_model="numpy")
def _exact_nb_renewal_probs_nb(y, H, arrival_rho, time_rho):
    """Closed-form O(H^2) Recency-Adaptive Right-Censored Discrete NB Renewal DP.

    Computes exact horizon-specific arrival probabilities :math:`p_{n+k}` for
    :math:`k = 1, \\dots, H` conditioned on trailing age :math:`a_n` since the
    last non-zero demand, using pure ``math.lgamma`` (zero SciPy dependency).
    """
    n = len(y)
    pos_cnt = 0
    for t in range(n):
        if y[t] > 0.0:
            pos_cnt += 1
    if pos_cnt == 0:
        return np.full(H, 0.002, dtype=np.float64)
    if pos_cnt == 1:
        p0 = min(0.95, max(0.002, 1.0 / max(float(n), 2.0)))
        return np.full(H, p0, dtype=np.float64)

    nz = np.empty(pos_cnt, dtype=np.int64)
    idx = 0
    for t in range(n):
        if y[t] > 0.0:
            nz[idx] = t
            idx += 1

    elapsed = n - 1 - nz[pos_cnt - 1]
    x = np.empty(pos_cnt, dtype=np.float64)
    x[0] = float(nz[0])
    for i in range(1, pos_cnt):
        gap = float(nz[i] - nz[i - 1] - 1)
        x[i] = gap if gap > 0.0 else 0.0

    w = np.empty(pos_cnt, dtype=np.float64)
    w_sum = 0.0
    wx_sum = 0.0
    for i in range(pos_cnt):
        wi = (arrival_rho ** float(pos_cnt - 1 - i)) * (time_rho ** float(n - 1 - nz[i]))
        w[i] = wi
        w_sum += wi
        wx_sum += wi * x[i]

    eff_k = max(w_sum, 1.0)
    mu_obs = wx_sum / max(w_sum, 1e-12)
    mu = (wx_sum + float(elapsed)) / (eff_k + (1.0 if elapsed > 0 else 0.0))
    if mu < 1e-4:
        mu = 1e-4

    var_raw = 0.0
    for i in range(pos_cnt):
        d = x[i] - mu_obs
        var_raw += (w[i] / max(w_sum, 1e-12)) * d * d
    alpha_raw = (var_raw - mu) / max(mu * mu, 1e-4)
    if alpha_raw < 0.05:
        alpha_raw = 0.05
    elif alpha_raw > 6.0:
        alpha_raw = 6.0

    shrink_w = eff_k / (eff_k + 8.0)
    alpha = shrink_w * alpha_raw + (1.0 - shrink_w) * 1.0
    r = 1.0 / max(alpha, 0.05)
    p_nb = r / (r + mu)
    if p_nb >= 0.998:
        return np.full(H, 0.995, dtype=np.float64)

    lp = math.log(max(p_nb, 1e-12))
    lq = math.log(max(1.0 - p_nb, 1e-12))
    lg_r = math.lgamma(r)

    f_ord = np.empty(H, dtype=np.float64)
    for d in range(H):
        v = math.lgamma(float(d) + r) - lg_r - math.lgamma(float(d) + 1.0) + r * lp + float(d) * lq
        if v < -700.0:
            v = -700.0
        elif v > 0.0:
            v = 0.0
        f_ord[d] = math.exp(v)

    f1 = np.empty(H, dtype=np.float64)
    if elapsed == 0:
        for k in range(H):
            f1[k] = f_ord[k]
    else:
        cdf_pre = 0.0
        for d in range(elapsed):
            v = math.lgamma(float(d) + r) - lg_r - math.lgamma(float(d) + 1.0) + r * lp + float(d) * lq
            if v < -700.0:
                v = -700.0
            elif v > 0.0:
                v = 0.0
            cdf_pre += math.exp(v)
        surv = max(1.0 - cdf_pre, 1e-12)
        s_f1 = 0.0
        for k in range(H):
            d = elapsed + k
            v = math.lgamma(float(d) + r) - lg_r - math.lgamma(float(d) + 1.0) + r * lp + float(d) * lq
            if v < -700.0:
                v = -700.0
            elif v > 0.0:
                v = 0.0
            val = math.exp(v) / surv
            f1[k] = val
            s_f1 += val
        if s_f1 > 1.0:
            for k in range(H):
                f1[k] /= s_f1

    p_h = np.empty(H, dtype=np.float64)
    for k in range(H):
        acc = f1[k]
        for j in range(k):
            acc += p_h[j] * f_ord[k - 1 - j]
        if acc < 0.002:
            acc = 0.002
        elif acc > 0.995:
            acc = 0.995
        p_h[k] = acc
    return p_h


@_njit(cache=True, error_model="numpy")
def _markov_hawkes_probs_nb(y, H, shrink, hawkes_decay):
    """2-state Markov transition + self-exciting Hawkes occurrence model."""
    n = len(y)
    w_len = min(n, 365)
    st = n - w_len
    occ_sum = 0.0
    for t in range(st, n):
        if y[t] > 0.0:
            occ_sum += 1.0
    p_glob = min(0.995, max(0.002, occ_sum / max(float(w_len), 1.0)))
    if w_len < 6:
        return np.full(H, p_glob, dtype=np.float64)

    c1 = 0.0
    c0 = 0.0
    c11 = 0.0
    c01 = 0.0
    for t in range(st, n - 1):
        cur = y[t] > 0.0
        nxt = y[t + 1] > 0.0
        if cur:
            c1 += 1.0
            if nxt:
                c11 += 1.0
        else:
            c0 += 1.0
            if nxt:
                c01 += 1.0

    p11 = min(0.995, max(0.002, (c11 + shrink * p_glob) / (c1 + shrink)))
    p01 = min(0.995, max(0.002, (c01 + shrink * p_glob) / (c0 + shrink)))

    cur_p = 1.0 if y[n - 1] > 0.0 else 0.0
    p_mk = np.empty(H, dtype=np.float64)
    for k in range(H):
        cur_p = cur_p * p11 + (1.0 - cur_p) * p01
        p_mk[k] = cur_p

    rec_k = min(w_len, 28)
    hw_num = 0.0
    hw_den = 0.0
    for j in range(rec_k):
        w = hawkes_decay ** float(rec_k - 1 - j)
        hw_den += w
        if y[n - rec_k + j] > 0.0:
            hw_num += w
    p_rec = hw_num / max(hw_den, 1e-12)

    out = np.empty(H, dtype=np.float64)
    for k in range(H):
        ak = 0.25 * (hawkes_decay ** float(k))
        val = (1.0 - ak) * p_mk[k] + ak * p_rec
        if val < 0.002:
            val = 0.002
        elif val > 0.995:
            val = 0.995
        out[k] = val
    return out


@_njit(cache=True, error_model="numpy")
def _damped_holt_state_nb(yw, phi):
    """Causal damped Holt linear trend + EWMA local volatility state path."""
    nw = len(yw)
    best_sse = 1e30
    best_al = 0.4
    best_be = 0.1
    als = np.array([0.20, 0.45, 0.75], dtype=np.float64)
    bes = np.array([0.05, 0.20], dtype=np.float64)
    span = min(4, nw - 1)
    tr0 = (yw[span] - yw[0]) / max(float(span), 1.0)
    warm = nw // 4
    for ai in range(3):
        al = als[ai]
        for bi in range(2):
            be = bes[bi]
            lv = yw[0]
            tr = tr0
            sse = 0.0
            for t in range(1, nw):
                f = lv + phi * tr
                if f < 0.0:
                    f = 0.0
                e = yw[t] - f
                if t >= warm:
                    sse += e * e
                lv_new = al * yw[t] + (1.0 - al) * f
                tr = be * (lv_new - lv) + (1.0 - be) * phi * tr
                lv = lv_new
            if sse < best_sse:
                best_sse = sse
                best_al = al
                best_be = be

    lv_hist = np.empty(nw, dtype=np.float64)
    tr_hist = np.empty(nw, dtype=np.float64)
    vol_hist = np.empty(nw, dtype=np.float64)
    lv = yw[0]
    tr = tr0
    d_n = min(20, nw)
    if d_n >= 2:
        dm = 0.0
        for i in range(1, d_n):
            dm += yw[i] - yw[i - 1]
        dm /= float(d_n - 1)
        dv = 0.0
        for i in range(1, d_n):
            dd = (yw[i] - yw[i - 1]) - dm
            dv += dd * dd
        sig = max(math.sqrt(dv / float(d_n - 1)), 1e-3)
    else:
        sig = 1e-3

    for t in range(nw):
        if t > 0:
            f = lv + phi * tr
            if f < 0.0:
                f = 0.0
            e = abs(yw[t] - f)
            e_cap = e if e < 4.0 * sig else 4.0 * sig
            sig = max(0.2 * e_cap + 0.8 * sig, 1e-3)
            lv_new = best_al * yw[t] + (1.0 - best_al) * f
            tr = best_be * (lv_new - lv) + (1.0 - best_be) * phi * tr
            lv = lv_new
        lv_hist[t] = lv
        tr_hist[t] = tr
        vol_hist[t] = sig
    return lv_hist, tr_hist, vol_hist


@_njit(cache=True, error_model="numpy")
def _hurdle_conformal_quantiles_nb(y, z_arr, p_cur, z_cur, phase_fac, m, H, qs, decay_rho):
    """Conformal Hurdle Predictive Quantiles + GEB sparse-tail shrinkage."""
    n = len(y)
    nq = len(qs)
    st = max(0, n - 365)
    pos_u = np.empty(n - st, dtype=np.float64)
    pos_w = np.empty(n - st, dtype=np.float64)
    np_cnt = 0
    for t in range(st, n):
        if y[t] > 0.0:
            zd = z_arr[t] if z_arr[t] > 1e-4 else max(z_cur, 1.0)
            pos_u[np_cnt] = min(15.0, y[t] / zd)
            pos_w[np_cnt] = decay_rho ** float(n - 1 - t)
            np_cnt += 1

    geb_w = 6.0 / (6.0 + float(np_cnt))

    st_e = max(0, n - 280)
    y_e = y[st_e:n]
    w_e = np.empty(len(y_e), dtype=np.float64)
    for i in range(len(y_e)):
        w_e[i] = decay_rho ** float(len(y_e) - 1 - i)
    q_emp_glob = _weighted_quantiles_nb(y_e, w_e, qs)

    q_emp_ph = np.empty((max(m, 1), nq), dtype=np.float64)
    if m > 1 and len(y_e) >= 4 * m:
        for ph in range(m):
            rem_ph = (ph - st_e) % m
            cnt_p = (len(y_e) - 1 - rem_ph) // m + 1 if rem_ph < len(y_e) else 0
            if cnt_p >= 6:
                yv_p = np.empty(cnt_p, dtype=np.float64)
                wv_p = np.empty(cnt_p, dtype=np.float64)
                for j in range(cnt_p):
                    idx_e = rem_ph + j * m
                    yv_p[j] = y_e[idx_e]
                    wv_p[j] = w_e[idx_e]
                qp = _weighted_quantiles_nb(yv_p, wv_p, qs)
                w_ph = float(cnt_p) / (float(cnt_p) + 12.0)
                for qi in range(nq):
                    q_emp_ph[ph, qi] = w_ph * qp[qi] + (1.0 - w_ph) * q_emp_glob[qi]
            else:
                for qi in range(nq):
                    q_emp_ph[ph, qi] = q_emp_glob[qi]
    else:
        for ph in range(max(m, 1)):
            for qi in range(nq):
                q_emp_ph[ph, qi] = q_emp_glob[qi]

    Q_hurdle = np.empty((H, nq), dtype=np.float64)
    Q_emp = np.empty((H, nq), dtype=np.float64)
    pos_u_s = pos_u[:np_cnt]
    pos_w_s = pos_w[:np_cnt]

    for k in range(H):
        ph = (n + k) % m if m > 1 else 0
        rf = phase_fac[ph] if m > 1 else 1.0
        p_k = min(0.995, max(0.002, p_cur * (rf ** 0.7)))
        z_k = max(1e-4, z_cur * (rf ** 0.3))
        p_zero = 1.0 - p_k
        for qi in range(nq):
            tau = qs[qi]
            Q_emp[k, qi] = q_emp_ph[ph, qi]
            if tau <= p_zero or np_cnt == 0:
                Q_hurdle[k, qi] = 0.0
            else:
                tau_pos = min(0.999, max(0.001, (tau - p_zero) / max(p_k, 1e-6)))
                q_arr = _weighted_quantiles_nb(pos_u_s, pos_w_s, np.array([tau_pos]))
                u_prior = 0.5 + 0.5 * (-math.log(max(1.0 - tau_pos, 1e-4)))
                u_geb = (1.0 - geb_w) * q_arr[0] + geb_w * u_prior
                Q_hurdle[k, qi] = max(0.0, z_k * u_geb)

    return Q_hurdle, Q_emp


def _wquant_fast(vals: np.ndarray, weights: np.ndarray, qs: np.ndarray) -> np.ndarray:
    n = len(vals)
    if n == 0:
        return np.zeros(len(qs), dtype=np.float64)
    order = np.argsort(vals)
    sv = vals[order]
    sw = weights[order]
    tot = float(np.sum(sw))
    if tot <= 1e-12:
        return np.quantile(sv, qs)
    cdf = np.cumsum(sw) / tot
    return np.interp(qs, cdf, sv)


def _dual_channel_phase(
    y: np.ndarray, m: int, shrink_p: float = 8.0, shrink_z: float = 6.0
) -> tuple[np.ndarray, np.ndarray]:
    """Separate Empirical Bayes seasonal factors for occurrence probability and positive size."""
    if m <= 1 or len(y) < 3 * m:
        return np.ones(max(m, 1), dtype=np.float64), np.ones(max(m, 1), dtype=np.float64)
    w_len = min(len(y), max(364, 10 * m))
    ys = y[-w_len:]
    st = len(y) - w_len
    occ = (ys > 0.0).astype(np.float64)
    g_p = float(np.mean(occ))
    pos_vals = ys[ys > 0.0]
    g_z = float(np.mean(pos_vals)) if len(pos_vals) > 0 else 1.0
    if g_p <= 1e-6 or g_z <= 1e-8:
        return np.ones(m, dtype=np.float64), np.ones(m, dtype=np.float64)

    fac_p = np.ones(m, dtype=np.float64)
    fac_z = np.ones(m, dtype=np.float64)
    idx_all = (st + np.arange(w_len)) % m
    for ph in range(m):
        mask = idx_all == ph
        cnt = float(np.sum(mask))
        if cnt < 1.0:
            continue
        p_post = (float(np.sum(occ[mask])) + shrink_p * g_p) / (cnt + shrink_p)
        fac_p[ph] = float(np.clip(p_post / g_p, 0.20, 3.0))
        ym_pos = ys[mask]
        ym_pos = ym_pos[ym_pos > 0.0]
        z_post = (float(np.sum(ym_pos)) + shrink_z * g_z) / (float(len(ym_pos)) + shrink_z)
        fac_z[ph] = float(np.clip(z_post / g_z, 0.35, 2.5))

    fac_p /= max(float(np.mean(fac_p)), 1e-6)
    fac_z /= max(float(np.mean(fac_z)), 1e-6)
    return fac_p, fac_z


def _bayesian_survival_weight(
    y: np.ndarray,
    p_base: float,
    prior_dead: float = 0.04,
    decay_rate: float = 0.08,
    smooth: bool = True,
) -> float:
    """Continuous Bayesian survival weight for trailing zero-demand obsolescence."""
    nz = np.flatnonzero(y > 0.0)
    if len(nz) == 0:
        return 0.0
    a_n = int(len(y) - 1 - nz[-1])
    if a_n <= 1:
        return 1.0
    p_eff = float(np.clip(p_base, 0.01, 0.90))
    like_act = math.exp(max(a_n * math.log(1.0 - p_eff), -50.0))
    post_act = (1.0 - prior_dead) * like_act / ((1.0 - prior_dead) * like_act + prior_dead)
    if smooth:
        excess = max(0.0, float(a_n) - 0.5 / max(p_eff, 0.05))
        damp = math.exp(-decay_rate * excess * p_eff)
        return float(np.clip(post_act * damp, 0.08, 1.0))
    if a_n < 1.5 / p_eff:
        return 1.0
    return float(np.clip(post_act, 0.10, 1.0))


def _precompute_shared_hurdle(
    y: np.ndarray,
    m: int,
    qs: np.ndarray,
    decay_rho: float = 0.988,
    tail_thr: float = 0.12,
    use_dual_phase: bool = True,
    shrink_p: float = 8.0,
    shrink_z: float = 6.0,
) -> dict[str, Any]:
    """Precompute shared empirical phase quantiles, dual-phase factors, and size level."""
    n = len(y)
    om_vec = np.clip(np.minimum(qs, 1.0 - qs) / max(tail_thr, 1e-4), 0.0, 1.0)
    z_arr, z_cur = _fit_size_level_nb(y)
    if use_dual_phase and m > 1:
        fac_p, fac_z = _dual_channel_phase(y, m, shrink_p=shrink_p, shrink_z=shrink_z)
    else:
        fac_p = np.ones(max(m, 1), dtype=np.float64)
        fac_z = np.ones(max(m, 1), dtype=np.float64)

    st = max(0, n - 400)
    y_sub = y[st:n]
    z_sub = z_arr[st:n]
    pos_idx = np.flatnonzero(y_sub > 0.0)
    np_cnt = len(pos_idx)
    if np_cnt > 0:
        zd = np.where(z_sub[pos_idx] > 1e-4, z_sub[pos_idx], max(z_cur, 1.0))
        pos_u = np.minimum(15.0, y_sub[pos_idx] / zd)
        pos_w_rec = decay_rho ** (len(y_sub) - 1 - pos_idx).astype(np.float64)
        ord_p = np.argsort(pos_u)
        su = pos_u[ord_p]
        sw_rec = pos_w_rec[ord_p]
        cdf_rec = np.cumsum(sw_rec) / max(float(np.sum(sw_rec)), 1e-12)
        cdf_full = np.arange(1, np_cnt + 1, dtype=np.float64) / float(np_cnt)
    else:
        su = cdf_rec = cdf_full = np.array([1.0], dtype=np.float64)

    st_e = max(0, n - 365)
    y_e = y[st_e:n]
    w_e_rec = decay_rho ** np.arange(len(y_e) - 1, -1, -1, dtype=np.float64)
    q_emp_rec = _wquant_fast(y_e, w_e_rec, qs)
    q_emp_full = np.quantile(y_e, qs)
    q_emp_glob = om_vec * q_emp_rec + (1.0 - om_vec) * q_emp_full

    q_emp_ph = np.tile(q_emp_glob, (max(m, 1), 1))
    if m > 1 and len(y_e) >= 3 * m:
        idx_e = (st_e + np.arange(len(y_e))) % m
        for ph in range(m):
            msk = idx_e == ph
            cnt_p = int(np.sum(msk))
            if cnt_p >= 5:
                qp_rec = _wquant_fast(y_e[msk], w_e_rec[msk], qs)
                qp = om_vec * qp_rec + (1.0 - om_vec) * np.quantile(y_e[msk], qs)
                w_ph = float(cnt_p) / (float(cnt_p) + 10.0)
                q_emp_ph[ph] = w_ph * qp + (1.0 - w_ph) * q_emp_glob

    return {
        "z_arr": z_arr,
        "z_cur": z_cur,
        "fac_p": fac_p,
        "fac_z": fac_z,
        "np_cnt": np_cnt,
        "su": su,
        "cdf_rec": cdf_rec,
        "cdf_full": cdf_full,
        "om_vec": om_vec,
        "q_emp_ph": q_emp_ph,
    }


def _hurdle_from_shared(
    sh: dict[str, Any],
    n: int,
    p_h: np.ndarray,
    z_h: np.ndarray,
    m: int,
    H: int,
    qs: np.ndarray,
    hurdle_emp_w: float = 0.55,
) -> np.ndarray:
    """Assemble recency-centered, EB-stabilized Conformal Hurdle quantiles."""
    nq = len(qs)
    np_cnt = sh["np_cnt"]
    geb_w = 5.0 / (5.0 + float(np_cnt))
    Q_hurdle = np.zeros((H, nq), dtype=np.float64)
    Q_emp = np.empty((H, nq), dtype=np.float64)
    cal_mult = np.where(qs > 0.5, (np_cnt + 1.0) / max(float(np_cnt), 1.0), 1.0)

    su, cdf_rec, cdf_full, om_vec = sh["su"], sh["cdf_rec"], sh["cdf_full"], sh["om_vec"]
    q_emp_ph = sh["q_emp_ph"]

    for k in range(H):
        ph = (n + k) % m if m > 1 else 0
        Q_emp[k] = q_emp_ph[ph]
        if np_cnt == 0:
            continue
        pk = float(np.clip(p_h[k], 0.001, 0.998))
        zk = max(1e-5, float(z_h[k]))
        p_zero = 1.0 - pk
        act = qs > p_zero
        if np.any(act):
            tp = np.clip((qs[act] - p_zero) / max(pk, 1e-6), 0.001, 0.999)
            tp_cal = np.minimum(0.999, tp * cal_mult[act])
            q_r = np.interp(tp_cal, cdf_rec, su)
            q_pos = om_vec[act] * q_r + (1.0 - om_vec[act]) * np.interp(tp_cal, cdf_full, su)
            u_prior = 0.5 + 0.5 * (-np.log(np.maximum(1.0 - tp, 1e-4)))
            Q_hurdle[k, act] = np.maximum(0.0, zk * ((1.0 - geb_w) * q_pos + geb_w * u_prior))

    return np.sort(np.maximum(0.0, hurdle_emp_w * Q_hurdle + (1.0 - hurdle_emp_w) * Q_emp), axis=1)


def _detect_causal_regime_start(
    y: np.ndarray,
    L: int,
    thr_occ: float = 0.22,
    min_tail_mult: int = 3,
) -> int:
    """Strictly causal occurrence-regime changepoint detector on historical demand.

    Identifies the longest trailing segment matching the recent active/quiet regime,
    excising stale zero-outage prefixes or pre-obsolescence active regimes before
    forming block-conformal cumulative lead-time calibration pools.
    """
    n = len(y)
    min_seg = max(min_tail_mult * L, 24)
    if n < 2 * min_seg:
        return 0

    occ = (y > 0.0).astype(np.float64)
    w_rec = min(n // 2, max(2 * L, 24))
    p_rec = float(np.mean(occ[-w_rec:]))

    if p_rec >= 0.92:
        cs_occ = np.concatenate([[0.0], np.cumsum(occ)])
        blk = max(6, min(L, 12))
        cut = 0
        for pos in range(n - min_seg, blk - 1, -1):
            win_p = (cs_occ[pos] - cs_occ[pos - blk]) / float(blk)
            if win_p < 0.65:
                cut = pos
                break
        if cut > 0 and (n - cut) >= min_seg:
            return cut

    cs = np.concatenate([[0.0], np.cumsum(occ)])
    best_gap = 0.0
    best_s = 0
    step = max(1, (n - 2 * min_seg) // 40)
    for s in range(min_seg, n - min_seg + 1, step):
        p_l = cs[s] / float(s)
        p_r = (cs[n] - cs[s]) / float(n - s)
        gap = abs(p_r - p_l)
        if gap > best_gap:
            best_gap = gap
            best_s = s
    if best_gap >= thr_occ and (n - best_s) >= min_seg:
        return best_s
    return 0


def _block_conformal_cum_quantiles(
    y_raw: np.ndarray,
    pt_h: np.ndarray,
    Q_step: np.ndarray,
    L: int,
    qs: np.ndarray,
    decay_rho: float = 0.975,
    tail_thr: float = 0.12,
    cum_block_w: float = 0.95,
    cum_scale_cap: float = 2.5,
    snap_integer: bool = True,
    tail_fs_boost: float = 0.0,
) -> np.ndarray:
    """Regime-adaptive correlated lead-time cumulative demand quantiles :math:`D_L = \\sum_{k=1}^L y_{n+k}`.

    Blends regime-filtered causal overlapping :math:`L`-step historical block sums
    (preserving multi-step burst autocorrelation while excising stale outage or
    pre-obsolescence regimes) with deterministic AR(1) Gaussian-copula stratified
    quasi-Monte-Carlo convolution of the per-step predictive quantiles.
    """
    y = np.maximum(np.asarray(y_raw, dtype=np.float64), 0.0)
    is_int = bool(snap_integer and np.all(np.abs(y - np.round(y)) < 1e-6))
    n = len(y)

    if L == 1:
        q1 = np.sort(np.maximum(0.0, Q_step[0]))
        return np.round(q1) if is_int else q1

    # Deterministic 64-draw AR(1) copula stratified quasi-MC convolution
    u_base = (np.arange(64, dtype=np.float64) + 0.5) / 64.0
    rng = np.random.default_rng(12345)
    q_lo = np.zeros((L, 1), dtype=np.float64)
    q_hi = np.maximum(Q_step[:, -1:], pt_h[:, None] * 2.0) * 1.15
    q_knots = np.concatenate([q_lo, Q_step, q_hi], axis=1)
    t_knots = np.concatenate([[0.0], qs, [1.0]])

    rho1 = 0.0
    if n >= 16:
        yw = y[-min(n, 200) :]
        y0, y1 = yw[:-1] - np.mean(yw[:-1]), yw[1:] - np.mean(yw[1:])
        den = float(np.sqrt(np.sum(y0 * y0) * np.sum(y1 * y1)))
        if den > 1e-12:
            rho1 = float(np.clip(np.sum(y0 * y1) / den, 0.0, 0.85))

    sim_cum = np.zeros(64, dtype=np.float64)
    if rho1 > 0.15:
        z = rng.standard_normal((64, L))
        g = np.empty_like(z)
        g[:, 0] = z[:, 0]
        s_inn = math.sqrt(max(1.0 - rho1 * rho1, 1e-6))
        for k in range(1, L):
            g[:, k] = rho1 * g[:, k - 1] + s_inn * z[:, k]
        for k in range(L):
            ranks = np.argsort(np.argsort(g[:, k]))
            sim_cum += np.interp(u_base[ranks], t_knots, q_knots[k])
    else:
        for k in range(L):
            sim_cum += np.interp(rng.permutation(u_base), t_knots, q_knots[k])
    q_conv = np.quantile(sim_cum, qs)

    # Regime-filtered causal overlapping L-step historical block sums
    cut = _detect_causal_regime_start(y, L, thr_occ=0.22, min_tail_mult=3)
    y_blk = y[cut:]
    if len(y_blk) < L + 8:
        out = np.sort(np.maximum(0.0, q_conv))
        return np.round(out) if is_int else out

    cs = np.concatenate([[0.0], np.cumsum(y_blk)])
    blocks = cs[L:] - cs[:-L]
    if len(blocks) > 365:
        blocks = blocks[-365:]
    nb = len(blocks)
    w_rec = decay_rho ** np.arange(nb - 1, -1, -1, dtype=np.float64)

    q_eff = qs.copy()
    if tail_fs_boost > 0.0:
        ne = max(18.0, float(nb) / max(float(L) * 0.5, 1.0))
        for qi, tau in enumerate(qs):
            if tau >= 0.85:
                q_eff[qi] = min(0.998, (ne + tail_fs_boost) * tau / ne)
            elif tau <= 0.15:
                q_eff[qi] = max(0.001, ((ne + 1.0) * tau - 1.0) / ne)

    q_blk_rec = _wquant_fast(blocks, w_rec, q_eff)
    if cut > 0:
        q_blk = q_blk_rec
    else:
        om = np.clip(np.minimum(qs, 1.0 - qs) / max(tail_thr, 1e-4), 0.0, 1.0)
        q_blk = om * q_blk_rec + (1.0 - om) * np.quantile(blocks, q_eff)

    hist_mean = float(np.sum(w_rec * blocks) / max(float(np.sum(w_rec)), 1e-12))
    pred_sum = float(np.sum(pt_h))
    if hist_mean > 1e-6 and pred_sum >= 0.0:
        sb = float(nb) / (float(nb) + 16.0)
        ratio = float(np.clip(sb * (pred_sum / hist_mean) + (1.0 - sb), 1.0 / cum_scale_cap, cum_scale_cap))
        q_blk_scaled = q_blk * ratio
    else:
        q_blk_scaled = q_blk

    p_zero_blk = float(np.sum(w_rec * (blocks <= 1e-9)) / max(float(np.sum(w_rec)), 1e-12))
    if p_zero_blk > 0.0:
        for qi, tau in enumerate(qs):
            if tau <= p_zero_blk:
                q_blk_scaled[qi] = 0.0

    w_b = cum_block_w * (float(nb) / (float(nb) + 12.0))
    q_out = np.sort(np.maximum(0.0, w_b * q_blk_scaled + (1.0 - w_b) * q_conv))
    return np.round(q_out) if is_int else q_out


def _is_trending_count_series(y: np.ndarray, acf_thr: float = 0.85) -> bool:
    """Strictly causal gate for persistent monotonic count trajectories."""
    w = y[-min(len(y), 90) :]
    if len(w) < 16:
        return False
    if float(np.mean(w[-min(len(w), 28) :] > 0.0)) < 0.70:
        return False
    if float(np.mean(np.diff(w) >= -1e-9)) < 0.85:
        return False
    w0 = w[:-1] - np.mean(w[:-1])
    w1 = w[1:] - np.mean(w[1:])
    denom = float(np.sqrt(np.sum(w0 * w0) * np.sum(w1 * w1)))
    if denom <= 1e-12:
        return False
    return float(np.sum(w0 * w1) / denom) >= acf_thr


def _trend_renewal_forecast(
    y: np.ndarray,
    H: int,
    qs: np.ndarray,
    phi: float = 0.85,
    decay_rho: float = 0.988,
    is_int: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Damped-trend local-volatility conformal forecaster for non-stationary counts."""
    n = len(y)
    nz = np.flatnonzero(y > 0.0)
    if len(nz) < 8:
        mu = float(np.mean(y))
        pt = np.full(H, mu, dtype=np.float64)
        q = _vec_quantiles_nb(y, qs)
        return pt, np.tile(q, (H, 1)), np.sort(q * H)

    yw = y[-min(n, 240) :]
    nw = len(yw)
    lv_hist, tr_hist, vol_hist = _damped_holt_state_nb(yw, phi)
    lv = float(lv_hist[-1])
    tr = float(tr_hist[-1])
    sig = float(vol_hist[-1])

    phi_sums = np.cumsum(phi ** np.arange(1, H + 1, dtype=np.float64))
    pt = np.maximum(0.0, lv + tr * phi_sums)
    p_rec = float(np.mean(yw[-min(nw, 28) :] > 0.0))
    if p_rec < 0.70:
        pt = pt * p_rec

    t_start = max(8, nw // 4)
    t_end = nw - H
    q_step = np.empty((H, len(qs)), dtype=np.float64)
    if t_end - t_start >= 8:
        origs = np.arange(t_start, t_end)
        w_o = decay_rho ** (t_end - 1 - origs).astype(np.float64)
        F_mat = np.maximum(0.0, lv_hist[origs, None] + tr_hist[origs, None] * phi_sums[None, :])
        Y_mat = yw[origs[:, None] + np.arange(1, H + 1)[None, :]]
        v_o = np.maximum(vol_hist[origs], 1e-3)
        cum_res = (np.sum(Y_mat, axis=1) - np.sum(F_mat, axis=1)) / v_o
        q_cum = np.sort(np.maximum(0.0, float(np.sum(pt)) + sig * _wquant_fast(cum_res, w_o, qs)))
        Z_mat = (Y_mat - F_mat) / v_o[:, None]
        for k in range(H):
            q_step[k] = np.maximum(0.0, pt[k] + sig * _wquant_fast(Z_mat[:, k], w_o, qs))
        q_step = np.sort(q_step, axis=1)
    else:
        res1 = yw[1:] - np.maximum(0.0, lv_hist[:-1] + phi * tr_hist[:-1])
        q1 = np.quantile(res1, qs)
        for k in range(H):
            q_step[k] = np.maximum(0.0, pt[k] + q1 * math.sqrt(k + 1.0))
        q_step = np.sort(q_step, axis=1)
        q_cum = np.sort(np.maximum(0.0, float(np.sum(pt)) + q1 * math.sqrt(float(H)) * float(H) * 0.5))

    if is_int:
        q_step = np.round(q_step)
        q_cum = np.round(q_cum)
    return pt, q_step, q_cum


def _fit_intermittent_family(
    y_raw: np.ndarray,
    H: int,
    m: int,
    qs: np.ndarray,
    method: str,
    use_geb_phase: bool = True,
    max_history: int = 730,
) -> tuple[np.ndarray, np.ndarray]:
    nz = np.flatnonzero(y_raw > 0)
    if len(nz) == 0:
        return np.zeros(H, dtype=np.float64), np.zeros((H, len(qs)), dtype=np.float64)
    y = y_raw[int(nz[0]) :].astype(np.float64)
    if len(y) > max_history:
        y = y[-max_history:]
    n = len(y)
    if not np.any(y > 0.0):
        return np.zeros(H, dtype=np.float64), np.zeros((H, len(qs)), dtype=np.float64)
    if n < 10:
        mu = float(np.mean(y))
        q = _vec_quantiles_nb(y, qs)
        return np.full(H, mu, dtype=np.float64), np.tile(q, (H, 1))

    is_croston_family = method in ("croston_classic", "croston_sba", "croston_optimized")
    if method == "croston_classic":
        z_arr, f_base, p_cur, z_cur = _croston_right_censored(y, 0.1, 0.1, 1.0)
    elif method == "croston_sba":
        z_arr, f_base, p_cur, z_cur = _croston_right_censored(y, 0.1, 0.1, 0.95)
    elif method == "croston_optimized":
        az_opt, ap_opt, sf_opt = _optimize_croston_block_l1_nb(y)
        z_arr, f_base, p_cur, z_cur = _croston_right_censored(y, az_opt, ap_opt, sf_opt)
    elif method == "tsb":
        best_sse = np.inf
        best = None
        for ad in (0.04, 0.10, 0.22):
            for ap in (0.03, 0.08, 0.18, 0.35):
                res = _tsb_core_nb(y, ad, ap)
                if best is None or (np.isfinite(res[6]) and res[6] < best_sse):
                    best_sse = res[6]
                    best = res
        _, z_arr, _, f_base, p_cur, z_cur, _ = best
    elif method == "adida":
        adi = max(1, int(round(n / max(float(np.sum(y > 0.0)), 1.0))))
        adi = min(adi, max(1, n // 4))
        best_sse = np.inf
        best = None
        for al in (0.05, 0.15, 0.30, 0.50):
            res = _adida_core_nb(y, adi, al)
            if best is None or (np.isfinite(res[2]) and res[2] < best_sse):
                best_sse = res[2]
                best = res
        _, f_base, _ = best
        _, z_arr, _, _, p_cur, _, _ = _tsb_core_nb(y, 0.08, 0.08)
        z_cur = f_base / max(p_cur, 1e-4)
    elif method == "imapa":
        adi = max(1, int(round(n / max(float(np.sum(y > 0.0)), 1.0))))
        max_k = min(max(adi, 2), max(2, n // 4), 14)
        ks = sorted(set([1, 2, max(1, max_k // 2), max_k]))
        f_acc = 0.0
        for ak in ks:
            best_sse = np.inf
            best = None
            for al in (0.08, 0.20, 0.40):
                res = _adida_core_nb(y, ak, al)
                if best is None or (np.isfinite(res[2]) and res[2] < best_sse):
                    best_sse = res[2]
                    best = res
            if best is not None:
                f_acc += best[1]
        f_base = f_acc / len(ks)
        _, z_arr, _, _, p_cur, _, _ = _tsb_core_nb(y, 0.08, 0.08)
        z_cur = f_base / max(p_cur, 1e-4)
    else:
        raise ValueError(f"Unknown intermittent method: {method!r}")

    if is_croston_family:
        # Causal recent-window empirical anchor prevents smoothing-lag drift on shifting rates
        w_rec = min(n, max(28, 3 * H))
        mu_rec = float(np.mean(y[-w_rec:]))
        f_base = 0.80 * f_base + 0.20 * mu_rec
    else:
        nz_y = np.flatnonzero(y > 0.0)
        if len(nz_y) > 0:
            trail_z = n - 1 - int(nz_y[-1])
            if trail_z >= 4:
                p_emp = float(np.mean(y[-min(n, 90) :] > 0.0))
                p_cur = min(p_cur, max(p_emp, 0.002))

    phase_fac = (
        _geb_phase_factors_nb(y, m, 18.0)
        if (use_geb_phase and m > 1)
        else np.ones(max(m, 1), dtype=np.float64)
    )
    pt = np.empty(H, dtype=np.float64)
    for k in range(H):
        ph = (n + k) % m if m > 1 else 0
        pt[k] = max(0.0, f_base * phase_fac[ph])

    Q_hurdle, Q_emp = _hurdle_conformal_quantiles_nb(
        y, z_arr, p_cur, z_cur, phase_fac, m, H, qs, 0.996
    )
    Q_out = np.sort(0.55 * Q_hurdle + 0.45 * Q_emp, axis=1)
    return pt, Q_out


def _fit_conformal_renewal(
    y_raw: np.ndarray,
    H: int,
    m: int,
    qs: np.ndarray,
    use_geb_phase: bool = True,
    max_history: int = 730,
    arrival_rho: float = 0.88,
    time_rho: float = 0.985,
    obs_prior_dead: float = 0.04,
    obs_decay_rate: float = 0.08,
    snap_integer: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standalone Exact Discrete NB Renewal DP + Bayesian Survival + Dual-Phase + Block-Conformal."""
    y_clean = np.maximum(np.asarray(y_raw, dtype=np.float64), 0.0)
    is_int = bool(snap_integer and np.all(np.abs(y_clean - np.round(y_clean)) < 1e-6))
    nz = np.flatnonzero(y_clean > 0.0)
    if len(nz) == 0:
        return (
            np.zeros(H, dtype=np.float64),
            np.zeros((H, len(qs)), dtype=np.float64),
            np.zeros(len(qs), dtype=np.float64),
        )
    y = y_clean[int(nz[0]) :]
    if len(y) > max_history:
        y = y[-max_history:]
    n = len(y)
    if _is_trending_count_series(y, acf_thr=0.85):
        return _trend_renewal_forecast(y, H, qs, phi=0.85, decay_rho=0.988, is_int=is_int)
    if n < 10:
        mu = float(np.mean(y))
        q = _vec_quantiles_nb(y, qs)
        pt = np.full(H, mu, dtype=np.float64)
        q_step = np.tile(q, (H, 1))
        if is_int:
            q_step = np.round(q_step)
        q_cum = _block_conformal_cum_quantiles(y_clean, pt, q_step, H, qs, snap_integer=snap_integer)
        return pt, q_step, q_cum

    sh = _precompute_shared_hurdle(
        y,
        m,
        qs,
        decay_rho=0.988,
        tail_thr=0.12,
        use_dual_phase=(use_geb_phase and m > 1),
        shrink_p=8.0,
        shrink_z=6.0,
    )
    p_raw = _exact_nb_renewal_probs_nb(y, H, arrival_rho, time_rho)
    p_raw = p_raw * _bayesian_survival_weight(
        y, float(np.mean(p_raw)), prior_dead=obs_prior_dead, decay_rate=obs_decay_rate, smooth=True
    )
    phs = (n + np.arange(H)) % m if (use_geb_phase and m > 1) else np.zeros(H, dtype=np.int64)
    p_h = np.clip(p_raw * sh["fac_p"][phs], 0.001, 0.998)
    # Preserve cycle-average occurrence rate when upper clipping occurs on high-duty-cycle diurnal series
    mean_raw = float(np.mean(p_raw))
    mean_ph = float(np.mean(p_h))
    if use_geb_phase and m > 1 and mean_raw > 0.5 and mean_ph < mean_raw:
        p_h = np.clip(p_h * (mean_raw / max(mean_ph, 1e-6)), 0.001, 0.998)
    z_h = np.maximum(1e-5, sh["z_cur"] * sh["fac_z"][phs])
    pt = np.maximum(0.0, p_h * z_h)
    q_step = _hurdle_from_shared(sh, n, p_h, z_h, m, H, qs, hurdle_emp_w=0.55)
    if is_int:
        q_step = np.round(q_step)
    q_cum = _block_conformal_cum_quantiles(y_clean, pt, q_step, H, qs, snap_integer=snap_integer)
    return pt, q_step, q_cum


def _pinball_matrix_loss(y_true: np.ndarray, q_hat: np.ndarray, qs: np.ndarray) -> float:
    d = y_true[:, None] - q_hat
    loss = np.where(d >= 0.0, qs[None, :] * d, (qs[None, :] - 1.0) * d)
    return 2.0 * float(np.sum(loss)) / len(qs)


def _pinball_1d_loss(y_val: float, q_hat: np.ndarray, qs: np.ndarray) -> float:
    d = y_val - q_hat
    loss = np.where(d >= 0.0, qs * d, (qs - 1.0) * d)
    return 2.0 * float(np.sum(loss)) / len(qs)


def _run_expert_bank(
    y: np.ndarray,
    y_full_for_cum: np.ndarray,
    H: int,
    m: int,
    qs: np.ndarray,
    experts: list[str],
    use_geb_phase: bool,
    is_int: bool,
    need_cum: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    n = len(y)
    sh = _precompute_shared_hurdle(
        y,
        m,
        qs,
        decay_rho=0.988,
        tail_thr=0.12,
        use_dual_phase=(use_geb_phase and m > 1),
        shrink_p=8.0,
        shrink_z=6.0,
    )
    phs = (n + np.arange(H)) % m if (use_geb_phase and m > 1) else np.zeros(H, dtype=np.int64)
    fp = sh["fac_p"][phs]
    fz = sh["fac_z"][phs]

    pts: list[np.ndarray] = []
    qsteps: list[np.ndarray] = []
    qcums: list[np.ndarray] = []

    for ex in experts:
        if ex == "croston_sba":
            _, _, _, f_base, p_cur, _ = _croston_core_nb(y, 0.1, 0.1, 0.95)
            p_raw = np.full(H, max(float(p_cur), 0.002), dtype=np.float64)
            p_raw = p_raw * _bayesian_survival_weight(y, float(p_cur), smooth=True)
            z_base = max(float(f_base) / max(float(p_cur), 1e-4), 1e-5)
            p_h = np.clip(p_raw * fp, 0.001, 0.998)
            z_h = np.maximum(1e-5, z_base * fz)
            pt = p_h * z_h
            q_step = _hurdle_from_shared(sh, n, p_h, z_h, m, H, qs, hurdle_emp_w=0.55)
            if is_int:
                q_step = np.round(q_step)
            q_cum = (
                _block_conformal_cum_quantiles(y_full_for_cum, pt, q_step, H, qs, snap_integer=is_int)
                if need_cum
                else np.zeros(len(qs), dtype=np.float64)
            )
            pts.append(pt)
            qsteps.append(q_step)
            qcums.append(q_cum)
        elif ex == "trend_renewal":
            pt, q_step, q_cum = _trend_renewal_forecast(y, H, qs, phi=0.85, decay_rho=0.988, is_int=is_int)
            pts.append(pt)
            qsteps.append(q_step)
            qcums.append(q_cum)
        else:
            if ex == "exact_nb_renewal":
                p_raw = _exact_nb_renewal_probs_nb(y, H, 0.88, 0.985)
            elif ex == "markov_hawkes":
                p_raw = _markov_hawkes_probs_nb(y, H, 8.0, 0.55)
            elif ex == "survival_tsb":
                best_sse = 1e30
                best_p = float(np.mean(y > 0.0))
                for ad in (0.05, 0.15, 0.30):
                    for ap in (0.04, 0.12, 0.25, 0.40):
                        res = _tsb_core_nb(y, ad, ap)
                        if res[6] < best_sse:
                            best_sse = res[6]
                            best_p = float(res[4])
                p_raw = np.full(H, best_p, dtype=np.float64)
            else:
                raise ValueError(f"Unknown expert: {ex!r}")

            p_raw = p_raw * _bayesian_survival_weight(y, float(np.mean(p_raw)), smooth=True)
            p_h = np.clip(p_raw * fp, 0.001, 0.998)
            mean_raw = float(np.mean(p_raw))
            mean_ph = float(np.mean(p_h))
            if use_geb_phase and m > 1 and mean_raw > 0.5 and mean_ph < mean_raw:
                p_h = np.clip(p_h * (mean_raw / max(mean_ph, 1e-6)), 0.001, 0.998)
            z_h = np.maximum(1e-5, sh["z_cur"] * fz)
            pt = p_h * z_h
            q_step = _hurdle_from_shared(sh, n, p_h, z_h, m, H, qs, hurdle_emp_w=0.55)
            if is_int:
                q_step = np.round(q_step)
            q_cum = (
                _block_conformal_cum_quantiles(y_full_for_cum, pt, q_step, H, qs, snap_integer=is_int)
                if need_cum
                else np.zeros(len(qs), dtype=np.float64)
            )
            pts.append(pt)
            qsteps.append(q_step)
            qcums.append(q_cum)

    return pts, qsteps, qcums


def _run_auto_intermittent_full(
    y_raw: np.ndarray,
    H: int,
    m: int,
    qs: np.ndarray,
    use_geb_phase: bool = True,
    max_history: int = 730,
    snap_integer: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flagship multi-origin causal pinball-loss CV Hedge across intermittent & renewal experts."""
    y_clean = np.maximum(np.asarray(y_raw, dtype=np.float64), 0.0)
    is_int = bool(snap_integer and np.all(np.abs(y_clean - np.round(y_clean)) < 1e-6))
    nz = np.flatnonzero(y_clean > 0.0)
    if len(nz) == 0:
        return (
            np.zeros(H, dtype=np.float64),
            np.zeros((H, len(qs)), dtype=np.float64),
            np.zeros(len(qs), dtype=np.float64),
        )
    y = y_clean[int(nz[0]) :]
    if len(y) > max_history:
        y = y[-max_history:]
    n = len(y)
    if n < 12:
        mu = float(np.mean(y))
        q = _vec_quantiles_nb(y, qs)
        pt = np.full(H, mu, dtype=np.float64)
        q_step = np.tile(q, (H, 1))
        if is_int:
            q_step = np.round(q_step)
        q_cum = _block_conformal_cum_quantiles(y_clean, pt, q_step, H, qs, snap_integer=is_int)
        return pt, q_step, q_cum

    experts = ["croston_sba", "survival_tsb", "exact_nb_renewal", "markov_hawkes"]
    if _is_trending_count_series(y, acf_thr=0.85):
        experts.append("trend_renewal")

    pts_full, qs_full, qc_full = _run_expert_bank(
        y, y_clean, H, m, qs, experts, use_geb_phase=use_geb_phase, is_int=is_int, need_cum=True
    )

    last_va_q = None
    last_va_y = None
    if n >= max(24, H + 12):
        n_orig = 2 if n >= 2 * H + 16 else 1
        origins = [n - H - j * H for j in range(n_orig) if n - H - j * H >= 12]
        losses = np.zeros(len(experts), dtype=np.float64)
        for oi, orig in enumerate(origins):
            y_tr = y[:orig]
            y_va = y[orig : orig + H]
            h_va = len(y_va)
            va_sum = float(np.sum(y_va))
            _, q_vs, c_vs = _run_expert_bank(
                y_tr, y_tr, h_va, m, qs, experts, use_geb_phase=use_geb_phase, is_int=is_int, need_cum=True
            )
            if oi == 0:
                last_va_q = q_vs
                last_va_y = y_va
            for ei in range(len(experts)):
                l_st = _pinball_matrix_loss(y_va, q_vs[ei], qs)
                l_cm = _pinball_1d_loss(va_sum, c_vs[ei], qs)
                losses[ei] += 0.65 * l_st + 0.35 * l_cm

        l_min = max(float(np.min(losses)), 1e-8)
        w = np.exp(-3.5 * np.minimum(5.0, (losses - l_min) / l_min))
        w /= float(np.sum(w))
    else:
        w = np.full(len(experts), 1.0 / len(experts), dtype=np.float64)

    pt_out = np.tensordot(w, np.stack(pts_full, axis=0), axes=(0, 0))
    q_step_out = np.sort(np.tensordot(w, np.stack(qs_full, axis=0), axes=(0, 0)), axis=1)
    q_cum_out = np.sort(np.tensordot(w, np.stack(qc_full, axis=0), axes=(0, 0)))

    # Zero-extra-cost causal conformal quantile shift using the last validation origin
    if last_va_q is not None and last_va_y is not None:
        q_va_ens = np.sort(np.tensordot(w, np.stack(last_va_q, axis=0), axes=(0, 0)), axis=1)
        for qi, tau in enumerate(qs):
            err = last_va_y - q_va_ens[:, qi]
            adj = float(np.quantile(err, float(tau)))
            q_step_out[:, qi] = np.maximum(0.0, q_step_out[:, qi] + 0.20 * adj)
        q_step_out = np.sort(q_step_out, axis=1)

    if is_int:
        q_step_out = np.round(q_step_out)
        q_cum_out = np.round(q_cum_out)

    return (
        np.maximum(pt_out, 0.0),
        np.sort(np.maximum(q_step_out, 0.0), axis=1),
        np.sort(np.maximum(q_cum_out, 0.0)),
    )


def _run_auto_intermittent_quantiles(
    y_raw: np.ndarray,
    H: int,
    m: int,
    qs: np.ndarray,
    use_geb_phase: bool = True,
    max_history: int = 730,
) -> tuple[np.ndarray, np.ndarray]:
    pt, q_step, _ = _run_auto_intermittent_full(
        y_raw, H, m, qs, use_geb_phase=use_geb_phase, max_history=max_history
    )
    return pt, q_step


class _ConformalIntermittentBase(_Univariate):
    _method: str = "croston_sba"

    def __init__(
        self,
        season_length: int = 1,
        alpha: float = 0.1,
        use_geb_phase: bool = True,
        max_history: int = 730,
        seasonal_period: int | None = None,
    ):
        super().__init__(alpha=alpha)
        self.season_length = season_length
        self.seasonal_period = seasonal_period
        self.use_geb_phase = bool(use_geb_phase)
        self.max_history = int(max_history)
        self._fitted = False
        self._history: list[float] = []

    def _effective_m(self) -> int:
        m = self.season_length if self.seasonal_period is None else self.seasonal_period
        return max(1, int(m))

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _fit_intermittent_family(
            y,
            h,
            self._effective_m(),
            qs,
            self._method,
            use_geb_phase=self.use_geb_phase,
            max_history=self.max_history,
        )

    def _forecast_cumulative_impl(self, y: np.ndarray, lead_time: int, qs: np.ndarray) -> tuple[float, np.ndarray]:
        pt, q_step = self._forecast_quantiles_impl(y, lead_time, qs)
        pt = np.maximum(pt, 0.0)
        q_step = np.sort(np.maximum(q_step, 0.0), axis=1)
        q_cum = _block_conformal_cum_quantiles(y, pt, q_step, lead_time, qs, snap_integer=True)
        return float(np.sum(pt)), np.sort(np.maximum(q_cum, 0.0))

    def fit(self, y: np.ndarray) -> "_ConformalIntermittentBase":
        arr = _series(y, "y")
        self._history = arr.tolist()
        self._fitted = True
        return self

    def update(self, values: np.ndarray | float) -> "_ConformalIntermittentBase":
        self._check()
        self._history.extend(_series(values, "values").tolist())
        return self

    def _learn(self, values: np.ndarray) -> None:
        self._history.extend(np.asarray(values, dtype=np.float64).ravel().tolist())

    def _alphas_to_quantiles(self, alphas: tuple[float, ...]) -> tuple[np.ndarray, list[tuple[int, int]]]:
        q_set = {0.5}
        for a in alphas:
            q_set.add(round(0.5 * a, 10))
            q_set.add(round(1.0 - 0.5 * a, 10))
        qs = np.array(sorted(q_set), dtype=np.float64)
        pairs = []
        for a in alphas:
            li = int(np.argmin(np.abs(qs - round(0.5 * a, 10))))
            hi = int(np.argmin(np.abs(qs - round(1.0 - 0.5 * a, 10))))
            pairs.append((li, hi))
        return qs, pairs

    def forecast_quantiles(
        self,
        h: int,
        quantiles: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check()
        h_int = int(h)
        if h_int < 1:
            raise ValueError("h must be >= 1.")
        qs = np.asarray(quantiles, dtype=np.float64).ravel()
        if qs.size == 0 or np.any((qs <= 0.0) | (qs >= 1.0)):
            raise ValueError("quantiles must lie strictly in (0, 1).")
        order = np.argsort(qs)
        qs_sorted = qs[order]
        y_arr = np.asarray(self._history, dtype=np.float64)
        pt, q_sorted = self._forecast_quantiles_impl(y_arr, h_int, qs_sorted)
        pt = np.maximum(pt, 0.0)
        q_sorted = np.sort(np.maximum(q_sorted, 0.0), axis=1)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return pt, q_sorted[:, inv]

    def forecast_cumulative_quantiles(
        self,
        lead_time: int,
        quantiles: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
    ) -> tuple[float, np.ndarray]:
        """Forecast cumulative demand over lead time :math:`D_L = \\sum_{k=1}^L y_{n+k}`.

        Returns ``(expected_demand, quantile_array)`` with guaranteed non-negative,
        non-crossing cumulative demand quantiles (e.g., ``q=0.95`` is the 95%
        order-up-to / safety-stock level for lead time ``L``).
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
        pt_sum, q_sorted = self._forecast_cumulative_impl(y_arr, L, qs_sorted)
        pt_sum = max(0.0, float(pt_sum))
        q_sorted = np.sort(np.maximum(q_sorted, 0.0))
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return pt_sum, q_sorted[inv]

    def forecast_cumulative(
        self,
        lead_time: int,
        alpha: float | Sequence[float] | None = None,
        level: Sequence[float] | float | None = None,
    ) -> ForecastResult:
        """Forecast cumulative lead-time demand :math:`D_L` as a :class:`ForecastResult`."""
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
        qs, pairs = self._alphas_to_quantiles(al)
        pt_sum, q_cum = self.forecast_cumulative_quantiles(lead_time=lead_time, quantiles=qs)
        pt = np.array([pt_sum], dtype=np.float64)
        iv = np.empty((1, 2, len(al)), dtype=np.float64)
        for j, (li, hi) in enumerate(pairs):
            iv[0, 0, j] = min(float(q_cum[li]), pt_sum)
            iv[0, 1, j] = max(float(q_cum[hi]), pt_sum)
        if single:
            return ForecastResult(predictions=pt, intervals=iv[:, :, 0], alphas=al)
        return ForecastResult(predictions=pt, intervals=iv, alphas=al)

    def forecast_lead_times(
        self,
        lead_times: Sequence[int],
        quantiles: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
    ) -> dict[int, tuple[float, np.ndarray]]:
        """Forecast cumulative demand quantiles across multiple lead times ``L``."""
        self._check()
        out: dict[int, tuple[float, np.ndarray]] = {}
        for L in lead_times:
            l_int = int(L)
            out[l_int] = self.forecast_cumulative_quantiles(lead_time=l_int, quantiles=quantiles)
        return out

    def forecast(
        self,
        h: int,
        alpha: float | Sequence[float] | None = None,
        level: Sequence[float] | None = None,
    ) -> ForecastResult:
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
        qs, pairs = self._alphas_to_quantiles(al)
        pt, Q = self.forecast_quantiles(h=h, quantiles=qs)
        h_int = int(h)
        iv = np.empty((h_int, 2, len(al)), dtype=np.float64)
        for j, (li, hi) in enumerate(pairs):
            iv[:, 0, j] = np.minimum(Q[:, li], pt)
            iv[:, 1, j] = np.maximum(Q[:, hi], pt)
        if single:
            return ForecastResult(predictions=pt, intervals=iv[:, :, 0], alphas=al)
        return ForecastResult(predictions=pt, intervals=iv, alphas=al)

    def predict(self) -> float:
        return float(self.forecast(h=1, alpha=self.alpha).predictions[0])

    def predict_interval(self, alpha: float | Sequence[float] | None = None) -> np.ndarray:
        al, single = _levels(alpha, self.alpha)
        res = self.forecast(h=1, alpha=al[0] if single else list(al))
        return res.intervals[0]

    def run(
        self,
        y: np.ndarray,
        alpha: float | Sequence[float] | None = None,
        batch_size: int = 1,
    ) -> UnivariateResult:
        self._check()
        yv = _series(y, "y")
        al, single = _levels(alpha, self.alpha)
        bs = max(1, int(batch_size))
        T = len(yv)
        A = len(al)
        iv = np.empty((T, 2, A), dtype=np.float64)
        pt = np.empty(T, dtype=np.float64)
        qs, pairs = self._alphas_to_quantiles(al)
        for st in range(0, T, bs):
            en = min(st + bs, T)
            batch = yv[st:en]
            base = np.asarray(self._history, dtype=np.float64)
            for j in range(len(batch)):
                y_cur = base if j == 0 else np.concatenate([base, batch[:j]])
                p1, q1 = self._forecast_quantiles_impl(y_cur, 1, qs)
                p1 = np.maximum(p1, 0.0)
                q1 = np.sort(np.maximum(q1, 0.0), axis=1)
                pt[st + j] = float(p1[0])
                for a_i, (li, ui) in enumerate(pairs):
                    iv[st + j, 0, a_i] = min(float(q1[0, li]), pt[st + j])
                    iv[st + j, 1, a_i] = max(float(q1[0, ui]), pt[st + j])
            self._learn(batch)
        return UnivariateResult(intervals=iv[:, :, 0] if single else iv, predictions=pt, alphas=al, y=yv)


class ConformalCrostonClassic(_ConformalIntermittentBase):
    """Conformal replacement for ``CrostonClassic`` with Conformal Hurdle & Lead-Time Quantiles."""

    _method = "croston_classic"


class ConformalCrostonOptimized(_ConformalIntermittentBase):
    """Conformal replacement for ``CrostonOptimized`` with causal SSE alpha selection."""

    _method = "croston_optimized"


class ConformalCrostonSBA(_ConformalIntermittentBase):
    """Conformal replacement for ``CrostonSBA`` (Syntetos-Boylan Approximation)."""

    _method = "croston_sba"


class ConformalTSB(_ConformalIntermittentBase):
    """Conformal Teunter–Syntetos–Babai (2011) obsolescence-aware intermittent forecaster."""

    _method = "tsb"

    def __init__(
        self,
        season_length: int = 1,
        alpha: float = 0.1,
        use_geb_phase: bool = True,
        max_history: int = 730,
        seasonal_period: int | None = None,
        enforce_positivity: bool = True,
    ):
        super().__init__(
            season_length=season_length,
            alpha=alpha,
            use_geb_phase=use_geb_phase,
            max_history=max_history,
            seasonal_period=seasonal_period,
        )
        self.enforce_positivity = bool(enforce_positivity)


class ConformalADIDA(_ConformalIntermittentBase):
    """Conformal replacement for ``ADIDA`` (Aggregate-Disaggregate Intermittent Demand)."""

    _method = "adida"


class ConformalIMAPA(_ConformalIntermittentBase):
    """Conformal replacement for ``IMAPA`` (Multiple Aggregation Prediction Algorithm)."""

    _method = "imapa"


class ConformalRenewal(_ConformalIntermittentBase):
    """Conformal Discrete Negative-Binomial Renewal forecaster for intermittent demand.

    Replaces Monte-Carlo neural renewal models with a closed-form :math:`O(H^2)`
    Discrete Negative-Binomial Renewal Dynamic Program conditioned on trailing
    age :math:`a_n`, paired with recency-adaptive right-censored arrival
    estimation, continuous Bayesian survival attenuation, dual-channel seasonal
    Empirical Bayes, Conformal Hurdle per-step quantiles, and Block-Conformal
    cumulative lead-time demand calibration.
    """

    _method = "renewal"

    def __init__(
        self,
        season_length: int = 1,
        alpha: float = 0.1,
        use_geb_phase: bool = True,
        max_history: int = 730,
        seasonal_period: int | None = None,
        arrival_rho: float = 0.88,
        time_rho: float = 0.985,
        obs_prior_dead: float = 0.04,
        obs_decay_rate: float = 0.08,
        snap_integer: bool = True,
    ):
        super().__init__(
            season_length=season_length,
            alpha=alpha,
            use_geb_phase=use_geb_phase,
            max_history=max_history,
            seasonal_period=seasonal_period,
        )
        self.arrival_rho = float(arrival_rho)
        self.time_rho = float(time_rho)
        self.obs_prior_dead = float(obs_prior_dead)
        self.obs_decay_rate = float(obs_decay_rate)
        self.snap_integer = bool(snap_integer)

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pt, q_step, _ = _fit_conformal_renewal(
            y,
            h,
            self._effective_m(),
            qs,
            use_geb_phase=self.use_geb_phase,
            max_history=self.max_history,
            arrival_rho=self.arrival_rho,
            time_rho=self.time_rho,
            obs_prior_dead=self.obs_prior_dead,
            obs_decay_rate=self.obs_decay_rate,
            snap_integer=self.snap_integer,
        )
        return pt, q_step

    def _forecast_cumulative_impl(self, y: np.ndarray, lead_time: int, qs: np.ndarray) -> tuple[float, np.ndarray]:
        pt, _, q_cum = _fit_conformal_renewal(
            y,
            lead_time,
            self._effective_m(),
            qs,
            use_geb_phase=self.use_geb_phase,
            max_history=self.max_history,
            arrival_rho=self.arrival_rho,
            time_rho=self.time_rho,
            obs_prior_dead=self.obs_prior_dead,
            obs_decay_rate=self.obs_decay_rate,
            snap_integer=self.snap_integer,
        )
        return float(np.sum(pt)), q_cum


class ConformalAutoIntermittent(_ConformalIntermittentBase):
    """Automatic conformal intermittent & renewal forecaster.

    Combines Croston-SBA, survival-aware TSB, Exact Discrete Negative-Binomial
    Renewal DP, 2-state Markov–Hawkes clustering, and a causally-gated damped
    trend count model via multi-origin pinball-loss CV Hedge, paired with
    causal conformal quantile calibration and Block-Conformal lead-time demand
    calibration.
    """

    _method = "auto"

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pt, q_step, _ = _run_auto_intermittent_full(
            y, h, self._effective_m(), qs, use_geb_phase=self.use_geb_phase, max_history=self.max_history
        )
        return pt, q_step

    def _forecast_cumulative_impl(self, y: np.ndarray, lead_time: int, qs: np.ndarray) -> tuple[float, np.ndarray]:
        y_clean = np.maximum(np.asarray(y, dtype=np.float64), 0.0)
        is_int = bool(np.all(np.abs(y_clean - np.round(y_clean)) < 1e-6))
        nz = np.flatnonzero(y_clean > 0.0)
        if len(nz) > 0:
            ys = y_clean[int(nz[0]) :][-self.max_history :]
            if _is_trending_count_series(ys, acf_thr=0.85):
                pt_t, _, q_cm_t = _trend_renewal_forecast(ys, lead_time, qs, phi=0.85, decay_rho=0.988, is_int=is_int)
                return float(np.sum(pt_t)), np.sort(np.maximum(0.0, q_cm_t))
        pt, q_step, _ = _run_auto_intermittent_full(
            y, lead_time, self._effective_m(), qs, use_geb_phase=self.use_geb_phase, max_history=self.max_history
        )
        q_cum = _block_conformal_cum_quantiles(
            y_clean, pt, q_step, lead_time, qs, snap_integer=True, tail_fs_boost=0.8
        )
        return float(np.sum(pt)), np.sort(np.maximum(0.0, q_cum))
