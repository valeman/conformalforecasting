"""Pure-NumPy + optional Numba numerical kernels for ConformalMSSA.

Zero heavy dependencies (NumPy stdlib + optional Numba only).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from numba import njit as _njit_raw  # type: ignore[import-untyped]

    HAS_NUMBA = True

    def _njit(**kw: Any):
        kw.setdefault("cache", True)
        return _njit_raw(**kw)
except Exception:
    HAS_NUMBA = False

    def _njit(**kw: Any):  # type: ignore[misc]
        def _dec(fn):
            return fn

        return _dec


@_njit(cache=True)
def _vol_standardize_1d_nb(
    eraw: np.ndarray,
    lam: float,
    winsor_k: float,
    z_clip: float,
    floor: float,
    n_pre: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal EWMA volatility standardization of 1D residuals."""
    n = len(eraw)
    z = np.empty(n, dtype=np.float64)
    s = np.empty(n, dtype=np.float64)
    if n == 0:
        return z, s

    n_init = n if (n_pre <= 0 or n_pre > n) else n_pre
    c0 = 12 if n_init >= 12 else n_init
    acc = 0.0
    cnt = 0
    for i in range(c0):
        v = eraw[i]
        if np.isfinite(v):
            acc += abs(v)
            cnt += 1
    sc = acc / cnt if cnt > 0 else floor
    if sc < floor:
        sc = floor

    one_m = 1.0 - lam
    for t in range(n):
        s[t] = sc
        v = eraw[t]
        if np.isfinite(v):
            zt = v / sc
            if zt > z_clip:
                zt = z_clip
            elif zt < -z_clip:
                zt = -z_clip
            z[t] = zt
            ae = abs(v)
            cap = winsor_k * sc
            if ae > cap:
                ae = cap
            sc = lam * ae + one_m * sc
            if sc < floor:
                sc = floor
        else:
            z[t] = 0.0
    return z, s


@_njit(cache=True)
def _eval_lrf_ar_1step_nb(
    Y_norm: np.ndarray,
    beta: np.ndarray,
    ar_coefs: np.ndarray,
    has_ar: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal 1-step in-sample walk-forward predictions & residuals for (T, N) panel."""
    T, N = Y_norm.shape
    Lm1 = len(beta)
    p = ar_coefs.shape[0]
    yhat = np.empty((T, N), dtype=np.float64)
    eraw = np.empty((T, N), dtype=np.float64)
    ssa_res = np.zeros((T, N), dtype=np.float64)

    for t in range(T):
        for j in range(N):
            yhat[t, j] = np.nan
            eraw[t, j] = np.nan

    for t in range(Lm1, T):
        for j in range(N):
            acc = 0.0
            for k in range(Lm1):
                acc += beta[k] * Y_norm[t - Lm1 + k, j]
            ar_term = 0.0
            if has_ar and p > 0 and t >= Lm1 + p:
                for k in range(p):
                    ar_term += ar_coefs[k, j] * ssa_res[t - p + k, j]
            pred = acc + ar_term
            yhat[t, j] = pred
            yt = Y_norm[t, j]
            ssa_res[t, j] = yt - acc
            eraw[t, j] = yt - pred
    return yhat, eraw


@_njit(cache=True)
def _forecast_recursive_nb(
    ctx_y: np.ndarray,
    ctx_res: np.ndarray,
    beta: np.ndarray,
    ar_coefs: np.ndarray,
    has_ar: bool,
    horizon: int,
) -> np.ndarray:
    """Fast multi-step recursive mSSA + SAMoSSA AR forecast for (horizon, N) panel."""
    ctx_len, N = ctx_y.shape
    Lm1 = len(beta)
    p = ar_coefs.shape[0]
    buf_y = np.empty((ctx_len + horizon, N), dtype=np.float64)
    for t in range(ctx_len):
        for j in range(N):
            buf_y[t, j] = ctx_y[t, j]

    buf_r = np.zeros((ctx_len + horizon, N), dtype=np.float64)
    if has_ar and p > 0:
        r_len = ctx_res.shape[0]
        off = ctx_len - r_len
        for t in range(r_len):
            for j in range(N):
                buf_r[off + t, j] = ctx_res[t, j]

    out = np.empty((horizon, N), dtype=np.float64)
    for h in range(horizon):
        t = ctx_len + h
        for j in range(N):
            acc = 0.0
            for k in range(Lm1):
                acc += beta[k] * buf_y[t - Lm1 + k, j]
            buf_y[t, j] = acc
            ar_term = 0.0
            if has_ar and p > 0:
                for k in range(p):
                    ar_term += ar_coefs[k, j] * buf_r[t - p + k, j]
                buf_r[t, j] = ar_term
            out[h, j] = acc + ar_term
    return out


@_njit(cache=True)
def _eval_multihorizon_residuals_nb(
    Y_norm: np.ndarray,
    beta: np.ndarray,
    ar_coefs: np.ndarray,
    has_ar: bool,
    horizon: int,
    max_origins: int,
) -> np.ndarray:
    """Strictly causal multi-horizon (n_origins, horizon, N) residuals for horizon-specific conformal calibration."""
    T, N = Y_norm.shape
    Lm1 = len(beta)
    p = ar_coefs.shape[0] if has_ar else 0
    first_origin = Lm1 + p
    last_origin = T - horizon
    if last_origin < first_origin:
        return np.empty((0, horizon, N), dtype=np.float64)

    n_avail = last_origin - first_origin + 1
    step = 1
    if n_avail > max_origins:
        step = n_avail // max_origins
        if step < 1:
            step = 1
    n_orig = (n_avail + step - 1) // step
    res = np.empty((n_orig, horizon, N), dtype=np.float64)

    ssa_res = np.zeros((T, N), dtype=np.float64)
    if has_ar and p > 0:
        for t in range(Lm1, T):
            for j in range(N):
                acc = 0.0
                for k in range(Lm1):
                    acc += beta[k] * Y_norm[t - Lm1 + k, j]
                ssa_res[t, j] = Y_norm[t, j] - acc

    buf_y = np.empty((Lm1 + horizon, N), dtype=np.float64)
    buf_r = np.zeros((p + horizon, N), dtype=np.float64)

    oi = 0
    for orig in range(first_origin, last_origin + 1, step):
        if oi >= n_orig:
            break
        for k in range(Lm1):
            for j in range(N):
                buf_y[k, j] = Y_norm[orig - Lm1 + k, j]
        if has_ar and p > 0:
            for k in range(p):
                for j in range(N):
                    buf_r[k, j] = ssa_res[orig - p + k, j]
        for h in range(horizon):
            for j in range(N):
                acc = 0.0
                for k in range(Lm1):
                    acc += beta[k] * buf_y[h + k, j]
                buf_y[Lm1 + h, j] = acc
                ar_term = 0.0
                if has_ar and p > 0:
                    for k in range(p):
                        ar_term += ar_coefs[k, j] * buf_r[h + k, j]
                    buf_r[p + h, j] = ar_term
                res[oi, h, j] = Y_norm[orig + h, j] - (acc + ar_term)
        oi += 1
    return res[:oi]


@_njit(cache=True)
def _weighted_quantile_1d_nb(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact finite-sample weighted conformal quantile (Barber et al., Annals of Statistics 2023)."""
    n = len(values)
    if n == 0:
        return 0.0
    order = np.argsort(values)
    w_tot = 0.0
    for i in range(n):
        w_tot += weights[i]
    if w_tot <= 0.0:
        idx = int(math.ceil((n + 1) * q - 1e-12)) - 1
        if idx < 0:
            idx = 0
        elif idx >= n:
            idx = n - 1
        return values[order[idx]]
    w_new = weights[n - 1]
    target = q * (w_tot + w_new)
    acc = 0.0
    for i in range(n):
        idx = order[i]
        acc += weights[idx]
        if acc >= target - 1e-12:
            return values[idx]
    return values[order[n - 1]]


@_njit(cache=True)
def _asymmetric_conformal_quantiles_nb(
    z: np.ndarray,
    alpha: float,
    decay: float,
) -> tuple[float, float, float]:
    """Single-sort asymmetric finite-sample exact (or recency-weighted) conformal quantiles."""
    n = len(z)
    if n == 0:
        return 0.0, 0.0, 0.0
    q_lo_lv = 0.5 * alpha
    q_hi_lv = 1.0 - 0.5 * alpha

    if decay >= 0.999999 or n < 12:
        zs = np.sort(z)
        k_lo = int(math.floor((n + 1) * q_lo_lv + 1e-12)) - 1
        if k_lo < 0:
            k_lo = 0
        elif k_lo >= n:
            k_lo = n - 1
        k_hi = int(math.ceil((n + 1) * q_hi_lv - 1e-12)) - 1
        if k_hi < 0:
            k_hi = 0
        elif k_hi >= n:
            k_hi = n - 1
        med = 0.5 * (zs[n // 2 - 1] + zs[n // 2]) if (n % 2 == 0) else zs[n // 2]
        return zs[k_lo], zs[k_hi], med

    # Single argsort gives BOTH ascending order (for q_hi) and descending order (for q_lo)
    order = np.argsort(z)
    w = np.empty(n, dtype=np.float64)
    pw = 1.0
    w_tot = 0.0
    for i in range(n - 1, -1, -1):
        w[i] = pw
        w_tot += pw
        pw *= decay

    denom = w_tot + 1.0
    t_hi = q_hi_lv * denom - 1e-12
    t_lo = (1.0 - q_lo_lv) * denom - 1e-12

    q_hi = z[order[n - 1]]
    acc = 0.0
    for i in range(n):
        idx = order[i]
        acc += w[idx]
        if acc >= t_hi:
            q_hi = z[idx]
            break

    q_lo = z[order[0]]
    acc = 0.0
    for i in range(n - 1, -1, -1):
        idx = order[i]
        acc += w[idx]
        if acc >= t_lo:
            q_lo = z[idx]
            break

    return q_lo, q_hi, 0.0


@_njit(cache=True)
def _quantiles_from_sorted_1d_nb(
    z_sorted: np.ndarray,
    z_step: np.ndarray,
    n: int,
    cur_step: int,
    pow_decay: np.ndarray,
    decay: float,
    alpha: float,
) -> tuple[float, float]:
    """O(n) zero-sort asymmetric weighted conformal quantiles from maintained L1-sorted buffer."""
    if n == 0:
        return 0.0, 0.0
    q_lo_lv = 0.5 * alpha
    q_hi_lv = 1.0 - 0.5 * alpha

    if decay >= 0.999999 or n < 12:
        k_lo = int(math.floor((n + 1) * q_lo_lv + 1e-12)) - 1
        if k_lo < 0:
            k_lo = 0
        elif k_lo >= n:
            k_lo = n - 1
        k_hi = int(math.ceil((n + 1) * q_hi_lv - 1e-12)) - 1
        if k_hi < 0:
            k_hi = 0
        elif k_hi >= n:
            k_hi = n - 1
        return z_sorted[k_lo], z_sorted[k_hi]

    # Exact total weight sum matching w[i] = decay**(n-1-i)
    w_tot = 0.0
    for k in range(n):
        w_tot += pow_decay[k]
    denom = w_tot + 1.0
    t_hi = q_hi_lv * denom - 1e-12
    t_lo = (1.0 - q_lo_lv) * denom - 1e-12

    q_hi = z_sorted[n - 1]
    acc = 0.0
    for i in range(n):
        age = cur_step - z_step[i]
        acc += pow_decay[age]
        if acc >= t_hi:
            q_hi = z_sorted[i]
            break

    q_lo = z_sorted[0]
    acc = 0.0
    for i in range(n - 1, -1, -1):
        age = cur_step - z_step[i]
        acc += pow_decay[age]
        if acc >= t_lo:
            q_lo = z_sorted[i]
            break

    return q_lo, q_hi


@_njit(cache=True)
def _sorted_ring_insert_1d_nb(
    z_sorted: np.ndarray,
    z_step: np.ndarray,
    z_ring: np.ndarray,
    n: int,
    head: int,
    cur_step: int,
    cap: int,
    z_new: float,
) -> tuple[int, int, int]:
    """Maintain sorted (z_sorted, z_step) in O(n) L1-cache memmove with O(log n) binary search."""
    new_step = cur_step + 1
    if n == cap:
        # Evict oldest item at z_ring[head] with step_id = new_step - cap
        evict_val = z_ring[head]
        evict_step = new_step - cap
        # Binary search lower bound for evict_val
        lo = 0
        hi = n
        while lo < hi:
            mid = (lo + hi) >> 1
            if z_sorted[mid] < evict_val:
                lo = mid + 1
            else:
                hi = mid
        # Locate exact matching step_id among tied values
        pos = lo
        while pos < n and z_sorted[pos] == evict_val:
            if z_step[pos] == evict_step:
                break
            pos += 1
        if pos >= n or z_step[pos] != evict_step:
            # Fallback linear scan by exact step_id (handles any rare float edge case)
            pos = 0
            for k in range(n):
                if z_step[k] == evict_step:
                    pos = k
                    break
        # Find insertion position for z_new in remaining array
        # First remove pos by shifting or directly shifting between pos and ins
        lo2 = 0
        hi2 = n
        while lo2 < hi2:
            mid = (lo2 + hi2) >> 1
            if z_sorted[mid] <= z_new:
                lo2 = mid + 1
            else:
                hi2 = mid
        ins = lo2
        if ins > pos:
            ins -= 1
            for k in range(pos, ins):
                z_sorted[k] = z_sorted[k + 1]
                z_step[k] = z_step[k + 1]
        elif ins < pos:
            for k in range(pos, ins, -1):
                z_sorted[k] = z_sorted[k - 1]
                z_step[k] = z_step[k - 1]
        z_sorted[ins] = z_new
        z_step[ins] = new_step
        z_ring[head] = z_new
        new_head = head + 1
        if new_head >= cap:
            new_head = 0
        return n, new_head, new_step

    # Not full yet: binary search upper bound and shift right
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if z_sorted[mid] <= z_new:
            lo = mid + 1
        else:
            hi = mid
    for k in range(n, lo, -1):
        z_sorted[k] = z_sorted[k - 1]
        z_step[k] = z_step[k - 1]
    z_sorted[lo] = z_new
    z_step[lo] = new_step
    z_ring[n] = z_new
    return n + 1, head, new_step


@_njit(cache=True)
def _predict_1step_multi_alpha_nb(
    hist_work: np.ndarray,
    hist_len: int,
    ssa_res_tail: np.ndarray,
    beta: np.ndarray,
    ar_coefs: np.ndarray,
    has_ar: bool,
    diff_used: bool,
    last_raw: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    nonneg_mask: np.ndarray,
    z_sorted: np.ndarray,
    z_step: np.ndarray,
    z_len: np.ndarray,
    z_cur_step: np.ndarray,
    pow_decay: np.ndarray,
    decay: float,
    cur_vol: np.ndarray,
    eff_alphas: np.ndarray,
    enforce_nesting: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-allocation single-pass 1-step point + multi-alpha conformal prediction for all N series.

    Parameters
    ----------
    eff_alphas : (A, N) float64 effective alpha per alpha index and series.

    Returns
    -------
    pt : (N,) point forecast on original scale
    lo_out : (N, A) lower bounds on original scale
    hi_out : (N, A) upper bounds on original scale
    pred_work : (N,) 1-step forecast in working space
    """
    A, N = eff_alphas.shape
    Lm1 = len(beta)
    p = ar_coefs.shape[0] if has_ar else 0
    base_off = hist_len - Lm1

    pt = np.empty(N, dtype=np.float64)
    pred_work = np.empty(N, dtype=np.float64)
    lo_out = np.empty((N, A), dtype=np.float64)
    hi_out = np.empty((N, A), dtype=np.float64)

    for j in range(N):
        # 1. Inline 1-step SSA + AR prediction
        acc = 0.0
        for k in range(Lm1):
            acc += beta[k] * hist_work[base_off + k, j]
        ar_term = 0.0
        if has_ar and p > 0:
            for k in range(p):
                ar_term += ar_coefs[k, j] * ssa_res_tail[k, j]
        pw = acc + ar_term
        pred_work[j] = pw

        if diff_used:
            p_norm = (last_raw[j] - mean[j]) / scale[j] + pw
        else:
            p_norm = pw

        sc_j = cur_vol[j]
        mean_j = mean[j]
        scale_j = scale[j]
        is_nn = nonneg_mask[j]
        pt_j = p_norm * scale_j + mean_j
        if is_nn and pt_j < 0.0:
            pt_j = 0.0
        pt[j] = pt_j

        # 2. Compute ALL A quantiles for series j in ONE pass over L1-sorted z_sorted[j]
        nj = z_len[j]
        csj = z_cur_step[j]
        zs = z_sorted[j]
        zt = z_step[j]

        if nj == 0:
            for ai in range(A):
                lo_out[j, ai] = pt_j
                hi_out[j, ai] = pt_j
            continue

        if decay >= 0.999999 or nj < 12:
            for ai in range(A):
                aj = eff_alphas[ai, j]
                if aj < 1e-4:
                    aj = 1e-4
                elif aj > 0.99:
                    aj = 0.99
                k_lo = int(math.floor((nj + 1) * (0.5 * aj) + 1e-12)) - 1
                if k_lo < 0:
                    k_lo = 0
                elif k_lo >= nj:
                    k_lo = nj - 1
                k_hi = int(math.ceil((nj + 1) * (1.0 - 0.5 * aj) - 1e-12)) - 1
                if k_hi < 0:
                    k_hi = 0
                elif k_hi >= nj:
                    k_hi = nj - 1
                lv = (p_norm + zs[k_lo] * sc_j) * scale_j + mean_j
                hv = (p_norm + zs[k_hi] * sc_j) * scale_j + mean_j
                if is_nn:
                    if lv < 0.0:
                        lv = 0.0
                    if hv < 0.0:
                        hv = 0.0
                if lv > pt_j:
                    lv = pt_j
                if hv < pt_j:
                    hv = pt_j
                lo_out[j, ai] = lv
                hi_out[j, ai] = hv
        else:
            w_tot = 0.0
            for k in range(nj):
                w_tot += pow_decay[k]
            denom = w_tot + 1.0

            # Precompute targets for all A alphas (tiny A <= 8)
            t_hi_arr = np.empty(A, dtype=np.float64)
            t_lo_arr = np.empty(A, dtype=np.float64)
            done_hi = np.zeros(A, dtype=np.int8)
            done_lo = np.zeros(A, dtype=np.int8)
            q_hi_arr = np.full(A, zs[nj - 1], dtype=np.float64)
            q_lo_arr = np.full(A, zs[0], dtype=np.float64)
            for ai in range(A):
                aj = eff_alphas[ai, j]
                if aj < 1e-4:
                    aj = 1e-4
                elif aj > 0.99:
                    aj = 0.99
                t_hi_arr[ai] = (1.0 - 0.5 * aj) * denom - 1e-12
                t_lo_arr[ai] = (1.0 - 0.5 * aj) * denom - 1e-12

            # Single ascending pass resolves ALL upper quantiles simultaneously
            rem_hi = A
            acc_w = 0.0
            for i in range(nj):
                acc_w += pow_decay[csj - zt[i]]
                for ai in range(A):
                    if done_hi[ai] == 0 and acc_w >= t_hi_arr[ai]:
                        q_hi_arr[ai] = zs[i]
                        done_hi[ai] = 1
                        rem_hi -= 1
                if rem_hi == 0:
                    break

            # Single descending pass resolves ALL lower quantiles simultaneously
            rem_lo = A
            acc_w = 0.0
            for i in range(nj - 1, -1, -1):
                acc_w += pow_decay[csj - zt[i]]
                for ai in range(A):
                    if done_lo[ai] == 0 and acc_w >= t_lo_arr[ai]:
                        q_lo_arr[ai] = zs[i]
                        done_lo[ai] = 1
                        rem_lo -= 1
                if rem_lo == 0:
                    break

            for ai in range(A):
                lv = (p_norm + q_lo_arr[ai] * sc_j) * scale_j + mean_j
                hv = (p_norm + q_hi_arr[ai] * sc_j) * scale_j + mean_j
                if is_nn:
                    if lv < 0.0:
                        lv = 0.0
                    if hv < 0.0:
                        hv = 0.0
                if lv > pt_j:
                    lv = pt_j
                if hv < pt_j:
                    hv = pt_j
                lo_out[j, ai] = lv
                hi_out[j, ai] = hv

        if enforce_nesting and A > 1:
            for ai in range(1, A):
                if lo_out[j, ai] < lo_out[j, ai - 1]:
                    lo_out[j, ai] = lo_out[j, ai - 1]
                if hi_out[j, ai] > hi_out[j, ai - 1]:
                    hi_out[j, ai] = hi_out[j, ai - 1]

    return pt, lo_out, hi_out, pred_work


@_njit(cache=True)
def _update_batch_nb(
    Y_new: np.ndarray,
    hist_raw: np.ndarray,
    hist_work: np.ndarray,
    hist_len: int,
    ssa_res_tail: np.ndarray,
    beta: np.ndarray,
    ar_coefs: np.ndarray,
    has_ar: bool,
    diff_used: bool,
    mean: np.ndarray,
    scale: np.ndarray,
    z_sorted: np.ndarray,
    z_step: np.ndarray,
    z_ring: np.ndarray,
    e_ring: np.ndarray,
    z_len: np.ndarray,
    z_head: np.ndarray,
    z_cur_step: np.ndarray,
    max_cal_window: int,
    pow_decay: np.ndarray,
    decay: float,
    cur_vol: np.ndarray,
    vol_floor: np.ndarray,
    vol_lambda: float,
    online_aci: bool,
    aci_gamma: float,
    aci_keys: np.ndarray,
    aci_vals: np.ndarray,
) -> int:
    """Fused zero-allocation online streaming update for B steps x N series."""
    B, N = Y_new.shape
    Lm1 = len(beta)
    p = ar_coefs.shape[0] if has_ar else 0
    K_aci = len(aci_keys)

    ssa_r = np.empty(N, dtype=np.float64)
    for t in range(B):
        base_off = hist_len - Lm1
        for j in range(N):
            raw_v = Y_new[t, j]
            is_fin = np.isfinite(raw_v)
            prev_raw = hist_raw[hist_len - 1, j]
            clean_v = raw_v if is_fin else prev_raw
            row_norm = (clean_v - mean[j]) / scale[j]
            if diff_used:
                prev_norm = (prev_raw - mean[j]) / scale[j]
                rw = row_norm - prev_norm
            else:
                rw = row_norm

            # Causal 1-step SSA + AR prediction before observing rw
            acc = 0.0
            for k in range(Lm1):
                acc += beta[k] * hist_work[base_off + k, j]
            ar_term = 0.0
            if has_ar and p > 0:
                for k in range(p):
                    ar_term += ar_coefs[k, j] * ssa_res_tail[k, j]
            pred_w = acc + ar_term
            ssa_r[j] = rw - acc
            err_w = rw - pred_w

            # Update ACI tracked alphas using maintained L1-sorted z_sorted[j] (ZERO sorts!)
            if is_fin and online_aci and K_aci > 0:
                nj = z_len[j]
                csj = z_cur_step[j]
                sc_j = cur_vol[j]
                zs = z_sorted[j]
                zt = z_step[j]
                if nj > 0:
                    if decay >= 0.999999 or nj < 12:
                        for ki in range(K_aci):
                            ak = aci_keys[ki]
                            step_g = aci_gamma if aci_gamma < 0.25 * ak else 0.25 * ak
                            lo_cap = 0.15 * ak if 0.15 * ak > 1e-4 else 1e-4
                            hi_cap = 3.0 * ak if 3.0 * ak < 0.99 else 0.99
                            av = aci_vals[ki, j]
                            aj = lo_cap if av < lo_cap else (hi_cap if av > hi_cap else av)
                            k_lo = int(math.floor((nj + 1) * (0.5 * aj) + 1e-12)) - 1
                            if k_lo < 0:
                                k_lo = 0
                            elif k_lo >= nj:
                                k_lo = nj - 1
                            k_hi = int(math.ceil((nj + 1) * (1.0 - 0.5 * aj) - 1e-12)) - 1
                            if k_hi < 0:
                                k_hi = 0
                            elif k_hi >= nj:
                                k_hi = nj - 1
                            lo_j = pred_w + zs[k_lo] * sc_j
                            hi_j = pred_w + zs[k_hi] * sc_j
                            miss = 1.0 if (rw < lo_j or rw > hi_j) else 0.0
                            nv = av + step_g * (ak - miss)
                            if nv < lo_cap:
                                nv = lo_cap
                            elif nv > hi_cap:
                                nv = hi_cap
                            aci_vals[ki, j] = nv
                    else:
                        w_tot = 0.0
                        for k in range(nj):
                            w_tot += pow_decay[k]
                        denom = w_tot + 1.0
                        t_hi_arr = np.empty(K_aci, dtype=np.float64)
                        done_hi = np.zeros(K_aci, dtype=np.int8)
                        done_lo = np.zeros(K_aci, dtype=np.int8)
                        q_hi_arr = np.full(K_aci, zs[nj - 1], dtype=np.float64)
                        q_lo_arr = np.full(K_aci, zs[0], dtype=np.float64)
                        for ki in range(K_aci):
                            ak = aci_keys[ki]
                            lo_cap = 0.15 * ak if 0.15 * ak > 1e-4 else 1e-4
                            hi_cap = 3.0 * ak if 3.0 * ak < 0.99 else 0.99
                            av = aci_vals[ki, j]
                            aj = lo_cap if av < lo_cap else (hi_cap if av > hi_cap else av)
                            t_hi_arr[ki] = (1.0 - 0.5 * aj) * denom - 1e-12

                        rem_hi = K_aci
                        acc_w = 0.0
                        for i in range(nj):
                            acc_w += pow_decay[csj - zt[i]]
                            for ki in range(K_aci):
                                if done_hi[ki] == 0 and acc_w >= t_hi_arr[ki]:
                                    q_hi_arr[ki] = zs[i]
                                    done_hi[ki] = 1
                                    rem_hi -= 1
                            if rem_hi == 0:
                                break

                        rem_lo = K_aci
                        acc_w = 0.0
                        for i in range(nj - 1, -1, -1):
                            acc_w += pow_decay[csj - zt[i]]
                            for ki in range(K_aci):
                                if done_lo[ki] == 0 and acc_w >= t_hi_arr[ki]:
                                    q_lo_arr[ki] = zs[i]
                                    done_lo[ki] = 1
                                    rem_lo -= 1
                            if rem_lo == 0:
                                break

                        for ki in range(K_aci):
                            ak = aci_keys[ki]
                            step_g = aci_gamma if aci_gamma < 0.25 * ak else 0.25 * ak
                            lo_cap = 0.15 * ak if 0.15 * ak > 1e-4 else 1e-4
                            hi_cap = 3.0 * ak if 3.0 * ak < 0.99 else 0.99
                            lo_j = pred_w + q_lo_arr[ki] * sc_j
                            hi_j = pred_w + q_hi_arr[ki] * sc_j
                            miss = 1.0 if (rw < lo_j or rw > hi_j) else 0.0
                            nv = aci_vals[ki, j] + step_g * (ak - miss)
                            if nv < lo_cap:
                                nv = lo_cap
                            elif nv > hi_cap:
                                nv = hi_cap
                            aci_vals[ki, j] = nv

            # Update causal volatility & L1-sorted calibration ring
            if is_fin:
                sc_j = cur_vol[j]
                zj = err_w / sc_j
                if zj > 15.0:
                    zj = 15.0
                elif zj < -15.0:
                    zj = -15.0
                old_len = z_len[j]
                old_head = z_head[j]
                # Store e_ring in same ring slot before advancing head
                if old_len == max_cal_window:
                    e_ring[j, old_head] = err_w
                else:
                    e_ring[j, old_len] = err_w
                new_len, new_head, new_step = _sorted_ring_insert_1d_nb(
                    z_sorted[j],
                    z_step[j],
                    z_ring[j],
                    old_len,
                    old_head,
                    z_cur_step[j],
                    max_cal_window,
                    zj,
                )
                z_len[j] = new_len
                z_head[j] = new_head
                z_cur_step[j] = new_step
                if vol_lambda > 0.0:
                    ae = abs(err_w)
                    cap_v = 4.0 * sc_j
                    if ae > cap_v:
                        ae = cap_v
                    nv_vol = vol_lambda * ae + (1.0 - vol_lambda) * sc_j
                    if nv_vol < vol_floor[j]:
                        nv_vol = vol_floor[j]
                    cur_vol[j] = nv_vol

            # Write into pre-allocated history buffer
            hist_raw[hist_len, j] = clean_v
            hist_work[hist_len, j] = rw

        # Shift AR residual tail in-place
        if has_ar and p > 0:
            for k in range(p - 1):
                for j in range(N):
                    ssa_res_tail[k, j] = ssa_res_tail[k + 1, j]
            for j in range(N):
                ssa_res_tail[p - 1, j] = ssa_r[j]

        hist_len += 1

    return hist_len


@_njit(cache=True)
def _fit_ar_ridge_1d_nb(r: np.ndarray, p: int, ridge: float) -> np.ndarray:
    """Fast closed-form Ridge Yule-Walker/OLS AR(p) on 1D residual series (oldest-to-newest order)."""
    n = len(r)
    out = np.zeros(p, dtype=np.float64)
    if p <= 0 or n <= p + 4:
        return out
    G = np.zeros((p, p), dtype=np.float64)
    b = np.zeros(p, dtype=np.float64)
    cnt = 0
    for t in range(p, n):
        yt = r[t]
        if not np.isfinite(yt):
            continue
        ok = True
        for i in range(p):
            if not np.isfinite(r[t - p + i]):
                ok = False
                break
        if not ok:
            continue
        cnt += 1
        for i in range(p):
            xi = r[t - p + i]
            b[i] += xi * yt
            for j in range(i, p):
                G[i, j] += xi * r[t - p + j]
    if cnt < p + 2:
        return out
    trace = 0.0
    for i in range(p):
        for j in range(i):
            G[i, j] = G[j, i]
        trace += G[i, i]
    reg = ridge * (trace / p) if trace > 1e-12 else 1.0
    if reg < 1e-8:
        reg = 1e-8
    for i in range(p):
        G[i, i] += reg
    coefs = np.linalg.solve(G, b)
    s_abs = 0.0
    for i in range(p):
        if not np.isfinite(coefs[i]):
            return out
        s_abs += abs(coefs[i])
    if s_abs > 0.98:
        scale = 0.98 / s_abs
        for i in range(p):
            coefs[i] *= scale
    return coefs
