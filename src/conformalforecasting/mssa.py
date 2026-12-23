"""ConformalMSSA: Fast, Distribution-Free Conformalized Multivariate & Univariate SSA.

Reengineers MIT's mSSA (Agarwal, Alomar & Shah, JMLR 2022) and SAMoSSA (Alomar et al.,
NeurIPS 2023) with:
  1. Single-pass Gram-eigenvalue HSVT (no redundant double dense SVD).
  2. Closed-form O(r^3 + L*r) ridge-stabilized LRF weights (eliminates verticality blow-up).
  3. Automatic Page vs. Hankel trajectory selection (handles both N=1 univariate and N>>1 panels).
  4. Native missing-value (NaN) handling with unbiased 1/p scaling & optional EM refinement.
  5. Optional SAMoSSA-style Ridge-stabilized per-series AR(p) stochastic residual modeling.
  6. Optional automatic first-differencing / local trend handling for unit-root/drifting series.
  7. Distribution-free finite-sample conformal prediction intervals (volatility-standardized,
     asymmetric two-sided, recency-weighted, horizon-specific, online ACI adaptive, and
     simultaneous multivariate joint max-norm bands) — replacing Gaussian/Chebyshev UQ.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._mssa_kernels import (
    _asymmetric_conformal_quantiles_nb,
    _eval_lrf_ar_1step_nb,
    _eval_multihorizon_residuals_nb,
    _fit_ar_ridge_1d_nb,
    _forecast_recursive_nb,
    _predict_1step_multi_alpha_nb,
    _quantiles_from_sorted_1d_nb,
    _update_batch_nb,
    _vol_standardize_1d_nb,
)


@dataclass
class MSSAForecastResult:
    """Container for point forecasts and distribution-free conformal prediction intervals."""

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alpha: float
    joint: bool = False
    is_univariate: bool = False


@dataclass
class MSSAImputeResult:
    """Container for denoised/imputed matrix and conformal imputation intervals."""

    imputed: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alpha: float
    is_univariate: bool = False


def _donoho_gavish_omega(beta: float) -> float:
    """Optimal hard-threshold coefficient omega(beta) from Gavish & Donoho (2014)."""
    b = min(max(float(beta), 1e-4), 1.0)
    return 0.56 * (b ** 3) - 0.95 * (b ** 2) + 1.82 * b + 1.43


def _build_trajectory_matrix(Y: np.ndarray, L: int, mode: str) -> np.ndarray:
    """Build tail-aligned stacked Page or Hankel matrix of shape (L, M) for Y of shape (T, N)."""
    T, N = Y.shape
    if mode == "page":
        K = T // L
        if K < 1:
            raise ValueError(f"Series length T={T} must be >= window L={L}.")
        Y_tail = Y[T - K * L :]
        return np.ascontiguousarray(Y_tail.T.reshape(N, K, L).transpose(2, 0, 1).reshape(L, N * K))
    K = T - L + 1
    if K < 1:
        raise ValueError(f"Series length T={T} must be >= window L={L}.")
    win = np.lib.stride_tricks.sliding_window_view(Y, window_shape=L, axis=0)  # (K, N, L)
    return np.ascontiguousarray(win.transpose(2, 1, 0).reshape(L, N * K))


def _fast_gram_svd(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact left singular vectors U (L, L) and singular values s (L,) via BLAS Gram eigh."""
    L, M = P.shape
    if L <= M:
        G = P @ P.T
        eigvals, eigvecs = np.linalg.eigh(G)
        order = np.argsort(eigvals)[::-1]
        s = np.sqrt(np.maximum(eigvals[order], 0.0))
        U = eigvecs[:, order]
        return U, s
    U, s, _ = np.linalg.svd(P, full_matrices=False)
    return U, s


def _select_rank(s: np.ndarray, L: int, M: int, rank: int | str | None, energy_thresh: float = 0.99) -> int:
    """Select HSVT truncation rank via Donoho-Gavish (2014), energy threshold, or explicit int."""
    max_r = max(1, min(L - 2, M - 1, len(s)))
    if isinstance(rank, (int, np.integer)):
        return max(1, min(int(rank), max_r))
    if len(s) == 0 or s[0] <= 1e-15:
        return 1
    if rank == "energy":
        s2 = s * s
        tot = float(np.sum(s2))
        if tot <= 1e-15:
            return 1
        cum = np.cumsum(s2) / tot
        r = int(np.searchsorted(cum, energy_thresh)) + 1
        return max(1, min(r, max_r))
    beta = min(L, M) / max(L, M)
    med_s = float(np.median(s))
    if med_s <= 1e-15:
        s2 = s * s
        cum = np.cumsum(s2) / max(float(np.sum(s2)), 1e-15)
        r = int(np.searchsorted(cum, 0.98)) + 1
        return max(1, min(r, max_r))
    tau = _donoho_gavish_omega(beta) * med_s
    r = int(np.sum(s >= tau))
    return max(1, min(r, max_r))


def _closed_form_ridge_lrf(U_r: np.ndarray, s_r: np.ndarray, lrf_ridge: float = 1e-3) -> np.ndarray:
    """Closed-form O(r^3 + L*r) ridge-stabilized SSA linear recurrence weights (ZERO second SVD!)."""
    U_top = U_r[:-1, :]
    pi = U_r[-1, :]
    s2 = s_r * s_r
    r = len(s2)
    mean_s2 = float(np.mean(s2)) if r > 0 else 1.0
    lam = max(float(lrf_ridge) * mean_s2, 1e-12)
    A = np.diag(s2 + lam) - np.outer(s2 * pi, pi)
    rhs = s2 * pi
    try:
        c = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        c = np.linalg.lstsq(A, rhs, rcond=None)[0]
    beta = U_top @ c
    l1 = float(np.sum(np.abs(beta)))
    if not np.isfinite(l1) or l1 > 5.0:
        beta = np.where(np.isfinite(beta), beta, 0.0)
        l1 = float(np.sum(np.abs(beta)))
        if l1 > 5.0:
            beta = beta * (5.0 / l1)
    return np.ascontiguousarray(beta, dtype=np.float64)


class ConformalMSSA:
    """Distribution-Free Conformalized Multivariate & Univariate Singular Spectrum Analysis.

    Parameters
    ----------
    L : int | None, default=None
        Trajectory/Page window length. Auto-selected from series length and `season_length` if None.
    rank : int | str | None, default="donoho"
        SVD truncation rank: integer, `"donoho"` (Gavish-Donoho 2014 optimal hard threshold),
        or `"energy"` (cumulative variance threshold).
    matrix_mode : {"auto", "page", "hankel"}, default="auto"
        `"page"` uses MIT mSSA's non-overlapping stacked Page matrix (ultra-fast for large panels);
        `"hankel"` uses sliding trajectory windows (higher efficiency for univariate / short series);
        `"auto"` chooses `"page"` when `N * (T // L) >= 4 * L` else `"hankel"`.
    ar_order : int | str | None, default="auto"
        SAMoSSA-style per-series Ridge AR(p) residual model (`"auto"`, int >= 0, or None to disable).
    differencing : {"auto", "none", "first"}, default="auto"
        Whether to apply first-differencing before SSA (automatically validated causally on
        training data when borderline non-stationary trends/drifts are detected).
    season_length : int, default=1
        Optional seasonal period `m` used to align auto-selected window length `L`.
    lrf_ridge : float, default=1e-3
        Relative ridge regularization on closed-form LRF weights (prevents verticality blow-up).
    conformal_decay : float, default=0.995
        Exponential recency weight in `(0, 1]` for non-exchangeable time-series conformal quantiles
        (1.0 = exact unweighted split conformal; < 1.0 = Barber et al. 2023 weighted conformal).
    vol_lambda : float, default=0.12
        Causal EWMA decay rate for local residual volatility standardization (0.0 disables scaling).
    online_aci : bool, default=True
        Enable strictly causal online Adaptive Conformal Inference (ACI) during `.update()` calls.
    aci_gamma : float, default=0.015
        Base ACI step size when `online_aci=True` (automatically scaled proportionally to `alpha`
        so extreme heavy-tail spikes cannot collapse effective alpha to zero).
    nonnegative : {"auto", True, False}, default="auto"
        Enforce non-negative forecast lower bounds when training series are strictly non-negative.
    max_cal_window : int, default=500
        Maximum calibration residual window retained per series.
    em_impute_iters : int, default=1
        Number of fast low-rank EM refinement passes when missing values (`NaN`) are present.
    """

    def __init__(
        self,
        L: int | None = None,
        rank: int | str | None = "donoho",
        matrix_mode: str = "auto",
        ar_order: int | str | None = "auto",
        differencing: str = "auto",
        season_length: int = 1,
        lrf_ridge: float = 1e-3,
        conformal_decay: float = 0.995,
        vol_lambda: float = 0.16,
        online_aci: bool = True,
        aci_gamma: float = 0.015,
        nonnegative: str | bool = "auto",
        max_cal_window: int = 500,
        em_impute_iters: int = 1,
    ) -> None:
        if matrix_mode not in ("auto", "page", "hankel"):
            raise ValueError("matrix_mode must be 'auto', 'page', or 'hankel'.")
        if differencing not in ("auto", "none", "first"):
            raise ValueError("differencing must be 'auto', 'none', or 'first'.")
        self.L = L
        self.rank = rank
        self.matrix_mode = matrix_mode
        self.ar_order = ar_order
        self.differencing = differencing
        self.season_length = max(1, int(season_length))
        self.lrf_ridge = float(lrf_ridge)
        self.conformal_decay = float(conformal_decay)
        self.vol_lambda = float(vol_lambda)
        self.online_aci = bool(online_aci)
        self.aci_gamma = float(aci_gamma)
        self.nonnegative = nonnegative
        self.max_cal_window = max(20, int(max_cal_window))
        self.em_impute_iters = max(0, int(em_impute_iters))

        # Fitted state
        self._fitted: bool = False
        self._is_univariate: bool = False
        self._n_series: int = 0
        self._L_used: int = 0
        self._rank_used: int = 0
        self._mode_used: str = "page"
        self._diff_used: bool = False
        self._mean: np.ndarray = np.empty(0)
        self._scale: np.ndarray = np.empty(0)
        self._nonneg_mask: np.ndarray = np.empty(0, dtype=bool)
        self._U_r: np.ndarray = np.empty((0, 0))
        self._s_r: np.ndarray = np.empty(0)
        self._beta: np.ndarray = np.empty(0)
        self._ar_coefs: np.ndarray = np.empty((0, 0))
        self._has_ar: bool = False
        # Pre-allocated growable contiguous history buffers (same length _hist_len)
        self._hist_raw_buf: np.ndarray = np.empty((0, 0))
        self._hist_work_buf: np.ndarray = np.empty((0, 0))
        self._hist_len: int = 0
        self._ssa_res_tail: np.ndarray = np.empty((0, 0))
        # Maintained L1-sorted calibration ring state (N, max_cal_window)
        self._z_sorted: np.ndarray = np.empty((0, 0))
        self._z_step: np.ndarray = np.empty((0, 0), dtype=np.int64)
        self._z_ring: np.ndarray = np.empty((0, 0))
        self._e_ring: np.ndarray = np.empty((0, 0))
        self._z_len: np.ndarray = np.empty(0, dtype=np.int64)
        self._z_head: np.ndarray = np.empty(0, dtype=np.int64)
        self._z_cur_step: np.ndarray = np.empty(0, dtype=np.int64)
        self._pow_decay: np.ndarray = np.empty(0)
        self._cur_vol: np.ndarray = np.empty(0)
        self._vol_floor: np.ndarray = np.empty(0)
        # Tracked ACI alpha state stored in contiguous arrays for zero-overhead Numba access
        self._aci_key_to_idx: dict[float, int] = {}
        self._aci_keys: np.ndarray = np.empty(0, dtype=np.float64)
        self._aci_vals: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._last_pred_1step: np.ndarray | None = None
        self._mh_cal_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._impute_res_std: np.ndarray = np.empty(0)
        self._impute_cal: list[np.ndarray] = []
        self._denoised_train: np.ndarray = np.empty((0, 0))

    @staticmethod
    def _coerce_2d(Y: np.ndarray) -> tuple[np.ndarray, bool]:
        arr = np.asarray(Y, dtype=np.float64)
        if arr.ndim == 1:
            return arr[:, None], True
        if arr.ndim == 2:
            return arr, False
        raise ValueError(f"Expected 1D (T,) or 2D (T, N) array, got shape {arr.shape}.")

    def _choose_L(self, T: int, N: int) -> int:
        if self.L is not None:
            return max(3, min(int(self.L), max(3, T // 2)))
        m = self.season_length
        max_L = min(64, max(4, T // 4 if T < 96 else T // 3))
        if m > 1 and 2 * m <= max_L:
            k = max(1, min(3, max_L // m))
            return max(4, min(k * m, max_L))
        target = int(round(math.sqrt(float(T))))
        return max(4, min(max(target, 8), max_L))

    @staticmethod
    def _diff_variance_ratio(Y_filled: np.ndarray) -> float:
        """Median ratio of first-difference variance to level variance across series."""
        T, _ = Y_filled.shape
        if T < 24:
            return 1.0
        diff_var = np.var(np.diff(Y_filled, axis=0), axis=0)
        lvl_var = np.var(Y_filled, axis=0)
        valid = lvl_var > 1e-12
        if not np.any(valid):
            return 1.0
        return float(np.median(diff_var[valid] / lvl_var[valid]))

    def _ensure_aci_alpha(self, alpha: float) -> int:
        """Register alpha into contiguous ACI tracking arrays and return its row index."""
        a_key = round(float(alpha), 6)
        idx = self._aci_key_to_idx.get(a_key)
        if idx is not None:
            return idx
        idx = len(self._aci_keys)
        self._aci_key_to_idx[a_key] = idx
        new_keys = np.empty(idx + 1, dtype=np.float64)
        if idx > 0:
            new_keys[:idx] = self._aci_keys
        new_keys[idx] = a_key
        new_vals = np.empty((idx + 1, self._n_series), dtype=np.float64)
        if idx > 0:
            new_vals[:idx, :] = self._aci_vals
        new_vals[idx, :] = float(alpha)
        self._aci_keys = new_keys
        self._aci_vals = new_vals
        return idx

    def _get_chronological_z(self, j: int) -> np.ndarray:
        """Return chronological 1D calibration z array for series j from ring buffer."""
        n = int(self._z_len[j])
        if n == 0:
            return np.empty(0, dtype=np.float64)
        if n < self.max_cal_window:
            return self._z_ring[j, :n]
        h = int(self._z_head[j])
        if h == 0:
            return self._z_ring[j, :n]
        return np.concatenate((self._z_ring[j, h:], self._z_ring[j, :h]))

    def _fit_ssa_core(
        self, Y_work: np.ndarray, obs_work: np.ndarray
    ) -> tuple[int, str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Fit trajectory HSVT + closed-form ridge LRF + optional AR(p) on working matrix."""
        T_w, N = Y_work.shape
        L = self._choose_L(T_w, N)

        if self.matrix_mode == "auto":
            n_page_cols = N * (T_w // L)
            mode_used = "page" if n_page_cols >= 4 * L else "hankel"
        else:
            mode_used = self.matrix_mode

        has_missing = not bool(np.all(obs_work))
        if has_missing:
            Y_zero = np.where(obs_work, Y_work, 0.0)
            p_obs = max(float(np.mean(obs_work)), 0.1)
            P = _build_trajectory_matrix(Y_zero, L, mode_used)
            U, s = _fast_gram_svd(P)
            r = _select_rank(s, L, P.shape[1], self.rank)
            U_r = np.ascontiguousarray(U[:, :r])
            s_r = np.ascontiguousarray(s[:r] / p_obs)
            Y_imp_work = Y_work.copy()
            for _ in range(self.em_impute_iters):
                P_cur = _build_trajectory_matrix(Y_imp_work, L, mode_used)
                P_hat = U_r @ (U_r.T @ P_cur)
                if mode_used == "page":
                    K_p = T_w // L
                    Y_rec = P_hat.reshape(L, N, K_p).transpose(1, 2, 0).reshape(N, K_p * L).T
                    tail_slice = slice(T_w - K_p * L, T_w)
                    Y_imp_work[tail_slice] = np.where(obs_work[tail_slice], Y_work[tail_slice], Y_rec)
                else:
                    K_h = T_w - L + 1
                    rec_last = P_hat[-1].reshape(N, K_h).T
                    Y_imp_work[L - 1 :] = np.where(obs_work[L - 1 :], Y_work[L - 1 :], rec_last)
                P = _build_trajectory_matrix(Y_imp_work, L, mode_used)
                U, s = _fast_gram_svd(P)
                r = _select_rank(s, L, P.shape[1], self.rank)
                U_r = np.ascontiguousarray(U[:, :r])
                s_r = np.ascontiguousarray(s[:r])
            Y_work = Y_imp_work
        else:
            P = _build_trajectory_matrix(Y_work, L, mode_used)
            U, s = _fast_gram_svd(P)
            r = _select_rank(s, L, P.shape[1], self.rank)
            U_r = np.ascontiguousarray(U[:, :r])
            s_r = np.ascontiguousarray(s[:r])

        beta = _closed_form_ridge_lrf(U_r, s_r, lrf_ridge=self.lrf_ridge)

        if self.ar_order is None or self.ar_order == 0:
            p_ar = 0
        elif self.ar_order == "auto":
            p_ar = min(4, max(1, (T_w - L) // 25)) if (T_w - L) >= 24 else 0
        else:
            p_ar = max(0, int(self.ar_order))

        if p_ar > 0:
            zero_ar = np.zeros((0, N), dtype=np.float64)
            _, eraw_ssa = _eval_lrf_ar_1step_nb(Y_work, beta, zero_ar, False)
            ar_coefs = np.zeros((p_ar, N), dtype=np.float64)
            for j in range(N):
                rj = eraw_ssa[L - 1 :, j]
                ar_coefs[:, j] = _fit_ar_ridge_1d_nb(rj, p_ar, ridge=0.15)
            ar_coefs = np.ascontiguousarray(ar_coefs, dtype=np.float64)
            has_ar = True
        else:
            ar_coefs = np.zeros((0, N), dtype=np.float64)
            has_ar = False

        return L, mode_used, r, U_r, s_r, P, Y_work, beta, ar_coefs, has_ar

    def fit(self, Y: np.ndarray) -> "ConformalMSSA":
        """Fit ConformalMSSA on a 1D (T,) or 2D (T, N) time series (NaN missing values allowed)."""
        Y2, is_uni = self._coerce_2d(Y)
        T, N = Y2.shape
        if T < 8:
            raise ValueError(f"Need at least 8 time steps to fit ConformalMSSA, got T={T}.")

        self._is_univariate = is_uni
        self._n_series = N
        obs_mask = np.isfinite(Y2)
        if not np.all(np.any(obs_mask, axis=0)):
            raise ValueError("Every series column must contain at least one finite observation.")

        # 1. Per-series normalization & missing-value initial fill
        mean = np.zeros(N, dtype=np.float64)
        scale = np.ones(N, dtype=np.float64)
        nonneg = np.zeros(N, dtype=bool)
        Y_filled = Y2.copy()
        for j in range(N):
            col = Y2[:, j]
            m_j = obs_mask[:, j]
            vals = col[m_j]
            mean[j] = float(np.mean(vals))
            sd = float(np.std(vals))
            scale[j] = sd if sd > 1e-12 else 1.0
            if self.nonnegative == "auto":
                nonneg[j] = bool(float(np.min(vals)) >= 0.0)
            else:
                nonneg[j] = bool(self.nonnegative)
            if not np.all(m_j):
                idx_obs = np.flatnonzero(m_j)
                idx_all = np.arange(T)
                Y_filled[:, j] = np.interp(idx_all, idx_obs, vals)

        self._mean = mean
        self._scale = scale
        self._nonneg_mask = nonneg

        # 2. Decide differencing on normalized series (training-only causal validation in borderline zone)
        Y_norm = (Y_filled - mean[None, :]) / scale[None, :]
        fitted_core_done = False
        if self.differencing == "first":
            diff_used = True
        elif self.differencing == "none":
            diff_used = False
        else:
            vratio = self._diff_variance_ratio(Y_norm)
            if vratio < 0.02:
                diff_used = True
            elif vratio > 0.65 or T < 36:
                diff_used = False
            else:
                c0 = self._fit_ssa_core(Y_norm, obs_mask)
                _, e0 = _eval_lrf_ar_1step_nb(c0[6], c0[7], c0[8], c0[9])
                Y_d = np.diff(Y_norm, axis=0)
                obs_d = obs_mask[1:] & obs_mask[:-1]
                c1 = self._fit_ssa_core(Y_d, obs_d)
                _, e1 = _eval_lrf_ar_1step_nb(c1[6], c1[7], c1[8], c1[9])
                tail_n = max(12, min(T // 2, 160))
                t0_e = e0[-tail_n:]
                t1_e = e1[-tail_n:]
                m0 = float(np.nanmean(np.abs(t0_e))) if np.any(np.isfinite(t0_e)) else float("inf")
                m1 = float(np.nanmean(np.abs(t1_e))) if np.any(np.isfinite(t1_e)) else float("inf")
                if m1 < 1.00 * m0:
                    diff_used = True
                    chosen_core = c1
                else:
                    diff_used = False
                    chosen_core = c0
                self._diff_used = diff_used
                L, mode_used, r, U_r, s_r, P, Y_work, beta, ar_coefs, has_ar = chosen_core
                T_w = Y_work.shape[0]
                self._L_used = L
                self._mode_used = mode_used
                self._rank_used = r
                self._U_r = U_r
                self._s_r = s_r
                self._beta = beta
                self._ar_coefs = ar_coefs
                self._has_ar = has_ar
                p_ar = ar_coefs.shape[0] if has_ar else 0
                fitted_core_done = True

        if not fitted_core_done:
            self._diff_used = diff_used
            if diff_used:
                Y_work_in = np.diff(Y_norm, axis=0)
                obs_work = obs_mask[1:] & obs_mask[:-1]
            else:
                Y_work_in = Y_norm
                obs_work = obs_mask
            L, mode_used, r, U_r, s_r, P, Y_work, beta, ar_coefs, has_ar = self._fit_ssa_core(
                Y_work_in, obs_work
            )
            T_w = Y_work.shape[0]
            self._L_used = L
            self._mode_used = mode_used
            self._rank_used = r
            self._U_r = U_r
            self._s_r = s_r
            self._beta = beta
            self._ar_coefs = ar_coefs
            self._has_ar = has_ar
            p_ar = ar_coefs.shape[0] if has_ar else 0

        # Reconstruct denoised training series (for imputation & residual inspection)
        P_hat = U_r @ (U_r.T @ P)
        Y_den_work = Y_work.copy()
        if mode_used == "page":
            K_p = T_w // L
            Y_rec = P_hat.reshape(L, N, K_p).transpose(1, 2, 0).reshape(N, K_p * L).T
            Y_den_work[T_w - K_p * L :] = Y_rec
        else:
            K_h = T_w - L + 1
            Y_den_work[L - 1 :] = P_hat[-1].reshape(N, K_h).T

        if diff_used:
            Y_den_norm = np.empty_like(Y_norm)
            Y_den_norm[0] = Y_norm[0]
            Y_den_norm[1:] = Y_norm[:-1] + Y_den_work
            self._denoised_train = Y_den_norm * scale[None, :] + mean[None, :]
        else:
            self._denoised_train = Y_den_work * scale[None, :] + mean[None, :]

        # Imputation calibration residuals
        imp_res = np.abs(Y2[L:] - self._denoised_train[L:])
        imp_obs = obs_mask[L:]
        self._impute_res_std = np.empty(N, dtype=np.float64)
        self._impute_cal = []
        for j in range(N):
            rv = imp_res[:, j][imp_obs[:, j]]
            self._impute_cal.append(rv[-self.max_cal_window :].copy())
            self._impute_res_std[j] = float(np.median(rv)) if len(rv) else scale[j]

        # Strictly causal 1-step walk-forward residuals & local volatility standardization
        _, eraw_1 = _eval_lrf_ar_1step_nb(Y_work, self._beta, self._ar_coefs, self._has_ar)
        start_cal = min(T_w - 4, (L - 1) + (p_ar if self._has_ar else 0)) if T_w > L + p_ar + 4 else (L - 1)

        cap_c = self.max_cal_window
        self._z_sorted = np.zeros((N, cap_c), dtype=np.float64)
        self._z_step = np.zeros((N, cap_c), dtype=np.int64)
        self._z_ring = np.zeros((N, cap_c), dtype=np.float64)
        self._e_ring = np.zeros((N, cap_c), dtype=np.float64)
        self._z_len = np.zeros(N, dtype=np.int64)
        self._z_head = np.zeros(N, dtype=np.int64)
        self._z_cur_step = np.zeros(N, dtype=np.int64)
        # Precompute exact decay power table pow_decay[k] = decay**k
        pow_d = np.empty(cap_c + 2, dtype=np.float64)
        pw = 1.0
        for k in range(cap_c + 2):
            pow_d[k] = pw
            pw *= self.conformal_decay
        self._pow_decay = pow_d

        self._cur_vol = np.ones(N, dtype=np.float64)
        self._vol_floor = np.full(N, 1e-6, dtype=np.float64)
        for j in range(N):
            ej = eraw_1[start_cal:, j]
            ej = ej[np.isfinite(ej)]
            flr = max(1e-8, 1e-4 * float(np.mean(np.abs(Y_work[:, j]))))
            self._vol_floor[j] = flr
            if self.vol_lambda > 0.0 and len(ej) >= 8:
                zj, sj = _vol_standardize_1d_nb(ej, self.vol_lambda, 4.0, 15.0, flr, len(ej))
                z_tail = zj[-cap_c:]
                self._cur_vol[j] = float(sj[-1])
            else:
                sc_const = max(float(np.std(ej)) if len(ej) >= 2 else 1.0, flr)
                z_tail = (ej / sc_const)[-cap_c:]
                self._cur_vol[j] = sc_const
            e_tail = ej[-cap_c:]
            nj = len(z_tail)
            if nj > 0:
                self._z_ring[j, :nj] = z_tail
                self._e_ring[j, :nj] = e_tail
                order = np.argsort(z_tail)
                self._z_sorted[j, :nj] = z_tail[order]
                self._z_step[j, :nj] = order.astype(np.int64)
                self._z_len[j] = nj
                self._z_head[j] = 0
                self._z_cur_step[j] = nj - 1

        # Pre-allocate contiguous growable history buffers (aligned length T_w)
        raw_aligned = Y_filled[1:] if diff_used else Y_filled
        init_cap = max(T_w + 512, cap_c + L + 256)
        self._hist_raw_buf = np.empty((init_cap, N), dtype=np.float64)
        self._hist_work_buf = np.empty((init_cap, N), dtype=np.float64)
        self._hist_raw_buf[:T_w] = raw_aligned
        self._hist_work_buf[:T_w] = Y_work
        self._hist_len = T_w

        if self._has_ar and p_ar > 0:
            zero_ar = np.zeros((0, N), dtype=np.float64)
            tail_w = self._hist_work_buf[max(0, T_w - (L - 1 + p_ar + 4)) : T_w]
            _, eraw_ssa_tail = _eval_lrf_ar_1step_nb(tail_w, self._beta, zero_ar, False)
            self._ssa_res_tail = np.ascontiguousarray(
                np.where(np.isfinite(eraw_ssa_tail[-p_ar:]), eraw_ssa_tail[-p_ar:], 0.0),
                dtype=np.float64,
            )
        else:
            self._ssa_res_tail = np.zeros((0, N), dtype=np.float64)

        self._aci_key_to_idx = {}
        self._aci_keys = np.empty(0, dtype=np.float64)
        self._aci_vals = np.empty((0, N), dtype=np.float64)
        self._last_pred_1step = None
        self._mh_cal_cache = {}
        self._fitted = True
        return self

    def _get_multihorizon_residuals(self, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """Cached strictly causal multi-horizon (n_orig, horizon, N) residuals in original-scale normalized space."""
        cached = self._mh_cal_cache.get(horizon)
        if cached is not None:
            return cached
        res_work = _eval_multihorizon_residuals_nb(
            self._hist_work_buf[: self._hist_len],
            self._beta,
            self._ar_coefs,
            self._has_ar,
            horizon,
            max_origins=min(self.max_cal_window, 240),
        )
        if self._diff_used and res_work.shape[0] > 0:
            res_lvl = np.cumsum(res_work, axis=1)
        else:
            res_lvl = res_work
        self._mh_cal_cache[horizon] = (res_lvl, res_work)
        return res_lvl, res_work

    def predict(
        self,
        horizon: int = 1,
        alpha: float = 0.05,
        joint: bool = False,
    ) -> MSSAForecastResult:
        """Predict `horizon` steps ahead with distribution-free conformal prediction intervals."""
        if not self._fitted:
            raise RuntimeError("ConformalMSSA must be fitted before calling predict().")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
        h = max(1, int(horizon))
        N = self._n_series

        if self.online_aci:
            a_idx = self._ensure_aci_alpha(alpha)
            eff_alpha = self._aci_vals[a_idx]
        else:
            eff_alpha = np.full(N, float(alpha), dtype=np.float64)

        # Ultra-fast zero-sort compiled 1-step marginal fast path
        if h == 1 and not joint:
            eff_2d = eff_alpha.reshape(1, N)
            pt1, lo1, hi1, pw1 = _predict_1step_multi_alpha_nb(
                self._hist_work_buf,
                self._hist_len,
                self._ssa_res_tail,
                self._beta,
                self._ar_coefs,
                self._has_ar,
                self._diff_used,
                self._hist_raw_buf[self._hist_len - 1],
                self._mean,
                self._scale,
                self._nonneg_mask,
                self._z_sorted,
                self._z_step,
                self._z_len,
                self._z_cur_step,
                self._pow_decay,
                self.conformal_decay,
                self._cur_vol,
                eff_2d,
                False,
            )
            self._last_pred_1step = pw1
            if self._hist_len >= 12:
                tail_raw = self._hist_raw_buf[self._hist_len - 12 : self._hist_len]
                for j in range(N):
                    yv = float(tail_raw[-1, j])
                    if float(np.ptp(tail_raw[:, j])) <= 1e-12 * (1.0 + abs(yv)):
                        pt1[j] = yv
                        lo1[j, 0] = yv
                        hi1[j, 0] = yv
            if self._is_univariate:
                return MSSAForecastResult(
                    point=pt1[:1].copy(),
                    lower=lo1[:1, 0].copy(),
                    upper=hi1[:1, 0].copy(),
                    alpha=float(alpha),
                    joint=False,
                    is_univariate=True,
                )
            return MSSAForecastResult(
                point=pt1[None, :],
                lower=lo1[:, 0][None, :],
                upper=hi1[:, 0][None, :],
                alpha=float(alpha),
                joint=False,
                is_univariate=False,
            )

        Lm1 = len(self._beta)
        ctx_y = self._hist_work_buf[self._hist_len - Lm1 : self._hist_len]
        pred_work = _forecast_recursive_nb(
            ctx_y,
            self._ssa_res_tail,
            self._beta,
            self._ar_coefs,
            self._has_ar,
            h,
        )

        if self._diff_used:
            last_norm = (self._hist_raw_buf[self._hist_len - 1] - self._mean) / self._scale
            pred_norm = last_norm[None, :] + np.cumsum(pred_work, axis=0)
        else:
            pred_norm = pred_work

        self._last_pred_1step = pred_work[0].copy()
        lo_norm = np.empty((h, N), dtype=np.float64)
        hi_norm = np.empty((h, N), dtype=np.float64)

        if h == 1 and joint:
            min_len = int(np.min(self._z_len))
            if min_len >= 4:
                Z_mat = np.column_stack([np.abs(self._get_chronological_z(j)[-min_len:]) for j in range(N)])
                s_max = np.max(Z_mat, axis=1)
                a_joint = float(np.clip(np.mean(eff_alpha), 1e-4, 0.99))
                _, q_rad, _ = _asymmetric_conformal_quantiles_nb(s_max, 2.0 * a_joint, self.conformal_decay)
                rad = max(q_rad, 0.0)
                lo_norm[0] = pred_norm[0] - rad * self._cur_vol
                hi_norm[0] = pred_norm[0] + rad * self._cur_vol
            else:
                lo_norm[0] = pred_norm[0] - 2.0 * self._cur_vol
                hi_norm[0] = pred_norm[0] + 2.0 * self._cur_vol
        else:
            res_lvl, _ = self._get_multihorizon_residuals(h)
            n_orig = res_lvl.shape[0]
            if n_orig >= 6:
                base_e_abs = np.array(
                    [
                        float(np.mean(np.abs(self._e_ring[j, : int(self._z_len[j])])))
                        if self._z_len[j] > 0
                        else 1.0
                        for j in range(N)
                    ],
                    dtype=np.float64,
                )
                if joint and N > 1:
                    vol_ratio = np.clip(self._cur_vol / np.maximum(base_e_abs, self._vol_floor), 0.5, 2.5)
                    a_joint = float(np.clip(np.mean(eff_alpha), 1e-4, 0.99))
                    for hi_idx in range(h):
                        scales_h = np.maximum(np.std(res_lvl[:, hi_idx, :], axis=0), self._vol_floor)
                        eff_sc = scales_h * vol_ratio
                        s_max = np.max(np.abs(res_lvl[:, hi_idx, :]) / scales_h[None, :], axis=1)
                        _, q_rad, _ = _asymmetric_conformal_quantiles_nb(s_max, 2.0 * a_joint, self.conformal_decay)
                        rad = max(q_rad, 0.0)
                        lo_norm[hi_idx] = pred_norm[hi_idx] - rad * eff_sc
                        hi_norm[hi_idx] = pred_norm[hi_idx] + rad * eff_sc
                else:
                    for j in range(N):
                        aj = float(np.clip(eff_alpha[j], 1e-4, 0.99))
                        base_s1 = max(base_e_abs[j], self._vol_floor[j])
                        vol_mult = float(np.clip(self._cur_vol[j] / base_s1, 0.5, 2.5))
                        for hi_idx in range(h):
                            eh = res_lvl[:, hi_idx, j]
                            eh = eh[np.isfinite(eh)]
                            q_lo, q_hi, _ = _asymmetric_conformal_quantiles_nb(eh, aj, self.conformal_decay)
                            w_v = math.exp(-0.25 * hi_idx)
                            mult = w_v * vol_mult + (1.0 - w_v) * 1.0
                            lo_norm[hi_idx, j] = pred_norm[hi_idx, j] + q_lo * mult
                            hi_norm[hi_idx, j] = pred_norm[hi_idx, j] + q_hi * mult
            else:
                for j in range(N):
                    aj = float(np.clip(eff_alpha[j], 1e-4, 0.99))
                    q_lo, q_hi = _quantiles_from_sorted_1d_nb(
                        self._z_sorted[j],
                        self._z_step[j],
                        int(self._z_len[j]),
                        int(self._z_cur_step[j]),
                        self._pow_decay,
                        self.conformal_decay,
                        aj,
                    )
                    for hi_idx in range(h):
                        sc_h = self._cur_vol[j] * math.sqrt(float(hi_idx + 1))
                        lo_norm[hi_idx, j] = pred_norm[hi_idx, j] + q_lo * sc_h
                        hi_norm[hi_idx, j] = pred_norm[hi_idx, j] + q_hi * sc_h

        pt = pred_norm * self._scale[None, :] + self._mean[None, :]
        lo = lo_norm * self._scale[None, :] + self._mean[None, :]
        hi = hi_norm * self._scale[None, :] + self._mean[None, :]

        for j in range(N):
            if self._nonneg_mask[j]:
                pt[:, j] = np.maximum(pt[:, j], 0.0)
                lo[:, j] = np.maximum(lo[:, j], 0.0)
                hi[:, j] = np.maximum(hi[:, j], 0.0)
        lo = np.minimum(lo, pt)
        hi = np.maximum(hi, pt)

        if self._is_univariate:
            return MSSAForecastResult(
                point=pt[:, 0],
                lower=lo[:, 0],
                upper=hi[:, 0],
                alpha=float(alpha),
                joint=joint,
                is_univariate=True,
            )
        return MSSAForecastResult(
            point=pt,
            lower=lo,
            upper=hi,
            alpha=float(alpha),
            joint=joint,
            is_univariate=False,
        )

    def predict_quantiles(
        self,
        horizon: int = 1,
        alphas: tuple[float, ...] | list[float] = (0.05, 0.1, 0.2, 0.5),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast single-pass multi-alpha interval prediction returning `(lo, hi, point)` with guaranteed nesting."""
        if not self._fitted:
            raise RuntimeError("ConformalMSSA must be fitted before calling predict_quantiles().")
        A = len(alphas)
        N = self._n_series
        h = max(1, int(horizon))

        # Check monotonic ascending order of alphas without allocating np.argsort
        is_sorted = True
        for i in range(1, A):
            if alphas[i] < alphas[i - 1]:
                is_sorted = False
                break

        if h == 1:
            eff_2d = np.empty((A, N), dtype=np.float64)
            if self.online_aci:
                for ai in range(A):
                    idx = self._ensure_aci_alpha(alphas[ai])
                    eff_2d[ai, :] = self._aci_vals[idx]
            else:
                for ai in range(A):
                    eff_2d[ai, :] = float(alphas[ai])

            pt1, lo1, hi1, pw1 = _predict_1step_multi_alpha_nb(
                self._hist_work_buf,
                self._hist_len,
                self._ssa_res_tail,
                self._beta,
                self._ar_coefs,
                self._has_ar,
                self._diff_used,
                self._hist_raw_buf[self._hist_len - 1],
                self._mean,
                self._scale,
                self._nonneg_mask,
                self._z_sorted,
                self._z_step,
                self._z_len,
                self._z_cur_step,
                self._pow_decay,
                self.conformal_decay,
                self._cur_vol,
                eff_2d,
                is_sorted,
            )
            self._last_pred_1step = pw1
            # Strictly causal flat-tail guard (prevents stale width / drift on identically flat plateaus)
            if self._hist_len >= 12:
                tail_raw = self._hist_raw_buf[self._hist_len - 12 : self._hist_len]
                for j in range(N):
                    yv = float(tail_raw[-1, j])
                    if float(np.ptp(tail_raw[:, j])) <= 1e-12 * (1.0 + abs(yv)):
                        pt1[j] = yv
                        lo1[j, :] = yv
                        hi1[j, :] = yv
            if self._is_univariate:
                return lo1[:1, :], hi1[:1, :], pt1[:1]
            return lo1[None, :, :], hi1[None, :, :], pt1[None, :]

        if self._is_univariate:
            lo_all = np.empty((h, A), dtype=np.float64)
            hi_all = np.empty((h, A), dtype=np.float64)
            pt_out = np.empty(h, dtype=np.float64)
        else:
            lo_all = np.empty((h, N, A), dtype=np.float64)
            hi_all = np.empty((h, N, A), dtype=np.float64)
            pt_out = np.empty((h, N), dtype=np.float64)

        for idx, a in enumerate(alphas):
            r = self.predict(horizon=h, alpha=float(a), joint=False)
            if idx == 0:
                pt_out[...] = r.point
            lo_all[..., idx] = r.lower
            hi_all[..., idx] = r.upper

        if is_sorted:
            lo_all = np.maximum.accumulate(lo_all, axis=-1)
            hi_all = np.minimum.accumulate(hi_all, axis=-1)
        return lo_all, hi_all, pt_out

    def _ensure_hist_capacity(self, extra: int) -> None:
        """Ensure pre-allocated history buffers have space for `extra` incoming steps."""
        need = self._hist_len + extra
        cap = self._hist_raw_buf.shape[0]
        if need <= cap:
            return
        max_keep = max(self.max_cal_window + len(self._beta) + 64, 1024)
        if self._hist_len > max_keep and extra < max_keep:
            # Compact in-place without reallocating
            keep = max_keep
            self._hist_raw_buf[:keep] = self._hist_raw_buf[self._hist_len - keep : self._hist_len]
            self._hist_work_buf[:keep] = self._hist_work_buf[self._hist_len - keep : self._hist_len]
            self._hist_len = keep
            if self._hist_len + extra <= cap:
                return
        new_cap = max(cap * 2, need + 512)
        N = self._n_series
        new_raw = np.empty((new_cap, N), dtype=np.float64)
        new_work = np.empty((new_cap, N), dtype=np.float64)
        new_raw[: self._hist_len] = self._hist_raw_buf[: self._hist_len]
        new_work[: self._hist_len] = self._hist_work_buf[: self._hist_len]
        self._hist_raw_buf = new_raw
        self._hist_work_buf = new_work

    def update(self, y_new: np.ndarray | float, alpha: float | None = 0.05) -> "ConformalMSSA":
        """Strictly causal online update with 1 or more newly observed time steps `(N,)` or `(B, N)`."""
        if not self._fitted:
            raise RuntimeError("ConformalMSSA must be fitted before calling update().")
        arr = np.asarray(y_new, dtype=np.float64)
        if self._is_univariate:
            if arr.ndim == 0:
                Y_new = arr.reshape(1, 1)
            elif arr.ndim == 1:
                Y_new = arr[:, None]
            else:
                Y_new = arr
        else:
            if arr.ndim == 1:
                Y_new = arr[None, :]
            else:
                Y_new = arr

        B, N = Y_new.shape
        if N != self._n_series:
            raise ValueError(f"Expected {self._n_series} series, got {N}.")

        if self.online_aci and alpha is not None:
            self._ensure_aci_alpha(alpha)

        self._ensure_hist_capacity(B)
        self._hist_len = int(
            _update_batch_nb(
                np.ascontiguousarray(Y_new, dtype=np.float64),
                self._hist_raw_buf,
                self._hist_work_buf,
                self._hist_len,
                self._ssa_res_tail,
                self._beta,
                self._ar_coefs,
                self._has_ar,
                self._diff_used,
                self._mean,
                self._scale,
                self._z_sorted,
                self._z_step,
                self._z_ring,
                self._e_ring,
                self._z_len,
                self._z_head,
                self._z_cur_step,
                self.max_cal_window,
                self._pow_decay,
                self.conformal_decay,
                self._cur_vol,
                self._vol_floor,
                self.vol_lambda,
                self.online_aci,
                self.aci_gamma,
                self._aci_keys,
                self._aci_vals,
            )
        )
        self._mh_cal_cache.clear()
        return self

    def impute(self, alpha: float = 0.05) -> MSSAImputeResult:
        """Return denoised/imputed training matrix with distribution-free conformal intervals."""
        if not self._fitted:
            raise RuntimeError("ConformalMSSA must be fitted before calling impute().")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
        T, N = self._denoised_train.shape
        lo = np.empty((T, N), dtype=np.float64)
        hi = np.empty((T, N), dtype=np.float64)
        for j in range(N):
            rv = self._impute_cal[j]
            if len(rv) >= 4:
                _, rad, _ = _asymmetric_conformal_quantiles_nb(rv, 2.0 * alpha, 1.0)
                rad = max(float(rad), 0.0)
            else:
                rad = 2.0 * self._scale[j]
            lo[:, j] = self._denoised_train[:, j] - rad
            hi[:, j] = self._denoised_train[:, j] + rad
            if self._nonneg_mask[j]:
                lo[:, j] = np.maximum(lo[:, j], 0.0)
        if self._is_univariate:
            return MSSAImputeResult(
                imputed=self._denoised_train[:, 0],
                lower=lo[:, 0],
                upper=hi[:, 0],
                alpha=float(alpha),
                is_univariate=True,
            )
        return MSSAImputeResult(
            imputed=self._denoised_train.copy(),
            lower=lo,
            upper=hi,
            alpha=float(alpha),
            is_univariate=False,
        )

    def summary(self) -> str:
        """Return compact human-readable model summary."""
        if not self._fitted:
            return "ConformalMSSA (not fitted)"
        return (
            f"ConformalMSSA(n_series={self._n_series}, L={self._L_used}, rank={self._rank_used}, "
            f"mode={self._mode_used!r}, diff={self._diff_used}, ar_order={self._ar_coefs.shape[0]}, "
            f"decay={self.conformal_decay}, online_aci={self.online_aci})"
        )


class ConformalSSA(ConformalMSSA):
    """Convenience alias of ConformalMSSA optimized for univariate (N=1) and panel SSA."""
