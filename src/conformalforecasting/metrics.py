"""Point and probabilistic forecasting evaluation metrics for conformalforecasting.

Pure-NumPy metric implementations plus a high-level ``evaluate()`` helper that
works natively on ``pandas.DataFrame``, ``polars.DataFrame``, or ``dict``
outputs from :meth:`~conformalforecasting.ConformalForecast.cross_validation`.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np

__all__ = [
    "mae",
    "rmse",
    "smape",
    "mase",
    "coverage",
    "interval_score",
    "pinball_loss",
    "wis",
    "crps",
    "fva_lead_time",
    "evaluate",
]

_LO_RE = re.compile(r"^(.+)-lo-([0-9]+(?:\.[0-9]+)?)$")
_HI_RE = re.compile(r"^(.+)-hi-([0-9]+(?:\.[0-9]+)?)$")


def _is_polars_df(obj: Any) -> bool:
    return type(obj).__module__.startswith("polars") and hasattr(obj, "columns")


def _is_pandas_df(obj: Any) -> bool:
    return hasattr(obj, "groupby") and hasattr(obj, "columns") and not _is_polars_df(obj)


def mae(y_true: Any, y_pred: Any) -> float:
    """Mean Absolute Error."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean(np.abs(y - p)))


def rmse(y_true: Any, y_pred: Any) -> float:
    """Root Mean Squared Error."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.sqrt(np.mean((y - p) ** 2)))


def smape(y_true: Any, y_pred: Any) -> float:
    """Symmetric Mean Absolute Percentage Error (in percent, 0 to 200)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    denom = np.abs(y) + np.abs(p)
    safe = np.where(denom > 0.0, 200.0 * np.abs(y - p) / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(np.mean(safe))


def mase(
    y_true: Any,
    y_pred: Any,
    y_train: Any,
    season_length: int = 1,
) -> float:
    """Mean Absolute Scaled Error (Hyndman & Koehler, 2006)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    yt = np.asarray(y_train, dtype=np.float64).ravel()
    m = max(1, int(season_length))
    if yt.size > m:
        scale = float(np.mean(np.abs(yt[m:] - yt[:-m])))
    elif yt.size > 1:
        scale = float(np.mean(np.abs(yt[1:] - yt[:-1])))
    else:
        scale = 0.0
    if scale <= 0.0 and yt.size > 1:
        scale = float(np.mean(np.abs(yt[1:] - yt[:-1])))
    err = float(np.mean(np.abs(y - p)))
    if scale <= 0.0:
        return 0.0 if err == 0.0 else float("nan")
    return float(err / scale)


def coverage(y_true: Any, lower: Any, upper: Any) -> float:
    """Empirical coverage rate in ``[0, 1]``."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    return float(np.mean((lo <= y) & (y <= hi)))


def interval_score(y_true: Any, lower: Any, upper: Any, alpha: float) -> float:
    """Winkler / Interval Score at miscoverage level ``alpha``."""
    a = float(alpha)
    if not 0.0 < a < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    y = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    pen = (2.0 / a) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    return float(np.mean((hi - lo) + pen))


def pinball_loss(y_true: Any, q_pred: Any, q: float) -> float:
    """Quantile (pinball) loss at quantile level ``q`` in ``(0, 1)``."""
    tau = float(q)
    if not 0.0 < tau < 1.0:
        raise ValueError(f"q must be in (0, 1), got {q}.")
    y = np.asarray(y_true, dtype=np.float64).ravel()
    qp = np.asarray(q_pred, dtype=np.float64).ravel()
    diff = y - qp
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def wis(
    y_true: Any,
    intervals: Any,
    predictions: Any,
    alphas: Sequence[float],
) -> float:
    """Weighted Interval Score (Bracher et al., 2021) across central intervals."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    pt = np.asarray(predictions, dtype=np.float64).ravel()
    iv = np.asarray(intervals, dtype=np.float64)
    if iv.ndim == 2:
        iv = iv[:, :, None]
    al = [float(a) for a in alphas]
    if iv.shape[2] != len(al):
        raise ValueError(f"intervals has {iv.shape[2]} levels, expected {len(al)}.")
    total = 0.5 * np.abs(y - pt)
    for j, a in enumerate(al):
        lo = iv[:, 0, j]
        hi = iv[:, 1, j]
        total = total + (a / 2.0) * (
            (hi - lo)
            + (2.0 / a) * np.maximum(lo - y, 0.0)
            + (2.0 / a) * np.maximum(y - hi, 0.0)
        )
    return float(np.mean(total / (len(al) + 0.5)))


def crps(
    y_true: Any,
    quantiles: Any,
    quantile_levels: Sequence[float],
) -> float:
    """Discrete Continuous Ranked Probability Score (2 * mean pinball loss)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    Q = np.asarray(quantiles, dtype=np.float64)
    taus = np.asarray(quantile_levels, dtype=np.float64).ravel()
    if Q.ndim == 1:
        Q = Q[:, None]
    if Q.shape[1] != taus.size:
        raise ValueError(f"quantiles has {Q.shape[1]} columns, expected {taus.size}.")
    diff = y[:, None] - Q
    losses = np.maximum(taus[None, :] * diff, (taus[None, :] - 1.0) * diff)
    return float(2.0 * np.mean(losses))


def _crps_from_intervals(
    y: np.ndarray,
    pt: np.ndarray,
    iv_pairs: list[tuple[float, np.ndarray, np.ndarray]],
) -> float:
    """Discrete CRPS over median (q=0.5) plus all central interval bounds."""
    cols = [pt]
    taus = [0.5]
    for lv, lo, hi in iv_pairs:
        a = 1.0 - lv / 100.0
        cols.extend([lo, hi])
        taus.extend([0.5 * a, 1.0 - 0.5 * a])
    order = np.argsort(taus)
    Q = np.column_stack([cols[i] for i in order])
    t_sorted = [taus[i] for i in order]
    return crps(y, Q, t_sorted)


def _discover_models(columns: Sequence[str], reserved: set[str]) -> tuple[list[str], dict[str, list[tuple[float, str, str]]]]:
    lo_map: dict[tuple[str, float], str] = {}
    hi_map: dict[tuple[str, float], str] = {}
    interval_cols: set[str] = set()
    for c in columns:
        m_lo = _LO_RE.match(c)
        if m_lo:
            lo_map[(m_lo.group(1), float(m_lo.group(2)))] = c
            interval_cols.add(c)
            continue
        m_hi = _HI_RE.match(c)
        if m_hi:
            hi_map[(m_hi.group(1), float(m_hi.group(2)))] = c
            interval_cols.add(c)
    models = [c for c in columns if c not in reserved and c not in interval_cols]
    pairs: dict[str, list[tuple[float, str, str]]] = {m: [] for m in models}
    for (m, lv), lc in sorted(lo_map.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if m in pairs and (m, lv) in hi_map:
            pairs[m].append((lv, lc, hi_map[(m, lv)]))
    return models, pairs


def _train_scales_from_df(
    train_df: Any,
    season_length: int,
    id_col: str,
    time_col: str,
    target_col: str,
) -> dict[Any, float]:
    m = max(1, int(season_length))
    scales: dict[Any, float] = {}
    if isinstance(train_df, dict):
        for uid, vals in train_df.items():
            yt = np.asarray(vals, dtype=np.float64).ravel()
            sc = float(np.mean(np.abs(yt[m:] - yt[:-m]))) if yt.size > m else (float(np.mean(np.abs(yt[1:] - yt[:-1]))) if yt.size > 1 else 0.0)
            if sc <= 0.0 and yt.size > 1:
                sc = float(np.mean(np.abs(yt[1:] - yt[:-1])))
            scales[uid] = sc
        return scales
    if _is_polars_df(train_df):
        for (uid,), grp in train_df.group_by([id_col], maintain_order=True):
            g = grp.sort(time_col) if time_col in grp.columns else grp
            yt = g[target_col].to_numpy().astype(np.float64, copy=False)
            sc = float(np.mean(np.abs(yt[m:] - yt[:-m]))) if yt.size > m else (float(np.mean(np.abs(yt[1:] - yt[:-1]))) if yt.size > 1 else 0.0)
            if sc <= 0.0 and yt.size > 1:
                sc = float(np.mean(np.abs(yt[1:] - yt[:-1])))
            scales[uid] = sc
        return scales
    if _is_pandas_df(train_df):
        for uid, grp in train_df.groupby(id_col, sort=False):
            g = grp.sort_values(time_col) if time_col in grp.columns else grp
            yt = g[target_col].to_numpy(dtype=np.float64)
            sc = float(np.mean(np.abs(yt[m:] - yt[:-m]))) if yt.size > m else (float(np.mean(np.abs(yt[1:] - yt[:-1]))) if yt.size > 1 else 0.0)
            if sc <= 0.0 and yt.size > 1:
                sc = float(np.mean(np.abs(yt[1:] - yt[:-1])))
            scales[uid] = sc
        return scales
    raise TypeError("train_df must be a dict, pandas.DataFrame, or polars.DataFrame.")


def evaluate(
    cv_df: Any,
    train_df: Any | None = None,
    models: Sequence[str] | None = None,
    metrics: Sequence[str] = ("mae", "rmse", "smape", "mase", "wis", "crps", "coverage"),
    season_length: int = 1,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
) -> Any:
    """Evaluate point and probabilistic forecasts from ``cross_validation()``.

    Parameters
    ----------
    cv_df : pandas.DataFrame, polars.DataFrame, or dict
        Cross-validation output containing ``y`` and model forecast columns
        (plus optional ``<model>-lo-<lv>`` / ``<model>-hi-<lv>`` columns).
    train_df : pandas.DataFrame, polars.DataFrame, or dict, optional
        Training histories used to compute in-sample naive scales for ``mase``.
        If omitted and ``mase`` is requested, scales fall back to each series'
        observed ``y`` column in ``cv_df``.
    models : sequence of str, optional
        Subset of model names to evaluate. Auto-discovered if omitted.
    metrics : sequence of str
        Metrics to include: any subset of ``("mae", "rmse", "smape", "mase",
        "wis", "crps", "coverage")``.
    season_length : int, default=1
        Seasonal lag ``m`` for MASE scaling.

    Returns
    -------
    polars.DataFrame, pandas.DataFrame, or dict
        Summary table with one row per model (same container type as ``cv_df``).
    """
    metric_set = {str(m).lower() for m in metrics}
    is_pl = _is_polars_df(cv_df)
    is_pd = _is_pandas_df(cv_df)

    # Dict format from ConformalForecast.cross_validation(dict_data, ...)
    if isinstance(cv_df, dict):
        return _evaluate_dict(cv_df, train_df, models, metric_set, season_length)

    if not (is_pl or is_pd):
        raise TypeError("cv_df must be a pandas.DataFrame, polars.DataFrame, or dict.")

    cols = list(cv_df.columns)
    if target_col not in cols:
        raise ValueError(f"cv_df missing required target column {target_col!r}.")
    reserved = {id_col, time_col, target_col, cutoff_col}
    found_models, iv_col_map = _discover_models(cols, reserved)
    target_models = list(models) if models is not None else found_models
    if not target_models:
        raise ValueError("No model forecast columns found in cv_df.")

    def _col_np(col: str) -> np.ndarray:
        return cv_df[col].to_numpy().astype(np.float64, copy=False)

    y_all = _col_np(target_col)
    uids_all = cv_df[id_col].to_numpy() if id_col in cols else None
    scales = (
        _train_scales_from_df(train_df, season_length, id_col, time_col, target_col)
        if train_df is not None
        else (
            _train_scales_from_df(cv_df, season_length, id_col, time_col, target_col)
            if "mase" in metric_set and id_col in cols
            else {}
        )
    )

    records: list[dict[str, Any]] = []
    for m in target_models:
        if m not in cols:
            raise ValueError(f"Model column {m!r} not found in cv_df.")
        p_all = _col_np(m)
        rec: dict[str, Any] = {"model": m}
        if "mae" in metric_set:
            rec["mae"] = mae(y_all, p_all)
        if "rmse" in metric_set:
            rec["rmse"] = rmse(y_all, p_all)
        if "smape" in metric_set:
            rec["smape"] = smape(y_all, p_all)
        if "mase" in metric_set:
            if uids_all is not None and scales:
                per_uid = []
                for uid in dict.fromkeys(uids_all.tolist()):
                    sc = scales.get(uid, 0.0)
                    if sc > 0.0:
                        mask = uids_all == uid
                        per_uid.append(float(np.mean(np.abs(y_all[mask] - p_all[mask])) / sc))
                rec["mase"] = float(np.mean(per_uid)) if per_uid else float("nan")
            else:
                rec["mase"] = float("nan")

        iv_pairs = [(lv, _col_np(lc), _col_np(hc)) for lv, lc, hc in iv_col_map.get(m, [])]
        if iv_pairs:
            if "wis" in metric_set:
                iv_arr = np.stack([np.column_stack([lo, hi]) for _, lo, hi in iv_pairs], axis=2)
                alphas = [1.0 - lv / 100.0 for lv, _, _ in iv_pairs]
                rec["wis"] = wis(y_all, iv_arr, p_all, alphas)
            if "crps" in metric_set:
                rec["crps"] = _crps_from_intervals(y_all, p_all, iv_pairs)
            if "coverage" in metric_set:
                for lv, lo, hi in iv_pairs:
                    lbl = str(int(lv)) if float(lv).is_integer() else f"{lv:g}"
                    rec[f"cov_{lbl}"] = coverage(y_all, lo, hi)
        else:
            if "wis" in metric_set:
                rec["wis"] = mae(y_all, p_all)
            if "crps" in metric_set:
                rec["crps"] = mae(y_all, p_all)
        records.append(rec)

    if is_pl:
        import polars as pl

        return pl.DataFrame(records)
    import pandas as pd

    return pd.DataFrame(records)


def _evaluate_dict(
    cv_dict: dict[Any, list[dict[str, Any]]],
    train_df: Any | None,
    models: Sequence[str] | None,
    metric_set: set[str],
    season_length: int,
) -> dict[str, dict[str, float]]:
    scales = (
        _train_scales_from_df(train_df, season_length, "unique_id", "ds", "y")
        if train_df is not None
        else {}
    )
    all_models: list[str] = []
    for windows in cv_dict.values():
        for w in windows:
            for m in w["forecasts"]:
                if m not in all_models:
                    all_models.append(m)
    target_models = list(models) if models is not None else all_models
    out: dict[str, dict[str, float]] = {}

    for m in target_models:
        ys, pts = [], []
        lo_by_a: dict[float, list[np.ndarray]] = {}
        hi_by_a: dict[float, list[np.ndarray]] = {}
        mase_vals: list[float] = []
        for uid, windows in cv_dict.items():
            uid_errs = []
            for w in windows:
                if m not in w["forecasts"]:
                    continue
                yt = np.asarray(w["y"], dtype=np.float64).ravel()
                res = w["forecasts"][m]
                pt = np.asarray(res.predictions, dtype=np.float64).ravel()
                ys.append(yt)
                pts.append(pt)
                uid_errs.append(np.abs(yt - pt))
                if res.intervals is not None and res.alphas:
                    iv = np.asarray(res.intervals, dtype=np.float64)
                    if iv.ndim == 2:
                        iv = iv[:, :, None]
                    for j, a in enumerate(res.alphas):
                        ak = round(float(a), 8)
                        lo_by_a.setdefault(ak, []).append(iv[:, 0, j])
                        hi_by_a.setdefault(ak, []).append(iv[:, 1, j])
            sc = scales.get(uid, 0.0)
            if sc > 0.0 and uid_errs:
                mase_vals.append(float(np.mean(np.concatenate(uid_errs)) / sc))

        y_all = np.concatenate(ys)
        p_all = np.concatenate(pts)
        rec: dict[str, float] = {}
        if "mae" in metric_set:
            rec["mae"] = mae(y_all, p_all)
        if "rmse" in metric_set:
            rec["rmse"] = rmse(y_all, p_all)
        if "smape" in metric_set:
            rec["smape"] = smape(y_all, p_all)
        if "mase" in metric_set:
            rec["mase"] = float(np.mean(mase_vals)) if mase_vals else float("nan")
        if lo_by_a:
            sorted_a = sorted(lo_by_a.keys(), reverse=True)
            iv_pairs = [
                (round((1.0 - a) * 100.0, 6), np.concatenate(lo_by_a[a]), np.concatenate(hi_by_a[a]))
                for a in sorted_a
            ]
            if "wis" in metric_set:
                iv_arr = np.stack([np.column_stack([lo, hi]) for _, lo, hi in iv_pairs], axis=2)
                rec["wis"] = wis(y_all, iv_arr, p_all, sorted_a)
            if "crps" in metric_set:
                rec["crps"] = _crps_from_intervals(y_all, p_all, iv_pairs)
            if "coverage" in metric_set:
                for lv, lo, hi in iv_pairs:
                    lbl = str(int(lv)) if float(lv).is_integer() else f"{lv:g}"
                    rec[f"cov_{lbl}"] = coverage(y_all, lo, hi)
        out[m] = rec
    return out


def fva_lead_time(
    y_actual_cum: Any,
    y_pred_cum: Any,
    q_pred_cum: Any,
    quantile_levels: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95),
    baseline_pred_cum: Any | None = None,
    baseline_q_cum: Any | None = None,
) -> dict[str, float]:
    """Forecast Value Added (FVA) & inventory KPIs for cumulative lead-time demand.

    Evaluates cumulative demand over lead time :math:`D_L = \\sum_{k=1}^L y_{n+k}`
    across a panel of SKUs/origins and optionally normalizes error metrics to a
    reference baseline (e.g., Classical Croston = ``1.000``, where positive
    ``fva_*_pct`` indicates percentage improvement over the baseline).

    Returns a dictionary containing:
    ``wql``, ``mae``, ``bias_pct``, ``csl_90``, ``csl_95``, ``cov_80``, ``cov_90``,
    ``shortage_95_pct`` (plus ``rel_wql``, ``fva_wql_pct``, ``rel_mae``,
    ``fva_mae_pct`` when baseline predictions are supplied).
    """
    d_act = np.asarray(y_actual_cum, dtype=np.float64).ravel()
    d_hat = np.asarray(y_pred_cum, dtype=np.float64).ravel()
    Q = np.asarray(q_pred_cum, dtype=np.float64)
    taus = np.asarray(quantile_levels, dtype=np.float64).ravel()
    if Q.ndim == 1:
        Q = Q[None, :]
    if Q.shape[0] != d_act.size or Q.shape[1] != taus.size:
        raise ValueError(
            f"q_pred_cum shape {Q.shape} incompatible with y_actual_cum ({d_act.size},) and quantile_levels ({taus.size},)."
        )

    den = max(float(np.sum(np.abs(d_act))), 1e-12)
    diff = d_act[:, None] - Q
    pb = np.maximum(taus[None, :] * diff, (taus[None, :] - 1.0) * diff)
    wql_vec = 2.0 * np.sum(pb, axis=0) / den
    wql_val = float(np.mean(wql_vec))
    mae_val = float(np.sum(np.abs(d_act - d_hat)) / den)
    bias_pct = float(np.sum(d_hat - d_act) / den * 100.0)

    out: dict[str, float] = {
        "wql": wql_val,
        "mae": mae_val,
        "bias_pct": bias_pct,
    }

    def _find_q(target: float) -> int | None:
        idx = int(np.argmin(np.abs(taus - target)))
        return idx if abs(float(taus[idx]) - target) < 1e-6 else None

    i05, i10, i90, i95 = _find_q(0.05), _find_q(0.10), _find_q(0.90), _find_q(0.95)
    if i90 is not None:
        out["csl_90"] = float(np.mean(d_act <= Q[:, i90] + 1e-9))
    if i95 is not None:
        out["csl_95"] = float(np.mean(d_act <= Q[:, i95] + 1e-9))
        out["shortage_95_pct"] = float(np.sum(np.maximum(0.0, d_act - Q[:, i95])) / den * 100.0)
    if i10 is not None and i90 is not None:
        out["cov_80"] = float(np.mean((d_act >= Q[:, i10] - 1e-9) & (d_act <= Q[:, i90] + 1e-9)))
    if i05 is not None and i95 is not None:
        out["cov_90"] = float(np.mean((d_act >= Q[:, i05] - 1e-9) & (d_act <= Q[:, i95] + 1e-9)))

    if baseline_pred_cum is not None:
        b_hat = np.asarray(baseline_pred_cum, dtype=np.float64).ravel()
        b_mae = max(float(np.sum(np.abs(d_act - b_hat)) / den), 1e-12)
        out["rel_mae"] = mae_val / b_mae
        out["fva_mae_pct"] = (1.0 - out["rel_mae"]) * 100.0

    if baseline_q_cum is not None:
        Qb = np.asarray(baseline_q_cum, dtype=np.float64)
        if Qb.ndim == 1:
            Qb = Qb[None, :]
        db = d_act[:, None] - Qb
        pbb = np.maximum(taus[None, :] * db, (taus[None, :] - 1.0) * db)
        b_wql = max(float(np.mean(2.0 * np.sum(pbb, axis=0) / den)), 1e-12)
        out["rel_wql"] = wql_val / b_wql
        out["fva_wql_pct"] = (1.0 - out["rel_wql"]) * 100.0

    return out
