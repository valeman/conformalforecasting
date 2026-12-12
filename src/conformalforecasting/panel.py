"""Zero-bloat multi-series panel forecasting API (drop-in StatsForecast ergonomics).

Works natively with plain Python dicts (``{unique_id: 1d_array}``), 2D NumPy
arrays, optional ``pandas.DataFrame`` panels, or optional ``polars.DataFrame``
panels using the standard long-format ``(unique_id, ds, y)`` schema — with
zero hard dependencies beyond NumPy.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

import numpy as np

from conformalforecasting.ets import ForecastResult
from conformalforecasting.metrics import evaluate as _evaluate_metrics

__all__ = ["ConformalForecast"]


def _is_polars_df(obj: Any) -> bool:
    return type(obj).__module__.startswith("polars") and hasattr(obj, "columns")


def _is_pandas_df(obj: Any) -> bool:
    return hasattr(obj, "groupby") and hasattr(obj, "columns") and not _is_polars_df(obj)


def _model_name(model: Any) -> str:
    alias = getattr(model, "alias", None)
    return str(alias) if alias else type(model).__name__


def _format_level(lv: float) -> str:
    return str(int(lv)) if float(lv).is_integer() else f"{lv:g}"


def _clone_model(model: Any) -> Any:
    cls = type(model)
    if hasattr(model, "get_params"):
        params = copy.deepcopy(model.get_params(deep=False))
        cloned = cls(**params)
    else:
        cloned = copy.deepcopy(model)
    if hasattr(model, "alias"):
        cloned.alias = model.alias
    return cloned


def _normalize_levels(level: float | Sequence[float] | None) -> tuple[float, ...]:
    if level is None:
        return ()
    if np.ndim(level) == 0:
        lvs = (float(level),)
    else:
        lvs = tuple(float(v) for v in level)
    for lv in lvs:
        if not 0.0 < lv < 100.0:
            raise ValueError(f"Confidence level must be in (0, 100), got {lv}.")
    return lvs


def _polars_freq_str(freq: str | int) -> str:
    """Translate common pandas/ISO frequency aliases to Polars interval strings."""
    if isinstance(freq, (int, float)):
        return f"{int(freq)}d"
    f = str(freq).strip()
    mapping = {
        "D": "1d",
        "W": "1w",
        "W-SUN": "1w",
        "W-MON": "1w",
        "MS": "1mo",
        "ME": "1mo",
        "M": "1mo",
        "QS": "1q",
        "QE": "1q",
        "Q": "1q",
        "YS": "1y",
        "YE": "1y",
        "Y": "1y",
        "H": "1h",
        "h": "1h",
        "T": "1m",
        "min": "1m",
        "S": "1s",
        "s": "1s",
    }
    if f in mapping:
        return mapping[f]
    return f.lower()


def _forecast_one_series(
    uid: Any,
    y: np.ndarray,
    models: Sequence[Any],
    h: int,
    levels: tuple[float, ...],
    X_hist: np.ndarray | None = None,
    X_fut: np.ndarray | None = None,
) -> tuple[Any, dict[str, ForecastResult], list[Any]]:
    results: dict[str, ForecastResult] = {}
    fitted_list: list[Any] = []
    for m_proto in models:
        m = _clone_model(m_proto)
        name = _model_name(m_proto)
        if X_hist is not None:
            try:
                m.fit(y, X=X_hist)
            except TypeError:
                m.fit(y)
        else:
            m.fit(y)
        fitted_list.append(m)

        fc_kwargs: dict[str, Any] = {}
        if levels:
            fc_kwargs["level"] = levels if len(levels) > 1 else levels[0]
        if X_fut is not None:
            try:
                res = m.forecast(h, X_future=X_fut, **fc_kwargs)
            except TypeError:
                res = m.forecast(h, **fc_kwargs)
        else:
            res = m.forecast(h, **fc_kwargs)
        results[name] = res
    return uid, results, fitted_list


class ConformalForecast:
    """Multi-series conformal forecasting panel runner.

    Provides a fast, zero-bloat panel workflow for running one or more
    conformal forecasters across thousands of time series simultaneously,
    supporting plain dicts, 2D NumPy arrays, optional ``pandas.DataFrame``,
    and optional ``polars.DataFrame`` inputs in standard ``(unique_id, ds, y)``
    long format — including ``forecast()``, ``cross_validation()``, and
    ``evaluate()``.

    Parameters
    ----------
    models : sequence of forecaster instances
        List of unfitted ``conformalforecasting`` forecasters (e.g.
        ``[ConformalAutoForecast(season_length=12), ConformalAutoETS(seasonal_period=12)]``).
    freq : str or int, default=1
        Step frequency used to generate future ``ds`` indices when given a
        DataFrame (e.g. ``"D"``, ``"W"``, ``"MS"``, ``"h"``, ``"1d"``, ``"1mo"``,
        or integer step).
    n_jobs : int, default=1
        Number of worker threads for multi-series execution (Numba kernels
        release the GIL, scaling cleanly across CPU cores).
    """

    def __init__(
        self,
        models: Sequence[Any],
        freq: str | int = 1,
        n_jobs: int = 1,
    ) -> None:
        if not models:
            raise ValueError("models must be a non-empty sequence of forecasters.")
        self.models = list(models)
        self.freq = freq
        self.n_jobs = max(1, int(n_jobs))
        self.fitted_: dict[Any, list[Any]] = {}
        self._last_ds: dict[Any, Any] = {}
        self._id_col = "unique_id"
        self._time_col = "ds"
        self._target_col = "y"
        self._backend: str = "dict"

    def _extract_panel(
        self,
        data: Any,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        X_cols: Sequence[str] | None = None,
    ) -> tuple[list[tuple[Any, np.ndarray, np.ndarray | None, np.ndarray]], dict[Any, Any], str]:
        # Dict of {uid: 1D array}
        if isinstance(data, dict):
            items = []
            last_ds = {}
            for uid, vals in data.items():
                y_arr = np.asarray(vals, dtype=np.float64).ravel()
                ds_arr = np.arange(y_arr.size)
                items.append((uid, y_arr, None, ds_arr))
                last_ds[uid] = int(y_arr.size - 1)
            return items, last_ds, "dict"

        # 2D NumPy array: shape (n_series, T)
        if isinstance(data, np.ndarray):
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            items = []
            last_ds = {}
            for i in range(arr.shape[0]):
                y_arr = arr[i].ravel()
                ds_arr = np.arange(y_arr.size)
                items.append((i, y_arr, None, ds_arr))
                last_ds[i] = int(y_arr.size - 1)
            return items, last_ds, "dict"

        # Optional polars.DataFrame (duck-typed so polars stays optional!)
        if _is_polars_df(data):
            cols = set(data.columns)
            for req in (id_col, time_col, target_col):
                if req not in cols:
                    raise ValueError(f"DataFrame missing required column {req!r}.")
            exog_cols = (
                list(X_cols)
                if X_cols is not None
                else [c for c in data.columns if c not in (id_col, time_col, target_col)]
            )
            items = []
            last_ds = {}
            for (uid,), grp in data.group_by([id_col], maintain_order=True):
                g = grp.sort(time_col)
                y_arr = g[target_col].to_numpy().astype(np.float64, copy=False)
                x_arr = (
                    np.column_stack([g[c].to_numpy().astype(np.float64, copy=False) for c in exog_cols])
                    if exog_cols
                    else None
                )
                ds_vals = g[time_col].to_list()
                items.append((uid, y_arr, x_arr, np.asarray(ds_vals, dtype=object)))
                last_ds[uid] = ds_vals[-1]
            return items, last_ds, "polars"

        # Optional pandas.DataFrame (duck-typed so pandas stays optional!)
        if _is_pandas_df(data):
            cols = set(data.columns)
            for req in (id_col, time_col, target_col):
                if req not in cols:
                    raise ValueError(f"DataFrame missing required column {req!r}.")
            exog_cols = (
                list(X_cols)
                if X_cols is not None
                else [c for c in data.columns if c not in (id_col, time_col, target_col)]
            )
            items = []
            last_ds = {}
            for uid, grp in data.groupby(id_col, sort=False):
                g = grp.sort_values(time_col)
                y_arr = g[target_col].to_numpy(dtype=np.float64)
                x_arr = g[exog_cols].to_numpy(dtype=np.float64) if exog_cols else None
                ds_arr = g[time_col].to_numpy()
                items.append((uid, y_arr, x_arr, ds_arr))
                last_ds[uid] = g[time_col].iloc[-1]
            return items, last_ds, "pandas"

        raise TypeError(
            "data must be a dict {unique_id: array}, a 1D/2D numpy.ndarray, "
            "a pandas.DataFrame, or a polars.DataFrame with (unique_id, ds, y) columns."
        )

    def _future_ds(self, last_val: Any, h: int, backend: str):
        import datetime as _dt

        if backend == "polars" and isinstance(last_val, (_dt.date, _dt.datetime)):
            import polars as pl

            iv = _polars_freq_str(self.freq)
            if isinstance(last_val, _dt.datetime):
                s = pl.datetime_range(start=last_val, end=last_val, interval=iv, eager=True)
                _ = s
                # Build h+1 timestamps by shifting start forward cleanly
                return (
                    pl.select(pl.lit(last_val).alias("t"))
                    .with_columns(
                        pl.datetime_ranges(
                            pl.col("t"),
                            pl.col("t").dt.offset_by(f"{h}{iv.lstrip('0123456789')}"),
                            interval=iv,
                        ).alias("r")
                    )["r"][0]
                    .to_list()[1 : h + 1]
                )
            unit = iv.lstrip("0123456789")
            n_step = int(iv[: len(iv) - len(unit)] or "1")
            return (
                pl.select(pl.lit(last_val).alias("t"))
                .with_columns(
                    pl.date_ranges(
                        pl.col("t"),
                        pl.col("t").dt.offset_by(f"{h * n_step}{unit}"),
                        interval=iv,
                    ).alias("r")
                )["r"][0]
                .to_list()[1 : h + 1]
            )
        if backend == "pandas":
            try:
                import pandas as pd

                if isinstance(last_val, (pd.Timestamp, np.datetime64, _dt.date, _dt.datetime)):
                    rng = pd.date_range(start=pd.Timestamp(last_val), periods=h + 1, freq=self.freq)
                    return rng[1:].to_numpy()
            except Exception:
                pass
        step = self.freq if isinstance(self.freq, (int, float)) else 1
        return [last_val + step * (k + 1) for k in range(h)]

    def _build_dataframe(
        self,
        out_map: dict[Any, dict[str, ForecastResult]],
        h: int,
        levels: tuple[float, ...],
        last_ds: dict[Any, Any],
        id_col: str,
        time_col: str,
        backend: str,
    ):
        cols_accum: dict[str, list[Any]] = {id_col: [], time_col: []}
        for uid, mod_res in out_map.items():
            cols_accum[id_col].extend([uid] * h)
            fds = self._future_ds(last_ds[uid], h, backend)
            cols_accum[time_col].extend(list(fds))
            for mname, res in mod_res.items():
                cols_accum.setdefault(mname, []).extend(res.predictions.tolist())
                if levels:
                    iv = res.intervals
                    if iv.ndim == 2:
                        lbl = _format_level(levels[0])
                        cols_accum.setdefault(f"{mname}-lo-{lbl}", []).extend(iv[:, 0].tolist())
                        cols_accum.setdefault(f"{mname}-hi-{lbl}", []).extend(iv[:, 1].tolist())
                    else:
                        for j, lv in enumerate(levels):
                            lbl = _format_level(lv)
                            cols_accum.setdefault(f"{mname}-lo-{lbl}", []).extend(iv[:, 0, j].tolist())
                            cols_accum.setdefault(f"{mname}-hi-{lbl}", []).extend(iv[:, 1, j].tolist())

        if backend == "polars":
            import polars as pl

            return pl.DataFrame(cols_accum)
        import pandas as pd

        return pd.DataFrame(cols_accum)

    def fit(
        self,
        df: Any,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        X_cols: Sequence[str] | None = None,
    ) -> "ConformalForecast":
        """Fit all models on every series in ``df``."""
        items, last_ds, backend = self._extract_panel(df, id_col, time_col, target_col, X_cols)
        self._id_col = id_col
        self._time_col = time_col
        self._target_col = target_col
        self._last_ds = last_ds
        self._backend = backend

        def _fit_one(item):
            uid, y_arr, x_arr, _ = item
            fitted = []
            for m_proto in self.models:
                m = _clone_model(m_proto)
                if x_arr is not None:
                    try:
                        m.fit(y_arr, X=x_arr)
                    except TypeError:
                        m.fit(y_arr)
                else:
                    m.fit(y_arr)
                fitted.append(m)
            return uid, fitted

        if self.n_jobs > 1 and len(items) > 1:
            first = _fit_one(items[0])
            with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
                pairs = [first, *ex.map(_fit_one, items[1:])]
        else:
            pairs = [_fit_one(it) for it in items]

        self.fitted_ = dict(pairs)
        return self

    def predict(
        self,
        h: int,
        level: float | Sequence[float] | None = (80, 90, 95),
        X_df: Any | None = None,
    ):
        """Generate ``h``-step conformal forecasts from previously fitted models."""
        if not self.fitted_:
            raise RuntimeError("Call fit() before predict().")
        h = int(h)
        levels = _normalize_levels(level)
        x_fut_map = self._extract_future_X(X_df) if X_df is not None else {}

        out_map: dict[Any, dict[str, ForecastResult]] = {}
        for uid, fitted_models in self.fitted_.items():
            x_fut = x_fut_map.get(uid)
            mod_res: dict[str, ForecastResult] = {}
            for m_proto, m in zip(self.models, fitted_models):
                name = _model_name(m_proto)
                fc_kwargs: dict[str, Any] = {}
                if levels:
                    fc_kwargs["level"] = levels if len(levels) > 1 else levels[0]
                if x_fut is not None:
                    try:
                        res = m.forecast(h, X_future=x_fut, **fc_kwargs)
                    except TypeError:
                        res = m.forecast(h, **fc_kwargs)
                else:
                    res = m.forecast(h, **fc_kwargs)
                mod_res[name] = res
            out_map[uid] = mod_res

        if self._backend in ("pandas", "polars"):
            return self._build_dataframe(out_map, h, levels, self._last_ds, self._id_col, self._time_col, self._backend)
        return out_map

    def _extract_future_X(self, X_df: Any) -> dict[Any, np.ndarray]:
        if isinstance(X_df, dict):
            return {k: np.asarray(v, dtype=np.float64) for k, v in X_df.items()}
        if _is_polars_df(X_df):
            exog_cols = [c for c in X_df.columns if c not in (self._id_col, self._time_col, self._target_col)]
            out = {}
            for (uid,), grp in X_df.group_by([self._id_col], maintain_order=True):
                g = grp.sort(self._time_col) if self._time_col in grp.columns else grp
                out[uid] = np.column_stack([g[c].to_numpy().astype(np.float64, copy=False) for c in exog_cols])
            return out
        if _is_pandas_df(X_df):
            exog_cols = [c for c in X_df.columns if c not in (self._id_col, self._time_col, self._target_col)]
            out = {}
            for uid, grp in X_df.groupby(self._id_col, sort=False):
                g = grp.sort_values(self._time_col) if self._time_col in grp.columns else grp
                out[uid] = g[exog_cols].to_numpy(dtype=np.float64)
            return out
        raise TypeError("X_df must be a dict {unique_id: array}, pandas.DataFrame, or polars.DataFrame.")

    def forecast(
        self,
        df: Any,
        h: int,
        level: float | Sequence[float] | None = (80, 90, 95),
        X_df: Any | None = None,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        X_cols: Sequence[str] | None = None,
    ):
        """Fit and produce ``h``-step conformal forecasts in a single call.

        Returns a tidy ``polars.DataFrame`` when ``df`` is Polars, a
        ``pandas.DataFrame`` when ``df`` is pandas, or a nested
        ``dict[unique_id, dict[model_name, ForecastResult]]`` for dict / NumPy.
        """
        h = int(h)
        levels = _normalize_levels(level)
        items, last_ds, backend = self._extract_panel(df, id_col, time_col, target_col, X_cols)
        self._id_col = id_col
        self._time_col = time_col
        self._target_col = target_col
        self._last_ds = last_ds
        self._backend = backend
        x_fut_map = self._extract_future_X(X_df) if X_df is not None else {}

        def _run_item(item):
            uid, y_arr, x_hist, _ = item
            return _forecast_one_series(uid, y_arr, self.models, h, levels, x_hist, x_fut_map.get(uid))

        if self.n_jobs > 1 and len(items) > 1:
            first = _run_item(items[0])
            with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
                triples = [first, *ex.map(_run_item, items[1:])]
        else:
            triples = [_run_item(it) for it in items]

        out_map = {uid: res_dict for uid, res_dict, _ in triples}
        self.fitted_ = {uid: flist for uid, _, flist in triples}

        if backend in ("pandas", "polars"):
            return self._build_dataframe(out_map, h, levels, last_ds, id_col, time_col, backend)
        return out_map

    def cross_validation(
        self,
        df: Any,
        h: int,
        step_size: int = 1,
        n_windows: int = 1,
        level: float | Sequence[float] | None = (80, 90, 95),
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        X_cols: Sequence[str] | None = None,
    ):
        """Strictly causal rolling-origin temporal cross-validation.

        Evaluates every model over ``n_windows`` expanding-window cutoffs spaced
        by ``step_size`` steps, each forecasting ``h`` steps ahead using strictly
        historical observations before the cutoff.

        Returns a tidy ``polars.DataFrame`` (if given Polars), ``pandas.DataFrame``
        (if given pandas), or ``dict[unique_id, list[dict]]`` (if given dict/NumPy)
        with ``unique_id``, ``ds``, ``cutoff``, ``y``, point forecasts, and
        conformal interval bounds ready for :func:`~conformalforecasting.evaluate`.
        """
        h = int(h)
        step = int(step_size)
        nw = int(n_windows)
        if h < 1 or step < 1 or nw < 1:
            raise ValueError("h, step_size, and n_windows must all be positive integers.")
        levels = _normalize_levels(level)
        items, last_ds, backend = self._extract_panel(df, id_col, time_col, target_col, X_cols)
        self._id_col = id_col
        self._time_col = time_col
        self._target_col = target_col
        self._last_ds = last_ds
        self._backend = backend

        def _cv_one(item):
            uid, y_arr, x_arr, ds_arr = item
            T = y_arr.size
            min_origin = T - h - (nw - 1) * step
            if min_origin < 2:
                raise ValueError(
                    f"Series {uid!r} (length {T}) is too short for h={h}, "
                    f"n_windows={nw}, step_size={step} (need at least {h + (nw - 1) * step + 2} observations)."
                )
            windows_out = []
            for w in range(nw):
                origin = min_origin + w * step
                y_tr = y_arr[:origin]
                y_te = y_arr[origin : origin + h]
                x_tr = x_arr[:origin] if x_arr is not None else None
                x_te = x_arr[origin : origin + h] if x_arr is not None else None
                _, res_dict, _ = _forecast_one_series(uid, y_tr, self.models, h, levels, x_tr, x_te)
                windows_out.append(
                    {
                        "cutoff": ds_arr[origin - 1],
                        "ds": ds_arr[origin : origin + h],
                        "y": y_te,
                        "forecasts": res_dict,
                    }
                )
            return uid, windows_out

        if self.n_jobs > 1 and len(items) > 1:
            first = _cv_one(items[0])
            with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
                pairs = [first, *ex.map(_cv_one, items[1:])]
        else:
            pairs = [_cv_one(it) for it in items]

        cv_map = dict(pairs)
        if backend == "dict":
            return cv_map

        cols_accum: dict[str, list[Any]] = {id_col: [], time_col: [], "cutoff": [], target_col: []}
        for uid, windows in cv_map.items():
            for w in windows:
                cols_accum[id_col].extend([uid] * h)
                cols_accum[time_col].extend(list(w["ds"]))
                cols_accum["cutoff"].extend([w["cutoff"]] * h)
                cols_accum[target_col].extend(w["y"].tolist())
                for mname, res in w["forecasts"].items():
                    cols_accum.setdefault(mname, []).extend(res.predictions.tolist())
                    if levels:
                        iv = res.intervals
                        if iv.ndim == 2:
                            lbl = _format_level(levels[0])
                            cols_accum.setdefault(f"{mname}-lo-{lbl}", []).extend(iv[:, 0].tolist())
                            cols_accum.setdefault(f"{mname}-hi-{lbl}", []).extend(iv[:, 1].tolist())
                        else:
                            for j, lv in enumerate(levels):
                                lbl = _format_level(lv)
                                cols_accum.setdefault(f"{mname}-lo-{lbl}", []).extend(iv[:, 0, j].tolist())
                                cols_accum.setdefault(f"{mname}-hi-{lbl}", []).extend(iv[:, 1, j].tolist())

        if backend == "polars":
            import polars as pl

            return pl.DataFrame(cols_accum)
        import pandas as pd

        return pd.DataFrame(cols_accum)

    @staticmethod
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
    ):
        """Evaluate point & probabilistic metrics on ``cross_validation()`` output."""
        return _evaluate_metrics(
            cv_df=cv_df,
            train_df=train_df,
            models=models,
            metrics=metrics,
            season_length=season_length,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
        )
