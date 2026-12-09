"""Zero-bloat multi-series panel forecasting API (drop-in StatsForecast ergonomics).

Works natively with plain Python dicts (``{unique_id: 1d_array}``), 2D NumPy
arrays, or optional ``pandas.DataFrame`` panels using the standard long-format
``(unique_id, ds, y)`` schema — with zero hard dependencies beyond NumPy.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

import numpy as np

from conformalforecasting.ets import ForecastResult

__all__ = ["ConformalForecast"]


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
        # Fit with optional exogenous covariates if supported by the model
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
    supporting plain dicts, 2D NumPy arrays, or optional ``pandas.DataFrame``
    inputs in standard ``(unique_id, ds, y)`` long format.

    Parameters
    ----------
    models : sequence of forecaster instances
        List of unfitted ``conformalforecasting`` forecasters (e.g.
        ``[ConformalAutoForecast(season_length=12), ConformalAutoETS(seasonal_period=12)]``).
    freq : str or int, default=1
        Step frequency used to generate future ``ds`` indices when given a
        ``pandas.DataFrame`` (e.g. ``"D"``, ``"W"``, ``"MS"``, ``"h"``, or integer step).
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
        self._was_dataframe = False

    def _extract_panel(
        self,
        data: Any,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        X_cols: Sequence[str] | None = None,
    ) -> tuple[list[tuple[Any, np.ndarray, np.ndarray | None]], dict[Any, Any], bool]:
        # Dict of {uid: 1D array}
        if isinstance(data, dict):
            items = [(uid, np.asarray(vals, dtype=np.float64).ravel(), None) for uid, vals in data.items()]
            last_ds = {uid: len(y) - 1 for uid, y, _ in items}
            return items, last_ds, False

        # 2D NumPy array: shape (n_series, T)
        if isinstance(data, np.ndarray):
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            items = [(i, arr[i].ravel(), None) for i in range(arr.shape[0])]
            last_ds = {i: arr.shape[1] - 1 for i in range(arr.shape[0])}
            return items, last_ds, False

        # Optional pandas.DataFrame (duck-typed so pandas stays optional!)
        if hasattr(data, "groupby") and hasattr(data, "columns"):
            cols = set(data.columns)
            for req in (id_col, time_col, target_col):
                if req not in cols:
                    raise ValueError(f"DataFrame missing required column {req!r}.")
            exog_cols = list(X_cols) if X_cols is not None else [
                c for c in data.columns if c not in (id_col, time_col, target_col)
            ]
            items = []
            last_ds = {}
            for uid, grp in data.groupby(id_col, sort=False):
                g = grp.sort_values(time_col)
                y_arr = g[target_col].to_numpy(dtype=np.float64)
                x_arr = g[exog_cols].to_numpy(dtype=np.float64) if exog_cols else None
                items.append((uid, y_arr, x_arr))
                last_ds[uid] = g[time_col].iloc[-1]
            return items, last_ds, True

        raise TypeError(
            "data must be a dict {unique_id: array}, a 1D/2D numpy.ndarray, "
            "or a pandas.DataFrame with (unique_id, ds, y) columns."
        )

    def _future_ds(self, last_val: Any, h: int):
        try:
            import pandas as pd

            if isinstance(last_val, (pd.Timestamp, np.datetime64)):
                rng = pd.date_range(start=pd.Timestamp(last_val), periods=h + 1, freq=self.freq)
                return rng[1:].to_numpy()
        except Exception:
            pass
        step = self.freq if isinstance(self.freq, (int, float)) else 1
        return np.array([last_val + step * (k + 1) for k in range(h)])

    def _build_dataframe(
        self,
        out_map: dict[Any, dict[str, ForecastResult]],
        h: int,
        levels: tuple[float, ...],
        last_ds: dict[Any, Any],
        id_col: str,
        time_col: str,
    ):
        import pandas as pd

        frames = []
        for uid, mod_res in out_map.items():
            row_dict: dict[str, Any] = {
                id_col: [uid] * h,
                time_col: self._future_ds(last_ds[uid], h),
            }
            for mname, res in mod_res.items():
                row_dict[mname] = res.predictions
                if levels:
                    iv = res.intervals
                    if iv.ndim == 2:
                        lbl = _format_level(levels[0])
                        row_dict[f"{mname}-lo-{lbl}"] = iv[:, 0]
                        row_dict[f"{mname}-hi-{lbl}"] = iv[:, 1]
                    else:
                        for j, lv in enumerate(levels):
                            lbl = _format_level(lv)
                            row_dict[f"{mname}-lo-{lbl}"] = iv[:, 0, j]
                            row_dict[f"{mname}-hi-{lbl}"] = iv[:, 1, j]
            frames.append(pd.DataFrame(row_dict))
        return pd.concat(frames, ignore_index=True)

    def fit(
        self,
        df: Any,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        X_cols: Sequence[str] | None = None,
    ) -> "ConformalForecast":
        """Fit all models on every series in ``df``."""
        items, last_ds, is_df = self._extract_panel(df, id_col, time_col, target_col, X_cols)
        self._id_col = id_col
        self._time_col = time_col
        self._target_col = target_col
        self._last_ds = last_ds
        self._was_dataframe = is_df

        def _fit_one(item):
            uid, y_arr, x_arr = item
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
            # Warm up first series on main thread so optional Numba JIT caches compile cleanly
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

        if self._was_dataframe:
            return self._build_dataframe(out_map, h, levels, self._last_ds, self._id_col, self._time_col)
        return out_map

    def _extract_future_X(self, X_df: Any) -> dict[Any, np.ndarray]:
        if isinstance(X_df, dict):
            return {k: np.asarray(v, dtype=np.float64) for k, v in X_df.items()}
        if hasattr(X_df, "groupby") and hasattr(X_df, "columns"):
            exog_cols = [c for c in X_df.columns if c not in (self._id_col, self._time_col, self._target_col)]
            out = {}
            for uid, grp in X_df.groupby(self._id_col, sort=False):
                g = grp.sort_values(self._time_col) if self._time_col in grp.columns else grp
                out[uid] = g[exog_cols].to_numpy(dtype=np.float64)
            return out
        raise TypeError("X_df must be a dict {unique_id: array} or a pandas.DataFrame.")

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

        Returns a tidy ``pandas.DataFrame`` when ``df`` is a ``pandas.DataFrame``,
        or a nested ``dict[unique_id, dict[model_name, ForecastResult]]`` for
        dict / NumPy inputs.
        """
        h = int(h)
        levels = _normalize_levels(level)
        items, last_ds, is_df = self._extract_panel(df, id_col, time_col, target_col, X_cols)
        self._id_col = id_col
        self._time_col = time_col
        self._target_col = target_col
        self._last_ds = last_ds
        self._was_dataframe = is_df
        x_fut_map = self._extract_future_X(X_df) if X_df is not None else {}

        def _run_item(item):
            uid, y_arr, x_hist = item
            return _forecast_one_series(uid, y_arr, self.models, h, levels, x_hist, x_fut_map.get(uid))

        if self.n_jobs > 1 and len(items) > 1:
            # Warm up first series on main thread so optional Numba JIT caches compile cleanly
            first = _run_item(items[0])
            with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
                triples = [first, *ex.map(_run_item, items[1:])]
        else:
            triples = [_run_item(it) for it in items]

        out_map = {uid: res_dict for uid, res_dict, _ in triples}
        self.fitted_ = {uid: flist for uid, _, flist in triples}

        if is_df:
            return self._build_dataframe(out_map, h, levels, last_ds, id_col, time_col)
        return out_map
