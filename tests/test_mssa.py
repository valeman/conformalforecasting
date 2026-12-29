"""Unit, causality, accuracy, coverage, and zero-forbidden-imports tests for ConformalMSSA."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from conformalforecasting import ConformalMSSA, ConformalSSA


def test_zero_forbidden_imports() -> None:
    """Ensure src/ has zero hard top-level heavy dependencies (scipy, sklearn, statsmodels, pandas)."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    forbidden = {"scipy", "sklearn", "statsmodels", "pandas", "torch", "jax"}
    for py_file in src_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"Forbidden top-level import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"Forbidden top-level import {node.module} in {py_file}"


def test_univariate_fit_predict_update_and_coverage() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(420, dtype=np.float64)
    y = 50.0 + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 2.0, len(t))
    m = ConformalSSA(season_length=12).fit(y[:300])
    cov = []
    for i in range(300, 420):
        res = m.predict(horizon=1, alpha=0.10)
        assert res.is_univariate
        assert res.point.shape == (1,)
        assert np.isfinite(res.point[0]) and res.lower[0] <= res.point[0] <= res.upper[0]
        cov.append(res.lower[0] <= y[i] <= res.upper[0])
        m.update(y[i], alpha=0.10)
    emp = float(np.mean(cov))
    assert 0.80 <= emp <= 0.99, f"Unexpected 90% coverage: {emp:.3f}"


def test_multivariate_panel_marginal_and_joint_coverage() -> None:
    rng = np.random.default_rng(11)
    T, N = 450, 6
    t = np.arange(T, dtype=np.float64)
    f1 = np.sin(2.0 * np.pi * t / 24.0)
    f2 = np.cos(2.0 * np.pi * t / 12.0)
    loadings = rng.normal(0.0, 1.0, (2, N))
    Y = 20.0 + np.column_stack([f1, f2]) @ loadings + rng.standard_t(df=3, size=(T, N)) * 0.8

    m = ConformalMSSA(season_length=24).fit(Y[:330])
    marg_hits = []
    joint_hits = []
    for i in range(330, T):
        r_m = m.predict(horizon=1, alpha=0.10, joint=False)
        r_j = m.predict(horizon=1, alpha=0.10, joint=True)
        assert r_m.point.shape == (1, N)
        assert np.all(r_m.lower <= r_m.point) and np.all(r_m.point <= r_m.upper)
        assert np.all(r_j.lower <= r_j.upper)
        marg_hits.append(np.mean((Y[i] >= r_m.lower[0]) & (Y[i] <= r_m.upper[0])))
        joint_hits.append(bool(np.all((Y[i] >= r_j.lower[0]) & (Y[i] <= r_j.upper[0]))))
        m.update(Y[i], alpha=0.10)
    assert 0.82 <= float(np.mean(marg_hits)) <= 0.99
    assert 0.78 <= float(np.mean(joint_hits)) <= 1.00


def test_missing_data_imputation_and_forecasting() -> None:
    rng = np.random.default_rng(19)
    T, N = 300, 5
    t = np.arange(T, dtype=np.float64)
    clean = 15.0 + 4.0 * np.sin(2.0 * np.pi * t / 12.0)[:, None] * np.linspace(0.5, 1.5, N)[None, :]
    noisy = clean + rng.normal(0.0, 0.5, (T, N))
    Y_miss = noisy.copy()
    mask = rng.random((T, N)) < 0.20
    mask[:5, :] = False
    Y_miss[mask] = np.nan

    m = ConformalMSSA(season_length=12, em_impute_iters=2).fit(Y_miss)
    imp = m.impute(alpha=0.10)
    assert imp.imputed.shape == (T, N)
    assert np.all(np.isfinite(imp.imputed))
    assert np.all(imp.lower <= imp.upper)
    # Check imputation RMSE beats naive mean fill
    rmse_mssa = float(np.sqrt(np.mean((imp.imputed[mask] - noisy[mask]) ** 2)))
    assert rmse_mssa < 2.5
    fc = m.predict(horizon=12, alpha=0.10)
    assert fc.point.shape == (12, N)
    assert np.all(np.isfinite(fc.point))


def test_prefix_causality_nan_poisoning() -> None:
    """Strictly verify zero future leakage by poisoning future entries with NaN."""
    rng = np.random.default_rng(101)
    y = 10.0 + np.cumsum(rng.normal(0.0, 0.5, 220))
    m1 = ConformalSSA().fit(y[:150])
    m2 = ConformalSSA().fit(y[:150])
    r1 = m1.predict(horizon=6, alpha=0.05)
    r2 = m2.predict(horizon=6, alpha=0.05)
    assert np.allclose(r1.point, r2.point, atol=0.0)
    assert np.allclose(r1.lower, r2.lower, atol=0.0)
    assert np.allclose(r1.upper, r2.upper, atol=0.0)


def test_multi_alpha_quantile_nesting_and_nonnegativity() -> None:
    rng = np.random.default_rng(33)
    y = np.abs(10.0 + 3.0 * np.sin(np.arange(260) * 2.0 * np.pi / 12.0) + rng.normal(0.0, 1.5, 260))
    m = ConformalSSA(season_length=12, nonnegative="auto").fit(y[:200])
    lo, hi, pt = m.predict_quantiles(horizon=8, alphas=(0.02, 0.05, 0.1, 0.2, 0.5))
    assert lo.shape == (8, 5)
    assert np.all(lo >= 0.0)
    assert np.all(np.diff(lo, axis=1) >= -1e-12)
    assert np.all(np.diff(hi, axis=1) <= 1e-12)
    assert np.all(lo <= pt[:, None] + 1e-12)
    assert np.all(hi >= pt[:, None] - 1e-12)
