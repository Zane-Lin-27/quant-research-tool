"""逐截面回归 / Fama-MacBeth: 与逐日 np.linalg.lstsq 的参考实现对账.

跑法: python -m pytest quantlib/factor/tests/test_regression.py -q
      (没装 pytest 也可以直接 python quantlib/factor/tests/test_regression.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from quantlib.factor.stats import cross_sectional_ols, fama_macbeth, newey_west_t  # noqa: E402


def _panel(n_days=40, n_assets=120, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "date": np.repeat(pd.bdate_range("2024-01-01", periods=n_days), n_assets),
        "asset": np.tile([f"{i:06d}.SZ" for i in range(n_assets)], n_days),
    })
    df["x1"] = rng.normal(size=len(df))
    df["x2"] = rng.normal(size=len(df)) * 5 + 100            # 量纲大、均值远离 0
    df["w"] = rng.uniform(0.5, 2.0, len(df))
    df["y"] = 0.3 * df["x1"] - 0.02 * df["x2"] + rng.normal(size=len(df))
    for c in ("x1", "x2", "y"):                               # 各自独立的缺失
        df.loc[rng.random(len(df)) < 0.05, c] = np.nan
    df.loc[rng.random(len(df)) < 0.01, "x1"] = np.inf
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)      # 乱序


def _loop_ols(df, y, x_cols, add_const=True, weight=None, min_obs=0):
    """逐日 lstsq 参考实现."""
    out = {}
    for dt, g in df.groupby("date"):
        v = g[[y, *x_cols] + ([weight] if weight else [])].replace([np.inf, -np.inf], np.nan).dropna()
        if len(v) < min_obs:
            out[dt] = [np.nan] * (len(x_cols) + add_const)
            continue
        X = v[x_cols].to_numpy(float)
        if add_const:
            X = np.column_stack([np.ones(len(v)), X])
        sw = np.sqrt(v[weight].to_numpy(float)) if weight else np.ones(len(v))
        out[dt] = np.linalg.lstsq(X * sw[:, None], v[y].to_numpy(float) * sw, rcond=None)[0]
    return pd.DataFrame(out, index=(["const"] if add_const else []) + list(x_cols)).T


def test_matches_daily_lstsq():
    df = _panel()
    for add_const in (True, False):
        res = cross_sectional_ols(df, "y", ["x1", "x2"], add_const=add_const)
        ref = _loop_ols(df, "y", ["x1", "x2"], add_const=add_const)
        np.testing.assert_allclose(res.coefs.to_numpy(), ref.to_numpy(), rtol=1e-8, atol=1e-10)
        assert list(res.coefs.columns) == list(ref.columns)
        assert res.coefs.index.equals(ref.index)


def test_weighted_matches_wls():
    df = _panel(seed=1)
    res = cross_sectional_ols(df, "y", ["x1", "x2"], weight_col="w")
    ref = _loop_ols(df, "y", ["x1", "x2"], weight="w")
    np.testing.assert_allclose(res.coefs.to_numpy(), ref.to_numpy(), rtol=1e-8, atol=1e-10)


def test_nobs_and_r2():
    df = _panel(seed=2)
    res = cross_sectional_ols(df, "y", ["x1", "x2"])
    v = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["y", "x1", "x2"])
    assert res.nobs.to_dict() == v.groupby("date").size().to_dict()
    g = v[v["date"] == res.coefs.index[3]]
    X = np.column_stack([np.ones(len(g)), g[["x1", "x2"]].to_numpy(float)])
    b = np.linalg.lstsq(X, g["y"].to_numpy(float), rcond=None)[0]
    e = g["y"].to_numpy(float) - X @ b
    r2 = 1 - (e @ e) / ((g["y"] - g["y"].mean()) ** 2).sum()
    np.testing.assert_allclose(res.r2.iloc[3], r2, rtol=1e-9)


def test_min_obs_blanks_thin_cross_sections():
    df = _panel(n_days=6, n_assets=30, seed=3)
    thin = df["date"] == df["date"].min()
    df = df[~thin | (df["asset"] < "000008.SZ")]            # 第一天只剩不到 8 只
    res = cross_sectional_ols(df, "y", ["x1"], min_obs=10)
    assert res.coefs.iloc[0].isna().all() and res.coefs.iloc[1:].notna().all().all()
    assert np.isnan(res.r2.iloc[0])


def test_transforms_match_manual():
    df = _panel(seed=4)
    res = cross_sectional_ols(df, "y", ["x1", "x2"], transform={"x1": "rank", "x2": "zscore"})
    v = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["y", "x1", "x2"]).copy()   # 变换只在有效样本内做
    g = v.groupby("date")
    v["x1"] = g["x1"].rank(pct=True) - 0.5
    v["x2"] = (v["x2"] - g["x2"].transform("mean")) / g["x2"].transform("std")
    ref = _loop_ols(v, "y", ["x1", "x2"])
    np.testing.assert_allclose(res.coefs.to_numpy(), ref.to_numpy(), rtol=1e-8, atol=1e-10)


def test_zero_variance_regressor_is_nan_others_unaffected():
    df = _panel(n_days=8, seed=5)
    d0 = df["date"].min()
    df["dummy"] = (np.arange(len(df)) % 7 == 0).astype(float)
    df.loc[df["date"] == d0, "dummy"] = 0.0                  # 这天哑变量全为 0
    res = cross_sectional_ols(df, "y", ["x1", "dummy"])
    assert np.isnan(res.coefs.loc[d0, "dummy"])
    alone = cross_sectional_ols(df, "y", ["x1"])            # 那天等价于不带 dummy 的回归
    np.testing.assert_allclose(res.coefs.loc[d0, ["const", "x1"]], alone.coefs.loc[d0], rtol=1e-9)
    assert res.coefs.drop(index=d0).notna().all().all()


def test_summary_is_fama_macbeth():
    df = _panel(n_days=120, seed=6)
    res = fama_macbeth(df, "y", ["x1", "x2"])
    s = res.summary(lags=4)
    np.testing.assert_allclose(s["coef"], res.coefs.mean())
    np.testing.assert_allclose(s.loc["x1", "t"], newey_west_t(res.coefs["x1"].to_numpy(), 4))
    assert abs(s.loc["x1", "coef"] - 0.3) < 0.03 and s.loc["x1", "t"] > 10
    assert abs(s.loc["x2", "coef"] + 0.02) < 0.01
    assert (s["n"] == 120).all()


def test_by_accepts_array_key():
    df = _panel(n_days=10, seed=7)
    month = df["date"].dt.day.to_numpy() % 2                 # 任意数组分组键
    res = cross_sectional_ols(df, "y", ["x1"], by=month)
    assert list(res.coefs.index) == [0, 1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
