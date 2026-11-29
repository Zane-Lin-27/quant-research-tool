"""neutralize_frame (长表中性化) 的正确性测试 —— 逐日用 statsmodels OLS + 行业哑变量做参考.

跑法: python -m pytest quantlib/factor/tests/test_preprocess.py -q
      (没装 pytest 也可以直接 python quantlib/factor/tests/test_preprocess.py)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quantlib.factor.preprocess import neutralize_frame  # noqa: E402


def make_panel(n_assets=300, n_days=6, n_groups=5, seed=0):
    """行业逐日随机重分 (时变), 行顺序打乱, 检查结果按 df.index 对齐而不是按位置."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "date": np.repeat(pd.date_range("2024-01-01", periods=n_days), n_assets),
        "asset": np.tile([f"S{i:04d}" for i in range(n_assets)], n_days),
    })
    df["x1"], df["x2"] = rng.normal(size=len(df)), rng.normal(size=len(df))
    df["ind"] = rng.integers(0, n_groups, len(df)).astype(str)
    df["f"] = 0.5 * df["x1"] - 0.3 * df["x2"] + df["ind"].astype(int) * 0.2 + rng.normal(size=len(df))
    df.loc[rng.random(len(df)) < 0.05, "f"] = np.nan
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def reference(df, x_cols, group_col=None):
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("date"):
        g = g.dropna(subset=["f"] + x_cols)
        X = g[x_cols]
        if group_col:
            X = pd.concat([X, pd.get_dummies(g[group_col], drop_first=True, dtype=float)], axis=1)
        out[g.index] = sm.OLS(g["f"], sm.add_constant(X)).fit().resid
    return out


def test_matches_ols_continuous():
    df = make_panel()
    got = neutralize_frame(df, "f", ["x1", "x2"], min_count=0)
    np.testing.assert_allclose(got, reference(df, ["x1", "x2"]), rtol=0, atol=1e-6, equal_nan=True)   # neutralize 带 1e-8 相对岭项


def test_matches_ols_time_varying_groups():
    df = make_panel()
    got = neutralize_frame(df, "f", ["x1"], group_col="ind", min_count=0)
    np.testing.assert_allclose(got, reference(df, ["x1"], "ind"), rtol=0, atol=1e-6, equal_nan=True)   # neutralize 带 1e-8 相对岭项


def test_inf_drops_only_that_row():
    df = make_panel()
    day = df["date"].iloc[0]
    i = df.index[(df["date"] == day) & df["f"].notna()][0]
    df.loc[i, "f"] = np.inf
    got = neutralize_frame(df, "f", ["x1"], min_count=0)
    assert np.isnan(got[i])
    assert got[(df["date"] == day) & np.isfinite(df["f"])].notna().all()


def test_winsorize_standardize_steps():
    df = make_panel()
    got = neutralize_frame(df, "f", ["x1"], winsorize="mad", standardize="zscore", min_count=0)
    daily = got.groupby(df["date"])
    np.testing.assert_allclose(daily.mean(), 0, atol=1e-12)
    np.testing.assert_allclose(daily.std(ddof=0), 1, atol=1e-12)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
