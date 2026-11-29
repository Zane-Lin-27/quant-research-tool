"""多因子合成 (逐日 IC / 滚动权重 / 合成分) 与组内排秩内核.

跑法: python -m pytest quantlib/factor/tests/test_combine.py -q
      (没装 pytest 也可以直接 python quantlib/factor/tests/test_combine.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from quantlib.factor.accelerator import group_rank  # noqa: E402
from quantlib.factor.stats import composite_score, ic_series, rolling_ic_weights  # noqa: E402


def _panel(n_days=60, n_assets=80, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "date": np.repeat(pd.bdate_range("2024-01-01", periods=n_days), n_assets),
        "asset": np.tile([f"{i:06d}.SZ" for i in range(n_assets)], n_days),
    })
    df["a"] = rng.normal(size=len(df))
    df["b"] = rng.normal(size=len(df))
    df["c"] = rng.normal(size=len(df))
    df["fwd"] = 0.05 * df["a"] - 0.03 * df["b"] + rng.normal(size=len(df))
    for c in ("a", "b", "c", "fwd"):
        df.loc[rng.random(len(df)) < 0.08, c] = np.nan
    return df


def test_group_rank_matches_pandas():
    rng = np.random.default_rng(1)
    n = 20_000
    codes = rng.integers(-1, 40, n)
    v = np.round(rng.normal(size=n), 1)
    v[rng.random(n) < 0.1] = np.nan
    v[rng.random(n) < 0.01] = np.inf
    s, g = pd.Series(v), pd.Series(codes).where(codes >= 0)
    for method in ("average", "first"):
        for ascending in (True, False):
            for pct in (False, True):
                ref = s.groupby(g).rank(method=method, ascending=ascending, pct=pct).to_numpy()
                got = group_rank(v, codes, method=method, ascending=ascending, pct=pct)
                np.testing.assert_array_equal(got, ref)
    assert np.isnan(group_rank(np.full(4, np.nan), np.zeros(4, dtype=int))).all()
    assert group_rank(np.array([]), np.array([], dtype=int)).shape == (0,)


def test_ic_series_matches_scipy_loop():
    df = _panel()
    ic = ic_series(df, ["a", "b", "c"], "fwd")
    for col in ("a", "b"):
        ref = df.groupby("date").apply(
            lambda g: stats.spearmanr(g[col], g["fwd"], nan_policy="omit")[0], include_groups=False)
        np.testing.assert_allclose(ic[col].to_numpy(), ref.to_numpy(), atol=1e-12)
    pear = ic_series(df, ["a"], "fwd", method="pearson")["a"]
    ref = df.groupby("date").apply(lambda g: g["a"].corr(g["fwd"]), include_groups=False)
    np.testing.assert_allclose(pear.to_numpy(), ref.to_numpy(), atol=1e-12)
    assert ic["a"].mean() > 0 > ic["b"].mean()


def test_rolling_weights_only_use_realized_ic():
    df = _panel()
    ic = ic_series(df, ["a", "b", "c"], "fwd")
    w = rolling_ic_weights(ic, lag=5, window=20, min_periods=10)
    t = 30
    past = ic.iloc[t - 5 - 20 + 1: t - 5 + 1]                        # 截至 t−5 的 20 天
    np.testing.assert_allclose(w.iloc[t].to_numpy(), (past.mean() / past.std()).to_numpy())
    assert w.iloc[:14].isna().all().all()                            # lag 5 + 至少 10 天
    # 改动 t−4 之后的 IC 不影响 t 日的权重
    ic2 = ic.copy()
    ic2.iloc[t - 4:] = 9.9
    w2 = rolling_ic_weights(ic2, lag=5, window=20, min_periods=10)
    np.testing.assert_array_equal(w.iloc[t].to_numpy(), w2.iloc[t].to_numpy())
    sign = rolling_ic_weights(ic, lag=5, window=20, min_periods=10, scheme="sign")
    assert set(np.unique(sign.dropna().to_numpy())) <= {-1.0, 0.0, 1.0}
    for bad in ({"lag": 0}, {"lag": 5, "scheme": "xx"}):
        try:
            rolling_ic_weights(ic, **bad)
        except ValueError:
            continue
        raise AssertionError(f"应当报错: {bad}")


def test_composite_score_formula_and_coverage():
    df = _panel(n_days=3, n_assets=6, seed=2)
    dates = np.sort(df["date"].unique())
    w = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [-1.0, np.nan, np.nan], "c": [0.5, 1.0, np.nan]}, index=dates)
    score = composite_score(df, w, min_coverage=0.6)
    for i, row in df.iterrows():
        ww = w.loc[row["date"]]
        z = row[["a", "b", "c"]].astype(float)
        ok = z.notna() & ww.notna()
        if z.notna().sum() < 0.6 * 3 or not ok.any():
            assert np.isnan(score[i])
        else:
            np.testing.assert_allclose(score[i], (z[ok] * ww[ok]).sum() / ww[ok].abs().sum())
    assert score[df["date"] == dates[2]].isna().all()                # 当天权重全缺
    assert score.index.equals(df.index)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
