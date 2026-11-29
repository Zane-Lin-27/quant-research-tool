"""FactorOperator 时序回归 / TS_RANK 的正确性测试 —— 逐窗口用 statsmodels / pandas 做参考.

跑法: python -m pytest quantlib/factor/tests/test_operators.py -q
      (没装 pytest 也可以直接 python quantlib/factor/tests/test_operators.py)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quantlib.factor.operators import FactorOperator  # noqa: E402


def make_panel(n_assets=4, n_days=80, seed=0, nan_frac=0.03):
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_assets):
        n = n_days - 7 * a                      # 各资产长度不同
        x = rng.normal(size=n)
        c1 = rng.normal(size=n) + 0.5 * x       # 和 x 相关的控制变量
        c2 = rng.normal(size=n)
        y = 0.3 + 1.5 * x - 0.7 * c1 + 0.2 * c2 + rng.normal(scale=0.5, size=n)
        rows.append(pd.DataFrame({
            "asset": f"A{a}", "date": pd.bdate_range("2020-01-01", periods=n),
            "x": x, "c1": c1, "c2": c2, "y": y,
            # 价格量级的变量, 检验数值稳定性 (RSRS 就是 high 对 low)
            "low": 1000 + np.cumsum(rng.normal(size=n)),
        }))
    df = pd.concat(rows, ignore_index=True)
    df["high"] = df["low"] * 1.01 + rng.normal(scale=0.5, size=len(df))
    mask = rng.random((len(df), 3)) < nan_frac
    for j, c in enumerate(["x", "c1", "y"]):
        df.loc[mask[:, j], c] = np.nan
    # 打乱输入顺序: operator 内部会重排
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def ref_reg(data, X, y, N, controls, const, min_periods, halflife=None):
    """逐资产逐窗口跑 statsmodels (halflife 给定时为 WLS), 返回与 data 对齐的 DataFrame."""
    regs = [X] + controls
    cols = ["alpha", "beta", "se_beta", "t_beta", "r2", "adj_r2", "sigma", "resid", "nobs"]
    out = pd.DataFrame(np.nan, index=data.index, columns=cols)
    for _, g in data.groupby("asset", sort=False):
        idx = g.index.to_numpy()
        for t in range(len(g)):
            w = g.iloc[max(0, t - N + 1): t + 1]
            lag = np.arange(len(w))[::-1]
            keep = w[regs + [y]].notna().all(axis=1).to_numpy()
            w = w[keep]
            wts = np.ones(len(w)) if halflife is None else 0.5 ** (lag[keep] / halflife)
            out.loc[idx[t], "nobs"] = len(w)
            p = len(regs) + int(const)
            if len(w) < min_periods or len(w) <= p:
                continue
            Xm = w[regs].to_numpy()
            if const:
                Xm = sm.add_constant(Xm, has_constant="add")
            r = sm.WLS(w[y].to_numpy(), Xm, weights=wts).fit()
            j = 1 if const else 0
            out.loc[idx[t], "alpha"] = r.params[0] if const else np.nan
            out.loc[idx[t], "beta"] = r.params[j]
            out.loc[idx[t], "se_beta"] = r.bse[j]
            out.loc[idx[t], "t_beta"] = r.tvalues[j]
            out.loc[idx[t], "r2"] = r.rsquared
            out.loc[idx[t], "adj_r2"] = r.rsquared_adj
            out.loc[idx[t], "sigma"] = np.sqrt(r.scale * len(w) / wts.sum())
            row = g.iloc[t]
            if row[regs + [y]].notna().all():
                xt = row[regs].to_numpy(dtype=float)
                out.loc[idx[t], "resid"] = row[y] - (r.params[0] if const else 0) - xt @ r.params[j:]
    return out


def _check(op, X, y, N, controls, const, min_periods=None, halflife=None):
    stats = ["beta", "se_beta", "t_beta", "r2", "adj_r2", "sigma", "resid", "nobs"]
    if const:
        stats = ["alpha"] + stats
    got = op.TS_REG(X, y, N, controls=controls, const=const, stats=stats,
                    min_periods=min_periods, halflife=halflife)
    ref = ref_reg(op.data, X, y, N, controls, const,
                  N if min_periods is None else min_periods, halflife)
    for s in stats:
        a, b = got[s].to_numpy(), ref[s].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"{s}: NaN 位置不一致"
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-9, equal_nan=True, err_msg=s)
    return got


def test_reg_single_var():
    op = FactorOperator(make_panel())
    _check(op, "x", "y", 20, [], const=True)


def test_reg_with_controls():
    op = FactorOperator(make_panel(seed=1))
    got = _check(op, "x", "y", 30, ["c1", "c2"], const=True)
    # 控制变量下 beta 应接近真值 1.5
    assert abs(np.nanmedian(got["beta"]) - 1.5) < 0.2


def test_reg_no_const_and_min_periods():
    op = FactorOperator(make_panel(seed=2))
    _check(op, "x", "y", 25, ["c2"], const=False)
    _check(op, "x", "y", 25, ["c1"], const=True, min_periods=15)


def test_reg_weighted():
    op = FactorOperator(make_panel(seed=4))
    _check(op, "x", "y", 30, [], const=True, min_periods=20, halflife=10)
    _check(op, "x", "y", 30, ["c1", "c2"], const=True, halflife=7)
    _check(op, "x", "y", 25, ["c2"], const=False, halflife=5)


def test_reg_price_scale():
    op = FactorOperator(make_panel(seed=3, nan_frac=0.0))
    _check(op, "low", "high", 20, [], const=True)


def test_vector_stats_and_single_return():
    op = FactorOperator(make_panel(seed=4))
    beta = op.TS_REG("x", "y", 20, controls=["c1"])
    assert isinstance(beta, np.ndarray) and beta.shape == (len(op.data),)
    np.testing.assert_array_equal(beta, op.BETA("x", "y", 20, controls=["c1"]))
    df = op.TS_REG("x", "y", 20, controls=["c1"], stats="tstat")
    assert list(df.columns) == ["t_const", "t_x", "t_c1"]
    df2 = op.TS_REG("x", "y", 20, controls=["c1"], stats=["coef", "se"])
    np.testing.assert_allclose(df["t_x"], df2["coef_x"] / df2["se_x"], equal_nan=True)


def test_collinear_gives_nan():
    df = make_panel(seed=5, nan_frac=0.0)
    df["x2"] = 2 * df["x"]
    df["const_col"] = 3.0
    op = FactorOperator(df)
    assert np.isnan(op.TS_REG("x", "y", 20, controls=["x2"])).all()
    assert np.isnan(op.TS_REG("const_col", "y", 20)).all()


def test_rsrs_and_rsi_run():
    op = FactorOperator(make_panel(seed=6, nan_frac=0.0))
    before = list(op.data.columns)
    r1 = op.RSRS("low", "high", 20, z_score=True)
    r2 = op.RSRS("low", "high", 20, z_score=False)
    rsi = op.RSI("low", 14)
    assert list(op.data.columns) == before          # 不再往 data 里塞临时列
    assert np.isfinite(r1).sum() > 0 and np.isfinite(r2).sum() > 0
    assert np.nanmin(rsi) >= 0 and np.nanmax(rsi) <= 100


def test_ts_rank_matches_pandas():
    op = FactorOperator(make_panel(seed=7))
    N = 10
    got = op.TS_RANK("x", N)
    # 窗口满 N 行 (允许其中有 NaN), 当前值在非 NaN 值中的 max-rank 百分位
    ref = op.data.groupby("asset")["x"].transform(
        lambda s: s.rolling(N, min_periods=1).apply(
            lambda w: (w[~np.isnan(w)] <= w[-1]).mean() * 100 if not np.isnan(w[-1]) else np.nan,
            raw=True))
    full = op.data.groupby("asset").cumcount().to_numpy() >= N - 1
    ref = np.where(full, ref, np.nan)
    np.testing.assert_allclose(got, ref, equal_nan=True)


def _panel_for_rolling(seed=8):
    df = make_panel(seed=seed, nan_frac=0.05)
    # 插入常数段 (检验 var=0 / skew=0 / kurt=-3 / corr=NaN 的边界)
    df = df.sort_values(["asset", "date"]).reset_index(drop=True)
    first = df.index[df["asset"] == "A1"][5:20]
    df.loc[first, "c2"] = 0.1
    return df


def _pd_roll(op, col, N, func, **kw):
    return op.data.groupby("asset")[col].transform(
        lambda s: getattr(s.rolling(N), func)(**kw)).to_numpy()


def test_rolling_stats_match_pandas():
    op = FactorOperator(_panel_for_rolling())
    for N in (1, 2, 4, 15):
        for name, func in [("AVG", "mean"), ("SUM", "sum"), ("STD", "std"), ("VAR", "var"),
                           ("SKEW", "skew"), ("KURT", "kurt"), ("TS_MIN", "min"),
                           ("TS_MAX", "max")]:
            for col in ("x", "c2", "low"):
                got = getattr(op, name)(col, N)
                ref = _pd_roll(op, col, N, func)
                assert np.array_equal(np.isnan(got), np.isnan(ref)), f"{name}({col},{N}) NaN 位置不一致"
                np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-8, equal_nan=True,
                                           err_msg=f"{name}({col},{N})")
    got = op.QUANTILE("x", 10, 0.3)
    np.testing.assert_allclose(got, _pd_roll(op, "x", 10, "quantile", q=0.3), equal_nan=True)


def test_ts_corr_match_pandas():
    op = FactorOperator(_panel_for_rolling(seed=9))
    for X, y in [("x", "y"), ("x", "c2"), ("low", "high")]:
        got = op.TS_CORR(X, y, 10)
        ref = np.concatenate([g[X].rolling(10).corr(g[y]).to_numpy()
                              for _, g in op.data.groupby("asset")])
        # pandas 对常数窗口给 NaN 或 ±inf, 这里统一为 NaN
        ref = np.where(np.isfinite(ref), ref, np.nan)
        np.testing.assert_allclose(got, ref, rtol=1e-7, atol=1e-9, equal_nan=True, err_msg=f"{X},{y}")


def test_area_diff_matches_formula():
    op = FactorOperator(_panel_for_rolling(seed=10))
    N = 12
    got = op.AreaDiff("low", "high", N)
    ref = np.full(len(op.data), np.nan)
    for _, g in op.data.groupby("asset"):
        x, y = g["low"].to_numpy(), g["high"].to_numpy()
        for t in range(N - 1, len(g)):
            wx, wy = x[t - N + 1: t + 1], y[t - N + 1: t + 1]
            rng = wx.max() - wx.min()
            if np.isnan(wx).any() or np.isnan(wy).any() or rng == 0:
                continue
            # 原版口径: 按 x 的 min/极差放缩两条线后做梯形积分
            ref[g.index[t]] = np.trapezoid((wx - wx.min()) / rng - (wy - wx.min()) / rng)
    np.testing.assert_allclose(got, ref, rtol=1e-9, equal_nan=True)


def test_derived_ops_and_no_mutation():
    op = FactorOperator(_panel_for_rolling(seed=11))
    before = list(op.data.columns)
    z = op.Z_SCORE("x", 10)
    ref = (op.data["x"] - _pd_roll(op, "x", 10, "mean")) / _pd_roll(op, "x", 10, "std")
    np.testing.assert_allclose(z, ref, rtol=1e-7, equal_nan=True)
    op.ATR("low", "high", "low", 5)
    op.MARank("low", 5, (2, 3, 5))
    op.WAVG("x", "c2", ["asset"])
    assert list(op.data.columns) == before


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
