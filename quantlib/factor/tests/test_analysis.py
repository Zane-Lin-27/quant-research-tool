"""FactorAnalyzer 的工具函数: 重叠持有期 (tranche_nav / newey_west_t / holding_step) 与截面分组 (quantile_labels)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from quantlib.factor.analysis import (  # noqa: E402
    holding_step, newey_west_t, quantile_labels, tranche_nav, tranche_returns,
)


def test_tranche_nav_step1_is_cumprod():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 50))
    np.testing.assert_allclose(tranche_nav(r, 1).values, (1 + r).cumprod().values)


def test_tranche_nav_step_n():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.05, 40))
    r.iloc[-3:] = np.nan                      # 末尾未兑现
    nav = tranche_nav(r, 3)
    assert len(nav) == 37
    s = r.iloc[:37].values
    # 第 k 份只吃 k, k+3, ... 的收益, 净值取平均
    ref = np.mean([np.cumprod(np.where(np.arange(37) % 3 == k, 1 + s, 1.0)) for k in range(3)], axis=0)
    np.testing.assert_allclose(nav.values, ref)
    # 常数收益: 每份每 3 天复利一次, 不能是每天复利
    flat = tranche_nav(pd.Series([0.03] * 30), 3)
    np.testing.assert_allclose(flat.iloc[-1], 1.03 ** 10)


def test_tranche_returns():
    r = pd.Series([np.nan, 0.1, 0.2, np.nan, 0.4, 0.5, np.nan])
    got = tranche_returns(r, 2)
    np.testing.assert_allclose(got[0], [0.1, 0.0, 0.5])
    np.testing.assert_allclose(got[1], [0.2, 0.4])


def test_newey_west_t_matches_statsmodels():
    x = np.random.default_rng(2).normal(0.1, 1, 300)
    x = np.convolve(x, np.ones(5) / 5, mode="valid")        # 造自相关
    ref = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
    np.testing.assert_allclose(newey_west_t(x, 4), ref.tvalues[0], rtol=1e-10)
    plain = sm.OLS(x, np.ones(len(x))).fit()
    np.testing.assert_allclose(newey_west_t(x, 0), plain.tvalues[0], rtol=1e-10)


def test_holding_step():
    assert holding_step(1.0) == 1
    assert holding_step(20.0) == 20
    assert holding_step(1.5) == 2      # open→vwap
    assert holding_step(2.0) == 2      # open→close 1 日


def test_quantile_labels_continuous_matches_qcut():
    x = pd.Series(np.random.default_rng(3).normal(size=1003))
    x.iloc[::50] = np.nan
    got = quantile_labels(x, 10)
    ref = pd.qcut(x, 10, labels=False) + 1
    assert got.isna().equals(x.isna())
    assert (got != ref)[x.notna()].sum() <= 10          # 只在边界上差
    assert got.value_counts().max() - got.value_counts().min() <= 1


def test_quantile_labels_ties_share_one_label():
    # 时序分位因子: 25% 的票取到最大值 1.0 (平均秩 875.5 / 1000 → 第 9 档, 当天 Q10 为空)
    # qcut(duplicates="drop") 则把边界合并、重新编号, 当天最高组被标成 Q8
    x = pd.Series(np.r_[np.linspace(0.01, 0.95, 750), np.ones(250)])
    got = quantile_labels(x, 10)
    assert got[x == 1.0].nunique() == 1 and got[x == 1.0].iloc[0] == 9
    assert sorted(got.unique()) == list(range(1, 10))
    assert (pd.qcut(x, 10, labels=False, duplicates="drop") + 1).max() == 8
    assert quantile_labels(pd.Series([np.nan, np.nan]), 10).isna().all()


def _toy_analyzer(seed=4, n_dates=30, n_assets=60, quantiles=5, factor_nan=True):
    """不取数的小面板: 收益列直接当 label 传进去 (名字解析不了, 暴露天数取周期本身)."""
    from quantlib.factor.analysis import FactorAnalyzer
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2024-01-01", periods=n_dates), [f"A{i:03d}" for i in range(n_assets)]],
                                     names=["date", "asset"])
    df = pd.DataFrame({"f": rng.normal(size=len(idx)), "R1": rng.normal(size=len(idx)),
                       "R5": rng.normal(size=len(idx))}, index=idx).reset_index()
    df["f"] = df["f"].round(1)                                  # 造并列
    if factor_nan:
        df.loc[rng.random(len(df)) < 0.1, "f"] = np.nan
    df.loc[rng.random(len(df)) < 0.1, "R5"] = np.nan
    df.loc[df["date"] == df["date"].iloc[0], "f"] = 1.0         # 首日因子全相同 → IC 为 NaN
    return FactorAnalyzer(df, "f", periods=(1, 5), quantiles=quantiles, labels={1: "R1", 5: "R5"}, auto_fetch=False)


def test_compute_ic_matches_scipy_loop():
    from scipy import stats
    fa = _toy_analyzer()
    fr = fa.get_factor_forward_returns().reset_index()
    for method in ("spearman", "pearson"):
        got = fa.compute_ic(method)
        for c in ("1D", "5D"):
            ref = {}
            for dt, g in fr.groupby("date"):
                ok = g["factor"].notna() & g[c].notna()
                x, y = g.loc[ok, "factor"], g.loc[ok, c]
                if x.nunique() < 2:
                    ref[dt] = np.nan
                else:
                    ref[dt] = (stats.spearmanr if method == "spearman" else stats.pearsonr)(x, y)[0]
            np.testing.assert_allclose(got[c].values, pd.Series(ref).values, rtol=1e-10)
        assert np.isnan(got.iloc[0]).all()
    assert fa.compute_ic() is not fa.compute_ic()               # 缓存返回副本, 调用方改了不污染


def test_quantile_turnover_matches_set_loop():
    fa = _toy_analyzer()
    fr = fa.get_factor_forward_returns()
    dates = fr.index.get_level_values("date").unique().sort_values()
    got = fa.quantile_turnover()
    for q in (1, 3, 5):
        ref = []
        for a, b in zip(dates[:-1], dates[1:]):
            pa = set(fr.xs(a, level="date").query("factor_quantile == @q").index)
            pb = set(fr.xs(b, level="date").query("factor_quantile == @q").index)
            ref.append(1 - len(pa & pb) / len(pa | pb) if pa | pb else np.nan)
        np.testing.assert_allclose(got[f"Q{q}"].values, ref)
    np.testing.assert_allclose(fa.quantile_turnover(3)["Q3"].values, got["Q3"].values)


def test_quantize_matches_per_date_labels():
    fa = _toy_analyzer(quantiles=10)
    fr = fa.get_factor_forward_returns()
    ref = fr.groupby(level="date", group_keys=False)["factor"].apply(lambda x: quantile_labels(x, 10))
    pd.testing.assert_series_equal(fr["factor_quantile"], ref, check_names=False)


def test_demean_excludes_rows_without_factor():
    fa = _toy_analyzer(quantiles=10)
    fr = fa.get_factor_forward_returns()
    got = fa.demean_forward_returns()
    ok = fr["factor"].notna()
    ref = fr["1D"] - fr["1D"].where(ok).groupby(level="date").transform("mean")
    np.testing.assert_allclose(got["1D"].values, ref.values)
    # 有因子值的样本去均值后每天均值为 0 (基准不含因子 NaN 的行)
    m = got.loc[ok, "1D"].groupby(level="date").mean()
    np.testing.assert_allclose(m.values, 0, atol=1e-12)


def _decay_loop(fa, max_lag, method):
    """原实现: 每个滞后、每一天在两者交集上单独算相关 (有效样本 < 5 或因子无波动的天跳过)."""
    from scipy import stats
    wide = fa.dataset.to_pivot()[["factor", "1D"]].unstack("asset")
    F, R = wide["factor"].to_numpy(float), wide["1D"].to_numpy(float)
    out = {}
    for lag in range(max_lag + 1):
        vals = []
        for x, y in zip(F[: len(F) - lag] if lag else F, R[lag:]):
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 5 and np.unique(x[ok]).size > 1:
                vals.append((stats.spearmanr if method == "spearman" else stats.pearsonr)(x[ok], y[ok])[0])
        out[lag] = np.mean(vals)
    return pd.Series(out)


def test_ic_decay_matches_per_date_loop():
    fa = _toy_analyzer()                                        # 因子有缺失
    np.testing.assert_allclose(fa.ic_decay(5, "pearson"), _decay_loop(fa, 5, "pearson"), rtol=1e-10)
    full = _toy_analyzer(factor_nan=False)                      # 无缺失时只排一次秩 = 精确 Spearman
    np.testing.assert_allclose(full.ic_decay(5), _decay_loop(full, 5, "spearman"), rtol=1e-10)
    # 有缺失时 Spearman 的秩不是在交集上排的, 只做近似比对
    np.testing.assert_allclose(fa.ic_decay(5), _decay_loop(fa, 5, "spearman"), atol=0.01)
    assert fa.ic_decay(5) is not fa.ic_decay(5)                 # 缓存返回副本
