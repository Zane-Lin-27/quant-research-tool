"""绩效分析: 基准按日期对齐 / 序列级汇总 / bootstrap 边界.

跑法: python -m pytest quantlib/backtest/tests/test_analytics.py -q
      (没装 pytest 也可以直接 python quantlib/backtest/tests/test_analytics.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from quantlib.backtest.analytics import (  # noqa: E402
    ANNUAL_TRADING_DAYS, PerformanceAnalytics, annualized_return, annualized_volatility, information_ratio,
    max_drawdown, performance_stats, sharpe_ratio, sortino_ratio, yearly_returns,
)


def _series(n=500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    return (pd.Series(rng.normal(0.0006, 0.012, n), index=idx),
            pd.Series(rng.normal(0.0002, 0.010, n), index=idx))


def test_summary_aligns_benchmark_by_date():
    r, b = _series()
    # 基准晚 50 天开始: 超额只能在共同的日子上算, 结果应与把组合也截到同一段完全相同
    late = PerformanceAnalytics(r.to_frame("ret"), b.iloc[50:].to_frame("ret")).summary(display=False)
    common = PerformanceAnalytics(r.iloc[50:].to_frame("ret"), b.iloc[50:].to_frame("ret")).summary(display=False)
    for k in ("超额年化收益率", "信息比率", "超额最大回撤"):
        assert late.loc[k, "值"] == common.loc[k, "值"], k
    # 两边日期完全一致时与逐日相减一致
    full = PerformanceAnalytics(r.to_frame("ret"), b.to_frame("ret")).summary(display=False)
    assert full.loc["超额年化收益率", "值"] == f"{annualized_return((r - b).to_numpy()) * 100:.2f}%"


def test_performance_stats_matches_building_blocks():
    r, b = _series(seed=1)
    s = performance_stats(r, b)
    np.testing.assert_allclose(s["年化收益"], annualized_return(r.to_numpy()))
    np.testing.assert_allclose(s["年化波动"], annualized_volatility(r.to_numpy()))
    np.testing.assert_allclose(s["最大回撤"], max_drawdown(r.to_numpy())[0])
    ex = (r - b).to_numpy()
    np.testing.assert_allclose(s["超额年化"], annualized_return(ex))
    np.testing.assert_allclose(s["跟踪误差"], annualized_volatility(ex))
    np.testing.assert_allclose(s["信息比率"], ex.mean() / ex.std(ddof=1) * np.sqrt(ANNUAL_TRADING_DAYS))
    np.testing.assert_allclose(s["夏普"], r.mean() / r.std() * np.sqrt(ANNUAL_TRADING_DAYS))
    monthly = (r - b).groupby((r - b).index.to_period("M")).apply(lambda x: (1 + x).prod() - 1)
    np.testing.assert_allclose(s["超额月胜率"], (monthly > 0).mean())
    assert set(performance_stats(r)) == {"年化收益", "年化波动", "夏普", "最大回撤"}
    # 基准缺的日子按 0 计
    np.testing.assert_allclose(performance_stats(r, b.iloc[10:])["超额年化"],
                               annualized_return((r - b.iloc[10:].reindex(r.index).fillna(0)).to_numpy()))


def test_ratio_conventions():
    """夏普 / 信息比率 / 索提诺: 算术均值口径, 年化天数取自常量 (见 analytics 模块头)."""
    r, b = _series(seed=5)
    x, y, n = r.to_numpy(), b.to_numpy(), ANNUAL_TRADING_DAYS
    assert n == 243
    np.testing.assert_allclose(sharpe_ratio(x), x.mean() / x.std(ddof=1) * np.sqrt(n))
    np.testing.assert_allclose(sharpe_ratio(x, rf=0.02), (x.mean() - 0.02 / n) / x.std(ddof=1) * np.sqrt(n))
    np.testing.assert_allclose(sharpe_ratio(x, periods=n / 5), x.mean() / x.std(ddof=1) * np.sqrt(n / 5))
    np.testing.assert_allclose(information_ratio(x, y), sharpe_ratio(x - y))
    dd = np.sqrt(np.mean(np.minimum(x, 0.0) ** 2))
    np.testing.assert_allclose(sortino_ratio(x), x.mean() / dd * np.sqrt(n))
    assert sortino_ratio(np.array([0.01, 0.02])) == np.inf and sortino_ratio(np.array([0.0, 0.0])) == 0.0
    assert sharpe_ratio(np.full(10, 0.01)) == 0.0 and sharpe_ratio(np.array([0.01])) == 0.0
    # 几何年化 ≈ 算术年化 − σ²/2: 旧口径 (几何 / 波动) 在高波动序列上明显偏低
    hi = np.random.default_rng(0).normal(0.001, 0.04, 2000)
    assert sharpe_ratio(hi) > annualized_return(hi) / (hi.std(ddof=1) * np.sqrt(n))


def test_yearly_returns_compounds_within_year():
    r, b = _series(seed=2)
    y = yearly_returns(r, {"bm": b})
    for year in y.index:
        m = r.index.year == year
        np.testing.assert_allclose(y.loc[year, "组合"], (1 + r[m]).prod() - 1)
        np.testing.assert_allclose(y.loc[year, "bm"], (1 + b[m]).prod() - 1)
        np.testing.assert_allclose(y.loc[year, "超额 vs bm"], (1 + (r - b)[m]).prod() - 1)
    assert list(yearly_returns(r).columns) == ["组合"]


def test_bootstrap_handles_short_series_and_rolling_runs():
    r, _ = _series(n=15, seed=3)
    out = PerformanceAnalytics(r.to_frame("ret")).bootstrap_test(n_samples=50, block_size=20)
    assert all(np.isfinite(v).all() for v in out.values())            # 样本比 block 短也能跑
    long_r, _ = _series(seed=4)
    roll = PerformanceAnalytics(long_r.to_frame("ret")).rolling_metrics(60)
    last = long_r.iloc[-60:].to_numpy()
    np.testing.assert_allclose(roll.iloc[-1, 0], annualized_return(last))
    np.testing.assert_allclose(roll.iloc[-1, 3], max_drawdown(last)[0])
    assert roll.iloc[:59].isna().all().all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
