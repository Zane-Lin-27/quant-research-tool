"""
高性能收益率驱动的多资产组合回测框架 - 可视化模块

提供完整的回测结果可视化 (风格见 quantlib.plotting, 图上文字用英文):
- 净值曲线 & 回撤曲线
- 滚动夏普
- 日收益率分布
- 月度收益热力图
- 持仓数量 / 换手率时序

所有函数直接显示 (notebook 里按高分屏出图), 不返回 fig; path= 另存图片。
"""

from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from quantlib.backtest.analytics import (
    ANNUAL_TRADING_DAYS, annualized_return, annualized_volatility, max_drawdown, sharpe_ratio,
)
from quantlib.plotting import (
    DIVERGING_CMAP, HIST, INK, INK_MUTED, NEG, NEUTRAL, SERIES_COLORS,
    end_label, heatmap_gaps, pct_axis, show, style_ax, style_heatmap, style_legend, zero_line,
)



def rolling_sharpe(rets: pd.Series, window: int, periods: int = ANNUAL_TRADING_DAYS) -> pd.Series:
    """滚动年化夏普 (rf=0); 窗口内无波动时为 0."""
    mu, sd = rets.rolling(window).mean(), rets.rolling(window).std()
    return (mu / sd.where(sd > 0) * np.sqrt(periods)).where(sd.isna() | (sd > 0), 0.0)


def _perf_note(r: np.ndarray, periods: int = ANNUAL_TRADING_DAYS) -> str:
    mdd = max_drawdown(r)[0]
    return (f"ann. {annualized_return(r, periods):.1%} · vol {annualized_volatility(r, periods):.1%} · "
            f"Sharpe {sharpe_ratio(r, periods=periods):.2f} · max DD {mdd:.1%}")


def plot_portfolio_performance(
    portfolio_returns: pd.DataFrame,
    benchmark_returns: Optional[pd.DataFrame] = None,
    figsize: tuple = (12, 12),
    path: str = None,
):
    """
    综合绩效面板: 累计收益 (含基准) / 回撤 / 滚动夏普 / 日收益分布

    Args:
        portfolio_returns: DataFrame, index=date, columns 包含 ret
        benchmark_returns: 基准收益率, columns 包含 ret
        path: 另存图片
    """
    rets = portfolio_returns["ret"]
    dates = pd.to_datetime(rets.index)
    r = rets.to_numpy(dtype=float)
    nav = pd.Series(np.cumprod(1 + r), index=dates)

    fig = plt.figure(figsize=figsize, layout="constrained")
    gs = fig.add_gridspec(4, 1, height_ratios=[3, 1.1, 2, 2.2])
    ax_nav = fig.add_subplot(gs[0])
    ax_dd = fig.add_subplot(gs[1], sharex=ax_nav)
    ax_sr = fig.add_subplot(gs[2], sharex=ax_nav)
    ax_hist = fig.add_subplot(gs[3])

    # 1. 累计收益
    ax_nav.plot(dates, nav.values - 1, color=INK, linewidth=1.5, label="Portfolio")
    end_label(ax_nav, nav - 1, f"{nav.iloc[-1] - 1:+.0%}")
    if benchmark_returns is not None and "ret" in benchmark_returns.columns:
        bm = pd.Series(np.cumprod(1 + benchmark_returns["ret"].to_numpy(dtype=float)),
                       index=pd.to_datetime(benchmark_returns.index))
        ax_nav.plot(bm.index, bm.values - 1, color=NEUTRAL, linewidth=1.2, label="Benchmark")
        end_label(ax_nav, bm - 1, f"{bm.iloc[-1] - 1:+.0%}")
        style_legend(ax_nav, ncol=2)
    zero_line(ax_nav)
    pct_axis(ax_nav)
    ax_nav.tick_params(labelbottom=False)
    style_ax(ax_nav, "Cumulative return", note=_perf_note(r))

    # 2. 回撤
    dd = nav / nav.cummax() - 1
    ax_dd.fill_between(dates, dd.values, 0, color=NEG, alpha=0.3, linewidth=0)
    ax_dd.plot(dates, dd.values, color=NEG, linewidth=0.8)
    pct_axis(ax_dd)
    ax_dd.tick_params(labelbottom=False)
    style_ax(ax_dd, ylabel="drawdown")

    # 3. 滚动夏普
    for window, color in zip((60, 120), SERIES_COLORS):
        if len(r) >= window:
            ax_sr.plot(dates, rolling_sharpe(rets, window).values, color=color, linewidth=1.2,
                       label=f"{window}-day")
    zero_line(ax_sr)
    style_legend(ax_sr, ncol=2)
    style_ax(ax_sr, "Rolling Sharpe ratio", "Sharpe")

    # 4. 日收益分布
    ax_hist.hist(r, bins=100, color=HIST, edgecolor="white", linewidth=0.3)
    ax_hist.axvline(0, color=INK_MUTED, linewidth=0.9)
    ax_hist.axvline(np.mean(r), color=INK, linestyle="--", linewidth=1)
    pct_axis(ax_hist, decimals=1, axis="x")
    style_ax(ax_hist, "Daily return distribution", "days",
             note=f"mean {np.mean(r):.3%} · std {np.std(r, ddof=1):.2%} · "
                  f"skew {pd.Series(r).skew():.2f} · kurt {pd.Series(r).kurt():.1f}")

    show(fig, path)


def _month_label(col) -> str:
    """月度表的列 ("1月" / 1 / "Jan") → 英文月份缩写."""
    digits = "".join(ch for ch in str(col) if ch.isdigit())
    return pd.Timestamp(2000, int(digits), 1).strftime("%b") if digits else str(col)


def plot_monthly_heatmap(monthly_table: pd.DataFrame,
                         title: str = "Monthly returns",
                         figsize: tuple = None,
                         path: str = None):
    """月度收益热力图 (行=年, 列=月); 全年收益标在右侧. 红正蓝负, 0 居中."""
    year_col = "全年" if "全年" in monthly_table.columns else None
    data = monthly_table.drop(columns=[year_col]) if year_col else monthly_table
    vals = data.to_numpy(dtype=float)
    vmax = np.nanmax(np.abs(vals)) if np.isfinite(vals).any() else 1.0

    if figsize is None:
        figsize = (12, 0.42 * len(data) + 1.4)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.imshow(vals, cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.1%}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 * vmax else INK)
    if year_col:
        for i, v in enumerate(monthly_table[year_col].to_numpy(dtype=float)):
            ax.text(vals.shape[1] - 0.3, i, f"{v:+.1%}", ha="left", va="center", fontsize=8.5,
                    color=INK, fontweight="bold")
        ax.text(vals.shape[1] - 0.3, -0.75, "Year", ha="left", va="center", fontsize=9, color=INK_MUTED)
        ax.set_xlim(-0.5, vals.shape[1] + 0.6)

    ax.set_xticks(range(vals.shape[1]))
    ax.set_xticklabels([_month_label(c) for c in data.columns])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(data.index)
    heatmap_gaps(ax, *vals.shape)
    style_heatmap(ax)
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=24)
    show(fig, path)


def plot_holding_stats(holding_counts: pd.Series,
                       title: str = "Holdings per day",
                       figsize: tuple = (12, 3.5),
                       path: str = None):
    """持仓数量时序图"""
    x = pd.to_datetime(holding_counts.index)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.plot(x, holding_counts.values, color=SERIES_COLORS[0], linewidth=0.9)
    ax.set_ylim(bottom=0)
    style_ax(ax, title, "holdings", note=f"mean {holding_counts.mean():.0f} · "
                                         f"min {holding_counts.min():.0f} · max {holding_counts.max():.0f}")
    show(fig, path)


def plot_turnover(turnover: pd.Series,
                  title: str = "Portfolio turnover",
                  figsize: tuple = (12, 3.5),
                  path: str = None):
    """换手率时序图: 每日 (浅灰) + 20 日均值"""
    x = pd.to_datetime(turnover.index)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.plot(x, turnover.values, color=NEUTRAL, linewidth=0.6, alpha=0.7, label="daily")
    if len(turnover) >= 20:
        ax.plot(x, turnover.rolling(20).mean().values, color=SERIES_COLORS[1], linewidth=1.5,
                label="20-day mean")
        style_legend(ax, ncol=2)
    pct_axis(ax)
    style_ax(ax, title, "turnover", note=f"daily avg {turnover.mean():.1%}")
    show(fig, path)
