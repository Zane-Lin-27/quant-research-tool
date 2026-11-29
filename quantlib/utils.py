"""
零散的小工具: 交易所日历 (联网) / 月份与季度的日期换算 / 双轴折线图
==================================================================

    exchange_trading_days(start, end)   交易所交易日 (akshare, 联网; 抓数时用, 含还没有行情的日子)
    get_next_month("202412")            → "202501"
    get_quarter_last_days(2024, 1)      → "20240331"
    twin_plot(x, y1, y2)                两条量纲不同的序列共用 x 轴

本地已落库区间的交易日历用 quantlib.data.trading_calendar (读 dataset/raw/equity/bar 的分片文件名,
不联网, 返回 DatetimeIndex) —— 研究 / 回测 / 因子计算都用那个; 这里的 exchange_trading_days 只给
"今天该抓哪些日子" 这类需要知道未来或尚未入库日期的场景。

2026-11-14 清理: 删掉了全项目 (含 notebook) 没有任何调用的旧函数 —— mark_entry_days /
compute_trade_date_diff / trans_date / reverse_trans_date / offset_tradedate / get_months_between /
get_monthly_asset_performance / get_year_cum_asset_performance / TS_CV / set_seed。
"""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from quantlib.data.paths import day_key

__all__ = ["exchange_trading_days", "trading_calendar", "get_next_month", "get_quarter_last_days", "twin_plot"]


def exchange_trading_days(start, end) -> np.ndarray:
    """[start, end] 内的交易所交易日, 升序的 yyyymmdd 字符串数组 (新浪历史日历, 经 akshare 联网取).

    start / end: yyyymmdd 或 yyyy-mm-dd。日历覆盖到当年年底, 所以能问到还没有行情的日子。
    """
    import akshare as ak          # 只有这里用到, 不在模块顶层 import (省 ~0.3s, 也不让因子计算依赖 akshare)

    start, end = day_key(str(start)), day_key(str(end))
    days = ak.tool_trade_date_hist_sina()["trade_date"].map(lambda d: str(d).replace("-", ""))
    return np.sort(days[days.between(start, end)].to_numpy())


# 旧名。与 quantlib.data.trading_calendar (本地、不联网) 同名不同物, 新代码请用上面的名字
trading_calendar = exchange_trading_days


def get_next_month(yyyymm) -> str:
    """"202412" → "202501" (输入可以是 int)."""
    first = datetime.strptime(str(yyyymm).zfill(6), "%Y%m").date()
    return (first + relativedelta(months=1)).strftime("%Y%m")


def get_quarter_last_days(year: int, quarter) -> str:
    """某年某季度最后一个自然日 yyyymmdd; quarter 认 1~4 / "1"~"4" / "q1"~"q4" / "Q1"~"Q4"."""
    q = str(quarter).lower().lstrip("q")
    if q not in ("1", "2", "3", "4"):
        raise ValueError(f"quarter 只能是 1~4 (或 q1~q4), 收到 {quarter!r}")
    q = int(q)
    next_quarter_first = date(year + 1, 1, 1) if q == 4 else date(year, 3 * q + 1, 1)
    return (next_quarter_first - timedelta(days=1)).strftime("%Y%m%d")


def twin_plot(x, y1, y2, y1_label=None, y2_label=None, x_label=None, figsize=(12, 5), path=None):
    """两条量纲不同的序列共用 x 轴、左右各一根 y 轴 (风格见 quantlib.plotting)."""
    import matplotlib.pyplot as plt
    from quantlib.plotting import INK_MUTED, SERIES_COLORS, show, style_ax, style_legend

    def _name(v, default):
        return v.name if isinstance(v, pd.Series) and v.name is not None else default

    x_label = x_label or _name(x, "Time")
    y1_label = y1_label or _name(y1, "Y1")
    y2_label = y2_label or _name(y2, "Y2")
    c1, c2 = SERIES_COLORS[:2]

    fig, ax1 = plt.subplots(figsize=figsize, layout="constrained")
    l1 = ax1.plot(x, y1, color=c1, linewidth=1.4, label=y1_label)
    style_ax(ax1, ylabel=y1_label)
    ax1.set_xlabel(x_label, fontsize=9, color=INK_MUTED)

    ax2 = ax1.twinx()
    l2 = ax2.plot(x, y2, color=c2, linewidth=1.4, linestyle="--", label=y2_label)
    style_ax(ax2, ylabel=y2_label, grid=None)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(ax1.spines["left"].get_edgecolor())

    style_legend(ax1, ncol=2, handles=l1 + l2)
    show(fig, path)
