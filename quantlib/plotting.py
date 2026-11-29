"""
统一画图风格 (quantlib 里所有 matplotlib 图共用)

- 字体: 拉丁字母 / 数字用 Avenir 等 UI 字体, 中文逐字回退到 CJK 字体; import 本模块即生效。
  图上文字优先用英文, 中文只在因子名等无法避免的地方出现。
- 配色: 正 / 负用红 / 蓝 (A 股红涨, 不用红绿以照顾色弱); 有序分组 (Q1 → Qn) 用蓝 → 灰 → 红;
  多条并列序列 (周期 / 策略) 按 SERIES_COLORS 的固定顺序取色, 不随数据重排。
- 轴: 去掉上 / 右边框, 浅灰横向网格; 标题左对齐, 统计量等补充信息灰字右对齐 (style_ax 的 note)。
- 显示: show() 在 notebook 里按高分屏 (retina) 出图, 不返回 fig, 避免 notebook 里画两遍。

    from quantlib.plotting import get_ax, style_ax, show
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    ax.plot(nav.index, nav.values, color=INK)
    style_ax(ax, "Strategy NAV", note="ann. 12.3% · Sharpe 1.10")
    show(fig, path="nav.png")
"""

import io
import warnings
from typing import List

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

# 必须直接写进 font.family (列表) 才会逐字回退, 写在 font.sans-serif 里只用第一个找到的字体;
# 不用 Avenir Next: matplotlib 只读 .ttc 的第一个字面, 那是 Bold。
# 只放本机装了的, 否则每个缺失字体都打一条 findfont 日志。
_FONT_PREFS = ["Avenir", "Helvetica Neue", "Segoe UI", "Hiragino Sans GB", "PingFang SC",
               "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "Arial Unicode MS", "SimHei"]
_installed_fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in _FONT_PREFS if f in _installed_fonts] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

INK, INK_MUTED, AXIS, GRID, HEADER_BG = "#0b0b0b", "#52514e", "#b5b4ae", "#e8e7e3", "#f5f4f1"
POS, NEG = "#e34948", "#2a78d6"
HIST, NEUTRAL = "#8a9bb0", "#a8a7a1"
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
QUANTILE_CMAP = LinearSegmentedColormap.from_list(
    "quantile", ["#184f95", "#6da7ec", "#a8a7a1", "#ec8a89", "#b3302f"])
# 热力图 (月度收益 / 相关性): 负蓝 → 0 近白 → 正红, 配 TwoSlopeNorm / vmin=-vmax 让 0 落在中间
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "diverging", ["#184f95", "#6da7ec", "#f5f4f1", "#ec8a89", "#b3302f"])

FREQ_NAMES = {"W": "Weekly", "M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}


def quantile_colors(n: int) -> list:
    return [QUANTILE_CMAP(x) for x in np.linspace(0, 1, n)]


def series_styles(n: int) -> List[dict]:
    """n 条并列序列的 color / linestyle; 超过 8 条从头复用颜色并改虚线, 不临时生成新色."""
    if n > len(SERIES_COLORS):
        warnings.warn(f"{n} 条序列超过 {len(SERIES_COLORS)} 种颜色, 之后的用虚线区分; 太多建议分面")
    k = len(SERIES_COLORS)
    return [{"color": SERIES_COLORS[i % k], "linestyle": "-" if i < k else "--"} for i in range(n)]


def get_ax(ax, figsize):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    return ax


def style_ax(ax, title: str = None, ylabel: str = None, note: str = None, grid: str = "y"):
    """统一轴样式: 去掉上 / 右边框, 浅色网格 (grid=None 不画); 标题左对齐, note 灰字右对齐."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=3)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=8)
    if note:
        ax.set_title(note, loc="right", fontsize=9, color=INK_MUTED, pad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=INK_MUTED)
    return ax


def style_heatmap(ax, title: str = None, note: str = None):
    """热力图: 不要边框和网格, 刻度只留文字."""
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=0)
    if title:
        ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=8)
    if note:
        ax.set_title(note, loc="right", fontsize=9, color=INK_MUTED, pad=8)
    return ax


def heatmap_gaps(ax, nrows: int, ncols: int, width: float = 2.0):
    """热力图格子之间留白线 (imshow 本身没有格子间隔)."""
    ax.set_xticks(np.arange(-0.5, ncols), minor=True)
    ax.set_yticks(np.arange(-0.5, nrows), minor=True)
    ax.grid(which="minor", color="white", linewidth=width)
    ax.tick_params(which="minor", length=0)


def style_legend(ax, loc: str = "upper left", ncol: int = 1, **kw):
    return ax.legend(loc=loc, ncol=ncol, frameon=False, fontsize=9, handlelength=1.5, **kw)


def pct_axis(ax, decimals: int = 0, axis: str = "y"):
    """小数 (0.12) 显示成百分比 (12%)."""
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0, decimals=decimals))


def zero_line(ax, y: float = 0):
    ax.axhline(y, color=AXIS, linewidth=0.9, zorder=1)


def end_label(ax, s: pd.Series, text: str, color=INK_MUTED):
    """在曲线末端标注文字 (只给少数几条线标, 其余靠图例)."""
    s = s.dropna()
    if len(s):
        ax.annotate(text, (s.index[-1], s.iloc[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=color)
        ax.margins(x=0.05)


def show(fig, path: str = None, dpi: int = 200):
    """另存 (可选) 并显示后关掉 fig.

    notebook (inline 后端) 默认按 figure.dpi 出图, 长图被缩到单元格宽度后在高分屏上发虚;
    这里自己按 dpi 出 PNG 并标成 retina (显示尺寸减半), 不改 notebook 的全局设置。
    """
    if path:
        fig.savefig(path, dpi=dpi, facecolor="white")
    if "inline" in matplotlib.get_backend():
        from IPython.display import Image, display
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
        display(Image(buf.getvalue(), retina=True))
    elif matplotlib.get_backend().lower() != "agg":      # Agg 没有窗口可弹 (脚本里只存图), 调 show 只会招来一条警告
        plt.show()
    plt.close(fig)
