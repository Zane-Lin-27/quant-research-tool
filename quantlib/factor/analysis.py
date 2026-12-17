"""
因子分析框架 (Factor Analysis Framework)

提供完整的单因子分析流程:
- 可选成交口径的前瞻收益率计算 (含 A 股 T+1 约束)
- IC/Rank IC 分析
- 分层回测 (分组累计收益、多空组合)
- 因子换手率分析
- 因子衰减分析
- 综合可视化面板

因子预处理 (去极值 / 标准化 / 中性化) 在 quantlib.factor.preprocess, 本模块只做评估。

成交口径 (execution)
--------------------
因子是 T 日**收盘后**才算得出来的, 所以 close(T) 这个买入价拿不到。用
close(T+p)/close(T) 当前瞻收益会把 T→T+1 的隔夜跳空算成策略收益, 实测
(2016-01 ~ 2026-07, 全 A 剔除 delete_flag) |IC| 高估: vol_5 +88% /
intraday_skew_close +81% / intraday_corr_close_vol +80% / RV +62% /
日频动量类 +20%~30%。因此本模块默认用可成交的 open2open, 而不是 close2close。

A 股 T+1: 买入当日不能卖出, 卖出 bar 必须比买入 bar 晚至少 t_plus 根。这条硬
约束决定了"1 日收益"在不同价格对下根本不是同一个东西:

    entry_bar = T + entry_lag
    exit_bar  = max(entry_bar + N - d,  entry_bar + t_plus)
    d = 1 if 卖出价在日内晚于买入价 else 0        # open < vwap < close
    R_t = exit_price(exit_bar) / entry_price(entry_bar) - 1

d 让 open→close 的 N 日收益落在 close(T+N); t_plus 把同日回转顶到下一根 bar。
实现 (含 ExecutionSpec 本身) 在 quantlib.data.labels, 本模块只是 re-export + 薄封装;
ExecutionSpec.label(N) 把周期换成 LabelSpec (canonical 名如 fwd_open1_close_h1)。

    open2open      open(T+1) → open(T+2)     暴露 1.0 天   = 旧名 open2open_1
    vwap2vwap      vwap(T+1) → vwap(T+2)     暴露 1.0 天   = 旧名 vwap2vwap_1
    open2vwap      open(T+1) → vwap(T+2)     暴露 1.5 天   = 旧名 vwap2open_1
    open2close     open(T+1) → close(T+2)    暴露 2.0 天   = 旧名 close2open_1
                   N>=2 时 close(T+N)
    close2close_t1 close(T+1) → close(T+2)   暴露 1.0 天   收盘价成交, 延迟一天
    close2close    close(T)  → close(T+1)    **不可成交**, 仅供对照
    p1000 / p1130  10:00 / 11:30 点价同时点买卖           暴露 1.0 天   (dataset/base/intraday_px, 2012 起)
    v1000 / v1130  09:30→10:00 / 09:30→11:30 均价买卖     暴露 1.0 天
    open2p1000     open(T+1) → p1000(T+2)    暴露 1.125 天; open2p1130 / open2v1000 / open2v1130 同理

旧名 close2open_5/20、vwap2open_5/10 是 close/vwap(T+N+1) / open(T+1), 即
open2close / open2vwap 口径的 periods=N+1, 不是 periods=N。旧名与 canonical
名的对应见 quantlib.data.labels.LABEL_ALIASES。dataset/label 已于 2026-11-21 退役 (落库值与现算一致,
现算更快), labels= 里写旧名 / canonical 名都从 adj_bar 现算。

注意同为 `_1` 后缀, 四个 label 的实际暴露是 1.0 / 1.0 / 1.5 / 2.0 天 —— 拿它们
互相比 IR 或统一按一年的交易日数年化会错位, 用 `ExecutionSpec.exposure_days(N)` 取
正确的年化分母。

使用示例:
    from quantlib.factor.analysis import FactorAnalyzer

    # 默认可成交口径, 价格缺了自动从 dataset/base/adj_bar 补
    analyzer = FactorAnalyzer(data, factor_col="RV", periods=(1, 5, 20), quantiles=10)
    analyzer.summary()
    analyzer.plot_tear_sheet()

    # 换成交口径
    FactorAnalyzer(data, "RV", execution="vwap2vwap")

    # 按 label 名指定某个周期的收益 (旧名或 canonical 名, 从 adj_bar 现算; 面板里已有同名列就直接用)
    FactorAnalyzer(data, "RV", labels={1: "open2open_1", 5: "fwd_open1_close_h5"})

    # 看因子对成交假设有多敏感
    from quantlib.factor.analysis import compare_executions
    compare_executions(data, "RV", ["close2close", "open2open", "vwap2vwap"])
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from scipy import stats

# 成交口径与前瞻收益的唯一实现在 quantlib.data.labels, 这里 re-export 保持旧 import 可用
from quantlib.data.labels import EXECUTIONS, ExecutionSpec, LabelSpec, attach_entry_fields, label_arrays
# 统计内核在 quantlib.factor.stats, 这里 re-export 保持旧 import 可用
from quantlib.factor.stats import (
    cross_sectional_ols, group_codes, group_rank, grouped_corr, holding_step, newey_west_t, quantile_labels,
    rowwise_corr, tranche_nav, tranche_returns, trim_nan_edges,
)
from quantlib.plotting import (
    AXIS, FREQ_NAMES, GRID, HEADER_BG, HIST, INK, INK_MUTED, NEG, NEUTRAL, POS, SERIES_COLORS,
    end_label, get_ax, quantile_colors, show, style_ax, zero_line,
)
from quantlib.backtest.analytics import (
    ANNUAL_TRADING_DAYS,
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    max_drawdown,
    calmar_ratio,
)


__all__ = [
    "ExecutionSpec", "EXECUTIONS",
    "FactorDataset", "FactorAnalyzer",
    "attach_prices", "attach_labels", "forward_returns",
    "compare_executions", "label_exposure_days",
    "holding_step", "tranche_returns", "tranche_nav", "newey_west_t", "rowwise_corr",
]


ADJ_BAR_PRICE_COLS = ("adj_open", "adj_high", "adj_low", "adj_close", "adj_vwap")


def label_exposure_days(label: str, default: float = 1.0) -> float:
    """label (旧名或 canonical 名) 的实际市场暴露天数, 由 LabelSpec 按公式算.

    同为 `_1` 后缀暴露也不同 (open2open_1 1.0 / vwap2open_1 1.5 / close2open_1 2.0);
    close2open_5 = close(T+6)/open(T+1) 是 6.0 天, close2open_20 是 21.0 天。
    解析不了的名字 (不是 label) 返回 default。
    """
    try:
        return LabelSpec.parse(label).exposure_days
    except (KeyError, TypeError, ValueError):
        return float(default)


# =============================================================================
#  取数辅助: 把价格 / label 贴到面板上
# =============================================================================
def attach_prices(
    data: pd.DataFrame,
    price_cols: Sequence[str] = ADJ_BAR_PRICE_COLS,
    asset_col: str = "asset",
    time_col: str = "date",
) -> pd.DataFrame:
    """从 dataset/base/adj_bar 补齐缺失的复权价列 (已有的不动)."""
    missing = [c for c in price_cols if c not in data.columns]
    if not missing:
        return data

    from quantlib.data.store import load_adj_bar

    dates = pd.to_datetime(data[time_col])
    px = load_adj_bar(
        start_date=dates.min().strftime("%Y%m%d"),
        end_date=dates.max().strftime("%Y%m%d"),
        assets=data[asset_col].unique().tolist(),
        columns=missing,
    )
    out = data.copy()
    out[time_col] = dates
    return out.merge(px, on=[asset_col, time_col], how="left")


def attach_labels(
    data: pd.DataFrame,
    labels: Sequence[str],
    asset_col: str = "asset",
    time_col: str = "date",
) -> pd.DataFrame:
    """补齐面板里没有的 label 列 (旧名如 close2open_5 或 canonical 名), 从 adj_bar 现算后按 (asset, date) 并入.

    已有的列不动 (调用方自己算好的前瞻收益优先)。在 adj_bar 的行上算 (不是面板的行), 价格往后多取
    够用的交易日, 所以面板末尾的前瞻收益照样有值 —— 与原先落库 label 的口径一致 (dataset/label 已退役)。
    """
    missing = [c for c in labels if c not in data.columns]
    if not missing:
        return data
    from quantlib.data.store import load_adj_bar, trading_calendar

    dates = pd.to_datetime(data[time_col])
    reach = max(LabelSpec.parse(n).exit_offset for n in missing)   # 最远用到 T + entry_lag + horizon
    cal = trading_calendar(dates.min().strftime("%Y%m%d"))
    k = min(cal.searchsorted(dates.max()) + reach, len(cal) - 1)
    cols = sorted({c for n in missing for c in LabelSpec.parse(n).price_cols()})
    px = load_adj_bar(dates.min().strftime("%Y%m%d"), cal[k].strftime("%Y%m%d"),
                      assets=data[asset_col].unique().tolist(), columns=cols
                      ).rename(columns={"asset": asset_col, "date": time_col})
    arrs = label_arrays(px, missing, asset_col, time_col)
    lab = px[[asset_col, time_col]].reset_index(drop=True)
    for name in missing:
        lab[name] = arrs[name]
    out = data.copy()
    out[time_col] = dates
    return out.merge(lab, on=[asset_col, time_col], how="left")


# =============================================================================
#  前瞻收益计算
# =============================================================================
def forward_returns(
    data: pd.DataFrame,
    periods: Sequence[int],
    spec: ExecutionSpec,
    asset_col: str = "asset",
    time_col: str = "date",
    tradable_entry: bool = False,
) -> Dict[int, np.ndarray]:
    """按成交口径生成各周期前瞻收益 (薄封装, 实现在 quantlib.data.labels).

    R_t = exit_price(t + entry_lag + p - exit_gap) / entry_price(t + entry_lag) - 1

    每个周期 p 先由 spec.label(p) 换成 LabelSpec (exit_gap / t_plus 在那一步),
    再交给 quantlib.data.labels.label_arrays。返回的数组与 out["_frame"] (按
    (asset, date) 排好序、reset_index 过的 data) 逐行对齐。

    Args:
        tradable_entry: True 时建仓日停牌 / 涨停买不进的样本置 NaN (默认关,
            结果不变)。需要的列缺了会从 adj_bar / dataset/raw/equity/st 补。
    """
    df = data.sort_values([asset_col, time_col]).reset_index(drop=True)
    labels = {int(p): spec.label(p) for p in periods}
    if tradable_entry:
        df = attach_entry_fields(df, asset_col, time_col, entry_prices=[spec.entry_price])
    arrs = label_arrays(df, list(labels.values()), asset_col, time_col,
                        tradable_entry=tradable_entry, assume_sorted=True)
    out = {p: arrs[lab.name] for p, lab in labels.items()}
    out["_index"] = df.index          # 供调用方对齐
    out["_frame"] = df
    return out


# ============================================================
#  因子数据集构建
# ============================================================

class FactorDataset:
    """
    因子分析数据集

    将原始面板数据转换为因子分析所需的标准格式:
    - 按成交口径 (ExecutionSpec) 计算多周期前瞻收益率
    - 因子分组 (quantile)
    - 支持 long/pivot 格式

    Args:
        data: 面板数据, 至少含 asset / date; 价格列缺了会自动补
        periods: 前瞻收益率周期, 如 (1, 5, 20)
        execution: 成交口径, str (见 EXECUTIONS) 或 ExecutionSpec, 默认 open2open
        labels: {周期: label 名}, 指定的周期用这条 label (面板已有该列就直接用, 否则按名字从 adj_bar 现算)
        asset_col / time_col: 列名
        auto_fetch: 缺价格列 / label 列时是否自动从 dataset/ 补齐
        close_col: 仅为兼容旧调用保留, 不再参与前瞻收益计算
        tradable_entry: 现算的周期把建仓日停牌 / 涨停买不进的样本置 NaN
            (见 quantlib.data.labels), 默认关; 对 labels= 指定的周期不生效
    """

    def __init__(
        self,
        data: pd.DataFrame,
        periods: Tuple[int, ...] = (1, 5, 20),
        execution: Union[str, "ExecutionSpec", None] = "open2open",
        asset_col: str = "asset",
        time_col: str = "date",
        labels: Optional[Dict[int, str]] = None,
        auto_fetch: bool = True,
        close_col: str = "adj_close",
        tradable_entry: bool = False,
    ):
        self.spec = ExecutionSpec.parse(execution)
        self.tradable_entry = tradable_entry
        self.labels = {int(k): v for k, v in (labels or {}).items()}
        self.close_col = close_col
        self.asset_col = asset_col
        self.time_col = time_col
        self.periods = tuple(int(p) for p in periods)

        df = data.copy()
        df[time_col] = pd.to_datetime(df[time_col])

        # --- 补齐所需列 ---
        need_price = [p for p in self.periods if p not in self.labels]
        if need_price:
            want = self.spec.price_cols()
            if auto_fetch:
                df = attach_prices(df, want, asset_col, time_col)
            miss = [c for c in want if c not in df.columns]
            if miss:
                raise KeyError(
                    f"口径 {self.spec.name} 需要价格列 {miss}, 面板里没有。"
                    f"传 auto_fetch=True 从 dataset/base/adj_bar 自动补, "
                    f"或用 labels= 传入已算好的收益列。"
                )
        if self.labels:
            if auto_fetch:
                df = attach_labels(df, list(self.labels.values()), asset_col, time_col)
            miss = [c for c in self.labels.values() if c not in df.columns]
            if miss:
                raise KeyError(f"缺少 label 列 {miss} (auto_fetch=False 时要自己带上)")

        # 必须先排好序: forward_returns 返回的数组按 (asset, date) 排序后的行
        # 对齐, 直接赋回未排序的 df 会整列错位。
        df = df.sort_values([asset_col, time_col]).reset_index(drop=True)

        # --- 生成前瞻收益 ---
        self.return_source: Dict[str, str] = {}
        price_periods = [p for p in self.periods if p not in self.labels]
        if price_periods:
            fwd = forward_returns(df, price_periods, self.spec, asset_col, time_col,
                                  tradable_entry=self.tradable_entry)
            for p in price_periods:
                col = f"{p}D"
                df[col] = fwd[p]
                self.return_source[col] = (
                    f"{self.spec.entry_price}(T+{self.spec.entry_lag})"
                    f"\u2192{self.spec.exit_price}(T+{self.spec.exit_offset(p)})"
                    f" \u66b4\u9732{self.spec.exposure_days(p):.1f}\u5929"
                )
        for p in self.periods:
            if p in self.labels:
                col = f"{p}D"
                df[col] = df[self.labels[p]].astype("float64")
                self.return_source[col] = f"\u843d\u5e93 label: {self.labels[p]}"

        self.return_columns: List[str] = [f"{p}D" for p in self.periods]
        self.data = df

    def exposure_days(self, period: int) -> float:
        """该周期收益的实际市场暴露天数 (年化时的正确分母)."""
        if period in self.labels:
            return label_exposure_days(self.labels[period], float(period))
        return self.spec.exposure_days(period)

    def convention(self) -> pd.DataFrame:
        """各周期收益的口径说明, 建议在报告里附上.

        「暴露天数」是年化的正确分母 —— 同为 1D, open→open 是 1.0 天而
        open→close 在 T+1 约束下是 2.0 天, 按 ANNUAL_TRADING_DAYS/暴露天数 年化才不会错位。
        """
        return pd.DataFrame(
            {"周期": self.return_columns,
             "口径": [self.return_source[c] for c in self.return_columns],
             "暴露天数": [self.exposure_days(p) for p in self.periods],
             "可成交": [True if p in self.labels else self.spec.tradable
                      for p in self.periods]}
        ).set_index("周期")

    def to_pivot(self) -> pd.DataFrame:
        """转换为 (date, asset) 多级索引"""
        return self.data.set_index([self.time_col, self.asset_col])

    def get_forward_returns(self, pivot: bool = True) -> pd.DataFrame:
        """获取前瞻收益率列"""
        if pivot:
            return self.to_pivot()[self.return_columns]
        return self.data[self.return_columns]


# ============================================================
#  核心因子分析器
# ============================================================

class FactorAnalyzer:
    """
    综合因子分析器

    提供完整的单因子分析流程, 包括:
    1. IC / Rank IC 分析 (含均值、标准差、ICIR、t检验)
    2. 分层收益分析 (分组均值收益、多空收益)
    3. 因子收益率 (截面回归法)
    4. 换手率分析
    5. 因子衰减分析 (多周期 IC)
    6. 综合可视化面板 (Tear Sheet)

    Args:
        data: 面板数据. 前瞻收益按"同一资产往后数 N 行"现算, 所以**不要按股票池删行**
              (删掉 delete_flag 日会让 N 日收益跨过被删的日子); 剔除的样本把因子置 NaN
              即可, 不参与分组 / IC。
        factor_col: 因子列名
        periods: 前瞻收益率周期
        quantiles: 分组数量
        asset_col: 资产标识列名
        time_col: 日期列名
        execution: 成交口径, str (见 EXECUTIONS) 或 ExecutionSpec, 默认可成交的 open2open
        labels: {周期: label 名}, 面板已有该列就直接用, 否则按名字从 adj_bar 现算
        auto_fetch: 缺价格/label 列时自动从 dataset/ 补齐
        tradable_entry: 建仓日停牌 / 涨停买不进的样本不计收益 (默认关)
    """

    def __init__(
        self,
        data: pd.DataFrame,
        factor_col: str,
        periods: Tuple[int, ...] = (1, 5, 20),
        quantiles: int = 5,
        asset_col: str = "asset",
        time_col: str = "date",
        execution: Union[str, "ExecutionSpec", None] = "open2open",
        labels: Optional[Dict[int, str]] = None,
        auto_fetch: bool = True,
        close_col: str = "adj_close",
        tradable_entry: bool = False,
    ):
        self.factor_col = factor_col
        self.quantiles = quantiles
        self.asset_col = asset_col
        self.time_col = time_col
        self.periods = tuple(int(p) for p in periods)

        # 构建数据集
        self.dataset = FactorDataset(
            data, self.periods, execution, asset_col, time_col,
            labels=labels, auto_fetch=auto_fetch, close_col=close_col,
            tradable_entry=tradable_entry,
        )
        self.spec = self.dataset.spec
        self.dataset.data.rename(columns={factor_col: "factor"}, inplace=True)

        # 缓存
        self._factor_forward_returns: Optional[pd.DataFrame] = None
        self._ic_cache: Dict[tuple, pd.DataFrame] = {}
        self._qm_cache: Dict[bool, pd.DataFrame] = {}
        self._decay_cache: Dict[tuple, pd.Series] = {}
        self._quantile_col = "factor_quantile"

    # ----------------------------------------------------------
    #  数据准备
    # ----------------------------------------------------------

    def _quantize_factor(self, pivot: Optional[pd.DataFrame] = None) -> pd.Series:
        """截面分位数分组; pivot 是 dataset.to_pivot() 的结果, 调用方已有就传进来免得再转一次."""
        if pivot is None:
            pivot = self.dataset.to_pivot()
        group = quantile_labels(pivot["factor"], self.quantiles, by=pivot.index.get_level_values(0))
        group.name = self._quantile_col
        return group

    def get_factor_forward_returns(self) -> pd.DataFrame:
        """
        获取包含因子值、分组标签和前瞻收益率的多级索引 DataFrame

        Returns:
            DataFrame (index=[date, asset], columns=[1D, 5D, ..., factor, factor_quantile])
        """
        if self._factor_forward_returns is not None:
            return self._factor_forward_returns

        # 千万行面板上建一次 (date, asset) MultiIndex 要 ~1s, 这里只转一次
        pivot = self.dataset.to_pivot()
        fr = pivot[self.dataset.return_columns + ["factor"]].copy()
        fr[self._quantile_col] = self._quantize_factor(pivot)
        self._factor_forward_returns = fr
        return self._factor_forward_returns

    # ----------------------------------------------------------
    #  IC 分析
    # ----------------------------------------------------------

    def compute_ic(
        self, method: str = "spearman", by_groups: Optional[List] = None
    ) -> pd.DataFrame:
        """
        计算信息系数 (IC)

        Args:
            method: "spearman" (Rank IC) 或 "pearson" (Normal IC)
            by_groups: 额外的分组列

        Returns:
            DataFrame, index=date, columns=各周期IC
        """
        # 按列名分组的结果可缓存; 传数组分组的不缓存 (没法当 key)
        groups = tuple(by_groups or ())
        key = (method, groups) if all(isinstance(g, str) for g in groups) else None
        if key is not None and key in self._ic_cache:
            return self._ic_cache[key].copy()
        if method not in ("spearman", "pearson"):
            raise ValueError(f"method 只能是 spearman / pearson, 收到 {method!r}")

        fr = self.get_factor_forward_returns().reset_index()
        grouper = [fr[self.time_col]]
        for g in groups:
            grouper.append(fr[g] if isinstance(g, str) else g)

        ic = pd.DataFrame({
            c: grouped_corr(fr["factor"], fr[c], grouper, rank=method == "spearman")
            for c in self.dataset.return_columns
        })
        if key is not None:
            self._ic_cache[key] = ic
        return ic.copy()

    def holding_step(self, col: str) -> int:
        """收益列 (如 "20D") 一期占用的调仓间隔, 见模块级 holding_step."""
        period = self.periods[self.dataset.return_columns.index(col)]
        return holding_step(self.dataset.exposure_days(period))

    def _nw_t(self, series: pd.DataFrame) -> pd.Series:
        """各列均值的 t 值; 持有期重叠 (step > 1) 时按 step-1 阶 Newey-West 修正."""
        return pd.Series({c: newey_west_t(series[c], self.holding_step(c) - 1)
                          for c in series.columns})

    def ic_summary(self, method: str = "spearman") -> pd.DataFrame:
        """
        IC 统计摘要

        每日一个截面的 N 日 IC 彼此重叠, t统计量 / p值 按 N-1 阶 Newey-West 修正
        (NW滞后=0 即普通 t 检验); ICIR 仍是单期 IC 均值 / 标准差, 不做年化。

        Returns:
            DataFrame: IC Mean, IC Std, ICIR, IC>0占比, t统计量, p值, NW滞后
        """
        ic = self.compute_ic(method=method)
        ic_mean = ic.mean()
        ic_std = ic.std()
        icir = ic_mean / ic_std
        ic_positive_ratio = (ic > 0).mean()
        t_stat = self._nw_t(ic)
        n = ic.notna().sum()
        p_value = 2 * (1 - stats.t.cdf(np.abs(t_stat), df=n - 1))

        summary = pd.DataFrame(
            {
                "IC_Mean": ic_mean,
                "IC_Std": ic_std,
                "ICIR": icir,
                "IC>0占比": ic_positive_ratio,
                "t统计量": t_stat,
                "p值": p_value,
                "NW滞后": [self.holding_step(c) - 1 for c in ic.columns],
            }
        )
        return summary

    # ----------------------------------------------------------
    #  分层收益分析
    # ----------------------------------------------------------

    def quantile_mean_return(self, excess: bool = False) -> pd.DataFrame:
        """
        按分组和日期计算平均收益率

        Args:
            excess: True 时为相对当日截面均值的超额 (见 demean_forward_returns), 去掉大盘涨跌

        Returns:
            DataFrame, index=[date, factor_quantile], columns=各周期收益率
        """
        if excess not in self._qm_cache:
            fr = self.demean_forward_returns() if excess else self.get_factor_forward_returns()
            self._qm_cache[excess] = (
                fr.reset_index()
                .drop(self.asset_col, axis=1)
                .groupby([self.time_col, self._quantile_col])
                .mean()
            )
        return self._qm_cache[excess].copy()

    def quantile_cumulative_return(self, excess: bool = False) -> Dict[str, pd.DataFrame]:
        """
        各分组的累计收益率时序 (N 日周期按 N 份资金错开调仓, 见 tranche_nav)

        Args:
            excess: True 时累计的是每日截面超额, 各组曲线不再跟着大盘一起涨跌

        Returns:
            dict: {period_col: DataFrame(index=date, columns=quantile)}
        """
        qm = self.quantile_mean_return(excess)
        result = {}
        for col in self.dataset.return_columns:
            pivot = qm[col].unstack(self._quantile_col)
            step = self.holding_step(col)
            cum = pd.concat({q: tranche_nav(pivot[q], step) for q in pivot.columns}, axis=1) - 1
            cum.columns.name = self._quantile_col
            result[col] = cum
        return result

    def long_short_nav(self, period: str = None) -> pd.Series:
        """多空组合净值 (按 tranche_nav 折成日频, 起点 1)."""
        if period is None:
            period = self.dataset.return_columns[0]
        return tranche_nav(self.long_short_return()[period], self.holding_step(period))

    def long_short_return(self, long_quantile: int = None, short_quantile: int = None) -> pd.DataFrame:
        """
        多空组合收益率 (做多最优组, 做空最差组)

        Args:
            long_quantile: 做多组别编号 (默认最高组)
            short_quantile: 做空组别编号 (默认最低组)

        Returns:
            DataFrame, index=date, columns=各周期多空收益率
        """
        if long_quantile is None:
            long_quantile = self.quantiles
        if short_quantile is None:
            short_quantile = 1

        qm = self.quantile_mean_return()
        cols = self.dataset.return_columns

        long_ret = qm.xs(long_quantile, level=self._quantile_col)[cols]
        short_ret = qm.xs(short_quantile, level=self._quantile_col)[cols]
        ls_ret = long_ret - short_ret
        return ls_ret

    def long_short_performance(self, period: str = None) -> pd.DataFrame:
        """
        多空组合绩效指标

        N 日周期: 拆成 N 个错开的不重叠子序列 (tranche_returns), 各自按每年 ANNUAL_TRADING_DAYS/N 期
        算指标再取平均。不在 tranche_nav 的日差分上算 —— 那会把一份资金 N 日的收益
        记在一天里, 波动率低估约 √N 倍。

        Args:
            period: 使用哪个周期的收益率, 如 "1D"; 默认取第一个周期

        Returns:
            DataFrame: 年化收益率, 年化波动率, 夏普比率, 最大回撤, Calmar
        """
        if period is None:
            period = self.dataset.return_columns[0]

        step = self.holding_step(period)
        ppy = ANNUAL_TRADING_DAYS / step
        rows = []
        for r in tranche_returns(self.long_short_return()[period], step):
            mdd, _, _ = max_drawdown(r)
            rows.append([annualized_return(r, ppy), annualized_volatility(r, ppy),
                         sharpe_ratio(r, periods=ppy), mdd, calmar_ratio(r, ppy)])
        return pd.DataFrame(
            [np.mean(rows, axis=0)],
            columns=["年化收益率", "年化波动率", "夏普比率", "最大回撤", "Calmar比率"],
            index=[f"多空({period})"],
        )

    # ----------------------------------------------------------
    #  因子收益率 (截面回归)
    # ----------------------------------------------------------

    def factor_return_regression(self) -> pd.DataFrame:
        """
        Fama-MacBeth 截面回归法计算因子收益率

        每个截面: R_i = alpha + beta * factor_i + epsilon_i
        beta 即为该截面的因子收益率。因子或收益非有限 (NaN / ±inf) 的样本不参与;
        当日有效样本 < 3 或因子没有截面差异时为 NaN。多变量 / 带控制变量的版本见
        quantlib.factor.stats.fama_macbeth。

        Returns:
            DataFrame, index=date, columns=各周期因子收益率
        """
        fr = self.get_factor_forward_returns().reset_index()
        return pd.DataFrame({
            col: cross_sectional_ols(fr, col, ["factor"], by=self.time_col, min_obs=3).coefs["factor"]
            for col in self.dataset.return_columns
        })

    # ----------------------------------------------------------
    #  换手率分析
    # ----------------------------------------------------------

    def quantile_turnover(self, quantile: int = None) -> pd.DataFrame:
        """
        分组换手率: 衡量因子信号的稳定性

        Args:
            quantile: 指定分组编号; 默认计算所有分组

        Returns:
            DataFrame, index=date, columns=quantile(s)
        """
        fr = self.get_factor_forward_returns()
        qcol = self._quantile_col
        quantiles_to_calc = [quantile] if quantile else sorted(fr[qcol].dropna().unique().astype(int))

        # 日期 × 资产 的组别宽表; 与上一个截面日比: 1 - |交集| / |并集|
        wide = fr[qcol].unstack(self.asset_col).sort_index()
        result = {}
        for q in quantiles_to_calc:
            cur = wide.eq(q)
            prev = cur.shift(1, fill_value=False)
            union = (cur | prev).sum(axis=1)
            result[f"Q{q}"] = 1 - (cur & prev).sum(axis=1) / union.where(union > 0)
        result = pd.DataFrame(result).iloc[1:]
        result.index.name = self.time_col
        return result

    # ----------------------------------------------------------
    #  因子衰减分析
    # ----------------------------------------------------------

    def ic_decay(self, max_lag: int = 20, method: str = "spearman") -> pd.Series:
        """因子衰减: 持有期固定, 让因子滞后 0..max_lag 天, 看 IC 怎么掉下去.

        注意与"把持有期从 1 拉到 max_lag"不是一回事 —— 后者衡量的是不同持有期
        的累计 IC, 会随持有期变长而自然放大; 真正的信号半衰期要固定持有期、
        滞后信号。收益口径沿用当前 ExecutionSpec。

        Spearman 的秩只排一次: 因子 / 收益各自在当日有效样本内排秩, 之后每个滞后只算
        两者都有值的格子上的行内 Pearson。与逐日在交集上重新排秩的精确 Spearman 相比,
        差别只来自交集外样本对秩的影响 (kpath zscore 全样本实测 ≤ 6e-5), 但从逐日
        6 万次 spearmanr 的 ~60s 降到 ~13s。两边都没有缺失时与精确值一致。
        结果按 (max_lag, method) 缓存。

        Returns:
            Series, index=lag (0 = 不滞后), values=IC_mean (当日有效样本 < 5 的天不计)
        """
        key = (max_lag, method)
        if key in self._decay_cache:
            return self._decay_cache[key].copy()
        if method not in ("spearman", "pearson"):
            raise ValueError(f"method 只能是 spearman / pearson, 收到 {method!r}")

        base_col = self.dataset.return_columns[0]
        wide = self.dataset.to_pivot()[["factor", base_col]].unstack(self.asset_col)
        F = wide["factor"].to_numpy(dtype="float64")
        R = wide[base_col].to_numpy(dtype="float64")
        F[~np.isfinite(F)] = np.nan
        R[~np.isfinite(R)] = np.nan
        if method == "spearman":
            F = pd.DataFrame(F).rank(axis=1).to_numpy()
            R = pd.DataFrame(R).rank(axis=1).to_numpy()

        ic_by_lag = {}
        for lag in range(0, max_lag + 1):
            ic = rowwise_corr(F[: len(F) - lag] if lag else F, R[lag:], min_count=5)
            ic_by_lag[lag] = float(np.nanmean(ic)) if np.isfinite(ic).any() else np.nan
        self._decay_cache[key] = pd.Series(ic_by_lag, name="IC_Mean")
        return self._decay_cache[key].copy()

    def convention(self) -> pd.DataFrame:
        """当前各周期收益的成交口径说明."""
        return self.dataset.convention()

    # ----------------------------------------------------------
    #  截面去均值
    # ----------------------------------------------------------

    def demean_forward_returns(self, groupers: Optional[List] = None) -> pd.DataFrame:
        """
        对前瞻收益率做截面去均值

        基准只用当天有因子值的样本: 面板里因子为 NaN 的行 (剔除样本置 NaN 但保留行, 供前瞻收益按行 shift)
        不进均值, 否则 ST / 历史不足等被剔除的票会混进基准, 各组超额整体偏移。

        Args:
            groupers: 额外分组 (如行业), 为空则按时间截面去均值
        """
        fr = self.get_factor_forward_returns()
        if groupers is None:
            groupers = [fr.index.get_level_values(self.time_col)]
        cols = self.dataset.return_columns
        fr = fr.copy()
        in_universe = fr[cols].where(fr["factor"].notna(), axis=0)
        fr[cols] = fr[cols] - in_universe.groupby(groupers)[cols].transform("mean")
        return fr

    # ----------------------------------------------------------
    #  综合报告
    # ----------------------------------------------------------

    def summary(self, method: str = "spearman", display: bool = True) -> Dict[str, pd.DataFrame]:
        """
        输出综合因子分析报告

        Returns:
            dict: {
                "ic_summary": IC统计摘要,
                "quantile_mean": 分组平均收益,
                "long_short_perf": 多空绩效,
                "factor_return": 因子收益率统计,
            }
        """
        ic_sum = self.ic_summary(method=method)
        qm = self.quantile_mean_return()
        # 全局平均
        qm_avg = qm.groupby(self._quantile_col).mean()
        ls_perf = self.long_short_performance()
        factor_ret = self.factor_return_regression()
        factor_ret_summary = pd.DataFrame(
            {
                "均值": factor_ret.mean(),
                "标准差": factor_ret.std(),
                "t统计量": self._nw_t(factor_ret),       # 重叠周期按 NW 修正, 同 ic_summary
                ">0占比": (factor_ret > 0).mean(),
            }
        )

        result = {
            "ic_summary": ic_sum,
            "quantile_mean": qm_avg,
            "long_short_perf": ls_perf,
            "factor_return": factor_ret_summary,
        }

        if display:
            print("\n" + "=" * 70)
            print(f"  因子分析报告: {self.factor_col}")
            print(f"  分析周期: {self.periods} | 分组数: {self.quantiles}")
            print(f"  成交口径: {self.spec.describe(self.periods)}")
            print("=" * 70)

            print("\n▶ IC 统计摘要")
            print(ic_sum.to_string(float_format=lambda x: f"{x:.4f}"))

            print("\n▶ 分组平均收益率")
            print(qm_avg.to_string(float_format=lambda x: f"{x:.6f}"))

            print("\n▶ 多空组合绩效")
            print(ls_perf.to_string(float_format=lambda x: f"{x:.4f}"))

            print("\n▶ 因子收益率 (Fama-MacBeth)")
            print(factor_ret_summary.to_string(float_format=lambda x: f"{x:.6f}"))
            print("=" * 70 + "\n")

        return result

    # ----------------------------------------------------------
    #  综合指标表
    # ----------------------------------------------------------

    def _per_year(self, col: str) -> float:
        """收益列一年的调仓期数 (按 holding_step, 与 long_short_performance 一致)."""
        return ANNUAL_TRADING_DAYS / self.holding_step(col)

    def report(self, method: str = "spearman") -> pd.DataFrame:
        """
        各周期一行的核心指标: IC 统计 + 多空 (Qn − Q1) 绩效 + 两端分组的年化超额

        Returns:
            DataFrame, index=周期, columns: IC均值, ICIR, IC>0占比, t(NW),
            多空年化, 多空夏普, 多空最大回撤, Q1年化超额, Qn年化超额
        """
        cols = self.dataset.return_columns
        ic = self.ic_summary(method)
        ls = pd.concat([self.long_short_performance(c) for c in cols])
        ls.index = cols
        ex = self.quantile_mean_return(excess=True)[cols].groupby(self._quantile_col).mean()
        ex = ex.mul(pd.Series({c: self._per_year(c) for c in cols}))
        n = self.quantiles
        return pd.DataFrame({
            "IC均值": ic["IC_Mean"],
            "ICIR": ic["ICIR"],
            "IC>0占比": ic["IC>0占比"],
            "t(NW)": ic["t统计量"],
            "多空年化": ls["年化收益率"],
            "多空夏普": ls["夏普比率"],
            "多空最大回撤": ls["最大回撤"],
            "Q1年化超额": ex.loc[1],
            f"Q{n}年化超额": ex.loc[n],
        })

    # ----------------------------------------------------------
    #  可视化 (单图方法都接受 ax=, 不传则自己开一张图)
    # ----------------------------------------------------------

    def plot_ic_time_series(self, method: str = "spearman", period: str = None, freq: str = "M", ax=None):
        """IC 按月 (freq) 取均值的柱状图; 逐日 IC 太密, 柱子糊成一片."""
        if period is None:
            period = self.dataset.return_columns[0]
        ic = self.compute_ic(method=method)[period].dropna()
        ic.index = pd.to_datetime(ic.index)
        m = ic.groupby(ic.index.to_period(freq)).mean()
        x = m.index.to_timestamp()

        ax = get_ax(ax, (14, 3.5))
        ax.bar(x, m.values, width=0.8 * (x[1] - x[0]).days if len(x) > 1 else 20, align="edge",
               color=np.where(m.values >= 0, POS, NEG))
        zero_line(ax)
        ax.axhline(ic.mean(), color=INK_MUTED, linestyle="--", linewidth=1)
        style_ax(ax, f"{FREQ_NAMES.get(freq, freq)} mean IC ({period}, {method})", "IC",
                  note=f"mean {ic.mean():.4f} · ICIR {ic.mean() / ic.std():.2f} · IC>0 {(ic > 0).mean():.0%}")
        return ax

    def plot_cumulative_ic(self, method: str = "spearman", ax=None):
        """各周期逐日 IC 的累加; 斜率就是那段时间的 IC 均值, 走平 / 向下即失效期."""
        ic = self.compute_ic(method=method)
        ax = get_ax(ax, (14, 3.5))
        for col, color in zip(ic.columns, SERIES_COLORS):
            s = trim_nan_edges(ic[col]).fillna(0.0).cumsum()
            s.index = pd.to_datetime(s.index)
            ax.plot(s.index, s.values, color=color, linewidth=1.5, label=col)
        zero_line(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=len(ic.columns))
        style_ax(ax, f"Cumulative IC ({method})", "cumulative IC", note="slope = mean IC over the period")
        return ax

    def plot_ic_distribution(self, method: str = "spearman", period: str = None, ax=None):
        """逐日 IC 的分布直方图"""
        if period is None:
            period = self.dataset.return_columns[0]
        ic = self.compute_ic(method=method)[period].dropna()

        ax = get_ax(ax, (8, 4))
        ax.hist(ic, bins=60, color=HIST, edgecolor="white", linewidth=0.5)
        ax.axvline(0, color=AXIS, linewidth=0.9)
        ax.axvline(ic.mean(), color=INK, linestyle="--", linewidth=1)
        style_ax(ax, f"IC distribution ({period}, {method})", "days",
                  note=f"mean {ic.mean():.4f} · std {ic.std():.4f} · skew {ic.skew():.2f}")
        return ax

    def plot_ic_by_year(self, method: str = "spearman", ax=None):
        """各周期分年 IC 均值, 看哪几年失效"""
        ic = self.compute_ic(method=method)
        by_year = ic.groupby(pd.to_datetime(ic.index).year).mean()
        k = len(by_year.columns)
        w = 0.8 / k
        x = np.arange(len(by_year))

        ax = get_ax(ax, (8, 4))
        for i, (col, color) in enumerate(zip(by_year.columns, SERIES_COLORS)):
            ax.bar(x + (i - (k - 1) / 2) * w, by_year[col].values, width=w * 0.9, color=color, label=col)
        zero_line(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(by_year.index, fontsize=8)
        ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=k)
        style_ax(ax, f"Mean IC by year ({method})", "IC")
        return ax

    def plot_quantile_returns_bar(self, period: str = None, excess: bool = True, ax=None):
        """分组年化 (超额) 收益柱状图, 年化按 holding_step 折算"""
        if period is None:
            period = self.dataset.return_columns[0]
        qm = self.quantile_mean_return(excess).groupby(self._quantile_col)[period].mean() * self._per_year(period)
        q = qm.index.astype(int)

        ax = get_ax(ax, (8, 4))
        ax.bar(q, qm.values, color=quantile_colors(len(q)), width=0.72)
        zero_line(ax)
        for xi, v in zip(q, qm.values):
            ax.annotate(f"{v:+.1%}", (xi, v), xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK_MUTED)
        ax.set_xticks(q)
        ax.set_xticklabels([f"Q{i}" for i in q])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.margins(y=0.15)
        style_ax(ax, f"Annualized {'excess ' if excess else ''}return by quantile ({period})",
                  note="vs. daily cross-sectional mean" if excess else None)
        return ax

    def plot_cumulative_returns(self, period: str = None, excess: bool = True, ax=None):
        """分组累计 (超额) 收益曲线; 默认超额, 各组不再跟着大盘一起涨跌. 多空见 plot_long_short"""
        if period is None:
            period = self.dataset.return_columns[0]
        cum = self.quantile_cumulative_return(excess)[period]
        cum.index = pd.to_datetime(cum.index)
        colors = quantile_colors(len(cum.columns))

        ax = get_ax(ax, (14, 5))
        for q, color in zip(cum.columns, colors):
            ax.plot(cum.index, cum[q].values, color=color, linewidth=1.4, label=f"Q{int(q)}")
        for q in (cum.columns[0], cum.columns[-1]):
            end_label(ax, cum[q], f"Q{int(q)} {cum[q].iloc[-1]:+.0%}", INK_MUTED)
        zero_line(ax)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=len(cum.columns), handlelength=1.5)
        style_ax(ax, f"Cumulative {'excess ' if excess else ''}return by quantile ({period})",
                  note=("vs. daily cross-sectional mean · " if excess else "") + "N-day periods: N staggered tranches")
        return ax

    def plot_long_short(self, period: str = None, axes=None):
        """多空 (Qn − Q1) 累计收益 + 回撤; axes=(净值轴, 回撤轴)"""
        if period is None:
            period = self.dataset.return_columns[0]
        nav = self.long_short_nav(period)
        nav.index = pd.to_datetime(nav.index)
        dd = nav / nav.cummax() - 1
        perf = self.long_short_performance(period).iloc[0]

        if axes is None:
            _, axes = plt.subplots(2, 1, figsize=(14, 4.5), sharex=True, height_ratios=[3, 1], layout="constrained")
        ax, ax_dd = axes
        ax.plot(nav.index, nav.values - 1, color=INK, linewidth=1.5)
        end_label(ax, nav - 1, f"{nav.iloc[-1] - 1:+.0%}", INK_MUTED)
        zero_line(ax)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.tick_params(labelbottom=False)
        style_ax(ax, f"Long-short Q{self.quantiles} − Q1 ({period})", "cumulative return",
                  note=f"ann. {perf['年化收益率']:.1%} · vol {perf['年化波动率']:.1%} · "
                       f"Sharpe {perf['夏普比率']:.2f} · max DD {perf['最大回撤']:.1%}")

        ax_dd.fill_between(dd.index, dd.values, 0, color=NEG, alpha=0.3, linewidth=0)
        ax_dd.plot(dd.index, dd.values, color=NEG, linewidth=0.8)
        ax_dd.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        style_ax(ax_dd, ylabel="drawdown")
        return axes

    def plot_turnover(self, window: int = 20, ax=None):
        """分组换手率 (window 日滚动均值)"""
        turnover = self.quantile_turnover()
        turnover.index = pd.to_datetime(turnover.index)
        mean = turnover.mean()

        ax = get_ax(ax, (14, 3.5))
        for col, color in zip(turnover.columns, quantile_colors(len(turnover.columns))):
            ax.plot(turnover.index, turnover[col].rolling(window).mean().values, color=color,
                    linewidth=1.2, label=col)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), frameon=False, fontsize=9,
                  ncol=len(turnover.columns), handlelength=1.5)
        first, last = turnover.columns[0], turnover.columns[-1]
        style_ax(ax, f"Quantile turnover ({window}-day mean)", "turnover",
                  note=f"daily avg {first} {mean[first]:.0%} · {last} {mean[last]:.0%}")
        return ax

    def plot_ic_decay(self, max_lag: int = 20, method: str = "spearman", ax=None):
        """因子衰减: 持有期固定, 信号滞后 0..max_lag 天的 IC"""
        decay = self.ic_decay(max_lag=max_lag, method=method)
        ax = get_ax(ax, (8, 4))
        ax.bar(decay.index, decay.values, color=np.where(decay.values >= 0, POS, NEG), width=0.72)
        zero_line(ax)
        ax.set_xlabel("signal lag (days)", fontsize=9, color=INK_MUTED)
        style_ax(ax, "IC decay", "mean IC", note=f"holding period {self.dataset.return_columns[0]}")
        return ax

    def plot_factor_distribution(self, clip: float = 0.005, ax=None):
        """因子值分布; 非有限值 (±inf) 不画, 两端各截掉 clip 比例免得长尾把主体压扁"""
        v = self.dataset.to_pivot()["factor"].to_numpy(dtype="float64")
        finite = v[np.isfinite(v)]
        n_bad = int((~np.isnan(v)).sum() - len(finite))
        lo, hi = np.quantile(finite, [clip, 1 - clip])

        ax = get_ax(ax, (8, 4))
        ax.hist(finite[(finite >= lo) & (finite <= hi)], bins=80, color=NEUTRAL, edgecolor="white", linewidth=0.3)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        style_ax(ax, "Factor distribution", "count",
                  note=f"{clip:.1%} trimmed each tail" + (f" · {n_bad:,} ±inf not shown" if n_bad else ""))
        return ax

    def plot_tear_sheet(self, period: str = None, method: str = "spearman", excess: bool = True,
                        max_lag: int = 20, path: str = None):
        """
        综合因子分析 Tear Sheet

        1. 指标表 (report)
        2. 分组累计 (超额) 收益
        3. 多空累计收益 + 回撤
        4. IC 月均值 + 累计 IC
        5. 分组年化收益 / 分年 IC
        6. 因子衰减 / 分组换手率
        7. IC 分布 / 因子值分布

        path 给了就另存图片 (200 dpi)。图直接显示, 不返回 fig (notebook 里返回 fig 会再画一遍);
        notebook 里按高分屏 (retina) 出图, 见 show。
        """
        if period is None:
            period = self.dataset.return_columns[0]

        fig = plt.figure(figsize=(12, 25), layout="constrained")
        gs = fig.add_gridspec(9, 2, height_ratios=[1.4, 3.2, 2.2, 0.9, 2.2, 2.2, 2.8, 2.8, 2.6])
        ax_cum = fig.add_subplot(gs[1, :])
        time_axes = [fig.add_subplot(gs[i, :], sharex=ax_cum) for i in (2, 3, 4, 5)]

        self._plot_report_table(fig.add_subplot(gs[0, :]), method)
        self.plot_cumulative_returns(period, excess=excess, ax=ax_cum)
        self.plot_long_short(period, axes=time_axes[:2])
        self.plot_ic_time_series(method=method, period=period, ax=time_axes[2])
        self.plot_cumulative_ic(method=method, ax=time_axes[3])
        self.plot_quantile_returns_bar(period, excess=excess, ax=fig.add_subplot(gs[6, 0]))
        self.plot_ic_by_year(method=method, ax=fig.add_subplot(gs[6, 1]))
        self.plot_ic_decay(max_lag=max_lag, method=method, ax=fig.add_subplot(gs[7, 0]))
        self.plot_turnover(ax=fig.add_subplot(gs[7, 1]))
        self.plot_ic_distribution(method=method, period=period, ax=fig.add_subplot(gs[8, 0]))
        self.plot_factor_distribution(ax=fig.add_subplot(gs[8, 1]))

        show(fig, path)

    def _plot_report_table(self, ax, method: str = "spearman"):
        """tear sheet 顶部: 因子名 / 口径 / 样本区间 + report() 指标表"""
        rep = self.report(method)
        n = self.quantiles
        # report() 的列顺序固定, 图上用英文表头
        heads = ["IC mean", "ICIR", "IC > 0", "t (NW)", "L/S ann.", "L/S Sharpe", "L/S max DD",
                 "Q1 ann. excess", f"Q{n} ann. excess"]
        fmts = ["{:.4f}", "{:.2f}", "{:.1%}", "{:.2f}", "{:.1%}", "{:.2f}", "{:.1%}", "{:+.1%}", "{:+.1%}"]
        cells = [[f.format(v) for f, v in zip(fmts, row)] for row in rep.itertuples(index=False)]

        data = self.dataset.data
        dates = pd.to_datetime(data.loc[data["factor"].notna(), self.time_col])
        per_day = data["factor"].notna().groupby(data[self.time_col]).sum()
        ax.axis("off")
        ax.text(0, 1, self.factor_col, transform=ax.transAxes, fontsize=16, fontweight="bold",
                color=INK, va="top")
        ax.text(0, 0.80, f"execution {self.spec.name} · {n} quantiles · {dates.min():%Y-%m-%d} – "
                         f"{dates.max():%Y-%m-%d} · {per_day[per_day > 0].mean():,.0f} stocks/day · {method} IC",
                transform=ax.transAxes, fontsize=10, color=INK_MUTED, va="top")
        table = ax.table(cellText=cells, colLabels=heads, rowLabels=list(rep.index),
                         cellLoc="center", bbox=[0.04, 0, 0.96, 0.62])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor(GRID)
            cell.set_linewidth(0.6)
            if r == 0 or c == -1:
                cell.set_facecolor(HEADER_BG)
                cell.get_text().set_color(INK_MUTED)
        return ax

    # ----------------------------------------------------------
    #  多因子对比
    # ----------------------------------------------------------

    @staticmethod
    def compare_factors(
        data: pd.DataFrame,
        factor_cols: List[str],
        periods: Tuple[int, ...] = (1, 5, 20),
        quantiles: int = 5,
        method: str = "spearman",
        **kwargs,
    ) -> pd.DataFrame:
        """
        多因子对比: 对多个因子计算 IC 摘要并横向对比

        Args:
            data: 面板数据
            factor_cols: 因子列名列表
            periods: 前瞻收益周期
            quantiles: 分组数量

        Returns:
            DataFrame: 各因子的 IC 统计汇总
        """
        summaries = []
        for col in factor_cols:
            analyzer = FactorAnalyzer(
                data, col, periods=periods, quantiles=quantiles, **kwargs
            )
            ic_sum = analyzer.ic_summary(method=method)
            ic_sum["factor"] = col
            summaries.append(ic_sum)
        return pd.concat(summaries).set_index("factor", append=True).swaplevel()


# =============================================================================
#  口径对照 / 自检
# =============================================================================
def compare_executions(
    data: pd.DataFrame,
    factor_col: str,
    executions: Sequence[Union[str, ExecutionSpec]] = (
        "close2close", "open2open", "vwap2vwap", "open2close",
    ),
    periods: Tuple[int, ...] = (1,),
    method: str = "spearman",
    quantiles: int = 10,
    **kwargs,
) -> pd.DataFrame:
    """同一个因子在多种成交口径下的 IC 对照.

    第一行通常放 close2close (不可成交), 用来量化"换成能成交的口径后还剩多少"。
    """
    rows = []
    base = None
    for ex in executions:
        spec = ExecutionSpec.parse(ex)
        an = FactorAnalyzer(data, factor_col, periods=periods, quantiles=quantiles,
                            execution=spec, **kwargs)
        s = an.ic_summary(method=method)
        for col in s.index:
            r = {"口径": spec.name, "可成交": spec.tradable, "周期": col,
                 "IC_Mean": s.loc[col, "IC_Mean"], "ICIR": s.loc[col, "ICIR"],
                 "t统计量": s.loc[col, "t统计量"]}
            rows.append(r)
    out = pd.DataFrame(rows)
    # 以最后一个可成交口径为基准算高估幅度
    tradable = out[out["可成交"]]
    if len(tradable):
        for col in out["周期"].unique():
            ref = tradable[tradable["周期"] == col]["IC_Mean"].abs().max()
            if ref and np.isfinite(ref) and ref > 0:
                mask = out["周期"] == col
                out.loc[mask, "相对可成交口径"] = out.loc[mask, "IC_Mean"].abs() / ref - 1
    return out.set_index(["口径", "周期"])


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print("可选成交口径 (A股 T+1):")
    for spec in EXECUTIONS.values():
        print("  ", spec.describe((1, 5)))
