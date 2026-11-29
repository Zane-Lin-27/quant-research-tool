"""
高性能收益率驱动的多资产组合回测框架 - 绩效分析模块

提供全面的投资组合绩效评估:
- 风险收益指标 (Sharpe, Sortino, Calmar, 信息比率等)
- 收益率分解 (全天/日内/隔夜)
- 回撤分析
- 月度/年度归因
- 统计检验 (t-test, bootstrap)

指标口径 (全项目只此一处定义, 研究脚本请直接调这里的函数 / 常量, 不要再手写 √244 之类)
--------------------------------------------------------------------------------------
    年化天数   ANNUAL_TRADING_DAYS = 243。本地交易日历 2010–2025 年均 242.9 天、2015–2025 年均 243.1 天
               (各年在 238–245 之间)。此前库里用 242、research 里手写 244, 2026-11-14 统一。
    年化收益   几何 (复利):  (Π(1+r))^(N/n) − 1                          回答"这段时间实际赚了多少"
    年化波动   std(r, ddof=1) · √N
    夏普       (mean(r) − rf/N) / std(r) · √N                           算术均值口径 (Sharpe 1994)
    信息比率   mean(r − b) / std(r − b) · √N                            = 超额序列的夏普
    索提诺     (mean(r) − rf/N) · N / (√(mean(min(r − rf/N, 0)²)) · √N)   分母是下行偏差 (全样本平均, 不是只取负收益再算 std)
    Calmar     年化收益 (几何) / |最大回撤|

夏普 / 信息比率 / 索提诺的分子都用算术均值: 它们衡量的是"单位风险换来的平均收益", 做显著性换算
(t ≈ 夏普 · √年数) 也只对算术口径成立。2026-11-14 之前夏普是 几何年化收益 / 年化波动, 信息比率是
两条几何年化收益之差 / 跟踪误差 —— 波动大的序列会被系统性压低 (几何 ≈ 算术 − σ²/2), 而且同一张
报告里"超额年化"与"信息比率"的分子对不上; 索提诺的分母只在负收益子样本上算标准差, 下跌日越少越失真。
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

# ============================================================
#  常量
# ============================================================
ANNUAL_TRADING_DAYS = 243  # A 股一年的交易日数 (2010–2025 年均 242.9, 见模块头)
MONTHLY_TRADING_DAYS = 20


# ============================================================
#  核心指标计算 (纯函数, 向量化; 口径见模块头)
# ============================================================

def annualized_return(rets: np.ndarray, periods: float = ANNUAL_TRADING_DAYS) -> float:
    """年化收益率 (几何 / 复利). periods: 一年有多少期 (日频 243; N 日不重叠收益传 243/N)."""
    n = len(rets)
    if n == 0:
        return 0.0
    cum = np.prod(1 + rets)
    return cum ** (periods / n) - 1


def annualized_volatility(rets: np.ndarray, periods: float = ANNUAL_TRADING_DAYS) -> float:
    """年化波动率 std(ddof=1) · √periods."""
    if len(rets) < 2:
        return 0.0
    return np.std(rets, ddof=1) * np.sqrt(periods)


def sharpe_ratio(rets: np.ndarray, rf: float = 0.0, periods: float = ANNUAL_TRADING_DAYS) -> float:
    """夏普比率 (mean(r) − rf/periods) / std(r) · √periods; rf 为年化无风险利率. 无波动时为 0."""
    if len(rets) < 2 or np.ptp(rets) == 0:           # 常数序列: std 只剩浮点残差, 不能拿来做分母
        return 0.0
    return (np.mean(rets) - rf / periods) / np.std(rets, ddof=1) * np.sqrt(periods)


def sortino_ratio(rets: np.ndarray, rf: float = 0.0, periods: float = ANNUAL_TRADING_DAYS) -> float:
    """索提诺比率: 年化算术超额 / 年化下行偏差, 下行偏差 = √(mean(min(r − rf/periods, 0)²)).

    没有任何一期低于目标收益时, 超额为正返回 inf, 否则 0。
    """
    if len(rets) == 0:
        return 0.0
    excess = np.asarray(rets, dtype=float) - rf / periods
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if downside == 0:
        return np.inf if excess.mean() > 0 else 0.0
    return excess.mean() / downside * np.sqrt(periods)


def max_drawdown(rets: np.ndarray) -> Tuple[float, int, int]:
    """
    最大回撤 (基于收益率序列计算)
    Returns:
        (max_dd, peak_idx, trough_idx)
    """
    cum = np.cumprod(1 + rets)
    running_max = np.maximum.accumulate(cum)
    drawdowns = cum / running_max - 1
    trough_idx = int(np.argmin(drawdowns))
    peak_idx = int(np.argmax(cum[:trough_idx + 1])) if trough_idx > 0 else 0
    max_dd = drawdowns[trough_idx]
    return max_dd, peak_idx, trough_idx


def calmar_ratio(rets: np.ndarray, periods: float = ANNUAL_TRADING_DAYS) -> float:
    """Calmar 比率 = 年化收益 / |最大回撤|"""
    ann_ret = annualized_return(rets, periods)
    mdd, _, _ = max_drawdown(rets)
    if mdd == 0:
        return 0.0
    return ann_ret / abs(mdd)


def win_rate(rets: np.ndarray) -> float:
    """胜率"""
    if len(rets) == 0:
        return 0.0
    return np.sum(rets > 0) / len(rets)


def profit_loss_ratio(rets: np.ndarray) -> float:
    """盈亏比"""
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    if len(losses) == 0 or len(wins) == 0:
        return np.inf if len(wins) > 0 else 0.0
    return np.mean(wins) / abs(np.mean(losses))


def information_ratio(rets: np.ndarray, benchmark_rets: np.ndarray,
                      periods: float = ANNUAL_TRADING_DAYS) -> float:
    """信息比率 mean(r − b) / std(r − b) · √periods (= 逐期超额序列的夏普); 两个序列须逐期对齐."""
    return sharpe_ratio(np.asarray(rets, dtype=float) - np.asarray(benchmark_rets, dtype=float),
                        periods=periods)


def tail_ratio(rets: np.ndarray, percentile: float = 0.05) -> float:
    """尾部比率 = |P95| / |P5|"""
    upper = np.percentile(rets, 100 * (1 - percentile))
    lower = np.percentile(rets, 100 * percentile)
    if lower == 0:
        return np.inf
    return abs(upper / lower)


def value_at_risk(rets: np.ndarray, alpha: float = 0.05) -> float:
    """VaR (历史模拟法)"""
    return np.percentile(rets, 100 * alpha)


def conditional_var(rets: np.ndarray, alpha: float = 0.05) -> float:
    """CVaR / Expected Shortfall"""
    var = value_at_risk(rets, alpha)
    return np.mean(rets[rets <= var])


def skewness(rets: np.ndarray) -> float:
    """偏度"""
    if len(rets) < 3:
        return 0.0
    return float(pd.Series(rets).skew())


def kurtosis(rets: np.ndarray) -> float:
    """峰度"""
    if len(rets) < 4:
        return 0.0
    return float(pd.Series(rets).kurtosis())


def drawdown_series(rets: np.ndarray) -> np.ndarray:
    """计算回撤序列"""
    cum = np.cumprod(1 + rets)
    running_max = np.maximum.accumulate(cum)
    return cum / running_max - 1


def max_consecutive_wins(rets: np.ndarray) -> int:
    """最大连续盈利天数"""
    if len(rets) == 0:
        return 0
    wins = (rets > 0).astype(int)
    groups = np.diff(np.where(np.concatenate(([wins[0]], wins[:-1] != wins[1:], [True])))[0])
    if len(groups) == 0:
        return 0
    pos_groups = groups[::2] if wins[0] == 1 else groups[1::2]
    return int(np.max(pos_groups)) if len(pos_groups) > 0 else 0


def max_consecutive_losses(rets: np.ndarray) -> int:
    """最大连续亏损天数"""
    if len(rets) == 0:
        return 0
    losses = (rets < 0).astype(int)
    groups = np.diff(np.where(np.concatenate(([losses[0]], losses[:-1] != losses[1:], [True])))[0])
    if len(groups) == 0:
        return 0
    neg_groups = groups[::2] if losses[0] == 1 else groups[1::2]
    return int(np.max(neg_groups)) if len(neg_groups) > 0 else 0


# ============================================================
#  序列级汇总 (不需要 PerformanceAnalytics 那一整套报告时用)
# ============================================================

def _compound(x: pd.Series) -> float:
    return float(np.prod(1.0 + x.to_numpy(dtype=float)) - 1.0)


def performance_stats(rets: pd.Series,
                      benchmark: Optional[pd.Series] = None,
                      periods: int = ANNUAL_TRADING_DAYS) -> Dict[str, float]:
    """一条日收益序列的核心指标; 给了 benchmark 再加一组超额指标.

    rets / benchmark: index 为日期的日收益。benchmark 按日期对齐到 rets, 对不上的日子按 0 计
    (基准当天没有收益)。超额 = 逐日算术差, 再复利成超额净值 (每日再平衡回基准的口径)。

    Returns:
        年化收益 / 年化波动 / 夏普 / 最大回撤, 以及 (有基准时) 超额年化 / 跟踪误差 / 信息比率 /
        超额最大回撤 / 超额月胜率。口径见模块头: 年化收益与超额年化是几何 (复利), 夏普与信息比率是算术均值口径。
    """
    r = rets.dropna()
    v = r.to_numpy(dtype=float)
    out = {
        "年化收益": annualized_return(v, periods),
        "年化波动": annualized_volatility(v, periods),
        "夏普": sharpe_ratio(v, periods=periods),
        "最大回撤": max_drawdown(v)[0] if len(v) else 0.0,
    }
    if benchmark is not None:
        ex = r - benchmark.reindex(r.index).fillna(0.0)
        e = ex.to_numpy(dtype=float)
        monthly = ex.groupby(pd.DatetimeIndex(ex.index).to_period("M")).apply(_compound)
        out.update({
            "超额年化": annualized_return(e, periods),
            "跟踪误差": annualized_volatility(e, periods),
            "信息比率": information_ratio(v, v - e, periods),
            "超额最大回撤": max_drawdown(e)[0] if len(e) else 0.0,
            "超额月胜率": float((monthly > 0).mean()) if len(monthly) else np.nan,
        })
    return {k: float(v) for k, v in out.items()}


def yearly_returns(rets: pd.Series, benchmarks: Optional[Dict[str, pd.Series]] = None) -> pd.DataFrame:
    """分年累计收益表: 组合一列, 每个基准一列收益 + 一列相对它的超额 (逐日算术差复利).

    benchmarks: {名字: 日收益序列}, 按日期对齐到 rets, 缺的日子按 0 计。
    """
    r = rets.dropna()
    year = pd.DatetimeIndex(r.index).year
    out = pd.DataFrame({"组合": r.groupby(year).apply(_compound)})
    for name, b in (benchmarks or {}).items():
        b = b.reindex(r.index).fillna(0.0)
        out[name] = b.groupby(year).apply(_compound)
        out[f"超额 vs {name}"] = (r - b).groupby(year).apply(_compound)
    out.index.name = "年份"
    return out


# ============================================================
#  绩效分析器
# ============================================================

class PerformanceAnalytics:
    """
    投资组合绩效分析器
    
    基于收益率序列进行全面的绩效评估, 支持:
    - 全天/日内/隔夜收益率分解分析
    - 丰富的风险收益指标
    - 月度/年度归因
    - 回撤分析
    - Bootstrap 稳健性检验
    """
    
    def __init__(self, 
                 portfolio_returns: pd.DataFrame,
                 benchmark_returns: Optional[pd.DataFrame] = None,
                 rf: float = 0.0,
                 periods: int = ANNUAL_TRADING_DAYS):
        """
        Args:
            portfolio_returns: DataFrame, index=date, 至少包含 'ret' 列,
                               可选 'intradaily_ret', 'overnight_ret'
            benchmark_returns: DataFrame, 与 portfolio_returns 同结构, 用于超额收益分析
            rf: 年化无风险利率
            periods: 年化周期 (交易日数)
        """
        self.portfolio_returns = portfolio_returns.copy()
        self.benchmark_returns = benchmark_returns
        self.rf = rf
        self.periods = periods
        
        # 确保列存在
        assert "ret" in self.portfolio_returns.columns, "portfolio_returns 必须包含 'ret' 列"

        # 日期索引
        if not isinstance(self.portfolio_returns.index, pd.DatetimeIndex):
            self.portfolio_returns.index = pd.to_datetime(self.portfolio_returns.index)
        if self.benchmark_returns is not None and \
           not isinstance(self.benchmark_returns.index, pd.DatetimeIndex):
            self.benchmark_returns.index = pd.to_datetime(self.benchmark_returns.index)
    
    # ----------------------------------------------------------
    #  综合绩效报告
    # ----------------------------------------------------------
    def summary(self, display: bool = True) -> pd.DataFrame:
        """生成综合绩效报告"""
        full = self.portfolio_returns["ret"].values
        
        mdd, peak_idx, trough_idx = max_drawdown(full)
        dates = self.portfolio_returns.index
        
        metrics = {
            "回测起始日": str(dates[0].date()),
            "回测结束日": str(dates[-1].date()),
            "交易天数": len(full),
            "累计收益率": f"{(np.prod(1 + full) - 1) * 100:.2f}%",
            "年化收益率": f"{annualized_return(full, self.periods) * 100:.2f}%",
            "年化波动率": f"{annualized_volatility(full, self.periods) * 100:.2f}%",
            "夏普比率": f"{sharpe_ratio(full, self.rf, self.periods):.4f}",
            "索提诺比率": f"{sortino_ratio(full, self.rf, self.periods):.4f}",
            "最大回撤": f"{mdd * 100:.2f}%",
            "Calmar比率": f"{calmar_ratio(full, self.periods):.4f}",
            "胜率": f"{win_rate(full) * 100:.2f}%",
            "盈亏比": f"{profit_loss_ratio(full):.4f}",
            "VaR(5%)": f"{value_at_risk(full, 0.05) * 100:.4f}%",
            "CVaR(5%)": f"{conditional_var(full, 0.05) * 100:.4f}%",
            "偏度": f"{skewness(full):.4f}",
            "峰度": f"{kurtosis(full):.4f}",
            "最大连续盈利天数": max_consecutive_wins(full),
            "最大连续亏损天数": max_consecutive_losses(full),
            "最大回撤起始日": str(dates[peak_idx].date()),
            "最大回撤结束日": str(dates[trough_idx].date()),
        }
        
        # 日内/隔夜分解
        for ret_type, label in [("intradaily_ret", "日内"), ("overnight_ret", "隔夜")]:
            if ret_type in self.portfolio_returns.columns:
                r = self.portfolio_returns[ret_type].values
                metrics[f"{label}累计收益率"] = f"{(np.prod(1 + r) - 1) * 100:.2f}%"
                metrics[f"{label}年化收益率"] = f"{annualized_return(r, self.periods) * 100:.2f}%"
                metrics[f"{label}夏普比率"] = f"{sharpe_ratio(r, 0.0, self.periods):.4f}"
        
        # 超额收益: 按日期对齐 (不是按位置截齐 —— 基准少几天或起点不同时, 按位置相减会整段错位),
        # 只在两边都有收益的日子上算
        if self.benchmark_returns is not None and "ret" in self.benchmark_returns.columns:
            both = pd.concat(
                [self.portfolio_returns["ret"], self.benchmark_returns["ret"]],
                axis=1, keys=["p", "b"], join="inner",
            ).dropna()
            p, b = both["p"].values, both["b"].values
            excess = p - b
            metrics["超额年化收益率"] = f"{annualized_return(excess, self.periods) * 100:.2f}%"
            metrics["信息比率"] = f"{information_ratio(p, b, self.periods):.4f}"
            metrics["超额最大回撤"] = f"{(max_drawdown(excess)[0] if len(excess) else 0.0) * 100:.2f}%"
        
        report = pd.DataFrame.from_dict(metrics, orient="index", columns=["值"])
        report.index.name = "指标"
        
        if display:
            print("\n" + "=" * 60)
            print("         投资组合绩效分析报告")
            print("=" * 60)
            for k, v in metrics.items():
                print(f"  {k:　<16s} {v}")
            print("=" * 60 + "\n")
        
        return report
    
    # ----------------------------------------------------------
    #  收益率分解
    # ----------------------------------------------------------
    def return_decomposition(self) -> pd.DataFrame:
        """
        将组合收益率分解为日内与隔夜部分
        返回月度分解结果
        """
        df = self.portfolio_returns.copy()

        ret_cols = [c for c in ["ret", "intradaily_ret", "overnight_ret"] if c in df.columns]

        # 月度聚合: 月内逐日复利
        return df[ret_cols].resample("ME").apply(lambda x: np.prod(1 + x) - 1)
    
    # ----------------------------------------------------------
    #  月度/年度收益矩阵
    # ----------------------------------------------------------
    def monthly_return_table(self) -> pd.DataFrame:
        """生成月度收益率矩阵 (行=年, 列=月)"""
        rets = self.portfolio_returns["ret"].copy()
        rets.index = pd.to_datetime(rets.index)
        
        monthly = rets.resample("ME").apply(lambda x: np.prod(1 + x) - 1)
        table = pd.DataFrame({
            "year": monthly.index.year,
            "month": monthly.index.month,
            "return": monthly.values
        })
        pivot = table.pivot(index="year", columns="month", values="return")
        pivot.columns = [f"{m}月" for m in pivot.columns]
        pivot["全年"] = table.groupby("year")["return"].apply(
            lambda x: np.prod(1 + x) - 1).values
        return pivot
    
    def yearly_metrics(self) -> pd.DataFrame:
        """年度绩效指标"""
        rets = self.portfolio_returns["ret"].copy()
        rets.index = pd.to_datetime(rets.index)
        
        records = []
        for year, group in rets.groupby(rets.index.year):
            r = group.values
            mdd, _, _ = max_drawdown(r)
            records.append({
                "年份": year,
                "年化收益率": annualized_return(r, self.periods),
                "年化波动率": annualized_volatility(r, self.periods),
                "夏普比率": sharpe_ratio(r, self.rf, self.periods),
                "最大回撤": mdd,
                "Calmar比率": calmar_ratio(r, self.periods),
                "胜率": win_rate(r),
            })
        return pd.DataFrame(records).set_index("年份")
    
    # ----------------------------------------------------------
    #  回撤分析
    # ----------------------------------------------------------
    def drawdown_analysis(self, top_n: int = 5) -> pd.DataFrame:
        """
        Top-N 回撤事件分析
        """
        rets = self.portfolio_returns["ret"].values
        dates = self.portfolio_returns.index
        cum = np.cumprod(1 + rets)
        running_max = np.maximum.accumulate(cum)
        dd = cum / running_max - 1
        
        # 寻找回撤区间
        events = []
        in_drawdown = False
        peak_idx = 0
        
        for i in range(len(dd)):
            if dd[i] < 0 and not in_drawdown:
                in_drawdown = True
                peak_idx = i - 1 if i > 0 else 0
            elif dd[i] >= 0 and in_drawdown:
                in_drawdown = False
                trough_idx = int(np.argmin(dd[peak_idx:i])) + peak_idx
                events.append({
                    "起始日": dates[peak_idx],
                    "最低点": dates[trough_idx],
                    "恢复日": dates[i],
                    "最大回撤": dd[trough_idx],
                    "持续天数": i - peak_idx,
                })
        
        # 处理尚未恢复的回撤
        if in_drawdown:
            trough_idx = int(np.argmin(dd[peak_idx:])) + peak_idx
            events.append({
                "起始日": dates[peak_idx],
                "最低点": dates[trough_idx],
                "恢复日": None,
                "最大回撤": dd[trough_idx],
                "持续天数": len(dd) - peak_idx,
            })
        
        if not events:
            return pd.DataFrame()
        
        df_events = pd.DataFrame(events).sort_values("最大回撤").head(top_n).reset_index(drop=True)
        return df_events
    
    # ----------------------------------------------------------
    #  滚动指标
    # ----------------------------------------------------------
    def rolling_metrics(self, window: int = 60) -> pd.DataFrame:
        """计算滚动风险收益指标"""
        rets = self.portfolio_returns["ret"]
        
        # raw=True: 窗口直接以 ndarray 传入, 不为每个窗口构造一个 Series (快一个量级)
        rolling_ann_ret = rets.rolling(window).apply(
            lambda x: annualized_return(x, self.periods), raw=True)
        rolling_ann_vol = rets.rolling(window).apply(
            lambda x: annualized_volatility(x, self.periods), raw=True)
        rolling_sharpe = rets.rolling(window).apply(
            lambda x: sharpe_ratio(x, self.rf, self.periods), raw=True)
        rolling_mdd = rets.rolling(window).apply(
            lambda x: max_drawdown(x)[0], raw=True)
        
        return pd.DataFrame({
            f"滚动{window}日年化收益": rolling_ann_ret,
            f"滚动{window}日年化波动": rolling_ann_vol,
            f"滚动{window}日夏普": rolling_sharpe,
            f"滚动{window}日最大回撤": rolling_mdd,
        })
    
    # ----------------------------------------------------------
    #  Bootstrap 稳健性检验
    # ----------------------------------------------------------
    def bootstrap_test(self, n_samples: int = 1000, block_size: int = 20,
                       ci: float = 0.95) -> Dict[str, Tuple[float, float, float]]:
        """
        Block Bootstrap 稳健性检验
        
        对收益率进行分块重抽样, 计算指标的置信区间
        
        Returns:
            dict: {指标名: (均值, 下界, 上界)}
        """
        rets = self.portfolio_returns["ret"].values
        n = len(rets)
        if n < 2:
            raise ValueError(f"收益序列只有 {n} 个样本, 无法做 bootstrap")
        block_size = min(block_size, n - 1)          # 样本比一个 block 还短时缩小 block, 否则没有合法的起点
        n_blocks = int(np.ceil(n / block_size))      # 向上取整: 拼出来的序列至少 n 天, 再截到 n
        
        sharpe_samples = np.zeros(n_samples)
        return_samples = np.zeros(n_samples)
        mdd_samples = np.zeros(n_samples)
        
        rng = np.random.default_rng(42)
        
        for i in range(n_samples):
            # 随机选择 block 起始位置
            starts = rng.integers(0, n - block_size, size=n_blocks)
            sampled = np.concatenate([rets[s:s + block_size] for s in starts])[:n]
            
            sharpe_samples[i] = sharpe_ratio(sampled, self.rf, self.periods)
            return_samples[i] = annualized_return(sampled, self.periods)
            mdd_samples[i] = max_drawdown(sampled)[0]
        
        alpha = (1 - ci) / 2
        
        result = {}
        for name, samples in [
            ("年化收益率", return_samples),
            ("夏普比率", sharpe_samples),
            ("最大回撤", mdd_samples)
        ]:
            result[name] = (
                float(np.mean(samples)),
                float(np.percentile(samples, 100 * alpha)),
                float(np.percentile(samples, 100 * (1 - alpha)))
            )
        
        return result
    
    # ----------------------------------------------------------
    #  收益率分布统计检验
    # ----------------------------------------------------------
    def distribution_test(self) -> Dict[str, float]:
        """收益率分布检验 (Jarque-Bera 正态性检验)"""
        from scipy import stats as sp_stats
        rets = self.portfolio_returns["ret"].values
        
        # t-test: 均值是否显著不为0
        t_stat, t_pval = sp_stats.ttest_1samp(rets, 0)
        
        # Jarque-Bera 正态性检验
        jb_stat, jb_pval = sp_stats.jarque_bera(rets)
        
        return {
            "t统计量": t_stat,
            "t检验p值": t_pval,
            "JB统计量": jb_stat,
            "JB检验p值": jb_pval,
            "均值显著性": "显著" if t_pval < 0.05 else "不显著",
            "正态性": "正态" if jb_pval > 0.05 else "非正态",
        }
