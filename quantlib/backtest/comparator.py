"""
高性能收益率驱动的多资产组合回测框架 - 多策略对比模块

提供多策略横向对比分析:
- 同一因子不同参数对比
- 不同权重方案对比
- 不同调仓频率对比
- 策略相关性分析
"""

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quantlib.backtest.analytics import (
    ANNUAL_TRADING_DAYS, annualized_return, annualized_volatility, calmar_ratio, max_drawdown,
    sharpe_ratio, sortino_ratio, win_rate,
)

from quantlib.backtest.visualization import rolling_sharpe
from quantlib.plotting import (
    DIVERGING_CMAP, HEADER_BG, INK, end_label, heatmap_gaps, pct_axis, series_styles, show, style_ax, style_heatmap,
    style_legend, zero_line,
)


class StrategyComparator:
    """
    多策略对比分析器
    
    用法:
        comp = StrategyComparator()
        comp.add("策略A", result_a.portfolio_returns["ret"])
        comp.add("策略B", result_b.portfolio_returns["ret"])
        comp.compare()
        comp.plot()
    """
    
    def __init__(self, rf: float = 0.0, periods: int = ANNUAL_TRADING_DAYS):
        self.strategies: Dict[str, pd.Series] = {}
        self.rf = rf
        self.periods = periods
    
    def add(self, name: str, returns: pd.Series):
        """
        添加一个策略的收益率序列
        
        Args:
            name: 策略名称
            returns: 日收益率序列 (index=date)
        """
        if not isinstance(returns.index, pd.DatetimeIndex):
            returns = returns.copy()
            returns.index = pd.to_datetime(returns.index)
        self.strategies[name] = returns
    
    def add_from_result(self, name: str, result):
        """
        从 BacktestResult 对象添加策略
        
        Args:
            name: 策略名称
            result: BacktestResult 对象
        """
        self.add(name, result.portfolio_returns["ret"])
    
    def compare(self, display: bool = True) -> pd.DataFrame:
        """
        生成多策略对比表格
        
        Returns:
            DataFrame: 各策略的指标对比
        """
        records = []
        
        for name, rets in self.strategies.items():
            r = rets.values
            mdd, _, _ = max_drawdown(r)
            
            records.append({
                "策略": name,
                "累计收益率": np.prod(1 + r) - 1,
                "年化收益率": annualized_return(r, self.periods),
                "年化波动率": annualized_volatility(r, self.periods),
                "夏普比率": sharpe_ratio(r, self.rf, self.periods),
                "索提诺比率": sortino_ratio(r, self.rf, self.periods),
                "最大回撤": mdd,
                "Calmar比率": calmar_ratio(r, self.periods),
                "胜率": win_rate(r),
                "交易天数": len(r),
            })
        
        df = pd.DataFrame(records).set_index("策略")
        
        # 格式化
        fmt_df = df.copy()
        pct_cols = ["累计收益率", "年化收益率", "年化波动率", "最大回撤", "胜率"]
        for col in pct_cols:
            fmt_df[col] = fmt_df[col].apply(lambda x: f"{x*100:.2f}%")
        ratio_cols = ["夏普比率", "索提诺比率", "Calmar比率"]
        for col in ratio_cols:
            fmt_df[col] = fmt_df[col].apply(lambda x: f"{x:.4f}")
        
        if display:
            print("\n" + "=" * 80)
            print("                    多策略对比分析")
            print("=" * 80)
            print(fmt_df.to_string())
            print("=" * 80 + "\n")
        
        return df
    
    def correlation_matrix(self) -> pd.DataFrame:
        """策略间收益率相关性矩阵"""
        combined = pd.DataFrame(self.strategies)
        # 对齐日期
        combined = combined.dropna()
        return combined.corr()
    
    def rolling_comparison(self, window: int = 60, metric: str = "sharpe") -> pd.DataFrame:
        """
        滚动指标对比
        
        Args:
            window: 滚动窗口
            metric: 指标 ["sharpe", "return", "volatility"]
        """
        result = {}
        
        for name, rets in self.strategies.items():
            if metric == "sharpe":
                rolling = rets.rolling(window).apply(
                    lambda x: sharpe_ratio(x.values, self.rf, self.periods), raw=False)
            elif metric == "return":
                rolling = rets.rolling(window).apply(
                    lambda x: annualized_return(x.values, self.periods), raw=False)
            elif metric == "volatility":
                rolling = rets.rolling(window).apply(
                    lambda x: annualized_volatility(x.values, self.periods), raw=False)
            else:
                raise ValueError(f"不支持的指标: {metric}")
            result[name] = rolling
        
        return pd.DataFrame(result)
    
    def excess_returns(self, benchmark_name: str) -> pd.DataFrame:
        """
        计算各策略相对于基准的超额收益率
        
        Args:
            benchmark_name: 基准策略名称 (必须已添加)
        """
        assert benchmark_name in self.strategies, f"基准 '{benchmark_name}' 未添加"
        bm = self.strategies[benchmark_name]
        
        result = {}
        for name, rets in self.strategies.items():
            if name == benchmark_name:
                continue
            # 对齐日期
            aligned = pd.DataFrame({"strategy": rets, "benchmark": bm}).dropna()
            result[name] = aligned["strategy"] - aligned["benchmark"]
        
        return pd.DataFrame(result)
    
    # ----------------------------------------------------------
    #  可视化 (风格见 quantlib.plotting, 图上文字用英文; 直接显示, path= 另存)
    # ----------------------------------------------------------
    def plot(self, figsize: tuple = (12, 11), window: int = 120, path: str = None):
        """综合对比: 累计收益 / 回撤 / 滚动夏普"""
        n = len(self.strategies)
        styles = series_styles(n)
        fig = plt.figure(figsize=figsize, layout="constrained")
        gs = fig.add_gridspec(3, 1, height_ratios=[3, 1.6, 2])
        ax_nav = fig.add_subplot(gs[0])
        ax_dd = fig.add_subplot(gs[1], sharex=ax_nav)
        ax_sr = fig.add_subplot(gs[2], sharex=ax_nav)

        for (name, rets), st in zip(self.strategies.items(), styles):
            nav = (1 + rets).cumprod()
            ax_nav.plot(nav.index, nav.values - 1, linewidth=1.5, label=name, **st)
            if n <= 4:      # 线少才在末端标数, 多了互相压
                end_label(ax_nav, nav - 1, f"{nav.iloc[-1] - 1:+.0%}")
            ax_dd.plot(nav.index, (nav / nav.cummax() - 1).values, linewidth=1.1, **st)
            if len(rets) >= window:
                ax_sr.plot(rets.index, rolling_sharpe(rets, window, self.periods).values, linewidth=1.2, **st)

        zero_line(ax_nav)
        pct_axis(ax_nav)
        style_legend(ax_nav, ncol=min(n, 4))
        ax_nav.tick_params(labelbottom=False)
        style_ax(ax_nav, "Cumulative return")
        pct_axis(ax_dd)
        ax_dd.tick_params(labelbottom=False)
        style_ax(ax_dd, "Drawdown")
        zero_line(ax_sr)
        style_ax(ax_sr, f"Rolling {window}-day Sharpe ratio")
        show(fig, path)

    def plot_correlation(self, figsize: tuple = None, path: str = None):
        """策略日收益相关性热力图 (红正蓝负; 对角线恒为 1, 留空不上色)"""
        corr = self.correlation_matrix()
        n = len(corr)
        if figsize is None:
            figsize = (1.1 * n + 3, 0.9 * n + 1.5)
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        vals = corr.to_numpy(dtype=float).copy()
        np.fill_diagonal(vals, np.nan)
        cmap = DIVERGING_CMAP.with_extremes(bad=HEADER_BG)
        ax.imshow(vals, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(n))
        ax.set_xticklabels(corr.columns, rotation=30, ha="right")
        ax.set_yticks(range(n))
        ax.set_yticklabels(corr.index)
        for i in range(n):
            for j in range(n):
                if i != j:
                    v = vals[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if abs(v) > 0.6 else INK)
        heatmap_gaps(ax, n, n)
        style_heatmap(ax, "Daily return correlation")
        show(fig, path)


def parameter_sensitivity(data: pd.DataFrame,
                           factor_col: str,
                           param_name: str,
                           param_values: list,
                           base_kwargs: dict = None,
                           display: bool = True) -> pd.DataFrame:
    """
    参数敏感性分析: 固定其他参数, 改变一个参数观察绩效变化
    
    Args:
        data: 面板数据
        factor_col: 因子列名
        param_name: 要测试的参数名 (如 "k", "rebalance_freq", "weighting")
        param_values: 参数取值列表
        base_kwargs: 其他固定参数 (传给 factor_backtest)
        display: 是否打印
    
    Returns:
        DataFrame: 各参数值对应的指标
    
    Example:
        result = parameter_sensitivity(
            data, "alpha_factor",
            param_name="k",
            param_values=[10, 20, 30, 50, 100],
            base_kwargs={"rebalance_freq": 5, "weighting": "equal"}
        )
    """
    from quantlib.backtest.portfolio import factor_backtest

    if base_kwargs is None:
        base_kwargs = {}

    comp = StrategyComparator()

    for val in param_values:
        kwargs = base_kwargs.copy()
        kwargs[param_name] = val
        kwargs["verbose"] = False

        result = factor_backtest(data, factor_col, **kwargs)
        comp.add(f"{param_name}={val}", result.portfolio_returns["ret"])
    
    comparison = comp.compare(display=display)
    
    if display:
        comp.plot()
    
    return comparison
