"""
高性能收益率驱动的多资产组合回测框架 - 核心引擎

设计理念:
    1. 纯收益率驱动 — 不依赖价格/总资产, 基于 ret / entry_ret / exit_ret
    2. 向量化计算 — 利用 pandas pivot + numpy 向量运算, 避免逐行循环
    3. 灵活权重 — 支持多种权重方案及自定义权重
    4. 完整的交易成本模型 — 买入/卖出分别计费, 支持冲击成本
    5. 调仓逻辑向量化 — 基于信号矩阵批量处理持仓变化
    6. 成交口径可选 — 建仓/平仓用哪个价格由 ExecutionSpec 决定, 含 A 股 T+1 约束

成交口径 (execution)
--------------------
信号在 T 日收盘后出, T+1 才能建仓; A 股 T+1 下买入当日不能卖出。收益按三段记:

    entry_ret(d) = close(d) / 建仓价(d) - 1     买入当日, 从成交价拿到收盘
    ret(d)       = close(d) / close(d-1) - 1    持有日
    exit_ret(d)  = 平仓价(d) / close(d-1) - 1   卖出当日, 从昨收到成交价

链起来就是 建仓价(建仓日) → close → ... → close → 平仓价(卖出日)。
建仓价/平仓价由 `quantlib.data.labels.ExecutionSpec` 给出, 与因子分析端共用
同一套定义 (三段收益本身也在 quantlib.data.labels.execution_returns 里算), 保证 IC 和回测口径一致。取 adj_close 建仓时 entry_ret 自然为 0,
取 adj_close 平仓时 exit_ret 自然等于 ret —— 公式不用分支。

    execution="open2open"       开盘买、开盘卖 (默认)
    execution="vwap2vwap"       均价买、均价卖
    execution="open2close"      开盘买、收盘卖
    execution="close2close_t1"  收盘买、收盘卖
    execution="p1000" / "p1130" 10:00 / 11:30 点价买卖 (上午时点价在 dataset/base/intraday_px, 2012 起)
    execution="v1000" / "v1130" 开盘到 10:00 / 11:30 的均价买卖
    execution="open2p1000" 等   开盘买、上午卖 —— 与 open2close 一样, 调仓日卖票的钱回来之前就买了新票,
                                敞口 1+换手, 引擎会警告 (见 _warn_unfunded)

可交易性: 一列 delete_flag + 一份从 bar 数据自动推出来的交易日历
--------------------------------------------------------------
"不该买"和"卖不掉"是两回事, 混成一个标志会让回测凭空多出一批僵尸持仓:

    delete_col  默认 "delete_flag" —— **不可买入**。dataset/base/delete_flag
                是 ST / 停牌过 60 天内 / 上市 90 天内, 这些票**照样能卖**,
                只是不该买。语义与 gap_filter 一致: 只挡新建仓与加仓, 不挡离场。
    veto_col    可选, **买入否决** (信号日对齐)。T 日收盘随信号一起算出的"这票明天别买",
                与信号同步延迟一期, 只把它从 T+1 的买入候选里拿掉: 已持有的不卖、不触发
                调仓卖出, 也不占 Top-K 名额 (排名靠后的候选补位, 前提是 LONG_SIG 里有
                备选)。与 delete_col 的区别: delete_col 按**执行日**对齐 (当天开盘前就知道
                的状态, 如 ST), 且持仓跌出可买集合后在调仓日会被卖掉; 用它表达"盘后才知道
                的否决"既有前视, 又会凭空多出卖出换手。
    stay_col    可选, **留仓信号** (信号日对齐, 缓冲带 / hysteresis)。默认调仓日只留 LONG_SIG 仍为真的
                持仓; 给了 stay_col, 调仓日的留仓条件放宽成 "stay_col 或 LONG_SIG 为真", 买入仍只看
                LONG_SIG。典型: LONG_SIG = 排名前 100, stay_col = 排名前 300 —— 进场门槛严、留场门槛松,
                排名在 100 名附近来回晃的票不再每次调仓都进进出出。信号逐日给, **什么时候调仓只由引擎的
                rebalance_freq 决定**, 不存在"名单更新日与成交日对不上"的问题 (见 factor_backtest 的 buffer 参数)。
                留仓信号与买入信号受同一套约束 (gap_filter / delete_col / 当日有 bar), stay_col 直接传
                "LONG_SIG" 与不传完全等价。

两次调仓之间买不买新票 (run 的 candidates 参数)
----------------------------------------------
    candidates="daily"      (默认, 原行为) 非调仓日只要有空位, 就用**当天**的买入信号补。持仓上限卡得住时
                            (Top-K) 只是把调仓日没买进的缺口补上; 不设上限的组合 (剔除式、分位数多头)
                            则等于每天都在买新票、每 rebalance_freq 天才卖一次。
    candidates="rebalance"  名单只在调仓日更新 (按调仓日前一天收盘的信号: 留仓的留下, 空位按 rank 从买入
                            信号里补), 两次调仓之间不引入名单外的票 —— 非调仓日只补名单里之前没买进的
                            (涨停 / 停牌 / gap 超限)。想让组合真正"每 N 天换一次仓"就用它; 配合 stay_col
                            就是经典的缓冲带调仓, 与先用 buffered_holdings 算好名单再回测是同一件事。
    可交易日历  **不再是参数**。引擎在 pivot 时直接看每个 (票, 日) 有没有 bar:
                有 bar = 当日可成交, 没有 bar = 成交不了。不需要单独维护 halt 列。

早期版本只有 delete_flag 一个标志并按"冻结"处理, 于是一只买入后被 ST 的票会被
永久冻结、再也卖不掉, 仓位只能靠 max_gross_exposure 的等比缩放慢慢稀释。
实测这种僵尸持仓能让一个 10 只票的组合日均持仓变成 11.5 只。

停牌当天 adj_bar 里根本没有那一行。旧版靠 halt_col 这个外部参数告诉引擎哪天停牌,
列没传或没维护, 引擎 pivot 之后只看到 NaN 填的 0, 就会"按停牌前的旧价把它卖掉" ——
一个 4 只票的合成面板上, 停牌 5 天就能凭空造出一轮 25% 换手的假成交。
现在这件事由 _build_tradability() 从 bar 数据本身推导, 无法忘记也无法配错:

    有 bar (adj_close 非空, 且有 amount 时 amount > 0)   → 可买可卖
    首末 bar **之间**缺 bar                              → 停牌, 双向冻结
    首个 bar **之前**                                    → 未上市, 不可买 (仓位本就是 0)
    末个 bar **之后**                                    → 已退市, 不可买且**强制清仓**

最后一条是旧版没有的: 只按"冻结"处理, 退市票会永远卡在组合里。三段的区分靠每只票
自己的首末行情日, 因此面板只装子集资产 (两个策略包都这么做) 也不会误判。

信号在没有 bar 的日子上是**未定义**而不是 False —— 否则 T+1 移位会让一只复牌的票
在复牌首日被当成"跌出信号"卖掉、次日再买回来, 白白多一轮双边换手。引擎因此把
信号 / rank / 目标权重沿时间轴在停牌段上前向填充 (退市段除外)。

三个必须显式处理的坑 (旧版会静默吞掉, 这里默认直接报错, strict=False 可放行):
    1. 缺 entry_ret → 建仓日退回用 ret (close→close), 等于"用信号那根收盘价买入",
       凭空多赚一段隔夜跳空;
    2. 缺 exit_ret  → 卖出日收益记 0, 白扔一段收益;
    3. 缺 overnight_ret 且设了 gap_filter → 过滤整个跳过, 改变的是**持仓**而不
       只是记账, 影响比收益归属更大。
    实测三者叠加可以让同一套信号的年化差 17.7pp。

核心数据流:
    信号模式:     raw data → signal matrix → holding matrix → weight matrix → returns matrix → portfolio returns
    模型头寸模式: raw data → target weight matrix (weight_col) -------------→ returns matrix → portfolio returns
    两种模式共享同一套 T+1 延迟执行 / 可交易性冻结 / 成本核算 / 收益归因逻辑,
    差异只在"权重矩阵怎么来" —— 前者由内置选股+加权方案计算, 后者由外部模型直接给定。

使用方式:
    from quantlib.backtest.portfolio import (
        PortfolioBacktestEngine, build_backtest_panel, factor_backtest,
    )

    # 一步造好回测面板 (自动从 dataset/base/adj_bar + dataset/feature 取数)
    panel = build_backtest_panel("20200101", "20241231",
                                 factors=["RV"], execution="vwap2vwap")

    result = factor_backtest(panel, "RV", k=100, ascending=True,
                             execution="vwap2vwap")
    result.summary()
    result.plot()

    # 模型头寸模式: data 需包含一列模型输出的目标权重 (如 "target_weight")
    engine = PortfolioBacktestEngine(panel, weight_col="target_weight")
    result = engine.run(start_date="20200101", end_date="20231231")

    # 同一套信号横向比几种成交口径
    from quantlib.backtest.portfolio import compare_executions
    compare_executions(panel, "RV", ["open2open", "vwap2vwap", "open2close"], k=100)
"""

import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from quantlib.config import COST_SIDE
from quantlib.backtest.signal_generator import SignalGenerator, roll_target_list
from quantlib.backtest.analytics import PerformanceAnalytics
from quantlib.backtest.visualization import (
    plot_portfolio_performance, plot_monthly_heatmap, plot_holding_stats, plot_turnover,
)
from quantlib.data.labels import EXECUTIONS, ExecutionSpec, execution_returns, intraday_pos

ENTRY_RET = "entry_ret"
EXIT_RET = "exit_ret"

__all__ = [
    "ExecutionSpec", "EXECUTIONS", "BacktestResult", "PortfolioBacktestEngine",
    "build_backtest_panel", "add_execution_returns", "mark_halts",
    "factor_backtest", "model_backtest", "compare_executions",
]

def _warn_unfunded(spec: ExecutionSpec) -> None:
    """卖出价在日内晚于买入价 (open2close / open2p1000 ...) 时提醒: 调仓日的钱不够用.

    调仓日新票按建仓价记 entry_ret、旧票按平仓价记 exit_ret, 两段在 [建仓时点, 平仓时点] 重叠:
    卖票的钱还没回来就已经买了新票, 这段时间组合敞口是 1 + 换手, 高换手组合超额会虚增。
    同一时点买卖 (open2open / p1000 / v1130 ...) 没有这个问题。
    """
    gap = intraday_pos(spec.exit_price) - intraday_pos(spec.entry_price)
    if gap > 0:
        warnings.warn(
            f"[portfolio] execution={spec.name}: 平仓价 {spec.exit_price} 在日内晚于建仓价 {spec.entry_price}, "
            f"调仓日有约 {gap:.0%} 个交易日的时间新旧持仓同时在场 (敞口 1+换手, 卖票的钱还没回来), "
            f"换手越高超额虚增越多。组合回测建议用同一时点买卖的口径 (open2open / p1000 / p1130 / v1000 / v1130)。",
            UserWarning, stacklevel=3,
        )


def add_execution_returns(
    data: pd.DataFrame,
    execution: Union[str, ExecutionSpec] = "open2open",
    asset_col: str = "asset",
    time_col: str = "date",
    auto_fetch: bool = True,
) -> pd.DataFrame:
    """给面板补上 ret / entry_ret / exit_ret / overnight_ret 四列.

        ret          = close(d)   / close(d-1) - 1
        entry_ret    = close(d)   / 建仓价(d)  - 1
        exit_ret     = 平仓价(d)  / close(d-1) - 1
        overnight_ret= open(d)    / close(d-1) - 1     (gap_filter 用, 与口径无关)

    同时保留 intradaily_ret 别名 (= open2open 口径下的 entry_ret), 方便和原版对照。
    """
    spec = ExecutionSpec.parse(execution)
    need = sorted({spec.entry_price, spec.exit_price, "adj_close", "adj_open"})

    df = data.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    missing = [c for c in need if c not in df.columns]
    if missing:
        if not auto_fetch:
            raise KeyError(f"面板缺少价格列 {missing}, 且 auto_fetch=False")
        from quantlib.data.store import load_adj_bar

        px = load_adj_bar(
            start_date=df[time_col].min().strftime("%Y%m%d"),
            end_date=df[time_col].max().strftime("%Y%m%d"),
            assets=df[asset_col].unique().tolist(),
            columns=missing,
        )
        df = df.merge(px, on=[asset_col, time_col], how="left")

    df = df.sort_values([asset_col, time_col]).reset_index(drop=True)
    rets = execution_returns(df, spec, asset_col=asset_col, time_col=time_col,
                             assume_sorted=True)
    for col in ("ret", ENTRY_RET, EXIT_RET, "overnight_ret", "intradaily_ret"):
        df[col] = rets[col].values

    df.attrs["execution"] = spec.name
    return df


def mark_halts(
    data: pd.DataFrame,
    asset_col: str = "asset",
    time_col: str = "date",
    amount_col: str = "amount",
    ret_cols: Sequence[str] = ("ret", ENTRY_RET, EXIT_RET,
                               "intradaily_ret", "overnight_ret"),
    calendar: Optional[pd.DatetimeIndex] = None,
) -> pd.DataFrame:
    """[已废弃] 补出停牌日并加一列 halt (1 = 当日无法成交).

    引擎现在会从 bar 数据自己推导可交易日历 (见模块头与 _build_tradability),
    不再需要这一列, 也不再需要把停牌日补成行。保留此函数只为兼容旧脚本 ——
    它产出的 halt 列引擎仍然认, 补出来的行 (adj_close 为 NaN) 也仍会被正确
    识别成"没有 bar"。新代码直接用 build_backtest_panel() 即可。

    停牌当天 dataset/base/adj_bar 里**根本没有这一行**。不补的话, 旧版引擎 pivot
    之后只会看到缺失被填成 0, 于是把一只停牌的票按停牌前的旧价卖掉 —— 这在
    小市值/高换手策略上是实打实的虚假成交。

    只补每只票**首末行情日之间**缺的交易日: 上市前与退市后的日子权重恒为 0,
    补进来只会把面板撑大一个数量级。补出来的行收益列填 0 (当天没有价格变化可记),
    delete_flag 填 1 (停牌当然也不能买)。

    交易日历默认取面板里出现过的全部日期 —— 全市场面板上这就是交易日历本身,
    但只装了几只票的面板可能推不全 (那几只恰好都停牌的日子会被当成非交易日),
    这种场景请显式传 calendar。

    已有的行若成交额 <= 0 也标为 halt (个别数据源会给停牌日补一行零成交量).
    """
    df = data.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    # 日历必须覆盖面板里出现的每一天, 否则下面按序号找空洞时会拿到 NaN 并静默算错。
    # 传进来的日历与面板日期取并集就不会漏。
    seen = pd.DatetimeIndex(sorted(df[time_col].unique()))
    cal = seen if calendar is None else pd.DatetimeIndex(calendar).union(seen)
    cal = cal[(cal >= seen.min()) & (cal <= seen.max())]
    pos = pd.Series(np.arange(len(cal)), index=cal)

    df = df.sort_values([asset_col, time_col]).reset_index(drop=True)
    idx = pos.reindex(df[time_col]).values
    a = df[asset_col].values

    # 相邻两行属于同一只票、但日历序号跳了 >1 天 → 中间那些天是停牌
    same = a[1:] == a[:-1]
    jump = (idx[1:] - idx[:-1] > 1) & same
    holes = []
    if jump.any():
        who = a[1:][jump]
        starts = idx[:-1][jump] + 1
        ends = idx[1:][jump]                     # 不含
        for asset, s0, e0 in zip(who, starts, ends):
            for k in range(int(s0), int(e0)):
                holes.append((asset, cal[k]))

    df["halt"] = 0
    if amount_col in df.columns:
        df.loc[df[amount_col].fillna(0.0) <= 0, "halt"] = 1

    if holes:
        add = pd.DataFrame(holes, columns=[asset_col, time_col])
        add["halt"] = 1
        for c in ret_cols:
            if c in df.columns:
                add[c] = 0.0
        if "delete_flag" in df.columns:
            add["delete_flag"] = 1               # 停牌日当然也不能买
        df = pd.concat([df, add], ignore_index=True, sort=False)
        df = df.sort_values([asset_col, time_col]).reset_index(drop=True)

    df["halt"] = df["halt"].fillna(1).astype(int)
    return df


def build_backtest_panel(
    start_date: str,
    end_date: Optional[str] = None,
    factors: Sequence[str] = (),
    execution: Union[str, ExecutionSpec] = "open2open",
    apply_delete_flag: bool = True,
    assets: Optional[Sequence[str]] = None,
    mark_halt: Optional[bool] = None,
) -> pd.DataFrame:
    """一步到位: 读 adj_bar + dataset/feature 的因子, 生成可直接回测的面板.

    停牌不再需要单独标记: 面板里"某天没有这只票的行"本身就是停牌信号, 引擎会
    据此推出每只票的可交易日历 (见模块头)。这里只保证把 amount 带上, 让引擎
    还能识别"有行但零成交"的那一类。

    Args:
        apply_delete_flag: 带上 delete_flag 列 (引擎的**不可买入**口径)
        mark_halt: [已废弃] 旧版用来补停牌行并加 halt 列。传任何值都只会收到一条
            提示, 行为不变 —— 引擎自己从 bar 数据推可交易日历。

    Returns:
        DataFrame[asset, date, adj_*, amount, ret, entry_ret, exit_ret,
                  overnight_ret, delete_flag, <factors...>]
    """
    from quantlib.data.store import load_adj_bar, load_factors

    if mark_halt is not None:
        warnings.warn(
            "[portfolio] build_backtest_panel(mark_halt=...) 已废弃且不再有任何效果: "
            "引擎改为直接从 bar 数据推导可交易日历, 见模块头。删掉这个参数即可。",
            DeprecationWarning, stacklevel=2,
        )

    # amount 一直带上: 有些数据源会给停牌日补一行零成交量, 靠它才认得出来
    spec = ExecutionSpec.parse(execution)
    cols = ["adj_open", "adj_high", "adj_low", "adj_close", "adj_vwap", "amount"]
    cols += [c for c in spec.price_cols() if c not in cols]      # 上午时点价 (adj_p1000 等) 从 intraday_px 读
    px = load_adj_bar(start_date, end_date, assets=assets, columns=cols)
    names = list(factors)
    if apply_delete_flag and "delete_flag" not in names:
        names.append("delete_flag")
    if names:
        fac = load_factors(names, start_date, end_date, assets=assets)
        px = px.merge(fac, on=["asset", "date"], how="left")
    return add_execution_returns(px, execution=execution, auto_fetch=False)


# ============================================================
#  回测结果容器
# ============================================================

@dataclass
class BacktestResult:
    """回测结果容器, 封装所有回测产出"""
    
    # 组合收益率时序 (index=date, columns=[ret, intradaily_ret, overnight_ret])
    portfolio_returns: pd.DataFrame = None
    # 基准收益率时序
    benchmark_returns: pd.DataFrame = None
    # 持仓矩阵 (index=date, columns=assets, values=0/1)
    holding_matrix: pd.DataFrame = None
    # 权重矩阵 (index=date, columns=assets, values=weight)
    weight_matrix: pd.DataFrame = None
    # 每日持仓数量
    holding_counts: pd.Series = None
    # 换手率序列
    turnover: pd.Series = None 
    # 逐笔交易记录
    trade_log: pd.DataFrame = None
    # 配置参数
    config: dict = field(default_factory=dict)
    
    def summary(self, display: bool = True) -> pd.DataFrame:
        """生成绩效报告"""
        analyzer = PerformanceAnalytics(
            self.portfolio_returns,
            benchmark_returns=self.benchmark_returns
        )
        return analyzer.summary(display=display)
    
    def monthly_table(self) -> pd.DataFrame:
        """月度收益表"""
        analyzer = PerformanceAnalytics(self.portfolio_returns)
        return analyzer.monthly_return_table()
    
    def yearly_metrics(self) -> pd.DataFrame:
        """年度绩效"""
        analyzer = PerformanceAnalytics(self.portfolio_returns)
        return analyzer.yearly_metrics()
    
    def drawdown_analysis(self, top_n: int = 5) -> pd.DataFrame:
        """回撤分析"""
        analyzer = PerformanceAnalytics(self.portfolio_returns)
        return analyzer.drawdown_analysis(top_n=top_n)
    
    def bootstrap_test(self, n_samples: int = 1000) -> dict:
        """稳健性检验"""
        analyzer = PerformanceAnalytics(self.portfolio_returns)
        return analyzer.bootstrap_test(n_samples=n_samples)
    
    def distribution_test(self) -> dict:
        """分布检验"""
        analyzer = PerformanceAnalytics(self.portfolio_returns)
        return analyzer.distribution_test()
    
    def plot(self, figsize: tuple = (12, 12), path: str = None):
        """综合可视化"""
        plot_portfolio_performance(
            self.portfolio_returns,
            benchmark_returns=self.benchmark_returns,
            figsize=figsize,
            path=path,
        )

    def plot_monthly_heatmap(self, path: str = None):
        """月度热力图"""
        plot_monthly_heatmap(self.monthly_table(), path=path)

    def plot_holdings(self, path: str = None):
        """持仓分布"""
        if self.holding_counts is not None:
            plot_holding_stats(self.holding_counts, path=path)

    def plot_turnover(self, path: str = None):
        """换手率"""
        if self.turnover is not None:
            plot_turnover(self.turnover, path=path)

    def to_dataframe(self) -> pd.DataFrame:
        """将组合收益率导出为 DataFrame (便于多策略对比)"""
        return self.portfolio_returns.copy()


# ============================================================
#  核心回测引擎
# ============================================================

class PortfolioBacktestEngine:
    """
    高性能收益率驱动的多资产组合回测引擎
    
    核心流程 (全部向量化):
        1. 构建信号矩阵 (date × asset) → 0/1
        2. 处理调仓逻辑 → 持仓矩阵
        3. 计算权重矩阵
        4. 加权聚合收益率 → 组合日收益率
        5. 扣除交易成本
    
    Args:
        data: 面板数据, 必须包含以下列:
            - asset: 资产标识
            - date: 日期
            - ret: 全天收益率 (close-to-close)
            - intradaily_ret: 日内收益率 (open-to-close)
            - overnight_ret: 隔夜收益率 (prev_close-to-open)
            信号模式 (weight_col=None) 下必须包含:
            - LONG_SIG: 多头信号 (bool)
            模型头寸模式 (weight_col 指定) 下必须包含:
            - weight_col 指定的列: 模型输出的目标权重 (连续值, 纯多头 >= 0)
            可选:
            - SHORT_SIG: 空头信号 (bool, 仅信号模式使用)
            - delete_col 指定的列 (默认 delete_flag): 不可**买入** (ST/次新等),
              只挡新建仓与加仓, 不挡离场
            - rank_col 指定的列: 信号强度排名 (数值越小越优先, 仅信号模式使用)
            停牌**不需要**任何列: 面板里没有 (票, 日) 这一行就是当日不可成交。
        commission: [买入成本, 卖出成本], 默认 [COST_SIDE, COST_SIDE] (quantlib.config, 双边万2.5)
        slippage: 滑点 (单边)
        delete_col: 不可买入标记列名 (值为 1 = 当日不得新建仓/加仓, 但可以卖出)。
            dataset/base/delete_flag 就是这个口径 —— ST / 停牌过 60 天内 /
            上市 90 天内的票照样能卖, 只是不该买。列不存在时视为全部可买。
        price_col: 判定"当日有没有 bar"的价格列 (默认 adj_close)。该列为 NaN 或
            整行缺失 = 当日不可成交, 引擎据此推出每只票的可交易日历, 见模块头。
        amount_col: 成交额列 (默认 amount)。存在时, 成交额 <= 0 的行也算不可成交
            (有些数据源会给停牌日补一行零成交量)。列不存在就只看 price_col。
        calendar: 交易日历。默认取面板里出现过的全部日期 —— 全市场面板上这就是
            交易日历本身, 但只装了几十只票的面板可能推不全 (那几只恰好都停牌的
            日子会被当成非交易日), 这种场景显式传进来更稳。
        rank_col: 信号强度排名列名 (如 SignalGenerator 产出的 "signal_rank")。
            候选标的数超过持仓上限时, 按此列升序 (最优先) 截断;
            为 None 或列不存在时退化为按种子随机选择, 不再按资产代码顺序偏置。
            仅在信号模式 (weight_col=None) 下生效。
        random_seed: rank_col 缺失时用于候选随机排序的随机种子, 保证可复现。
        veto_col: 买入否决列名 (bool, 信号日对齐, 见模块头)。仅信号模式生效; None = 不否决。
        stay_col: 留仓信号列名 (bool, 信号日对齐, 见模块头 "缓冲带")。仅信号模式生效;
            None = 调仓日只留 LONG_SIG 仍为真的持仓 (原行为)。
        weight_col: 模型头寸模式开关。指定后引擎直接消费该列作为每日目标权重,
            跳过 Top-K 选股与内置加权方案 (等权/风险平价等), 详见 run() 与
            _build_target_weight_matrix()。为 None 时使用原有的信号驱动模式。
    """

    def __init__(self,
                 data: pd.DataFrame,
                 commission: List[float] = None,
                 slippage: float = 0.0,
                 asset_col: str = "asset",
                 time_col: str = "date",
                 delete_col: Optional[str] = "delete_flag",
                 rank_col: Optional[str] = None,
                 random_seed: int = 42,
                 weight_col: Optional[str] = None,
                 veto_col: Optional[str] = None,
                 execution: Union[str, ExecutionSpec] = "open2open",
                 strict: bool = True,
                 auto_fetch: bool = False,
                 stay_col: Optional[str] = None,
                 price_col: str = "adj_close",
                 amount_col: Optional[str] = "amount",
                 calendar: Optional[pd.DatetimeIndex] = None,
                 halt_col: Optional[str] = None):

        self.spec = ExecutionSpec.parse(execution)
        _warn_unfunded(self.spec)
        self.strict = strict
        if halt_col is not None:
            warnings.warn(
                "[portfolio] halt_col 已废弃: 引擎改为直接从 bar 数据推导可交易日历 "
                "(没有 bar = 当日不可成交), 不再需要外部维护停牌列。传进来的列仍会被"
                "当成额外的停牌标记叠加使用, 但建议删掉这个参数。",
                DeprecationWarning, stacklevel=2,
            )
        if auto_fetch and (ENTRY_RET not in data.columns or EXIT_RET not in data.columns):
            data = add_execution_returns(data, self.spec, asset_col, time_col)

        self.asset_col = asset_col
        self.time_col = time_col
        self.delete_col = delete_col
        self.price_col = price_col
        self.amount_col = amount_col
        self.calendar = None if calendar is None else pd.DatetimeIndex(calendar)
        # 面板自带 halt 列 (旧版 mark_halts 的产出) 时一并尊重, 与 bar 推导取"或"
        self.halt_col = halt_col if halt_col is not None else "halt"
        self.rank_col = rank_col
        self.random_seed = random_seed
        self.weight_col = weight_col
        self.veto_col = veto_col
        self.stay_col = stay_col
        if stay_col is not None and stay_col not in data.columns:
            raise KeyError(f"[portfolio] stay_col={stay_col!r} 不在面板里")
        self.REQUIRED_COLS = [asset_col, time_col, "ret"]
        self.REQUIRED_COLS.append(weight_col if weight_col is not None else "LONG_SIG")
        self.RETURN_COLS = ["ret", ENTRY_RET, EXIT_RET, "intradaily_ret", "overnight_ret"]

        if commission is None:
            commission = [COST_SIDE, COST_SIDE]

        # 验证必要列
        for col in self.REQUIRED_COLS:
            assert col in data.columns, f"数据缺少必要列: {col}"
        
        self.data = data.copy()
        self.commission_buy = commission[0]
        self.commission_sell = commission[1]
        self.slippage = slippage
        
        # 确保 SHORT_SIG 存在
        if "SHORT_SIG" not in self.data.columns:
            self.data["SHORT_SIG"] = False
        
        # 确保日期排序
        self.data[self.time_col] = pd.to_datetime(self.data[self.time_col])
        self.data = self.data.sort_values([self.asset_col, self.time_col]).reset_index(drop=True)

        # 重复的 (资产, 日期) 行会被下面所有 pivot_table 的 aggfunc="first" 静默吞掉,
        # 保留哪一行取决于排序, 结果不可复现 —— 这一定是上游 merge 出了问题, 别放过
        dup = self.data.duplicated([self.asset_col, self.time_col])
        if dup.any():
            sample = self.data.loc[dup, [self.asset_col, self.time_col]].head(3)
            msg = (f"面板有 {int(dup.sum())} 行重复的 ({self.asset_col}, {self.time_col}), "
                   f"pivot 时会被静默丢弃。前几个: "
                   f"{sample.to_dict('records')}。通常是 merge 时右表有重复键。")
            if self.strict:
                raise ValueError("[portfolio] " + msg)
            warnings.warn("[portfolio] " + msg + " strict=False, 保留第一行继续。",
                          RuntimeWarning, stacklevel=2)
            self.data = self.data[~dup].reset_index(drop=True)

        # 收益率列
        self.available_ret_cols = [c for c in self.RETURN_COLS if c in self.data.columns]

        self._check_columns()

    def _check_columns(self) -> None:
        have_entry = ENTRY_RET in self.data.columns
        have_exit = EXIT_RET in self.data.columns
        if have_entry and have_exit:
            return

        # open2open 口径下, 原版的两列就是等价的, 允许直接复用
        if self.spec.name == "open2open":
            if not have_entry and "intradaily_ret" in self.data.columns:
                self.data[ENTRY_RET] = self.data["intradaily_ret"]
                have_entry = True
            if not have_exit and "overnight_ret" in self.data.columns:
                self.data[EXIT_RET] = self.data["overnight_ret"]
                have_exit = True
            self.available_ret_cols = [c for c in self.RETURN_COLS if c in self.data.columns]
            if have_entry and have_exit:
                return

        missing = [c for c, ok in ((ENTRY_RET, have_entry), (EXIT_RET, have_exit)) if not ok]
        msg = (
            f"成交口径 [{self.spec.name}] 需要收益列 {missing}, 面板里没有。\n"
            f"  修复: panel = add_execution_returns(panel, execution='{self.spec.name}')\n"
            f"    或: panel = build_backtest_panel(start, end, factors=[...], "
            f"execution='{self.spec.name}')\n"
            f"    或: 构造引擎时传 auto_fetch=True (会自动读 dataset/base/adj_bar)\n"
            f"  原版行为是静默回退到 ret (close→close) / 0, 会把建仓日的隔夜跳空\n"
            f"  算成策略收益, 因此这里默认报错。确实要复现原版请传 strict=False。"
        )
        if self.strict:
            raise KeyError(msg)

        warnings.warn("[portfolio] " + msg, RuntimeWarning, stacklevel=3)

    # ----------------------------------------------------------
    #  可交易日历 (直接由 bar 数据推导, 不依赖任何外部停牌标记)
    # ----------------------------------------------------------
    def _build_tradability(self,
                           df: pd.DataFrame,
                           index: pd.Index,
                           columns: pd.Index,
                           rows: np.ndarray,
                           cols: np.ndarray) -> Dict[str, pd.DataFrame]:
        """从 bar 数据本身推出每只票逐日的可成交状态.

        判定只看一件事: 当日这只票有没有一根**能成交的 bar**。

            has_bar   price_col 非空 (整行缺失自然也算没有), 且 amount 列存在时
                      amount > 0; 面板若自带 halt 列 (旧版 mark_halts 的产出),
                      halt=1 一并算没有 bar
            listed    落在该票首末 bar 之间 (含两端) —— 这段之外不是停牌
            halted    listed 且没有 bar  → 真停牌, 买卖双向冻结
            delisted  末个 bar 之后       → 退市, 不可买, 且必须强制清仓
            (首个 bar 之前是未上市, 仓位本来就是 0, 不需要单独处理)

        rows / cols: df 每一行在 (index, columns) 骨架里的行列号 (_build_matrices 已算好)。

        Returns:
            dict[str, DataFrame(date × asset)]: tradable / listed / halted / delisted, 均为 bool
        """
        n_dates, n_assets = len(index), len(columns)

        # ---- 逐行判定"这一行算不算一根能成交的 bar" ----
        if self.price_col in df.columns:
            present = df[self.price_col].notna().to_numpy()
        else:
            # 没有价格列时退回"这一行存不存在", 至少停牌日的缺行还能认出来
            present = np.ones(len(df), dtype=bool)
        if self.amount_col and self.amount_col in df.columns:
            amt = pd.to_numeric(df[self.amount_col], errors="coerce").to_numpy()
            # 成交额缺失不作判断 (很多面板压根没这列的值), 只有明确 <= 0 才算停牌
            present &= ~(amt <= 0)
        if self.halt_col and self.halt_col in df.columns:
            present &= ~(df[self.halt_col].fillna(0).to_numpy().astype(float) > 0)

        has_bar = np.zeros((n_dates, n_assets), dtype=bool)
        has_bar[rows, cols] = present                 # rows / cols: df 每一行在骨架里的位置

        # ---- 每只票自己的首末行情日, 用来把"没有 bar"拆成停牌 / 未上市 / 退市 ----
        ever = has_bar.any(axis=0)
        first = np.where(ever, has_bar.argmax(axis=0), n_dates)
        # argmax 从后往前找最后一个 True
        last = np.where(ever, n_dates - 1 - has_bar[::-1].argmax(axis=0), -1)
        day = np.arange(n_dates)[:, None]

        listed = (day >= first[None, :]) & (day <= last[None, :])
        halted = listed & ~has_bar
        delisted = day > last[None, :]

        def _f(arr):
            return pd.DataFrame(arr, index=index, columns=columns)

        return {"tradable": _f(has_bar), "listed": _f(listed),
                "halted": _f(halted), "delisted": _f(delisted)}

    @staticmethod
    def _carry_over_gaps(mat: pd.DataFrame,
                         tradable: pd.DataFrame,
                         delisted: pd.DataFrame,
                         fill) -> pd.DataFrame:
        """把信号/rank/目标权重在停牌段上前向填充.

        没有 bar 的日子上信号是**未定义**, 不是 False。直接填 False 的话, T+1 移位
        会让一只复牌的票在复牌首日被判成"跌出信号"而卖掉、次日再买回来 —— 凭空多
        一轮双边换手。退市之后不再填充: 那里就该是空仓。
        """
        values, ok = mat.to_numpy(), tradable.to_numpy()
        # 每个格子往上找最近一个有 bar 的行号 (没有则 -1), 取那一行的值
        last = np.where(ok, np.arange(len(mat))[:, None], -1)
        np.maximum.accumulate(last, axis=0, out=last)
        carried = np.take_along_axis(values, np.maximum(last, 0), axis=0)
        carried = np.where((last < 0) | delisted.to_numpy(), fill, carried)
        return pd.DataFrame(carried.astype(values.dtype, copy=False), index=mat.index, columns=mat.columns)

    # ----------------------------------------------------------
    #  构建信号/收益率矩阵 (向量化)
    # ----------------------------------------------------------
    def _build_matrices(self,
                        start_date: Optional[str] = None,
                        end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        将面板数据转换为矩阵形式 (date × asset)
        
        Returns:
            dict: {
                "long_sig": 多头信号矩阵 (信号模式下才有),
                "short_sig": 空头信号矩阵 (信号模式下才有),
                "target_weight": 模型目标权重矩阵 (模型头寸模式下才有),
                "ret": 全天收益率矩阵,
                "intradaily_ret": 日内收益率矩阵 (如果存在),
                "overnight_ret": 隔夜收益率矩阵 (如果存在),
                "no_entry": 不可买入矩阵 (delete_col, 如果存在),
                "tradable"/"halted"/"delisted": 由 bar 数据推导的可交易日历,
            }
        """
        df = self.data            # 只读不改, 不拷贝 (千万行面板拷一次要好几秒)

        # 日期过滤 (显式转 Timestamp: 面板是 datetime64, 传进来的常是 "20200101")
        if start_date is not None:
            df = df[df[self.time_col] >= pd.Timestamp(start_date)]
        if end_date is not None:
            df = df[df[self.time_col] <= pd.Timestamp(end_date)]
        if df.empty:
            raise ValueError(f"[portfolio] 区间 {start_date} → {end_date} 内没有任何数据")

        # ---- 所有矩阵共用的 (date × asset) 骨架 ----
        index = pd.Index(sorted(df[self.time_col].unique()), name=self.time_col)
        if self.calendar is not None:
            # 显式日历与面板日期取并集, 再截到面板区间: 少了会漏掉"全池齐停"的日子,
            # 多了 (非交易日) 会凭空造出停牌
            index = pd.Index(
                sorted(self.calendar.union(index)), name=self.time_col)
            index = index[(index >= df[self.time_col].min()) &
                          (index <= df[self.time_col].max())]
        columns = pd.Index(sorted(df[self.asset_col].unique()), name=self.asset_col)

        # 长表每一行在骨架里的 (行, 列) 只定位一次, 各列直接按位置写进稠密矩阵。
        # (资产, 日期) 的唯一性已在 __init__ 里保证, 所以与逐列 pivot_table(aggfunc="first")
        # 结果相同, 但省掉了每列一次的分组: 800 万行 × 10 列从 ~45s 降到 ~2s。
        rows = index.get_indexer(df[self.time_col])
        cols = columns.get_indexer(df[self.asset_col])
        shape = (len(index), len(columns))

        def to_matrix(col: str, fill, dtype=None) -> pd.DataFrame:
            """面板的一列 → (date × asset) 矩阵; 面板里没有的格子与缺失值都填 fill.

            dtype=None 用于数值列: 浮点列保留自己的精度, 其它转 float64; 给了 dtype (bool / int)
            就先把缺失值换成 fill 再转。
            """
            v = df[col].to_numpy()
            if dtype is None:
                if v.dtype.kind != "f":
                    v = v.astype("float64")
                v = np.where(np.isnan(v), fill, v)
            elif v.dtype != dtype:
                v = np.where(pd.isna(v), fill, v).astype(dtype)
            mat = np.full(shape, fill, dtype=v.dtype)
            mat[rows, cols] = v
            return pd.DataFrame(mat, index=index, columns=columns)

        matrices = {}

        # 信号矩阵 (仅信号模式需要; 模型头寸模式下 LONG_SIG 不是必需列, 不做假设性透传)
        if "LONG_SIG" in df.columns:
            matrices["long_sig"] = to_matrix("LONG_SIG", False, bool)
            matrices["short_sig"] = to_matrix("SHORT_SIG", False, bool)
            if self.stay_col is not None:
                matrices["stay_sig"] = to_matrix(self.stay_col, False, bool)

        # 收益率矩阵 (没有 bar 的格子记 0)
        for ret_col in self.available_ret_cols:
            matrices[ret_col] = to_matrix(ret_col, 0.0)

        # 不可买入 (delete_col) 与不可成交 (bar 缺失) 是两回事, 各自独立 ——
        # 详见模块头 "可交易性"。前者是一列标志, 后者不需要任何列。
        if self.delete_col is not None and self.delete_col in df.columns:
            matrices["no_entry"] = to_matrix(self.delete_col, 0, int)

        # 买入否决 (信号日对齐, 与信号一起在 _build_holding_matrix 里延迟一期)
        if self.veto_col is not None and self.veto_col in df.columns:
            matrices["veto"] = to_matrix(self.veto_col, False, bool)

        # 信号强度排名矩阵 (数值越小越优先; 缺失值填 inf, 避免被误判为最优)
        if self.rank_col is not None and self.rank_col in df.columns:
            matrices["rank"] = to_matrix(self.rank_col, np.inf)

        # 模型目标权重矩阵 (模型头寸模式); 缺失值填 0 = 不持有该标的
        if self.weight_col is not None and self.weight_col in df.columns:
            matrices["target_weight"] = to_matrix(self.weight_col, 0.0)

        # ---- 可交易日历: 从 bar 数据推 (见模块头), 不依赖任何外部停牌列 ----
        matrices.update(self._build_tradability(df, index, columns, rows, cols))
        tradable, delisted = matrices["tradable"], matrices["delisted"]

        # 停牌日上信号/rank/目标权重是未定义而非 0, 沿时间轴补齐, 否则复牌首日
        # 会被误判成"跌出信号"而白跑一轮换手 (见 _carry_over_gaps)
        for key, fill in (("long_sig", False), ("short_sig", False), ("stay_sig", False),
                          ("rank", np.inf), ("target_weight", 0.0)):
            if key in matrices:
                matrices[key] = self._carry_over_gaps(
                    matrices[key], tradable, delisted, fill)
        # 退市之后不该再有买入信号
        for key in ("long_sig", "short_sig", "stay_sig"):
            if key in matrices:
                matrices[key] = matrices[key] & ~delisted

        return matrices
    
    # ----------------------------------------------------------
    #  持仓逻辑 (向量化)
    # ----------------------------------------------------------
    def _build_holding_matrix(self,
                              matrices: Dict[str, pd.DataFrame],
                              max_holdings: int = 50,
                              rebalance_freq: int = 1,
                              gap_filter: Optional[Tuple[float, float]] = None,
                              holding_periods: Optional[int] = None,
                              candidates: str = "daily") -> pd.DataFrame:
        """
        基于信号矩阵构建持仓矩阵

        处理逻辑:
            1. 信号延迟一期 (T日收盘信号 → T+1日开盘交易)
            2. 可选: 隔夜收益过滤
            3. 最大持仓限制: 候选超出限额时按 rank_col 信号强度优先截断,
               未提供 rank_col 时退化为按种子随机选择 (不再按资产代码顺序偏置)
            4. 调仓日: 强制卖出跌出多头信号的持仓 (非调仓日只机会性补仓, 不强制卖出);
               有留仓信号 (stay_col) 时, 只卖出多头信号与留仓信号都不满足的持仓
            5. 可选: 最大持有期限
            6. 停牌 (当日没有 bar) 的持仓冻结, 不因触发任何卖出条件被强制平仓;
               ST/次新 (delete_flag=1) 只是不能买, 该卖照卖;
               退市 (末个 bar 之后) 强制清仓, 不冻结

        Returns:
            holding_matrix: DataFrame (date × asset), values = 0/1
        """
        long_sig = matrices["long_sig"]
        short_sig = matrices["short_sig"]
        stay_sig = matrices.get("stay_sig")

        if candidates == "rebalance":
            # 名单只在调仓日更新: 调仓成交日 t (第 0, f, 2f ... 天) 用的是 t−1 收盘的信号, 所以名单在第
            # f−1, 2f−1 ... 天更新; 另在第 0 天建一次初始名单 (第 1 天建仓)。之后把这份名单当买入信号走
            # 原有流程 —— 留仓条件已经折进名单里了, 不再单独用 stay。
            day = np.arange(len(long_sig))
            update = (day == 0) | (day % rebalance_freq == rebalance_freq - 1)
            enter_m = long_sig.to_numpy()
            listed = roll_target_list(
                enter_m, enter_m if stay_sig is None else (stay_sig.to_numpy() | enter_m), update,
                matrices["rank"].to_numpy() if "rank" in matrices else None,
                max_holdings if "rank" in matrices else None,
            )
            long_sig = pd.DataFrame(listed, index=long_sig.index, columns=long_sig.columns)
            stay_sig = None

        dates = long_sig.index.values
        assets = long_sig.columns.values
        n_dates = len(dates)
        n_assets = len(assets)

        # 信号延迟一期: T日信号 → T+1日执行
        long_sig_shifted = long_sig.shift(1, fill_value=False)
        short_sig_shifted = short_sig.shift(1, fill_value=False)

        # 隔夜收益过滤
        if gap_filter is not None and "overnight_ret" in matrices:
            night = matrices["overnight_ret"]
            gap_mask = (night >= gap_filter[0]) & (night <= gap_filter[1])
            long_sig_shifted = long_sig_shifted & gap_mask

        # 可交易性: 买入侧要同时满足"当日有 bar"与"可买"; 卖出侧只有停牌才拦得住 ——
        # ST 股照样卖得掉, 拿它冻结持仓会造出永远清不掉的僵尸仓位 (见模块头)
        halted_arr = matrices["halted"].values
        delisted_arr = matrices["delisted"].values
        can_enter = matrices["tradable"].values.copy()
        if "no_entry" in matrices:
            can_enter = can_enter & (matrices["no_entry"] == 0).values.astype(bool)
        long_sig_shifted = long_sig_shifted & pd.DataFrame(
            can_enter, index=long_sig_shifted.index, columns=long_sig_shifted.columns)

        # 调仓日的留仓条件: 默认 = 买入条件 (跌出 LONG_SIG 就卖); 有留仓信号时放宽成 "留仓信号 或 买入信号"。
        # 留仓信号与买入信号走同一套约束 (延迟一期 / gap / 可买), 所以 stay_col="LONG_SIG" 与不传等价
        keep_arr = long_sig_shifted.to_numpy()
        if stay_sig is not None:
            stay = stay_sig.shift(1, fill_value=False).to_numpy() & can_enter
            if gap_filter is not None and "overnight_ret" in matrices:
                stay = stay & gap_mask.to_numpy()
            keep_arr = keep_arr | stay

        # 买入否决: 与信号同步延迟一期, 只用在下面的 buy_candidates 上 (不进 long_arr,
        # 否则持仓会在调仓日因"跌出信号"被卖掉)
        if "veto" in matrices:
            veto_arr = matrices["veto"].shift(1, fill_value=False).to_numpy()
        else:
            veto_arr = None

        # 信号强度排名 (数值越小越优先), 与信号同步延迟一期, 避免用到未来排名
        if "rank" in matrices:
            rank_arr = matrices["rank"].shift(1).fillna(np.inf).values
        else:
            rank_arr = None
        rng = np.random.default_rng(self.random_seed)

        # ---- 构建持仓矩阵 (需要逐日处理调仓逻辑) ----
        # 使用 numpy 加速
        long_arr = long_sig_shifted.values.astype(bool)
        short_arr = short_sig_shifted.values.astype(bool)
        holding = np.zeros((n_dates, n_assets), dtype=np.float64)
        holding_age = np.zeros((n_dates, n_assets), dtype=np.int32)  # 持有天数

        # 确定调仓日
        rebalance_mask = np.zeros(n_dates, dtype=bool)
        rebalance_mask[::rebalance_freq] = True

        for t in range(1, n_dates):
            prev_holding = holding[t - 1].copy()
            is_rebalance_day = rebalance_mask[t]

            # 1. 卖出逻辑: 空头信号 / 持有到期 / (仅调仓日) 跌出多头信号
            #    三者统一汇总为一个卖出掩码, 再整体按"能不能成交"过滤 ——
            #    只有停牌的持仓当日冻结, 不因触发卖出条件被强制平仓
            sell_mask = np.zeros(n_assets, dtype=bool)
            sell_mask |= (short_arr[t] & (prev_holding > 0))
            if holding_periods is not None:
                sell_mask |= (holding_age[t - 1] >= holding_periods) & (prev_holding > 0)
            if is_rebalance_day:
                sell_mask |= (~keep_arr[t] & (prev_holding > 0))
            sell_mask &= ~halted_arr[t]
            # 退市: 末个 bar 之后强制清仓 —— 冻结的话会永远卡在组合里
            sell_mask |= (delisted_arr[t] & (prev_holding > 0))

            current_holding = prev_holding.copy()
            current_holding[sell_mask] = 0
            still_holding = current_holding > 0

            # 2. 买入逻辑 (调仓日/非调仓日一致: 空缺槽位均可机会性买入补齐;
            #    两者差异仅在于上面调仓日会强制卖出跌出信号的标的, 从而腾出槽位)
            buy_candidates = long_arr[t] & (~still_holding)
            if veto_arr is not None:
                buy_candidates &= ~veto_arr[t]
            current_count = int(still_holding.sum())
            if current_count < max_holdings:
                slots = max_holdings - current_count
                candidate_indices = np.where(buy_candidates)[0]
                if len(candidate_indices) > slots:
                    if rank_arr is not None:
                        cand_ranks = rank_arr[t][candidate_indices]
                        order = np.argsort(cand_ranks, kind="stable")
                        candidate_indices = candidate_indices[order][:slots]
                    else:
                        rng.shuffle(candidate_indices)
                        candidate_indices = candidate_indices[:slots]
                current_holding[candidate_indices] = 1

            holding[t] = current_holding

            # 更新持有天数
            holding_age[t] = np.where(holding[t] > 0, holding_age[t - 1] + 1, 0)

        holding_df = pd.DataFrame(holding, index=dates, columns=assets)
        return holding_df

    # ----------------------------------------------------------
    #  模型头寸模式: 直接消费目标权重 (替代 _build_holding_matrix + _build_weight_matrix)
    # ----------------------------------------------------------
    def _build_target_weight_matrix(self,
                                    matrices: Dict[str, pd.DataFrame],
                                    gap_filter: Optional[Tuple[float, float]] = None,
                                    max_gross_exposure: Optional[float] = 1.0
                                    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        模型头寸模式: 将 weight_col 指定的目标权重直接转换为可执行的权重矩阵,
        不经过 Top-K 选股或内置加权方案 —— 模型的输出即目标仓位。

        处理逻辑 (与信号模式共享同样的执行纪律, 只是作用对象从 0/1 信号换成连续权重):
            1. 信号延迟一期 (T日收盘决定的目标头寸 → T+1日开盘执行), 避免用到未来数据
            2. 纯多头: 负权重截断为 0
            3. 只能维持/减仓、不能新增/加仓的三种情形 (语义与信号模式一致): 隔夜 gap
               超出 gap_filter 范围、delete_flag=1 (ST/次新等不该买的票)、当日没有 bar
            4. 停牌 (首末 bar 之间缺 bar) 的标的当日冻结在前一日实际权重, 完全不执行
               目标头寸的变化。只有这一条会挡住卖出 —— delete_flag 不挡, 否则买入后
               被 ST 的票永远清不掉; 退市 (末个 bar 之后) 也不挡, 直接强制清仓
            5. 可选: 总仓位上限 max_gross_exposure —— 当日权重之和超出上限时按比例缩小,
               不会像 Top-K 模式一样强制归一化到 100% 仓位 (模型允许空仓/低仓位是有意为之的仓位控制)

        Returns:
            (weight_matrix, holding_matrix): 均为 DataFrame (date × asset);
            holding_matrix 由 weight_matrix > 0 派生, 仅供下游买入日/持有日/卖出日的收益归属判断使用。
        """
        target = matrices["target_weight"]
        dates = target.index.values
        assets = target.columns.values
        n_dates = len(dates)
        n_assets = len(assets)

        # 信号延迟一期: T日目标头寸 → T+1日执行; 纯多头: 负权重截断为 0
        target_arr = target.shift(1).fillna(0.0).clip(lower=0.0).values

        # 停牌 (当日没有 bar): 权重冻结在前一日实际值 (既加不了仓也减不了仓)
        halted_arr = matrices["halted"].values
        delisted_arr = matrices["delisted"].values
        # 不可买入 (ST/次新) 或当日没有 bar: 只挡加仓, 不挡减仓 —— 与 gap_filter 同语义
        can_enter = matrices["tradable"].values.copy()
        if "no_entry" in matrices:
            can_enter = can_enter & (matrices["no_entry"] == 0).values.astype(bool)

        # 隔夜收益过滤: gap 超出范围时只允许维持/减仓, 不允许新增/加仓
        if gap_filter is not None and "overnight_ret" in matrices:
            night = matrices["overnight_ret"].values
            gap_ok = (night >= gap_filter[0]) & (night <= gap_filter[1])
        else:
            gap_ok = np.ones((n_dates, n_assets), dtype=bool)

        weight = np.zeros((n_dates, n_assets), dtype=np.float64)
        for t in range(1, n_dates):
            prev_w = weight[t - 1]
            want = target_arr[t]

            # gap 超出范围 / 不该买的票: 取目标与前一日权重的较小值, 即只能维持/减仓
            want = np.where(gap_ok[t] & can_enter[t], want, np.minimum(want, prev_w))

            # 停牌: 冻结在前一日实际权重, 完全不响应目标头寸变化
            day_w = np.where(halted_arr[t], prev_w, want)
            # 退市: 强制清仓 (不冻结, 否则永远卡在组合里)
            day_w = np.where(delisted_arr[t], 0.0, day_w)

            # 总仓位上限: 超出时按比例缩小 (不会把"有意不满仓"拉回满仓)
            gross = day_w.sum()
            if max_gross_exposure is not None and gross > max_gross_exposure > 0:
                day_w = day_w * (max_gross_exposure / gross)

            weight[t] = day_w

        weight_matrix = pd.DataFrame(weight, index=dates, columns=assets)
        holding_matrix = (weight_matrix > 1e-10).astype(float)
        return weight_matrix, holding_matrix

    # ----------------------------------------------------------
    #  权重分配 (向量化)
    # ----------------------------------------------------------
    def _build_weight_matrix(self,
                             holding_matrix: pd.DataFrame,
                             matrices: Dict[str, pd.DataFrame],
                             weighting: str = "equal",
                             weight_lookback: int = 60,
                             rebalance_freq: int = 1,
                             custom_weight_func: Optional[Callable] = None) -> pd.DataFrame:
        """
        基于持仓矩阵计算权重矩阵

        Args:
            weighting: 权重方案
                - "equal": 等权
                - "inverse_volatility": 波动率倒数
                - "risk_parity": 风险平价
                - "minimum_variance": 最小方差
                - "momentum": 动量加权
                - "max_diversification": 最大分散化
                - "custom": 自定义
            rebalance_freq: 权重重新计算的调仓周期; 非 equal 方案下, 仅在
                (a) 持仓标的集合较前一日发生变化, 或 (b) 到达调仓日 时才会
                重新求解权重, 其余交易日沿用上一次的权重, 避免权重在两次调仓
                之间随每日循环悄悄漂移, 同时大幅减少 risk_parity 等迭代算法
                的重复计算

        Returns:
            weight_matrix: DataFrame (date × asset), 每行权重之和 = 1
        """
        from quantlib.backtest.weighting import WeightingScheme as WS

        dates = holding_matrix.index
        assets = holding_matrix.columns
        weight_matrix = pd.DataFrame(0.0, index=dates, columns=assets)

        returns_matrix = matrices["ret"]

        if weighting == "equal":
            # 等权: 直接向量化
            counts = holding_matrix.sum(axis=1).replace(0, np.nan)
            weight_matrix = holding_matrix.div(counts, axis=0).fillna(0)
        else:
            # 持仓集合较前一日的变化情况 (向量化算好, 循环内直接查表)
            n_dates = len(dates)
            composition_changed = (
                holding_matrix.ne(holding_matrix.shift(1).fillna(0)).any(axis=1).values
            )
            rebalance_mask = np.zeros(n_dates, dtype=bool)
            rebalance_mask[::rebalance_freq] = True

            last_key = None
            last_weights = None
            # 逐格 weight_matrix.loc[dt, asset] = w 在 pandas 里很慢 (占这条路径七成耗时),
            # 先写 numpy 数组, 循环结束再包回 DataFrame
            w_arr = np.zeros((n_dates, len(assets)), dtype=np.float64)
            col_pos = {a: j for j, a in enumerate(assets)}
            held_arr = holding_matrix.values > 0

            for i in range(n_dates):
                held_assets = assets[held_arr[i]].tolist()

                if len(held_assets) == 0:
                    last_key, last_weights = None, None
                    continue

                should_recompute = (
                    last_weights is None
                    or composition_changed[i]
                    or rebalance_mask[i]
                    or set(held_assets) != last_key
                )

                if should_recompute:
                    # 获取历史收益率
                    lookback_start = max(0, i - weight_lookback)
                    hist_rets = returns_matrix.iloc[lookback_start:i][held_assets]

                    if len(hist_rets) < 5:
                        # 数据不足, 使用等权
                        w = WS.equal_weight(held_assets)
                    elif weighting == "inverse_volatility":
                        w = WS.inverse_volatility(hist_rets, lookback=len(hist_rets))
                    elif weighting == "risk_parity":
                        w = WS.risk_parity(hist_rets, lookback=len(hist_rets))
                    elif weighting == "minimum_variance":
                        w = WS.minimum_variance(hist_rets, lookback=len(hist_rets))
                    elif weighting == "momentum":
                        w = WS.momentum_weight(hist_rets, lookback=min(20, len(hist_rets)))
                    elif weighting == "max_diversification":
                        w = WS.max_diversification(hist_rets, lookback=len(hist_rets))
                    elif weighting == "custom" and custom_weight_func is not None:
                        w = WS.custom_weight(held_assets, custom_weight_func, hist_rets)
                    else:
                        w = WS.equal_weight(held_assets)

                    last_key, last_weights = set(held_assets), w
                else:
                    w = last_weights

                for asset, weight in w.items():
                    j = col_pos.get(asset)
                    if j is not None:
                        w_arr[i, j] = weight

            weight_matrix = pd.DataFrame(w_arr, index=dates, columns=assets)
            # 归一化
            row_sums = weight_matrix.sum(axis=1).replace(0, np.nan)
            weight_matrix = weight_matrix.div(row_sums, axis=0).fillna(0)

        return weight_matrix
    
    # ----------------------------------------------------------
    #  交易成本计算 (向量化) — 优化版
    # ----------------------------------------------------------
    def _compute_costs(self, 
                       holding_matrix: pd.DataFrame,
                       weight_matrix: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.DataFrame]:
        """
        计算交易成本和换手率 (全向量化, 无循环)
        
        Returns:
            cost_series: 每日交易成本 (占组合比例)
            turnover_series: 每日换手率
            trade_log: 交易记录
        """
        # 权重变化 = 换手
        weight_diff = weight_matrix.diff().fillna(weight_matrix.iloc[0:1])
        
        # 买入 (权重增加) 和 卖出 (权重减少)
        buys = weight_diff.clip(lower=0)
        sells = weight_diff.clip(upper=0).abs()
        
        # 成本
        buy_cost = buys.sum(axis=1) * (self.commission_buy + self.slippage)
        sell_cost = sells.sum(axis=1) * (self.commission_sell + self.slippage)
        total_cost = buy_cost + sell_cost
        
        # 换手率 (单边)
        turnover = (buys.sum(axis=1) + sells.sum(axis=1)) / 2
        
        # 交易记录 — 向量化构建 (避免双重循环)
        buy_stack = buys.stack()
        buy_stack = buy_stack[buy_stack > 1e-10]
        sell_stack = sells.stack()
        sell_stack = sell_stack[sell_stack > 1e-10]
        
        trade_records = []
        if len(buy_stack) > 0:
            buy_df = buy_stack.reset_index()
            buy_df.columns = [self.time_col, self.asset_col, "weight_change"]
            buy_df["action"] = "BUY"
            trade_records.append(buy_df)
        if len(sell_stack) > 0:
            sell_df = sell_stack.reset_index()
            sell_df.columns = [self.time_col, self.asset_col, "weight_change"]
            sell_df["weight_change"] = -sell_df["weight_change"]
            sell_df["action"] = "SELL"
            trade_records.append(sell_df)
        
        if trade_records:
            trade_log = pd.concat(trade_records, ignore_index=True).sort_values(
                [self.time_col, self.asset_col]).reset_index(drop=True)
            trade_log = trade_log[[self.time_col, self.asset_col, "action", "weight_change"]]
        else:
            trade_log = pd.DataFrame(columns=[self.time_col, self.asset_col, "action", "weight_change"])
        
        return total_cost, turnover, trade_log
    
    # ----------------------------------------------------------
    #  组合收益率聚合 (向量化) — 修正收益率归属
    # ----------------------------------------------------------
    def _aggregate_returns(self,
                           weight_matrix: pd.DataFrame,
                           matrices: Dict[str, pd.DataFrame],
                           cost_series: pd.Series) -> pd.DataFrame:
        """
        加权聚合组合收益率, 按"这部分仓位当天实际暴露在哪一段行情上"拆三块.

        对每只票, 记前一日权重 w0 = weight(t-1), 当日权重 w1 = weight(t):

            min(w0, w1)          全天持有的那部分  → ret       (昨收 → 今收)
            max(w1 - w0, 0)      当日加仓的那部分  → entry_ret (建仓价 → 今收)
            max(w0 - w1, 0)      当日减仓的那部分  → exit_ret  (昨收 → 平仓价)

        整建仓 (w0=0) / 整清仓 (w1=0) 只是这个公式的特例, 结果与旧版逐日
        is_entry / is_hold / is_exit 分支完全一致。旧版只认"有没有持仓"这个 0/1
        状态, 于是**权重变了但仓位没清空**的情形 (等权组合成分数变化、模型头寸
        逐日微调) 会被整段按 ret 记账 —— 加仓的那部分凭空多赚一段隔夜跳空。
        合成面板上日频全换手的策略实测 120 天差 0.3%, 换成这里的分段口径后
        与逐股逐股数的参考实现基本对齐。

        Returns:
            portfolio_returns: DataFrame (index=date, columns=[ret, intradaily_ret, overnight_ret])
        """
        idx, cols = weight_matrix.index, weight_matrix.columns

        def _m(name: str, default: float = 0.0) -> pd.DataFrame:
            mat = matrices.get(name)
            if mat is None:
                return pd.DataFrame(default, index=idx, columns=cols)
            return mat.reindex(index=idx, columns=cols).fillna(default)

        ret_m = _m("ret")
        # 非 strict 且列缺失时的回退, 与原版保持一致 (entry→ret, exit→0)
        entry_m = _m(ENTRY_RET) if ENTRY_RET in matrices else (
            _m("intradaily_ret") if "intradaily_ret" in matrices else ret_m
        )
        exit_m = _m(EXIT_RET) if EXIT_RET in matrices else (
            _m("overnight_ret") if "overnight_ret" in matrices else
            pd.DataFrame(0.0, index=idx, columns=cols)
        )

        w1 = weight_matrix
        w0 = weight_matrix.shift(1).fillna(0.0)
        held_through = np.minimum(w0, w1)
        bought = (w1 - w0).clip(lower=0.0)
        sold = (w0 - w1).clip(lower=0.0)

        portfolio_ret = (
            (held_through * ret_m).sum(axis=1)
            + (bought * entry_m).sum(axis=1)
            + (sold * exit_m).sum(axis=1)
            - cost_series
        )

        # 报表用的收益分解 (日内/隔夜); entry_ret/exit_ret 是逐股口径,
        # 聚到组合层面没有意义, 不往外带
        result = {"ret": portfolio_ret}
        for c in ("intradaily_ret", "overnight_ret"):
            if c in self.available_ret_cols:
                result[c] = (weight_matrix * _m(c)).sum(axis=1)
        return pd.DataFrame(result)

    
    # ----------------------------------------------------------
    #  基准收益率
    # ----------------------------------------------------------
    def _compute_benchmark(self, 
                           matrices: Dict[str, pd.DataFrame],
                           benchmark: str = "equal_weight") -> pd.DataFrame:
        """
        计算基准收益率 (面板内等权)

        只对**当日已上市未退市**的票取均值。收益矩阵里未上市/已退市的格子被填成 0,
        直接 mean 会把它们当成"当天收益为 0 的成分股"算进去, 把基准往 0 拉:
        一个 4 只票、其中 1 只中途上市的合成面板, 40 天下来基准净值就差了 2.4pp。
        停牌日仍然算成分 (收益 0), 因为持有人当天确实是 0 收益。

        Args:
            benchmark:
                - "equal_weight": 全资产等权 (1/N 组合)
                - "mean": 截面均值
        """
        listed = matrices.get("listed")
        result = {}
        for ret_col in ("ret", "intradaily_ret", "overnight_ret"):
            if ret_col not in matrices:
                continue
            # 收益矩阵沿用价格列的 float32; 几千只票求均值按 float64 算, 免得结果随矩阵内存布局差在 1e-9
            ret_matrix = matrices[ret_col].astype("float64")
            if listed is not None:
                ret_matrix = ret_matrix.where(listed)
            result[ret_col] = ret_matrix.mean(axis=1).fillna(0.0)

        return pd.DataFrame(result)
    
    # ----------------------------------------------------------
    #  主运行接口
    # ----------------------------------------------------------
    def run(self,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            max_holdings: int = 50,
            rebalance_freq: int = 1,
            holding_periods: Optional[int] = None,
            weighting: str = "equal",
            weight_lookback: int = 60,
            gap_filter: Optional[Tuple[float, float]] = (-0.03, 0.03),
            benchmark: str = "equal_weight",
            custom_weight_func: Optional[Callable] = None,
            max_gross_exposure: Optional[float] = 1.0,
            verbose: bool = True,
            candidates: str = "daily") -> BacktestResult:
        """
        运行回测

        模型头寸模式 (构造引擎时指定了 weight_col) 下, max_holdings / rebalance_freq /
        holding_periods / weighting / weight_lookback / custom_weight_func 均不生效——
        持仓与权重完全由 weight_col 的目标权重决定, 详见 _build_target_weight_matrix()。

        Args:
            start_date: 回测开始日期 (str, yyyymmdd)
            end_date: 回测结束日期
            max_holdings: 最大持仓数量 (仅信号模式)
            rebalance_freq: 调仓频率 (交易日, 仅信号模式)
            holding_periods: 最大持有期限 (到期自动卖出), None=不限 (仅信号模式)
            weighting: 权重方案 (仅信号模式)
                ["equal", "inverse_volatility", "risk_parity",
                 "minimum_variance", "momentum", "max_diversification", "custom"]
            weight_lookback: 权重计算回看窗口 (仅信号模式)
            gap_filter: 隔夜收益率过滤区间, None=不过滤。两种模式语义一致: 只阻止
                新增/加仓, 不阻止离场/减仓
            benchmark: 基准类型 ["equal_weight"]
            custom_weight_func: 自定义权重函数 (仅信号模式)
            candidates: 两次调仓之间买不买新票 (仅信号模式, 见模块头): "daily" 非调仓日用当天信号补空位
                (默认, 原行为); "rebalance" 名单只在调仓日更新, 期间不引入名单外的票
            max_gross_exposure: 总仓位上限, None=不限制 (仅模型头寸模式; 用于防止
                模型输出的权重之和超过 100%, 不会因此强行拉满本就有意的低仓位)
            verbose: 是否输出信息

        Returns:
            BacktestResult: 回测结果对象
        """
        # gap_filter 只有在 overnight_ret 存在时才生效 —— 面板没这列时旧版会静默
        # 不过滤, 改变的是持仓而不只是记账, 所以这里显式拦一道。
        if gap_filter is not None and "overnight_ret" not in self.data.columns:
            msg = ("gap_filter 已设置, 但面板没有 overnight_ret 列 —— 过滤会被静默跳过。"
                   "用 add_execution_returns() / build_backtest_panel() 补上, "
                   "或显式传 gap_filter=None。")
            if self.strict:
                raise KeyError("[portfolio] " + msg)
            warnings.warn("[portfolio] " + msg, RuntimeWarning, stacklevel=2)

        if candidates not in ("daily", "rebalance"):
            raise ValueError(f"candidates 只能是 daily / rebalance, 收到 {candidates!r}")

        if verbose:
            print(f"[成交口径] {self.spec.describe()}")
            print(f"           买入日 {self.spec.entry_price} → close | "
                  f"持有日 close → close | 卖出日 close → {self.spec.exit_price}")

        model_mode = self.weight_col is not None

        if verbose:
            print("=" * 60)
            print("  收益率驱动多资产组合回测引擎")
            print("=" * 60)
            print(f"  回测区间: {start_date or '最早'} → {end_date or '最晚'}")
            if model_mode:
                print(f"  模式: 模型头寸 (weight_col={self.weight_col})")
                print(f"  总仓位上限: {max_gross_exposure if max_gross_exposure is not None else '不限制'}")
            else:
                print(f"  模式: 信号驱动")
                print(f"  最大持仓: {max_holdings}")
                print(f"  调仓频率: 每 {rebalance_freq} 个交易日"
                      + (f" (缓冲带: 留仓信号 {self.stay_col})" if self.stay_col else ""))
                print(f"  权重方案: {weighting}")
            print(f"  交易成本: 买入 {self.commission_buy*100:.2f}% / 卖出 {self.commission_sell*100:.2f}%")
            if self.slippage > 0:
                print(f"  滑点: {self.slippage*100:.2f}%")
            print("=" * 60)

        # Step 1: 构建矩阵
        if verbose:
            print("[1/5] 构建信号/权重与收益率矩阵...")
        matrices = self._build_matrices(start_date, end_date)

        if model_mode:
            # Step 2-3: 模型头寸模式, 直接消费目标权重, 跳过选股与内置加权方案
            if verbose:
                print("[2-3/5] 处理模型目标头寸 (T+1 延迟执行 + 可交易性冻结)...")
            weight_matrix, holding_matrix = self._build_target_weight_matrix(
                matrices=matrices,
                gap_filter=gap_filter,
                max_gross_exposure=max_gross_exposure,
            )
        else:
            # Step 2: 构建持仓矩阵
            if verbose:
                print("[2/5] 构建持仓矩阵...")
            holding_matrix = self._build_holding_matrix(
                matrices=matrices,
                max_holdings=max_holdings,
                rebalance_freq=rebalance_freq,
                gap_filter=gap_filter,
                holding_periods=holding_periods,
                candidates=candidates,
            )

            # Step 3: 计算权重矩阵
            if verbose:
                print("[3/5] 计算权重矩阵...")
            weight_matrix = self._build_weight_matrix(
                holding_matrix=holding_matrix,
                matrices=matrices,
                weighting=weighting,
                weight_lookback=weight_lookback,
                rebalance_freq=rebalance_freq,
                custom_weight_func=custom_weight_func,
            )

        # Step 4: 计算交易成本
        if verbose:
            print("[4/5] 计算交易成本与换手率...")
        cost_series, turnover_series, trade_log = self._compute_costs(
            holding_matrix, weight_matrix
        )

        # Step 5: 聚合组合收益率
        if verbose:
            print("[5/5] 聚合组合收益率...")
        portfolio_returns = self._aggregate_returns(
            weight_matrix, matrices, cost_series
        )

        # 基准收益率
        benchmark_returns = self._compute_benchmark(matrices, benchmark)

        # 持仓统计
        holding_counts = holding_matrix.sum(axis=1)

        # 构建结果
        config = {
            "mode": "model_weight" if model_mode else "signal",
            "start_date": start_date,
            "end_date": end_date,
            "commission": [self.commission_buy, self.commission_sell],
            "slippage": self.slippage,
            "gap_filter": gap_filter,
        }
        if model_mode:
            config["weight_col"] = self.weight_col
            config["max_gross_exposure"] = max_gross_exposure
        else:
            config.update({
                "stay_col": self.stay_col,
                "candidates": candidates,
                "max_holdings": max_holdings,
                "rebalance_freq": rebalance_freq,
                "holding_periods": holding_periods,
                "weighting": weighting,
            })

        result = BacktestResult(
            portfolio_returns=portfolio_returns,
            benchmark_returns=benchmark_returns,
            holding_matrix=holding_matrix,
            weight_matrix=weight_matrix,
            holding_counts=holding_counts,
            turnover=turnover_series,
            trade_log=trade_log,
            config=config,
        )

        if verbose:
            print("\n回测完成！调用 result.summary() 查看绩效报告")
            print("           调用 result.plot() 查看可视化图表")
            print("=" * 60)

        return result


# ============================================================
#  便捷函数
# ============================================================

def factor_backtest(data: pd.DataFrame,
                    factor_col: str,
                    k: int = 50,
                    ascending: bool = False,
                    rebalance_freq: int = 5,
                    weighting: str = "equal",
                    commission: List[float] = None,
                    start_date: str = None,
                    end_date: str = None,
                    verbose: bool = True,
                    asset_col: str = "asset",
                    date_col: str = "date",
                    delete_col: Optional[str] = "delete_flag",
                    calendar: Optional[pd.DatetimeIndex] = None,
                    execution: Union[str, ExecutionSpec] = "open2open",
                    strict: bool = True,
                    auto_fetch: bool = True,
                    buffer: Optional[int] = None,
                    **run_kwargs) -> BacktestResult:
    """
    快速回测: 一行代码完成因子 → 信号 → 回测 → 报告
    
    Args:
        data: 面板数据, 需包含 asset, date, ret, factor_col
        factor_col: 因子列名
        k: 选股数量
        buffer: 缓冲带宽度 (>= k)。给了就是 "排名进前 k 才买, 已持有的只要还在前 buffer 名就留着",
            用来压换手; None = 普通 Top-K (调仓日跌出前 k 就卖)。调仓仍由 rebalance_freq 决定。
        ascending: 因子方向 (True=越小越好)
        rebalance_freq: 调仓频率
        weighting: 权重方案
        commission: 交易成本
        execution: 成交口径 (见 EXECUTIONS), 默认 open2open
        calendar: 交易日历, 见 PortfolioBacktestEngine。面板只装少量票时建议传
        strict: 缺 entry_ret/exit_ret/overnight_ret 时报错而不是静默回退
        auto_fetch: 面板缺收益列时自动从 dataset/base/adj_bar 生成
        **run_kwargs: 透传给 engine.run(), 如 gap_filter / max_gross_exposure / benchmark

    Note:
        停牌不需要任何标记列 —— 面板里没有 (票, 日) 这一行就是当日不可成交,
        引擎自己推可交易日历 (旧版的 halt_col 参数已移除)。

    Returns:
        BacktestResult
    """

    if commission is None:
        commission = [COST_SIDE, COST_SIDE]

    # 生成信号
    data_with_signal = SignalGenerator.topk_signal(
        data, factor_col=factor_col, k=k, ascending=ascending,
        asset_col=asset_col, date_col=date_col, delete_col=delete_col, buffer=buffer,
    )

    # 回测 (topk_signal 产出的 signal_rank 用于候选超额时按因子优先级截断)
    engine = PortfolioBacktestEngine(
        data_with_signal, commission=commission, asset_col=asset_col, time_col=date_col,
        delete_col=delete_col, rank_col="signal_rank", calendar=calendar,
        execution=execution, strict=strict, auto_fetch=auto_fetch,
        stay_col="STAY_SIG" if buffer is not None else None,
    )
    result = engine.run(
        start_date=start_date,
        end_date=end_date,
        max_holdings=k,
        rebalance_freq=rebalance_freq,
        weighting=weighting,
        verbose=verbose,
        **run_kwargs,
    )
    
    # 输出报告
    if verbose:
        result.summary()

    return result


def model_backtest(data: pd.DataFrame,
                   weight_col: str,
                   commission: List[float] = None,
                   slippage: float = 0.0,
                   start_date: str = None,
                   end_date: str = None,
                   gap_filter: Optional[Tuple[float, float]] = (-0.03, 0.03),
                   max_gross_exposure: Optional[float] = 1.0,
                   benchmark: str = "equal_weight",
                   verbose: bool = True,
                   asset_col: str = "asset",
                   date_col: str = "date",
                   delete_col: Optional[str] = "delete_flag",
                   calendar: Optional[pd.DatetimeIndex] = None,
                   execution: Union[str, ExecutionSpec] = "open2open",
                   strict: bool = True,
                   auto_fetch: bool = True) -> BacktestResult:
    """
    模型头寸快速回测: 模型直接输出每 (asset, date) 的目标权重, 一行代码跑回测 → 报告

    与 factor_backtest() 的区别: 不做 Top-K 选股, 不套用内置加权方案 (等权/风险
    平价等) —— weight_col 这一列本身就是模型认为应该持有的目标仓位比例, 引擎只
    负责执行纪律 (T+1 延迟、可交易性冻结、gap 过滤、总仓位上限) 与成本/收益核算。

    Args:
        data: 面板数据, 需包含 asset, date, ret, weight_col
        weight_col: 模型目标权重列名 (纯多头, 数值 >= 0; 允许不满仓)
        commission: 交易成本
        slippage: 滑点 (单边)
        delete_col: 不可买入标记列 (只挡加仓, 不挡离场), None=不过滤
        calendar: 交易日历, 见 PortfolioBacktestEngine。面板只装少量票时建议传
        gap_filter: 隔夜收益率过滤区间, None=不过滤 (只阻止加仓, 不阻止减仓/离场)
        max_gross_exposure: 总仓位上限, None=不限制
        benchmark: 基准类型 ["equal_weight"]

    Note:
        停牌不需要任何标记列 —— 面板里没有 (票, 日) 这一行就是当日不可成交,
        引擎自己推可交易日历 (旧版的 halt_col 参数已移除)。

    Returns:
        BacktestResult
    """
    if commission is None:
        commission = [COST_SIDE, COST_SIDE]

    engine = PortfolioBacktestEngine(
        data, commission=commission, slippage=slippage,
        asset_col=asset_col, time_col=date_col, delete_col=delete_col,
        calendar=calendar, weight_col=weight_col, execution=execution,
        strict=strict, auto_fetch=auto_fetch,
    )
    result = engine.run(
        start_date=start_date,
        end_date=end_date,
        gap_filter=gap_filter,
        max_gross_exposure=max_gross_exposure,
        benchmark=benchmark,
        verbose=verbose,
    )

    if verbose:
        result.summary()

    return result


def compare_executions(
    data: pd.DataFrame,
    factor_col: str,
    executions: Sequence[Union[str, ExecutionSpec]] = (
        "open2open", "vwap2vwap", "open2close", "close2close_t1",
    ),
    k: int = 50,
    ascending: bool = False,
    **kwargs,
) -> pd.DataFrame:
    """同一套信号在多种成交口径下的绩效对照.

    每个口径会按需重算 entry_ret / exit_ret, 因此传进来的 data 只要有价格列即可。
    """
    kwargs.pop("verbose", None)
    kwargs.pop("auto_fetch", None)
    rows = {}
    for ex in executions:
        spec = ExecutionSpec.parse(ex)
        panel = add_execution_returns(data, spec)
        res = factor_backtest(panel, factor_col, k=k, ascending=ascending,
                              execution=spec, verbose=False, auto_fetch=False,
                              **kwargs)
        s = res.summary(display=False)
        rows[spec.name] = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
    out = pd.DataFrame(rows)
    out.columns.name = "成交口径"
    return out
