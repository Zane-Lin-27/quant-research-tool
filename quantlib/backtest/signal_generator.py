"""
高性能收益率驱动的多资产组合回测框架 - 信号生成模块

提供灵活的多空信号生成接口:
- 基于因子排序的组合构建
- 基于阈值的条件信号
- 基于因子值变化的调仓信号
- 信号过滤 (delete_flag, 流动性等)
"""

from typing import Optional

import numpy as np
import pandas as pd

from quantlib.factor.accelerator import group_rank

__all__ = ["SignalGenerator", "buffered_holdings", "roll_target_list"]


def roll_target_list(enter: np.ndarray, stay: np.ndarray, update: np.ndarray,
                     rank: Optional[np.ndarray] = None, max_holdings: Optional[int] = None) -> np.ndarray:
    """缓冲带名单的递推 (宽表版): enter / stay 是 (天, 票) 的 bool 矩阵, update[t] 标出哪些天更新名单.

    更新日: 名单里当日 stay 为真的留下, 其余剔除; 不在名单里且 enter 为真的是候选 ——
    max_holdings=None 时全部进场, 否则按 rank (越小越优先) 补到 max_holdings 只。非更新日沿用。
    返回 (天, 票) 的 bool 矩阵: 当日收盘后的名单。buffered_holdings (长表入口) 和回测引擎的
    candidates="rebalance" 都走这一个函数, 所以两边的名单逻辑不会走样。
    """
    if max_holdings is not None and rank is None:
        raise ValueError("给了 max_holdings 就要给 rank (候选超额时按它截断)")
    out = np.zeros(enter.shape, dtype=bool)
    held = np.zeros(enter.shape[1], dtype=bool)
    for t in range(enter.shape[0]):
        if update[t]:
            keep = held & stay[t]
            if max_holdings is None:
                held = keep | enter[t]
            else:
                cand = np.flatnonzero(~keep & enter[t])
                slots = max(max_holdings - int(keep.sum()), 0)
                held = keep.copy()
                held[cand[np.argsort(rank[t, cand], kind="stable")[:slots]]] = True
        out[t] = held
    return out


def _buyable(df: pd.DataFrame, factor_col: str, delete_col: Optional[str]) -> np.ndarray:
    """可参与排名的行: 因子非空, 且 (有 delete_col 时) 当日可买."""
    valid = df[factor_col].notna().to_numpy()
    if delete_col is not None and delete_col in df.columns:
        valid &= (df[delete_col].fillna(0) != 1).to_numpy()
    return valid


def _cross_section_rank(df: pd.DataFrame, factor_col: str, date_col: str, valid: np.ndarray,
                        ascending: bool, method: str = "first", pct: bool = False) -> np.ndarray:
    """valid 的行在当日截面内的名次 (1 = 最优); 其余为 NaN."""
    codes = pd.factorize(df[date_col].to_numpy())[0]
    values = np.where(valid, df[factor_col].to_numpy(dtype="float64"), np.nan)
    return group_rank(values, codes, method=method, ascending=ascending, pct=pct)


def buffered_holdings(
    data: pd.DataFrame,
    enter,
    stay,
    rank=None,
    rebalance_freq: int = 5,
    max_holdings: Optional[int] = None,
    first_trade_date=None,
    asset_col: str = "asset",
    date_col: str = "date",
) -> pd.Series:
    """带缓冲带 (hysteresis) 的目标名单: 进场门槛严、留场门槛松, 用来压换手.

    回测里更直接的做法是把逐日的进场 / 留仓信号交给引擎 (PortfolioBacktestEngine 的 stay_col,
    或 factor_backtest(buffer=...)), 由引擎在它的调仓日处理; 引擎 run(candidates="rebalance") 时内部用的
    就是这里的同一套名单递推 (roll_target_list), 两条路在同一套调仓日上给出同样的持仓 (见 tests/test_signals.py)。
    这个函数给需要**先把名单算出来**的场景: 名单还要再叠别的条件、不经引擎直接统计名单特征等。

    名单在每个调仓成交日的**前一个交易日**收盘后更新 (信号日口径), 其余日子沿用:
        1. 已在名单里的票, 当日 stay 为真就留下, 否则剔除;
        2. 不在名单里的票, 当日 enter 为真就是候选;
           max_holdings=None 时候选全部进场, 否则按 rank 从小到大补到 max_holdings 只为止。

    调仓成交日 = first_trade_date 起每隔 rebalance_freq 个交易日, 与
    engine.run(start_date=first_trade_date, rebalance_freq=rebalance_freq) 的调仓日一一对应 ——
    把同一个日期和频率传给两边, 名单更新后的下一个交易日引擎正好调仓, 信号不会白白陈旧。
    first_trade_date 默认是面板第一天 (它之前没有信号日, 所以第一次更新落在第 rebalance_freq−1 天)。

        rk = df.groupby("date")["score"].rank(ascending=False, method="first")
        df["LONG_SIG"] = buffered_holdings(df, rk <= 100, rk <= 300, rank=rk, max_holdings=100,
                                           rebalance_freq=5, first_trade_date="20150105")
        PortfolioBacktestEngine(df, rank_col=...).run(start_date="20150105", rebalance_freq=5, max_holdings=100)

    Args:
        enter / stay: 与 data 逐行对齐的布尔序列 (用当日收盘后已知的信息)。
        rank: 候选的优先级, 数值越小越优先; 给了 max_holdings 就必须给。

    Returns:
        与 data.index 对齐的 bool Series (名为 LONG_SIG): 该 (票, 日) 收盘后是否在目标名单里。
    """
    dates = np.sort(data[date_col].unique())
    assets = np.sort(data[asset_col].unique())
    di = np.searchsorted(dates, data[date_col].to_numpy())
    ai = np.searchsorted(assets, data[asset_col].to_numpy())
    shape = (len(dates), len(assets))

    def wide(values, fill, dtype):
        mat = np.full(shape, fill, dtype=dtype)
        v = np.asarray(values)
        mat[di, ai] = np.where(pd.isna(v), fill, v).astype(dtype)
        return mat

    enter_m, stay_m = wide(enter, False, bool), wide(stay, False, bool)
    rank_m = wide(rank, np.inf, "float64") if rank is not None else None
    first_trade = 0 if first_trade_date is None else int(
        np.searchsorted(dates, np.datetime64(pd.Timestamp(first_trade_date))))
    first_update = first_trade - 1                       # 成交日的前一个交易日更新名单 (可以是 −1: 那一期没有信号日)
    t = np.arange(len(dates))
    update = (t >= first_update) & ((t - first_update) % rebalance_freq == 0)
    held_m = roll_target_list(enter_m, stay_m, update, rank_m, max_holdings)
    return pd.Series(held_m[di, ai], index=data.index, name="LONG_SIG")


class SignalGenerator:
    """
    组合信号生成器
    
    将因子值转换为多空信号, 与 PortfolioBacktestEngine 无缝对接
    """
    
    @staticmethod
    def top_bottom_signal(data: pd.DataFrame,
                          factor_col: str,
                          long_quantile: float = 0.2,
                          short_quantile: float = 0.8,
                          ascending: bool = True,
                          asset_col: str = "asset",
                          date_col: str = "date",
                          delete_col: Optional[str] = "delete_flag",
                          stay_quantile: Optional[float] = None) -> pd.DataFrame:
        """
        分位数排序信号
        
        Args:
            data: 数据集, 需要包含 asset, date, factor_col
            factor_col: 因子列名
            long_quantile: 做多分位数阈值 (因子值低于此分位做多, 如果ascending=True)
            short_quantile: 做空分位数阈值
            ascending: True = 因子值越小越好
            delete_col: 删除标记列名
            stay_quantile: 缓冲带的留仓分位 (>= long_quantile)。给了就多一列 STAY_SIG = 排名分位 <=
                stay_quantile, 配合引擎的 stay_col="STAY_SIG": 分位进 long_quantile 才买,
                掉出 stay_quantile 才卖 (剔除式组合压换手用)。

        Returns:
            DataFrame, 新增 LONG_SIG, SHORT_SIG, signal_rank 列 (给了 stay_quantile 还有 STAY_SIG)
            (signal_rank: 截面排名百分位, 数值越小越优先, 供回测引擎在候选超出
            持仓上限时按信号强度排序, 而非按资产代码顺序截断)
        """
        df = data.copy(deep=False)        # 只加列, 不改原有数据

        # 截面排名 —— 与 topk_signal 同口径: 只在可买且因子非空的票上排,
        # 否则不可买的票会占掉分位数名额, 实际选出的票数少于预期
        valid = _buyable(df, factor_col, delete_col)
        rank_pct = _cross_section_rank(df, factor_col, date_col, valid, ascending,
                                       method="average", pct=True)

        df["signal_rank"] = rank_pct
        df["LONG_SIG"] = rank_pct <= long_quantile          # NaN 比较恒为 False
        df["SHORT_SIG"] = rank_pct >= short_quantile
        if stay_quantile is not None:
            if stay_quantile < long_quantile:
                raise ValueError(f"stay_quantile ({stay_quantile}) 不能小于 long_quantile ({long_quantile})")
            df["STAY_SIG"] = rank_pct <= stay_quantile       # 缓冲带: 引擎的 stay_col="STAY_SIG"
        return df
    
    @staticmethod
    def topk_signal(data: pd.DataFrame,
                    factor_col: str,
                    k: int = 50,
                    ascending: bool = True,
                    asset_col: str = "asset",
                    date_col: str = "date",
                    delete_col: Optional[str] = "delete_flag",
                    buffer: Optional[int] = None) -> pd.DataFrame:
        """
        Top-K 信号: 每期选择因子值最优的 K 只标的

        buffer (>= k) 给了就多一列 STAY_SIG = 排名 <= buffer, 配合引擎的 stay_col="STAY_SIG" 做缓冲带:
        排名进前 k 才买, 已持有的只要还在前 buffer 名就留着 (factor_backtest(buffer=...) 就是这么接的)。

        排名在**可买标的**上做, 不是先在全市场排完再把不可买的划掉 —— 后者会让
        实际选出的票数系统性少于 k: 合成面板上 30% 的票带 delete_flag 时,
        k=5 每天只剩 3.8 个信号, 引擎日均持仓掉到 2.68 只。因子值缺失的票同理
        排除在外, 免得 rank 把它们排到中间去。

        Returns:
            DataFrame, 新增 LONG_SIG, SHORT_SIG, signal_rank 列
            (signal_rank: 截面排名, 1=最优, 供回测引擎在候选超出持仓上限时
            按信号强度排序, 而非按资产代码顺序截断)
        """
        df = data.copy(deep=False)        # 只加列, 不改原有数据

        valid = _buyable(df, factor_col, delete_col)
        rank = _cross_section_rank(df, factor_col, date_col, valid, ascending)

        df["signal_rank"] = rank
        df["LONG_SIG"] = rank <= k                           # NaN 比较恒为 False
        df["SHORT_SIG"] = False  # 纯多头策略
        if buffer is not None:
            if buffer < k:
                raise ValueError(f"buffer ({buffer}) 不能小于 k ({k})")
            df["STAY_SIG"] = rank <= buffer
        return df
    
    @staticmethod
    def threshold_signal(data: pd.DataFrame,
                         factor_col: str,
                         long_threshold: float = None,
                         short_threshold: float = None,
                         asset_col: str = "asset",
                         date_col: str = "date",
                         delete_col: Optional[str] = "delete_flag") -> pd.DataFrame:
        """
        阈值信号: 因子值超过/低于阈值时触发
        """
        df = data.copy(deep=False)        # 只加列, 不改原有数据

        df["LONG_SIG"] = False
        df["SHORT_SIG"] = False

        if long_threshold is not None:
            df["LONG_SIG"] = df[factor_col] > long_threshold
        if short_threshold is not None:
            df["SHORT_SIG"] = df[factor_col] < short_threshold
        
        if delete_col is not None and delete_col in df.columns:
            df.loc[df[delete_col] == 1, "LONG_SIG"] = False
        
        return df
    
    @staticmethod
    def rebalance_signal(data: pd.DataFrame,
                         factor_col: str,
                         k: int = 50,
                         rebalance_freq: int = 5,
                         ascending: bool = True,
                         asset_col: str = "asset",
                         date_col: str = "date",
                         delete_col: Optional[str] = "delete_flag") -> pd.DataFrame:
        """
        定期调仓信号: 每隔 rebalance_freq 个交易日 (从面板第一天起) 重新选一次 Top-K,
        两次调仓之间的 LONG_SIG 沿用上一个调仓日的名单。

        排名口径同 topk_signal: 只在调仓日当天可买且因子非空的票上排。名单是整体替换的 ——
        调仓日没进 Top-K 的票从当天起就不在名单里。(2026-11-14 之前的实现把 False 当缺失
        前向填充, 进过一次名单的票永远不会被剔除, Top-K 越滚越大。)

        Returns:
            DataFrame, 新增 LONG_SIG, SHORT_SIG, signal_rank 列
            (signal_rank: 该票在所属调仓日的截面名次, 1 = 最优; 不在名单里的为 NaN)
        """
        df = data.copy(deep=False)        # 只加列, 不改原有数据
        dates = np.sort(df[date_col].unique())
        day = np.searchsorted(dates, df[date_col].to_numpy())
        anchor = day - day % rebalance_freq                  # 每行所属调仓期的调仓日序号
        asset_code = pd.factorize(df[asset_col].to_numpy())[0].astype(np.int64)
        n_assets = int(asset_code.max()) + 1 if len(df) else 0

        # 只在调仓日排名, 选出 (调仓日, 票) 名单
        valid = _buyable(df, factor_col, delete_col) & (day == anchor)
        rank = _cross_section_rank(df, factor_col, date_col, valid, ascending)
        picked = rank <= k
        rank_of = dict(zip(day[picked] * n_assets + asset_code[picked], rank[picked]))

        # 名单沿用到下一个调仓日之前: 按 (所属调仓日, 票) 查表
        carried = pd.Series(anchor * n_assets + asset_code, index=df.index).map(rank_of)
        df["signal_rank"] = carried.to_numpy(dtype="float64")
        df["LONG_SIG"] = carried.notna().to_numpy()
        df["SHORT_SIG"] = False
        return df
