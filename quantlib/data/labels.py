"""
label 层 (quantlib.data.labels): 由 ExecutionSpec 定义的前瞻收益, 默认现算不落盘
===========================================================================

    from quantlib.data.labels import forward_returns
    fr = forward_returns(px, ["fwd_open1_vwap_h5", "open2open_1"])   # 旧名也认

本文件三节, 依次是:
    1. 成交口径与 label 定义  ExecutionSpec / EXECUTIONS, LabelSpec, LABEL_ALIASES (落库旧名 → canonical)
    2. 前瞻收益              forward_returns / label_arrays, execution_returns (回测三段收益) —— 全项目唯一实现
    3. 建仓可成交掩码         entry_blocked (建仓日停牌 / 涨停买不进 → NaN), attach_entry_fields

依赖方向: quantlib.factor.analysis / quantlib.backtest / factors_daily → labels, 不反向。

1. 成交口径 (ExecutionSpec) 与 label 定义 (LabelSpec)
---------------------------------------------------
    ExecutionSpec  一次买卖用哪两个价格 + 信号后第几根 bar 建仓 + T+1 约束。因子分析 / 回测共用。
    LabelSpec      一条具体的前瞻收益 = ExecutionSpec 的价格对 + 持有 bar 数:

                       R_T = exit_price(T + entry_lag + horizon) / entry_price(T + entry_lag) - 1

                   canonical 名 fwd_{entry}{lag}_{exit}_h{horizon}, 如
                   fwd_open1_vwap_h5 = vwap(T+6) / open(T+1) - 1。

horizon 是**建仓 bar 与平仓 bar 之间的 bar 数**, 不是 ExecutionSpec 的 "periods":
因子分析里的 periods 先经过 exit_gap (日内先后) 与 t_plus (T+1 顶开) 两条规则
才落到 bar 偏移, ExecutionSpec.label(p) 负责这一步换算。

历史上落库过的 label 旧名 (close2open_5 等, dataset/label 已于 2026-11-21 退役) 见 LABEL_ALIASES; 旧名的
数字后缀恰好就是 horizon (close2open_5 = close(T+6)/open(T+1), 不是 close(T+5))。

2. 前瞻收益 / 逐 bar 成交收益
----------------------------
    forward_returns(data, labels)      多条 LabelSpec 的前瞻收益, 与输入逐行对齐
    label_arrays(data, labels)         同上, 返回 {label: ndarray} (底层入口)
    execution_returns(data, execution) 回测用的 ret / entry_ret / exit_ret 三段

价格列 dtype 原样保留 (adj_bar 是 float32, prepare_dataset 是 float64), 运算顺序固定为 exit / entry - 1.0。

"往后数 k 根 bar" 按每只票自己的行数数, 与 FactorOperator.SHIFT 相同: 停牌日没有
行, 所以停牌前一天的 T+1 落在复牌日。要把这类"建仓日其实停牌"的样本剔掉, 用 tradable_entry=True。

3. "建仓 bar 能不能买" 掩码 (label_arrays(..., tradable_entry=True) 用)
---------------------------------------------------------------------
前瞻收益默认按 "往后数 k 根 bar" 取价, 不管那根 bar 实际买不买得进去。两类样本
在实盘里拿不到, 却会进 IC / 分层收益:

    1. 建仓日停牌: 按交易日历本该在 T+lag 建仓, 那天没有 bar (或零成交),
       shift 口径会悄悄滑到复牌日 —— 等于"预知复牌"。
    2. 建仓价是涨停价: 开盘一字 / 收盘封板时排队买不到。
         adj_open  建仓: open  >= 涨停价
         adj_close 建仓: close >= 涨停价
         adj_vwap  建仓: low   >= 涨停价 (全天封死才算买不到; 盘中开板的票按
                         vwap 能成交一部分, 不剔)
         adj_p1000 / adj_p1130 建仓: 该时点价 >= 涨停价
         adj_v1000 / adj_v1130 建仓: 窗口最低价 adj_l1000 / adj_l1130 >= 涨停价 (同 vwap 的道理)

涨停价没有现成数据, 按 round(昨收 × (1 + 涨跌幅), 2) 现推, 涨跌幅:
    .BJ                         30%
    688/689 (科创板)             20%
    300/301 (创业板)             2020-08-24 起 20%, 之前 10% (ST 5%)
    其它主板                     10%, ST 5%
近似之处 (都只会让掩码"漏剔", 不会误剔可成交的样本以外的东西):
    * ST 状态取 dataset/raw/equity/st, 该数据 2016-01-04 才开始, 之前一律按非 ST 算;
    * 新股上市初期无涨跌幅限制的那几天会被误判为涨停 (这些日子 delete_flag 本就剔);
    * 价格由 adj_* / adj_factor 还原 (float32 存储), 只在涨停价恰好落在半分
      进位边界时可能差一分。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from quantlib.data.paths import SHARD_SUFFIX, ST_DIR

__all__ = [
    "ExecutionSpec", "EXECUTIONS", "LabelSpec", "LABEL_ALIASES", "PRICE_COLS", "intraday_pos", "resolve_label",
    "forward_returns", "label_arrays", "execution_returns", "shift_within",
    "ENTRY_FIELDS", "attach_entry_fields", "entry_blocked", "limit_up_pct",
]


# =============================================================================
#  1. 成交口径与 label 定义
# =============================================================================
# 各成交价在一天里的位置 (开盘 0 → 收盘 1), 用于先后判断与暴露天数。均价取窗口中点:
#   adj_v1000 = 09:30–10:00 均价 → 15/240;  adj_v1130 = 09:30–11:30 均价 → 60/240;  全天均价 adj_vwap → 0.5
#   adj_p1000 / adj_p1130 是 10:00 / 11:30 点价 → 30/240 / 120/240 (上午收盘恰好是交易时间的一半)
# 上午时点价来自 dataset/base/intraday_px (load_adj_bar 认这些列名), 2012-01-04 起有值。
_INTRADAY_POS = {
    "adj_open": 0.0,
    "adj_v1000": 15 / 240,
    "adj_p1000": 30 / 240,
    "adj_v1130": 60 / 240,
    "adj_vwap": 0.5,
    "adj_p1130": 120 / 240,
    "adj_close": 1.0,
}
PRICE_COLS = tuple(_INTRADAY_POS)

_SHORT = {c: c[len("adj_"):] for c in _INTRADAY_POS}
_LONG = {v: k for k, v in _SHORT.items()}
_ALT = "|".join(sorted(_LONG, key=len, reverse=True))
_NAME_RE = re.compile(rf"^fwd_({_ALT})(\d+)_({_ALT})_h(\d+)$")


def _check_price(f: str) -> None:
    if f not in _INTRADAY_POS:
        raise ValueError(f"不支持的价格字段: {f}, 可选 {sorted(_INTRADAY_POS)}")


def intraday_pos(f: str) -> float:
    """成交价在一天里的位置 (开盘 0, 收盘 1)."""
    _check_price(f)
    return _INTRADAY_POS[f]


# =============================================================================
#  LabelSpec: 一条前瞻收益
# =============================================================================
@dataclass(frozen=True)
class LabelSpec:
    """R_T = exit_price(T + entry_lag + horizon) / entry_price(T + entry_lag) - 1.

    "往后数 N 根 bar" 是按该股票自己的行数数的 (停牌日没有行), 与历史落库 label
    及 FactorOperator.SHIFT 的口径一致。
    """

    entry_price: str = "adj_open"
    exit_price: str = "adj_open"
    entry_lag: int = 1
    horizon: int = 1

    def __post_init__(self):
        _check_price(self.entry_price)
        _check_price(self.exit_price)
        if self.entry_lag < 0:
            raise ValueError("entry_lag 不能为负")
        if self.horizon < 1:
            raise ValueError(f"horizon 必须 >= 1 (平仓 bar 晚于建仓 bar), 收到 {self.horizon}")

    @property
    def name(self) -> str:
        return (f"fwd_{_SHORT[self.entry_price]}{self.entry_lag}"
                f"_{_SHORT[self.exit_price]}_h{self.horizon}")

    @property
    def exit_offset(self) -> int:
        """平仓 bar 相对信号日 T 的偏移."""
        return self.entry_lag + self.horizon

    @property
    def exposure_days(self) -> float:
        """实际市场暴露天数 = bar 差 + 日内位置差 (open=0, p1000=0.125, vwap=0.5, close=1, 见 _INTRADAY_POS)."""
        return self.horizon + _INTRADAY_POS[self.exit_price] - _INTRADAY_POS[self.entry_price]

    @property
    def tradable(self) -> bool:
        """信号 T 日收盘后才可见: entry_lag=0 只有用收盘前的价格建仓才算可成交."""
        if self.entry_lag >= 1:
            return True
        return _INTRADAY_POS[self.entry_price] < _INTRADAY_POS["adj_close"]

    def price_cols(self) -> List[str]:
        return sorted({self.entry_price, self.exit_price})

    def formula(self) -> str:
        return (f"{self.exit_price}(T+{self.exit_offset})"
                f"/{self.entry_price}(T+{self.entry_lag}) - 1")

    @classmethod
    def parse(cls, label: Union[str, "LabelSpec"]) -> "LabelSpec":
        """接受 LabelSpec / canonical 名 / LABEL_ALIASES 里的旧名."""
        if isinstance(label, LabelSpec):
            return label
        if not isinstance(label, str):
            raise TypeError(f"label 只接受 str / LabelSpec, 收到 {type(label)}")
        name = LABEL_ALIASES.get(label, label)
        m = _NAME_RE.match(name)
        if not m:
            raise KeyError(
                f"无法解析 label: {label!r}。canonical 名形如 fwd_open1_vwap_h5, "
                f"旧名可选 {sorted(LABEL_ALIASES)}")
        e, lag, x, h = m.groups()
        return cls(_LONG[e], _LONG[x], int(lag), int(h))


def resolve_label(label: Union[str, LabelSpec]) -> str:
    """旧名 / canonical 名 / LabelSpec → canonical 名."""
    return LabelSpec.parse(label).name


# 历史落库 label 的旧名 → canonical 名 (dataset/label 已退役, 旧名照样可以传给 label_arrays / FactorAnalyzer)。
# 旧名是 "{exit}2{entry}_{N}" (反着写), N 就是建仓到平仓的 bar 数:
#     close2open_5 = SHIFT(close, -6) / SHIFT(open, -1) - 1 = fwd_open1_close_h5
# 暴露天数一律由 LabelSpec.exposure_days 按公式算 (close2open_5 → 6.0 天), 不再手写表。
LABEL_ALIASES: Dict[str, str] = {
    "open2open_1": "fwd_open1_open_h1",
    "vwap2vwap_1": "fwd_vwap1_vwap_h1",
    "vwap2open_1": "fwd_open1_vwap_h1",
    "vwap2open_5": "fwd_open1_vwap_h5",
    "vwap2open_10": "fwd_open1_vwap_h10",
    "close2open_1": "fwd_open1_close_h1",
    "close2open_5": "fwd_open1_close_h5",
    "close2open_10": "fwd_open1_close_h10",
    "close2open_20": "fwd_open1_close_h20",
}


# =============================================================================
#  ExecutionSpec: 成交口径 (原 quantlib.factor.analysis.ExecutionSpec, 原样搬来)
# =============================================================================
@dataclass(frozen=True)
class ExecutionSpec:
    """一次完整买卖的价格口径.

    Args:
        entry_price: 建仓用价格列, 取值见 PRICE_COLS: adj_open / adj_vwap / adj_close,
                     上午时点 adj_p1000 / adj_p1130 (点价) / adj_v1000 / adj_v1130 (开盘到该时点均价)
        exit_price:  平仓用价格列, 同上
        entry_lag:   信号日 T 之后第几个交易日建仓。1 = T+1 (可成交);
                     0 = 信号当日 (拿不到, 只有 close2close 这种对照口径才用)
        name:        口径名, 仅用于展示
    """

    entry_price: str = "adj_open"
    exit_price: str = "adj_open"
    entry_lag: int = 1
    name: str = "open2open"
    t_plus: int = 1

    def __post_init__(self):
        for f in (self.entry_price, self.exit_price):
            _check_price(f)
        if self.entry_lag < 0:
            raise ValueError("entry_lag 不能为负")
        if self.t_plus < 0:
            raise ValueError("t_plus 不能为负")

    # ---- 可成交性 ----
    @property
    def tradable(self) -> bool:
        """信号在 T 日收盘后才可见, 因此 T 日当天只有"收盘价"是拿不到的.

        entry_lag=0 且用 adj_close 建仓 == 用当日收盘价买入当日收盘才算出的信号,
        属于典型的不可成交口径。entry_lag>=1 一律可成交。
        """
        if self.entry_lag >= 1:
            return True
        return _INTRADAY_POS[self.entry_price] < _INTRADAY_POS["adj_close"]

    @property
    def exit_gap(self) -> int:
        """卖出价在日内晚于买入价时, 卖出 bar 少推一根 (open→close 的 N 日落在 T+N).

        同一规则也管上午时点价: open→p1000 的 5D 是 T+1 开盘 → T+5 10:00, 暴露 4.125 天
        (与 open→vwap 的 5D = 4.5 天同理), 跨口径比较 IR 时按 exposure_days 年化。
        """
        return 1 if _INTRADAY_POS[self.exit_price] > _INTRADAY_POS[self.entry_price] else 0

    def exit_offset(self, periods: int) -> int:
        """持有 N 日时卖出 bar 相对信号日 T 的偏移.

        A 股 T+1: 买入当日不能卖出, 所以卖出 bar 至少要比买入 bar 晚 t_plus 根。
        open→close 在 N=1 时本来会落回同一根 bar (同日回转), 被这个下界顶到 T+2 ——
        正好就是 dataset/label 里 close2open_1 的口径。
        """
        natural = self.entry_lag + int(periods) - self.exit_gap
        return max(natural, self.entry_lag + self.t_plus)

    def exposure_days(self, periods: int = 1) -> float:
        """实际市场暴露天数 (用于年化 / 跨 label 比较 IR).

        = (卖出 bar - 买入 bar) + (卖出价日内位置 - 买入价日内位置) / 2

        open→open 差 1 根 = 1.0 天; open→close 差 1 根 = 2.0 天 (当天下午 + 隔夜 +
        次日全天); open→vwap 差 1 根 = 1.5 天。同为 `_1` 后缀的四个落库 label
        暴露分别是 1.0 / 1.0 / 2.0 / 1.5 天, 别混着年化。日内位置见 _INTRADAY_POS。
        """
        bars = self.exit_offset(periods) - self.entry_lag
        return bars + _INTRADAY_POS[self.exit_price] - _INTRADAY_POS[self.entry_price]

    def is_same_bar(self, periods: int = 1) -> bool:
        """自然口径下是否会落成同日回转 (被 t_plus 顶开过)."""
        return (self.entry_lag + int(periods) - self.exit_gap) < self.entry_lag + self.t_plus

    def price_cols(self) -> List[str]:
        return sorted({self.entry_price, self.exit_price})

    def label(self, periods: int) -> LabelSpec:
        """持有 N 日 (因子分析的 periods 口径) 对应的 LabelSpec.

        horizon = exit_offset(N) - entry_lag; 持有期非正 (t_plus=0 时可能出现)
        直接报错, 与旧 forward_returns 的行为一致。
        """
        exit_off = self.exit_offset(periods)
        if exit_off <= self.entry_lag:
            raise ValueError(
                f"周期 {periods} 在口径 {self.name} 下的持有期非正 (exit_off={exit_off})"
            )
        return LabelSpec(self.entry_price, self.exit_price, self.entry_lag,
                         exit_off - self.entry_lag)

    def describe(self, periods: Sequence[int] = (1,)) -> str:
        segs = []
        for p in periods:
            e, x = self.entry_lag, self.exit_offset(p)
            note = " [T+%d 顶开]" % self.t_plus if self.is_same_bar(p) else ""
            segs.append(
                f"{p}D: {self.entry_price}(T+{e}) → {self.exit_price}(T+{x})"
                f" 暴露{self.exposure_days(p):.1f}天{note}"
            )
        flag = "可成交" if self.tradable else "**不可成交**"
        return f"[{self.name}] {flag} | " + " ; ".join(segs)

    # ---- 构造 ----
    @classmethod
    def parse(cls, spec: Union[str, "ExecutionSpec", None]) -> "ExecutionSpec":
        if spec is None:
            return EXECUTIONS["open2open"]
        if isinstance(spec, ExecutionSpec):
            return spec
        if isinstance(spec, str):
            if spec not in EXECUTIONS:
                raise KeyError(f"未知成交口径: {spec}, 可选 {sorted(EXECUTIONS)}")
            return EXECUTIONS[spec]
        raise TypeError(f"execution 只接受 str / ExecutionSpec, 收到 {type(spec)}")


EXECUTIONS: Dict[str, ExecutionSpec] = {
    "open2open": ExecutionSpec("adj_open", "adj_open", 1, "open2open"),
    "vwap2vwap": ExecutionSpec("adj_vwap", "adj_vwap", 1, "vwap2vwap"),
    "open2close": ExecutionSpec("adj_open", "adj_close", 1, "open2close"),
    "open2vwap": ExecutionSpec("adj_open", "adj_vwap", 1, "open2vwap"),
    "close2close_t1": ExecutionSpec("adj_close", "adj_close", 1, "close2close_t1"),
    # 上午时点 (dataset/base/intraday_px, 2012-01-04 起; 之前 load_adj_bar 退回全天均价)。
    # 同一时点买卖: 卖票的钱当场回来、当场买新票, 资金自给, 组合回测用这组。
    "p1000": ExecutionSpec("adj_p1000", "adj_p1000", 1, "p1000"),          # 10:00 点价买卖
    "p1130": ExecutionSpec("adj_p1130", "adj_p1130", 1, "p1130"),          # 上午收盘 (11:30) 点价买卖
    "v1000": ExecutionSpec("adj_v1000", "adj_v1000", 1, "v1000"),          # 前 30 分钟均价买卖
    "v1130": ExecutionSpec("adj_v1130", "adj_v1130", 1, "v1130"),          # 整个上午均价买卖
    # 开盘买、上午卖: 因子分析 / label 没问题; 组合回测调仓日开盘就用了上午才回来的钱 (敞口 1+换手),
    # 引擎会给警告 —— 与 open2close / open2vwap 同一个问题, 只是重叠时间短
    "open2p1000": ExecutionSpec("adj_open", "adj_p1000", 1, "open2p1000"),
    "open2p1130": ExecutionSpec("adj_open", "adj_p1130", 1, "open2p1130"),
    "open2v1000": ExecutionSpec("adj_open", "adj_v1000", 1, "open2v1000"),
    "open2v1130": ExecutionSpec("adj_open", "adj_v1130", 1, "open2v1130"),
    # 原框架默认口径: T 日收盘出信号又用 T 日收盘价成交, 留着只为做对照
    "close2close": ExecutionSpec("adj_close", "adj_close", 0, "close2close"),
}


# =============================================================================
#  2. 前瞻收益 / 逐 bar 成交收益
# =============================================================================
LabelLike = Union[str, LabelSpec]


# =============================================================================
#  底层: 已按 (asset, date) 排好序的面板上做组内平移
# =============================================================================
def _group_codes(assets) -> np.ndarray:
    return pd.factorize(np.asarray(assets))[0]


def shift_within(values, codes: np.ndarray, k: int) -> np.ndarray:
    """组内平移, 语义同 groupby(asset).shift(-k): k>0 取后第 k 行, k<0 取前 |k| 行.

    要求行已按 (asset, date) 排序, codes 为资产整数编码。排好序后 codes[i] ==
    codes[i+k] 即说明 i..i+k 同属一只票。值是原样拷贝, 不做任何运算, 所以与
    pandas groupby-shift 逐位相同; 浮点列保持原 dtype, 其它 dtype 转 float64
    (pandas 遇到要填 NaN 时也是这么升的)。
    """
    v = np.asarray(values)
    if v.dtype.kind != "f":
        v = v.astype("float64")
    n = len(v)
    if k == 0:
        return v.copy()
    out = np.full(n, np.nan, dtype=v.dtype)
    m = abs(k)
    if m >= n:
        return out
    if k > 0:
        same = codes[m:] == codes[:-m]
        out[:-m][same] = v[m:][same]
    else:
        same = codes[:-m] == codes[m:]
        out[m:][same] = v[:-m][same]
    return out


def _sort_order(data: pd.DataFrame, asset_col: str, time_col: str) -> Optional[np.ndarray]:
    """返回把 data 排成 (asset, date) 顺序的位置下标; 已有序时返回 None."""
    a = data[asset_col].values
    t = data[time_col].values
    if len(data) < 2:
        return None
    same = a[1:] == a[:-1]
    ordered = (a[1:] > a[:-1]) | (same & (t[1:] > t[:-1]))
    if ordered.all():
        return None
    order = data.reset_index(drop=True).sort_values([asset_col, time_col]).index.values
    return np.asarray(order)


# =============================================================================
#  前瞻收益
# =============================================================================
def label_arrays(
    data: pd.DataFrame,
    labels: Sequence[LabelLike],
    asset_col: str = "asset",
    time_col: str = "date",
    tradable_entry: bool = False,
    assume_sorted: bool = False,
    calendar: Optional[pd.DatetimeIndex] = None,
) -> Dict[str, np.ndarray]:
    """算多条 label, 返回 {传入的 label 名: ndarray}, 数组与 data 的行逐行对齐.

        R_T = exit_price(T + entry_lag + horizon) / entry_price(T + entry_lag) - 1

    Args:
        labels: LabelSpec / canonical 名 (fwd_open1_vwap_h5) / 旧名 (vwap2open_5)
        tradable_entry: True 时把"建仓 bar 不可买入"的样本置 NaN —— 建仓日停牌
            (按交易日历数, 本该建仓的那天没有 bar 或零成交) 或开在涨停价上。
            默认 False, 结果与历史落库 label 完全一致。需要的额外列见
            ENTRY_FIELDS, 缺了用 attach_entry_fields() 补。
        assume_sorted: 调用方保证已按 (asset, date) 排序 (如 FactorOperator.data),
            省掉一次检查。
        calendar: tradable_entry 用的交易日历, 默认读 dataset/raw/equity/bar 的分片名。
    """
    specs = {lab if isinstance(lab, str) else lab.name: LabelSpec.parse(lab) for lab in labels}
    if not specs:
        return {}

    order = None if assume_sorted else _sort_order(data, asset_col, time_col)
    df = data if order is None else data.iloc[order]
    codes = _group_codes(df[asset_col].values)

    cache: Dict[tuple, np.ndarray] = {}

    def lead(col: str, k: int) -> np.ndarray:
        key = (col, k)
        if key not in cache:
            cache[key] = shift_within(df[col].values, codes, k)
        return cache[key]

    blocked: Dict[tuple, np.ndarray] = {}
    out: Dict[str, np.ndarray] = {}
    for key, s in specs.items():
        entry = lead(s.entry_price, s.entry_lag)
        exit_px = lead(s.exit_price, s.exit_offset)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = exit_px / entry - 1.0
        if tradable_entry:
            bk = (s.entry_price, s.entry_lag)
            if bk not in blocked:
                blocked[bk] = entry_blocked(df, s.entry_price, s.entry_lag, codes=codes,
                                            asset_col=asset_col, time_col=time_col,
                                            calendar=calendar)
            r = np.where(blocked[bk], np.nan, r).astype(r.dtype, copy=False)
        if order is not None:
            back = np.empty_like(r)
            back[order] = r
            r = back
        out[key] = r
    return out


def forward_returns(
    data: pd.DataFrame,
    labels: Sequence[LabelLike],
    asset_col: str = "asset",
    time_col: str = "date",
    tradable_entry: bool = False,
    canonical: bool = False,
    calendar: Optional[pd.DatetimeIndex] = None,
) -> pd.DataFrame:
    """label_arrays 的 DataFrame 版: index 同 data, 一列一个 label.

    canonical=True 时列名统一换成 canonical 名 (传旧名也一样)。
    """
    arrs = label_arrays(data, labels, asset_col, time_col,
                        tradable_entry=tradable_entry, calendar=calendar)
    cols = {k: (LabelSpec.parse(k).name if canonical else k) for k in arrs}
    return pd.DataFrame({cols[k]: v for k, v in arrs.items()}, index=data.index)


# =============================================================================
#  回测: 逐 bar 的三段成交收益
# =============================================================================
def execution_returns(
    data: pd.DataFrame,
    execution: Union[str, ExecutionSpec] = "open2open",
    asset_col: str = "asset",
    assume_sorted: bool = False,
    time_col: str = "date",
) -> pd.DataFrame:
    """回测引擎用的逐 bar 收益, index 同 data:

        ret           = close(d)  / close(d-1) - 1
        entry_ret     = close(d)  / 建仓价(d)  - 1     买入当日, 成交价→收盘
        exit_ret      = 平仓价(d) / close(d-1) - 1     卖出当日, 昨收→成交价
        overnight_ret = open(d)   / close(d-1) - 1     (gap_filter 用, 与口径无关)
        intradaily_ret= close(d)  / open(d)    - 1

    链起来 = 建仓价(建仓日) → close → ... → close → 平仓价(卖出日), 与
    label_arrays 的前瞻收益是同一对价格。close(d-1) 是该票上一根 bar 的收盘。
    """
    spec = ExecutionSpec.parse(execution)
    order = None if assume_sorted else _sort_order(data, asset_col, time_col)
    df = data if order is None else data.iloc[order]
    codes = _group_codes(df[asset_col].values)

    close = df["adj_close"].values
    prev_close = shift_within(close, codes, -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        res = {
            "ret": close / prev_close - 1.0,
            "entry_ret": close / df[spec.entry_price].values - 1.0,
            "exit_ret": df[spec.exit_price].values / prev_close - 1.0,
            "overnight_ret": df["adj_open"].values / prev_close - 1.0,
            "intradaily_ret": close / df["adj_open"].values - 1.0,
        }
    if order is not None:
        for k, v in res.items():
            back = np.empty_like(v)
            back[order] = v
            res[k] = back
    return pd.DataFrame(res, index=data.index)


# =============================================================================
#  3. 建仓可成交掩码
# =============================================================================
# tradable_entry 需要的额外列 (is_st 缺省按 False)
ENTRY_FIELDS = ("adj_pre_close", "adj_factor", "adj_low", "amount")

_CHINEXT_20PCT_FROM = np.datetime64("2020-08-24")
# 建仓价 → 判断"涨停买不进"用的价格列: 点价看自己, 均价看窗口最低价 (整段封死才算买不到)
_LIMIT_PRICE_COL = {"adj_open": "adj_open", "adj_close": "adj_close", "adj_vwap": "adj_low",
                    "adj_p1000": "adj_p1000", "adj_p1130": "adj_p1130",
                    "adj_v1000": "adj_l1000", "adj_v1130": "adj_l1130"}


def limit_up_pct(assets, dates, is_st=None) -> np.ndarray:
    """逐行涨跌幅限制 (见模块 docstring)."""
    a = pd.Series(np.asarray(assets, dtype=object)).astype(str)
    d = pd.to_datetime(np.asarray(dates)).values
    st = np.zeros(len(a), dtype=bool) if is_st is None else np.asarray(is_st, dtype=bool)
    code = a.str[:3].values
    bj = a.str.endswith(".BJ").values
    star = np.isin(code, ["688", "689"]) & ~bj
    gem = np.isin(code, ["300", "301"]) & ~bj
    pct = np.where(st, 0.05, 0.10)
    pct = np.where(gem & (d >= _CHINEXT_20PCT_FROM), 0.20, pct)
    pct = np.where(star, 0.20, pct)
    pct = np.where(bj, 0.30, pct)
    return pct


def entry_blocked(
    df: pd.DataFrame,
    entry_price: str,
    entry_lag: int,
    codes: np.ndarray,
    asset_col: str = "asset",
    time_col: str = "date",
    calendar: Optional[pd.DatetimeIndex] = None,
) -> np.ndarray:
    """信号行 T 的建仓 bar (T+entry_lag) 是否买不进去; df 须已按 (asset, date) 排序."""
    def lead(v):
        return shift_within(v, codes, entry_lag)

    dates = pd.to_datetime(df[time_col]).values.astype("datetime64[ns]")
    blocked = np.zeros(len(df), dtype=bool)

    # 1) 建仓日停牌: 按交易日历的序号数, 本该在 pos+lag 建仓, 实际那根 bar 不在那天
    if entry_lag > 0 and len(df):
        if calendar is None:
            from quantlib.data.store import trading_calendar
            lo, hi = pd.Timestamp(dates.min()), pd.Timestamp(dates.max())
            calendar = trading_calendar(lo.strftime("%Y%m%d"), hi.strftime("%Y%m%d"))
        cal = pd.DatetimeIndex(calendar).union(pd.DatetimeIndex(np.unique(dates))).values
        pos = np.searchsorted(cal, dates).astype("float64")
        blocked |= lead(pos) != pos + entry_lag          # 后面没有 bar 时 NaN != x 也算
    if "amount" in df.columns:
        with np.errstate(invalid="ignore"):
            blocked |= lead(df["amount"].values) <= 0

    # 2) 建仓价在涨停价上
    px_col = _LIMIT_PRICE_COL[entry_price]
    need = [c for c in (px_col, "adj_pre_close", "adj_factor") if c not in df.columns]
    if need:
        raise KeyError(f"tradable_entry 需要列 {need}, 用 quantlib.data.labels.attach_entry_fields() 补")
    f = df["adj_factor"].values.astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        px = lead(df[px_col].values.astype("float64") / f)
        pre = lead(df["adj_pre_close"].values.astype("float64") / f)
        is_st = df["is_st"].values.astype(bool) if "is_st" in df.columns else None
        # 每行按自己的日期 / ST 状态算涨跌幅, 再平移到建仓 bar
        pct = lead(limit_up_pct(df[asset_col].values, dates, is_st))
        up = np.floor(pre * (1.0 + pct) * 100.0 + 0.5 + 1e-6) / 100.0
        blocked |= px >= up - 0.005
    return blocked


def _load_st_flags(start: str, end: str, st_dir: str = ST_DIR) -> pd.DataFrame:
    """dataset/raw/equity/st 区间内的 (asset, date) → is_st=True."""
    if not os.path.isdir(st_dir):
        return pd.DataFrame(columns=["asset", "date", "is_st"])
    files = sorted(f for f in os.listdir(st_dir) if f.endswith(SHARD_SUFFIX)
                   and start <= f[:8] <= end)
    if not files:
        return pd.DataFrame(columns=["asset", "date", "is_st"])
    st = pd.concat([pd.read_parquet(os.path.join(st_dir, f), columns=["asset", "date", "type_name"])
                    for f in files], ignore_index=True)
    st = st[st["type_name"].notna()].drop_duplicates(["asset", "date"])
    return pd.DataFrame({"asset": st["asset"].values,
                         "date": pd.to_datetime(st["date"]).values, "is_st": True})


def attach_entry_fields(
    data: pd.DataFrame,
    asset_col: str = "asset",
    time_col: str = "date",
    entry_prices: Sequence[str] = (),
) -> pd.DataFrame:
    """补齐 tradable_entry 需要的列: adj_bar 里的 ENTRY_FIELDS + ST 标记 is_st.

    entry_prices: 建仓价列; 按它们判断涨停用的列 (_LIMIT_PRICE_COL, 如上午均价对应的窗口最低价) 一并补上。
    """
    from quantlib.data.store import load_adj_bar

    out = data.copy()
    out[time_col] = pd.to_datetime(out[time_col])
    sd = out[time_col].min().strftime("%Y%m%d")
    ed = out[time_col].max().strftime("%Y%m%d")
    fields = list(dict.fromkeys([*ENTRY_FIELDS, *(_LIMIT_PRICE_COL[p] for p in entry_prices)]))
    missing = [c for c in fields if c not in out.columns]
    if missing:
        px = load_adj_bar(sd, ed, assets=out[asset_col].unique().tolist(), columns=missing)
        px = px.rename(columns={"asset": asset_col, "date": time_col})
        out = out.merge(px, on=[asset_col, time_col], how="left")
    if "is_st" not in out.columns:
        st = _load_st_flags(sd, ed).rename(columns={"asset": asset_col, "date": time_col})
        out = out.merge(st, on=[asset_col, time_col], how="left")
        out["is_st"] = out["is_st"].notna()              # 左连接后: ST 的行为 True, 其余 NaN
    return out
