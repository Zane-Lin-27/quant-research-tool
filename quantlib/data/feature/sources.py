"""
因子输入数据源抽象层 (Dataset Source)
=====================================

把"因子从哪读数据"从 FactorUpdater 里剥离出来, 让不同频率的原始数据可以插到
同一套计算/存储流水线上.

两种取数粒度 (granularity):
    * "panel" : 一次性给出跨日面板, 计算函数看到全量历史 (日频因子, 需要 rolling)
    * "day"   : 逐日给出单日数据, 计算函数只能看到当天 (日内因子, 天然不跨日)

无论哪种源, 因子的**输出**都是日频 (asset, date, value), 因此存储层
(FactorStore / dataset/{feature,label,base}) 完全复用, 不需要为分钟频单开一套.

新增一个频率 (例如 5min / tick) 只需:
    1. quantlib/data/feature/registry.py 里加一个 SOURCE_XXX 常量
    2. 这里实现一个 source 类 (照抄 Intraday1minSource) 并注册进 SOURCES
    3. 因子用 FactorMeta(source=SOURCE_XXX) 注册
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quantlib.data.base.bar import apply_adj_factor, load_adj_factor
from quantlib.data.base.cyq import _TR_MAX, CYQ_DECAY, CYQ_LOG_STEP, CYQ_TURNOVER_COL, CyqStore
from quantlib.data.base.cyq_perf import ChipDay, read_chip_day
from quantlib.data.feature.registry import SOURCE_1MIN, SOURCE_CYQ, SOURCE_CYQ_DISP, SOURCE_DAILY
from quantlib.data.paths import (
    ASSETS_PATH, BAR_DIR, CYQ_DIR, CYQ_DISP_DIR, INTRADAY_1MIN_DIR, RATIO_DIR, SHARD_SUFFIX, ST_DIR, SUSPEND_DIR,
)
from quantlib.data.store.readers import list_day_keys, load_shards  # noqa: F401  (list_day_keys 供 updater 用)

DEFAULT_ASSET_COL = "asset"
DEFAULT_DATE_COL = "date"


# =============================================================================
#  日频面板源 (现有行为, 原样封装)
# =============================================================================
# 日频因子的输入面板 (原根目录 data_loader.prepare_dataset, 逻辑未改, 只换了路径常量):
# bar ⋈ ratio ⋈ adj_factor ⋈ assets.list_date ⋈ st.type_name ⋈ suspend.suspend_type, 再复权。
# adj_factor 取自 base/adj_bar (raw/equity/adjfactor 2026-11-21 退役, 两者逐位相同)。
# ratio (daily_basic) 里面板用不到的列, 读的时候就不读 (float_share / free_share 2026-12-05 起读: FREE_FLOAT_RATIO 要用)
_RATIO_UNUSED = {"close", "total_share", "total_mv", "turnover_rate"}


def _shard_columns(dirpath: str, start_date=None, end_date=None) -> List[str]:
    """区间内第一个分片的列名 (raw 各表的 schema 逐日一致), 不含 pandas 的索引列."""
    first = list_day_keys(dirpath, start_date, end_date)[0]
    names = pq.read_schema(os.path.join(dirpath, f"{first}{SHARD_SUFFIX}")).names
    return [c for c in names if not c.startswith("__index_level_")]


def prepare_dataset(start_date="20160101", end_date=None):
    fields_merged = ["asset", "date"]
    markets = pd.read_parquet(ASSETS_PATH, columns=["asset", "list_date"])
    bar = load_shards(BAR_DIR, start_date, end_date)
    adjfactor = load_adj_factor(start_date, end_date)
    ratio_cols = [c for c in _shard_columns(RATIO_DIR, start_date, end_date) if c not in _RATIO_UNUSED]
    ratio = load_shards(RATIO_DIR, start_date, end_date, columns=ratio_cols)

    dataset = bar.merge(
        ratio, on=fields_merged, how="left"
    ).merge(
        adjfactor, on=fields_merged, how="left"
    ).merge(
        markets, on=["asset"], how="left",
    )

    stls = load_shards(ST_DIR, start_date, end_date, columns=["asset", "date", "type_name"])
    suspend = load_shards(SUSPEND_DIR, start_date, end_date, columns=["asset", "date", "suspend_type"])

    dataset = dataset.sort_values(by=fields_merged).merge(
        stls, on=fields_merged, how="left",
    ).merge(
        suspend, on=fields_merged, how="left",
    )
    
    ## 处理复权数据 (与 adj_bar 共用 quantlib.data.base.bar 的同一份实现; 列顺序沿用历史)
    adj = apply_adj_factor(dataset, ("open", "high", "low", "pre_close", "close", "vwap"))
    for col in adj.columns:
        dataset[col] = adj[col]
    dataset.drop(columns=["vwap", "adj_factor", "open", "high", "low", "close", "pre_close"], axis=1, inplace=True)
    return dataset\
        .sort_values(fields_merged)\
        .drop_duplicates(fields_merged, keep="last")\
        .reset_index(drop=True)


class DailyPanelSource:
    """日频面板: prepare_dataset 的薄封装.

    计算函数拿到的是 [asset, date, adj_open, ..., circ_mv, ret, ...] 的跨日面板,
    可以自由做 rolling / shift.
    """

    name = SOURCE_DAILY
    granularity = "panel"

    def prepare(self, start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
        return prepare_dataset(start_date=start_date, end_date=end_date)


# =============================================================================
#  日内 1min 源
# =============================================================================
@dataclass
class IntradayContext:
    """传给日内因子计算函数的上下文 (对应日频的 FactorOperator 位置)."""

    date: str                       # yyyymmdd
    asset_col: str = DEFAULT_ASSET_COL
    time_col: str = "time"
    source: Optional["Intraday1minSource"] = None
    # 同一天的多个因子共用一个 ctx (updater 逐因子串行调用), 日线参考量缓存在这里, 只读一次盘
    cache: Dict[object, object] = field(default_factory=dict, repr=False)

    @property
    def timestamp(self) -> pd.Timestamp:
        return pd.Timestamp(self.date)

    # ---- 日线参考量 (dataset/base/adj_bar, 后复权) ----
    # 日内因子只看当天的 1min bar, 但"今天相对前几天的位置"这类因子需要前几日的日线
    # 作参照。这里只给 ctx.date **之前**的日线 (不含当日), 不会引入前视;
    # 当日的 adj_factor 是除权日开盘前就确定的, 也可以用。
    def adj_factor(self) -> pd.Series:
        """当日后复权因子, index=asset. 1min 原始价 × adj_factor = 与 adj_bar 同口径的后复权价."""
        key = ("adj_factor",)
        if key not in self.cache:
            from quantlib.data.store.readers import load_adj_bar
            df = load_adj_bar(self.date, self.date, columns=["adj_factor"])
            self.cache[key] = df.set_index(self.asset_col)["adj_factor"]
        return self.cache[key]

    def daily_bar(self, columns: Sequence[str] = ("pre_close", "open", "close")) -> pd.DataFrame:
        """当日原始日线 (dataset/raw/equity/bar, 不复权), index=asset。pre_close 是交易所除权参考价。

        用当日的开 / 收盘价不算前视: 日内因子本身就在当日收盘后计算。没有当日分片 → 空表。
        """
        key = ("daily_bar", tuple(columns))
        if key not in self.cache:
            from quantlib.data.paths import BAR_DIR
            path = os.path.join(BAR_DIR, f"{self.date}{SHARD_SUFFIX}")
            if os.path.exists(path):
                df = pd.read_parquet(path, columns=[self.asset_col, *columns])
                out = df.set_index(self.asset_col)[list(columns)].astype("float64")
            else:
                out = pd.DataFrame(columns=list(columns), dtype="float64")
            self.cache[key] = out
        return self.cache[key]

    def prev_daily(
        self, n: int, columns: Sequence[str] = ("adj_open", "adj_close"), max_days: int = 20,
    ) -> pd.DataFrame:
        """每只票在 ctx.date 之前最近 n 个有日线的交易日 (停牌日 adj_bar 里没有, 自动跳过).

        只往前找 max_days 个交易日; 找不满 n 天的票只返回已有的几行, 由调用方决定要不要。
        Returns: [asset, date, lag, *columns], lag=1 是最近一天。
        """
        key = ("prev_daily", n, tuple(columns), max_days)
        if key not in self.cache:
            from quantlib.data.store.readers import load_adj_bar
            prev = _calendar_before(self.date, max_days)
            if not prev:
                out = pd.DataFrame(columns=[self.asset_col, DEFAULT_DATE_COL, "lag", *columns])
            else:
                df = load_adj_bar(prev[0], prev[-1], columns=list(columns))
                df = df.sort_values([self.asset_col, DEFAULT_DATE_COL])
                df["lag"] = df.groupby(self.asset_col).cumcount(ascending=False) + 1
                out = df.loc[df["lag"] <= n].reset_index(drop=True)
            self.cache[key] = out
        return self.cache[key]

    # ---- 跨日分钟矩阵 (见模块下方 "分钟矩阵" 一节) ----
    # 只回看 ctx.date 之前的交易日 (不含当日), 当日自己的矩阵另取, 不会把今天混进历史基准。
    # 同一天的多个因子共用 ctx, 立方体 / 统计量在 ctx.cache 里只算一次。
    def minute_matrix(self, col: str = "vol") -> MinuteMatrix:
        """当日 资产 × 241 分钟槽 矩阵 (float32, 只读); 也会进缓存, 之后几天回看时直接复用."""
        return self.source.minute_matrix(self.date, col)

    def prev_minute_cube(self, n: int, col: str = "vol", assets=None) -> MinuteCube:
        """ctx.date 之前最近 n 个交易日 (按交易日历, 不含当日) 的分钟矩阵叠成 (n, 资产, 241).

        assets: 行的资产顺序, 默认当日有 bar 的票 (= ctx.minute_matrix(col).assets)。
        某票某天停牌 / 那天没有 1min 分片 → 对应格子 NaN (available 标出缺分片的日子)。
        """
        if assets is None:
            assets = self.minute_matrix(col).assets
        assets = pd.Index(assets, name=self.asset_col)
        key = ("prev_minute_cube", n, col, tuple(assets))
        if key not in self.cache:
            days = tuple(_calendar_before(self.date, n))
            values = np.full((len(days), len(assets), MINUTE_SLOTS), np.nan, dtype=np.float32)
            available = np.zeros(len(days), dtype=bool)

            def _get(day):
                try:
                    return self.source.minute_matrix(day, col)
                except FileNotFoundError:
                    return None
            # 冷启动时缺的分片并行读 (解压 / 解码释放 GIL); 都在缓存里时就是 n 次字典查找
            with ThreadPoolExecutor(MINUTE_READ_WORKERS) as pool:
                mats = list(pool.map(_get, days))
            for k, m in enumerate(mats):
                if m is None:
                    continue
                idx = m.assets.get_indexer(assets)
                hit = idx >= 0
                values[k, hit] = m.values[idx[hit]]
                available[k] = True
            values.flags.writeable = False
            self.cache[key] = MinuteCube(days, assets, values, available)
        return self.cache[key]

    def minute_stats(self, n: int = 20, col: str = "vol", min_count: Optional[int] = None,
                     assets=None) -> MinuteStats:
        """每只票每个分钟槽在 ctx.date 之前 n 个交易日上的 均值 / 标准差 (ddof=1) / 有效天数.

        min_count: 有效天数下限, 不足的格子 mean / std 为 NaN; 默认 ceil(0.75 n) (n=20 时 15)。
        用法 (今天每分钟成交量相对过去 20 天同一时刻的 z 值):
            st = ctx.minute_stats(20, "vol")
            z = st.zscore(ctx.minute_matrix("vol"))      # (资产, 241), 行 = st.assets
        """
        if min_count is None:
            min_count = max(2, int(np.ceil(0.75 * n)))
        cube = self.prev_minute_cube(n, col, assets)
        key = ("minute_stats", n, col, min_count, tuple(cube.assets))
        if key not in self.cache:
            self.cache[key] = minute_stats_from_cube(cube, min_count)
        return self.cache[key]

    # ---- 常用的按 asset 分组工具, 避免每个因子重复写 groupby ----
    def by_asset(self, bars: pd.DataFrame):
        return bars.groupby(self.asset_col, sort=True)

    def corr_by_asset(
        self, bars: pd.DataFrame, x: str, y: str, method: str = "spearman"
    ) -> pd.Series:
        """按 asset 计算当日 x 与 y 的截面相关系数.

        等价于 bars.groupby(asset)[[x, y]].corr(method) 取交叉项, 但走向量化路径,
        5000 只票的单日数据上比 groupby-corr 快一个量级.
        """
        if method == "spearman":
            gx = bars.groupby(self.asset_col)[x].rank()
            gy = bars.groupby(self.asset_col)[y].rank()
        elif method == "pearson":
            gx, gy = bars[x], bars[y]
        else:
            raise ValueError(f"不支持的 method: {method}")

        t = pd.DataFrame({
            self.asset_col: bars[self.asset_col].values,
            "x": np.asarray(gx, dtype="float64"),
            "y": np.asarray(gy, dtype="float64"),
        })
        g = t.groupby(self.asset_col)
        t["x"] -= g["x"].transform("mean")
        t["y"] -= g["y"].transform("mean")
        t["xy"] = t["x"] * t["y"]
        t["xx"] = t["x"] ** 2
        t["yy"] = t["y"] ** 2
        s = t.groupby(self.asset_col)[["xy", "xx", "yy"]].sum()
        den = np.sqrt(s["xx"] * s["yy"]).replace(0, np.nan)
        return s["xy"] / den


@lru_cache(maxsize=1)
def _calendar_keys() -> tuple:
    from quantlib.data.store.readers import trading_calendar
    return tuple(trading_calendar().strftime("%Y%m%d"))


def _calendar_before(day_key: str, n: int) -> List[str]:
    """day_key 之前 (不含) 的最近 n 个交易日, 升序 yyyymmdd."""
    keys = _calendar_keys()
    if keys and day_key > keys[-1]:              # 进程启动后日历又更新了
        _calendar_keys.cache_clear()
        keys = _calendar_keys()
    i = int(np.searchsorted(keys, day_key))
    return list(keys[max(0, i - n):i])


# =============================================================================
#  分钟矩阵: 跨日回看同一分钟时刻 (如过去 20 天每个 10:31 的成交量)
# =============================================================================
# 一天的 1min bar 铺成 资产 × 241 个分钟槽 的稠密矩阵 (float32, 没有 bar 的格子为 NaN);
# 槽号: 09:30=0 ... 11:30=120, 13:01=121 ... 15:00=240 (跳午休; 北交所 15:00 之后的盘后段丢弃)。
# 原始分片每只票每天固定 241 根 bar, 无成交的分钟 vol=0 (占 ~3%), 所以 NaN 只出现在停牌 / 缺分片。
#
# 矩阵按 (根目录, 日期, 列) 做进程级 LRU 缓存: 相邻交易日的 20 日窗口重叠 19 天, 逐日 / 多线程
# 推进时每个分片只读一次 (并发缺同一天时只有一个线程读, 见 _minute_matrix_cached)。缓存的是稠密数组 (一天一列 ~5MB), 不是 DataFrame —— asset / time
# 字符串列一天就上百 MB, 缓存 20 多天会撑爆内存。缓存出来的数组只读, 要改先 copy。
MINUTE_SLOTS = 241
MINUTE_LABELS = tuple(
    [f"{(570 + i) // 60:02d}:{(570 + i) % 60:02d}" for i in range(121)]       # 09:30 ~ 11:30
    + [f"{(781 + i) // 60:02d}:{(781 + i) % 60:02d}" for i in range(120)]     # 13:01 ~ 15:00
)
MINUTE_CACHE_SIZE = 64      # 缓存的 (日期, 列) 矩阵个数上限, 约 350MB; 20 日窗口 × 4 线程错开绰绰有余
MINUTE_READ_WORKERS = 4     # prev_minute_cube 冷启动时并行读分片的线程数


def session_minute(time) -> np.ndarray:
    """"HH:MM" → 分钟槽号: 09:30=0, 11:30=120, 13:01=121, 15:00=240 (跳过午休); 槽外时刻 (盘前 / 午休 / 盘后) 为 -1."""
    codes, uniq = pd.factorize(pd.Series(time))
    mins = np.array([int(t[:2]) * 60 + int(t[3:5]) for t in uniq], dtype=np.int64)
    slot = np.where(mins >= 13 * 60, mins - 13 * 60 + 120, mins - (9 * 60 + 30))
    ok = ((mins >= 570) & (mins <= 690)) | ((mins >= 781) & (mins <= 900))
    return np.where(ok, slot, -1)[codes]


@dataclass(frozen=True)
class MinuteMatrix:
    """一天一列的 资产 × 分钟槽 矩阵: values[i, s] = assets[i] 在第 s 个分钟槽的值."""
    day: str
    assets: pd.Index
    values: np.ndarray              # (len(assets), MINUTE_SLOTS) float32, 只读

    def align(self, assets) -> np.ndarray:
        """按给定资产顺序取行 (当天没有的票整行 NaN), 返回新的 float64 数组."""
        idx = self.assets.get_indexer(pd.Index(assets))
        out = self.values[np.maximum(idx, 0)].astype("float64")
        out[idx < 0] = np.nan
        return out

    def to_frame(self) -> pd.DataFrame:
        """index=asset, columns=MINUTE_LABELS 的宽表 (调试 / 画图用)."""
        return pd.DataFrame(self.values, index=self.assets, columns=list(MINUTE_LABELS))


@dataclass(frozen=True)
class MinuteCube:
    """连续 n 个交易日的分钟矩阵叠在一起, 行按同一组资产对齐."""
    days: tuple                     # 升序 yyyymmdd, 最后一个最近
    assets: pd.Index
    values: np.ndarray              # (len(days), len(assets), MINUTE_SLOTS) float32; 停牌 / 缺分片为 NaN
    available: np.ndarray           # (len(days),) bool: 当天 1min 分片是否存在


@dataclass(frozen=True)
class MinuteStats:
    """每只票每个分钟槽在过去 n 个交易日上的均值 / 标准差 (ddof=1) / 有效天数.

    有效天数 < min_count 的格子 mean / std 为 NaN (count 照实给)。
    """
    days: tuple
    assets: pd.Index
    mean: np.ndarray                # (len(assets), MINUTE_SLOTS) float64
    std: np.ndarray
    count: np.ndarray               # int
    min_count: int

    def zscore(self, today: MinuteMatrix) -> np.ndarray:
        """今天每个分钟槽相对历史同一时刻的 z 值; std=0 (如历史全是 0 成交) 记 NaN."""
        std = np.where(self.std > 0, self.std, np.nan)
        return (today.align(self.assets) - self.mean) / std


def _dict_codes(col, sort: bool = True):
    """pyarrow 字典列 (可多 chunk, 各自一套字典) → (全局编码 int64, 去重值); 空值编码 -1.

    读盘时 read_dictionary 直接拿整数编码, 不在 130 万行字符串上做 factorize (单分片省 ~0.07s)。
    """
    dicts = [np.asarray(c.dictionary.to_pylist(), dtype=object) for c in col.chunks]
    uniq = pd.unique(np.concatenate(dicts)) if dicts else np.array([], dtype=object)
    if sort:
        uniq = np.sort(uniq)
    index = pd.Index(uniq)
    parts = []
    for c, d in zip(col.chunks, dicts):
        idx = c.indices.fill_null(-1).to_numpy().astype(np.int64)
        remap = index.get_indexer(d)
        parts.append(np.where(idx >= 0, remap[np.maximum(idx, 0)], -1))
    codes = np.concatenate(parts) if parts else np.array([], dtype=np.int64)
    return codes, uniq


def _read_minute_matrix(path: str, day: str, col: str, asset_col: str, time_col: str) -> MinuteMatrix:
    tb = pq.read_table(path, columns=[asset_col, time_col, col], read_dictionary=[asset_col, time_col])
    a_codes, assets = _dict_codes(tb.column(asset_col))
    t_codes, times = _dict_codes(tb.column(time_col), sort=False)
    slot_of = np.r_[session_minute(times), -1] if len(times) else np.array([-1])
    slot = slot_of[t_codes]                                     # 空的 time (编码 -1) 落到末尾的 -1
    keep = (slot >= 0) & (a_codes >= 0)
    values = np.full((len(assets), MINUTE_SLOTS), np.nan, dtype=np.float32)
    values[a_codes[keep], slot[keep]] = tb.column(col).to_numpy().astype("float64")[keep]
    values.flags.writeable = False
    return MinuteMatrix(day, pd.Index(assets, name=asset_col), values)


# 进程级 LRU, 线程安全且同一分片只读一次: 几个线程同时缺同一天时, 只有一个去读, 其余等它
# (冷启动 4 线程各要 20 天, 不这样会把每个分片重复读 3~4 遍)。缺分片抛 FileNotFoundError, 不缓存。
_minute_cache: "OrderedDict[tuple, MinuteMatrix]" = OrderedDict()
_minute_inflight: Dict[tuple, threading.Event] = {}
_minute_lock = threading.Lock()
_minute_counts = {"hits": 0, "misses": 0}


def _minute_matrix_cached(path: str, day: str, col: str, asset_col: str, time_col: str) -> MinuteMatrix:
    key = (path, col, asset_col, time_col)
    while True:
        with _minute_lock:
            hit = _minute_cache.get(key)
            if hit is not None:
                _minute_cache.move_to_end(key)
                _minute_counts["hits"] += 1
                return hit
            event = _minute_inflight.get(key)
            owner = event is None
            if owner:
                event = _minute_inflight[key] = threading.Event()
        if not owner:
            event.wait()            # 读完了就回到循环开头命中缓存; 读失败则自己再读一次 (同样抛错)
            continue
        try:
            m = _read_minute_matrix(path, day, col, asset_col, time_col)
        except BaseException:
            with _minute_lock:
                _minute_inflight.pop(key, None)
            event.set()
            raise
        with _minute_lock:
            _minute_cache[key] = m
            _minute_counts["misses"] += 1
            while len(_minute_cache) > MINUTE_CACHE_SIZE:
                _minute_cache.popitem(last=False)
            _minute_inflight.pop(key, None)
        event.set()
        return m


def minute_cache_info() -> dict:
    """缓存命中统计: {hits, misses (= 实际读盘次数), size, maxsize}."""
    with _minute_lock:
        return {**_minute_counts, "size": len(_minute_cache), "maxsize": MINUTE_CACHE_SIZE}


def clear_minute_cache() -> None:
    """清空分钟矩阵缓存 (改了原始分片、或要释放内存时)."""
    with _minute_lock:
        _minute_cache.clear()
        _minute_counts.update(hits=0, misses=0)


def minute_stats_from_cube(cube: MinuteCube, min_count: int) -> MinuteStats:
    """立方体沿日期轴的均值 / 标准差 (两遍法, float64 累加; 按资产分块, 临时内存 < 50MB)."""
    n_assets = len(cube.assets)
    mean = np.full((n_assets, MINUTE_SLOTS), np.nan)
    std = np.full((n_assets, MINUTE_SLOTS), np.nan)
    count = np.zeros((n_assets, MINUTE_SLOTS), dtype=np.int64)
    step = 1000
    for lo in range(0, n_assets, step):
        x = cube.values[:, lo:lo + step].astype("float64")
        ok = ~np.isnan(x)
        cnt = ok.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(ok, x, 0.0).sum(axis=0) / cnt
            ss = np.where(ok, (x - m) ** 2, 0.0).sum(axis=0)
            s = np.sqrt(ss / (cnt - 1))
        enough = cnt >= min_count
        mean[lo:lo + step] = np.where(enough, m, np.nan)
        std[lo:lo + step] = np.where(enough & (cnt >= 2), s, np.nan)
        count[lo:lo + step] = cnt
    return MinuteStats(cube.days, cube.assets, mean, std, count, min_count)


class Intraday1minSource:
    """dataset/raw/equity/1min/<yyyymmdd>.parquet.gzip 的逐日读取器.

    原始列: asset, date, time, open, close, high, low, vol, amount
    (SH/SZ 每日 241 根 bar, BJ 约 271 根; time 是 "HH:MM" 字符串, 可直接比较)
    load_day 额外做三件事:
        * 按 (asset, time) 排序 —— 日内因子普遍依赖 bar 的时间顺序
        * 补 vwap = amount / vol (vol<=0 置 NaN)
        * 补 ret = 同一 asset 的 close 对数收益 (首根 bar 为 NaN)

    注: 日内复权无意义 —— adj_factor 在同一交易日内是常数, 对收益率/比值类
    因子完全不影响, 因此这里不做复权. 要和前几日的价位比较时, 用
    ctx.adj_factor() 把 1min 价折成后复权, 再和 ctx.prev_daily() 的 adj_bar 比。

    分片由 cli 的 --raw 抓取 (quantlib.data.raw.fetch.update_1min, tushare stk_mins),
    本 source 只负责消费: 缺哪天就少算哪天.
    """

    name = SOURCE_1MIN
    granularity = "day"

    def __init__(
        self,
        root: str = INTRADAY_1MIN_DIR,
        asset_col: str = DEFAULT_ASSET_COL,
        time_col: str = "time",
    ):
        self.root = root
        self.asset_col = asset_col
        self.time_col = time_col

    def list_days(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> List[str]:
        return list_day_keys(self.root, start_date, end_date)

    def shard_path(self, day_key: str) -> str:
        return os.path.join(self.root, f"{day_key}{SHARD_SUFFIX}")

    def load_day(
        self,
        day_key: str,
        columns: Optional[Sequence[str]] = None,
        assets: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """读一天的 1min bar.

        columns: 只读这些原始列 (asset / time 总会读, 排序要用); 派生列 vwap / ret
                 在其原始列 (amount+vol / close) 被读到时照常补上。
        assets:  只读这些票 (下推到 parquet 读取, 少解码、少占内存)。
        """
        cols = None
        if columns is not None:
            derived = {"vwap": ("amount", "vol"), "ret": ("close",)}
            need = [self.asset_col, self.time_col]
            for c in columns:
                need += list(derived.get(c, (c,)))
            cols = list(dict.fromkeys(need))
        filters = [(self.asset_col, "in", list(assets))] if assets is not None else None
        df = pd.read_parquet(self.shard_path(day_key), columns=cols, filters=filters)
        df = df.sort_values([self.asset_col, self.time_col]).reset_index(drop=True)

        if "amount" in df.columns and "vol" in df.columns:
            vol = df["vol"].astype("float64")
            df["vwap"] = df["amount"].astype("float64") / vol.where(vol > 0)
        if "close" in df.columns:
            prev = df.groupby(self.asset_col)["close"].shift()
            df["ret"] = np.log(df["close"] / prev)
        return df

    def minute_matrix(self, day_key: str, col: str = "vol") -> MinuteMatrix:
        """某天某列的 资产 × 分钟槽 矩阵 (进程级缓存); 没有这天的分片抛 FileNotFoundError."""
        path = self.shard_path(day_key)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return _minute_matrix_cached(path, day_key, col, self.asset_col, self.time_col)

    def context(self, day_key: str) -> IntradayContext:
        return IntradayContext(
            date=day_key,
            asset_col=self.asset_col,
            time_col=self.time_col,
            source=self,
        )


# =============================================================================
#  筹码分布源 (dataset/base/cyq)
# =============================================================================
@dataclass
class CyqContext:
    """传给筹码因子的上下文. 价格一律是当日不复权价 (与 cyq 分片的 price 同口径)."""

    date: str                       # yyyymmdd
    asset_col: str = DEFAULT_ASSET_COL
    source: Optional["CyqSource"] = None
    cache: Dict[object, object] = field(default_factory=dict, repr=False)

    @property
    def params(self) -> dict:
        """cyq 落盘参数 (window / log_step / decay / turnover_col ...)."""
        return self.source.params()

    @property
    def step(self) -> float:
        return float(self.params.get("log_step", CYQ_LOG_STEP))

    def _bar(self, day: Optional[str]) -> Optional[pd.DataFrame]:
        key = ("bar", day)
        if key not in self.cache:
            path = os.path.join(self.source.bar_dir, f"{day}{SHARD_SUFFIX}") if day else None
            out = None
            if path is not None and os.path.exists(path):
                b = pd.read_parquet(path, columns=[self.asset_col, "close", "pre_close"])
                out = b.drop_duplicates(self.asset_col, keep="last").set_index(self.asset_col)
            self.cache[key] = out
        return self.cache[key]

    def close(self) -> Optional[pd.Series]:
        """当日收盘价 (raw bar, 不复权), index=asset; 没有 bar 分片返回 None."""
        bar = self._bar(self.date)
        return None if bar is None else bar["close"]

    def eff_turnover(self) -> Optional[pd.Series]:
        """当日有效换手 a_t = A × 换手率 (与 cyq 递推同一个量, 截到 [0, 1)); 缺 ratio 分片返回 None."""
        key = ("eff_turnover",)
        if key not in self.cache:
            path = os.path.join(self.source.ratio_dir, f"{self.date}{SHARD_SUFFIX}")
            out = None
            if os.path.exists(path):
                col = self.params.get("turnover_col", CYQ_TURNOVER_COL)
                r = pd.read_parquet(path, columns=[self.asset_col, col])
                tr = r.drop_duplicates(self.asset_col, keep="last").set_index(self.asset_col)[col] / 100
                out = (tr * float(self.params.get("decay", CYQ_DECAY))).clip(0, _TR_MAX)
            self.cache[key] = out
        return self.cache[key]

    def prev_chips(self) -> Optional[ChipDay]:
        """前一交易日的筹码分布, 价位按 pre_close_t / close_{t-1} 折到**当日**不复权价.

        前一交易日没有 cyq 分片 (缺 1min / ratio) 或缺 bar 时返回 None; 前一天停牌的票不在里面。
        """
        key = ("prev_chips",)
        if key not in self.cache:
            prev = self.source.prev_day(self.date)
            out = None
            bar, prev_bar = self._bar(self.date), self._bar(prev)
            if prev is not None and bar is not None and prev_bar is not None:
                day = self.source.load_day(prev)
                scale = bar["pre_close"] / prev_bar["close"].reindex(bar.index)
                shift = np.repeat(day.log_values(scale), np.diff(day.starts))
                out = ChipDay(day.assets, day.starts, day.logp + shift, day.chip)
            self.cache[key] = out
        return self.cache[key]


class CyqSource:
    """dataset/base/cyq/<yyyymmdd>.parquet.gzip 的逐日读取器 (cyq 由 cli 的 --cyq 构建, 这里只消费).

    load_day 返回 ChipDay (按 asset, price 排好序的数组), 因子函数签名 fn(chips, ctx)。
    跨日只开放"前一交易日"(ctx.prev_chips), 与 cyq 递推的 C_{t-1} 对应。
    处置调整筹码 dataset/base/cyq_disp 格式相同, 用同一个类 (root / name 换掉) 注册成 SOURCE_CYQ_DISP。
    """

    name = SOURCE_CYQ
    granularity = "day"

    def __init__(self, root: str = CYQ_DIR, bar_dir: str = BAR_DIR, ratio_dir: str = RATIO_DIR,
                 asset_col: str = DEFAULT_ASSET_COL, name: str = SOURCE_CYQ):
        self.name = name
        self.root = root
        self.bar_dir = bar_dir
        self.ratio_dir = ratio_dir
        self.asset_col = asset_col

    def params(self) -> dict:
        return (CyqStore(self.root).read_manifest() or {}).get("params") or {}

    def list_days(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> List[str]:
        return list_day_keys(self.root, start_date, end_date)

    def prev_day(self, day_key: str) -> Optional[str]:
        """交易日历上的前一天, 且它有 cyq 分片; 否则 None."""
        prev = _calendar_before(day_key, 1)
        if not prev or not os.path.exists(os.path.join(self.root, f"{prev[-1]}{SHARD_SUFFIX}")):
            return None
        return prev[-1]

    def load_day(self, day_key: str) -> ChipDay:
        return read_chip_day(os.path.join(self.root, f"{day_key}{SHARD_SUFFIX}"), self.asset_col)

    def context(self, day_key: str) -> CyqContext:
        return CyqContext(date=day_key, asset_col=self.asset_col, source=self)


# =============================================================================
#  源注册表
# =============================================================================
SOURCES: Dict[str, object] = {
    SOURCE_DAILY: DailyPanelSource(),
    SOURCE_1MIN: Intraday1minSource(),
    SOURCE_CYQ: CyqSource(),
    SOURCE_CYQ_DISP: CyqSource(root=CYQ_DISP_DIR, name=SOURCE_CYQ_DISP),
}


def get_source(name: str):
    if name not in SOURCES:
        raise KeyError(f"未知数据源: {name}, 可选: {sorted(SOURCES)}")
    return SOURCES[name]
