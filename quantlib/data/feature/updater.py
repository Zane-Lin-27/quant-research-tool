"""
因子计算编排层 (raw 因子入库)
=============================

把 取数 → 计算 → upsert 串成可重复执行的流水线, 按 FactorMeta.source 自动分流:

    granularity="panel" (SOURCE_DAILY, 日频):
        先按交易日历比对各因子已落库的分片, 定出"谁缺哪些日期" → 没缺口的因子
        直接跳过, 不参与计算 → 有缺口的按各自 lookback 裁窗口, prepare_dataset
        只取真正需要的那段 → FactorOperator 做 rolling → 结果只保留缺失日期后 upsert.

    granularity="day"   (SOURCE_1MIN, 日内):
        逐个交易日读 1min bar → 每天把该日缺失的因子全算一遍 → 按日 upsert.
        因子只看得到当天数据 (当前 scope 不跨日), 所以不需要 lookback,
        缺哪天补哪天, 天然支持补历史空洞.
        天与天之间没有依赖, 因此这条线用线程池并行 (day_workers, 见下方常量);
        日频那条线是一次向量化的整段计算, 没有可并行的循环, 不受影响.

两种模式 (只有这两种, 没有第三个开关):
    * 增量 (默认)   : 只算没落过库的日期.
    * rebuild=True : 先删再重算. 给了 start/end 就只删重那段, 没给就整个因子重来.

不落库的试算: compute_factor_io (本文件末尾)
------------------------------------------
    from quantlib.data import compute_factor_io

    def my_factor(bars, ctx):                       # 与 factors_1min 里注册的函数签名相同
        last30 = bars[bars["time"] >= "14:30"]
        return last30.groupby("asset")["vol"].sum() / bars.groupby("asset")["vol"].sum()

    df = compute_factor_io(my_factor, "20240101", "20240331", columns=["vol"], workers=4)
    # -> [asset, date, my_factor] 长表, 按 (date, asset) 排序

fn(bars, ctx) 或 fn(bars) 每次拿到**一个交易日**的 1min bar (已按 (asset, time) 排序,
并补好 vwap / ret, 见 Intraday1minSource.load_day); 不需要 ctx 就只写一个参数。返回:
    * index=asset 的 Series                → 一列, 列名取 name 参数, 默认用函数名 (去掉 _f_ 前缀)
    * index=asset 的 DataFrame (可多列)     → 一次读盘算出多个因子
    * 含 asset 列的 DataFrame (可多列)
返回值里自带的 date 列会被丢掉, 日期由框架按当天统一写 (datetime64[ns])。
inf 当 NaN, 所有值列都是 NaN 的行丢掉 (与落库口径一致)。

要回看过去 n 天同一分钟时刻 (如 20 日同分钟成交量的标准差), 在 fn 里用 ctx.minute_stats(20, "vol") /
ctx.prev_minute_cube(n, col) / ctx.minute_matrix(col), 见 sources.py "分钟矩阵" 一节; 分钟矩阵有进程级缓存,
逐日推进时每个分片只读一次 (4 线程实测 42 天 12.8 秒, 峰值内存 ~2.4GB)。

试好的函数可以原样注册进 quantlib/data/feature/factors_1min.py, 走 `cli update` 落库;
FactorUpdater 的日内流水线与 compute_factor_io 共用同一套读盘 (load_day) 和返回值规整 (to_daily_frame)。
"""
from __future__ import annotations

import inspect
import os
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from quantlib.data.feature.sources import get_source, list_day_keys
from quantlib.data.feature.registry import (
    SOURCE_1MIN,
    SOURCE_DAILY,
    FactorMeta,
    FactorRegistry,
)
from quantlib.data.paths import DAILY_CALENDAR_DIR, locate_factor_root
from quantlib.data.store.sharded import (
    DEFAULT_ASSET_COL,
    DEFAULT_DATE_COL,
    DEFAULT_VALUE_DTYPE,
    FactorStore,
)
from quantlib.factor.operators import FactorOperator

__all__ = ["FactorUpdater", "compute_factor_io", "to_daily_frame", "DEFAULT_DAY_WORKERS"]

# 日内逐日计算的并行度 (天与天之间独立, 用线程池并行).
#
# 为什么是线程而不是进程: 实测 1min 数据上, 单日 1.16s 里读盘只占 0.11s, 其余是
# pandas 的排序/groupby —— 但这些操作大量在 numpy 里释放 GIL, 所以线程照样吃得到
# 并行. 30 天的实测 (8 核): 串行 1.00x / 线程x4 2.04x / 线程x8 2.17x /
# 进程x4 2.45x. 天花板 2.4x 左右, 卡在内存带宽 (每天要搬 300MB 的 bar), 再加核
# 没有收益. 进程池只多 20%, 却要求函数能 pickle 到子进程 —— notebook 里临时
# 定义的函数 / lambda 都用不了, 不划算.
#
# 默认 4: 每个 worker 手上一份当日 bar (全列约 300MB), 4 线程峰值 ~1.5GB,
# 在 16G 机器上安全. 机器内存大可以调高, 但过了 8 基本没有提升.
DEFAULT_DAY_WORKERS = 4


def to_daily_frame(
    values,
    day_key: str,
    asset_col: str = "asset",
    date_col: str = "date",
    name: str = "value",
) -> Optional[pd.DataFrame]:
    """把日内函数的单日返回值规整成 [asset, date, <值列...>].

    接受 index=asset 的 Series (值列叫 name; Series 自带的 name 多半是从原始列继承来的,
    不用) / DataFrame, 或含 asset 列的 DataFrame (保留其列名)。DataFrame 里自带的
    date 列丢掉, 日期统一按 day_key 写。值列转成数值 (转不了的记 NaN), inf 当 NaN,
    全部值列都为 NaN 的行丢掉。
    """
    if values is None:
        return None
    if isinstance(values, pd.Series):
        out = values.rename(name).rename_axis(asset_col).reset_index()
    elif isinstance(values, pd.DataFrame):
        if asset_col in values.columns:
            out = values.reset_index(drop=True)
        else:
            out = values.rename_axis(asset_col).reset_index()
    else:
        raise TypeError(f"日内函数必须返回 Series/DataFrame, 实际得到 {type(values).__name__}")

    out = out.drop(columns=[date_col], errors="ignore")      # 日期以 day_key 为准
    value_cols = [c for c in out.columns if c != asset_col]
    if not value_cols:
        raise ValueError(f"返回值里没有值列, 列为 {list(out.columns)}")
    for c in value_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=value_cols, how="all")
    out.insert(1, date_col, pd.Timestamp(day_key).as_unit("ns"))   # 默认是 [s], 与日频因子的 [ns] 对齐
    return out[[asset_col, date_col] + value_cols]


class _DailyPlan(NamedTuple):
    """单个日频因子的增量计划."""
    missing: List[str]   # 本次需要落库的交易日 (yyyymmdd, 升序)
    start: str           # 为算出 missing 所需的面板起点 (已含 lookback 回溯)


class FactorUpdater:
    """
    raw 因子的顶层编排器.

    主要场景:
        1. 增量更新: 两条流水线都是"先定日期, 再决定算不算" —— 已是最新的因子
           完全不进入计算, 全都最新时连原始数据都不加载
        2. 重算: rebuild=True 时先删掉目标区间的分片, 再从头算回来
    """

    def __init__(
        self,
        factor_root: Optional[str] = None,
        asset_col: str = DEFAULT_ASSET_COL,
        date_col: str = DEFAULT_DATE_COL,
        default_start_date: str = "20130101",
        incremental_buffer_days: int = 20,
        day_workers: int = DEFAULT_DAY_WORKERS,
    ):
        self.factor_root = factor_root
        self.asset_col = asset_col
        self.date_col = date_col
        self.default_start_date = default_start_date
        self.incremental_buffer_days = incremental_buffer_days
        self.day_workers = day_workers

    # ---------- 内部: 日频增量规划 (先定日期, 再决定算不算) ----------
    def _daily_calendar(
        self,
        end_date: Optional[str] = None,
        dataset: Optional[pd.DataFrame] = None,
    ) -> List[str]:
        """候选交易日列表 (yyyymmdd, 升序).

        外部传了 dataset 就以它自带的日期为准, 否则扫 raw 层 bar 的分片
        文件名 —— 只 listdir 不开文件, 和因子侧的 list_shard_keys 是同一套口径.

        这里**不**按 start_date 截断: lookback 回推要在完整日历上数格子, 截断了
        就回推不出 start_date 之前的那段上下文.
        """
        if dataset is not None:
            uniq = pd.to_datetime(pd.Series(dataset[self.date_col].unique()))
            days = sorted(uniq.dt.strftime("%Y%m%d").unique().tolist())
        else:
            days = list_day_keys(DAILY_CALENDAR_DIR, None, end_date)
        # 下界固定为 default_start_date; 上界的 end_date 已在 list_day_keys 里处理
        return [
            d for d in days
            if d >= self.default_start_date and (end_date is None or d <= end_date)
        ]

    def _plan_daily(
        self,
        names: Sequence[str],
        calendar: Sequence[str],
        rebuild: bool,
        start_date: Optional[str] = None,
    ) -> Dict[str, _DailyPlan]:
        """
        为每个日频因子算出"要落库哪些交易日" + "为此需要从哪天开始喂数据".

        规则:
            1. rebuild / 从未入库: 缺 calendar 上的全部日期 (新因子自动全量补历史).
            2. 已入库: 只缺 latest_date 之后的日期.
               —— 中间的历史空洞不自动回补: 一个 2013 年的空洞会把整段面板拽回
                  2013 年, 每次增量更新都要重算 13 年. 需要补洞请显式
                  --rebuild --start-date/--end-date 圈出那一段.
            3. start_date 只裁"要落库的日期", 不裁日历本身.
            4. 面板起点 = 首个缺失日在交易日历上**往前数 lookback + buffer 个交易日**.
        """
        cal_idx = {d: i for i, d in enumerate(calendar)}
        plans: Dict[str, _DailyPlan] = {}
        for name in names:
            meta = FactorRegistry.get_meta(name)
            keys = self._store(name).list_shard_keys()

            if rebuild or not keys:
                missing = list(calendar)
            else:
                latest = keys[-1]
                missing = [d for d in calendar if d > latest]
            if start_date:
                missing = [d for d in missing if d >= start_date]

            if not missing:
                plans[name] = _DailyPlan(missing=[], start="")
                continue

            back = meta.lookback + self.incremental_buffer_days
            i = cal_idx[missing[0]]
            plans[name] = _DailyPlan(missing=missing, start=calendar[max(0, i - back)])
        return plans

    def _factor_view(
        self,
        dataset: pd.DataFrame,
        op: FactorOperator,
        plan_start: str,
        panel_min: pd.Timestamp,
    ):
        """按因子自己的起点裁一段子面板; 不需要裁就直接复用共享的 op, 避免拷贝."""
        if not plan_start or pd.Timestamp(plan_start) <= panel_min:
            return dataset, op
        sub = dataset[dataset[self.date_col] >= pd.Timestamp(plan_start)]
        sub_op = FactorOperator(sub, asset_col=self.asset_col, time_col=self.date_col)
        return sub_op.data, sub_op

    def _store(self, name: str) -> FactorStore:
        return FactorStore(
            FactorRegistry.get_meta(name),
            root=self.factor_root,
            asset_col=self.asset_col,
            date_col=self.date_col,
        )

    def _check_sources(self, names: Sequence[str]) -> None:
        """拦住"换了数据源却做增量更新"的情况.

        因子的 source 换掉 (例如 2026-09 日内数据从 15min 切到 1min) 之后, 已落库
        的历史值是旧源算的, 新算的日期是新源算的 —— RV / Parkinson 这类逐 bar
        求和的因子量纲直接差一个量级, 混在同一个目录里下游完全看不出来.
        manifest 记着上次入库时的 source, 对不上就只能 --rebuild.
        """
        stale = {}
        for name in names:
            store = self._store(name)
            if not store.list_shard_keys():
                continue                      # 空目录, 怎么算都行
            old = (store.read_manifest() or {}).get("source")
            new = FactorRegistry.get_meta(name).source
            if old and old != new:
                stale[name] = (old, new)
        if not stale:
            return

        lines = [f"    {n:<26} 已入库={o}  当前注册={c}" for n, (o, c) in stale.items()]
        raise SystemExit(
            "❌ 以下因子的数据源已经变更, 旧值与新值不可混用 (量纲/口径都可能不同):\n"
            + "\n".join(lines)
            + "\n\n请对它们做一次全量重算:\n"
            f"    python -m cli update --factors {','.join(stale)} --rebuild\n"
            "(确认旧值仍然可用、只是想接着增量, 就手动把 manifest 里的 source 改成新值)"
        )

    def _clear(
        self,
        name: str,
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> None:
        """rebuild 的清理动作: 给了区间就只删那段分片, 没给就删整个因子目录."""
        store = self._store(name)
        if start_date or end_date:
            n = store.drop_range(start_date, end_date)
            if n:
                print(f"🗑  {name}: 已删除 {n} 个分片 "
                      f"({start_date or '最早'}~{end_date or '最新'}), 准备重算")
        else:
            store.drop()

    # ---------- 主流程: 按数据源分流 ----------
    def run(
        self,
        names: Optional[Sequence[str]] = None,
        rebuild: bool = False,
        dataset: Optional[pd.DataFrame] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        执行因子计算与入库. 会按 FactorMeta.source 自动分流到对应流水线.

        Args:
            names: 要更新的因子列表, None 表示全部已注册 (日频 + 日内)
            rebuild: 先删再重算. 配合 start_date/end_date 只重算那一段,
                     不给区间则整个因子目录清空重来.
            dataset: 外部已准备好的日频面板, 传入可避免重复加载 (只对日频因子生效)
            start_date / end_date: 限定要落库的日期区间 (yyyymmdd).
                     日频的 lookback 回推仍在完整日历上进行, 不受 start_date 影响.

        Returns:
            dict[factor_name -> 写入行数]
        """
        names = list(names) if names else FactorRegistry.all_names()
        if not names:
            print("⚠️  没有任何已注册的因子, 跳过.")
            return {}

        # 校验: 注册完整性 + 数据源没被悄悄换过
        for n in names:
            FactorRegistry.get_meta(n)
            FactorRegistry.get_func(n)
        if not rebuild:
            self._check_sources(names)

        results: Dict[str, int] = {}
        # 逐日源 (1min / cyq) 先跑, 日频面板最后: 有日频因子读已入库的日内指标 (如 SSR_N 读 RV_intraday / RSN_5)
        groups = sorted(FactorRegistry.group_by_source(names).items(),
                        key=lambda kv: get_source(kv[0]).granularity == "panel")
        for source_name, group in groups:
            source = get_source(source_name)
            print(f"\n===== source={source_name} ({len(group)} 个因子) =====")
            if source.granularity == "panel":
                results.update(self._run_panel_source(
                    source, group, rebuild=rebuild, dataset=dataset,
                    start_date=start_date, end_date=end_date,
                ))
            elif source.granularity == "day":
                results.update(self._run_day_source(
                    source, group, rebuild=rebuild,
                    start_date=start_date, end_date=end_date,
                ))
            else:
                raise ValueError(f"未知的取数粒度: {source.granularity} (source={source_name})")

        # 持久化注册表
        FactorRegistry.dump()
        return results

    # ---------- 流水线 A: 跨日面板 (日频) ----------
    def _run_panel_source(
        self,
        source,
        names: Sequence[str],
        rebuild: bool = False,
        dataset: Optional[pd.DataFrame] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        一次性取全区间面板, 用 FactorOperator 做跨日 rolling 后逐因子入库.

        执行顺序是"先定日期, 再决定算不算":
            1. 用交易日历 + 各因子已落库的分片名, 算出每个因子缺哪些日期
               (只 listdir, 不读数据)
            2. 一个缺口都没有的因子直接跳过, 完全不进入计算
            3. 全都不缺则连 prepare_dataset 都不跑, 直接返回
            4. 要算的因子里, 面板起点取"最早需要的那个"; 每个因子再按自己的
               lookback 裁一段子面板, 不为别人的长窗口陪跑
            5. 结果只保留该因子真正缺的日期再入库

        注意与日内流水线的本质差异: rolling 因子要出 T 日的值, 就必须先算出
        T-lookback..T 的中间结果, 这段回溯窗口"算了不写"是省不掉的 —— 能省的是
        整段面板的宽度和不需要更新的因子, 上面 1~5 做的就是这件事.
        """
        names = list(names)

        if rebuild:
            for n in names:
                self._clear(n, start_date, end_date)

        # ---- 1) 规划: 每个因子缺哪些交易日 ----
        calendar = self._daily_calendar(end_date=end_date, dataset=dataset)
        if not calendar:
            print(f"⚠️  没有可用的日频交易日历 ({DAILY_CALENDAR_DIR}), 跳过.")
            return {n: 0 for n in names}

        plans = self._plan_daily(names, calendar, rebuild=rebuild, start_date=start_date)
        todo = {n: p for n, p in plans.items() if p.missing}

        results: Dict[str, int] = {n: 0 for n in names}
        for name in names:
            if name not in todo:
                print(f"⏭️  {name}: 已更新至 {calendar[-1]}, 无缺失日期, 跳过计算")
        if not todo:
            return results

        # ---- 2) 取数: 起点由"要算的因子"里最早的那个决定 ----
        panel_start = min(p.start for p in todo.values())
        if dataset is None:
            print(f"📦 prepare_dataset(start_date={panel_start}) ... "
                  f"[{len(todo)}/{len(names)} 个因子待算]")
            dataset = source.prepare(start_date=panel_start, end_date=end_date)
        else:
            dataset = dataset.copy()

        # 标准化 date 列
        dataset[self.date_col] = pd.to_datetime(dataset[self.date_col])
        dataset = dataset.sort_values([self.asset_col, self.date_col]).reset_index(drop=True)

        op = FactorOperator(dataset, asset_col=self.asset_col, time_col=self.date_col)
        dataset = op.data  # operator 内部做了排序, 复用其 data
        panel_min = dataset[self.date_col].min()

        # ---- 3) 逐因子: 裁窗口 -> 计算 -> 只留缺失日期 -> 入库 ----
        for name in tqdm(list(todo), desc="computing factors"):
            plan = todo[name]
            meta = FactorRegistry.get_meta(name)
            fn = FactorRegistry.get_func(name)
            view, view_op = self._factor_view(dataset, op, plan.start, panel_min)

            try:
                values = fn(view, view_op)
            except Exception as e:
                print(f"❌ 计算因子 {name} 失败: {e}")
                traceback.print_exc()
                continue

            if values is None:
                print(f"⚠️  因子 {name} 返回 None, 跳过")
                continue

            if isinstance(values, pd.Series):
                values = values.values
            values = np.asarray(values).astype(DEFAULT_VALUE_DTYPE)

            if len(values) != len(view):
                print(f"❌ 因子 {name} 返回长度 {len(values)} 与 dataset 行数 {len(view)} 不一致, 跳过")
                continue

            out = pd.DataFrame({
                self.asset_col: view[self.asset_col].values,
                self.date_col:  view[self.date_col].values,
                "value":        values,
            }).dropna(subset=["value"])

            # 只落该因子真正缺的日期: 回溯窗口内的中间结果 (以及 delete_flag 这类
            # 依赖窗口内首次出现日的因子在窗口头部的脏值) 都在这里被挡掉
            # 直接按 datetime 比较: 对整列 strftime 千万行要半分钟
            missing = pd.to_datetime(plan.missing, format="%Y%m%d")
            out = out[out[self.date_col].isin(missing)]

            store = FactorStore(meta,
                                root=self.factor_root,
                                asset_col=self.asset_col,
                                date_col=self.date_col)
            written = store.upsert(out, value_col="value", overwrite=rebuild)
            results[name] = written
            if written > 0:
                print(f"✅ {name}: 入库 {written} 行 "
                      f"({plan.missing[0]}~{plan.missing[-1]}, 面板自 {plan.start})")
            else:
                print(f"⏭️  {name}: 无新增日期, 已跳过")

        return results

    # ---------- 流水线 B: 逐日 (日内高频) ----------
    def _run_day_source(
        self,
        source,
        names: Sequence[str],
        rebuild: bool = False,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        逐个交易日读日内数据, 每天一次性算完该日缺失的全部因子.

        与日频流水线的三点区别:
            1. 不需要 lookback / start_date 回推 —— 因子只依赖当天数据,
               因此"缺哪天补哪天", 中间的历史空洞也会被自动补上.
            2. 一天只读一次 bar 文件, 该日的所有因子共用, I/O 与因子个数无关.
            3. 按日 upsert 且延迟刷新 manifest, 循环结束再统一 flush,
               避免每天都全量扫分片统计 coverage.

        天与天之间完全独立, 所以整个循环按 self.day_workers 开线程池并行, 详见
        _compute_day.
        """
        names = list(names)
        if rebuild:
            for n in names:
                self._clear(n, start_date, end_date)
        stores: Dict[str, FactorStore] = {n: self._store(n) for n in names}

        days = source.list_days(start_date, end_date)
        if not days:
            print(f"⚠️  {source.name}: 区间内没有可用的原始数据分片, 跳过.")
            return {n: 0 for n in names}

        # day -> 该日需要计算的因子, 只跑真正缺的 (asset, date) 组合
        todo: Dict[str, List[str]] = {}
        for n, store in stores.items():
            done = set(store.list_shard_keys())
            for d in days:
                if d not in done:
                    todo.setdefault(d, []).append(n)

        results: Dict[str, int] = {n: 0 for n in names}
        if not todo:
            for n in names:
                print(f"⏭️  {n}: 无新增日期, 已跳过")
            return results

        errors: Dict[str, List[str]] = {}
        first_error: Dict[str, str] = {}
        days_todo = sorted(todo)
        workers = min(max(1, self.day_workers), len(days_todo))

        def _collect(day: str, written: Dict[str, int], errs: Dict[str, str]) -> None:
            """把一天的结果并回总账. 只在主线程调用, 所以不需要加锁."""
            for name, rows in written.items():
                results[name] += rows
            for name, msg in errs.items():
                errors.setdefault(name, []).append(day)
                first_error.setdefault(name, f"{day}: {msg}")

        desc = f"computing {source.name} factors"
        if workers > 1:
            desc += f" (x{workers})"
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(self._compute_day, source, d, todo[d], stores, rebuild): d
                    for d in days_todo
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
                    day = futures[fut]
                    try:
                        written, errs = fut.result()
                    except Exception as e:
                        print(f"⚠️  读取 {source.name} {day} 失败, 已跳过: {e}")
                        continue
                    _collect(day, written, errs)
        else:
            for day in tqdm(days_todo, desc=desc):
                try:
                    written, errs = self._compute_day(source, day, todo[day], stores, rebuild)
                except Exception as e:
                    print(f"⚠️  读取 {source.name} {day} 失败, 已跳过: {e}")
                    continue
                _collect(day, written, errs)

        # 统一收尾: 刷 manifest + 汇报
        for name in names:
            if results[name] > 0:
                stores[name].flush_manifest()
                print(f"✅ {name}: 入库 {results[name]} 行")
            else:
                print(f"⏭️  {name}: 无新增日期, 已跳过")
        for name, failed_days in errors.items():
            print(f"❌ {name}: {len(failed_days)} 个交易日计算失败, 首个 -> {first_error[name]}")
        return results

    # ---------- 内部: 单个交易日的完整处理 (线程池的工作单元) ----------
    def _compute_day(
        self,
        source,
        day: str,
        names: Sequence[str],
        stores: Dict[str, FactorStore],
        rebuild: bool,
    ) -> "tuple[Dict[str, int], Dict[str, str]]":
        """读一天的日内数据, 算完该日缺的因子并落库.

        返回 ({因子: 写入行数}, {因子: 首个错误}). 读盘失败直接抛出, 由调用方
        统一记一条警告 —— 一天读不出来就是这天没有, 不影响别的天.

        线程安全的理由 (这是并行的前提, 改动前先读一遍):
            * source / registry 都是只读的; IntradayContext 每天新建一个
            * 各线程写的是不同交易日的分片文件, 路径天然不冲突; 落盘走
              atomic_write_parquet 的临时文件 + os.replace, 不存在半个文件
            * manifest 在这里一律不刷 (update_manifest=False), 由主线程在循环
              结束后 flush 一次 —— 否则每天都要全量扫分片统计 coverage,
              并行下还会互相覆盖
            * 计数与错误不在这里累加, 原样返回给主线程合并, 免去加锁
        """
        bars = source.load_day(day)
        if bars is None or len(bars) == 0:
            return {}, {}

        ctx = source.context(day)
        written: Dict[str, int] = {}
        errs: Dict[str, str] = {}
        for name in names:
            fn = FactorRegistry.get_func(name)
            try:
                out = self._to_daily_frame(fn(bars, ctx), day)
            except Exception as e:
                errs[name] = f"{type(e).__name__}: {e}"
                continue
            if out is None or out.empty:
                continue
            written[name] = stores[name].upsert(
                out, value_col="value", overwrite=rebuild, update_manifest=False,
            )
        return written, errs

    # ---------- 内部: 日内计算结果 -> 日频落库格式 ----------
    def _to_daily_frame(self, values, day_key: str) -> Optional[pd.DataFrame]:
        """把日内因子的单日返回值规整成 [asset, date, value] (规整逻辑与 compute_factor_io 共用).

        接受 index=asset 的 Series, 或含 asset 列 (或以 asset 为 index) 的单值 DataFrame.
        inf 与 NaN 一律不落库.
        """
        out = to_daily_frame(values, day_key, self.asset_col, self.date_col, name="value")
        if out is None:
            return None
        value_cols = list(out.columns[2:])
        if len(value_cols) != 1:
            raise ValueError(f"期望单个值列, 实际得到 {value_cols}")
        return out.rename(columns={value_cols[0]: "value"})

    # ---------- 信息查询 ----------
    def info(self, name: str) -> dict:
        store = self._store(name)
        return {
            **FactorRegistry.get_meta(name).to_dict(),
            "coverage": store.coverage(),
            "manifest_path": store.manifest_path,
            "data_dir": store.data_dir,
        }

    def drop(self, name: str) -> bool:
        """删除因子的全部落库数据. 返回是否真的删了目录.

        已经从注册表里删掉定义的因子也能 drop: 按名字在 feature / label / base
        里找到它所在的那层再删, 删因子时先删代码还是先 drop 都可以。
        """
        if name in FactorRegistry.all_names():
            store = self._store(name)
        else:
            root = self.factor_root or locate_factor_root(name)
            store = FactorStore(FactorMeta(name=name), root=root,
                                asset_col=self.asset_col, date_col=self.date_col)
        if not os.path.isdir(store.factor_dir):
            return False
        store.drop()
        return True


# =============================================================================
#  不落库的试算: 1min 数据逐日 apply (用法见模块头)
# =============================================================================
def compute_factor_io(
    fn: Callable,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    days: Optional[Sequence[str]] = None,
    columns: Optional[Sequence[str]] = None,
    assets: Optional[Sequence[str]] = None,
    workers: int = DEFAULT_DAY_WORKERS,
    name: Optional[str] = None,
    on_error: str = "raise",
    progress: bool = True
) -> pd.DataFrame:
    """对 [start_date, end_date] 内每个交易日的 1min bar 调 fn(bars, ctx), 拼成长表.

    Args:
        fn: fn(bars, ctx) 或 fn(bars) -> Series / DataFrame, 见模块说明。ctx 是
            IntradayContext (ctx.date / ctx.asset_col / ctx.time_col / ctx.corr_by_asset ...)。
        start_date / end_date: yyyymmdd 或 yyyy-mm-dd, 按 1min 分片的文件名取交易日。
        days: 直接给交易日列表 (yyyymmdd), 给了就忽略 start/end。
        columns: 只读这些原始列 (如 ["close", "vol"]), 能大幅省 IO 和内存;
                 要 vwap / ret 直接写进来, 会自动读它们依赖的原始列。None = 全读。
        assets: 只读这些票。
        workers: 并行线程数, 1 = 串行。
        name: 结果为单列时的列名; 默认用函数名 (_f_RV -> RV, lambda -> "value")。
        on_error: "raise" 遇错即停 (默认, 试因子时能马上看到报错);
                  "warn" 跳过出错的天, 最后汇总打印。
    Returns:
        DataFrame [asset, date, <值列...>], 按 (date, asset) 排序; date 为 datetime64。
    """
    if on_error not in ("raise", "warn"):
        raise ValueError("on_error 只能是 'raise' 或 'warn'")
    src = get_source(SOURCE_1MIN)
    day_list = sorted(str(d).replace("-", "")[:8] for d in days) if days is not None \
        else src.list_days(start_date, end_date)
    if not day_list:
        print(f"⚠️  {src.root} 下 [{start_date}, {end_date}] 没有 1min 分片")
        return pd.DataFrame(columns=[src.asset_col, "date"])

    col = name or _default_name(fn)
    with_ctx = _takes_ctx(fn)

    def _one(day: str) -> Optional[pd.DataFrame]:
        bars = src.load_day(day, columns=columns, assets=assets)
        if bars is None or len(bars) == 0:
            return None
        values = fn(bars, src.context(day)) if with_ctx else fn(bars)
        out = to_daily_frame(values, day, asset_col=src.asset_col, name=col)
        if name is not None and out is not None and out.shape[1] == 3:
            out.columns = [src.asset_col, "date", name]            # 显式给了 name: 单列一律用它
        return out

    frames: List[pd.DataFrame] = []
    errors = {}

    def _handle(day: str, run) -> None:
        try:
            out = run()
        except Exception as e:
            if on_error == "raise":
                raise RuntimeError(f"{day}: {type(e).__name__}: {e}") from e
            errors[day] = f"{type(e).__name__}: {e}"
            return
        if out is not None and len(out):
            frames.append(out)

    desc = f"compute_factor_io({getattr(fn, '__name__', 'fn')})"
    n_workers = max(1, min(int(workers), len(day_list)))
    if n_workers == 1:
        for day in tqdm(day_list, desc=desc, disable=not progress):
            _handle(day, lambda d=day: _one(d))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(_one, d): d for d in day_list}
            try:
                for fut in tqdm(as_completed(futures), total=len(futures),
                                desc=f"{desc} x{n_workers}", disable=not progress):
                    _handle(futures[fut], fut.result)
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)   # 遇错 / Ctrl-C: 不再起新的天
                raise

    if errors:
        first = min(errors)
        print(f"❌ {len(errors)}/{len(day_list)} 个交易日出错已跳过, 首个 {first}: {errors[first]}")
    if not frames:
        return pd.DataFrame(columns=[src.asset_col, "date"])
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["date", src.asset_col]).reset_index(drop=True)


def _takes_ctx(fn) -> bool:
    """fn 能不能接第二个位置参数 (ctx). 拿不到签名 (C 扩展等) 时按 fn(bars, ctx) 调."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return True
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return len(positional) >= 2 or any(p.kind == p.VAR_POSITIONAL for p in params)


def _default_name(fn) -> str:
    n = getattr(fn, "__name__", "") or ""
    if not n or n == "<lambda>":
        return "value"
    return n[3:] if n.startswith("_f_") else n
