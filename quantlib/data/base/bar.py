"""
复权行情 (base 层): bar × adj_factor 的唯一实现
===============================================

原先两处各乘一遍:
    * feature.sources.prepare_dataset —— 因子计算用的内存日频面板 (float64)
    * AdjBarUpdater (本模块)           —— 落盘的 dataset/base/adj_bar (写盘时转 float32)
现在都调这里, 保证两边的 adj_* 是同一个公式、同一个缺失语义。

    adj_x = x × adj_factor          x ∈ open/high/low/close/pre_close/vwap

后复权 (tushare adj_factor 本身是累积的后复权因子), 不做归一化。

adj_bar 另附几列常用每日指标 (raw/equity/ratio 原样左连, 见 ADJ_INFO_FIELDS)。

adj_factor 只存在 adj_bar 里 (2026-11-21 起 raw/equity/adjfactor 退役, 与 adj_bar 逐位相同, 不再重复存):
    * 新的一天: AdjBarUpdater 当场从 tushare 抓 adj_factor (按 trade_date 一次调用), 与 bar 合并后落盘
    * 重建已有的一天: 用分片里已有的 adj_factor, 不重抓 —— tushare 会中途改历史基准,
      重抓会把修过的断点又带回来 (见 quantlib.data.raw.fetch.repair_adjfactor)
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from quantlib.data.paths import ADJ_BAR_DIR, BAR_DIR, RATIO_DIR
from quantlib.data.store.readers import list_day_keys
from quantlib.data.store.sharded import (
    ADJ_BAR_INFO_COLS,
    ADJ_BAR_PRICE_COLS,
    ADJ_BAR_RAW_COLS,
    DEFAULT_ASSET_COL,
    DEFAULT_DATE_COL,
    SHARD_SUFFIX,
    PanelStore,
    adj_bar_store,
)

__all__ = ["ADJ_PRICE_FIELDS", "ADJ_RAW_FIELDS", "ADJ_INFO_FIELDS", "load_adj_factor", "merge_adj_factor",
           "merge_infos", "apply_adj_factor", "build_adj_bar", "AdjBarUpdater"]

# 需要复权的价格字段 (顺序即 adj_bar 落盘列顺序)
ADJ_PRICE_FIELDS = ("open", "high", "low", "close", "pre_close", "vwap")
# 不复权、原样保留的字段
ADJ_RAW_FIELDS = ("vol", "amount")
# 取自 ratio (daily_basic) 的常用指标, 不复权、原样保留
ADJ_INFO_FIELDS = tuple(ADJ_BAR_INFO_COLS)


def load_adj_factor(start_date=None, end_date=None, max_workers: int = 16,
                    adj_bar_dir: str = ADJ_BAR_DIR) -> pd.DataFrame:
    """adj_bar 分片里的 [asset, date, adj_factor], date 是 raw 口径的 "yyyymmdd" 字符串 (取自分片名,
    免得对千万行 datetime 做 strftime), 好与 raw bar 直接 merge。"""
    keys = list_day_keys(adj_bar_dir, start_date, end_date)

    def _read(k):
        df = pd.read_parquet(os.path.join(adj_bar_dir, f"{k}{SHARD_SUFFIX}"), columns=["asset", "adj_factor"])
        df.insert(1, "date", k)
        return df

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(keys)))) as ex:
        frames = list(ex.map(_read, keys))
    if not frames:
        raise FileNotFoundError(f"{adj_bar_dir} 下 [{start_date}, {end_date}] 区间内没有分片")
    return pd.concat(frames, ignore_index=True)


def merge_adj_factor(
    bar: pd.DataFrame,
    adjfactor: pd.DataFrame,
    asset_col: str = "asset",
    date_col: str = "date",
    factor_col: str = "adj_factor",
) -> pd.DataFrame:
    """bar 左连 adj_factor (只取键与因子列; bar 里没有因子的行 adj_factor = NaN)."""
    return bar.merge(adjfactor[[asset_col, date_col, factor_col]],
                     on=[asset_col, date_col], how="left")


def merge_infos(
    df: pd.DataFrame,
    infos: Optional[pd.DataFrame],
    fields: Sequence[str] = ADJ_INFO_FIELDS,
    asset_col: str = "asset",
    date_col: str = "date",
) -> pd.DataFrame:
    """df 左连每日指标 (ratio). df[date_col] 须已是 datetime64.

    左连: bar 有、ratio 没有的票 (每天几十只) 保留, 指标为 NaN。
    ratio 偶有同一 (asset, date) 重复两行, 保留最后一行。
    infos 为 None 或缺某列时, 对应列整列 NaN。
    """
    out = df.copy()
    if infos is None or len(infos) == 0:
        for col in fields:
            out[col] = np.nan
        return out
    take = [c for c in fields if c in infos.columns]
    right = infos[[asset_col, date_col] + take].copy()
    right[date_col] = pd.to_datetime(right[date_col])
    right = right.drop_duplicates([asset_col, date_col], keep="last")
    out = out.merge(right, on=[asset_col, date_col], how="left")
    for col in fields:
        if col not in out.columns:
            out[col] = np.nan
    return out


def apply_adj_factor(
    df: pd.DataFrame,
    fields: Sequence[str] = ADJ_PRICE_FIELDS,
    factor_col: str = "adj_factor",
    missing: str = "raise",
) -> pd.DataFrame:
    """按 fields 顺序算 adj_<field> = <field> × adj_factor, 返回新列 (index 同 df).

    Args:
        missing: 某个价格字段不在 df 里时 —— "raise" 报 KeyError (prepare_dataset
            的历史行为), "nan" 整列填 NaN (AdjBarUpdater 的历史行为, 早年 bar
            分片没有 vwap 列)。
    """
    f = df[factor_col]
    out = {}
    for col in fields:
        if col in df.columns:
            out[f"adj_{col}"] = df[col] * f
        elif missing == "nan":
            out[f"adj_{col}"] = np.nan
        else:
            raise KeyError(f"复权需要价格列 {col!r}, 面板里没有")
    return pd.DataFrame(out, index=df.index)


def build_adj_bar(
    bar: pd.DataFrame,
    adjfactor: pd.DataFrame,
    asset_col: str = "asset",
    date_col: str = "date",
    price_fields: Sequence[str] = ADJ_PRICE_FIELDS,
    raw_fields: Sequence[str] = ADJ_RAW_FIELDS,
    infos: Optional[pd.DataFrame] = None,
    info_fields: Sequence[str] = ADJ_INFO_FIELDS,
) -> pd.DataFrame:
    """拼 adj_bar 面板: [asset, date(datetime64), adj_*, vol, amount, adj_factor, <info_fields>].

    infos: 每日指标表 (raw/equity/ratio 分片), 按 (asset, date) 左连; None 则指标列全 NaN。
    数值保持 float64; 落盘时由 adj_bar_store 的 dtype 表统一转换。
    """
    df = merge_adj_factor(bar, adjfactor, asset_col, date_col)
    adj = apply_adj_factor(df, price_fields, missing="nan")
    out = pd.DataFrame({
        asset_col: df[asset_col].values,
        date_col: pd.to_datetime(df[date_col]),
    })
    for col in adj.columns:
        out[col] = adj[col]
    for col in raw_fields:
        out[col] = df[col] if col in df.columns else np.nan
    out["adj_factor"] = df["adj_factor"]
    return merge_infos(out, infos, info_fields, asset_col, date_col)


class AdjBarUpdater(object):
    """
    派生层: bar × adj_factor → 复权行情日度面板 (dataset/base/adj_bar), 同时是 adj_factor 的唯一存储.

    动机: 复权价是回测/建模的公共输入, 算一次落一次盘, 下游一句 load_adj_bar() 取全.
    adj_factor 不再在 raw 层单独存: 新的一天当场从 tushare 抓来并进分片 (见模块说明)。

    与因子层的关系:
        * 用同一套分片约定 (yyyymmdd.parquet.gzip) 和同一个 PanelStore, 但它是
          **原始数据的派生**, 不是因子 —— 所以不进 _registry.json, 不占因子目录.
        * 日频因子的输入面板 (feature.sources.prepare_dataset) 从这里取 adj_factor,
          两边的复权公式都走 apply_adj_factor, 只有一份实现.

    列: adj_open/adj_high/adj_low/adj_close/adj_pre_close/adj_vwap
        + vol/amount (不复权) + adj_factor (tushare 原值, float64, 便于还原真实成交价)
        + turnover_rate_f/pe_ttm/ps_ttm/circ_mv (ratio 原样左连, 缺分片则 NaN)
    """

    def __init__(
        self,
        bar_dir: str = BAR_DIR,
        ratio_dir: str = RATIO_DIR,
        out_dir: str = ADJ_BAR_DIR,
        asset_col: str = DEFAULT_ASSET_COL,
        date_col: str = DEFAULT_DATE_COL,
        token: Optional[str] = None,
    ):
        self.bar_dir = bar_dir
        self.ratio_dir = ratio_dir
        self.out_dir = out_dir
        self.asset_col = asset_col
        self.date_col = date_col
        self.token = token

    def store(self) -> PanelStore:
        return adj_bar_store(self.out_dir, self.asset_col, self.date_col)

    def stored_factors(self, day_key: str) -> Optional[pd.Series]:
        """已落盘分片里这天的 adj_factor (index=asset); 没有分片返回 None."""
        path = os.path.join(self.out_dir, f"{day_key}{SHARD_SUFFIX}")
        if not os.path.exists(path):
            return None
        df = pd.read_parquet(path, columns=[self.asset_col, "adj_factor"])
        return df.set_index(self.asset_col)["adj_factor"]

    def fetch_factors(self, day_key: str) -> Optional[pd.Series]:
        """从 tushare 抓这天全市场的 adj_factor (index=asset); 当天还没发布 (空表) 返回 None."""
        from quantlib.data.raw.tushare_api import get_adjfactor    # 抓数依赖 tushare, 用到时才 import
        df = get_adjfactor(day_key, self.token)
        if len(df) == 0:
            return None
        return df.drop_duplicates(self.asset_col, keep="last").set_index(self.asset_col)["adj_factor"]

    def build_day(self, day_key: str, factors: Optional[pd.Series] = None,
                  fetch: bool = True) -> Optional[pd.DataFrame]:
        """拼一个交易日的复权面板.

        factors (index=asset 的 adj_factor) 不给时: 先用已落盘分片里的, 没有分片且 fetch=True
        再从 tushare 抓。缺 bar 分片、或拿不到因子时返回 None; 缺 ratio 分片不跳过, 指标列整列 NaN。
        """
        bar_path = os.path.join(self.bar_dir, f"{day_key}{SHARD_SUFFIX}")
        if not os.path.exists(bar_path):
            return None
        if factors is None:
            factors = self.stored_factors(day_key)
        if factors is None and fetch:
            factors = self.fetch_factors(day_key)
        if factors is None:
            return None
        bar = pd.read_parquet(bar_path)
        adjfactor = pd.DataFrame({self.asset_col: factors.index, self.date_col: day_key,
                                  "adj_factor": factors.to_numpy(dtype="float64")})
        bar = bar.assign(**{self.date_col: day_key})       # 键统一成分片日期 (bar 分片里本来就是这天)
        ratio_path = os.path.join(self.ratio_dir, f"{day_key}{SHARD_SUFFIX}")
        infos = (pd.read_parquet(ratio_path, columns=[self.asset_col, self.date_col, *ADJ_BAR_INFO_COLS])
                 if os.path.exists(ratio_path) else None)

        # 复权公式与 prepare_dataset 共用 quantlib.data.base.bar
        return build_adj_bar(
            bar, adjfactor,
            asset_col=self.asset_col, date_col=self.date_col,
            price_fields=ADJ_BAR_PRICE_COLS, raw_fields=ADJ_BAR_RAW_COLS,
            infos=infos, info_fields=ADJ_BAR_INFO_COLS,
        )

    def write_day(self, day_key: str, factors: Optional[pd.Series] = None, fetch: bool = True,
                  store: Optional[PanelStore] = None, update_manifest: bool = True) -> int:
        """build_day 后整日原子替换这天的分片 (不与旧行合并), 返回写入行数; 拼不出来返回 0."""
        df = self.build_day(day_key, factors, fetch)
        if df is None or len(df) == 0:
            return 0
        return (store or self.store()).upsert(df, replace=True, update_manifest=update_manifest)

    def update(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        rebuild: bool = False,
    ) -> int:
        """按日增量构建: bar 有、adj_bar 没有的日子, 当场抓 adj_factor 后落盘.

        rebuild=True 把区间内 (不给区间 = 全部) 已有的日子用分片里原有的 adj_factor 重拼一遍
        (bar / ratio 改过、列定义变了时用), 整日原子替换, 不重抓因子; 没有分片的日子照常抓。
        """
        store = self.store()
        if not rebuild:
            # 列定义变过 (如新增指标列) 时, 增量追加会让新旧分片列不一致, 必须全量重建
            old_cols = (store.read_manifest() or {}).get("columns")
            if old_cols is not None and list(old_cols) != list(store.value_cols):
                raise RuntimeError(
                    f"adj_bar 已落盘列 {old_cols} 与当前定义 {store.value_cols} 不一致, "
                    "请先全量重建: python -m cli update --raw --rebuild "
                    "(或 AdjBarUpdater().update(rebuild=True))")

        days = list_day_keys(self.bar_dir, start_date, end_date)
        if not days:
            print(f"⚠️  adj_bar: {self.bar_dir} 下没有可用分片, 跳过.")
            return 0

        done = set(store.list_shard_keys())
        todo = days if rebuild else [d for d in days if d not in done]
        if not todo:
            print("⏭️  adj_bar: 无新增日期, 已跳过")
            return 0

        total, missing = 0, []
        for day in tqdm(todo, desc="rebuilding adj_bar" if rebuild else "building adj_bar"):
            n = self.write_day(day, store=store, update_manifest=False)
            if n == 0:
                missing.append(day)
            total += n

        if total > 0:
            store.flush_manifest()
        if missing:
            print(f"   ↳ adj_bar: {len(missing)} 天拿不到 adj_factor (tushare 当天还没发布?) 被跳过: {missing[:5]}")
        print(f"✅ adj_bar: 入库 {total} 行 ({len(todo) - len(missing)} 个交易日)")
        return total
