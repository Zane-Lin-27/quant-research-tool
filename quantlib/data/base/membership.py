"""
(asset, date) 归属标签: 指数池 / 申万行业
=========================================

把 raw 层的成分快照 / 区间表展开到交易日上, 得到以 (date, asset) 为键的长表,
下游直接 merge 到自己的面板上打标签 (不在表里的 = 当天不属于任何池 / 没有分类)。

    load_index_pool(start, end)    → date, asset, pool, weight, snap_date
    load_sw_industry(start, end)   → date, asset, sw_l1, sw_l2, sw_l3

    px = load_adj_bar("20240101", columns=["adj_close"])
    px = px.merge(load_index_pool("20240101"), on=["date", "asset"], how="left")
    px = px.merge(load_sw_industry("20240101"), on=["date", "asset"], how="left")

date 为 datetime64, 与 load_adj_bar / load_factor 一致。两张表都不落盘, 现算
(全样本 index_pool 约 2s, sw_industry 约 5s)。
"""
from __future__ import annotations

import glob
import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from quantlib.data.paths import ASSETS_PATH, POOL_DIR, SW_MEMBER_PATH
from quantlib.data.store import trading_calendar

__all__ = ["INDEX_POOLS", "load_index_pool", "load_sw_industry"]

INDEX_POOLS = ("HS_300", "CSI_500", "CSI_1000")
_POOL_SIZE = {"HS_300": 300, "CSI_500": 500, "CSI_1000": 1000}


def _load_pool_snapshots(pool: str, min_fill: float = 0.9) -> pd.DataFrame:
    """读某个指数池的全部权重快照 (raw 分片 YYYYMM 存的是上一个月的 index_weight).

    去掉完全重复的行 (CSI_1000 部分月份同一只票出现两次), 丢掉成分数不足
    min_fill × 标称规模的残缺快照 (CSI_1000 2014-10 ~ 2015-04 每期只有 3 行)。
    """
    files = sorted(glob.glob(os.path.join(POOL_DIR, pool, "*.parquet.gzip")))
    if not files:
        raise FileNotFoundError(f"{POOL_DIR}/{pool} 下没有分片")
    snap = pd.concat([pd.read_parquet(f, columns=["asset", "date", "weight"]) for f in files])
    snap = snap.drop_duplicates(["date", "asset"])
    n = snap.groupby("date")["asset"].transform("size")
    snap = snap[n >= min_fill * _POOL_SIZE[pool]]
    snap["date"] = pd.to_datetime(snap["date"])
    return snap.reset_index(drop=True)


def load_index_pool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    pools: Sequence[str] = INDEX_POOLS,
    max_lag_days: int = 62,
) -> pd.DataFrame:
    """交易日 X 在各指数池里的成分股, 返回 (date, asset, pool, weight, snap_date) 长表.

    X 取"不晚于 X 的最近一期权重快照" (snap_date ≤ X), 不看未来; 代价是半年一次的
    调样生效后、下一期快照出来前 (最多约一个月) 仍沿用旧成分。快照距 X 超过
    max_lag_days 天的视为断档, 当天不给成分。weight 是快照当日的权重, 不随行情漂移。

    三个池子互不重叠 (沪深300 / 中证500 / 中证1000 依次接续); 快照不同步造成的
    跨池重复按较新的快照去掉, 保证 (date, asset) 唯一, merge 回面板后 pool 列可直接
    当分组标签。因此调样窗口内个别天某池成分数会略少于标称规模。
    CSI_1000 从 2015-05-29 起才有完整快照。
    """
    days = trading_calendar(start_date, end_date)
    frames = []
    for pool in pools:
        snap = _load_pool_snapshots(pool)
        sdates = np.sort(snap["date"].unique())
        pos = np.searchsorted(sdates, days.values, side="right") - 1
        ok = pos >= 0
        m = pd.DataFrame({"date": days[ok], "snap_date": sdates[pos[ok]]})
        m = m[(m["date"] - m["snap_date"]).dt.days <= max_lag_days]
        df = m.merge(snap.rename(columns={"date": "snap_date"}), on="snap_date")
        frames.append(df.assign(pool=pool))
    out = pd.concat(frames, ignore_index=True)
    # 各池快照频率不同 (2010~2013 HS_300 逐日、CSI_500 月末): 调样后到 CSI_500 下一期快照前,
    # 调入沪深300的票在两个池里各出现一次。以快照较新的那个池为准。
    out = (out.sort_values("snap_date", kind="stable")
              .drop_duplicates(["date", "asset"], keep="last"))
    out["pool"] = pd.Categorical(out["pool"], categories=list(pools))
    return (out[["date", "asset", "pool", "weight", "snap_date"]]
            .sort_values(["date", "asset"]).reset_index(drop=True))


def load_sw_industry(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    assets: Optional[Sequence[str]] = None,
    label: str = "name",
) -> pd.DataFrame:
    """交易日 X 每只票的申万 (SW2021) 一/二/三级行业, 返回 (date, asset, sw_l1, sw_l2, sw_l3) 长表.

    由 pool/SW/member 的区间表 [in_date, out_date] (两端都含) 展开到交易日, 再截到
    上市日 ~ 退市日前一天。label="name" 给行业名, "code" 给指数代码 (如 801780.SI),
    两者一一对应; 三列都是 category。

    区间原样展开, 不补缺口: 早年部分票首段 in_date 晚于上市 (2010 年初约 5% 的票当天
    无分类), 段与段之间偶有断档; 北交所只认 920 新代码, 2025 年换码前 bar 里的
    83/87/43 旧代码对不上 —— 这些 (date, asset) 不在返回表里, merge 后为 NaN。区间是 SW2021 口径回溯映射, 不是当年 SW2014 的原始标签。
    """
    if label not in ("name", "code"):
        raise ValueError("label 只能是 'name' 或 'code'")
    cols = [f"l{k}_{label}" for k in (1, 2, 3)]
    m = pd.read_parquet(SW_MEMBER_PATH, columns=["asset", "in_date", "out_date", *cols])
    if assets is not None:
        m = m[m["asset"].isin(set(assets))]

    life = pd.read_parquet(ASSETS_PATH, columns=["asset", "list_date", "delist_date"]).drop_duplicates("asset")
    m = m.merge(life, on="asset", how="left")
    start = pd.to_datetime(m["in_date"])
    start = start.where(start >= pd.to_datetime(m["list_date"]), pd.to_datetime(m["list_date"])).fillna(start)
    end = pd.to_datetime(m["out_date"]).fillna(pd.Timestamp.max)
    last = pd.to_datetime(m["delist_date"]) - pd.Timedelta(days=1)
    end = end.where(~(last < end), last)

    # 每段区间 → 交易日下标 [i0, i1), 一次性向量化展开
    days = trading_calendar(start_date, end_date)
    i0 = np.searchsorted(days.values, start.values, side="left")
    i1 = np.searchsorted(days.values, end.values, side="right")
    lens = np.clip(i1 - i0, 0, None)
    row = np.repeat(np.arange(len(m)), lens)
    offset = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    out = pd.DataFrame({"date": days.values[np.repeat(i0, lens) + offset],
                        "asset": m["asset"].values[row]})
    for k, c in zip((1, 2, 3), cols):
        out[f"sw_l{k}"] = pd.Categorical(m[c].values[row])
    # 区间按 in_date 排好且不重叠, 这里只是兜底: 同一天落进两段时取较新的一段
    return (out.drop_duplicates(["date", "asset"], keep="last")
               .sort_values(["date", "asset"]).reset_index(drop=True))
