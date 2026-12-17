"""
上午执行时点价 (base 层): 由 raw/equity/1min 逐日派生, 每票每天一行
================================================================

给回测 / 前瞻收益多几个"卖出 (或买入) 时点": 10:00 / 11:30 的点价, 以及开盘到该时点的成交均价。
引擎和 label 都是价格对驱动 (quantlib.data.labels.ExecutionSpec), 所以这里存**价格**, 不存收益率。

列 (见 quantlib.data.store.sharded.INTRADAY_PX_COLS), 全是**不复权**价:
    p1000 / p1130   10:00 / 11:30 那根 1min bar 的收盘价 (bar 按结束时刻标记: "10:00" = 09:59–10:00)
    v1000 / v1130   09:30 那根 (含集合竞价) 到 10:00 / 11:30 的成交均价 = Σamount / Σvol
    l1000 / l1130   同一窗口内的最低价, 只用来判断"按均价买入时整段封在涨停, 买不进"

为什么不复权、也不并进 adj_bar:
    * adj_factor 只存在 adj_bar 里, 断点修补 (repair_adjfactor) 只改 adj_bar; 这里存原价, 读时现乘就不会过期。
    * adj_bar 只依赖日线, 并进来的话每次补 1min (scripts/fill_1min_gaps.py) 都要连带重写 adj_bar。
    * 1min 从 2012-01-04 起, adj_bar 从 2010 起。
读数: load_adj_bar(columns=["adj_p1000", ...]) 自动从这里取并乘 adj_factor (quantlib.data.store.readers),
缺数退回全天均价, 见那里的 intraday_fallback。

口径细节:
    * 1min 的单位: vol 是股、amount 是元 (日线是手 / 千元), 均价直接 amount / vol。
    * 窗口内一笔都没成交 (vol 合计 0, 如上午临时停牌) 的票, 点价也记 NaN —— 那段时间分钟线的
      价格是沿用的旧价, 实际成交不了。
    * 1min 分片里没有这只票 (已知 BJ 缺口 / 个别日子漏票) 就没有这一行。

    python -m cli update --raw        # 日常: adj_bar 之后接着补 intraday_px
    IntradayPxUpdater().update(start_date="20120104", rebuild=True)   # 全量重算
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from quantlib.data.paths import INTRADAY_1MIN_DIR, INTRADAY_PX_DIR
from quantlib.data.store.readers import list_day_keys
from quantlib.data.store.sharded import (
    DEFAULT_ASSET_COL, DEFAULT_DATE_COL, INTRADAY_PX_COLS, SHARD_SUFFIX, PanelStore, intraday_px_store,
)

__all__ = ["CUTOFFS", "intraday_px_day", "IntradayPxUpdater", "load_intraday_px"]

# 列后缀 → 窗口截止的 1min bar 时刻 (含)
CUTOFFS = {"1000": "10:00", "1130": "11:30"}


def intraday_px_day(path: str, asset_col: str = DEFAULT_ASSET_COL) -> pd.DataFrame:
    """一个 1min 分片 → [asset, p1000, p1130, v1000, v1130, l1000, l1130] (不复权, float64)."""
    last = max(CUTOFFS.values())
    tb = pq.read_table(path, columns=[asset_col, "time", "close", "low", "vol", "amount"],
                       filters=[("time", "<=", last)]).to_pandas()
    if tb.empty:
        return pd.DataFrame(columns=[asset_col, *INTRADAY_PX_COLS])
    tb = tb.sort_values([asset_col, "time"], kind="stable")
    out = {}
    for suf, cut in CUTOFFS.items():
        w = tb[tb["time"] <= cut]
        g = w.groupby(asset_col, sort=True)
        vol = g["vol"].sum()
        amt = g["amount"].sum()
        traded = vol > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"v{suf}"] = (amt / vol).where(traded)
        out[f"p{suf}"] = g["close"].last().where(traded)       # 已按 time 排序, last = 截止那根
        out[f"l{suf}"] = g["low"].min().where(traded)
    df = pd.DataFrame(out)
    df = df[df.notna().any(axis=1)]                              # 整个上午都没成交的票不留行
    df.index.name = asset_col
    return df.reset_index()[[asset_col, *INTRADAY_PX_COLS]]


def load_intraday_px(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    assets=None,
    columns=None,
    data_dir: str = INTRADAY_PX_DIR,
) -> pd.DataFrame:
    """读**不复权**的上午执行时点价 [asset, date, <columns>]; 要复权价用 load_adj_bar(columns=["adj_p1000", ...])."""
    return intraday_px_store(data_dir).read(start_date, end_date, assets=assets, columns=columns)


class IntradayPxUpdater:
    """raw/equity/1min → base/intraday_px, 按日增量: 1min 有、这里没有的日子才算.

    补过 1min 缺口 (scripts/fill_1min_gaps.py) 后要对补到的日子 rebuild, 那个脚本会一起做。
    """

    def __init__(self, min_dir: str = INTRADAY_1MIN_DIR, out_dir: str = INTRADAY_PX_DIR, workers: int = 4,
                 asset_col: str = DEFAULT_ASSET_COL, date_col: str = DEFAULT_DATE_COL):
        self.min_dir = min_dir
        self.out_dir = out_dir
        self.workers = max(1, int(workers))
        self.asset_col = asset_col
        self.date_col = date_col

    def store(self) -> PanelStore:
        return intraday_px_store(self.out_dir)

    def build_day(self, day: str) -> pd.DataFrame:
        df = intraday_px_day(os.path.join(self.min_dir, f"{day}{SHARD_SUFFIX}"), self.asset_col)
        df.insert(1, self.date_col, pd.Timestamp(day).as_unit("ns"))
        return df

    def update(self, start_date: Optional[str] = None, end_date: Optional[str] = None,
               rebuild: bool = False) -> int:
        store = self.store()
        if rebuild:
            if start_date or end_date:
                store.drop_range(start_date, end_date)
            else:
                store.drop()
        done = set(store.list_shard_keys())
        todo = [d for d in list_day_keys(self.min_dir, start_date, end_date) if d not in done]
        if not todo:
            print("⏭️  intraday_px: 无新增日期, 已跳过")
            return 0
        total = 0
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            for df in tqdm(ex.map(self.build_day, todo), total=len(todo), desc="building intraday_px"):
                if len(df):
                    total += store.upsert(df, replace=True, update_manifest=False)
        if total > 0:
            store.flush_manifest()
        print(f"✅ intraday_px: 入库 {total:,} 行 ({len(todo)} 个交易日)")
        return total
