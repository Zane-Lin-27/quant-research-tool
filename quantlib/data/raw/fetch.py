"""
原始数据入库 (Raw Dataset)
==========================

tushare → dataset/raw/{equity, index, economy}/... (原样落盘)。

    * stock_database_updater : 逐日抓行情/资金流/杠杆/席位/ST/停牌 + 全市场资产表
    * update_index           : 指数日线 (中证全指 / 沪深300 / 创业板指 / 科创50) → raw/index/<名字>/
    * update_derivatives     : 中金所股指期货 (IF/IH/IC/IM) 日线 / 会员持仓排名 / 连续合约映射 → raw/futures/,
                               沪深 ETF 期权日线 → raw/options/, 期权标的 ETF 日线 → raw/etf/, 外加合约信息快照
    * update_pools           : 按月抓三大指数成分 (HS300 / CSI500 / CSI1000)
    * update_sw_industry     : 申万行业分类 + 成分区间表, 整表快照 (约 70 次调用, 一天最多拉一次)
    * FetchFSData            : 按季度抓财务指标与利润表 (供离线拼装)
    * update_1min            : 按 bar 的每日股票列表, 补抓没有分片的交易日的 1min 线 (stk_mins)
    * RawDatasetUpdater      : 以上的一站式入口
    * fetch_namechange / backfill_st_from_namechange / refetch_empty_st_shards
                             : 一次性修补 st 分片 (tushare stock_st 2016-08-09 才有数据,
                               之前的 ST 由证券简称变更史推出来, 见各函数 docstring)
    * adjfactor_breaks / repair_adjfactor
                             : 修补 adj_bar 里 adj_factor 的断点 (tushare 中途换基准 / 某天落错值 / 除权晚到),
                               以 bar 的 close_{t-1}/pre_close_t 为参照, 见本文件末尾一节

复权因子 adj_factor 不在 raw 层存 (2026-11-21 raw/equity/adjfactor 退役): 派生的复权面板 adj_bar
(base 层, quantlib.data.base.bar.AdjBarUpdater) 增量时当场从 tushare 抓当天的 adj_factor 并进分片,
`python -m cli update --raw` 会紧接着跑它。

抓取一律是"缺什么补什么": 分片文件已存在就跳过, 不会重复调用 tushare。因此
上层的 --rebuild 只作用于派生层 (adj_bar / 因子 / 处理), 不会把已下载的原始
数据重新拉一遍 —— 重下请自行删掉对应目录下的分片。
例外: 融资 (leverage) 最近 LEVERAGE_RECHECK 个分片里没有深市记录的会重抓覆盖
(深交所数据偶尔晚于沪市发布, 抓取时只拿到了沪市)。
"""
from __future__ import annotations

import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import tushare as ts
from tqdm import tqdm

from quantlib.config import tushare_token
from quantlib.data.paths import (
    ADJ_BAR_DIR, ADJFACTOR_REPAIR_LOG, ASSETS_PATH, BAR_DIR, DAILY_CALENDAR_DIR, DATASET_ROOT,
    DC_GROUPS_MEMBER_DIR, DC_GROUPS_PERF_DIR, ECONOMY_DIR, EQUITY_DIR, FUT_BAR_DIR, FUT_BASIC_PATH, FUT_HOLDING_DIR, FUT_MAPPING_DIR, FUT_PRODUCTS, INDEX_CODES, INTRADAY_1MIN_DIR, LEVERAGE_DIR,
    MONEYFLOW_DIR, NAMECHANGE_PATH, OPT_BAR_DIR, OPT_BASIC_PATH, OPT_UNDERLYINGS, ETF_DIR,
    POOL_DIR, RATIO_DIR, SHIBOR_DIR, ST_DIR, SUSPEND_DIR,
    SW_CLASSIFY_PATH, SW_MEMBER_PATH, TOP_LIST_DIR, US_TB_REAL_RATE_DIR, index_dir,
)
from quantlib.data.store.readers import list_day_keys, load_shards
from quantlib.data.store.sharded import SHARD_SUFFIX, atomic_write_parquet
from quantlib.data.raw.tushare_api import (
    INTRADAY_1MIN_COLS,
    get_1min,
    get_adjfactor_history,
    get_asset_pools,
    get_dc_groups_member,
    get_dc_groups_perf,
    get_dividend,
    get_financial_index,
    get_fund_daily,
    get_fut_basic,
    get_fut_daily,
    get_fut_holding,
    get_fut_mapping,
    get_income_statement,
    get_index_daily,
    get_leverage,
    get_market_assets,
    get_moneyflow,
    get_namechange,
    get_opt_basic,
    get_opt_daily,
    get_ratio,
    get_shibor,
    get_st_stocks,
    get_suspend,
    get_sw_classify,
    get_sw_member,
    get_top_list,
    get_trade_data,
    get_us_tb_real_rate,
)
from quantlib.utils import exchange_trading_days, get_next_month, get_quarter_last_days

__all__ = [
    "FetchFSData", "RawDatasetUpdater",
    "backfill_st_from_namechange", "fetch_1min", "fetch_namechange", "get_folders",
    "refetch_empty_st_shards", "stock_database_updater", "update_1min", "update_derivatives",
    "update_index",
    "update_pools",
    "update_sw_industry",
]


# 原始行情/元数据的落地根目录集合
_RAW_DATASET_FOLDERS: List[str] = [
    BAR_DIR,
    LEVERAGE_DIR,
    DC_GROUPS_PERF_DIR,
    DC_GROUPS_MEMBER_DIR,
    MONEYFLOW_DIR,
    RATIO_DIR,
    SUSPEND_DIR,
    TOP_LIST_DIR,
    ST_DIR,
    SHIBOR_DIR,
    US_TB_REAL_RATE_DIR,
]


# 融资分片: 每次更新回看最近几个分片, 缺深市的重抓
LEVERAGE_RECHECK = 5


def _leverage_missing_sz(path: str) -> bool:
    """融资分片里没有深市 (.SZ) 记录 —— 抓取时深交所数据还没发布."""
    return not pd.read_parquet(path, columns=["asset"])["asset"].str.endswith(".SZ").any()


def get_folders() -> List[str]:
    """创建并返回全部原始数据目录 (幂等)."""
    os.makedirs(DATASET_ROOT, exist_ok=True)
    os.makedirs(EQUITY_DIR, exist_ok=True)
    os.makedirs(ECONOMY_DIR, exist_ok=True)
    for fdr in _RAW_DATASET_FOLDERS:
        os.makedirs(fdr, exist_ok=True)
    return list(_RAW_DATASET_FOLDERS)


def get_dc_groups_member_by_date(trade_date, token):
    """按日抓取东财板块成员: 先取当日板块列表, 再线程池并发抓每个板块的成员."""
    perf_path = os.path.join(DC_GROUPS_PERF_DIR, f"{trade_date}{SHARD_SUFFIX}")
    if os.path.exists(perf_path):
        groups = pd.read_parquet(perf_path)["group"].tolist()
    else:
        perf = get_dc_groups_perf(trade_date, token)
        groups = perf["group"].tolist() if len(perf) else []
    if not groups:                      # 当天还没出数 (如盘前跑更新): 返回空表, save_data 不落盘
        return pd.DataFrame()

    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(get_dc_groups_member, group, trade_date=trade_date, token=token): group
            for group in groups
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="fetching dc_groups_member"):
            results.append(future.result())
    return pd.concat(results).reset_index(drop=True)


def get_folder_functions(fdr: str):
    """目录 -> 抓取函数 (签名统一为 fn(trade_date, token))."""
    mapping_dict = {
        BAR_DIR: get_trade_data,
        LEVERAGE_DIR: get_leverage,
        DC_GROUPS_PERF_DIR: get_dc_groups_perf,
        DC_GROUPS_MEMBER_DIR: get_dc_groups_member_by_date,
        MONEYFLOW_DIR: get_moneyflow,
        RATIO_DIR: get_ratio,
        SUSPEND_DIR: get_suspend,
        TOP_LIST_DIR: get_top_list,
        ST_DIR: get_st_stocks,
        SHIBOR_DIR: get_shibor,
        US_TB_REAL_RATE_DIR: get_us_tb_real_rate,
    }
    return mapping_dict.get(fdr, 0)


def get_folder_latest_date(fdr: str):
    """扫描目录内 <yyyymmdd>.parquet.gzip, 返回最大日期 (int); 空目录返回 '20100101'."""
    file_names = os.listdir(fdr)
    file_names = [int(ele.split(".")[0]) for ele in file_names]
    try:
        return max(file_names)
    except Exception:
        return "20100101"


def list_date_impute(asset: str):
    """通过 tushare.namechange 兜底估算上市日, 失败重试 5 次每次间隔 60s."""
    k = 0
    output = None
    while k < 5:
        try:
            pro = ts.pro_api(tushare_token(), timeout=90)
            output = pro.namechange(ts_code=asset)["start_date"].min()
            break
        except Exception:
            time.sleep(60)
            k += 1
    return output


class stock_database_updater(object):
    """逐日抓取并落地全部原始数据目录."""

    def __init__(self, end_date: Optional[str] = None):
        self.end_date = str(date.today()).replace("-", "") if end_date is None else end_date
        self.token = tushare_token()

    def prepare_date_df(self, start_date) -> pd.DataFrame:
        dates = exchange_trading_days(start_date, self.end_date)
        df = pd.DataFrame(dates, columns=["dt"])
        return df

    def save_data(self, fdr: str, trade_date):
        path = f"{fdr}/{trade_date}.parquet.gzip"
        if os.path.exists(path) and not (fdr == LEVERAGE_DIR and _leverage_missing_sz(path)):
            return
        df = get_folder_functions(fdr)(trade_date, self.token)
        if len(df) > 0:
            # 历史格式: 原写法 index=0 实际把索引存成 __index_level_0__ 列, 保持一致
            atomic_write_parquet(df, path, index=True, compression="gzip")

    def update_asset(self):
        new_assets = get_market_assets(self.token)
        os.makedirs(os.path.dirname(ASSETS_PATH), exist_ok=True)
        # 历史格式: snappy 压缩 (文件名虽是 .gzip), 索引存成列 (原写法 index=0), 保持一致
        atomic_write_parquet(new_assets, ASSETS_PATH, index=True, compression="snappy")

    def update_folder(self, fdr: str) -> None:
        """补齐单个目录: 从最新分片那天起逐日抓到 end_date (已有分片的跳过)."""
        os.makedirs(fdr, exist_ok=True)
        start_date = get_folder_latest_date(fdr)
        if fdr == LEVERAGE_DIR:
            recent = sorted(os.listdir(fdr))[-LEVERAGE_RECHECK:]
            start_date = recent[0].split(".")[0] if recent else start_date
        df = self.prepare_date_df(start_date)
        print(fdr)
        df["dt"].apply(lambda x: self.save_data(fdr, x))

    def update(self):
        for fdr in get_folders():
            self.update_folder(fdr)
        self.update_asset()


class FetchFSData(object):
    """按季度拉取财务指标 + 利润表, 返回两个合并后的 DataFrame."""

    def __init__(self, year: int, quarter: int):
        self.year = year
        self.quarter = quarter

    def get_loop(self) -> pd.DataFrame:
        looped = pd.DataFrame(columns=["period"])
        for year in range(2010, self.year + 1):
            for q in [1, 2, 3, 4]:
                looped.loc[len(looped)] = get_quarter_last_days(year, q)
                if year == self.year and q == self.quarter:
                    break
        return looped

    def run(self):
        looped = self.get_loop()
        tqdm.pandas(desc="fetching KPI...", unit="period")
        looped["fin_kpi"] = looped["period"].progress_apply(lambda x: get_financial_index(x, tushare_token()))
        tqdm.pandas(desc="fetching income statement...", unit="period")
        looped["income"] = looped["period"].progress_apply(lambda x: get_income_statement(x, tushare_token()))
        consolidated_finkpi = pd.concat(looped["fin_kpi"].tolist()).reset_index(drop=True)
        consolidated_income = pd.concat(looped["income"].tolist()).reset_index(drop=True)
        return consolidated_finkpi, consolidated_income


class update_pools(object):
    """按月抓取三大指数 (HS300 / CSI500 / CSI1000) 成分股."""

    def __init__(self):
        bar_dir = BAR_DIR
        os.makedirs(bar_dir, exist_ok=True)
        self.months = pd.to_datetime(
            [ele.replace(SHARD_SUFFIX, "") for ele in os.listdir(bar_dir)]
        ).to_period("M").drop_duplicates().sort_values()
        # 提前建目录, 避免落盘时 to_parquet 报路径不存在
        for sub in ("CSI_1000", "CSI_500", "HS_300"):
            os.makedirs(os.path.join(POOL_DIR, sub), exist_ok=True)

    def run(self):
        for month in tqdm(self.months):
            str_month = str(month).replace("-", "")
            str_month = get_next_month(str_month)
            pool_1000_path = os.path.join(POOL_DIR, "CSI_1000", f"{str_month}{SHARD_SUFFIX}")
            pool_500_path = os.path.join(POOL_DIR, "CSI_500", f"{str_month}{SHARD_SUFFIX}")
            pool_300_path = os.path.join(POOL_DIR, "HS_300", f"{str_month}{SHARD_SUFFIX}")

            if not os.path.exists(pool_1000_path):
                if str_month >= "201411":
                    try:
                        pool_1000 = get_asset_pools("000852.SH", month, token=tushare_token())   # 000852.SH ~ 中证1000
                        if len(pool_1000) > 0:
                            atomic_write_parquet(pool_1000, pool_1000_path, index=None)
                    except Exception as e:
                        print(e)
            if not os.path.exists(pool_500_path):
                try:
                    pool_500 = get_asset_pools("000905.SH", month, token=tushare_token())   # 000905.SH ~ 中证500
                    if len(pool_500) > 0:
                        atomic_write_parquet(pool_500, pool_500_path, index=None)
                except Exception as e:
                    print(e)
            if not os.path.exists(pool_300_path):
                try:
                    pool_300 = get_asset_pools("399300.SZ", month, token=tushare_token())   # 399300.SZ ~ 沪深300
                    if len(pool_300) > 0:
                        atomic_write_parquet(pool_300, pool_300_path, index=None)
                except Exception as e:
                    print(e)


def update_sw_industry(force: bool = False, min_ratio: float = 0.99) -> bool:
    """整表重拉申万行业分类 + 成分区间表, 覆盖 pool/SW/ 下的两个快照文件.

    index_member_all 不按日期取 (每段分类自带 in_date / out_date), 没有增量可言,
    每次按 SW2021 一级行业 × is_new {Y, N} 全拉, 约 70 次调用 / 45 秒。
    member 文件当天已写过就跳过 (force=True 强制重拉)。新表覆盖的票数少于旧表的
    min_ratio 倍时视为接口返回不全, 报错且不覆盖旧文件。返回是否写了新文件。

    区间有缺口 (早年部分票首段 in_date 晚于上市, 段间偶有断档, 北交所没有),
    这里原样落盘, 怎么补由使用方决定。
    """
    if not force and os.path.exists(SW_MEMBER_PATH):
        if date.fromtimestamp(os.path.getmtime(SW_MEMBER_PATH)) == date.today():
            return False

    classify = get_sw_classify(tushare_token())
    l1_codes = classify.query("src == 'SW2021' and level == 'L1'")["index_code"].tolist()
    member = pd.concat(
        [get_sw_member(code, is_new, tushare_token()) for code in tqdm(l1_codes, desc="fetching sw member")
         for is_new in ("Y", "N")],
        ignore_index=True,
    ).drop_duplicates().sort_values(["asset", "in_date"]).reset_index(drop=True)

    if os.path.exists(SW_MEMBER_PATH):
        n_old = pd.read_parquet(SW_MEMBER_PATH, columns=["asset"])["asset"].nunique()
        n_new = member["asset"].nunique()
        if n_new < n_old * min_ratio:
            raise RuntimeError(f"申万成分表票数 {n_new} < 旧表 {n_old} × {min_ratio}, 疑似接口返回不全, 未覆盖")

    os.makedirs(os.path.dirname(SW_MEMBER_PATH), exist_ok=True)
    atomic_write_parquet(classify, SW_CLASSIFY_PATH, index=False)
    atomic_write_parquet(member, SW_MEMBER_PATH, index=False)
    return True


# =============================================================================
#  1min 分钟线 (stk_mins)
# -----------------------------------------------------------------------------
#  落盘与历史文件同格式: 1min/<yyyymmdd>.parquet.gzip, 一天一个横截面文件, 列
#  INTRADAY_1MIN_COLS, 按 (asset, time) 排序。股票池取当天 bar 分片里的票。
#  stk_mins 按票取、可跨多天 (单次 ≤8000 行 ≈ 29 个交易日), 限 500 次/分钟、
#  30 万次/天: 所以按 29 个交易日分块, 块内每只票一次请求, 再拆成按天的分片写入;
#  多线程共用一个限速器, 线程多了也不会超频。
# =============================================================================
INTRADAY_1MIN_START = "20120104"    # 1min 分片最早一天; 更早的 bar 日不抓
MINS_WINDOW_DAYS = 29               # 一次请求覆盖的交易日数 (BJ 271 根/天 × 29 < 8000)
MINS_CALLS_PER_MIN = 480            # 接口限 500 次/分钟, 留点余量

_MINS_SCHEMA = pa.schema([
    ("asset", pa.string()), ("time", pa.string()), ("date", pa.date32()),
    ("open", pa.float64()), ("close", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
    ("vol", pa.int64()), ("amount", pa.float64()),
])


class _RateLimiter:
    """跨线程的匀速限流: 相邻两次调用至少间隔 60/per_min 秒."""

    def __init__(self, per_min: int):
        self.interval = 60.0 / per_min
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_t)
            self.next_t = t + self.interval
        time.sleep(max(0.0, t - now))


def _write_1min_day(day: str, new: pd.DataFrame) -> None:
    """把 new 并进当天分片 (已有的行优先, 不覆盖), 按 (asset, time) 排序后原子写回."""
    path = os.path.join(INTRADAY_1MIN_DIR, f"{day}{SHARD_SUFFIX}")
    if os.path.exists(path):
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
        new = new.drop_duplicates(["asset", "time"], keep="first")
    df = new.sort_values(["asset", "time"]).reset_index(drop=True)[INTRADAY_1MIN_COLS]
    atomic_write_parquet(df, path, index=False, compression="gzip")


def fetch_1min(need: Dict[str, Iterable[str]], calendar: List[str], max_workers: int = 8,
               query_code: Optional[Dict[str, str]] = None,
               token: Optional[str] = None) -> List[Tuple[str, str, str, str]]:
    """抓 need = {yyyymmdd: [asset, ...]} 的 1min 线, 按天并进分片.

    calendar 是交易日历 (bar 分片的日期键), 用来按 MINS_WINDOW_DAYS 个交易日分块。
    块内每只票请求它在块里第一个到最后一个需要的日子, 只留 need 里要的 (票, 日)。
    query_code {asset: 请求用的代码}: 改过代码的票, stk_mins 的历史挂在旧代码下,
    用旧代码请求, 落盘仍记为 asset。
    某天一行都没抓到 (比如当天分钟线还没出) 就不写这天的分片, 下次再补。
    返回失败的请求 [(asset, start, end, 原因)]; 当日额度用完直接抛错。
    """
    token = token or tushare_token()
    os.makedirs(INTRADAY_1MIN_DIR, exist_ok=True)
    # 分块: 从第一个要抓的日子起, 每块覆盖 MINS_WINDOW_DAYS 个交易日
    pos = {d: i for i, d in enumerate(calendar)}
    blocks: Dict[int, Dict[str, set]] = {}
    start = None
    for d in sorted(need, key=pos.__getitem__):
        if start is None or pos[d] - start >= MINS_WINDOW_DAYS:
            start = pos[d]
        blk = blocks.setdefault(start, {})
        for a in need[d]:
            blk.setdefault(a, set()).add(d)

    limiter = _RateLimiter(MINS_CALLS_PER_MIN)
    query_code = query_code or {}

    def _one(asset, days):
        limiter.wait()
        df = get_1min(query_code.get(asset, asset), min(days), max(days), token).assign(asset=asset)
        t = pa.Table.from_pandas(df, schema=_MINS_SCHEMA, preserve_index=False)
        keep = pa.array(sorted(pd.Timestamp(d).date() for d in days), pa.date32())
        return t.filter(pc.is_in(t["date"], value_set=keep))

    failed = []
    for b in sorted(blocks):
        req = blocks[b]
        days = sorted({d for ds in req.values() for d in ds})
        tables = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_one, a, ds): a for a, ds in req.items()}
            for f in tqdm(as_completed(futures), total=len(futures), desc=f"1min {days[0]}~{days[-1]}"):
                a = futures[f]
                try:
                    tables.append(f.result())
                except Exception as e:
                    if "额度已用完" in str(e):
                        ex.shutdown(wait=False, cancel_futures=True)
                        raise
                    ds = req[a]
                    failed.append((a, min(ds), max(ds), str(e)))
                    print(f"⚠️  1min {a} {min(ds)}~{max(ds)} 抓取失败: {e}")
        allt = pa.concat_tables(tables) if tables else _MINS_SCHEMA.empty_table()
        del tables
        for d in days:
            part = allt.filter(pc.equal(allt["date"], pa.scalar(pd.Timestamp(d).date(), pa.date32())))
            if part.num_rows == 0:
                print(f"⚠️  1min {d} 一行都没抓到, 不写分片")
                continue
            _write_1min_day(d, part.to_pandas())
    return failed


def update_1min(end_date: Optional[str] = None, max_workers: int = 8) -> None:
    """补抓 [INTRADAY_1MIN_START, end_date] 内有 bar 分片、没有 1min 分片的交易日.

    股票池是当天 bar 里的票。已有分片的日子不动 (分片内缺票不在这里补)。
    """
    calendar = list_day_keys(BAR_DIR, INTRADAY_1MIN_START, end_date)
    have = set(list_day_keys(INTRADAY_1MIN_DIR))
    todo = [d for d in calendar if d not in have]
    if not todo:
        return
    need = {d: pd.read_parquet(os.path.join(BAR_DIR, f"{d}{SHARD_SUFFIX}"), columns=["asset"])["asset"].unique()
            for d in todo}
    print(f"1min: 待补 {len(todo)} 天 ({todo[0]} ~ {todo[-1]})")
    fetch_1min(need, calendar, max_workers=max_workers)


# =============================================================================
#  指数日线 (index_daily)
# -----------------------------------------------------------------------------
#  落盘 raw/index/<名字>/<yyyymmdd>.parquet.gzip, 一天一行 (列见 get_index_daily)。
#  一个指数整段历史一次请求就够 (≤8000 行), 所以不逐日调: 先找 bar 日历里缺的日子,
#  从最早缺的那天 (都不缺就从最新分片的次日) 请求到 end_date, 只写还没有分片的日子。
# =============================================================================
INDEX_START = {"CHINEXT": "20100531", "STAR_50": "20191231"}     # 基日; 其余从 bar 第一天起


def update_index(names: Optional[Iterable[str]] = None, end_date: Optional[str] = None) -> Dict[str, int]:
    """补抓 names (默认 INDEX_CODES 全部) 的指数日线分片, 返回 {名字: 新写的天数}."""
    end_date = end_date or str(date.today()).replace("-", "")
    written = {}
    for name in names or INDEX_CODES:
        fdr = index_dir(name)
        os.makedirs(fdr, exist_ok=True)
        have = set(list_day_keys(fdr))
        missing = [d for d in list_day_keys(DAILY_CALENDAR_DIR, INDEX_START.get(name), end_date) if d not in have]
        if missing:
            start = missing[0]
        elif have:
            start = (pd.Timestamp(max(have)) + pd.Timedelta(days=1)).strftime("%Y%m%d")
        else:
            start = INDEX_START.get(name, "20100101")
        if start > end_date:
            written[name] = 0
            continue
        df = get_index_daily(INDEX_CODES[name], start, end_date, tushare_token())
        n = 0
        for d, part in df.groupby("date"):
            if d not in have:
                atomic_write_parquet(part.reset_index(drop=True), os.path.join(fdr, f"{d}{SHARD_SUFFIX}"),
                                     index=False, compression="gzip")
                n += 1
        written[name] = n
        print(f"index {name} ({INDEX_CODES[name]}): 新写 {n} 天")
    return written


# =============================================================================
#  中金所股指期货 + 沪深 ETF 期权
# -----------------------------------------------------------------------------
#  一天一个分片, 和 equity 一样按 bar 日历逐日补缺 (已有分片不重抓), 每天每个接口一次调用:
#    futures/bar      fut_daily    具体合约 + 连续合约 (IF.CFX 主力, IFL/IFL1~3 当月/下月/当季/下季)
#    futures/mapping  fut_mapping  连续合约 → 具体合约
#    futures/holding  fut_holding  会员持仓排名 (只留股指期货)
#    options/bar      opt_daily    沪深两所全部 ETF 期权 (每天两次调用拼一个分片)
#    etf              fund_daily   期权标的 ETF (OPT_UNDERLYINGS) 日线, 按日取全市场再筛
#  期货只要股指 FUT_PRODUCTS (国债期货丢掉); 期权不收中金所股指期权 (用户选 ETF 期权代替)。
#  某天接口返回空 (当天数据还没出) 就不写, 下次再补; 期权在 OPT_START 之前不抓。
#  合约信息 (basic) 是全量快照, 每天最多覆盖一次 (期权的标的 / 行权价 / 到期日只在这里)。
#  每个接口一个限速器, 不同接口并行。
# =============================================================================
FUT_START = "20100416"      # IF 上市首日
OPT_START = "20150209"      # 50ETF 期权上市首日 (沪深300ETF 等 2019-12-23 起)
ETF_START = "20100104"      # 标的 ETF 日线从 bar 日历第一天起 (510050 / 159901 当时已上市)
DERIV_CALLS_PER_MIN = 300   # 每个接口的限速 (实测单次约 0.7s, 4 线程约 340 次/分钟)


def _split_holding(df: pd.DataFrame, products) -> pd.DataFrame:
    if len(df) == 0:
        return df
    return df[df["asset"].str[:2].isin(list(products))].sort_values(["asset", "broker"]).reset_index(drop=True)


def _deriv_tables(token: str) -> Dict[str, Tuple[Dict[str, str], Callable[[str], Dict[str, pd.DataFrame]]]]:
    """接口名 → ({输出目录: 起始日}, fn(day) -> {输出目录: 当天数据})."""
    return {
        "fut_daily": ({FUT_BAR_DIR: FUT_START}, lambda d: {FUT_BAR_DIR: get_fut_daily(d, FUT_PRODUCTS, token)}),
        "opt_daily": ({OPT_BAR_DIR: OPT_START}, lambda d: {OPT_BAR_DIR: get_opt_daily(d, token)}),
        "fut_mapping": ({FUT_MAPPING_DIR: FUT_START},
                        lambda d: {FUT_MAPPING_DIR: get_fut_mapping(d, FUT_PRODUCTS, token)}),
        "fund_daily": ({ETF_DIR: ETF_START}, lambda d: {ETF_DIR: get_fund_daily(d, OPT_UNDERLYINGS, token)}),
        "fut_holding": ({FUT_HOLDING_DIR: FUT_START},
                        lambda d: {FUT_HOLDING_DIR: _split_holding(get_fut_holding(d, token), FUT_PRODUCTS)}),
    }


def _update_deriv_basic(force: bool = False) -> bool:
    """覆盖期货 / 期权合约信息快照; 当天已写过就跳过 (force 强制)。新表合约数少于旧表视为返回不全, 报错不覆盖."""
    if not force and os.path.exists(FUT_BASIC_PATH) and os.path.exists(OPT_BASIC_PATH):
        if min(date.fromtimestamp(os.path.getmtime(p)) for p in (FUT_BASIC_PATH, OPT_BASIC_PATH)) == date.today():
            return False
    for path, df in ((FUT_BASIC_PATH, get_fut_basic(FUT_PRODUCTS, tushare_token())),
                     (OPT_BASIC_PATH, get_opt_basic(tushare_token()))):
        if os.path.exists(path) and len(df) < len(pd.read_parquet(path, columns=["asset"])):
            raise RuntimeError(f"{path}: 新快照 {len(df)} 行少于旧表, 疑似接口返回不全, 未覆盖")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        atomic_write_parquet(df, path, index=False, compression="gzip")
    return True


def update_derivatives(end_date: Optional[str] = None, tables: Optional[Iterable[str]] = None,
                       max_workers: int = 4) -> Dict[str, int]:
    """补抓股指期货 / ETF 期权的日度分片 + 合约信息快照 + 标的 ETF 日线, 返回 {输出目录 (相对 dataset/): 新写的天数}.

    tables 限定接口 (fut_daily / opt_daily / fund_daily / fut_mapping / fut_holding), 默认全部。
    """
    end_date = end_date or str(date.today()).replace("-", "")
    specs = _deriv_tables(tushare_token())
    names = list(tables or specs)
    unknown = set(names) - set(specs)
    if unknown:
        raise KeyError(f"未知接口 {sorted(unknown)}, 可选: {list(specs)}")

    _update_deriv_basic()
    written: Dict[str, int] = {}
    lock = threading.Lock()

    def _run_table(name):
        dirs, fn = specs[name]
        have = {}
        for fdr in dirs:
            os.makedirs(fdr, exist_ok=True)
            have[fdr] = set(list_day_keys(fdr))
        # 任一输出目录 (在它自己的起始日之后) 缺这天, 就调一次
        todo = sorted({d for fdr, start in dirs.items()
                       for d in list_day_keys(DAILY_CALENDAR_DIR, start, end_date) if d not in have[fdr]})
        if not todo:
            return
        limiter = _RateLimiter(DERIV_CALLS_PER_MIN)

        def _one(d):
            limiter.wait()
            for fdr, df in fn(d).items():
                if d in have[fdr] or d < dirs[fdr] or len(df) == 0:
                    continue
                atomic_write_parquet(df.reset_index(drop=True), os.path.join(fdr, f"{d}{SHARD_SUFFIX}"),
                                     index=False, compression="gzip")
                with lock:
                    key = os.path.relpath(fdr, DATASET_ROOT)
                    written[key] = written.get(key, 0) + 1

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(_one, d) for d in todo]
            for f in tqdm(as_completed(futures), total=len(futures), desc=name):
                f.result()

    with ThreadPoolExecutor(max_workers=len(names)) as ex:
        for f in [ex.submit(_run_table, n) for n in names]:
            f.result()
    for k, v in sorted(written.items()):
        print(f"{k}: 新写 {v} 天")
    return written


class RawDatasetUpdater(object):
    """一站式原始数据入口: 逐日行情 + 1min 分钟线 + 指数日线 + 股指期货期权 + 指数成分 + 申万行业 (缺什么补什么, 已下载的不重抓).

    end_date 为抓取截止日 (默认今天)。派生的 adj_bar 由调用方紧接着跑
    quantlib.data.base.bar.AdjBarUpdater (cli 的 --raw 就是这么做的)。

    分两段跑: 先抓 bar (1min 的股票池、指数的日历、指数成分的月份都取自 bar),
    再把其余任务丢进线程池并行。tushare 按接口各自限频, 不同接口并行互不挤占;
    同一接口的调用都留在同一个任务里 (dc_perf → dc_member 串在一起, 后者要读前者的分片)。
    任一任务失败不打断其它任务, 全部跑完后统一报错 (申万行业失败只告警)。
    """

    def __init__(self, end_date: Optional[str] = None):
        self.end_date = end_date

    def _tasks(self, sdu: "stock_database_updater") -> Dict[str, Callable[[], object]]:
        tasks = {}
        for fdr in get_folders():
            if fdr in (BAR_DIR, DC_GROUPS_MEMBER_DIR):
                continue
            if fdr == DC_GROUPS_PERF_DIR:
                tasks["dc_groups"] = lambda: (sdu.update_folder(DC_GROUPS_PERF_DIR),
                                              sdu.update_folder(DC_GROUPS_MEMBER_DIR))
            else:
                tasks[os.path.basename(fdr)] = lambda fdr=fdr: sdu.update_folder(fdr)
        tasks["assets"] = sdu.update_asset
        tasks["1min"] = lambda: update_1min(end_date=self.end_date)
        tasks["index"] = lambda: update_index(end_date=self.end_date)
        tasks["derivatives"] = lambda: update_derivatives(end_date=self.end_date)
        tasks["pools"] = lambda: update_pools().run()
        tasks["sw_industry"] = update_sw_industry
        return tasks

    def update(self) -> None:
        sdu = stock_database_updater(end_date=self.end_date)
        t0 = time.monotonic()
        sdu.update_folder(BAR_DIR)
        print(f"✅ [bar] 完成 {time.monotonic() - t0:.1f}s, 其余任务并行开始")

        tasks = self._tasks(sdu)
        errors: Dict[str, BaseException] = {}

        def _run(name):
            t = time.monotonic()
            tasks[name]()
            return time.monotonic() - t

        with ThreadPoolExecutor(max_workers=len(tasks)) as ex:
            futures = {ex.submit(_run, name): name for name in tasks}
            for f in as_completed(futures):
                name = futures[f]
                try:
                    print(f"✅ [{name}] 完成 {f.result():.1f}s")
                except Exception as e:
                    # 行业表是整表快照, 拉失败只告警、保留旧文件, 不挡后面的 adj_bar
                    if name == "sw_industry":
                        print(f"⚠️  申万行业更新失败, 沿用旧文件: {e}")
                    else:
                        print(f"❌ [{name}] 失败: {e}")
                        errors[name] = e
        print(f"raw 更新总耗时 {time.monotonic() - t0:.1f}s")
        if errors:
            msg = "; ".join(f"{k}: {v}" for k, v in errors.items())
            raise RuntimeError(f"raw 更新有 {len(errors)} 个任务失败 —— {msg}") from next(iter(errors.values()))


# =============================================================================
#  st 分片修补
# -----------------------------------------------------------------------------
#  tushare stock_st 从 2016-08-09 才有数据, 之前的 st 分片要么没有 (2010~2015),
#  要么是 0 行的空文件 (2016-01-04 ~ 2016-08-08)。这段用 namechange (证券简称变更史)
#  推: 简称里带 "ST" 的区间即为 ST。在 2016-08-09 之后的重叠期上和 stock_st 对比,
#  precision 100% / recall 99.95% (差的是两只北交所票和摘帽当天的边界)。
#
#  另有 25 个 2016-08-09 之后的 st 分片是 0 行空文件 (抓取时接口偶发返回空),
#  refetch_empty_st_shards 直接重拉 stock_st 补上。
# =============================================================================
ST_STOCK_ST_START = "20160809"      # tushare stock_st 有数据的第一天


def fetch_namechange(max_workers: int = 4, path: str = NAMECHANGE_PATH) -> pd.DataFrame:
    """逐只拉全部资产 (含退市) 的简称变更史, 整表落到 path 并返回.

    不带 ts_code 的 offset 分页会漏掉一部分 (主要是 2006-10-09 的基准简称), 只能逐只拉;
    接口限 500 次/分钟, 超限由 _call 等 60 秒重试, 全市场约 20 分钟。
    """
    assets = pd.read_parquet(ASSETS_PATH, columns=["asset"])["asset"].unique().tolist()
    frames = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(get_namechange, a, tushare_token()) for a in assets]
        for f in tqdm(as_completed(futures), total=len(futures), desc="fetching namechange"):
            frames.append(f.result())
    nc = pd.concat(frames, ignore_index=True).drop_duplicates().sort_values(["asset", "start_date"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_parquet(nc.reset_index(drop=True), path, index=False)
    return nc


def _st_intervals(nc: pd.DataFrame) -> pd.DataFrame:
    """简称变更史 -> ST 区间 [start, end) : end 取同一只票下一条记录的 start_date.

    end_date 字段与"下一条 start_date 前一天"99.9% 一致, 但最后一条常为空,
    用下一条记录的起点更稳; 同一天多条记录时以带 ST 的为准。
    """
    nc = nc[nc["start_date"].notna()].copy()
    nc["is_st"] = nc["name"].str.upper().str.contains("ST")
    nc = nc.sort_values(["asset", "start_date", "is_st"]).drop_duplicates(["asset", "start_date"], keep="last")
    nc["start"] = pd.to_datetime(nc["start_date"])
    nc["end"] = nc.groupby("asset")["start"].shift(-1)
    return nc.loc[nc["is_st"], ["asset", "name", "start", "end"]].reset_index(drop=True)


def _shard_rows(path: str) -> int:
    import pyarrow.parquet as pq
    return pq.read_metadata(path).num_rows


def backfill_st_from_namechange(start_date: str = "20100101", end_date: str = "20160808",
                                path: str = NAMECHANGE_PATH) -> List[str]:
    """用 namechange 快照推出 [start_date, end_date] 每个交易日的 ST 名单, 补进 st 分片.

    只写"没有分片"或"分片 0 行"的日子, 已有数据的分片一律不动; end_date 不得晚于
    stock_st 起始日前一天。schema 与 stock_st 分片一致 (asset/name/date/type/type_name,
    索引存成 __index_level_0__ 列): type="ST", type_name="风险警示板", name 为当时简称。
    只在上市日 ~ 退市日之间出现 (stock_st 里停牌的 ST 票也照样有行, 这里同样不看 bar)。
    返回写入的日期键。
    """
    if end_date >= ST_STOCK_ST_START:
        raise ValueError(f"end_date 必须早于 {ST_STOCK_ST_START} (之后用 stock_st 原样数据)")
    iv = _st_intervals(pd.read_parquet(path))
    mk = pd.read_parquet(ASSETS_PATH, columns=["asset", "list_date", "delist_date"]).drop_duplicates("asset")
    iv = iv.merge(mk, on="asset", how="left")
    iv["end"] = iv["end"].fillna(pd.Timestamp.max)
    list_dt = pd.to_datetime(iv["list_date"])
    delist_dt = pd.to_datetime(iv["delist_date"]).fillna(pd.Timestamp.max)

    os.makedirs(ST_DIR, exist_ok=True)
    written = []
    for d in tqdm(list_day_keys(DAILY_CALENDAR_DIR, start_date, end_date), desc="backfill st"):
        shard = os.path.join(ST_DIR, f"{d}{SHARD_SUFFIX}")
        if os.path.exists(shard) and _shard_rows(shard) > 0:
            continue
        ts = pd.Timestamp(d)
        hit = (iv["start"] <= ts) & (ts < iv["end"]) & (list_dt <= ts) & (ts < delist_dt)
        if not hit.any():
            continue
        df = pd.DataFrame({
            "asset": iv.loc[hit, "asset"].values,
            "name": iv.loc[hit, "name"].values,
            "date": d,
            "type": "ST",
            "type_name": "风险警示板",
        })
        atomic_write_parquet(df, shard, index=True, compression="gzip")
        written.append(d)
    return written


def refetch_empty_st_shards(start_date: str = ST_STOCK_ST_START) -> List[str]:
    """重拉 start_date 之后 0 行的 st 分片 (stock_st 偶发返回空留下的), 返回补上的日期键."""
    written = []
    for f in sorted(os.listdir(ST_DIR)):
        if not f.endswith(SHARD_SUFFIX) or f[:8] < start_date:
            continue
        path = os.path.join(ST_DIR, f)
        if _shard_rows(path) > 0:
            continue
        df = get_st_stocks(f[:8], tushare_token())
        if len(df) > 0:
            atomic_write_parquet(df, path, index=True, compression="gzip")
            written.append(f[:8])
    return written


# =============================================================================
#  adj_factor 断点修补 (改的是 base/adj_bar 分片; raw/equity/adjfactor 已于 2026-11-21 退役,
#  下面 2026-10-31 的实测与修补当时是在 raw adjfactor 分片上做的)
# -----------------------------------------------------------------------------
#  adj_factor 是逐日按 trade_date 抓的, 每天的值是抓取当天 tushare 的口径。tushare 会中途改
#  一只票的整段历史, 于是同一只票的序列前后不在一个基准上 (2026-10-31 全库实测, 上市后 bar 日):
#      * 换基准: 2026-10-27 起 11 只北交所票整段重算 (920227.BJ 1073.15 → 1.1441);
#                2023-06-01 一批北交所票从 1.0 补算成真实累积值 (之前的分片全是 1.0 附近)
#      * 某天落错: 2025-10-09/10 一批票 adj_factor = 1.0, 次日恢复
#      * 除权晚到: 除权日因子没动, 几天到几个月后才补上 (2025-12 一批重整转增, 2026-07-06 统一补)
#      * 上市后 bar 日缺因子 (2025-06-25 / 08-04 一批北交所票)
#  参照: bar 推出的日比值 close_{t-1} / pre_close_t (pre_close 是交易所给的除权昨收),
#  与 tushare 日比值在 99.999% 的上市后票日上一致 (|Δlog| ≤ 1%)。
#
#  修法 (repair_adjfactor):
#    1) 出问题的票逐只重拉 tushare 当前的整段历史 (同一个基准), 整段替换分片里的值; 分片里有、
#       重拉里没有的行 (北交所上市前的新三板段) 按最近重叠日的新旧比例缩放, 保持衔接;
#       上市后 bar 日缺的因子用重拉值补上。
#    2) 重拉后仍与参照不一致的票日 (tushare 当前口径自身的错), 逐个裁决信谁:
#         a. 区间 (上一 bar 日, t] 有已实施的分红送转: 信离 (1+送转)·P/(P−派现) 更近的一方
#         b. 否则, 连续交易 (上一 bar 日就是上一交易日) 或 tushare 比值 < 1 (后复权因子只增不减):
#            信 pre_close
#         c. 否则 (停牌复牌且查不到分红记录): 信 tushare —— 2010~2014 复牌日的 pre_close 常是停牌前
#            收盘价, 没按停牌期间的转增除权 (如 000010.SZ 2013-07-19 10 转 30, pre_close 仍是 23.87)
#       信 pre_close 的票日把 tushare 比值换成参照比值, 以最新一天的 tushare 值为锚往前改
#       (该日之前的所有行乘同一个常数), 以后逐日增量抓来的值照样能接上。
#  改动逐行记在 ADJFACTOR_REPAIR_LOG (旧值/新值), 重跑幂等 (修过的票不再有可修的断点)。
#  改到的 adj_bar 分片按新因子从 raw bar 整日重拼 (adj_* 价格一起更新); 之后还要重算用到 adj_* 的
#  跨日因子, 见 repair_adjfactor docstring。
# =============================================================================
ADJ_BREAK_TOL = 0.01        # |log(tushare 日比值) − log(close_{t-1}/pre_close_t)| 超过它算断点
_ADJ_KEY = ["asset", "date"]


def _load_adjfactor() -> pd.DataFrame:
    """adj_bar 里的 [asset, date("yyyymmdd"), adj_factor], 与 raw bar 同一个日期口径."""
    from quantlib.data.base.bar import load_adj_factor
    return load_adj_factor()


def _load_bar_prices() -> pd.DataFrame:
    return load_shards(BAR_DIR, columns=["asset", "date", "close", "pre_close"]).reset_index(drop=True)


def _ratio_panel(adj: pd.DataFrame, bar: pd.DataFrame) -> pd.DataFrame:
    """bar 日 ⋈ adj_factor ⋈ list_date, 每行与本票上一 bar 日比:

        lr_ts = log(f_t / f_prev)              tushare 日比值
        lr_im = log(close_prev / pre_close_t)  bar 推出的参照比值
        gap   = 两个 bar 日之间隔了几个交易日 (0 = 连续交易)
        listed = 两天都在上市日 (含) 之后 (北交所上市前的新三板段 pre_close 不可靠, 不比)
    """
    cal = pd.Index(sorted(bar["date"].unique()))
    df = bar.merge(adj[_ADJ_KEY + ["adj_factor"]], on=_ADJ_KEY, how="left").sort_values(_ADJ_KEY, ignore_index=True)
    lst = pd.read_parquet(ASSETS_PATH, columns=["asset", "list_date"]).drop_duplicates("asset")
    df = df.merge(lst, on="asset", how="left")
    df["pos"] = cal.get_indexer(df["date"])
    g = df.groupby("asset", sort=False)
    df["prev_date"] = g["date"].shift()
    df["prev_close"] = g["close"].shift()
    df["lr_ts"] = np.log(df["adj_factor"] / g["adj_factor"].shift())
    df["lr_im"] = np.log(df["prev_close"] / df["pre_close"])
    df["gap"] = df["pos"] - g["pos"].shift() - 1
    df["listed"] = df["prev_date"].notna() & (df["list_date"].isna() | (df["prev_date"] >= df["list_date"]))
    return df.drop(columns="pos")


def adjfactor_breaks(tol: float = ADJ_BREAK_TOL, adj: Optional[pd.DataFrame] = None,
                     bar: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """上市后 bar 日上 tushare 日比值与 close_{t-1}/pre_close_t 不一致 (|Δlog| > tol) 的票日,
    外加上市后 bar 日缺 adj_factor 的行 (missing=True)。adj / bar 不给则读全部分片。"""
    adj = _load_adjfactor() if adj is None else adj
    bar = _load_bar_prices() if bar is None else bar
    df = _ratio_panel(adj, bar)
    df["diff"] = df["lr_ts"] - df["lr_im"]
    df["missing"] = df["adj_factor"].isna() & (df["list_date"].isna() | (df["date"] >= df["list_date"]))
    hit = (df["listed"] & (df["diff"].abs() > tol)) | df["missing"]
    cols = ["asset", "date", "prev_date", "gap", "prev_close", "pre_close", "adj_factor", "lr_ts", "lr_im",
            "diff", "missing"]
    return df.loc[hit, cols].reset_index(drop=True)


def _adjfactor_excursions(adj: pd.DataFrame, tol: float = ADJ_BREAK_TOL, max_len: int = 5) -> List[str]:
    """分片里出现"短暂跳开又原样回来"的票 (连续 ≤ max_len 行偏离 > tol, 前后两侧值相同)."""
    s = adj.sort_values(_ADJ_KEY, ignore_index=True)
    f, a = s["adj_factor"].to_numpy(), s["asset"].to_numpy()
    new_run = np.r_[True, (a[1:] != a[:-1]) | (f[1:] != f[:-1])]
    runs = s.assign(run=np.cumsum(new_run)).groupby("run").agg(asset=("asset", "first"), f=("adj_factor", "first"),
                                                                 n=("adj_factor", "size"))
    g = runs.groupby("asset")["f"]
    before, after = g.shift(), g.shift(-1)
    hit = (runs["n"] <= max_len) & (np.log(runs["f"] / before).abs() > tol) & (np.log(after / before).abs() < 1e-9)
    return sorted(runs.loc[hit, "asset"].unique())


def fetch_adjfactor_history(assets: Iterable[str], start_date: str = "20100101",
                            max_workers: int = 4) -> pd.DataFrame:
    """逐只重拉 tushare 当前口径的整段 adj_factor, 返回 [asset, date, adj_factor]."""
    assets = list(assets)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        frames = list(tqdm(ex.map(lambda a: get_adjfactor_history(a, start_date, tushare_token()), assets),
                           total=len(assets), desc="fetching adj_factor history"))
    return pd.concat(frames, ignore_index=True)


def _splice_history(old: pd.DataFrame, new: pd.DataFrame, bar_keys: pd.DataFrame) -> pd.DataFrame:
    """第 1 步: 用重拉的整段历史 new 替换分片里的 old (同一批票).

    两边都有的行取 new; 只在 old 的行乘最近重叠日的 new/old (该票重拉为空则原样保留);
    只在 new 的行只补 bar_keys 里的 (asset, date) (上市后的 bar 日)。返回 [asset, date, adj_factor, src]。
    """
    m = old[_ADJ_KEY + ["adj_factor"]].merge(new.rename(columns={"adj_factor": "f_new"}),
                                             on=_ADJ_KEY, how="outer", indicator=True)
    m["d"] = m["date"].astype(int)
    both = m["_merge"] == "both"
    ref = m.loc[both, ["asset", "d"]].assign(k=(m.loc[both, "f_new"] / m.loc[both, "adj_factor"]))
    lo = m[m["_merge"] == "left_only"].sort_values("d")
    lo = pd.merge_asof(lo, ref.sort_values("d"), on="d", by="asset", direction="nearest")
    scaled = lo.assign(adj_factor=lo["adj_factor"] * lo["k"].fillna(1.0), src="scaled")
    ro = m[m["_merge"] == "right_only"].merge(bar_keys, on=_ADJ_KEY)
    out = pd.concat([
        m.loc[both, _ADJ_KEY].assign(adj_factor=m.loc[both, "f_new"].values, src="refetch"),
        scaled[_ADJ_KEY + ["adj_factor", "src"]],
        ro[_ADJ_KEY].assign(adj_factor=ro["f_new"].values, src="fill"),
    ], ignore_index=True)
    return out.sort_values(_ADJ_KEY, ignore_index=True)


def _judge_residuals(res: pd.DataFrame, divs: pd.DataFrame) -> pd.Series:
    """第 2 步的裁决 (见本节开头 a/b/c): True = 信 pre_close, 把这天的 tushare 比值换掉."""
    if len(divs):
        ev = res[["asset", "date", "prev_date", "prev_close"]].reset_index().merge(divs, on="asset")
        ev = ev[(ev["ex_date"] > ev["prev_date"]) & (ev["ex_date"] <= ev["date"])]
        p, cash = ev["prev_close"], ev["cash_div_tax"].fillna(0.0)
        ev["e"] = np.log((1 + ev["stk_div"].fillna(0.0)) * p / (p - cash))
        expected = ev.groupby("index")["e"].sum()
    else:
        expected = pd.Series(dtype=float)
    e = expected.reindex(res.index)
    by_div = (res["lr_im"] - e).abs() < (res["lr_ts"] - e).abs()
    by_rule = (res["gap"] == 0) | (res["lr_ts"] < 0)
    return by_div.where(e.notna(), by_rule).astype(bool)


def _override_ratios(rows: pd.DataFrame, fixes: pd.DataFrame) -> pd.Series:
    """把 fixes 里每个票日 s 的 tushare 比值换成参照比值: 同票 date < s 的行乘 exp(d_s)
    (d = lr_ts − lr_im), 最新一天不动。rows: [asset, date, adj_factor]; 返回新的 adj_factor (index 同 rows)."""
    if len(fixes) == 0:
        return rows["adj_factor"].copy()
    fx = fixes[["asset", "date", "d"]].assign(k=fixes["date"].astype(int)).sort_values(["asset", "k"])
    # 每个断点之后 (含) 所有断点的 d 之和: 早于该断点的行要乘的总量
    fx["cum"] = fx.iloc[::-1].groupby("asset")["d"].cumsum().iloc[::-1]
    r = rows[["asset", "date"]].assign(k=rows["date"].astype(int)).reset_index().sort_values("k")
    r = pd.merge_asof(r, fx[["asset", "k", "cum"]].sort_values("k"), on="k", by="asset",
                      direction="forward", allow_exact_matches=False)
    c = r.set_index("index")["cum"].reindex(rows.index).fillna(0.0)
    return rows["adj_factor"] * np.exp(c)


def _write_adjfactor_shards(new_rows: pd.DataFrame, backup_dir: Optional[str]) -> List[str]:
    """按日把 new_rows [asset, date, adj_factor] 并进 adj_bar 分片的 adj_factor (改值或补上),
    再按新因子从 raw bar 整日重拼该分片 (adj_* 价格一起更新)。返回改过的日期键."""
    from quantlib.data.base.bar import AdjBarUpdater
    upd = AdjBarUpdater()
    store = upd.store()
    written = []
    for d, part in tqdm(new_rows.groupby("date"), desc="rewriting adj_bar shards"):
        path = os.path.join(ADJ_BAR_DIR, f"{d}{SHARD_SUFFIX}")
        if backup_dir and os.path.exists(path):
            os.makedirs(backup_dir, exist_ok=True)
            shutil.copy2(path, os.path.join(backup_dir, os.path.basename(path)))
        f = upd.stored_factors(d)
        f = pd.Series(dtype="float64") if f is None else f.copy()
        val = part.drop_duplicates("asset", keep="last").set_index("asset")["adj_factor"]
        f = pd.concat([f[~f.index.isin(val.index)], val])
        if upd.write_day(d, factors=f, fetch=False, store=store, update_manifest=False):
            written.append(d)
    if written:
        store.flush_manifest()
    return written


def repair_adjfactor(dry_run: bool = True, tol: float = ADJ_BREAK_TOL, start_date: str = "20100101",
                     backup_dir: Optional[str] = None, max_workers: int = 4) -> Dict[str, pd.DataFrame]:
    """找出 adj_bar 里 adj_factor 的断点并修掉 (做法见本节开头). dry_run=True 只算不写.

    返回:
        breaks    修之前的断点 (adjfactor_breaks)
        residual  重拉后仍与参照不一致的票日, use_pre_close 列是裁决结果
        changes   要改 / 已改的分片行 [asset, date, old, new, src]
        remaining 修完后还在的断点 (= residual 里信 tushare 的那些)

    写盘时 backup_dir 不为空则先把要改的 adj_bar 分片原样拷过去; 改动追加到 ADJFACTOR_REPAIR_LOG。
    adj_bar 分片当场按新因子重拼; 之后要重算跨日用 adj_* 的日频因子 (从 changes 最早的日期起)。
    """
    adj, bar = _load_adjfactor(), _load_bar_prices()
    breaks = adjfactor_breaks(tol, adj, bar)
    assets = sorted(set(breaks["asset"]) | set(_adjfactor_excursions(adj, tol)))
    empty = pd.DataFrame()
    if not assets:
        print("✅ adj_factor: 没有断点")
        return {"breaks": breaks, "residual": empty, "changes": empty, "remaining": breaks}

    # 1) 重拉整段历史替换
    old = adj[adj["asset"].isin(assets)]
    sub_bar = bar[bar["asset"].isin(assets)]
    lst = pd.read_parquet(ASSETS_PATH, columns=["asset", "list_date"]).drop_duplicates("asset")
    fill_keys = sub_bar[_ADJ_KEY].merge(lst, on="asset", how="left")
    fill_keys = fill_keys.loc[fill_keys["list_date"].isna() | (fill_keys["date"] >= fill_keys["list_date"]), _ADJ_KEY]
    fixed = _splice_history(old, fetch_adjfactor_history(assets, start_date, max_workers), fill_keys)

    # 2) tushare 当前口径自身的错: 逐个裁决, 信 pre_close 的以最新值为锚改比值
    panel = _ratio_panel(fixed, sub_bar)
    panel["d"] = panel["lr_ts"] - panel["lr_im"]
    res = panel[panel["listed"] & (panel["d"].abs() > tol)].copy()
    divs = (pd.concat([get_dividend(a, tushare_token()) for a in res["asset"].unique()], ignore_index=True)
            if len(res) else empty)
    res["use_pre_close"] = _judge_residuals(res, divs) if len(res) else pd.Series(dtype=bool)
    fixed["adj_factor"] = _override_ratios(fixed, res[res["use_pre_close"]])

    ch = old[_ADJ_KEY + ["adj_factor"]].merge(fixed, on=_ADJ_KEY, how="outer", suffixes=("_old", ""))
    ch = ch.rename(columns={"adj_factor_old": "old", "adj_factor": "new"})
    changed = ch["old"].isna() | ~np.isclose(ch["old"], ch["new"], rtol=1e-9, atol=0.0)
    changes = ch[changed & ch["new"].notna()].reset_index(drop=True)

    after = adj[~adj["asset"].isin(assets)]
    remaining = adjfactor_breaks(tol, pd.concat([after, fixed[_ADJ_KEY + ["adj_factor"]]]), bar)
    print(f"adj_factor: 断点 {len(breaks)} 个 ({len(assets)} 只票); 重拉后剩 {len(res)} 个, "
          f"其中信 pre_close {int(res['use_pre_close'].sum())} 个; 改 {len(changes)} 行 / "
          f"{changes['date'].nunique()} 个分片; 修完仍有 {len(remaining)} 个")
    if not dry_run and len(changes):
        _write_adjfactor_shards(changes.rename(columns={"new": "adj_factor"}), backup_dir)
        log = changes.assign(repaired_on=date.today().strftime("%Y%m%d"))
        if os.path.exists(ADJFACTOR_REPAIR_LOG):
            log = pd.concat([pd.read_parquet(ADJFACTOR_REPAIR_LOG), log], ignore_index=True)
        atomic_write_parquet(log, ADJFACTOR_REPAIR_LOG, index=False)
    return {"breaks": breaks, "residual": res, "changes": changes, "remaining": remaining}
