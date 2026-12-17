"""
读数入口 (供策略 / 研究 / notebook 调用)
========================================

下游一律从这里取数 (或 `from quantlib.data import ...`) —— cli 只是命令行壳。

    from quantlib.data.store import load_adj_bar, load_factors, trading_calendar
    px  = load_adj_bar("20240101", columns=["adj_close", "adj_vwap"])
    fac = load_factors(["ROC_5", "RV"], "20240101")                  # raw 因子值
    df  = px.merge(fac, on=["asset", "date"], how="left")
    mkt = load_index("CSI_ALL", "20240101", columns=["close", "ret"])  # 指数日线
    fut = load_futures("20240101", products="IM")                     # 股指期货日线 (table= holding / mapping / basic)
    opt = load_options("20240101", products="510050.SH")              # ETF 期权日线 (table="basic" 取合约信息)
    etf = load_etf("510300.SH", "20240101")                           # 期权标的 ETF 日线

读取不依赖因子注册表: 元信息从落盘的 manifest 读, 没注册过的因子也能加载。

原始分片 (raw 层, 原样拼接, 不做任何口径加工) 也从这里读:
    list_day_keys(dirpath, start, end) 列出分片目录里区间内的日期键 (只 listdir)
    load_shards(dirpath, start, end)   读某个 <yyyymmdd>.parquet.gzip 目录的一段区间
    load_dataset(folder, start, end)   同上, folder 相对 dataset/ (旧写法 "equity/bar" 也认)
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from quantlib.data.paths import (
    ADJ_BAR_DIR, DAILY_CALENDAR_DIR, INTRADAY_PX_DIR, DATASET_ROOT, FUT_BAR_DIR, FUT_BASIC_PATH, FUT_HOLDING_DIR, FUT_MAPPING_DIR, FUT_PRODUCTS,
    ETF_DIR, INDEX_CODES, OPT_BAR_DIR, OPT_BASIC_PATH, OPT_UNDERLYINGS,
    day_bounds, index_dir, legacy_path, locate_factor_root,
)
from quantlib.data.store.sharded import (
    DEFAULT_ASSET_COL,
    DEFAULT_DATE_COL,
    MANIFEST_NAME,
    SHARD_SUFFIX,
    FactorMeta,
    FactorStore,
    INTRADAY_ADJ_COLS,
    adj_bar_store,
    intraday_px_store,
)

__all__ = ["load_factor", "load_factors", "load_adj_bar", "load_index", "load_futures", "load_options", "load_etf",
           "trading_calendar",
           "list_day_keys", "load_shards", "load_dataset"]


# =============================================================================
#  原始分片读取 (raw 层)
# =============================================================================
def list_day_keys(
    dirpath: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> List[str]:
    """扫描 <dirpath>/<yyyymmdd>.parquet.gzip, 返回区间内排序后的日期键."""
    if not os.path.isdir(dirpath):
        return []
    sd, ed = day_bounds(start_date, end_date)
    keys = [
        f[: -len(SHARD_SUFFIX)]
        for f in os.listdir(dirpath)
        if f.endswith(SHARD_SUFFIX)
    ]
    return sorted([k for k in keys if sd <= k <= ed])


def load_shards(
    dirpath: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[Sequence[str]] = None,
    max_workers: int = 16,
) -> pd.DataFrame:
    """读 dirpath 下 [start_date, end_date] 的分片, 按日期顺序拼接 (各分片保留自己的 index).

    日期写 yyyymmdd 或 yyyy-mm-dd 都行; columns 只读这些列 (省内存); 分片多时线程池并行读
    (pyarrow 解压会释放 GIL)。区间内一个分片都没有时报错, 而不是返回一张没有列的空表。
    """
    keys = list_day_keys(dirpath, start_date, end_date)
    if not keys:
        raise FileNotFoundError(f"{dirpath} 下 [{start_date}, {end_date}] 区间内没有分片")
    paths = [os.path.join(dirpath, f"{k}{SHARD_SUFFIX}") for k in keys]
    cols = list(columns) if columns is not None else None

    def _read(path):
        return pd.read_parquet(path, columns=cols)

    if len(paths) <= 4 or max_workers <= 1:
        frames = [_read(p) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(paths))) as ex:
            frames = list(ex.map(_read, paths))
    return pd.concat(frames)


def load_dataset(folder, start_date=None, end_date=None):
    """folder 相对 dataset/, 如 "raw/equity/bar"; 旧布局写法 "equity/bar" 自动映射."""
    return load_shards(os.path.join(DATASET_ROOT, legacy_path(folder)), start_date, end_date)


# =============================================================================
#  交易日历
# =============================================================================
def trading_calendar(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    calendar_dir: str = DAILY_CALENDAR_DIR,
) -> pd.DatetimeIndex:
    """交易日历: 直接用 dataset/raw/equity/bar 的分片文件名, 不额外维护日历表。"""
    return pd.DatetimeIndex([pd.Timestamp(k) for k in list_day_keys(calendar_dir, start_date, end_date)])


# =============================================================================
#  便捷读取函数 (供外部 notebook / 脚本调用)
# =============================================================================
_KEYS = [DEFAULT_ASSET_COL, DEFAULT_DATE_COL]


def _factor_store(name: str, factor_root: Optional[str] = None) -> FactorStore:
    """按名字定位因子目录并构造 FactorStore; 元信息取自落盘的 manifest, 没有就用默认值."""
    if factor_root is None:
        factor_root = locate_factor_root(name)
    manifest_path = os.path.join(factor_root, name, MANIFEST_NAME)
    meta = FactorMeta(name=name)
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            meta = FactorMeta.from_dict(json.load(f))
    return FactorStore(meta, root=factor_root)


def load_factor(
    name: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    assets: Optional[Sequence[str]] = None,
    factor_root: Optional[str] = None,
    max_workers: Optional[int] = None,
) -> pd.DataFrame:
    """便捷读取入口, 不需要事先注册因子也能加载已落库数据.

    Args:
        factor_root: 不传则按名字在 dataset/feature → label → base 里找 (label 和
                     delete_flag 不在 feature 下), 传了就只认这个根目录.
        max_workers: 并行读取分片的线程数, 详见 ShardedStore.read.
    """
    return _factor_store(name, factor_root).read(
        start_date=start_date,
        end_date=end_date,
        assets=assets,
        max_workers=max_workers,
    )


def _align_long_frames(dfs: Sequence[pd.DataFrame], how: str) -> pd.DataFrame:
    """多张 [asset(Categorical), date, 值列...] 长表按 (date, asset) 对齐成一张宽表, 按 (date, asset) 排序.

    把 (date, asset) 编成 日序号 × 资产数 + 资产序号 的整数键, 在一张 天 × 票 的稠密网格上数
    每个键出现在几张表里: outer 取出现过的, inner 取每张表都有的, left 取第一张表有的。全程
    O(行数 + 网格大小), 没有排序也没有字符串哈希 —— 原先用 MultiIndex 做 concat, 5 个因子
    500 万行要 ~8s, 这里 ~1s。每张表内 (asset, date) 须唯一 (FactorStore 落盘时已去重)。
    """
    nonempty = [d for d in dfs if len(d)]
    assets = pd.Index(sorted(set().union(*[set(d[DEFAULT_ASSET_COL].cat.categories) for d in nonempty])))
    days = np.unique(np.concatenate([d[DEFAULT_DATE_COL].unique() for d in nonempty]))
    n_assets = len(assets)

    def _keys(d: pd.DataFrame) -> np.ndarray:
        a = d[DEFAULT_ASSET_COL]
        asset_code = assets.get_indexer(a.cat.categories)[a.cat.codes.to_numpy()]
        day_code = np.searchsorted(days, d[DEFAULT_DATE_COL].to_numpy())
        return day_code.astype(np.int64) * n_assets + asset_code

    keys = [_keys(d) for d in nonempty]
    grid = len(days) * n_assets
    if how == "left":
        keep = np.zeros(grid, dtype=bool)
        if len(dfs[0]):
            keep[keys[0]] = True
    else:
        seen = np.zeros(grid, dtype=np.uint16)
        for k in keys:
            seen[k] += 1
        keep = seen == len(dfs) if how == "inner" else seen > 0     # inner: 有空表时交集自然为空
    out_keys = np.flatnonzero(keep)
    row_of = np.cumsum(keep, dtype=np.int32) - 1                      # 网格键 → 输出行号

    out = pd.DataFrame({
        DEFAULT_ASSET_COL: assets.to_numpy()[out_keys % n_assets],
        DEFAULT_DATE_COL: days[out_keys // n_assets],
    })
    for d, k in zip(nonempty, keys):
        ok = keep[k]
        rows = row_of[k[ok]]
        for c in d.columns:
            if c in _KEYS:
                continue
            v = d[c].to_numpy()
            if v.dtype.kind != "f":                                   # 要补 NaN, 非浮点列升成 float64 (同 pandas)
                v = v.astype("float64")
            col = np.full(len(out_keys), np.nan, dtype=v.dtype)
            col[rows] = v[ok]
            out[c] = col
    return out


def load_factors(
    names: Sequence[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    assets: Optional[Sequence[str]] = None,
    factor_root: Optional[str] = None,
    how: str = "outer",
    max_workers: Optional[int] = None,
) -> pd.DataFrame:
    """加载多个因子并按 (asset, date) 对齐成宽表, 按 (date, asset) 排序.

    how: outer (默认, 并集) / inner (交集) / left (以第一个因子的样本为准), 与逐个
    merge 的语义相同。每个因子内部已用线程池并行读分片; 强制串行传 max_workers=1。

        >>> load_factors(["ROC_20", "RV"], "20240101")
    """
    names = list(names)
    if not names:
        return pd.DataFrame()
    fast = how in ("outer", "inner", "left") and len(set(names)) == len(names)
    dfs = [
        _factor_store(n, factor_root).read(start_date, end_date, assets=assets, max_workers=max_workers,
                                           categorical_asset=fast)
        for n in names
    ]
    value_cols = [c for d in dfs for c in d.columns if c not in _KEYS]
    if not fast or not any(len(d) for d in dfs) or len(set(value_cols)) != len(value_cols):
        # 少见情形 (全空 / 列名重复 / 其它 how) 走逐个 merge
        out = dfs[0]
        for nxt in dfs[1:]:
            out = out.merge(nxt, on=_KEYS, how=how)
        return out.sort_values([DEFAULT_DATE_COL, DEFAULT_ASSET_COL]).reset_index(drop=True)

    out = _align_long_frames(dfs, how)
    for c in value_cols:                # 区间内没数据的因子: 整列 NaN (float32, 与落库因子同 dtype)
        if c not in out.columns:
            out[c] = np.float32(np.nan)
    return out[_KEYS + value_cols]


def load_index(
    names: Union[str, Sequence[str], None] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    读取指数日线 (dataset/raw/index/<名字>), 长表按 (date, name) 排序.

    names: 单个名字、名字列表, 或 None (= INDEX_CODES 里已落库的全部)。
    Returns:
        DataFrame[name, asset, date, open, high, low, close, pre_close, vol, amount, ret]
        date 为 datetime64 (与 load_adj_bar 一致), ret 为百分比收益; columns 只取这些值列。

        >>> mkt = load_index("CSI_ALL", "20150101", columns=["close", "ret"])
        >>> wide = load_index(["HS_300", "CHINEXT"]).pivot(index="date", columns="name", values="close")
    """
    if names is None:
        names = [n for n in INDEX_CODES if list_day_keys(index_dir(n))]
    elif isinstance(names, str):
        names = [names]
    cols = None if columns is None else ["asset", "date", *[c for c in columns if c not in ("asset", "date")]]
    frames = [load_shards(index_dir(n), start_date, end_date, columns=cols).assign(name=n) for n in names]
    if not frames:
        return pd.DataFrame(columns=["name", "asset", DEFAULT_DATE_COL])
    out = pd.concat(frames, ignore_index=True)
    out[DEFAULT_DATE_COL] = pd.to_datetime(out[DEFAULT_DATE_COL])
    out = out[["name"] + [c for c in out.columns if c != "name"]]
    return out.sort_values([DEFAULT_DATE_COL, "name"]).reset_index(drop=True)


# =============================================================================
#  中金所股指期货 (raw/futures) / 沪深 ETF 期权 (raw/options) / 期权标的 ETF (raw/etf)
# =============================================================================
_FUT_TABLES = {"bar": FUT_BAR_DIR, "holding": FUT_HOLDING_DIR, "mapping": FUT_MAPPING_DIR, "basic": FUT_BASIC_PATH}


def _load_deriv(tables, all_products, table, start_date, end_date, products, columns) -> pd.DataFrame:
    """期货各表的公共读取 (品种按 asset 前两位筛)."""
    if table not in tables:
        raise KeyError(f"未知表 {table!r}, 可选: {list(tables)}")
    if isinstance(products, str):
        products = [products]
    unknown = set(products or ()) - set(all_products)
    if unknown:
        raise KeyError(f"未知品种 {sorted(unknown)}, 可选: {list(all_products)}")
    path = tables[table]
    if table == "basic":
        out = pd.read_parquet(path)
    else:
        cols = None if columns is None else ["asset", "date", *[c for c in columns if c not in ("asset", "date")]]
        out = load_shards(path, start_date, end_date, columns=cols).reset_index(drop=True)
        out[DEFAULT_DATE_COL] = pd.to_datetime(out[DEFAULT_DATE_COL])
    if products:
        out = out[out["asset"].str[:2].isin(products)]
    if table == "basic":
        return out[[c for c in out.columns if columns is None or c == "asset" or c in columns]].reset_index(drop=True)
    return out.sort_values([DEFAULT_DATE_COL, "asset"], kind="stable").reset_index(drop=True)


def load_futures(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    products: Union[str, Sequence[str], None] = None,
    table: str = "bar",
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    读取中金所股指期货 (dataset/raw/futures), 原样拼接, 按 (date, asset) 排序.

    products: 品种 IF / IH / IC / IM (单个或列表), None = 全部。
    table:
        "bar"     fut_daily [asset, date, pre_close, pre_settle, open, high, low, close, settle,
                  change1, change2, vol(手), amount(万元), oi, oi_chg]; asset 既有具体合约 IF2612.CFX,
                  也有连续合约 IF.CFX (主力) / IFL.CFX (当月) / IFL1~3.CFX (下月/当季/下季)
        "holding" 会员持仓排名 (成交量/多头/空头各前 20) [asset, date, symbol, broker, vol, vol_chg,
                  long_hld, long_chg, short_hld, short_chg]; 某项不在前 20 时为 NaN
        "mapping" 连续合约 → 具体合约 [asset, date, mapping_ts_code]
        "basic"   合约信息快照 (含已到期合约和连续合约, fut_type 1/2), 不按日期筛
    date 为 datetime64 (与 load_index 一致)。

        >>> im = load_futures("20240101", products="IM", columns=["close", "settle", "oi"])
        >>> main = load_futures("20240101", products="IF", table="mapping").query("asset == 'IF.CFX'")
    """
    return _load_deriv(_FUT_TABLES, FUT_PRODUCTS, table, start_date, end_date, products, columns)


def _norm_etf(codes) -> List[str]:
    """"510050" / "510050.SH" → "510050.SH"; 不在 OPT_UNDERLYINGS 里的报错."""
    out = []
    for c in ([codes] if isinstance(codes, str) else codes):
        hit = [k for k in OPT_UNDERLYINGS if k == c or k.split(".")[0] == c]
        if not hit:
            raise KeyError(f"未知期权标的 {c!r}, 可选: {list(OPT_UNDERLYINGS)}")
        out.append(hit[0])
    return out


def load_options(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    products: Union[str, Sequence[str], None] = None,
    table: str = "bar",
    columns: Optional[Sequence[str]] = None,
    contract_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    读取沪深交易所 ETF 期权 (dataset/raw/options), 原样拼接, 按 (date, asset) 排序.

    products: 标的 ETF 代码 (单个或列表, "510050.SH" 或 "510050"), None = 全部; 见 paths.OPT_UNDERLYINGS。
    table:
        "bar"     opt_daily [asset, date, exchange, pre_settle, pre_close, open, high, low, close, settle,
                  vol(张), amount(万元), oi]; asset 是数字代码 (10011425.SH / 90007393.SZ)
        "basic"   合约信息快照 [asset, symbol, name, per_unit, opt_code(=OP+标的代码), call_put, exercise_price,
                  opt_multiplier, s_month, maturity_date, list_date, delist_date, ...], 不按日期筛
    contract_cols: 只对 bar 有效, 从 basic 并上这些列 (如 ["opt_code", "call_put", "exercise_price", "maturity_date"])。
    注意: 分红调整过的合约 per_unit / exercise_price 已变, symbol 带 "A", 算隐含波动率要用调整后的值。

        >>> o = load_options("20240101", products="510300", contract_cols=["call_put", "exercise_price", "maturity_date"])
    """
    if table not in ("bar", "basic"):
        raise KeyError(f"未知表 {table!r}, 可选: ['bar', 'basic']")
    basic = pd.read_parquet(OPT_BASIC_PATH)
    keep = None
    if products is not None:
        ops = {"OP" + c for c in _norm_etf(products)}
        keep = set(basic.loc[basic["opt_code"].isin(ops), "asset"])
    if table == "basic":
        out = basic if keep is None else basic[basic["asset"].isin(keep)]
        if columns is not None:
            out = out[["asset", *[c for c in columns if c != "asset"]]]
        return out.reset_index(drop=True)
    cols = None if columns is None else ["asset", "date", *[c for c in columns if c not in ("asset", "date")]]
    out = load_shards(OPT_BAR_DIR, start_date, end_date, columns=cols).reset_index(drop=True)
    out[DEFAULT_DATE_COL] = pd.to_datetime(out[DEFAULT_DATE_COL])
    if keep is not None:
        out = out[out["asset"].isin(keep)]
    if contract_cols:
        out = out.merge(basic[["asset", *[c for c in contract_cols if c != "asset"]]], on="asset", how="left")
    return out.sort_values([DEFAULT_DATE_COL, "asset"], kind="stable").reset_index(drop=True)


def load_etf(
    codes: Union[str, Sequence[str], None] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    读取期权标的 ETF 日线 (dataset/raw/etf/<yyyymmdd>, 不复权), 长表按 (date, asset) 排序.

    codes: ETF 代码 (单个或列表, 带不带后缀都行), None = 全部 (paths.OPT_UNDERLYINGS)。
    Returns: DataFrame[asset, date, open, high, low, close, pre_close, vol(手), amount(千元), ret(%)]
    """
    cols = None if columns is None else ["asset", "date", *[c for c in columns if c not in ("asset", "date")]]
    out = load_shards(ETF_DIR, start_date, end_date, columns=cols).reset_index(drop=True)
    if codes is not None:
        out = out[out["asset"].isin(_norm_etf(codes))]
    out[DEFAULT_DATE_COL] = pd.to_datetime(out[DEFAULT_DATE_COL])
    return out.sort_values([DEFAULT_DATE_COL, "asset"]).reset_index(drop=True)

def load_adj_bar(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    assets: Optional[Sequence[str]] = None,
    columns: Optional[Sequence[str]] = None,
    adj_bar_dir: str = ADJ_BAR_DIR,
    max_workers: Optional[int] = None,
    intraday_px_dir: str = INTRADAY_PX_DIR,
    intraday_fallback: bool = True,
) -> pd.DataFrame:
    """
    读取复权行情面板 (回测/建模的默认取数入口).

    Returns:
        DataFrame[asset, date, adj_open, adj_high, adj_low, adj_close,
                  adj_pre_close, adj_vwap, vol, amount, adj_factor]

    与 load_factors 的 (asset, date) 可直接 merge, date 均为 datetime64.
    需要还原不复权价 (回测按真实价撮合) 时: raw = adj_close / adj_factor.

        >>> px = load_adj_bar("20240101", columns=["adj_close", "adj_vwap"])
        >>> fac = load_factors(["ROC_5", "RV"], "20240101")
        >>> df = px.merge(fac, on=["asset", "date"], how="left")

    上午执行时点价 (不在 adj_bar 里, 要在 columns 里点名): adj_p1000 / adj_p1130 / adj_v1000 / adj_v1130 /
    adj_l1000 / adj_l1130, 从 dataset/base/intraday_px 读原价再乘 adj_bar 的 adj_factor (口径见
    quantlib.data.base.intraday_px)。行以 adj_bar 为准 (左连)。

    intraday_fallback=True (默认) 时缺分钟数据的 (票, 日) 退回日线价, 保证回测卖得掉:
        adj_v1000 → adj_p1000 → adj_vwap,  adj_v1130 → adj_p1130 → adj_vwap,
        adj_p1000 / adj_p1130 → adj_vwap,  adj_l1000 / adj_l1130 → adj_low
    1min 从 2012-01-04 开始, 之前的日子全部是退回值。2012 年起非北交所退回比例超过 0.5% 会给警告
    (北交所 2022-07-15 前没有 1min, 是已知缺口, 不计入); 逐列退回行数 (非北交所) 记在返回值的
    attrs["intraday_fallback"], 北交所的在 attrs["intraday_fallback_bj"]。
    """
    want = list(columns) if columns is not None else None
    intra = [c for c in (want or []) if c in INTRADAY_ADJ_COLS]
    if not intra:
        return adj_bar_store(data_dir=adj_bar_dir).read(
            start_date=start_date,
            end_date=end_date,
            assets=assets,
            columns=columns,
            max_workers=max_workers,
        )
    return _load_adj_bar_intraday(start_date, end_date, assets, want, intra, adj_bar_dir, max_workers,
                                  intraday_px_dir, intraday_fallback)


# 退回链: 复权列 → 依次尝试的列 (intraday 列用其原价 × adj_factor, 其余取 adj_bar)
_INTRADAY_FALLBACK = {
    "adj_v1000": ("adj_p1000", "adj_vwap"), "adj_v1130": ("adj_p1130", "adj_vwap"),
    "adj_p1000": ("adj_vwap",), "adj_p1130": ("adj_vwap",),
    "adj_l1000": ("adj_low",), "adj_l1130": ("adj_low",),
}
_INTRADAY_FIRST_DAY = pd.Timestamp("2012-01-04")


def _load_adj_bar_intraday(start_date, end_date, assets, want, intra, adj_bar_dir, max_workers,
                           intraday_px_dir, fallback) -> pd.DataFrame:
    keys = [DEFAULT_ASSET_COL, DEFAULT_DATE_COL]
    chain = {c: (_INTRADAY_FALLBACK[c] if fallback else ()) for c in intra}
    used = set(intra) | {f for c in intra for f in chain[c]}
    raw_cols = sorted({INTRADAY_ADJ_COLS[c] for c in used if c in INTRADAY_ADJ_COLS})
    bar_cols = list(dict.fromkeys([c for c in want if c not in INTRADAY_ADJ_COLS and c not in keys]
                                  + [c for c in used if c not in INTRADAY_ADJ_COLS] + ["adj_factor"]))
    px = adj_bar_store(data_dir=adj_bar_dir).read(start_date=start_date, end_date=end_date, assets=assets,
                                                  columns=bar_cols, max_workers=max_workers)
    raw = intraday_px_store(intraday_px_dir).read(start_date=start_date, end_date=end_date, assets=assets,
                                                  columns=raw_cols, max_workers=max_workers)
    px = px.merge(raw, on=keys, how="left") if len(raw) else px.assign(**{c: np.nan for c in raw_cols})
    f = px["adj_factor"].to_numpy("float64")
    adj = {c: (px[INTRADAY_ADJ_COLS[c]].to_numpy("float64") * f).astype("float32")
           for c in used if c in INTRADAY_ADJ_COLS}
    counts = {}
    late = px[DEFAULT_DATE_COL].to_numpy() >= np.datetime64(_INTRADAY_FIRST_DAY)
    # 北交所 1min 是已知缺口 (2022-07-15 前没有), 不计入警告阈值, 单独报
    bj = px[DEFAULT_ASSET_COL].astype(str).str.endswith(".BJ").to_numpy()
    n_bj = 0
    for c in intra:
        v = adj[c].copy()
        miss = np.isnan(v)
        n_late = int((miss & late & ~bj).sum())
        n_bj = max(n_bj, int((miss & late & bj).sum()))
        for fb in chain[c]:
            if not miss.any():
                break
            src = adj[fb] if fb in adj else px[fb].to_numpy("float32")
            v[miss] = src[miss]
            miss = np.isnan(v)
        if chain[c]:
            counts[c] = n_late
        px[c] = v
    out = px[[*keys, *[c for c in want if c not in keys]]].copy()
    out.attrs["intraday_fallback"] = counts
    out.attrs["intraday_fallback_bj"] = n_bj
    n_late = int((late & ~bj).sum())
    worst = max(counts.values(), default=0)
    if n_late and worst > 0.005 * n_late:
        import warnings
        warnings.warn(f"[load_adj_bar] 2012 年起非北交所有 {worst:,}/{n_late:,} 行 ({worst / n_late:.1%}) 缺上午时点价, "
                      f"已退回日线价 (逐列: {counts}; 北交所另有 {n_bj:,} 行); intraday_px 是不是还没更新?",
                      stacklevel=3)
    return out
