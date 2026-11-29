"""
筹码分布 (CYQ, base 层): 1min 成交量分布 + 换手衰减的 350 日窗口估计
=====================================================================

模型 (经典换手衰减, 衰减系数 A, 默认 0.97):

    C_t(p) = (1 - A·tr_t) · C_{t-1}(p) + A·tr_t · D_t(p)

    tr_t   当日换手率 (raw/equity/ratio 的 turnover_rate / 100, 流通股本口径); A·tr_t 截到 [0, 1)
    A      衰减系数 (CYQ_DECAY): 当天的换手只有 A 这么多比例真正换掉了旧筹码 (其余视为日内回转), A<1 衰减更慢
    D_t    当日成交量的价格分布: 每根 1min bar 的 vol 在 [low, high] 上均匀摊开 (归一化到 1)
    C_t    筹码分布

窗口严格截断在过去 W=350 个交易日 (含当天): 第 t-W 天的那笔沉积到 t 时的权重
a_k · Π_{m=k+1..t}(1 - a_m) (a = A·tr) 精确减掉, 于是

    C_t = Σ_{k=t-W+1..t} a_k · Π_{m=k+1..t}(1 - a_m) · D_k

只依赖窗口内的 W 天 —— 增量更新不用存任何状态, 从 t-W+1 冷启动跑到 t 与全量重算逐位一致
(浮点误差内)。输出前按窗口内总量归一化 (各票当天合计 = 1)。

价格网格: 复权价 (1min 不复权价 × 当日复权因子 f_t) 的对数等距网格, 槽号 = floor(ln(价) / step),
同一次运行里全市场共用一套绝对槽号 —— 跨日、跨除权都对得齐, 不用给每只票定基准价。
落盘的 price 是槽中心折回**当日不复权价** (÷ f_t), 可直接与当天收盘价比较; 所以 f 的基准取哪天都行,
只要窗口内的比值对。

复权因子 f 不用 tushare adj_factor (现只存在 base/adj_bar 里), 而是由 raw bar 自己推 (price_chain):
    f_t / f_{t-1} = close_{t-1} / pre_close_t        (pre_close 是交易所给的除权昨收)
与 tushare adj_factor 的日比值在 99.996% 的票日上一致 (2012~2026 实测); 不一致的是逐日抓的 adj_factor
自身的断点 —— 抓数时点不同, tushare 中途给个别票换了基准 (如 2026-10-27 起 920227.BJ 1073 → 1.14),
或个别日子落成 1.0 (2025-10-09 一批)。筹码要把 350 天的成交摆在同一价格轴上, 一个断点就会把分布
劈成相距上千倍的两堆, 所以这里只认价格自身的连续性。

跳过规则:
    * 窗口起点早于第一天 1min 数据 (2012-01-04) 的日期不输出 (回溯不足 350 日)
    * 上市不足 W 个交易日 (list_date 晚于窗口起点) 的票不输出
    * 某天 1min 分片 / ratio 分片缺失: 该天不沉积也不衰减 (当作没有这天), 也不输出这天
    * 某票当天没有成交 (停牌 / 不在 1min 或 bar 分片 / 缺换手率): 当天不沉积不衰减, 不输出这只票

落盘: dataset/base/cyq/<yyyymmdd>.parquet.gzip, 长表 [asset, date, price, chip]
(同一 (asset, date) 多行, 按 price 升序; chip < min_chip 的价位丢掉后再归一化)。

计算分两段:
    1) 逐日 (线程池): 读 1min 的 asset/high/low/vol → numba 摊到对数网格 (_day_hist_kernel, 释放 GIL)
    2) 逐票 (numba prange): 在 (W-1 天预热 + 一段输出日) 上跑递推 (_chip_kernel)
       输出日按 chunk_days 分段, 控制输出缓冲的内存; 每段预热重跑 W-1 天, 逐日直方图在段间复用。
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numba as nb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from quantlib.data.paths import (
    ADJ_BAR_DIR,
    ASSETS_PATH,
    BAR_DIR,
    CYQ_DIR,
    INTRADAY_1MIN_DIR,
    RATIO_DIR,
    day_bounds,
)
from quantlib.data.store.readers import list_day_keys, load_shards
from quantlib.data.store.sharded import (
    DEFAULT_ASSET_COL,
    DEFAULT_DATE_COL,
    SHARD_SUFFIX,
    ShardedStore,
    atomic_write_parquet,
)

__all__ = ["CYQ_WINDOW", "CYQ_LOG_STEP", "CYQ_MIN_CHIP", "CYQ_TURNOVER_COL", "CYQ_DECAY", "CYQ_COLUMNS",
           "DayHist", "price_chain", "build_day_hist", "compute_chips", "CyqStore", "cyq_store", "CyqUpdater",
           "load_cyq"]

CYQ_WINDOW = 350             # 回溯交易日数 (含当天)
CYQ_LOG_STEP = 0.005         # 对数网格步长: 相邻价位差 0.5%
CYQ_MIN_CHIP = 1e-6          # 占比低于此的价位不落盘
CYQ_TURNOVER_COL = "turnover_rate"   # ratio 里的换手率列 (%); 自由流通口径用 turnover_rate_f
CYQ_DECAY = 0.97             # 衰减系数 A: 有效换手 = A × 换手率
CYQ_COLUMNS = ["price", "chip"]
CYQ_DTYPES = {"price": "float32", "chip": "float32"}
CYQ_CHUNK_DAYS = 20          # 每段输出日数: 输出缓冲约 5500 票 × 300 价位 × 20 天 × 8B ≈ 260MB
CYQ_DAY_WORKERS = 4          # 逐日直方图 / 写盘的线程数
_TR_MAX = 1.0 - 1e-6         # 换手率上限: 留出 log(1 - tr) 的有限值


# =============================================================================
#  1) 逐日: 1min 成交量 → 对数网格直方图
# =============================================================================
@nb.njit(cache=True, nogil=True)
def _day_hist_kernel(codes, high, low, vol, adj, step):
    """每根 bar 的 vol 在 [ln(low·adj), ln(high·adj)] / step 上均匀摊到整数槽 [b, b+1).

    codes[r] 是第 r 根 bar 的票号 (-1 跳过), adj[c] 是票 c 的复权因子。
    返回 (lo, cnt, off, w): 票 c 的槽号 lo[c] .. lo[c]+cnt[c]-1, 权重在 w[off[c]:off[c+1]] (合计 1);
    当天没有有效成交的票 cnt=0。
    """
    n = adj.shape[0]
    lo = np.full(n, np.iinfo(np.int64).max, np.int64)
    hi = np.full(n, np.iinfo(np.int64).min, np.int64)
    for r in range(codes.shape[0]):
        c = codes[r]
        if c < 0:
            continue
        a, v, h, l = adj[c], vol[r], high[r], low[r]
        if not (v > 0 and a > 0 and l > 0 and h >= l):       # NaN 在比较里都是 False
            continue
        b0 = np.int64(np.floor(np.log(l * a) / step))
        b1 = np.int64(np.floor(np.log(h * a) / step))
        if b0 < lo[c]:
            lo[c] = b0
        if b1 > hi[c]:
            hi[c] = b1

    cnt = np.zeros(n, np.int64)
    off = np.zeros(n + 1, np.int64)
    for c in range(n):
        if hi[c] >= lo[c]:
            cnt[c] = hi[c] - lo[c] + 1
        else:
            lo[c] = 0
        off[c + 1] = off[c] + cnt[c]

    w = np.zeros(off[n], np.float64)
    tot = np.zeros(n, np.float64)
    for r in range(codes.shape[0]):
        c = codes[r]
        if c < 0:
            continue
        a, v, h, l = adj[c], vol[r], high[r], low[r]
        if not (v > 0 and a > 0 and l > 0 and h >= l):
            continue
        ul = np.log(l * a) / step
        uh = np.log(h * a) / step
        b0 = np.int64(np.floor(ul))
        b1 = np.int64(np.floor(uh))
        base = off[c] - lo[c]
        if b1 == b0:
            w[base + b0] += v
        else:                                              # b1 > b0 ⇒ uh > ul
            span = uh - ul
            for b in range(b0, b1 + 1):
                seg = min(uh, b + 1.0) - max(ul, float(b))
                if seg > 0:
                    w[base + b] += v * seg / span
        tot[c] += v

    for c in range(n):
        if tot[c] > 0:
            for i in range(off[c], off[c + 1]):
                w[i] /= tot[c]
    return lo, cnt, off, w


@dataclass(frozen=True)
class DayHist:
    """一天的成交量价格分布. tr=0 的票当天不沉积 (无成交 / 缺复权因子 / 缺换手率)."""
    day: str
    assets: np.ndarray              # (n,) object, 升序
    lo: np.ndarray                  # (n,) int64 起始槽号
    cnt: np.ndarray                 # (n,) int64 槽数
    off: np.ndarray                 # (n+1,) int64, 票 i 的权重在 w[off[i]:off[i+1]]
    w: np.ndarray                   # float64, 每票合计 1
    tr: np.ndarray                  # (n,) float64 换手率 ∈ [0, 1)
    adj: np.ndarray                 # (n,) float64 当日复权因子


def _dict_column(tb: pa.Table, col: str):
    """字典编码列 → (编码 int64, 去重值 object); 空值编码 -1。"""
    arr = tb.column(col).unify_dictionaries().combine_chunks() if tb.num_rows else None
    if arr is None:
        return np.zeros(0, np.int64), np.array([], dtype=object)
    if isinstance(arr, pa.ChunkedArray):                   # 0 个 chunk 时 combine_chunks 返回 ChunkedArray
        arr = pa.concat_arrays(arr.chunks)
    codes = arr.indices.fill_null(-1).to_numpy().astype(np.int64)
    return codes, np.asarray(arr.dictionary.to_pylist(), dtype=object)


def _day_series(path: str, col: str, asset_col: str) -> Optional[pd.Series]:
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path, columns=[asset_col, col])
    return df.drop_duplicates(asset_col, keep="last").set_index(asset_col)[col]


@nb.njit(cache=True)
def _chain_kernel(codes, close, pre_close, n_assets):
    """按行序 (= 日期序) 累乘 close_{t-1} / pre_close_t, 返回每行的 f."""
    last = np.full(n_assets, np.nan)
    logf = np.zeros(n_assets)
    out = np.empty(codes.shape[0])
    for r in range(codes.shape[0]):
        c = codes[r]
        if c < 0:
            out[r] = np.nan
            continue
        if last[c] > 0 and pre_close[r] > 0:               # NaN 比较为 False
            logf[c] += np.log(last[c] / pre_close[r])
        out[r] = np.exp(logf[c])
        if close[r] > 0:
            last[c] = close[r]
    return out


def price_chain(
    start_date: str,
    end_date: str,
    keep_from: Optional[str] = None,
    bar_dir: str = BAR_DIR,
    asset_col: str = DEFAULT_ASSET_COL,
    workers: int = 8,
) -> Dict[str, pd.Series]:
    """由 raw bar 推复权因子: f_t / f_{t-1} = close_{t-1} / pre_close_t, 每票在区间内第一个 bar 上 f = 1.

    停牌跨过的日子 close_{t-1} 取上一个有 bar 的交易日; 缺 close / pre_close 的那步比值记 1。
    返回 {yyyymmdd: Series(index=asset, f_t)}, 只含 >= keep_from 的日子 (链仍从 start_date 起算)。
    全量 (2010~, 1350 万行) 约 3 秒: 按分片顺序读 (分片即日期序), 字典编码取票号, numba 顺序扫一遍。
    """
    keys = list_day_keys(bar_dir, start_date, end_date)
    if not keys:
        return {}

    def _read(k):
        return pq.read_table(os.path.join(bar_dir, f"{k}{SHARD_SUFFIX}"),
                             columns=[asset_col, "close", "pre_close"], read_dictionary=[asset_col])

    with ThreadPoolExecutor(max_workers=workers) as ex:
        tables = list(ex.map(_read, keys))
    tb = pa.concat_tables(tables, promote_options="default")
    codes, uniq = _dict_column(tb, asset_col)
    f = _chain_kernel(codes, tb.column("close").to_numpy().astype(np.float64),
                      tb.column("pre_close").to_numpy().astype(np.float64), len(uniq))
    out, row = {}, 0
    for k, t in zip(keys, tables):
        n = t.num_rows
        if not keep_from or k >= keep_from:
            c = codes[row:row + n]
            s = pd.Series(f[row:row + n], index=uniq[np.maximum(c, 0)])[c >= 0]
            out[k] = s if s.index.is_unique else s.groupby(level=0).last()     # 同日重复行取最后一行
        row += n
    return out


def build_day_hist(
    day: str,
    adj: Optional[pd.Series] = None,
    step: float = CYQ_LOG_STEP,
    turnover_col: str = CYQ_TURNOVER_COL,
    minute_dir: str = INTRADAY_1MIN_DIR,
    adj_dir: str = ADJ_BAR_DIR,
    ratio_dir: str = RATIO_DIR,
    asset_col: str = DEFAULT_ASSET_COL,
) -> Optional[DayHist]:
    """读一天的 1min (asset/high/low/vol) + 换手率, 按复权因子摊成对数网格直方图.

    adj: 当日复权因子 (index=asset), 一般是 price_chain 的结果; 不给就读 adj_bar 分片的 adj_factor
    (单独看某一天时用; 跨日比较请用 price_chain, 原因见模块说明)。
    1min / ratio (以及 adj 不给时的 adj_bar) 任一分片缺失返回 None (整天跳过)。
    """
    min_path = os.path.join(minute_dir, f"{day}{SHARD_SUFFIX}")
    if not os.path.exists(min_path):
        return None
    adj_s = adj if adj is not None else \
        _day_series(os.path.join(adj_dir, f"{day}{SHARD_SUFFIX}"), "adj_factor", asset_col)
    tr_s = _day_series(os.path.join(ratio_dir, f"{day}{SHARD_SUFFIX}"), turnover_col, asset_col)
    if adj_s is None or tr_s is None:
        return None

    tb = pq.read_table(min_path, columns=[asset_col, "high", "low", "vol"], read_dictionary=[asset_col])
    codes, uniq = _dict_column(tb, asset_col)
    order = np.argsort(uniq)                               # 票号按代码升序, 下游 union 好对齐
    rank = np.empty(len(uniq), np.int64)
    rank[order] = np.arange(len(uniq))
    codes = np.where(codes >= 0, rank[np.maximum(codes, 0)], -1)
    assets = uniq[order]

    idx = pd.Index(assets)
    adj = adj_s.reindex(idx).to_numpy(np.float64)
    tr = (tr_s.reindex(idx).to_numpy(np.float64) / 100.0)
    lo, cnt, off, w = _day_hist_kernel(
        codes,
        tb.column("high").to_numpy().astype(np.float64),
        tb.column("low").to_numpy().astype(np.float64),
        tb.column("vol").to_numpy().astype(np.float64),
        adj, float(step))
    ok = (cnt > 0) & (tr > 0)                              # NaN 换手率在这里也是 False
    tr = np.where(ok, np.minimum(tr, _TR_MAX), 0.0)
    return DayHist(day, assets, lo, cnt, off, w, tr, adj)


# =============================================================================
#  2) 逐票: 350 日窗口递推
# =============================================================================
@nb.njit(cache=True, parallel=True)
def _out_extent_kernel(has, lo, cnt, out_rows, elig, window):
    """每个 (输出日, 票) 的输出槽区间 = 窗口内各天沉积区间的并集外包: [amin, amin + n_out)."""
    n_days, n = has.shape
    n_o = out_rows.shape[0]
    amin = np.zeros((n_o, n), np.int64)
    n_out = np.zeros((n_o, n), np.int64)
    for j in nb.prange(n):
        for o in range(n_o):
            d = out_rows[o]
            if not (elig[o, j] and has[d, j]):
                continue
            mn = np.iinfo(np.int64).max
            mx = np.iinfo(np.int64).min
            for k in range(max(0, d - window + 1), d + 1):
                if has[k, j]:
                    if lo[k, j] < mn:
                        mn = lo[k, j]
                    if lo[k, j] + cnt[k, j] - 1 > mx:
                        mx = lo[k, j] + cnt[k, j] - 1
            amin[o, j] = mn
            n_out[o, j] = mx - mn + 1
    return amin, n_out


@nb.njit(cache=True, parallel=True)
def _chip_kernel(has, lo, cnt, off, tr, w, out_of_day, amin, n_out, out_off, window, min_chip,
                 out_chip, out_bin):
    """逐票跑 C_t = (1-tr)·C_{t-1} + tr·D_t, 并精确扣掉第 t-window 天的沉积.

    out_of_day[d] = 第 d 天在输出日里的序号 (不输出为 -1); 结果写进
    out_chip / out_bin[out_off[o, j] : out_off[o, j] + n_out[o, j]], 低于 min_chip 的价位写 0。
    """
    n_days, n = has.shape
    for j in nb.prange(n):
        need = False
        for o in range(n_out.shape[0]):
            if n_out[o, j] > 0:
                need = True
                break
        if not need:
            continue
        lmin = np.iinfo(np.int64).max
        lmax = np.iinfo(np.int64).min
        for d in range(n_days):
            if has[d, j]:
                lmin = min(lmin, lo[d, j])
                lmax = max(lmax, lo[d, j] + cnt[d, j] - 1)
        state = np.zeros(lmax - lmin + 1, np.float64)
        cum = np.zeros(n_days, np.float64)                 # cum[d] = Σ_{m<=d} ln(1 - tr_m)
        acc = 0.0
        for d in range(n_days):
            if has[d, j]:
                t = tr[d, j]
                keep = 1.0 - t
                for i in range(state.shape[0]):
                    state[i] *= keep
                acc += np.log(keep)
                base = lo[d, j] - lmin
                p = off[d, j]
                for b in range(cnt[d, j]):
                    state[base + b] += t * w[p + b]
            cum[d] = acc
            k = d - window                                  # 刚滑出窗口的那天
            if k >= 0 and has[k, j]:
                wt = tr[k, j] * np.exp(cum[d] - cum[k])
                base = lo[k, j] - lmin
                p = off[k, j]
                for b in range(cnt[k, j]):
                    v = state[base + b] - wt * w[p + b]
                    state[base + b] = v if v > 0.0 else 0.0
            o = out_of_day[d]
            if o < 0 or n_out[o, j] == 0:
                continue
            a0 = amin[o, j] - lmin
            m = n_out[o, j]
            q = out_off[o, j]
            tot = 0.0
            for b in range(m):
                tot += state[a0 + b]
            thr = max(min_chip, 1e-12) * tot                # 1e-12: 扣过期沉积留下的舍入残渣
            kept = 0.0
            for b in range(m):
                if state[a0 + b] >= thr:
                    kept += state[a0 + b]
            for b in range(m):
                v = state[a0 + b]
                out_chip[q + b] = v / kept if (kept > 0 and v >= thr) else 0.0
                out_bin[q + b] = amin[o, j] + b


def _stack_hists(hists: Sequence[Optional[DayHist]]):
    """一段日子的直方图铺成 (天 × 票) 稠密数组; 缺的天整行 has=False."""
    names = [h.assets for h in hists if h is not None]
    universe = np.unique(np.concatenate(names)) if names else np.array([], dtype=object)
    uidx = pd.Index(universe)
    n_days, n = len(hists), len(universe)
    lo = np.zeros((n_days, n), np.int64)
    cnt = np.zeros((n_days, n), np.int64)
    off = np.zeros((n_days, n), np.int64)
    tr = np.zeros((n_days, n), np.float64)
    adj = np.full((n_days, n), np.nan)
    ws, base = [], 0
    for d, h in enumerate(hists):
        if h is None:
            continue
        pos = uidx.get_indexer(h.assets)
        lo[d, pos], cnt[d, pos], tr[d, pos], adj[d, pos] = h.lo, h.cnt, h.tr, h.adj
        off[d, pos] = h.off[:-1] + base
        ws.append(h.w)
        base += len(h.w)
    w = np.concatenate(ws) if ws else np.zeros(0)
    has = (tr > 0) & (cnt > 0)
    return universe, has, lo, cnt, off, tr, adj, w


def compute_chips(
    hists: Sequence[Optional[DayHist]],
    out_rows: Sequence[int],
    first_ok_day: Optional[pd.Series] = None,
    window: int = CYQ_WINDOW,
    step: float = CYQ_LOG_STEP,
    min_chip: float = CYQ_MIN_CHIP,
    days: Optional[Sequence[str]] = None,
    decay: float = CYQ_DECAY,
) -> Dict[int, pd.DataFrame]:
    """在一段连续交易日的直方图上算筹码分布.

    Args:
        hists: 连续交易日的 DayHist (缺的天传 None); 输出日 d 要用到 hists[d-window+1 .. d]。
        out_rows: 要输出的日序号 (升序, 都 >= window-1)。
        first_ok_day: 可选, {asset: 上市日 yyyymmdd} 的 Series —— 窗口起点早于上市日的票不输出
            (上市不足 window 天), 不在里面的票也不输出; 需同时给 days (各行的 yyyymmdd)。
        decay: 衰减系数 A, 递推用 A × 换手率 (DayHist.tr 存的是原始换手率)。
    Returns:
        {输出日序号: DataFrame[asset, price, chip]} (没有任何票可输出的日子不在里面)。
    """
    out_rows = np.asarray(out_rows, np.int64)
    if len(out_rows) == 0:
        return {}
    if out_rows.min() < window - 1:
        raise ValueError(f"输出日序号须 >= window-1={window - 1}, 拿到 {out_rows.min()}")
    if not 0 < decay <= 1:
        raise ValueError(f"衰减系数须在 (0, 1], 拿到 {decay}")
    universe, has, lo, cnt, off, tr, adj, w = _stack_hists(hists)
    tr = np.minimum(tr * decay, _TR_MAX)
    n = len(universe)

    elig = np.ones((len(out_rows), n), np.bool_)
    if first_ok_day is not None:
        if days is None:
            raise ValueError("给了 first_ok_day 就要给 days")
        ok = pd.Series(first_ok_day).reindex(universe).fillna("99999999").to_numpy(str)   # 不认识的票不输出
        for o, d in enumerate(out_rows):
            elig[o] = ok <= days[d - window + 1]

    amin, n_out = _out_extent_kernel(has, lo, cnt, out_rows, elig, window)
    out_off = np.zeros(n_out.size + 1, np.int64)
    np.cumsum(n_out.ravel(), out=out_off[1:])
    out_chip = np.zeros(out_off[-1], np.float32)
    out_bin = np.zeros(out_off[-1], np.int64)
    out_of_day = np.full(len(hists), -1, np.int64)
    out_of_day[out_rows] = np.arange(len(out_rows))
    _chip_kernel(has, lo, cnt, off, tr, w, out_of_day, amin, n_out,
                 out_off[:-1].reshape(n_out.shape), int(window), float(min_chip), out_chip, out_bin)

    result = {}
    for o, d in enumerate(out_rows):
        s, e = out_off[o * n], out_off[(o + 1) * n]
        if e == s:
            continue
        chip, bins = out_chip[s:e], out_bin[s:e]
        stock = np.repeat(np.arange(n), n_out[o])
        keep = chip > 0
        chip, bins, stock = chip[keep], bins[keep], stock[keep]
        price = np.exp((bins + 0.5) * step) / adj[d, stock]     # 槽中心, 折回当日不复权价
        result[int(d)] = pd.DataFrame({
            DEFAULT_ASSET_COL: universe[stock],
            "price": price.astype(np.float32),
            "chip": chip,
        })
    return result


# =============================================================================
#  存储 + 增量入库
# =============================================================================
class CyqStore(ShardedStore):
    """dataset/base/cyq/<yyyymmdd>.parquet.gzip: 长表 [asset, date, price, chip].

    同一 (asset, date) 有多行, 所以不走 ShardedStore.upsert (那里按 (asset, date) 去重),
    逐日整片写 (write_day)。读 / 删 / manifest / coverage 沿用基类。
    """

    def __init__(self, data_dir: str = CYQ_DIR, params: Optional[dict] = None,
                 asset_col: str = DEFAULT_ASSET_COL, date_col: str = DEFAULT_DATE_COL):
        super().__init__(data_dir=data_dir, asset_col=asset_col, date_col=date_col,
                         value_cols=CYQ_COLUMNS, dtypes=CYQ_DTYPES, name="cyq")
        self.params = dict(params or {})

    def write_day(self, day_key: str, df: pd.DataFrame) -> int:
        """整片写一天 [asset, price, chip] (date 按 day_key 补), 已有分片直接覆盖."""
        os.makedirs(self.data_dir, exist_ok=True)
        out = pd.DataFrame({
            self.asset_col: df[self.asset_col].to_numpy(),
            self.date_col: pd.Timestamp(day_key).as_unit("ns"),
            **{c: df[c].to_numpy().astype(CYQ_DTYPES[c]) for c in CYQ_COLUMNS},
        })
        # 浮点列逐字节拆开再 gzip (byte_stream_split): 分片小 ~40%; 字典编码只给 asset/date,
        # 否则 pyarrow 对浮点列先试字典编码, 拆字节就不生效
        atomic_write_parquet(out, self._shard_path(day_key), use_dictionary=[self.asset_col, self.date_col],
                             use_byte_stream_split=CYQ_COLUMNS)
        return len(out)

    def _manifest_payload(self) -> dict:
        return {"name": self.name, "columns": CYQ_COLUMNS, "params": self.params,
                "description": "筹码分布: 1min 成交量分布 + 换手衰减 (有效换手 = decay × 换手率), 窗口严格截断; "
                               "price 为当日不复权价 (对数网格槽中心), chip 为占比 (各票当日合计 1)"}


def cyq_store(data_dir: str = CYQ_DIR, **params) -> CyqStore:
    return CyqStore(data_dir, params=params or None)


def load_cyq(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    assets: Optional[Sequence[str]] = None,
    data_dir: str = CYQ_DIR,
) -> pd.DataFrame:
    """读筹码分布长表 [asset, date, price, chip], 按 (date, asset, price) 排序.

    一天约 80 万行 (5000 票 × ~150 价位), 长区间请给 assets 或分段读。
        cyq = load_cyq("20261030", "20261030")
        win = (cyq.chip * (cyq.price <= cyq.asset.map(close))).groupby(cyq.asset).sum()   # 获利比例
    """
    return CyqStore(data_dir).read(start_date, end_date, assets=assets)


def _list_dates(assets_path: str = ASSETS_PATH) -> pd.Series:
    """{asset: 上市日 yyyymmdd} —— 窗口起点 >= 上市日才算回溯够 window 天."""
    a = pd.read_parquet(assets_path, columns=[DEFAULT_ASSET_COL, "list_date"])
    a = a.dropna(subset=["list_date"]).drop_duplicates(DEFAULT_ASSET_COL, keep="last")
    return a.set_index(DEFAULT_ASSET_COL)["list_date"].astype(str).str.replace("-", "").str[:8]


class CyqUpdater:
    """按日增量构建 dataset/base/cyq, 语义同 AdjBarUpdater: 已有分片跳过, rebuild 先删再算.

    可输出的日子: 1min 分片存在, 且往前数 window 个交易日 (交易日历 = raw/equity/bar 文件名)
    的起点不早于第一天 1min 数据。
    """

    def __init__(
        self,
        out_dir: str = CYQ_DIR,
        window: int = CYQ_WINDOW,
        step: float = CYQ_LOG_STEP,
        min_chip: float = CYQ_MIN_CHIP,
        turnover_col: str = CYQ_TURNOVER_COL,
        decay: float = CYQ_DECAY,
        chunk_days: int = CYQ_CHUNK_DAYS,
        workers: int = CYQ_DAY_WORKERS,
        minute_dir: str = INTRADAY_1MIN_DIR,
        calendar_dir: str = BAR_DIR,
    ):
        self.out_dir = out_dir
        self.window = int(window)
        self.step = float(step)
        self.min_chip = float(min_chip)
        self.turnover_col = turnover_col
        self.decay = float(decay)
        self.chunk_days = max(1, int(chunk_days))
        self.workers = max(1, int(workers))
        self.minute_dir = minute_dir
        self.calendar_dir = calendar_dir

    @property
    def params(self) -> dict:
        return {"window": self.window, "log_step": self.step, "min_chip": self.min_chip,
                "turnover_col": self.turnover_col, "decay": self.decay, "adj": "bar close/pre_close chain"}

    def store(self) -> CyqStore:
        return CyqStore(self.out_dir, params=self.params)

    def plan(self, start_date: Optional[str] = None, end_date: Optional[str] = None,
             done: Sequence[str] = ()) -> List[str]:
        """[start, end] 内可输出且还没落盘的交易日."""
        calendar = list_day_keys(self.calendar_dir, None, end_date)
        minute_days = set(list_day_keys(self.minute_dir, None, end_date))
        if not minute_days:
            return []
        first_min = min(minute_days)
        sd, _ = day_bounds(start_date)
        done = set(done)
        return [d for i, d in enumerate(calendar)
                if i >= self.window - 1 and calendar[i - self.window + 1] >= first_min
                and d >= sd and d in minute_days and d not in done]

    def update(self, start_date: Optional[str] = None, end_date: Optional[str] = None,
               rebuild: bool = False) -> int:
        store = self.store()
        if rebuild:
            if start_date or end_date:
                store.drop_range(start_date, end_date)
            else:
                store.drop()
        else:
            old = (store.read_manifest() or {}).get("params")
            if old is not None and old != self.params:
                raise RuntimeError(
                    f"cyq 已落盘参数 {old} 与当前 {self.params} 不一致, 请先重建: "
                    "python -m cli update --cyq --rebuild")

        todo = self.plan(start_date, end_date, done=store.list_shard_keys())
        if not todo:
            print("⏭️  cyq: 无新增日期, 已跳过")
            return 0

        calendar = list_day_keys(self.calendar_dir, None, todo[-1])
        pos = {d: i for i, d in enumerate(calendar)}
        list_dates = _list_dates()

        # 输出日按日历位置切段, 每段 [首日-window+1, 末日] 的直方图在段间复用 (段是按时间推进的)
        chunks, cur = [], [todo[0]]
        for d in todo[1:]:
            if pos[d] - pos[cur[0]] < self.chunk_days:
                cur.append(d)
            else:
                chunks.append(cur)
                cur = [d]
        chunks.append(cur)

        # 复权链从 bar 第一天起算 (读全量 close/pre_close 约 4s): 网格锚点与这次从哪天算起无关,
        # 增量单算一天与长段全量算出的价位逐格一致; 只取本次用到的日子
        need_from = calendar[max(0, pos[todo[0]] - self.window + 1)]
        chain = price_chain(calendar[0], todo[-1], keep_from=need_from, bar_dir=self.calendar_dir)
        hist_cache: Dict[str, Optional[DayHist]] = {}
        total, written_days = 0, 0
        bar = tqdm(total=len(todo), desc="building cyq")
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            pending_writes = []
            for chunk in chunks:
                lo_i, hi_i = pos[chunk[0]] - self.window + 1, pos[chunk[-1]]
                span = calendar[lo_i:hi_i + 1]
                for d in [d for d in hist_cache if d < span[0]]:
                    del hist_cache[d]
                missing = [d for d in span if d not in hist_cache]
                for d, h in zip(missing, ex.map(lambda d: self._hist(d, chain.get(d)), missing)):
                    hist_cache[d] = h
                out_rows = [pos[d] - lo_i for d in chunk]
                res = compute_chips([hist_cache[d] for d in span], out_rows, first_ok_day=list_dates,
                                    window=self.window, step=self.step, min_chip=self.min_chip, days=span,
                                    decay=self.decay)
                for f in pending_writes:                     # 上一段的写盘与本段的计算重叠
                    total += f.result()
                pending_writes = [ex.submit(store.write_day, span[r], df) for r, df in res.items()]
                written_days += len(res)
                bar.update(len(chunk))
            for f in pending_writes:
                total += f.result()
        bar.close()

        if total > 0:
            store.flush_manifest()
        skipped = len(todo) - written_days
        if skipped:
            print(f"   ↳ cyq: {skipped} 天因缺 ratio 分片或无可输出的票被跳过")
        print(f"✅ cyq: 入库 {total:,} 行 ({written_days} 个交易日)")
        return total

    def _hist(self, day: str, adj: Optional[pd.Series]) -> Optional[DayHist]:
        if adj is None:                                     # 当天没有 bar 分片
            return None
        return build_day_hist(day, adj=adj, step=self.step, turnover_col=self.turnover_col,
                              minute_dir=self.minute_dir)
