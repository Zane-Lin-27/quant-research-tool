"""
筹码分布汇总指标 (base 层): 由 dataset/base/cyq 逐日派生, 每票每天一行
======================================================================

字段名沿用 tushare cyq_perf, 便于对照 (口径差异见下):

    his_low / his_high      窗口内筹码分布的最低 / 最高价 (首尾价位槽的外沿)
    cost_5pct ... cost_95pct 成本分位: 累计筹码占比达到 5/15/50/85/95% 的价格
    weight_avg              筹码加权平均成本
    winner_rate             获利比例: 价格 <= 当日收盘价的筹码占比 (0~1, tushare 是百分数)
    conc_90 / conc_70       筹码集中度: (cost_95 - cost_5) / (cost_95 + cost_5), 70% 用 15/85; 越小越集中

筹码峰压力位 / 支撑位 (本库自有, tushare 没有; 识别方法见下方 "筹码峰" 一节):
    n_peaks                       有效筹码峰个数 (盆地占比 >= 3%)
    res_price res_mass res_mass05 最近压力峰 (收盘价上方) 的价位 / 盆地占比 / 峰位 ±5% 内占比
    sup_price sup_mass sup_mass05 最近支撑峰 (收盘价下方, 含) 的同上
    res_max_price res_max_mass    上方占比最大的峰; sup_max_* 下方占比最大的峰
    没有对应峰记 NaN; 收盘价缺失时除 n_peaks 外为 NaN

所有价格都是当日不复权价, 与 cyq 一致。cyq 每个价位槽在对数价格上宽 log_step, 槽内假定筹码在
对数价格上均匀分布: 分位数在槽内对数插值, 获利比例按收盘价落在槽内的位置切分,
加权平均成本用槽内均值 (e^b - e^a) / (b - a) 而不是槽中心。

需要前一天筹码等跨日信息的派生因子 (如已实现亏损比率 cplr) 不放这里, 在 feature 层
(quantlib.data.feature.factors_cyq, 数据源 SOURCE_CYQ 逐日读 cyq 分片)。

落盘 dataset/base/cyq_perf/<yyyymmdd>.parquet.gzip (PanelStore, 分片平铺), 增量语义同 adj_bar。
收盘价取 raw/equity/bar 的 close; 某票当天没有收盘价时 winner_rate 为 NaN, 其余照算。

筹码峰的识别 (每票, cyq 的对数价格网格, 槽宽 step)
------------------------------------------------
1. 稀疏价位槽摊到稠密网格 (缺的槽记 0), 高斯平滑 (sigma = PEAK_SIGMA 槽, 默认 3 槽 ≈ 1.5%);
2. 平滑密度上找局部极大 / 极小, 按相对显著度合并小峰: prom = h - max(左谷, 右谷) (边界谷记 0),
   反复删掉 prom / h 最小的峰 (连同较高的相邻谷), 直到全部 >= PEAK_PROM_RATIO;
3. 每个峰的盆地 = 两侧谷之间的区间 (谷槽归右边的峰), 峰占比 mass = 盆地内原始筹码占比;
   另记峰位 ±PEAK_WIN (对数) 内的筹码占比 mass05。mass < PEAK_MIN_MASS 的小峰不算压力 / 支撑;
4. 峰位 > 当日收盘价的是压力峰, <= 收盘价的是支撑峰 (峰位取稠密槽中心)。

研究结论 (research/chip_sr, 2026-11-07): 距压力 / 支撑的距离、峰占比本身 IC 很弱, 近似获利比例的局部版本;
站上压力峰 (突破) 之后整体跑输, 是回避信号而不是买点。这些列只当基础数据存, 不是因子。
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Sequence

import numba as nb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from quantlib.data.base.cyq import CYQ_LOG_STEP, CyqStore, _dict_column
from quantlib.data.paths import BAR_DIR, CYQ_DIR, CYQ_PERF_DIR
from quantlib.data.store.sharded import DEFAULT_ASSET_COL, DEFAULT_DATE_COL, SHARD_SUFFIX, PanelStore

__all__ = ["CYQ_PERF_COLUMNS", "CYQ_PEAK_COLUMNS", "ChipDay", "read_chip_day", "chip_summary", "chip_peaks",
           "cyq_perf_day", "cyq_perf_store", "CyqPerfUpdater", "load_cyq_perf"]

PEAK_SIGMA = 3.0          # 筹码峰: 平滑核 sigma (槽)
PEAK_PROM_RATIO = 0.3     # 筹码峰: 相对显著度阈值
PEAK_MIN_MASS = 0.03      # 筹码峰: 有效峰的最小盆地占比
PEAK_WIN = 0.05           # 筹码峰: mass05 的半宽 (对数价)
CYQ_PEAK_COLUMNS = ["n_peaks", "res_price", "res_mass", "res_mass05", "sup_price", "sup_mass", "sup_mass05",
                    "res_max_price", "res_max_mass", "sup_max_price", "sup_max_mass"]

CYQ_QUANTILES = (0.05, 0.15, 0.50, 0.85, 0.95)
CYQ_PERF_COLUMNS = ["his_low", "his_high", "cost_5pct", "cost_15pct", "cost_50pct", "cost_85pct",
                    "cost_95pct", "weight_avg", "winner_rate", "conc_90", "conc_70", *CYQ_PEAK_COLUMNS]
CYQ_PERF_DTYPES = {c: "float32" for c in CYQ_PERF_COLUMNS}


@nb.njit(cache=True, nogil=True)
def _perf_kernel(starts, logp, chip, logclose, step, qs):
    """每组 (= 一只票, 行按价格升序) 的汇总; 槽 i 覆盖对数价 [logp_i - step/2, logp_i + step/2]."""
    n = starts.shape[0] - 1
    nq = qs.shape[0]
    out = np.full((n, 4 + nq), np.nan)        # his_low, his_high, weight_avg, winner_rate, 分位...
    h = 0.5 * step
    for g in range(n):
        s, e = starts[g], starts[g + 1]
        tot = 0.0
        for i in range(s, e):
            tot += chip[i]
        if not tot > 0:
            continue
        out[g, 0] = np.exp(logp[s] - h)
        out[g, 1] = np.exp(logp[e - 1] + h)
        avg = 0.0
        win = 0.0
        lc = logclose[g]
        for i in range(s, e):
            a = logp[i] - h
            avg += chip[i] * (np.exp(a + step) - np.exp(a)) / step
            frac = (lc - a) / step                   # NaN 收盘价: 下面两个比较都不成立, win 变 NaN
            if frac >= 1.0:
                win += chip[i]
            elif frac > 0.0:
                win += chip[i] * frac
            elif not frac <= 0.0:
                win = np.nan
        out[g, 2] = avg / tot
        out[g, 3] = win / tot
        i, cum = s, 0.0
        for k in range(nq):
            target = qs[k] * tot
            while i < e - 1 and cum + chip[i] < target:
                cum += chip[i]
                i += 1
            frac = (target - cum) / chip[i] if chip[i] > 0 else 0.0
            frac = min(max(frac, 0.0), 1.0)
            out[g, 4 + k] = np.exp(logp[i] - h + frac * step)
    return out


@dataclass(frozen=True)
class ChipDay:
    """一天的 cyq 分片, 按 (asset, price) 排好序; 票 g 的价位在 [starts[g], starts[g+1]).

    logp 是槽中心的对数**当日不复权价**, 槽宽 = cyq 的 log_step。
    """
    assets: np.ndarray          # (n,) object
    starts: np.ndarray          # (n+1,) int64
    logp: np.ndarray            # float64
    chip: np.ndarray            # float64, 每票合计 1

    def __len__(self) -> int:
        return len(self.assets)

    def log_values(self, s: Optional[pd.Series]) -> np.ndarray:
        """按 self.assets 对齐取 ln(s), 缺失或 <= 0 为 NaN."""
        v = s.reindex(self.assets).to_numpy(np.float64) if s is not None else np.full(len(self), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(np.where(v > 0, v, np.nan))


def read_chip_day(path: str, asset_col: str = DEFAULT_ASSET_COL) -> ChipDay:
    tb = pq.read_table(path, columns=[asset_col, "price", "chip"], read_dictionary=[asset_col])
    codes, uniq = _dict_column(tb, asset_col)
    brk = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.r_[0, brk, len(codes)].astype(np.int64)
    assets = uniq[codes[starts[:-1]]] if len(codes) else np.array([], dtype=object)
    return ChipDay(assets, starts,
                   np.log(tb.column("price").to_numpy().astype(np.float64)),
                   tb.column("chip").to_numpy().astype(np.float64))


def chip_summary(day: ChipDay, close: Optional[pd.Series], step: float = CYQ_LOG_STEP,
                 quantiles: Sequence[float] = CYQ_QUANTILES) -> np.ndarray:
    """_perf_kernel 的包装: 每票一行 [his_low, his_high, weight_avg, winner_rate, *成本分位]."""
    return _perf_kernel(day.starts, day.logp, day.chip, day.log_values(close), float(step),
                        np.asarray(quantiles, np.float64))


# =============================================================================
#  筹码峰 → 压力位 / 支撑位 (做法见模块头)
# =============================================================================
@nb.njit(cache=True, nogil=True)
def _find_peaks(sm, prom_ratio):
    """平滑密度 sm 上合并后的峰. 返回 (峰索引, 盆地左界, 盆地右界), 盆地 [lb, rb] 闭区间."""
    n = sm.shape[0]
    pk = np.empty(n, np.int64)
    vl = np.empty(n + 1, np.int64)      # vl[j] 峰 j 左侧谷, vl[j+1] 右侧谷; -1 / n 表示边界
    npk = 0
    for i in range(n):                  # 局部极大 (平台取左端)
        left = sm[i - 1] if i > 0 else -1.0
        right = sm[i + 1] if i < n - 1 else -1.0
        if sm[i] > left and sm[i] >= right and sm[i] > 0:
            pk[npk] = i
            npk += 1
    if npk == 0:
        return pk[:0], vl[:0], vl[:0]
    vl[0] = -1
    vl[npk] = n
    for j in range(npk - 1):
        a, b = pk[j], pk[j + 1]
        m = a
        for i in range(a, b + 1):
            if sm[i] < sm[m]:
                m = i
        vl[j + 1] = m
    pk = pk[:npk].copy()
    vl = vl[:npk + 1].copy()
    while npk > 1:
        worst, wr = -1, prom_ratio
        for j in range(npk):
            h = sm[pk[j]]
            lv = sm[vl[j]] if vl[j] >= 0 else 0.0
            rv = sm[vl[j + 1]] if vl[j + 1] < n else 0.0
            r = (h - max(lv, rv)) / h
            if r < wr:
                wr, worst = r, j
        if worst < 0:
            break
        j = worst
        lv = sm[vl[j]] if vl[j] >= 0 else -1.0
        rv = sm[vl[j + 1]] if vl[j + 1] < n else -1.0
        drop_v = j if (lv >= rv and vl[j] >= 0) or vl[j + 1] >= n else j + 1   # 边界谷不能删
        pk = np.concatenate((pk[:j], pk[j + 1:]))
        vl = np.concatenate((vl[:drop_v], vl[drop_v + 1:]))
        npk -= 1
    lb = np.empty(npk, np.int64)
    rb = np.empty(npk, np.int64)
    for j in range(npk):
        lb[j] = vl[j] + 1 if vl[j] >= 0 else 0
        rb[j] = vl[j + 1] if vl[j + 1] < n else n - 1
    return pk, lb, rb


@nb.njit(cache=True, nogil=True)
def _peak_kernel(starts, logp, chip, logclose, step, sigma, prom_ratio, min_mass, win):
    """每组一行, 列序同 CYQ_PEAK_COLUMNS (价位此处为对数价, 包装函数再取 exp)."""
    ng = starts.shape[0] - 1
    out = np.full((ng, 11), np.nan)
    rad = int(np.ceil(3 * sigma))
    ker = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    ker /= ker.sum()
    wbin = int(round(win / step))
    for g in range(ng):
        s, e = starts[g], starts[g + 1]
        if e - s < 1:
            continue
        x0 = logp[s]
        n = int(round((logp[e - 1] - x0) / step)) + 1 + 2 * rad
        dens = np.zeros(n)
        for i in range(s, e):
            dens[int(round((logp[i] - x0) / step)) + rad] += chip[i]
        tot = dens.sum()
        if not tot > 0:
            continue
        sm = np.zeros(n)
        for i in range(n):
            if dens[i] == 0.0:
                continue
            for k in range(-rad, rad + 1):
                t = i + k
                if 0 <= t < n:
                    sm[t] += dens[i] * ker[k + rad]
        pk, lb, rb = _find_peaks(sm, prom_ratio)
        base = x0 - rad * step                         # 稠密槽 i 的中心 = base + i·step
        lc = logclose[g]
        has_c = lc == lc
        cpos = (lc - base) / step
        npk = 0
        r1, rmx, s1, smx = -1, -1, -1, -1
        rmx_m, smx_m = -1.0, -1.0
        masses = np.zeros(pk.shape[0])
        for j in range(pk.shape[0]):
            m = 0.0
            for i in range(lb[j], rb[j] + 1):
                m += dens[i]
            masses[j] = m / tot
            if masses[j] < min_mass:
                continue
            npk += 1
            if not has_c:
                continue
            if pk[j] > cpos:
                if r1 < 0:
                    r1 = j
                if masses[j] > rmx_m:
                    rmx_m, rmx = masses[j], j
            else:
                s1 = j                                   # 升序, 最后一个即最近
                if masses[j] > smx_m:
                    smx_m, smx = masses[j], j
        out[g, 0] = npk
        cols = np.array([1, 4, 7, 9])
        sel = np.array([r1, s1, rmx, smx])
        for q in range(4):
            j = sel[q]
            if j < 0:
                continue
            c = cols[q]
            out[g, c] = base + pk[j] * step
            out[g, c + 1] = masses[j]
            if q < 2:
                w = 0.0
                for i in range(max(pk[j] - wbin, 0), min(pk[j] + wbin, n - 1) + 1):
                    w += dens[i]
                out[g, c + 2] = w / tot
    return out


def chip_peaks(day: ChipDay, close: Optional[pd.Series], step: float, sigma: float = PEAK_SIGMA,
               prom_ratio: float = PEAK_PROM_RATIO, min_mass: float = PEAK_MIN_MASS,
               win: float = PEAK_WIN) -> pd.DataFrame:
    """一天的 ChipDay → DataFrame[CYQ_PEAK_COLUMNS], index = day.assets."""
    r = _peak_kernel(day.starts, day.logp, day.chip, day.log_values(close), float(step), float(sigma),
                     float(prom_ratio), float(min_mass), float(win))
    for c in (1, 4, 7, 9):
        r[:, c] = np.exp(r[:, c])
    return pd.DataFrame(r, index=pd.Index(day.assets), columns=CYQ_PEAK_COLUMNS)


# =============================================================================
#  逐日汇总 / 落盘 / 读取
# =============================================================================
def cyq_perf_day(
    cyq_path: str,
    close: Optional[pd.Series],
    step: float = CYQ_LOG_STEP,
    asset_col: str = DEFAULT_ASSET_COL,
) -> pd.DataFrame:
    """读一天的 cyq 分片 (按 asset, price 排好序), 算 [asset, <CYQ_PERF_COLUMNS>]."""
    day = read_chip_day(cyq_path, asset_col)
    if len(day) == 0:
        return pd.DataFrame(columns=[asset_col] + CYQ_PERF_COLUMNS)
    r = chip_summary(day, close, step)
    q = {f"cost_{int(round(x * 100))}pct": r[:, 4 + k] for k, x in enumerate(CYQ_QUANTILES)}
    out = pd.DataFrame({asset_col: day.assets, "his_low": r[:, 0], "his_high": r[:, 1], **q,
                        "weight_avg": r[:, 2], "winner_rate": r[:, 3]})
    out["conc_90"] = (out.cost_95pct - out.cost_5pct) / (out.cost_95pct + out.cost_5pct)
    out["conc_70"] = (out.cost_85pct - out.cost_15pct) / (out.cost_85pct + out.cost_15pct)
    pk = chip_peaks(day, close, step)
    for c in CYQ_PEAK_COLUMNS:
        out[c] = pk[c].to_numpy()
    return out[[asset_col] + CYQ_PERF_COLUMNS]


def cyq_perf_store(data_dir: str = CYQ_PERF_DIR) -> PanelStore:
    return PanelStore(data_dir, columns=CYQ_PERF_COLUMNS, dtypes=CYQ_PERF_DTYPES, name="cyq_perf")


def load_cyq_perf(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    assets: Optional[Sequence[str]] = None,
    columns: Optional[Sequence[str]] = None,
    data_dir: str = CYQ_PERF_DIR,
) -> pd.DataFrame:
    """读筹码汇总面板 [asset, date, <columns>], 一票一天一行 (含压力 / 支撑峰列, 见 CYQ_PERF_COLUMNS)."""
    return cyq_perf_store(data_dir).read(start_date, end_date, assets=assets, columns=columns)


class CyqPerfUpdater:
    """dataset/base/cyq → dataset/base/cyq_perf, 按日增量: cyq 有、cyq_perf 没有的日子才算.

    cyq 某段重算过 (--rebuild) 时, 这里要用同样的区间 rebuild, cli 的 --cyq 会一起传。
    CYQ_PERF_COLUMNS 加了列 (如 2026-11-07 的压力/支撑峰列) 时, 增量不会给旧日子补列, 要全量 rebuild。
    """

    def __init__(self, cyq_dir: str = CYQ_DIR, out_dir: str = CYQ_PERF_DIR, bar_dir: str = BAR_DIR,
                 workers: int = 4, asset_col: str = DEFAULT_ASSET_COL, date_col: str = DEFAULT_DATE_COL):
        self.cyq_dir = cyq_dir
        self.out_dir = out_dir
        self.bar_dir = bar_dir
        self.workers = max(1, int(workers))
        self.asset_col = asset_col
        self.date_col = date_col

    def _step(self) -> float:
        params = (CyqStore(self.cyq_dir).read_manifest() or {}).get("params") or {}
        return float(params.get("log_step", CYQ_LOG_STEP))

    def _one(self, day: str, step: float) -> pd.DataFrame:
        bar_path = os.path.join(self.bar_dir, f"{day}{SHARD_SUFFIX}")
        close = None
        if os.path.exists(bar_path):
            b = pd.read_parquet(bar_path, columns=[self.asset_col, "close"])
            close = b.drop_duplicates(self.asset_col, keep="last").set_index(self.asset_col)["close"]
        out = cyq_perf_day(os.path.join(self.cyq_dir, f"{day}{SHARD_SUFFIX}"), close, step, self.asset_col)
        out.insert(1, self.date_col, pd.Timestamp(day).as_unit("ns"))
        return out

    def update(self, start_date: Optional[str] = None, end_date: Optional[str] = None,
               rebuild: bool = False) -> int:
        store = cyq_perf_store(self.out_dir)
        if rebuild:
            if start_date or end_date:
                store.drop_range(start_date, end_date)
            else:
                store.drop()
        done = set(store.list_shard_keys())
        todo = [d for d in CyqStore(self.cyq_dir).list_shard_keys(start_date, end_date) if d not in done]
        if not todo:
            print("⏭️  cyq_perf: 无新增日期, 已跳过")
            return 0
        step = self._step()
        total = 0
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            for df in tqdm(ex.map(lambda d: self._one(d, step), todo), total=len(todo), desc="building cyq_perf"):
                total += store.upsert(df, update_manifest=False)
        if total > 0:
            store.flush_manifest()
        print(f"✅ cyq_perf: 入库 {total:,} 行 ({len(todo)} 个交易日)")
        return total
