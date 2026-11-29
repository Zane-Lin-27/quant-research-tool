"""
处置调整筹码分布 (base 层): cyq 的变体, 卖出按浮盈加权 —— 散户先卖小幅盈利、扛着深套
=========================================================================================

cyq (quantlib.data.base.cyq) 假设每天换掉的筹码在各价位**同比例**卖出:

    C_t(p) = (1 − a) · C_{t−1}(p) + a · D_t(p),               a = A · tr_t

这里把"谁被卖掉"改成按浮盈加权, 总卖出量仍是 a (换手不变):

    C_t(p) = C_{t−1}(p) − a · s(g_p) · C_{t−1}(p) / Σ_q s(g_q) · C_{t−1}(q)  +  a · D_t(p)

    g_p    价位 p 的筹码在参照价下的对数浮盈 ln(ref_t / p), ref_t = 当日昨收 pre_close_t (复权到同一网格)
    s(g)   相对卖出倾向 = exp(λ · f(g)), f 是 research/disposition P0 估出的浮盈分段换手效应
           (老筹码 K=20, 全A, y = tr / 20 日均换手; DISP_CURVE), 段中心之间线性插值, 段外取端点;
           λ = DISP_LAMBDA = 10 (研究里在 0/1/3/6/10/20 中按收益挑的; 2015–20 选出、2021–26 仍最好)
    单价位卖出比例 a·s/R 截到 ≤ 1, 截过之后整体再归一 (每票合计 1); 当天缺 pre_close 的票退回同比例卖出。
    每票首个成交日 (状态为空) 的沉积归一后就是全部筹码 (权重 1, 不是 a); 输出要求上市满 CYQ_WINDOW 天, 影响可忽略。

研究结论 (research/disposition/README.md, 2026-11-15): 收盘 ±5% 筹码密度的控制后残差, 全A 5D IC 0.0133 (cyq)
→ 0.0204 (本模型), 逐日差 t 7, 12/12 年; 改善在多头端。宽度 / 获利比例 / CGO 没有改善。

与 cyq 的差别:
    * **没有 350 日窗口**: 处置调整后各批沉积的存活率依赖价格路径, 不能像 cyq 那样精确扣掉滑出窗口的那天,
      所以从第一天 1min 数据 (2012-01-04) 起连续递推。输出资格仍沿用 cyq 的规则 (往前数 CYQ_WINDOW 个交易日的起点
      不早于第一天 1min、也不早于上市日), 覆盖的票日与 cyq 一致。
    * **增量要带状态**: 最近一次递推完的分布 (float64, 未截断) 存在 <out_dir>/_state.npz, 增量从这里接着跑;
      状态缺失、复权链对不上 (raw bar 历史被改过), 或者状态日之前有新补进来的可算日子时, 自动从 2012 重算
      (约 10 分钟, 已有分片不重写)。所以补了 1min / ratio 历史缺口后, 要 --rebuild 一段 (或全量) 才会生效。
网格 / 1min [low, high] 摊量 / 复权链 / 换手衰减 A / min_chip 截断都与 cyq 相同 (直接复用它的函数)。

落盘: dataset/base/cyq_disp/<yyyymmdd>.parquet.gzip, 长表 [asset, date, price, chip], 格式同 cyq
(price 是当日不复权价的槽中心, chip 是占比, 各票当日合计 1), 所以 cyq 的读法 / ChipDay / 筹码因子函数都能直接用。
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence

import numba as nb
import numpy as np
import pandas as pd
from tqdm import tqdm

from quantlib.data.base.cyq import (
    _TR_MAX,
    CYQ_DECAY,
    CYQ_LOG_STEP,
    CYQ_MIN_CHIP,
    CYQ_TURNOVER_COL,
    CYQ_WINDOW,
    CyqStore,
    _list_dates,
    _stack_hists,
    build_day_hist,
    price_chain,
)
from quantlib.data.paths import BAR_DIR, CYQ_DISP_DIR, INTRADAY_1MIN_DIR, RATIO_DIR, day_bounds
from quantlib.data.store.readers import list_day_keys
from quantlib.data.store.sharded import DEFAULT_ASSET_COL, SHARD_SUFFIX

__all__ = ["DISP_LAMBDA", "DISP_CURVE", "disp_table", "CyqDispStore", "CyqDispUpdater", "load_cyq_disp"]

DISP_LAMBDA = 10.0
# P0 浮盈分段换手效应 f(g): (段中心对数浮盈, 相对 (−5%, 0] 段的系数); 两端开区间段的中心按 ±0.7 截取。
# 来源 research/disposition/output/p0_curve.csv (K=20, uni=ALL, y=abn), 2026-11-14 估计, 写死不随样本变。
DISP_CURVE = (
    (-0.600, -0.0442251932441011),
    (-0.400, -0.101203221844983),
    (-0.250, -0.1294314856952785),
    (-0.150, -0.1325269043310506),
    (-0.075, -0.1906615290372372),
    (-0.025, 0.0),
    (0.025, 0.2378484056982987),
    (0.075, 0.1671503869361603),
    (0.150, 0.069092805986162),
    (0.250, -0.0585893180568189),
    (0.400, -0.2022262412897246),
    (0.600, -0.2829145430647589),
)
DISP_TAB_M = 800                    # s 查表覆盖浮盈 ±800 槽 (±4 对数), 槽外取端点
DISP_CHUNK_DAYS = 10                # 每段日数: 输出缓冲 ≈ 段日数 × Σ 各票状态长度 × 12B
DISP_STATE_FILE = "_state.npz"


def disp_table(lam: float = DISP_LAMBDA, step: float = CYQ_LOG_STEP, m: int = DISP_TAB_M) -> np.ndarray:
    """s(g) 查表: tab[k + m] = exp(λ · f(k · step)), k ∈ [−m, m]."""
    g = np.arange(-m, m + 1) * step
    c = np.array(DISP_CURVE)
    return np.exp(lam * np.interp(g, c[:, 0], c[:, 1]))


# =============================================================================
#  逐票递推
# =============================================================================
@nb.njit(cache=True, parallel=True)
def _disp_kernel(has, lo, cnt, off, tr, w, ref, tab, st_flat, st_off, st_lmin, st_len,
                 out_of_day, n_out, out_off, min_chip, out_chip, out_bin):
    """逐票跑处置调整递推 (状态 st_flat 原地更新), 输出日把截断归一后的分布写进 out_chip / out_bin.

    ref[d, j] = ln(昨收 × 复权因子) / step (槽坐标), NaN 退回同比例卖出; 浮盈槽数取 floor(ref − 槽下沿)。
    """
    n_days, n = has.shape
    M = (tab.shape[0] - 1) // 2
    for j in nb.prange(n):
        L = st_len[j]
        if L == 0:
            continue
        lmin = st_lmin[j]
        o0 = st_off[j]
        st = st_flat[o0:o0 + L]
        sv = np.empty(L)
        for d in range(n_days):
            if has[d, j]:
                a = tr[d, j]
                r = ref[d, j]
                tot = 0.0
                for i in range(L):
                    tot += st[i]
                if tot > 0:
                    if not r == r:
                        for i in range(L):
                            st[i] *= 1.0 - a / tot
                    else:
                        R = 0.0
                        for i in range(L):
                            if st[i] > 0:
                                m = int(np.floor(r - (lmin + i)))
                                if m > M:
                                    m = M
                                elif m < -M:
                                    m = -M
                                sv[i] = tab[m + M]
                                R += sv[i] * st[i]
                            else:
                                sv[i] = 0.0
                        if R > 0:
                            for i in range(L):
                                if st[i] > 0:
                                    f = a * sv[i] / R
                                    st[i] *= (1.0 - f) if f < 1.0 else 0.0
                base = lo[d, j] - lmin
                p = off[d, j]
                for b in range(cnt[d, j]):
                    st[base + b] += a * w[p + b]
                tot = 0.0
                for i in range(L):
                    tot += st[i]
                if tot > 0 and abs(tot - 1.0) > 1e-12:
                    for i in range(L):
                        st[i] /= tot
            o = out_of_day[d]
            if o < 0 or n_out[o, j] == 0:
                continue
            q = out_off[o, j]
            tot = 0.0
            for i in range(L):
                tot += st[i]
            thr = max(min_chip, 1e-12) * tot
            kept = 0.0
            for i in range(L):
                if st[i] >= thr:
                    kept += st[i]
            for i in range(L):
                v = st[i]
                out_chip[q + i] = v / kept if (kept > 0 and v >= thr) else 0.0
                out_bin[q + i] = lmin + i


class _State:
    """各票最近一次递推完的分布 (槽 lmin .. lmin+len−1, float64, 合计 1) + 状态日 + 当日复权因子."""

    def __init__(self, day: Optional[str] = None, chips: Optional[Dict[str, tuple]] = None):
        self.day = day
        self.chips: Dict[str, tuple] = chips or {}          # asset -> (lmin, ndarray, adj)

    def save(self, path: str, params: dict) -> None:
        assets = np.array(sorted(self.chips), dtype=str)
        lmin = np.array([self.chips[a][0] for a in assets], np.int64)
        lens = np.array([len(self.chips[a][1]) for a in assets], np.int64)
        adj = np.array([self.chips[a][2] for a in assets], np.float64)
        flat = np.concatenate([self.chips[a][1] for a in assets]) if len(assets) else np.zeros(0)
        tmp = path + ".tmp.npz"
        np.savez(tmp, day=np.array(self.day), assets=assets, lmin=lmin, lens=lens, adj=adj, flat=flat,
                 params=np.array(json.dumps(params, sort_keys=True)))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, params: dict) -> Optional["_State"]:
        if not os.path.exists(path):
            return None
        z = np.load(path, allow_pickle=False)
        if str(z["params"]) != json.dumps(params, sort_keys=True):
            return None
        off = np.r_[0, np.cumsum(z["lens"])]
        flat = z["flat"]
        chips = {a: (int(l), flat[off[i]:off[i + 1]].copy(), float(f))
                 for i, (a, l, f) in enumerate(zip(z["assets"], z["lmin"], z["adj"]))}
        return cls(str(z["day"]), chips)


def run_disp(hists, refs, state: _State, tab: np.ndarray, out_rows: Sequence[int], elig: np.ndarray = None,
             days: Optional[Sequence[str]] = None, step: float = CYQ_LOG_STEP, min_chip: float = CYQ_MIN_CHIP,
             decay: float = CYQ_DECAY) -> Dict[int, pd.DataFrame]:
    """在一段连续交易日上推进状态 (原地更新 state), 返回输出日的分布 {日序号: DataFrame[asset, price, chip]}.

    hists: DayHist 或 None (缺的天); refs: 每天 Series(index=asset, 昨收 pre_close, 不复权) 或 None;
    elig: (len(out_rows), 票) 布尔, 按 _stack_hists 的票序 (升序并集); 不给 = 全部可输出。
    """
    universe, has, lo, cnt, off, tr, adj, w = _stack_hists(hists)
    tr = np.minimum(tr * decay, _TR_MAX)
    n, n_days = len(universe), len(hists)
    uidx = pd.Index(universe)
    ref = np.full((n_days, n), np.nan)
    for d, s in enumerate(refs):
        if s is not None and n:
            with np.errstate(divide="ignore", invalid="ignore"):
                ref[d] = np.log(s.reindex(uidx).to_numpy(np.float64) * adj[d]) / step
    ref[~np.isfinite(ref)] = np.nan

    # 每票状态区间 = 旧区间 ∪ 本段沉积区间
    big, small = np.iinfo(np.int64).max, np.iinfo(np.int64).min
    lo_seg = np.where(has, lo, big).min(axis=0) if n_days else np.full(n, big)
    hi_seg = np.where(has, lo + cnt - 1, small).max(axis=0) if n_days else np.full(n, small)
    lmin_a = np.zeros(n, np.int64)
    len_a = np.zeros(n, np.int64)
    for j, a in enumerate(universe):
        old = state.chips.get(a)
        l0, h0 = lo_seg[j], hi_seg[j]
        if old is not None:
            l0, h0 = min(l0, old[0]), max(h0, old[0] + len(old[1]) - 1)
        if h0 >= l0:
            lmin_a[j], len_a[j] = l0, h0 - l0 + 1
    st_off = np.zeros(n, np.int64)
    st_off[1:] = np.cumsum(len_a)[:-1]
    st_flat = np.zeros(int(len_a.sum()))
    for j, a in enumerate(universe):
        old = state.chips.get(a)
        if old is not None and len_a[j] > 0:
            s = st_off[j] + old[0] - lmin_a[j]
            st_flat[s:s + len(old[1])] = old[1]

    out_rows = np.asarray(out_rows, np.int64)
    n_o = len(out_rows)
    if elig is None:
        elig = np.ones((n_o, n), np.bool_)
    n_out = np.where(elig & has[out_rows] if n_o else np.zeros((0, n), bool), len_a[None, :], 0).astype(np.int64)
    out_off = np.zeros(n_out.size + 1, np.int64)
    np.cumsum(n_out.ravel(), out=out_off[1:])
    out_chip = np.zeros(out_off[-1], np.float32)
    out_bin = np.zeros(out_off[-1], np.int64)
    out_of_day = np.full(n_days, -1, np.int64)
    out_of_day[out_rows] = np.arange(n_o)
    _disp_kernel(has, lo, cnt, off, tr, w, ref, tab, st_flat, st_off, lmin_a, len_a, out_of_day,
                 n_out, out_off[:-1].reshape(n_out.shape), float(min_chip), out_chip, out_bin)

    last_adj = pd.DataFrame(adj).ffill().iloc[-1].to_numpy() if n_days else np.full(n, np.nan)
    for j, a in enumerate(universe):
        if len_a[j] > 0:
            old = state.chips.get(a)
            f = last_adj[j] if np.isfinite(last_adj[j]) else (old[2] if old is not None else np.nan)
            state.chips[a] = (int(lmin_a[j]), st_flat[st_off[j]:st_off[j] + len_a[j]].copy(), float(f))
    if days is not None and n_days:
        state.day = days[-1]

    result = {}
    for o, d in enumerate(out_rows):
        s, e = out_off[o * n], out_off[(o + 1) * n]
        if e == s:
            continue
        chip, bins = out_chip[s:e], out_bin[s:e]
        stock = np.repeat(np.arange(n), n_out[o])
        keep = chip > 0
        chip, bins, stock = chip[keep], bins[keep], stock[keep]
        price = np.exp((bins + 0.5) * step) / adj[d, stock]
        result[int(d)] = pd.DataFrame({DEFAULT_ASSET_COL: universe[stock], "price": price.astype(np.float32),
                                       "chip": chip})
    return result


# =============================================================================
#  存储 + 增量入库
# =============================================================================
class CyqDispStore(CyqStore):
    """dataset/base/cyq_disp/<yyyymmdd>.parquet.gzip, 格式同 cyq; 目录下另有递推状态 _state.npz."""

    def __init__(self, data_dir: str = CYQ_DISP_DIR, params: Optional[dict] = None):
        super().__init__(data_dir, params=params)
        self.name = "cyq_disp"

    def _manifest_payload(self) -> dict:
        out = super()._manifest_payload()
        out["name"] = self.name
        out["description"] = ("处置调整筹码分布: cyq 的换手衰减模型, 但卖出按浮盈加权 s(g)=exp(λ·f_P0(g)) "
                              "(总换手不变), 2012 起连续递推、无 350 日窗口; price 为当日不复权价 (对数网格槽中心), "
                              "chip 为占比 (各票当日合计 1)")
        return out

    def drop(self) -> None:
        super().drop()
        p = os.path.join(self.data_dir, DISP_STATE_FILE)
        if os.path.exists(p):
            os.remove(p)


def load_cyq_disp(start_date: Optional[str] = None, end_date: Optional[str] = None,
                  assets: Optional[Sequence[str]] = None, data_dir: str = CYQ_DISP_DIR) -> pd.DataFrame:
    """读处置调整筹码长表 [asset, date, price, chip], 用法同 load_cyq."""
    return CyqDispStore(data_dir).read(start_date, end_date, assets=assets)


def _read_pre_close(day: str, bar_dir: str = BAR_DIR) -> Optional[pd.Series]:
    path = os.path.join(bar_dir, f"{day}{SHARD_SUFFIX}")
    if not os.path.exists(path):
        return None
    b = pd.read_parquet(path, columns=[DEFAULT_ASSET_COL, "pre_close"])
    return b.drop_duplicates(DEFAULT_ASSET_COL, keep="last").set_index(DEFAULT_ASSET_COL)["pre_close"]


class CyqDispUpdater:
    """按日增量构建 dataset/base/cyq_disp. 语义同 CyqUpdater (已有分片跳过, rebuild 先删再算), 另带递推状态."""

    def __init__(
        self,
        out_dir: str = CYQ_DISP_DIR,
        lam: float = DISP_LAMBDA,
        min_age: int = CYQ_WINDOW,
        step: float = CYQ_LOG_STEP,
        min_chip: float = CYQ_MIN_CHIP,
        turnover_col: str = CYQ_TURNOVER_COL,
        decay: float = CYQ_DECAY,
        chunk_days: int = DISP_CHUNK_DAYS,
        workers: int = 4,
        minute_dir: str = INTRADAY_1MIN_DIR,
        calendar_dir: str = BAR_DIR,
        ratio_dir: str = RATIO_DIR,
    ):
        self.out_dir = out_dir
        self.lam = float(lam)
        self.min_age = int(min_age)
        self.step = float(step)
        self.min_chip = float(min_chip)
        self.turnover_col = turnover_col
        self.decay = float(decay)
        self.chunk_days = max(1, int(chunk_days))
        self.workers = max(1, int(workers))
        self.minute_dir = minute_dir
        self.calendar_dir = calendar_dir
        self.ratio_dir = ratio_dir

    @property
    def params(self) -> dict:
        return {"lambda": self.lam, "curve": [list(x) for x in DISP_CURVE], "ref": "pre_close",
                "min_age": self.min_age, "log_step": self.step, "min_chip": self.min_chip,
                "turnover_col": self.turnover_col, "decay": self.decay, "adj": "bar close/pre_close chain"}

    @property
    def state_path(self) -> str:
        return os.path.join(self.out_dir, DISP_STATE_FILE)

    def store(self) -> CyqDispStore:
        return CyqDispStore(self.out_dir, params=self.params)

    def plan(self, start_date: Optional[str] = None, end_date: Optional[str] = None,
             done: Sequence[str] = ()) -> List[str]:
        """[start, end] 内可输出且还没落盘的交易日 (同 CyqUpdater.plan, 窗口换成 min_age)."""
        calendar = list_day_keys(self.calendar_dir, None, end_date)
        minute_days = set(list_day_keys(self.minute_dir, None, end_date))
        if not minute_days:
            return []
        first_min = min(minute_days)
        sd, _ = day_bounds(start_date)
        done = set(done)
        return [d for i, d in enumerate(calendar)
                if i >= self.min_age - 1 and calendar[i - self.min_age + 1] >= first_min
                and d >= sd and d in minute_days and d not in done]

    def _computable(self, day: str) -> bool:
        return all(os.path.exists(os.path.join(p, f"{day}{SHARD_SUFFIX}"))
                   for p in (self.minute_dir, self.ratio_dir, self.calendar_dir))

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
                raise RuntimeError(f"cyq_disp 已落盘参数 {old} 与当前 {self.params} 不一致, 请先重建: "
                                   "python -m cli update --cyq-disp --rebuild")

        todo = self.plan(start_date, end_date, done=store.list_shard_keys())
        calendar = list_day_keys(self.calendar_dir, None, end_date)
        first_min = min(list_day_keys(self.minute_dir, None, end_date), default=None)
        state = _State.load(self.state_path, self.params)
        if state is not None:
            behind = [d for d in todo if d <= state.day]
            if any(self._computable(d) for d in behind):
                print(f"   ↳ cyq_disp: 状态日 {state.day} 之前有 {len(behind)} 个未落盘的可算日子, 从头递推")
                state = None
            else:
                todo = [d for d in todo if d > state.day]
        if not todo:
            print("⏭️  cyq_disp: 无新增日期, 已跳过")
            return 0

        pos = {d: i for i, d in enumerate(calendar)}
        chain = price_chain(calendar[0], todo[-1], bar_dir=self.calendar_dir,
                            keep_from=state.day if state is not None else first_min)
        if state is not None and not self._chain_ok(state, chain.get(state.day)):
            print("   ↳ cyq_disp: 复权链与状态对不上 (raw bar 历史有改动), 从头递推")
            state = None
        if state is None:
            state = _State()
            begin = pos[first_min] if first_min in pos else next(i for i, d in enumerate(calendar) if d >= first_min)
        else:
            begin = pos[state.day] + 1
        span_all = calendar[begin:pos[todo[-1]] + 1]
        todo_set = set(todo)
        list_dates = _list_dates()
        tab = disp_table(self.lam, self.step)

        total, written = 0, 0
        bar = tqdm(total=len(span_all), desc="building cyq_disp")
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            pending = []
            for c0 in range(0, len(span_all), self.chunk_days):
                span = span_all[c0:c0 + self.chunk_days]
                loaded = list(ex.map(lambda d: (self._hist(d, chain.get(d)), _read_pre_close(d, self.calendar_dir)),
                                     span))
                hists = [h for h, _ in loaded]
                refs = [r for _, r in loaded]
                out_rows = [i for i, d in enumerate(span) if d in todo_set]
                elig = None
                if out_rows:
                    names = [h.assets for h in hists if h is not None]
                    universe = np.unique(np.concatenate(names)) if names else np.array([], dtype=object)
                    ok = list_dates.reindex(universe).fillna("99999999").to_numpy(str)
                    elig = np.stack([ok <= calendar[pos[span[r]] - self.min_age + 1] for r in out_rows]) \
                        if len(universe) else np.zeros((len(out_rows), 0), bool)
                res = run_disp(hists, refs, state, tab, out_rows, elig, days=span, step=self.step,
                               min_chip=self.min_chip, decay=self.decay)
                for f in pending:
                    total += f.result()
                pending = [ex.submit(store.write_day, span[r], df) for r, df in res.items()]
                written += len(res)
                bar.update(len(span))
            for f in pending:
                total += f.result()
        bar.close()
        state.day = span_all[-1]
        os.makedirs(self.out_dir, exist_ok=True)
        state.save(self.state_path, self.params)
        if total > 0:
            store.flush_manifest()
        skipped = len(todo) - written
        if skipped:
            print(f"   ↳ cyq_disp: {skipped} 天因缺 ratio 分片或无可输出的票被跳过")
        print(f"✅ cyq_disp: 入库 {total:,} 行 ({written} 个交易日), 状态日 {state.day}")
        return total

    @staticmethod
    def _chain_ok(state: _State, f_now: Optional[pd.Series]) -> bool:
        """状态里存的状态日复权因子与这次重推的一致 (链锚定在 bar 第一天, raw 历史不改就逐位一致)."""
        if f_now is None:
            return False
        old = pd.Series({a: v[2] for a, v in state.chips.items()})
        both = old.index.intersection(f_now.index)
        if len(both) == 0:
            return False
        r = np.log(f_now.reindex(both).to_numpy() / old.reindex(both).to_numpy())
        r = r[np.isfinite(r)]
        return len(r) > 0 and float(np.abs(r).max()) < 1e-9

    def _hist(self, day: str, adj: Optional[pd.Series]):
        if adj is None:
            return None
        return build_day_hist(day, adj=adj, step=self.step, turnover_col=self.turnover_col,
                              minute_dir=self.minute_dir, ratio_dir=self.ratio_dir)
