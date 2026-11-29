"""
筹码分布因子定义 (数据源 SOURCE_CYQ)
====================================

约定:
    * 计算函数签名 fn(chips, ctx): chips 是当天的 cyq 分片 (quantlib.data.base.cyq_perf.ChipDay,
      按 asset, price 排好序的数组, 每票合计 1), ctx 是 sources.CyqContext。
    * 价格一律是当日不复权价 (槽中心, 槽在对数价上宽 ctx.step)。要和收盘价比用 ctx.close();
      要用前一交易日的筹码 (cyq 递推里的 C_{t-1}) 用 ctx.prev_chips(), 价位已折到当日价。
    * 返回 index=asset 的 Series, 框架补上 date 后落 dataset/feature/<name>。

筹码分布本身的口径 (换手衰减 A=0.97、350 日窗口、1min [low, high] 摊量) 见 quantlib.data.base.cyq;
当天筹码就能算出的汇总量 (成本分位 / 获利比例 / 集中度 conc_90, conc_70) 在 dataset/base/cyq_perf,
不在这里重复; 这里放需要跨日 (前一交易日筹码) 等的因子。
文件末尾 cyq_disp_* 是同一批函数换成处置调整筹码 (SOURCE_CYQ_DISP, dataset/base/cyq_disp)。
"""
import numba as nb
import numpy as np
import pandas as pd

from quantlib.data.base.cyq_perf import CYQ_QUANTILES, chip_summary
from quantlib.data.feature.registry import SOURCE_CYQ, SOURCE_CYQ_DISP, FactorMeta, FactorRegistry


# ---------------------------------------------------------------------------
#  已实现亏损比率 CPLR (处置效应)
#      已实现亏损 = Σ_p max(P_p - Close_t, 0) · a_t · C_{t-1}(p)
#      账面亏损   = Σ_p max(P_p - Close_t, 0) · C_t(p)
#      cplr = 已实现 / (已实现 + 账面)
#  a_t = A · 换手率 (ctx.eff_turnover, 与 cyq 递推同一个有效换手, a_t · C_{t-1} 即当天换掉的旧筹码)。
#  前一交易日停牌 / 缺 cyq 分片, 或没有亏损筹码 (0/0) 记 NaN。
# ---------------------------------------------------------------------------
@nb.njit(cache=True, nogil=True)
def _loss_kernel(starts, logp, chip, logclose, step):
    """每组 Σ chip · E[max(P - close, 0)] / Σ chip, P 在槽 [logp - step/2, logp + step/2] 内对数均匀."""
    n = starts.shape[0] - 1
    out = np.full(n, np.nan)
    h = 0.5 * step
    for g in range(n):
        s, e = starts[g], starts[g + 1]
        lc = logclose[g]
        if e == s or not lc == lc:
            continue
        c = np.exp(lc)
        tot = 0.0
        loss = 0.0
        for i in range(s, e):
            a = logp[i] - h
            b = a + step
            tot += chip[i]
            if lc <= a:
                loss += chip[i] * ((np.exp(b) - np.exp(a)) / step - c)
            elif lc < b:
                loss += chip[i] * (np.exp(b) - c - c * (b - lc)) / step
        if tot > 0:
            out[g] = loss / tot
    return out


def chip_loss(chips, close: pd.Series, step: float) -> pd.Series:
    """每票按筹码加权的平均浮亏 E[max(P - close, 0)] (当日不复权价), index=asset."""
    return pd.Series(_loss_kernel(chips.starts, chips.logp, chips.chip, chips.log_values(close), float(step)),
                     index=chips.assets)


@FactorRegistry.register(FactorMeta(
    name="cplr", version="1.0", source=SOURCE_CYQ,
    dependencies=["cyq", "close", "pre_close", "turnover_rate"], lookback=1,
    description="已实现亏损比率 (处置效应): 当日换手兑现的亏损 / (兑现亏损 + 收盘账面亏损), 基于 cyq 筹码",
    tags=["cyq"],
))
def _f_cplr(chips, ctx):
    close, prev, a = ctx.close(), ctx.prev_chips(), ctx.eff_turnover()
    if close is None or prev is None or a is None:
        return pd.Series(dtype="float64")
    book = chip_loss(chips, close, ctx.step)
    realized = chip_loss(prev, close, ctx.step).reindex(book.index) * a.reindex(book.index)
    return realized / (realized + book)


# ---------------------------------------------------------------------------
#  筹码宽度 cyq_width_70 = (85% 成本分位 - 15% 成本分位) / 50% 成本分位
#  成本分位与 dataset/base/cyq_perf 的 cost_*pct 同一个 kernel (chip_summary), 不复权价, 比值无量纲。
#  research/longside 多头端挖掘 (2026-11-05): CSI_1000 内中性化后高值端 5D 年化超额 7.9% (t 4.5),
#  与换手 / 特质波动 / kpath_illiq / cplr 秩相关都在 ±0.2 内, 控制后仍 t 4.1; IC 只有 0.007 (alpha 在最高一档)。
# ---------------------------------------------------------------------------
_Q_IDX = {q: 4 + k for k, q in enumerate(CYQ_QUANTILES)}      # chip_summary 列: [low, high, avg, winner, *分位]


@FactorRegistry.register(FactorMeta(
    name="cyq_width_70", version="1.0", source=SOURCE_CYQ,
    dependencies=["cyq"], lookback=0,
    description="筹码宽度: (85% 成本分位 - 15% 成本分位) / 成本中位数, 基于 cyq 筹码 (与 cyq_perf cost_*pct 同口径)",
    tags=["cyq"],
))
def _f_cyq_width_70(chips, ctx):
    if len(chips) == 0:
        return pd.Series(dtype="float64")
    r = chip_summary(chips, None, ctx.step)
    q15, q50, q85 = r[:, _Q_IDX[0.15]], r[:, _Q_IDX[0.50]], r[:, _Q_IDX[0.85]]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (q85 - q15) / q50
    return pd.Series(np.where(np.isfinite(w), w, np.nan), index=chips.assets)


# ---------------------------------------------------------------------------
#  价位筹码密度 cyq_dens_05 = 收盘价 ±5% (对数) 内的筹码占比
#      Σ_p C_t(p) · |[logp - step/2, logp + step/2] ∩ [ln c - 0.05, ln c + 0.05]| / step
#  槽内对数均匀 (同 cyq_perf winner_rate 的切分), 不复权价, 收盘价缺失记 NaN。
#  research/chip_sr (2026-11-07): 原始 IC ≈ 0 (与 cyq_width_70 秩相关 −0.51, 两者方向抵消); 对 lnmv + 申万一级
#  + ret_20 + ret_5 + ln turn_20 + ln cyq_width_70 + cplr + winner_rate 中性化后全A 5D IC +0.0125 (t 9.4),
#  CSI_1000 +0.0098 (t 6.1), alpha 在低值端 (D1 年化 −13%), 多头端不显著; 再控 13 因子合成分仍 +0.0113。
#  用法: 控制后残差作剔除项 (剔除式组合后 20% 不买: 全A 超额 2.69% → 3.17%/年)。
# ---------------------------------------------------------------------------
@nb.njit(cache=True, nogil=True)
def _band_kernel(starts, logp, chip, logclose, step, lo, hi):
    """每组 [ln c + lo, ln c + hi] 内的筹码占比 (槽内对数均匀切分)."""
    n = starts.shape[0] - 1
    out = np.full(n, np.nan)
    h = 0.5 * step
    for g in range(n):
        s, e = starts[g], starts[g + 1]
        lc = logclose[g]
        if e == s or not lc == lc:
            continue
        a_lo, a_hi = lc + lo, lc + hi
        tot = 0.0
        inb = 0.0
        for i in range(s, e):
            a = logp[i] - h
            b = a + step
            tot += chip[i]
            ov = min(b, a_hi) - max(a, a_lo)
            if ov > 0:
                inb += chip[i] * ov / step
        if tot > 0:
            out[g] = inb / tot
    return out


def chip_band(chips, close: pd.Series, step: float, lo: float, hi: float) -> pd.Series:
    """每票收盘价 [c·e^lo, c·e^hi] 内的筹码占比 (当日不复权价), index=asset."""
    return pd.Series(_band_kernel(chips.starts, chips.logp, chips.chip, chips.log_values(close), float(step),
                                  float(lo), float(hi)), index=chips.assets)


@FactorRegistry.register(FactorMeta(
    name="cyq_dens_05", version="1.0", source=SOURCE_CYQ,
    dependencies=["cyq", "close"], lookback=0,
    description="价位筹码密度: 收盘价 ±5% (对数) 内的筹码占比, 基于 cyq 筹码; 原值 IC≈0, 需控 cyq_width_70/winner_rate/换手/反转后用 (低值端跑输)",
    tags=["cyq"],
))
def _f_cyq_dens_05(chips, ctx):
    close = ctx.close()
    if close is None or len(chips) == 0:
        return pd.Series(dtype="float64")
    return chip_band(chips, close, ctx.step, -0.05, 0.05)


# ---------------------------------------------------------------------------
#  处置调整筹码 (数据源 SOURCE_CYQ_DISP = dataset/base/cyq_disp, 见 quantlib.data.base.cyq_disp)
#  卖出按浮盈加权 (λ=10): 小幅盈利的筹码先卖、深套的留着。计算函数与上面 cyq 版完全相同, 只换筹码。
#  research/disposition (2026-11-15): dens05 控制后残差全A 5D IC 0.0133 (cyq) → 0.0204, 逐日差 t 7, 12/12 年,
#  改善在多头端 (D10 年化 +1.3% → +5.0%); 宽度 / 获利比例本身没有改善, 入库是给 dens 作同口径控制变量用的。
# ---------------------------------------------------------------------------
@FactorRegistry.register(FactorMeta(
    name="cyq_disp_dens_05", version="1.0", source=SOURCE_CYQ_DISP,
    dependencies=["cyq_disp", "close"], lookback=0,
    description="处置调整筹码的价位密度: 收盘价 ±5% (对数) 内的筹码占比 (同 cyq_dens_05, 筹码换成 cyq_disp); "
                "需控 cyq_disp_width_70/cplr/反转后用, 控制后比 cyq 版强约 50%, 改善在多头端",
    tags=["cyq"],
))
def _f_cyq_disp_dens_05(chips, ctx):
    return _f_cyq_dens_05(chips, ctx)


@FactorRegistry.register(FactorMeta(
    name="cyq_disp_width_70", version="1.0", source=SOURCE_CYQ_DISP,
    dependencies=["cyq_disp"], lookback=0,
    description="处置调整筹码的宽度: (85% − 15% 成本分位) / 成本中位数 (同 cyq_width_70, 筹码换成 cyq_disp); 主要作 dens 的控制变量",
    tags=["cyq"],
))
def _f_cyq_disp_width_70(chips, ctx):
    return _f_cyq_width_70(chips, ctx)


@FactorRegistry.register(FactorMeta(
    name="cyq_disp_winner_rate", version="1.0", source=SOURCE_CYQ_DISP,
    dependencies=["cyq_disp", "close"], lookback=0,
    description="处置调整筹码的获利比例: 成本低于收盘价的筹码占比 (同 cyq_perf winner_rate 的 kernel); 主要作 dens 的控制变量",
    tags=["cyq"],
))
def _f_cyq_disp_winner_rate(chips, ctx):
    close = ctx.close()
    if close is None or len(chips) == 0:
        return pd.Series(dtype="float64")
    r = chip_summary(chips, close, ctx.step)
    return pd.Series(r[:, 3], index=chips.assets)
