"""
日内 (1min bar) 因子定义
========================

约定 (与日频因子的差异):
    * 计算函数签名为 fn(bars, ctx), bars 是"单个交易日"的 1min 数据,
      已按 (asset, time) 排序, 且由 Intraday1minSource 补好 vwap / ret 两列.
    * 只允许使用当日数据, 不做跨日 rolling —— 需要跨日的日内派生量,
      正确做法是先在这里落一个"日内日频量", 再用日频因子对它做 rolling.
      例外 1: 前几日的**日线**参考价位 (如反包因子的实体上沿) 从 ctx.prev_daily()
      取 (adj_bar 后复权, 不含当日), 1min 价用 ctx.adj_factor() 折成同一口径再比.
      例外 2: 要回看"过去 n 天同一分钟时刻"(压不成一个日频量再 rolling 的), 用分钟矩阵:
        ctx.minute_matrix(col)              当日 资产 × 241 分钟槽
        ctx.prev_minute_cube(n, col)        之前 n 个交易日 (不含当日) 叠成 (n, 资产, 241)
        ctx.minute_stats(n, col)            每只票每个分钟槽的 n 日 均值 / 标准差 / 有效天数,
                                            .zscore(ctx.minute_matrix(col)) 得当日 z 值
      都走进程级缓存, 同一天多个因子共用一份 (见 sources.py "分钟矩阵" 一节)。
    * 返回 index=asset 的 Series (或 [asset, value] 的 DataFrame),
      框架自动补上当天的 date, 按日频格式写进 dataset/feature/<name>/data.

可用列: asset, date, time, open, high, low, close, vol, amount, vwap, ret
       (time 形如 "09:30", 字符串比较即按时间先后)

⚠️ 采样频率是这些因子量纲的一部分: RV / Parkinson 这类"逐 bar 求和"的因子,
换成 1min 后数值比 15min 大一个量级 (bar 多了 ~15 倍)。因此 2026-09 从 15min
切到 1min 时, 全部日内因子都必须 --rebuild 重算, 不能在旧值上做增量。
"""
import numpy as np
import pandas as pd

from quantlib.data.feature.registry import SOURCE_1MIN, FactorMeta, FactorRegistry
from quantlib.data.feature.sources import MINUTE_SLOTS, session_minute


@FactorRegistry.register(FactorMeta(
    name="intraday_corr_close_vol", version="1.0", source=SOURCE_1MIN,
    dependencies=["close", "vol"], lookback=0,
    description="日内 close 与 vol 的 spearman 相关系数 (量价配合度)",
    tags=["intraday", "volume_price"],
))
def _f_intraday_corr_close_vol(bars, ctx):
    return ctx.corr_by_asset(bars, "close", "vol", method="spearman")


@FactorRegistry.register(FactorMeta(
    name="open_vol_pct", version="1.0", source=SOURCE_1MIN,
    dependencies=["vol"], lookback=0,
    description="开盘半小时 (<=10:00) 成交量占全天比重",
    tags=["intraday", "volume"],
))
def _f_open_vol_pct(bars, ctx):
    opening = bars.loc[bars[ctx.time_col] <= "10:00"]
    open_vol = opening.groupby(ctx.asset_col)["vol"].sum()
    day_vol = bars.groupby(ctx.asset_col)["vol"].sum()
    return open_vol / day_vol.replace(0, np.nan)


@FactorRegistry.register(FactorMeta(
    name="intraday_skew_close", version="1.0", source=SOURCE_1MIN,
    dependencies=["close"], lookback=0,
    description="日内 close 序列的偏度",
    tags=["intraday", "shape"],
))
def _f_intraday_skew_close(bars, ctx):
    return bars.groupby(ctx.asset_col)["close"].skew()


@FactorRegistry.register(FactorMeta(
    name="RV", version="3.0", source=SOURCE_1MIN,
    dependencies=["close", "bar.pre_close", "bar.open", "bar.close"], lookback=0,
    description="全天已实现方差 (含隔夜, 5 分钟子样本): 隔夜 ln(open/pre_close)^2 + 日内 开盘 → 5 分钟网格 → 日线收盘 "
                "的对数收益平方和 (5 个起点各一张网格取平均, 每张网格收益之和 = ln(close/open)); "
                "前收 / 开盘 / 收盘取原始日线 bar (前收为交易所除权价)。v2.0 (2026-11-10) 为 1 分钟采样, "
                "被买卖价反弹噪声抬高, 2026-11-11 改为 5 分钟",
    tags=["intraday", "vol"],
))
def _f_RV(bars, ctx):
    return full_day_rv(ctx, k=5)


@FactorRegistry.register(FactorMeta(
    name="kpath_illiq", version="1.0", source=SOURCE_1MIN,
    dependencies=["close", "high", "low", "open", "amount"], lookback=0,
    description="成交额对K线的冲击 sum(rel_kpath)/sum(amount)"
))
def _f_(bars, ctx):
    d = bars[bars["vol"] > 0]
    kpath = np.minimum(
        (d["high"] - d["open"]).abs() + (d["high"] - d["low"]).abs() + (d["close"] - d["low"]).abs(),
        (d["open"] - d["low"]).abs() + (d["high"] - d["low"]).abs() + (d["close"] - d["high"]).abs(),
    )
    rel = kpath / d["close"]
    return rel.groupby(d["asset"]).sum() * 1e10 / d.groupby("asset")["amount"].sum()


# ---------------------------------------------------------------------------
#  反包: 当日有多少比例的时间, 价格站在前 3 个交易日的实体上方
#  实体上沿 = max(open, close), 前 3 日按 3:2:1 (近日权重大) 加权平均, 都是后复权价;
#  1min 价 × 当日 adj_factor 折成后复权后比较。只用 09:30~15:00 (去掉 BJ 盘后固定价格段)。
#  前 3 日指该票自己最近 3 个有日线的交易日 (跳过停牌), 往前最多找 20 个交易日, 凑不满记 NaN。
# ---------------------------------------------------------------------------
FANBAO_WEIGHTS = (3.0, 2.0, 1.0)          # lag 1, 2, 3


def _fanbao_ref(ctx) -> pd.Series:
    """前 3 日实体上沿 max(adj_open, adj_close) 的加权平均, index=asset (后复权价)."""
    key = ("fanbao_ref", FANBAO_WEIGHTS)
    if key not in ctx.cache:
        n = len(FANBAO_WEIGHTS)
        hist = ctx.prev_daily(n, columns=["adj_open", "adj_close"])
        top = np.maximum(hist["adj_open"], hist["adj_close"])
        w = hist["lag"].map(dict(enumerate(FANBAO_WEIGHTS, start=1)))
        g = pd.DataFrame({"wx": top * w, "w": w.where(top.notna()), "asset": hist[ctx.asset_col]})
        s = g.groupby("asset").agg(wx=("wx", "sum"), w=("w", "sum"), n=("w", "count"))
        ctx.cache[key] = (s["wx"] / s["w"]).where(s["n"] == n)
    return ctx.cache[key]


def _fanbao_share(bars, ctx, price: str) -> pd.Series:
    d = bars.loc[bars[ctx.time_col] <= "15:00"]
    px = d[price]
    if price == "vwap":     # 无成交的 bar 没有 vwap, 沿用上一根 (按时间计站上比例)
        px = px.groupby(d[ctx.asset_col]).ffill()
    asset = d[ctx.asset_col]
    ref = asset.map(_fanbao_ref(ctx) / ctx.adj_factor())      # 参考价折回当日不复权价位, 等价于在后复权口径下比
    valid = px.notna() & ref.notna()
    above = (px > ref).astype("float64").where(valid)
    share = above.groupby(asset).mean()
    traded = d.groupby(ctx.asset_col)["vol"].sum() > 0          # 全天零成交的停牌平线不算
    return share.where(traded)


@FactorRegistry.register(FactorMeta(
    name="fanbao_close_3", version="1.0", source=SOURCE_1MIN,
    dependencies=["close", "vol", "adj_open", "adj_close", "adj_factor"], lookback=3,
    description="反包: 当日 1min close 站在前3日实体上沿 (max(open,close), 3:2:1 加权, 后复权) 上方的 bar 占比",
    tags=["intraday", "fanbao"],
))
def _f_fanbao_close_3(bars, ctx):
    return _fanbao_share(bars, ctx, "close")


@FactorRegistry.register(FactorMeta(
    name="fanbao_vwap_3", version="1.0", source=SOURCE_1MIN,
    dependencies=["amount", "vol", "adj_open", "adj_close", "adj_factor"], lookback=3,
    description="反包: 当日 1min vwap 站在前3日实体上沿 (max(open,close), 3:2:1 加权, 后复权) 上方的 bar 占比",
    tags=["intraday", "fanbao"],
))
def _f_fanbao_vwap_3(bars, ctx):
    return _fanbao_share(bars, ctx, "vwap")


# ---------------------------------------------------------------------------
#  日内路径形状: 弦下面积 (凸性) / 收盘价分位数
#  只用 09:30~15:00 (去掉 BJ 盘后固定价格段)。全天零成交 (停牌平线) 记 NaN。
# ---------------------------------------------------------------------------
def _session_bars(bars, ctx):
    d = bars.loc[bars[ctx.time_col] <= "15:00"]
    traded = d.groupby(ctx.asset_col)["vol"].transform("sum") > 0
    return d.loc[traded]


# "HH:MM" -> 连续竞价分钟序号 09:30=0 ... 15:00=240, 与分钟矩阵的槽号同一套 (实现在 sources)
_session_minute = session_minute


SESSION_MINUTES = 240


@FactorRegistry.register(FactorMeta(
    name="intraday_convexity", version="2.0", source=SOURCE_1MIN,
    dependencies=["close", "vol"], lookback=0,
    description="弦下面积 (10:00~15:00): mean(chord - ln close_t) / sqrt(RV), chord 为 10:00 与收盘对数价按交易分钟线性插值; >0 = 价格路径在弦下方 (下凸)",
    tags=["intraday", "shape"],
))
def _f_intraday_convexity(bars, ctx):
    # 2.0 起去掉开盘 30 分钟 (开盘 15 分钟占全天 RV ~24%): 09:30~11:00 起点对比见
    # research/convexity/convexity_start.py, 10:00 起 5D RankIC −0.019 (09:30 版 −0.0125)
    return convexity(bars, ctx, "10:00")


def convexity(bars, ctx, start: str = "09:30") -> pd.Series:
    """弦下面积 / 日内波动, 窗口 [start, 15:00].

    start="09:30": 弦起点为首根 bar 的 open (开盘价); 其他 start: 起点为窗口首根 bar 的 close
    (start 时刻的价格), τ 从该分钟起算。σ 只用窗口内的分钟收益 (窗口首根 bar 自身的收益不算)。
    """
    d = _session_bars(bars, ctx)
    if start > "09:30":
        d = d.loc[d[ctx.time_col] >= start]
    asset = d[ctx.asset_col]
    g = d.groupby(asset, sort=False)
    ln_p = np.log(d["close"])
    ln_o = np.log(g["open" if start <= "09:30" else "close"].transform("first"))
    ln_c = np.log(g["close"].transform("last"))
    m = _session_minute(d[ctx.time_col])
    m0 = _session_minute(pd.Series([max(start, "09:30")]))[0]
    tau = (m - m0) / (SESSION_MINUTES - m0)
    gap = (ln_o + (ln_c - ln_o) * tau) - ln_p
    # 日内波动用同一窗口的已实现波动 sqrt(sum ln(C_t/C_{t-1})^2), 与分子同为对数价量纲 -> 无量纲;
    # 全天一字 (RV=0) 时 0/0 -> NaN
    ret = ln_p.groupby(asset, sort=False).diff()
    sigma = np.sqrt((ret ** 2).groupby(asset, sort=False).sum())
    return gap.groupby(asset, sort=False).mean() / sigma.replace(0, np.nan)


@FactorRegistry.register(FactorMeta(
    name="intraday_close_quantile", version="1.0", source=SOURCE_1MIN,
    dependencies=["close", "vol"], lookback=0,
    description="收盘价在当日 1min close 序列中的分位数 mean(close_t <= close_收盘), 收在全天最高 = 1",
    tags=["intraday", "shape"],
))
def _f_intraday_close_quantile(bars, ctx):
    d = _session_bars(bars, ctx)
    asset = d[ctx.asset_col]
    last = d.groupby(asset, sort=False)["close"].transform("last")
    return (d["close"] <= last).groupby(asset, sort=False).mean()


@FactorRegistry.register(FactorMeta(
    name="vol_peak_count", version="1.0", source=SOURCE_1MIN,
    dependencies=["vol"], lookback=0,
    description="成交量波峰计数: 1min vol 一阶差分由正转负 (峰在 t-1) 且峰值 > 当日 vol 均值 + 1 倍标准差 的个数",
    tags=["intraday", "volume"],
))
def _f_vol_peak_count(bars, ctx):
    return vol_peak_count(bars, ctx)


@FactorRegistry.register(FactorMeta(
    name="vol_peak_count_1000", version="1.0", source=SOURCE_1MIN,
    dependencies=["vol"], lookback=0,
    description="成交量波峰计数, 只用 10:00 之后的 1min bar (μ / σ / 差分 / 峰都在窗口内算)",
    tags=["intraday", "volume"],
))
def _f_vol_peak_count_1000(bars, ctx):
    # 去掉开盘 30 分钟: 5D IC 0.047 → 0.039, 但多空夏普 3.6 → 4.5、与 RV 秩相关 −0.28 → −0.17;
    # 起点 09:45 介于两者之间 (IC 0.042 / 夏普 4.3)
    return vol_peak_count(bars, ctx, after="10:00")


def vol_peak_count(bars, ctx, after: str = None) -> pd.Series:
    """vol 一阶差分由正转负 (峰在 t-1) 且峰值 > μ + σ 的个数; after 给了只用 time > after 的 bar
    (10:00 那根 bar 是 09:59~10:00 的成交, 不算在 10:00 之后)."""
    if after is not None:
        bars = bars.loc[bars[ctx.time_col] > after]
    a = ctx.asset_col
    g = bars.groupby(a)["vol"]
    upper_lim = g.transform("mean") + g.transform("std")     # 每只票 (窗口内) 的 μ + σ
    diff = g.diff()                                          # vol_t - vol_{t-1}
    diff_prev = diff.groupby(bars[a]).shift(1)
    is_peak = (diff_prev > 0) & (diff < 0)                   # diff 由正转负 → 峰出现在 t-1
    is_peak &= g.shift(1) > upper_lim                        # 峰值本身要大于 μ + σ
    return is_peak.groupby(bars[a]).sum()


@FactorRegistry.register(FactorMeta(
    name="intraday_max10", version="1.0", source=SOURCE_1MIN,
    dependencies=["open", "close", "vol"], lookback=0,
    description="高频最大涨幅 MAX: 当日 1min 收益最大的前 10% 分钟 (k = round(0.1·n)) 的 Π(1+r) − 1; "
                "r = close / 上一分钟 close − 1, 首根用 close / open (不含隔夜), 只用 09:30~15:00",
    tags=["intraday", "vol"],
))
def _f_intraday_max10(bars, ctx):
    # 研究口径见 research/max_factor (2026-11-07): 方向为负, 只有空头端 (最高档 5D 年化超额 −7~−8.5%),
    # 与日内 RV 秩相关 0.95, 控 RV/当日收益/换手后 IC 只剩 −0.014 —— 适合当剔除项
    return intraday_max_top(bars, ctx, top=0.10)


def intraday_max_top(bars, ctx, top: float = 0.10) -> pd.Series:
    d = _session_bars(bars, ctx)
    a = d[ctx.asset_col]
    prev = d.groupby(a, sort=False)["close"].shift(1)
    r = (d["close"] / prev.fillna(d["open"]) - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    g = r.groupby(a, sort=False)
    k = np.maximum(1, np.round(top * g.transform("size"))).astype(int)
    rk = g.rank(method="first", ascending=False)
    return np.expm1(np.log1p(r).where(rk <= k).groupby(a, sort=False).sum())


# =============================================================================
#  噪声稳健的日内波动 (5 分钟子样本)
# =============================================================================
# 1min 口径 (已删除的 1 分钟 RV_intraday v1.0 / 旧 RV v2.0) 被买卖价反弹噪声抬高: 1min 收益一阶自相关 ≈ −0.15, RV_1 / E[r_oc^2] ≈ 1.47,
# 股价 < 3 元的票达 3.3 倍, 且随年份漂移 (2016 1.08 → 2019 1.70)。5 分钟子样本 RV 各价位档在
# 0.96~1.25 之间。体检脚本见 research/vol_model/rv_diagnose.py (2026-11-10)。
# 口径: 只用交易时段 241 个分钟槽 (BJ 盘后丢弃), 09:30 竞价价起算 (不含隔夜), 停牌分钟 ffill,
#       5 个起点各取一张 5 分钟网格, 每张按 240 / 网格覆盖分钟数 放大到全天, 再取平均。
def subsampled_realized(close: np.ndarray, k: int = 5) -> dict:
    """close: (资产, 241) 分钟收盘价 → {"rv", "rsn", "bpv"} 各 (资产,) 的 k 分钟子样本平均值。"""
    lp = np.log(pd.DataFrame(np.asarray(close, dtype="float64")).ffill(axis=1).to_numpy())
    T = lp.shape[1]
    rv = np.zeros(lp.shape[0]); rsn = np.zeros_like(rv); bpv = np.zeros_like(rv)
    for off in range(k):
        r = np.diff(lp[:, off::k], axis=1)
        n = r.shape[1]
        scale = (T - 1) / (k * n)
        rv += np.nansum(r * r, axis=1) * scale
        rsn += np.nansum(np.where(r < 0, r * r, 0.0), axis=1) * scale
        a = np.abs(r)
        bpv += (np.pi / 2) * np.nansum(a[:, 1:] * a[:, :-1], axis=1) * scale * n / (n - 1)
    return {"rv": rv / k, "rsn": rsn / k, "bpv": bpv / k}


def _subsampled(ctx, key: str) -> pd.Series:
    cache_key = ("subsampled_realized_5",)
    if cache_key not in ctx.cache:
        m = ctx.minute_matrix("close")
        ok = np.isfinite(m.values).any(axis=1)
        res = subsampled_realized(m.values[ok], 5)
        ctx.cache[cache_key] = {k: pd.Series(v, index=m.assets[ok]) for k, v in res.items()}
    return ctx.cache[cache_key][key]


@FactorRegistry.register(FactorMeta(
    name="RV_intraday", version="2.0", source=SOURCE_1MIN,
    dependencies=["close"], lookback=0,
    description="日内已实现方差, 5 分钟子样本 (5 个起点平均, 09:30 bar 收盘 → 15:00 bar 收盘, 不含隔夜); "
                "噪声稳健。2026-11-11 前名为 RV_5 (同日删除旧 1 分钟口径的 RV_intraday v1.0 / RV_1000)",
    tags=["intraday", "vol"],
))
def _f_RV_intraday(bars, ctx):
    return _subsampled(ctx, "rv")


@FactorRegistry.register(FactorMeta(
    name="RSN_5", version="1.0", source=SOURCE_1MIN,
    dependencies=["close"], lookback=0,
    description="5 分钟子样本负半方差 sum(r^2 · 1[r<0]), 口径同 RV_intraday",
    tags=["intraday", "vol"],
))
def _f_RSN_5(bars, ctx):
    return _subsampled(ctx, "rsn")


# =============================================================================
#  含隔夜的全天 RV
# =============================================================================
# 路径: pre_close → open → C_09:30 → ... → C_15:00 → close (日线), 各段收益之和 = ln(close / pre_close)
#   * 隔夜 ln(open / pre_close) (含 09:25 集合竞价); pre_close 取原始日线 bar, 即交易所发布的除权参考价。
#   * 日内 open → close 用 k 分钟子样本: 起点 off = 0..k-1 各取一张网格 open, C[off], C[off+k], ..., close,
#     两端固定接开盘价和日线收盘, 所以每张网格的收益之和恰好 = ln(close / open), 不需要按覆盖分钟数缩放;
#     k 张网格的平方和取平均。这样同时盖住了 RV_intraday (原 RV_5) 漏掉的两段:
#       - open → C_09:30: 09:30 bar 有 ~40% 的票含第一分钟的成交;
#       - C_15:00 → 日线 close: 2018-08 前沪市没有收盘集合竞价, 日线收盘 = 最后一分钟 VWAP; 北交所也有差。
#   * k = 5 (RV v3.0): 1 分钟采样的买卖价反弹噪声按价位系统性抬高低价股 (< 3 元的票 ~3 倍), 5 分钟各价位档
#     0.96~1.25 (research/vol_model/rv_diagnose.py)。k = 1 即 v2.0 的逐分钟口径。
#   * 只用交易时段 241 个分钟槽 (BJ 盘后丢弃); 无成交分钟前值填充, 开盘前缺价用 open 填。
#   * 只有 1min 或只有日线的票 → 不出值。
def full_day_rv(ctx, k: int = 5) -> pd.Series:
    m = ctx.minute_matrix("close")
    ok = np.isfinite(m.values).any(axis=1)
    assets = m.assets[ok]
    d = ctx.daily_bar(("pre_close", "open", "close")).reindex(assets)
    pre, opn, cls = (d[c].to_numpy("float64") for c in ("pre_close", "open", "close"))
    c = pd.DataFrame(np.asarray(m.values[ok], dtype="float64")).ffill(axis=1)
    c = c.T.fillna(pd.Series(opn)).T.to_numpy()          # 开盘后迟迟没成交: 用开盘价
    with np.errstate(invalid="ignore", divide="ignore"):
        lo, lc, lp = np.log(opn), np.log(cls), np.log(c)
        intra = np.zeros(len(assets))
        for off in range(k):
            r = np.diff(np.column_stack([lo, lp[:, off::k], lc]), axis=1)
            intra += np.sum(r * r, axis=1)                # 任一段缺失 → NaN, 不偷偷少算
        rv = np.log(opn / pre) ** 2 + intra / k
    good = (pre > 0) & (opn > 0) & (cls > 0)
    return pd.Series(np.where(good, rv, np.nan), index=assets).dropna()


# =============================================================================
#  极端跟随行为_相关性 (research/extreme_follow, 2026-11-13 入库)
# =============================================================================
EF_LOOKBACK = 5            # 阈值回看交易日数 (不含当日)
EF_QUANTILE = 0.90         # 阈值分位数 (过去 5 日全部分钟 vol 池化)
EF_FOLLOW = 5              # 趋势分钟之后看几分钟
EF_MIN_TREND = 5           # 有效趋势分钟下限
EF_MIN_DAYS = 4            # 阈值回看的有效天数下限
_EF_LUNCH = 120            # 11:30 的分钟槽号


def _ef_slots(exclude_auction: bool):
    """(可用槽, 每个槽所在段最后一个可用槽): 跟随窗口在午休 / 收盘截断, 不跨段."""
    use = np.ones(MINUTE_SLOTS, bool)
    seg_end = np.where(np.arange(MINUTE_SLOTS) <= _EF_LUNCH, _EF_LUNCH, MINUTE_SLOTS - 1)
    if exclude_auction:
        use[0] = False          # 09:30 (含开盘集合竞价)
        use[237:] = False       # 14:57 ~ 15:00 (收盘集合竞价)
        seg_end = np.where(seg_end == MINUTE_SLOTS - 1, 236, seg_end)
    return use, seg_end


def _ef_follow_max(amt: np.ndarray, use: np.ndarray, seg_end: np.ndarray) -> np.ndarray:
    """F[:, s] = 槽 s+1 .. min(s+5, seg_end[s]) 中 (可用槽的) 最大成交额; 窗口为空 → NaN."""
    n_slot = amt.shape[1]
    a = np.where(use[None, :], amt, np.nan)
    out = np.full(amt.shape, -np.inf)
    for j in range(1, EF_FOLLOW + 1):
        src = np.arange(n_slot) + j
        cand = a[:, np.minimum(src, n_slot - 1)]
        cand = np.where((src <= seg_end)[None, :] & ~np.isnan(cand), cand, -np.inf)
        out = np.maximum(out, cand)
    out[np.isinf(out)] = np.nan
    return out


def _ef_row_corr(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """逐行在 mask 上的 Pearson 相关; 样本 < EF_MIN_TREND 或任一侧方差 0 → NaN."""
    n = mask.sum(1).astype(float)
    x = np.where(mask, x, 0.0)
    y = np.where(mask, y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = x.sum(1) / n, y.sum(1) / n
        cxy = (x * y).sum(1) / n - mx * my
        vx = (x * x).sum(1) / n - mx * mx
        vy = (y * y).sum(1) / n - my * my
        r = cxy / np.sqrt(vx * vy)
    bad = (n < EF_MIN_TREND) | ~(vx > 1e-12 * np.maximum(mx * mx, 1)) | ~(vy > 1e-12 * np.maximum(my * my, 1))
    r[bad] = np.nan
    return np.clip(r, -1, 1)


def extreme_follow_corr(ctx, exclude_auction: bool = False) -> pd.Series:
    """极端跟随相关性 (日值, 原文再取 20 日均值 + 市值行业中性化, 落库只存日值).

    1. 阈值 = 过去 5 个交易日 (不含当日) 全部分钟 vol 池化的 90% 分位; 有效天数 < 4 → NaN
    2. 当日 vol > 阈值的分钟 = 趋势资金分钟
    3. 每个趋势分钟取随后 5 分钟中成交额最大那分钟的成交额 = 极端跟随 (窗口在午休 / 收盘截断,
       窗口为空的趋势分钟丢弃)
    4. corr(趋势分钟成交额, 极端跟随成交额), Pearson; 有效趋势分钟 < 5 → NaN
    exclude_auction: 阈值池、趋势分钟、跟随窗口都剔除 09:30 与 14:57~15:00
    """
    key = ("extreme_follow_corr", exclude_auction)
    if key in ctx.cache:
        return ctx.cache[key]
    vm = ctx.minute_matrix("vol")
    assets = vm.assets
    vol = vm.values.astype("float64")
    amt = ctx.minute_matrix("amount").align(assets)
    cube = ctx.prev_minute_cube(EF_LOOKBACK, "vol", assets).values
    n_days = (~np.isnan(cube)).any(axis=2).sum(0)
    use, seg_end = _ef_slots(exclude_auction)
    pool = cube[:, :, use].transpose(1, 0, 2).reshape(len(assets), -1).astype("float64")
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # 全 NaN 行 (停牌 5 天)
            thr = np.nanquantile(pool, EF_QUANTILE, axis=1)
    thr[n_days < EF_MIN_DAYS] = np.nan
    follow = _ef_follow_max(amt, use, seg_end)
    with np.errstate(invalid="ignore"):
        trend = (vol > thr[:, None]) & use[None, :] & ~np.isnan(follow) & ~np.isnan(amt)
    r = _ef_row_corr(amt, follow, trend)
    r[np.isnan(thr)] = np.nan
    out = pd.Series(r, index=assets).dropna()
    ctx.cache[key] = out
    return out


@FactorRegistry.register(FactorMeta(
    name="extreme_follow_corr", version="1.0", source=SOURCE_1MIN,
    dependencies=["vol", "amount"], lookback=EF_LOOKBACK,
    description="极端跟随相关性: 当日 vol > 过去 5 日分钟 vol 90% 分位的趋势分钟, 其成交额与随后 5 分钟 "
                "(午休/收盘截断) 最大成交额的 Pearson 相关; 趋势分钟 < 5 为空。原文用 20 日均值, 负向",
    tags=["intraday", "volume", "herding"],
))
def _f_extreme_follow_corr(bars, ctx):
    return extreme_follow_corr(ctx, exclude_auction=False)


@FactorRegistry.register(FactorMeta(
    name="extreme_follow_corr_ex", version="1.0", source=SOURCE_1MIN,
    dependencies=["vol", "amount"], lookback=EF_LOOKBACK,
    description="extreme_follow_corr 剔除集合竞价分钟版: 阈值池 / 趋势分钟 / 跟随窗口都去掉 09:30 与 14:57~15:00",
    tags=["intraday", "volume", "herding"],
))
def _f_extreme_follow_corr_ex(bars, ctx):
    return extreme_follow_corr(ctx, exclude_auction=True)


# =============================================================================
#  日内均价偏差 APB_intraday (研报 APB_1d 的日值; 日频版 APB_5 / APB_20 在 factors_daily)
# =============================================================================
# 5 分钟切法 (按分钟槽号): 09:30 竞价 bar 并入 09:31~09:35, 之后每 5 根一组 → 上午 24 组 (到 11:30), 下午 13:01~15:00 24 组;
# 槽外的 bar (BJ 盘后 15:01~15:30) 丢弃。每组 vwap = Σamount / Σvol (vol > 0 的组), APB = ln(组 vwap 等权均值 / 全天 Σamount / Σvol);
# 有效组 < APB_MIN_BUCKETS 为 NaN。当日之内无复权问题。研报用 1 个月均值 (catalog 里 ma20); 2020 年后明显变弱, 见 research/apb。
APB_MIN_BUCKETS = 12


@FactorRegistry.register(FactorMeta(
    name="APB_intraday", version="1.0", source=SOURCE_1MIN,
    dependencies=["vol", "amount"], lookback=0,
    description="日内均价偏差: ln(48 根 5 分钟 vwap 的等权均值 / 全天 vwap); >0 = 低价位成交多; 有效 5 分钟组 < 12 为空",
    tags=["intraday", "price_volume", "pressure"],
))
def _f_APB_intraday(bars, ctx):
    return apb_intraday(bars, ctx)


def apb_intraday(bars, ctx) -> pd.Series:
    slot = session_minute(bars[ctx.time_col])
    keep = slot >= 0
    d = bars.loc[keep, [ctx.asset_col, "vol", "amount"]]
    bucket = np.maximum(slot[keep] - 1, 0) // 5
    g = d.groupby([d[ctx.asset_col].to_numpy(), bucket], sort=False)[["vol", "amount"]].sum()
    g = g[g["vol"] > 0]
    by = g.groupby(level=0, sort=False)
    ew = (g["amount"] / g["vol"]).groupby(level=0, sort=False).mean()
    day_vwap = by["amount"].sum() / by["vol"].sum()
    out = np.log(ew / day_vwap)
    out = out[by.size() >= APB_MIN_BUCKETS]
    out.index.name = ctx.asset_col
    return out.dropna()


# =============================================================================
#  日内跳跃上涨 (research/jump_sell, 2026-11-26): 当日识别超额 1min 跳跃, 落两个日内日频量,
#  日频因子 JF20 / JUMP_VOLCONC_20 (factors_daily) 对它们做 20 日滚动
# =============================================================================
# 只用非 BJ、当天 241 根 bar 齐全的票:
#   r_m = ln(C_m / C_{m−1}) (m ≥ 1, 09:30 竞价 bar 不用), 超额 r_x = r − 截面等权均值, X = Σ r_x
#   季节项 f_m = 截面 |r_x| (99 分位截尾) 均值 / 其均值; y = r_x / f_m; σ² = π/2 · mean|y_m||y_{m−1}| (当天 bipower)
#   z = y / σ; 种子分钟: z ≥ 4、r_x > 0、价格涨 ≥ 0.02 元、有成交、09:35 ≤ 时刻 ≤ 14:30
#   跳跃段 = 含种子的 "z ≥ 1 且 r_x > 0" 连续分钟 [s, e], 超额涨幅 dx = X_e − X_{s−1} ≥ 0.5% 记一次跳跃
#   有效跳跃 = dx ≥ 1%, 且跳跃段与之后 30 分钟的最高价都没碰涨停 (涨跌幅按 labels.limit_up_pct, ST 5%)
# jump_flag      当天有无有效跳跃 (1 / 0)
# jump_avj_first 当天第一次有效跳跃的成交集中度 ln[(跳跃段每分钟成交额) / (当天每分钟均额)], 无有效跳跃为空
JUMP_Z_SEED, JUMP_Z_RUN = 4.0, 1.0
JUMP_DX_MIN, JUMP_DX_VALID = 0.005, 0.01
JUMP_SLOT_MIN, JUMP_SLOT_MAX = 5, 210            # 09:35 .. 14:30
JUMP_POST = 30


def _st_assets(day: str) -> set:
    import os
    from quantlib.data.paths import SHARD_SUFFIX, ST_DIR
    p = os.path.join(ST_DIR, f"{day}{SHARD_SUFFIX}")
    if not os.path.exists(p):
        return set()
    s = pd.read_parquet(p, columns=["asset", "type_name"])
    return set(s.loc[s["type_name"].notna(), "asset"])


def jump_day(ctx) -> pd.DataFrame:
    """当天每只票 [jump_flag, jump_avj_first], index=asset (只含非 BJ、241 根齐全且当天有成交的票)."""
    key = ("jump_day",)
    if key in ctx.cache:
        return ctx.cache[key]
    from quantlib.data.labels import limit_up_pct

    assets = ctx.minute_matrix("close").assets
    C, H, V, A = (ctx.minute_matrix(c).align(assets) for c in ("close", "high", "vol", "amount"))
    pre = ctx.daily_bar(("pre_close",))["pre_close"].reindex(assets).to_numpy("float64")
    keep = (~assets.str.endswith(".BJ") & np.isfinite(C).all(1) & np.isfinite(H).all(1)
            & np.isfinite(V).all(1) & np.isfinite(A).all(1) & (C > 0).all(1) & np.isfinite(pre))
    keep &= A.sum(1) > 0
    assets, C, H, V, A, pre = assets[keep], C[keep], H[keep], V[keep], A[keep], pre[keep]
    na, nb = C.shape
    empty = pd.DataFrame({"jump_flag": np.zeros(na), "jump_avj_first": np.nan}, index=pd.Index(assets, name=ctx.asset_col))
    if na < 100:
        ctx.cache[key] = empty
        return empty
    st = _st_assets(ctx.date)
    pct = limit_up_pct(assets, np.full(na, np.datetime64(ctx.timestamp)), np.isin(assets, list(st)))
    up = np.floor(pre * (1.0 + pct) * 100.0 + 0.5 + 1e-6) / 100.0 - 0.005

    r = np.zeros((na, nb))
    r[:, 1:] = np.log(C[:, 1:] / C[:, :-1])
    rx = r - r.mean(axis=0)
    rx[:, 0] = 0.0
    X = np.cumsum(rx, axis=1)
    a = np.abs(rx[:, 1:])
    fm = np.ones(nb)
    fm[1:] = np.minimum(a, np.percentile(a, 99, axis=0)).mean(axis=0)
    fm[1:] /= fm[1:].mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        y = rx / fm                              # 收盘集合竞价几分钟全市场不动, f_m = 0 → NaN, 不进 bipower
        bv = np.pi / 2 * np.nanmean(np.abs(y[:, 2:]) * np.abs(y[:, 1:-1]), axis=1)
        z = y / np.sqrt(bv)[:, None]
    z[~(bv > 0)] = np.nan
    z[:, 0] = np.nan
    slot = np.arange(nb)
    dcent = np.zeros((na, nb))
    dcent[:, 1:] = np.rint((C[:, 1:] - C[:, :-1]) * 100)          # 分钟矩阵是 float32, 按分取整再比
    with np.errstate(invalid="ignore"):
        seed = ((z >= JUMP_Z_SEED) & (rx > 0) & (dcent >= 2) & (V > 0)
                & (slot >= JUMP_SLOT_MIN) & (slot <= JUMP_SLOT_MAX))
        run = ((z >= JUMP_Z_RUN) & (rx > 0)) | seed
    run[:, 0] = False

    f = run.ravel()
    prev = np.r_[False, f[:-1]]
    prev[::nb] = False
    start = f & ~prev
    nrun = int(start.sum())
    if nrun == 0:
        ctx.cache[key] = empty
        return empty
    rid = np.where(f, np.cumsum(start), 0)
    idx = np.flatnonzero(f)
    ids = rid[idx] - 1
    has_seed = np.bincount(ids, weights=seed.ravel()[idx], minlength=nrun) > 0
    s = np.full(nrun, nb)
    np.minimum.at(s, ids, idx % nb)
    e = np.zeros(nrun, int)
    np.maximum.at(e, ids, idx % nb)
    row = np.zeros(nrun, int)
    row[ids] = idx // nb
    dx = X[row, e] - X[row, s - 1]
    k = has_seed & (dx >= JUMP_DX_MIN)
    row, s, e, dx = row[k], s[k], e[k], dx[k]
    jm = (slot >= s[:, None]) & (slot <= e[:, None])
    pm = (slot > e[:, None]) & (slot <= np.minimum(e + JUMP_POST, nb - 1)[:, None])
    Hr = H[row]
    valid = ((dx >= JUMP_DX_VALID) & (np.where(jm, Hr, 0).max(1) < up[row])
             & (np.where(pm, Hr, 0).max(1) < up[row]))
    out = empty.copy()
    if valid.any():
        vi = np.flatnonzero(valid)
        vi = vi[np.lexsort((s[vi], row[vi]))]
        first = vi[np.r_[True, row[vi][1:] != row[vi][:-1]]]          # 每只票起点最早的有效跳跃
        Aj = (A[row[first]] * jm[first]).sum(1) / (e[first] - s[first] + 1)
        amin = A[row[first]].sum(1) / nb
        with np.errstate(divide="ignore", invalid="ignore"):
            avj = np.log(np.where((Aj > 0) & (amin > 0), Aj / amin, np.nan))
        out.iloc[row[first], 0] = 1.0
        out.iloc[row[first], 1] = avj
    ctx.cache[key] = out
    return out


@FactorRegistry.register(FactorMeta(
    name="jump_flag", version="1.0", source=SOURCE_1MIN,
    dependencies=["close", "high", "vol", "amount", "bar.pre_close"], lookback=0,
    description="当天有无有效的超额 1min 跳跃上涨 (z≥4 种子, 段超额涨幅≥1%, 段内及之后 30 分钟不碰涨停); 1/0, 非 BJ",
    tags=["intraday", "jump"],
))
def _f_jump_flag(bars, ctx):
    return jump_day(ctx)["jump_flag"]


@FactorRegistry.register(FactorMeta(
    name="jump_avj_first", version="1.0", source=SOURCE_1MIN,
    dependencies=["close", "high", "vol", "amount", "bar.pre_close"], lookback=0,
    description="当天第一次有效跳跃的成交集中度 ln(跳跃段每分钟成交额 / 当天每分钟均额); 无有效跳跃为空, 非 BJ",
    tags=["intraday", "jump", "volume"],
))
def _f_jump_avj_first(bars, ctx):
    return jump_day(ctx)["jump_avj_first"].dropna()
