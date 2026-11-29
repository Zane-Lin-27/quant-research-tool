"""
日频因子定义
============

计算函数签名 fn(dataset, op) -> ndarray | Series, 与 dataset 逐行对齐。
dataset 就是 op.data (已按 (asset, date) 排序), 并且被同一批的所有因子**共享**:
计算函数只读, 不要往里加列或删列 —— 中间量用局部变量, 算子 (op.SUM / op.STD ...)
直接收数组。
"""
from quantlib.data.feature.registry import FactorRegistry, FactorMeta
from quantlib.data.store.readers import load_index, trading_calendar
from quantlib.factor.accelerator import rolling_ols
import numba as nb
import numpy as np
import pandas as pd


@FactorRegistry.register(FactorMeta(
    name="ROC_5", version="1.0",
    dependencies=["adj_close"], lookback=5,
    description="5日变化率 close_t / close_{t-5}",
    tags=["momentum"],
))
def _f_ROC_5(dataset, op):
    return op.ROC("adj_close", 5)


@FactorRegistry.register(FactorMeta(
    name="ROC_10", version="1.0",
    dependencies=["adj_close"], lookback=10,
    description="10日变化率", tags=["momentum"],
))
def _f_ROC_10(dataset, op):
    return op.ROC("adj_close", 10)


@FactorRegistry.register(FactorMeta(
    name="ROC_20", version="1.0",
    dependencies=["adj_close"], lookback=20,
    description="20日变化率", tags=["momentum"],
))
def _f_ROC_20(dataset, op):
    return op.ROC("adj_close", 20)


@FactorRegistry.register(FactorMeta(
    name="ROC_60", version="1.0",
    dependencies=["adj_close"], lookback=60,
    description="60日变化率", tags=["momentum"],
))
def _f_ROC_60(dataset, op):
    return op.ROC("adj_close", 60)


@FactorRegistry.register(FactorMeta(
    name="ROC_250", version="1.0",
    dependencies=["adj_close"], lookback=260,
    description="250日变化率", tags=["momentum"],
))
def _f_ROC_250(dataset, op):
    return op.ROC("adj_close", 250)


# 一年行程 (2026-11-26, research/chip_width): 过去 250 行 (含当日, 停牌日不占行; 不足 250 行或窗口内有缺失为 NaN),
# 同 ROC 存价格比。cyq_width_70 的多头端约 4~7 成被这组 + ROC_250 解释; 测筹码类因子增量时作控制变量。
@FactorRegistry.register(FactorMeta(
    name="DD_250", version="1.0",
    dependencies=["adj_close"], lookback=260,
    description="距 250 日最高收盘: close / max(close, 250), <= 1", tags=["momentum"],
))
def _f_DD_250(dataset, op):
    return dataset["adj_close"].to_numpy(dtype=float) / op.TS_MAX("adj_close", 250)


@FactorRegistry.register(FactorMeta(
    name="UP_250", version="1.0",
    dependencies=["adj_close"], lookback=260,
    description="距 250 日最低收盘: close / min(close, 250), >= 1", tags=["momentum"],
))
def _f_UP_250(dataset, op):
    return dataset["adj_close"].to_numpy(dtype=float) / op.TS_MIN("adj_close", 250)


@FactorRegistry.register(FactorMeta(
    name="RANGE_250", version="1.0",
    dependencies=["adj_high", "adj_low"], lookback=260,
    description="250 日振幅: max(high, 250) / min(low, 250), >= 1", tags=["vol"],
))
def _f_RANGE_250(dataset, op):
    return op.TS_MAX("adj_high", 250) / op.TS_MIN("adj_low", 250)


@FactorRegistry.register(FactorMeta(
    name="RSRS_20", version="1.0",
    dependencies=["adj_low", "adj_high"], lookback=40,
    description="RSRS 阻力支撑相对强度 z-score(20)", tags=["technical"],
))
def _f_RSRS_20(dataset, op):
    return op.RSRS("adj_low", "adj_high", 20, z_score=True)


# label (前瞻收益) 不再注册 / 落库 (2026-11-21 退役 dataset/label): 一律由 quantlib.data.labels
# 从 adj_bar 现算 (更快且与落库值一致); 旧名 close2open_5 等仍可用, 见 LABEL_ALIASES。


@FactorRegistry.register(FactorMeta(
    name="ATR_14_div_close", version="1.0",
    dependencies=["adj_low", "adj_high", "adj_pre_close", "adj_close"], lookback=14,
    description="ATR(14)/close", tags=["vol"],
))
def _f_ATR_14(dataset, op):
    return op.ATR("adj_low", "adj_high", "adj_pre_close", 14) / dataset["adj_close"]


@FactorRegistry.register(FactorMeta(
    name="REV_daily_10", version="1.0",
    dependencies=["intradaily_ret"], lookback=14,
    description="-sum(ln(intradaily_ret+1), 10)", tags=["rev"],
))
def _f_rev_daily_10(dataset, op):
    return -op.SUM(np.log(dataset["intradaily_ret"] / 100 + 1), 10)


@FactorRegistry.register(FactorMeta(
    name="REV_night_10", version="1.0",
    dependencies=["overnight_ret"], lookback=14,
    description="-sum(ln(overnight_ret+1), 10)", tags=["rev"],
))
def _f_rev_night_10(dataset, op):
    return -op.SUM(np.log(dataset["overnight_ret"] / 100 + 1), 10)


# 带方向的路径效率 SER_N = Σr / Σ|r|, r = ln(adj_close / adj_pre_close), 过去 N 行 (含当日, 停牌日不占行; 同 ROC)
#   * 取值 [−1, 1]: 单边上涨 = 1, 单边下跌 = −1; r 缺失 / 非有限按 0; 前 N 行或 Σ|r| = 0 (窗口内一直平盘) 为 NaN
#   * 原值 ≈ 动量 (SER_20 与 ROC_20 秩相关 0.94), 单独用没有新信息; 有用的是控制同窗口涨跌幅后的残差
#     (同样涨跌幅下路径更平滑的票之后更好, 类似 information discreteness): 全A 20D IC +0.021 (t 9.3),
#     与 13 因子再正交后不降。用法见 catalog 的 SER_20_resid; 研究 research/regime/er_factor.py / er_incremental.py
#   * 不带方向的 ER = |SER|, 不另存
SER_WINDOWS = (10, 20, 60)


def _ser(dataset, op, window: int):
    pos = np.arange(len(dataset))
    r = np.log(dataset["adj_close"].to_numpy(dtype=float) / dataset["adj_pre_close"].to_numpy(dtype=float))
    r[~np.isfinite(r)] = 0.0
    cs, ca = np.cumsum(r), np.cumsum(np.abs(r))
    ok = pos - op._row_start >= window
    j = np.clip(pos - window, 0, None)
    s, a = cs - cs[j], ca - ca[j]
    ok &= a > 1e-12
    return np.where(ok, s / np.where(ok, a, 1.0), np.nan)


for _w in SER_WINDOWS:
    FactorRegistry.register(FactorMeta(
        name=f"SER_{_w}", version="1.0",
        dependencies=["adj_close", "adj_pre_close"], lookback=_w + 5,
        description=f"带方向路径效率: 过去 {_w} 日 Σln(close/pre_close) / Σ|ln(close/pre_close)|, 取值 [−1, 1]",
        tags=["momentum", "trend"],
    ))((lambda w: (lambda dataset, op: _ser(dataset, op, w)))(_w))


# 高频上行 / 下行半方差比 SSR_N = log( Σ RS⁺ / Σ RS⁻ ), 过去 N 行 (含当日, 停牌日不占行)
#   * RS⁻ = RSN_5 (5 分钟子样本负半方差), RS⁺ = RV_intraday − RSN_5, 两者都是已入库的 1min 指标 (不含隔夜)
#   * 某天 RS⁺ / RS⁻ 非有限或为负 → 这天不计; 窗口内有效天数 < 0.7N 或任一侧和为 0 → NaN;
#     上市初期不满 N 行的窗口只要有效天数够也出值 (与研究面板一致)
#   * 输入的覆盖期末之后的日子一律 NaN (不落库, 下次更新再补), 防止 1min 指标还没更新时用缺一天的窗口出值
#   * 方向: 值越大 (上涨主要来自大的向上跳动) 后续越弱; 全A 全控 5D IC −0.023 (t −16.5), 控制目录全部 candidate 后
#     −0.012 (t −11.8), 与目录配方秩相关 ≤ 0.51; alpha 在高端, 当否决用。研究 research/payoff_ratio
SSR_WINDOWS = (10, 20, 60)
SSR_INPUTS = ("RV_intraday", "RSN_5")


def _load_ssr_inputs(dataset) -> pd.DataFrame:
    from quantlib.data.store.readers import load_factor

    d = pd.to_datetime(dataset["date"])
    d0, d1 = d.min().strftime("%Y%m%d"), d.max().strftime("%Y%m%d")
    rv, rsn = (load_factor(n, d0, d1) for n in SSR_INPUTS)
    end = min(rv["date"].max(), rsn["date"].max())
    rs = rv.merge(rsn, on=["asset", "date"], how="outer")
    rs.attrs["end"] = end
    return rs


def _ssr(dataset, op, window: int, rs: pd.DataFrame = None):
    """rs: [asset, date, RV_intraday, RSN_5] (测试时传入; 默认读库, attrs["end"] = 输入覆盖期末)。"""
    if rs is None:
        rs = _load_ssr_inputs(dataset)
    keys = pd.DataFrame({"asset": dataset["asset"].to_numpy(), "date": pd.to_datetime(dataset["date"]).to_numpy()})
    m = keys.merge(rs, on=["asset", "date"], how="left")
    neg = m["RSN_5"].to_numpy(dtype=float)
    pos = m["RV_intraday"].to_numpy(dtype=float) - neg
    good = np.isfinite(pos) & np.isfinite(neg) & (pos >= 0) & (neg >= 0)

    n = len(dataset)
    idx = np.arange(n)
    start = op._row_start
    j = idx - window                                   # 窗口 = (j, idx], 不满 window 行时从组首行起
    sums = []
    for v in (np.where(good, pos, 0.0), np.where(good, neg, 0.0), good.astype(float)):
        c = np.cumsum(v)
        before_group = c[start] - v[start]
        sums.append(c - np.where(j >= start, c[np.clip(j, 0, None)], before_group))
    sp, sn, k = sums
    ok = (k >= 0.7 * window) & (sp > 0) & (sn > 0)
    out = np.full(n, np.nan)
    out[ok] = np.log(sp[ok] / sn[ok])
    end = rs.attrs.get("end")
    if end is not None:
        out[keys["date"].to_numpy() > np.datetime64(end)] = np.nan
    return out


for _w in SSR_WINDOWS:
    FactorRegistry.register(FactorMeta(
        name=f"SSR_{_w}", version="1.0",
        dependencies=[f"feature:{n}" for n in SSR_INPUTS], lookback=2 * _w + 10,
        description=f"高频上行/下行半方差比: 过去 {_w} 日 log(Σ(RV_intraday−RSN_5) / ΣRSN_5), 有效天数 >= 0.7N",
        tags=["vol", "asymmetry"],
    ))((lambda w: (lambda dataset, op: _ssr(dataset, op, w)))(_w))


@FactorRegistry.register(FactorMeta(
    name="SKEW_VOL_20", version="1.0",
    dependencies=["vol"], lookback=20,
    description="SKEW_VOL_20", tags=["vol"],
))
def _f_SKEW_VOL_20(dataset, op):
    return op.SKEW("vol", 20)


@FactorRegistry.register(FactorMeta(
    name="CORR_close_turnover_10", version="1.0",
    dependencies=["adj_close", "turnover_rate_f"], lookback=20,
    description="CORR_close_turnover_10", tags=["p_vol"],
))
def _f_CORR_close_turnover_10(dataset, op):
    return op.TS_CORR("adj_close", "turnover_rate_f", 10)


# 市场 beta: 个股日收益对中证全指收益的指数加权 (WLS) 回归斜率, 口径近 Barra BETA
#   * 窗口按交易日数 (不是行数): 面板铺成 资产 × 交易日 的稠密网格, 停牌日为空,
#     权重 0.5 ** (距今交易日数 / 半衰期)
#   * 停牌后复牌首日的 ret 是跨多日的累计收益, 配对的市场收益也按同一区间累乘
#   * 不扣无风险利率; 剔除上市未满 BETA_IPO_DAYS 个自然日的样本 (新股连板)
BETA_WINDOW, BETA_HALFLIFE, BETA_MIN_OBS, BETA_IPO_DAYS = 250, 60, 120, 30
BETA_MARKET = "CSI_ALL"


@FactorRegistry.register(FactorMeta(
    name="BETA_250", version="1.0",
    dependencies=["ret", "list_date", f"index:{BETA_MARKET}.close"], lookback=BETA_WINDOW + 10,
    description=f"对 {BETA_MARKET} 日收益的 WLS beta, 窗口 {BETA_WINDOW} 交易日, "
                f"半衰期 {BETA_HALFLIFE}, 有效样本 >= {BETA_MIN_OBS}",
    tags=["risk"],
))
def _f_BETA_250(dataset, op):
    date = dataset["date"].to_numpy()
    cal = np.unique(date)
    tcode = np.searchsorted(cal, date)
    first = op._row_start == np.arange(len(dataset))

    cal_str = pd.DatetimeIndex(cal).strftime("%Y%m%d")
    mkt = load_index(BETA_MARKET, cal_str[0], cal_str[-1], columns=["close"])
    mclose = mkt.set_index("date")["close"].reindex(cal).to_numpy()
    prev = np.where(first, 0, np.roll(tcode, 1))
    x = np.where(first, np.nan, mclose[tcode] / mclose[prev] - 1)

    listed = (dataset["date"] - pd.to_datetime(dataset["list_date"])).dt.days.to_numpy()
    y = np.where(first | (listed < BETA_IPO_DAYS), np.nan, dataset["ret"].to_numpy() / 100)

    # 稠密网格: 每只票从面板内首日到末日的每个交易日占一行
    block = np.cumsum(first) - 1
    lo = tcode[first]
    n_days = np.maximum.reduceat(tcode, np.flatnonzero(first)) - lo + 1
    offset = np.concatenate([[0], np.cumsum(n_days)[:-1]])
    pos = offset[block] + tcode - lo[block]
    yd = np.full(n_days.sum(), np.nan)
    xd = np.full(n_days.sum(), np.nan)
    yd[pos], xd[pos] = y, x
    coef = rolling_ols(yd, xd, BETA_WINDOW, row_start=np.repeat(offset, n_days),
                       min_periods=BETA_MIN_OBS, halflife=BETA_HALFLIFE)["coef"]
    return coef[pos, 1]


# 成交额占比拥挤度: share = 个股成交额 / 当日全市场 (面板内全部股票, 含北交所) 成交额合计,
# 取 5 日均值, 再看它在自身过去 250 个交易日里的分位 (rolling rank pct, 含当日, 1 = 窗口内最高)
#   * 窗口按交易日数: 面板铺成 交易日 × 资产 宽表, 停牌日 (含其 5 日均值) 为空, 不计入有效样本
#   * 上市前 CROWD_IPO_TD 个交易日 (按完整交易日历数, 不受增量面板起点影响) 不进序列:
#     新股天量会顶住窗口上沿, 把之后一年的分位系统性压低
#   * 用途是风控 / 剔除项, 研究结论见 research/crowding/amount_share.py (crowd_5_250)
CROWD_SMOOTH, CROWD_WINDOW, CROWD_IPO_TD = 5, 250, 20


@FactorRegistry.register(FactorMeta(
    name="CROWD_AMT_5_250", version="1.0",
    dependencies=["amount", "list_date"], lookback=CROWD_WINDOW + CROWD_SMOOTH + 15,
    description=f"成交额占全市场比例的 {CROWD_SMOOTH} 日均值在过去 {CROWD_WINDOW} 交易日的分位, "
                f"有效样本 >= {int(CROWD_WINDOW * 0.8)}; 剔除上市前 {CROWD_IPO_TD} 个交易日",
    tags=["risk", "crowding"],
))
def _f_CROWD_AMT_5_250(dataset, op):
    date = pd.to_datetime(dataset["date"])
    cal = trading_calendar()
    listed = pd.to_datetime(dataset["list_date"])
    age = np.searchsorted(cal, date) - np.searchsorted(cal, listed.fillna(pd.Timestamp.min))
    amount = dataset["amount"].where(dataset["amount"] > 0)
    share = amount / amount.groupby(date.values).transform("sum")
    share = share.where(age >= CROWD_IPO_TD)

    rows, days = pd.factorize(date, sort=True)
    cols, assets = pd.factorize(dataset["asset"])
    wide = np.full((len(days), len(assets)), np.nan)
    wide[rows, cols] = share.to_numpy()
    # 均值只留在当天有成交的格子: 停牌日窗口里仍有 3 天就会出值, 连续几天完全相同,
    # 既是假观测, 又让 rank 的并列随 rolling 累加误差 (随面板起点而变) 翻转, 增量 ≠ 全量
    s = pd.DataFrame(wide).rolling(CROWD_SMOOTH, min_periods=3).mean().where(~np.isnan(wide))
    pct = s.rolling(CROWD_WINDOW, min_periods=int(CROWD_WINDOW * 0.8)).rank(pct=True).to_numpy()
    return np.where(amount.notna(), pct[rows, cols], np.nan)


@FactorRegistry.register(FactorMeta(
    name="delete_flag", version="1.0",
    dependencies=["type_name", "suspend_type"], lookback=60,
    description="filter", tags=["filter"],
    # lookback 必须 >= 60 个交易日: ST/停牌规则要回看 60 个"自然日"(约 41 个交易日),
    # 入池天数规则要回看 20 个交易日. 增量更新时窗口不够长会漏判风险警示股.
))
def _f_delete_flag(dataset, op):
    """1 = 不可买入: 风险警示 / 停牌后 60 个自然日内, 或上市不满 90 个自然日."""
    date = pd.to_datetime(dataset["date"])
    hit = dataset["type_name"].notna() | dataset["suspend_type"].notna()
    # 每只票最近一次 ST / 停牌的日期 (组内前向填充; 从未出现过为 NaT, 比较结果为 False)
    last_hit = date.where(hit).groupby(dataset["asset"].values).ffill()
    days_since_hit = (date - last_hit).dt.days
    days_listed = (date - pd.to_datetime(dataset["list_date"])).dt.days
    return ((days_since_hit < 60) | (days_listed < 90)).astype(int).values


# 申万三级行业内相对强弱: REL_SW3_W = 个股过去 W 日对数收益 − 所属申万三级行业 (流通市值加权) 过去 W 日对数收益
#   * 行业归属: load_sw_industry 的历史区间 (SW2021 口径, 逐日), 现算不落盘 (全样本 ~5s)
#   * 行业日收益: 成分 = 前一交易日 delete_flag == 0 (同本文件 delete_flag 口径) 且非北交所;
#     权重 = 前一交易日 circ_mv; 当日成分 < REL_SW3_MIN_N 的行业当天缺失, 行业指数沿用前值 (视为 0 收益),
#     连续缺失超过 REL_SW3_FFILL 个交易日则断开 (窗口跨过断点为 NaN)
#   * 个股收益按自身行数回看 (同 ROC, 停牌日不占行); 行业收益按交易日历回看
#   * 北交所票本身也出值 (行业指数不含北交所); 当天无申万分类的票为 NaN
#   * 研究: research/industry_momentum (结论.md §5.2), 反转方向 (值越大后续越弱),
#     REL_SW3_20 全 A 5D IC t ≈ −15.6, 强于 ROC_20 (−11.1) 和申万一级口径 (−14.0)
REL_SW3_WINDOWS, REL_SW3_MIN_N, REL_SW3_FFILL = (5, 20), 3, 5


def _rel_sw3(dataset, op, window: int):
    from quantlib.data.base.membership import load_sw_industry

    n = len(dataset)
    pos = np.arange(n)
    first = op._row_start == pos
    date = pd.to_datetime(dataset["date"]).to_numpy()
    asset = dataset["asset"].to_numpy()

    d0, d1 = pd.Timestamp(date.min()).strftime("%Y%m%d"), pd.Timestamp(date.max()).strftime("%Y%m%d")
    sw = load_sw_industry(d0, d1, label="code")[["date", "asset", "sw_l3"]]
    keys = pd.DataFrame({"date": date, "asset": asset})
    ind = keys.merge(sw, on=["date", "asset"], how="left")["sw_l3"].astype(object).to_numpy()
    has_ind = pd.notna(ind)

    close = dataset["adj_close"].to_numpy(dtype=float)
    r = close / dataset["adj_pre_close"].to_numpy(dtype=float) - 1
    prev = np.where(first, 0, pos - 1)
    w = np.where(first, np.nan, dataset["circ_mv"].to_numpy(dtype=float)[prev])
    flag = np.asarray(_f_delete_flag(dataset, op))
    prev_ok = ~first & (flag[prev] == 0)
    not_bj = ~pd.Series(asset).str.endswith(".BJ").to_numpy()
    ok = prev_ok & not_bj & has_ind & np.isfinite(r) & (w > 0)

    # 行业日收益 → 交易日 × 行业 的对数累计指数
    t = pd.DataFrame({"date": date[ok], "ind": ind[ok], "wr": w[ok] * r[ok], "w": w[ok]})
    g = t.groupby(["date", "ind"], sort=False)
    daily = pd.DataFrame({"wr": g["wr"].sum(), "w": g["w"].sum(), "n": g.size()})
    daily = daily[daily["n"] >= REL_SW3_MIN_N]
    lr = np.log1p(daily["wr"] / daily["w"]).unstack("ind")
    days = np.unique(date)
    lr = lr.reindex(pd.DatetimeIndex(days))
    lidx = lr.fillna(0).cumsum().where(lr.notna()).ffill(limit=REL_SW3_FFILL)
    ind_ret = (lidx - lidx.shift(window)).to_numpy()

    tcode = np.searchsorted(days, date)
    icode = pd.Index(lidx.columns).get_indexer(np.where(has_ind, ind, None))
    ind_w = np.where(icode >= 0, ind_ret[tcode, np.clip(icode, 0, None)], np.nan)

    lc = np.log(close)
    own = np.where(pos - op._row_start >= window, lc - lc[np.clip(pos - window, 0, None)], np.nan)
    return own - ind_w


for _w in REL_SW3_WINDOWS:
    FactorRegistry.register(FactorMeta(
        name=f"REL_SW3_{_w}", version="1.0",
        dependencies=["adj_close", "adj_pre_close", "circ_mv", "type_name", "suspend_type", "list_date",
                      "sw_industry:l3"],
        lookback=_w + 70,   # 行业收益要前一日 delete_flag, 后者要回看 60 个自然日
        description=f"个股过去 {_w} 日对数收益 − 所属申万三级行业 (前一日流通市值加权, 成分剔 delete_flag/北交所) "
                    f"过去 {_w} 日对数收益; 反转方向",
        tags=["momentum", "rev", "industry"],
    ))((lambda w: (lambda dataset, op: _rel_sw3(dataset, op, w)))(_w))


# 均价偏差 APB_N = ln( 过去 N 行日 vwap 的等权均值 / 同窗口复权量加权均价 ), 过去 N 行 (含当日, 停牌日不占行; 同 ROC)
#   * 复权量 = vol / adj_factor = amount / adj_vwap (差一个常数), 所以量加权均价 = Σamount / Σ(amount / adj_vwap)
#   * 有效日 = adj_vwap > 0 且 amount > 0 且 vol > 0; 窗口内有效日 < min_days 为 NaN; 上市初期不满 N 行的窗口只要有效日够也出值
#   * > 0 = 低价位成交多 (买压大) → 后续强。研报原版是当月日值 (APB_1m ≈ APB_20 月末值) 和 5 日 APB 的当月均值
#     (APB_5d ≈ APB_5 的 20 日均值, 见 catalog); 日内 5 分钟版是 1min 指标 APB_intraday。
#   * 2016-01 ~ 2026-09 全A 中性化月度 RankIC: APB_1m 6.9% / APB_5d 8.6%; 与当月换手 / 波动秩相关约 −0.55。研究 research/apb
APB_WINDOWS = {5: 4, 20: 10}          # 窗口 → 最少有效日


@nb.njit(cache=True)
def _trailing_sums(x, good, row_start, window):
    """x: (n, k); 每行对 (t − window, t] ∩ [组首行, t] 内 good 的行求和, 另返回 good 的个数."""
    n, k = x.shape
    s = np.zeros((n, k))
    c = np.zeros(n)
    for t in range(n):
        lo = max(t - window + 1, row_start[t])
        for i in range(lo, t + 1):
            if good[i]:
                c[t] += 1.0
                for j in range(k):
                    s[t, j] += x[i, j]
    return s, c


def _apb(dataset, op, window: int, min_days: int):
    vw = dataset["adj_vwap"].to_numpy(dtype=float)
    amt = dataset["amount"].to_numpy(dtype=float)
    vol = dataset["vol"].to_numpy(dtype=float)
    good = np.isfinite(vw) & (vw > 0) & np.isfinite(amt) & (amt > 0) & np.isfinite(vol) & (vol > 0)
    w = np.where(good, amt / np.where(good, vw, 1.0), 0.0)
    x = np.column_stack([np.where(good, vw, 0.0), np.where(good, amt, 0.0), w])
    s, c = _trailing_sums(x, good, np.asarray(op._row_start, dtype=np.int64), int(window))
    ok = c >= min_days
    out = np.full(len(dataset), np.nan)
    out[ok] = np.log((s[ok, 0] / c[ok]) / (s[ok, 1] / s[ok, 2]))
    return out


for _w, _m in APB_WINDOWS.items():
    FactorRegistry.register(FactorMeta(
        name=f"APB_{_w}", version="1.0",
        dependencies=["adj_vwap", "amount", "vol"], lookback=_w + 5,
        description=f"均价偏差: ln(过去 {_w} 日 vwap 等权均值 / 复权量加权均价), 有效日 >= {_m}; >0 = 低价位成交多 (买压大)",
        tags=["price_volume", "pressure"],
    ))((lambda w, m: (lambda dataset, op: _apb(dataset, op, w, m)))(_w, _m))


# ---- 日内跳跃上涨 (research/jump_sell, 2026-11-26) ----
# 输入是两个 1min 日内日频量 jump_flag / jump_avj_first (定义见 factors_1min "日内跳跃上涨" 一节), 过去 N 行 (含当日, 停牌日不占行):
#   JF20            有效跳跃日占比 = jump_flag 的 20 日均值 (有值天数 ≥ 10); 跳得越频繁后续越弱 (彩票 / 注意力)
#   JUMP_VOLCONC_20 跳跃成交集中度 = 有效跳跃日 jump_avj_first 的 20 日中位数 (≥ 3 个有效日, 否则空);
#                   跳跃时成交越集中 (真金白银推上去) 后续越强, 缩量跳 (薄盘口被拉起) 越弱
# 只控市值+申万一级 5D IC: JF20 −0.056 (t −19), JUMP_VOLCONC_20 +0.023 (t 8.3, 十分位单调 0.99), 全A 2016-01 .. 2026-11-04。
# 输入覆盖期末之后的日子一律 NaN (同 SSR)。
JUMP_INPUTS = ("jump_flag", "jump_avj_first")
JUMP_WINDOW = 20


def _load_jump_inputs(dataset) -> pd.DataFrame:
    from quantlib.data.store.readers import load_factor

    d = pd.to_datetime(dataset["date"])
    d0, d1 = d.min().strftime("%Y%m%d"), d.max().strftime("%Y%m%d")
    fl, av = (load_factor(n, d0, d1) for n in JUMP_INPUTS)
    end = min(fl["date"].max(), av["date"].max()) if len(av) else fl["date"].max()
    out = fl.merge(av, on=["asset", "date"], how="left")
    out.attrs["end"] = end
    return out


def _rolling_window_stat(x: np.ndarray, start: np.ndarray, window: int, min_count: int, kind: str,
                         chunk: int = 1_000_000) -> np.ndarray:
    """组内过去 window 行 (含当行) 的 nanmean / nanmedian; 有效值 < min_count 为 NaN。start = 每行所在组首行下标。"""
    import warnings
    x = np.asarray(x, dtype="float64")
    n = len(x)
    pad = np.r_[np.full(window - 1, np.nan), x]
    off = np.arange(n) - start
    out = np.full(n, np.nan)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        win = np.lib.stride_tricks.sliding_window_view(pad[a:b + window - 1], window).copy()
        win[np.arange(window)[None, :] < (window - 1 - off[a:b])[:, None]] = np.nan
        cnt = np.isfinite(win).sum(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = np.nanmedian(win, axis=1) if kind == "median" else np.nanmean(win, axis=1)
        out[a:b] = np.where(cnt >= min_count, v, np.nan)
    return out


def _jump_factor(dataset, op, col: str, kind: str, min_count: int, inputs: pd.DataFrame = None):
    """inputs: [asset, date, jump_flag, jump_avj_first] (测试时传入; 默认读库, attrs["end"] = 输入覆盖期末)。"""
    if inputs is None:
        inputs = _load_jump_inputs(dataset)
    keys = pd.DataFrame({"asset": dataset["asset"].to_numpy(), "date": pd.to_datetime(dataset["date"]).to_numpy()})
    v = keys.merge(inputs[["asset", "date", col]], on=["asset", "date"], how="left")[col].to_numpy(dtype=float)
    out = _rolling_window_stat(v, op._row_start, JUMP_WINDOW, min_count, kind)
    end = inputs.attrs.get("end")
    if end is not None:
        out[keys["date"].to_numpy() > np.datetime64(end)] = np.nan
    return out


@FactorRegistry.register(FactorMeta(
    name="JF20", version="1.0",
    dependencies=[f"feature:{n}" for n in JUMP_INPUTS], lookback=2 * JUMP_WINDOW + 10,
    description="跳跃频率: 过去 20 日有效超额 1min 跳跃上涨的天数占比 (jump_flag 20 日均值, 有值 ≥10 天); 越高后续越弱",
    tags=["intraday", "jump"],
))
def _f_JF20(dataset, op):
    return _jump_factor(dataset, op, "jump_flag", "mean", 10)


@FactorRegistry.register(FactorMeta(
    name="JUMP_VOLCONC_20", version="1.0",
    dependencies=[f"feature:{n}" for n in JUMP_INPUTS], lookback=2 * JUMP_WINDOW + 10,
    description="跳跃成交集中度: 过去 20 日有效跳跃日 jump_avj_first (第一次有效跳跃段每分钟成交额 / 当天每分钟均额, 取对数) "
                "的中位数, ≥3 个有效日; 越高后续越强 (研究名 first_AVj_d_med)",
    tags=["intraday", "jump", "volume"],
))
def _f_JUMP_VOLCONC_20(dataset, op):
    return _jump_factor(dataset, op, "jump_avj_first", "median", 3)
