"""
因子目录: 所有已声明的因子配方, 只此一处
========================================

新因子在这里加一条 FactorRecipe; 研究脚本用名字取:

    >>> from quantlib.factor.catalog import get, by_family, COMBO13
    >>> from quantlib.factor.materialize import build_panel
    >>> panel = build_panel(COMBO13, universe="CSI_1000", start="20150101")

状态 (status) 只描述证据, 不代表在不在某个组合里:
    candidate   控制常规风格后仍有信息, 可供组合挑选
    rejected    控制后没有信息, 或是同类别里另一个配方的近似重复 —— note 里写原因, 免得重复测
    production  某个实盘策略在用 (目前没有)

当前状态的审核口径 (2026-11-14, research/catalog_audit/audit.py; 以全A 为准):
    控制后信息  配方 z 值再对 rank(RV_intraday) + rank(20 日换手) 截面回归 (在 ln 市值 + 申万一级之上), 残差的 5D rank IC
    candidate   控制后 |t(NW)| >= 3, 与未控制时同号, 分年同号 >= 8/12
    重复        与同类别里控制后 |t| 更大的配方日均截面秩相关 |ρ| >= 0.9 → rejected
note 里的 "控制后 5D t a / b / c" 依次是 全A / 中证1000 / 沪深300 (2015-01 至 2026-11-04)。
很多因子在沪深300 上控制后不显著, 选大盘组合时要看第三个数。
进不进某个具体组合由那个策略自己按联合、样本外、扣费后的结果决定, 不在这里记。

类别 (family): 同一类别内的因子在押同一件事, 组合挑选时先在类别层面取舍, 类别内部再合成或择一。
划分依据 = 经济含义 + 2026-11-05 全A 中性化 z 值的日均截面秩相关 (research/factor_eval/output/combo/corr.csv)
做平均连接层次聚类 (距离 1 − |ρ|): 阈值 0.6 时的簇与下表基本一致, 两处按经济含义调整, 已在 FAMILIES 里注明。

方向 (sign) 取自 2015 年以来全A 5 日 IC 的符号。
log_offset 是写死的常数 (原 combo_prep 从样本里取 1% 分位, 会随样本区间变, 这里固定下来)。
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from quantlib.factor.recipes import FactorRecipe

FAMILIES: Dict[str, str] = {
    "momentum": "价格动量 / 反转: 过去 5–60 日涨跌幅及短期反转形态 (簇内 |ρ| 0.3–0.9)",
    "overnight": "隔夜收益: 与日内反转 ρ −0.28, 与 ROC ≈ 0, 单独成类",
    "trend": "技术趋势: RSRS 高低价回归斜率, 与其他因子 |ρ| < 0.2",
    "volatility": "波动: 已实现波动 / ATR (ATR 与拥挤簇 ρ 0.53, 按含义归这里)",
    "liquidity": "流动性 / 换手 / 拥挤: 非流动性、筹码亏损比、成交额拥挤、开盘成交占比 (簇内 |ρ| 0.3–0.8; "
                 "open_vol_pct 含义是日内成交分布, 数据上更贴这一簇)",
    "price_volume": "量价相关: 日频收盘价与换手的相关, 与其他因子 |ρ| < 0.25",
    "intraday_shape": "日内价格路径形状: 偏度、凸性、收盘分位、分钟量价相关 (簇内 |ρ| 0.2–0.4)",
    "intraday_volume": "日内成交分布: 成交量波峰计数、极端成交的跟随相关; HFVV = 日内分钟量 / 振幅离散度的跨日变异系数 "
                       "(交易节奏稳不稳, VOL 版与日成交量 CV ρ 0.82 并包含它)",
    "chip": "筹码结构: cyq 筹码分布的宽度 / 现价附近密度 (与流动性簇相关低, 单独成类)",
    "beta": "市场 beta: 对中证全指的加权回归斜率, 主要作风险暴露",
    "path": "日频价格路径效率: 同样涨跌幅下路径平不平滑 (SER 控同窗口涨跌幅后的残差, 类似 information discreteness)",
    "asymmetry": "上行 / 下行不对称 (盈亏比): 5 分钟上行半方差占比 SSR; 与 ROC_20 ρ 0.51、REV_daily_10 −0.41, 其余 ≤ 0.35",
    "pressure": "买卖压力 / 均价偏差 APB: 成交是否集中在区间低价位 (日频 vwap 或日内 5 分钟 vwap); "
                "日频版与 SSR_20 / CORR_close_turnover_10 / CROWD_AMT ρ −0.4~−0.5, 日内版与其他配方 |ρ| ≤ 0.29; "
                "smart_impact_10 = 价格冲击大的成交的相对价位, 与 APB ρ −0.24~−0.38 (含义同类, 数据上不重复)",
    "jump": "日内跳跃上涨: 超额 1min 跳跃的频率 (彩票 / 注意力, 越多越差) 与跳跃段成交集中度 (有量支撑的跳跃好, 缩量跳差); "
            "JF20 与 MAX20 ρ 0.51, JUMP_VOLCONC_20 与已有配方 |ρ| ≤ 0.25",
    "acceptance": "市场是否买账: 涨幅是不是靠关注 / 大单推上去的 (放量日 vs 缩量日超额之差、价格跟大单流的相关); "
                  "与 ROC_20 / SSR_20 / MAX20 ρ 约 0.48, 与 CORR_close_turnover_10 0.32, 两者之间 0.17",
    "moneyflow": "按单子大小的资金流 (tushare moneyflow): 小单在卖、大单在接 = 吸筹, 多头端; 特大单买卖都偏差 (活跃度 / 推升)",
}

_A = "research/catalog_audit/audit.py (2026-11-14); 原始口径 research/factor_eval (2026-11-05)"

RECIPES: List[FactorRecipe] = [
    # ---------------- momentum ----------------
    FactorRecipe("REV_daily_10", "REV_daily_10", family="momentum", sign=+1, horizon="5D",
                 note="控制后 5D t +8.2 / +6.2 / +3.4; alpha 主要在空头端", evidence=_A),
    FactorRecipe("ROC_20_log", "ROC_20", transform="log", family="momentum", sign=-1, horizon="5D",
                 note="控制后 5D t -7.6 / -5.9 / -4.1; ROC 落库是价格比, 取对数", evidence=_A),
    FactorRecipe("ROC_10_log", "ROC_10", transform="log", family="momentum", sign=-1, horizon="5D",
                 note="控制后 5D t -7.8 / -6.1 / -4.1; 与 REV_daily_10 秩相关 −0.84, 与 ROC_20 0.62 (2026-11-14 由 rejected 改回)",
                 evidence=_A),
    FactorRecipe("ROC_60_log", "ROC_60", transform="log", family="momentum", sign=-1, horizon="5D",
                 note="控制后 5D t -3.7 / -2.6 / -2.3, 分年同号 8/12, 勉强过线", evidence=_A),
    FactorRecipe("ROC_5_log_ma20", "ROC_5", transform="log|ma20", family="momentum", sign=-1, horizon="5D", status="rejected",
                 note="重复: 与 ROC_20_log 秩相关 0.91, 控制后 t 更低 (-5.5 vs -7.6)", evidence=_A),
    FactorRecipe("fanbao_vwap_3", "fanbao_vwap_3", family="momentum", sign=-1, horizon="5D", status="rejected",
                 note="控制后 5D t -0.9 / +0.1 / -1.2, 分年同号 5/12; 整体 ≈ 短期反转, 一天寿命", evidence=_A),
    # ---------------- overnight ----------------
    FactorRecipe("REV_night_10", "REV_night_10", family="overnight", sign=-1, horizon="5D",
                 note="控制后 5D t -3.3 / -1.2 / +1.3, 只在全A 过线, 中证1000 / 沪深300 无效; 方向与直觉相反 (2026-11-14 由 rejected 改回)",
                 evidence=_A),
    # ---------------- trend ----------------
    FactorRecipe("RSRS_20", "RSRS_20", family="trend", sign=-1, horizon="5D",
                 note="控制后 5D t -4.9 / -2.3 / -0.6; 沪深300 无效", evidence=_A),
    # ---------------- volatility ----------------
    FactorRecipe("RV_intraday", "RV_intraday", family="volatility", sign=-1, horizon="5D",
                 note="控制后 5D t -6.3 / -3.6 / -1.5 (控制变量里也有它自己的分位, 剩下的是非线性部分); 沪深300 不显著", evidence=_A),
    FactorRecipe("ATR_14_div_close", "ATR_14_div_close", family="volatility", sign=-1, horizon="5D", status="rejected",
                 note="控制后 5D t -1.6 / -1.6 / -1.2: 信息基本都是波动和换手 (11-05 用 1 分钟 RV 控制时是 -3.4)", evidence=_A),
    # ---------------- liquidity ----------------
    FactorRecipe("kpath_illiq_log", "kpath_illiq", transform="log", log_offset=2.7, family="liquidity", sign=+1, horizon="5D",
                 note="控制后 5D t +14.7 / +12.8 / +4.5; 原值厚尾, 取对数后中性化才干净; 与市值秩相关 −0.70", evidence=_A),
    FactorRecipe("cplr_log", "cplr", transform="log", log_offset=0.00115, family="liquidity", sign=-1, horizon="5D",
                 note="控制后 5D t -16.2 / -11.3 / -3.7, 12/12 年同号; 与 kpath_illiq_log 秩相关 −0.77, 同类取舍留给组合 (2026-11-14 由 rejected 改回)",
                 evidence=_A),
    FactorRecipe("CROWD_AMT_5_250", "CROWD_AMT_5_250", family="liquidity", sign=-1, horizon="5D",
                 note="控制后 5D t -6.3 / -3.7 / -1.4; 沪深300 不显著", evidence=_A),
    FactorRecipe("open_vol_pct_log_ma5", "open_vol_pct", transform="log|ma5", log_offset=0.069, family="liquidity", sign=-1,
                 horizon="5D", note="控制后 5D t -3.4 / -3.6 / -2.0, 勉强过线 (2026-11-14 由 rejected 改回)", evidence=_A),
    # ---------------- price_volume ----------------
    FactorRecipe("CORR_close_turnover_10", "CORR_close_turnover_10", family="price_volume", sign=-1, horizon="5D",
                 note="控制后 5D t -15.5 / -12.4 / -6.5", evidence=_A),
    # ---------------- intraday_shape ----------------
    FactorRecipe("intraday_close_quantile_tsz20", "intraday_close_quantile", transform="tsz20", family="intraday_shape", sign=-1,
                 horizon="5D", note="控制后 5D t -19.5 / -14.8 / -10.7; 时序 z 比原值高 1t 以上", evidence=_A),
    FactorRecipe("intraday_corr_close_vol", "intraday_corr_close_vol", family="intraday_shape", sign=-1, horizon="5D",
                 note="控制后 5D t -14.6 / -10.9 / -9.3", evidence=_A),
    FactorRecipe("intraday_skew_close", "intraday_skew_close", family="intraday_shape", sign=-1, horizon="5D",
                 note="控制后 5D t -14.0 / -11.8 / -9.2", evidence=_A),
    FactorRecipe("intraday_convexity", "intraday_convexity", family="intraday_shape", sign=-1, horizon="5D",
                 note="控制后 5D t -17.0 / -13.1 / -10.6", evidence=_A),
    # ---------------- intraday_volume ----------------
    FactorRecipe("vol_peak_count_1000", "vol_peak_count_1000", family="intraday_volume", sign=+1, horizon="5D",
                 note="控制后 5D t +21.8 / +16.7 / +9.9", evidence=_A),
    FactorRecipe("vol_peak_count", "vol_peak_count", family="intraday_volume", sign=+1, horizon="5D",
                 note="控制后 5D t +20.5 / +15.1 / +9.4; 与 vol_peak_count_1000 秩相关 0.67, 同类取舍留给组合 (2026-11-14 由 rejected 改回)",
                 evidence=_A),
]

# ---- 2026-11-14 补登记: dataset/feature 里已落库、目录里还没有配方的指标, 同一把尺子审核 (audit.py 同日重跑, 原 21 条结果不变) ----
_NEW: List[FactorRecipe] = [
    # momentum
    FactorRecipe("ROC_5_log", "ROC_5", transform="log", family="momentum", sign=-1, horizon="5D",
                 note="控制后 5D t -8.7 / -6.6 / -6.1, 11/12 年同号; 与 REL_SW3_5 秩相关 0.83, 与 ROC_10_log 0.62", evidence=_A),
    FactorRecipe("ROC_250_log", "ROC_250", transform="log", family="momentum", sign=-1, horizon="20D", status="rejected",
                 note="原始 5D t -6.0, 控制后 +0.7 / +2.1 / +2.2 (翻号): 年度动量的负 IC 全是波动和换手", evidence=_A),
    FactorRecipe("REL_SW3_5", "REL_SW3_5", family="momentum", sign=-1, horizon="5D",
                 note="控制后 5D t -10.5 / -8.1 / -7.4, 11/12 年同号; 个股 − 申万三级行业对数收益; 与 ROC_5_log 秩相关 0.83", evidence=_A),
    FactorRecipe("REL_SW3_20", "REL_SW3_20", family="momentum", sign=-1, horizon="5D",
                 note="控制后 5D t -8.9 / -6.6 / -4.7, 11/12 年同号; 与 ROC_20_log 秩相关 0.84, 同类取舍留给组合", evidence=_A),
    FactorRecipe("fanbao_close_3", "fanbao_close_3", family="momentum", sign=-1, horizon="5D", status="rejected",
                 note="重复: 与 fanbao_vwap_3 秩相关 0.997; 控制后 5D t -1.0 / +0.1 / -1.4, 分年同号 5/12", evidence=_A),
    # volatility
    FactorRecipe("RV", "RV", family="volatility", sign=-1, horizon="5D",
                 note="控制后 5D t -8.4 / -4.6 / -1.8, 11/12 年同号; 含隔夜全天 5 分钟 RV v3.0。与 RV_intraday 秩相关 0.94 本应算重复, "
                      "但控制变量里就有 rank(RV_intraday), 两者的控制后 t 不可比 (RV 多出的是隔夜部分), 两条都留, 同类取舍留给组合; 沪深300 不显著",
                 evidence=_A),
    FactorRecipe("RSN_5", "RSN_5", family="volatility", sign=-1, horizon="5D", status="rejected",
                 note="原始 5D t -15.0, 控制后 +2.1 / +3.6 / +2.0 (翻号): 负半方差的信息都在 RV 里; 与 RV_intraday 秩相关 0.89", evidence=_A),
    FactorRecipe("intraday_max10", "intraday_max10", family="volatility", sign=-1, horizon="5D", status="rejected",
                 note="原始 5D t -16.4, 控制后 +0.5 / +1.1 / +0.2, 分年同号 6/12: ≈ 日内 RV (秩相关 0.89), 只能当剔除项", evidence=_A),
    # VOLF_1/5/20 (模型预测波动) 2026-11-14 移出: 模型输出不在 feature 管, 见 dataset/model/volatility 与
    # volatility_model.load_forecast。移出前审核: VOLF_20 控制后 5D t -16.2 / -13.3 / -7.4, VOLF_5 / VOLF_1 与它秩相关 0.99 / 0.96。
    # liquidity
    FactorRecipe("SKEW_VOL_20", "SKEW_VOL_20", family="liquidity", sign=-1, horizon="5D",
                 note="控制后 5D t -6.9 / -4.4 / -4.2, 分年同号 8/12 (勉强), IC 只有 -0.008; 与其他因子 |ρ| < 0.6, "
                      "按含义 (成交量分布) 归流动性", evidence=_A),
    # intraday_volume
    FactorRecipe("extreme_follow_corr_ma20", "extreme_follow_corr", transform="ma20", family="intraday_volume", sign=-1,
                 horizon="20D", note="控制后 5D t -17.7 / -13.3 / -7.8, 20D t -11.9, 12/12 年同号; 原值约 3/4 是换手 / RV", evidence=_A),
    FactorRecipe("extreme_follow_corr_ex_ma20", "extreme_follow_corr_ex", transform="ma20", family="intraday_volume", sign=-1,
                 horizon="20D", status="rejected",
                 note="重复: 与 extreme_follow_corr_ma20 秩相关 0.95, 控制后 t -16.9 略低; 剔集合竞价分钟没有区别", evidence=_A),
    # chip
    FactorRecipe("cyq_width_70", "cyq_width_70", family="chip", sign=+1, horizon="5D",
                 note="控制后 5D t +4.7 / +3.9 / +3.4, 11/12 年同号; 尾部因子, IC 只有 0.012, 多头 D10 年化超额 +7.2% —— 按多头端看, 别按 rank IC 筛",
                 evidence=_A),
    FactorRecipe("cyq_dens_05", "cyq_dens_05", family="chip", sign=+1, horizon="5D", status="rejected",
                 note="原值控制后 5D t +0.6, 分年同号 5/12: 必须再控筹码宽度 / 亏损比 / 短期收益才有信息, 用 cyq_dens_05_ctrl", evidence=_A),
    FactorRecipe("cyq_dens_05_ctrl", "cyq_dens_05", family="chip", sign=+1, horizon="5D",
                 controls=("rank:cyq_width_70", "rank:cplr", "rank:ROC_5", "rank:ROC_20"),
                 note="控制后 5D t +11.4 / +8.0 / +2.8, 12/12 年同号; alpha 在空头端 (D1 年化 -14.5%, D10 ≈ 0), 适合当剔除项 (research/chip_sr)",
                 evidence=_A),
    FactorRecipe("cyq_disp_dens_05_ctrl", "cyq_disp_dens_05", family="chip", sign=+1, horizon="5D",
                 controls=("rank:cyq_disp_width_70", "rank:cyq_disp_winner_rate", "rank:cplr", "rank:ROC_5", "rank:ROC_20"),
                 note="处置调整筹码版 (dataset/base/cyq_disp, λ=10), 比 cyq_dens_05_ctrl 多控获利比例 (不控时两版差 t 1.1, 不显著); "
                      "本配方 5D IC 0.0222 (t 17.6) / 0.0178 (t 11.9) / 0.0081 (t 4.1), 比 cyq_dens_05_ctrl 高 +0.0026 (t 2.4, 8/12 年) / "
                      "+0.0017 (t 1.3) / 0; 两版配方 z 再各自对获利比例中性化后同口径比: 全A +0.0045 (t 4.0, 10/12 年), CSI_1000 +0.0045 (t 3.4); "
                      "多头端 D10 年化 +3.7% (cyq 版 +0.1%), 与 cyq_dens_05_ctrl 秩相关 0.64。"
                      "尚未过目录审核口径 (控 RV_intraday + 20 日换手)",
                 evidence="research/disposition (2026-11-15), a_prod_check.py / a_prod_check2.py"),
    # beta
    FactorRecipe("BETA_250", "BETA_250", family="beta", role="risk", sign=0, horizon="20D", status="rejected",
                 note="原始 5D t -2.6, 控制后 +2.4 / +2.1 / +0.8 (翻号), 分年同号 9/12; 倒 U 形、逐年随市场翻号, 只作风险暴露 / 控制变量",
                 evidence=_A),
]
RECIPES += _NEW

# ---- 2026-11-14 SER_N 入库 (research/regime/er_factor.py → research/catalog_audit/ser_check.py) ----
# SER 原值 ≈ 动量 (与 ROC 秩相关 0.94+), 信息在控同窗口涨跌幅之后, 所以配方里控 rank:ROC_N; 再加 rank|收益| 反而更弱。
# 三个窗口彼此秩相关 ≤ 0.38, 与目录里其他配方 |ρ| ≤ 0.13; 两端都跑输 (倒 U), 正 IC 主要来自最低档更差。
_SER_NOTE = {
    10: "控制后 5D t +5.6 / +4.9 / +3.5, 20D t +8.8 / +7.1 / +5.9; 全A 5D Q1 / Q10 超额 −9.0% / −8.0% (倒 U)",
    20: "控制后 5D t +5.2 / +4.6 / +3.4, 20D t +8.2 / +6.7 / +4.1; 全A 5D Q1 / Q10 超额 −8.3% / −8.4% (倒 U); "
        "研究版进 13 因子组合 / 当剔除都无净提升 (research/regime/er_incremental.py, er_veto.py)",
    60: "控制后 5D t +6.7 / +4.5 / +2.6, 20D t +7.4 / +5.4 / +3.3, 全A 12/12 年同号; 未控制时只有 +2.2, 沪深300 弱",
}
_PATH: List[FactorRecipe] = [
    FactorRecipe(f"SER_{w}_resid", f"SER_{w}", controls=(f"rank:ROC_{w}",), family="path", sign=+1, horizon="20D",
                 note=_SER_NOTE[w], evidence=_A)
    for w in (10, 20, 60)
]
RECIPES += _PATH

# ---- 2026-11-14 SSR_N 入库 (research/payoff_ratio: 盈亏比研究里唯一稳健存活的高频版) ----
# SSR = log(5 分钟上行半方差 / 下行半方差), 值越大后续越弱; alpha 在高端, 当否决用。
# 审核口径 (控 rank RV_intraday + rank TURN20) 5D t 依次为 全A / 中证1000 / 沪深300; "目录全控" = 另控目录全部 candidate (research/payoff_ratio/check.py)
_SSR_NOTE = {
    10: "控制后 5D t −15.0 / −11.8 / −6.4, 全A 12/12 年同号; 全A 5D Q1 / Q10 超额 +3.4% / −20.7%; 目录全控 t −12.2; "
        "与 REV_daily_10 ρ 0.71 (最高)",
    20: "控制后 5D t −15.6 / −12.5 / −8.5, 全A 12/12 年同号; 全A 5D Q1 / Q10 超额 +4.1% / −18.0%; 目录全控 t −11.8 (残差倒 U); "
        "与 ROC_20 ρ 0.54 (最高)",
    60: "控制后 5D t −15.0 / −12.2 / −9.1, 三个池都 12/12 年同号; 全A 5D Q1 / Q10 超额 +5.3% / −10.4%; 目录全控 t −11.4; "
        "与 ROC_60 ρ 0.39 (最高)",
}
_ASYM: List[FactorRecipe] = [
    FactorRecipe(f"SSR_{w}", f"SSR_{w}", family="asymmetry", sign=-1, horizon="5D", note=_SSR_NOTE[w],
                 evidence="research/payoff_ratio (报告 https://claude.ai/artifact/XmgSYhJMxKdkiWZH9Re9cL); audit_ssr.py")
    for w in (10, 20, 60)
]
RECIPES += _ASYM

# ---- 2026-11-16 APB 入库 (研报 "买卖压力" 均价偏差复现, research/apb; 审核 research/apb/audit_apb.py) ----
# APB = ln(vwap 等权均值 / 量加权均价), >0 = 低价位成交多 (买压大) → 后续强。研报原版月度: APB_1m ≈ APB_20,
# APB_5d ≈ APB_5 的 20 日均值, APB_1d ≈ APB_intraday 的 20 日均值。
_APB_NOTE = {
    "APB_20": "控制后 5D t +7.1 / +5.8 / +3.4, 20D t +4.9 / +4.4 / +4.7, 全A 11/12 年同号; 全A 5D Q1 / Q10 超额 −11.9% / +4.0%; "
              "与 CORR_close_turnover_10 ρ −0.41 (最高); 与 APB_5_ma20 ρ 0.73, 同类里较弱",
    "APB_5_ma20": "控制后 5D t +10.7 / +8.9 / +6.6, 20D t +7.5 / +6.6 / +6.9, 全A 12/12 年同号; 全A 5D Q1 / Q10 超额 −11.7% / +5.9%; "
                  "与 SSR_20 ρ −0.52 (最高); 研报月度全A 中性化 IC 2016–19 9.5% → 2020– 8.1%; "
                  "对 5 因子推荐组合 2021 后无增量 (research/apb/apb_combo*.py)",
    "APB_intraday_ma20": "控制后 5D t +15.2 / +11.8 / +10.4, 全A 12/12 年同号; 全A 5D Q1 / Q10 超额 −13.4% / −2.1% (只有空头端, 高端倒 U); "
                         "与其他配方 |ρ| ≤ 0.29; 但月度 IC 2016–19 7.2% → 2020– 2.8%, 2020 后多空 ≈ 0, 衰减明显",
}
_PRESSURE: List[FactorRecipe] = [
    FactorRecipe("APB_20", "APB_20", family="pressure", sign=+1, horizon="20D", note=_APB_NOTE["APB_20"],
                 evidence="research/apb"),
    FactorRecipe("APB_5_ma20", "APB_5", transform="ma20", family="pressure", sign=+1, horizon="20D",
                 note=_APB_NOTE["APB_5_ma20"], evidence="research/apb"),
    FactorRecipe("APB_intraday_ma20", "APB_intraday", transform="ma20", family="pressure", sign=+1, horizon="20D",
                 note=_APB_NOTE["APB_intraday_ma20"], evidence="research/apb"),
]
RECIPES += _PRESSURE

# ---- 2026-11-26 日内跳跃上涨入库 (research/jump_sell; 指标 factors_1min "日内跳跃上涨" + factors_daily JF20 / JUMP_VOLCONC_20) ----
# 数字: 全A 2016-01 .. 2026-11-04, open2close; "市值行业" = 只控 lnmv + 申万一级; "全控" = 另控 RV_intraday / TURN20 / ret1 /
# AMT_REL20 / ROC_5 / ROC_20 / intraday_max10 / SSR_20 / kpath / convexity / SER_10 / REV_daily_10 / CLV20 (research/jump_sell/analyze2.py ctrl)
_JUMP: List[FactorRecipe] = [
    FactorRecipe("JF20", "JF20", family="jump", sign=-1, horizon="5D",
                 note="市值行业 5D IC −0.056 (t −19.5), 中证1000 −0.052, 11/11 年同号, alpha 在高端 (D10 −11.8%/年); "
                      "全控+波峰/偏度/拥挤/APB/MAX20 后 −0.0096 (t −8.9); 本质是跳得多 = 彩票 / 注意力",
                 evidence="research/jump_sell (结论.md, supp.py, analyze2.py)"),
    FactorRecipe("JUMP_VOLCONC_20", "JUMP_VOLCONC_20", family="jump", sign=+1, horizon="5D",
                 note="市值行业 5D IC +0.023 (t 8.3), 中证1000 +0.021 (11/11 年), 十分位单调 0.99, D1 / D10 −2.5% / +5.7%/年; "
                      "全控 +0.0069 (t 5.0); 2017–18 ≈0, 多空收益主要在 2021 后; 覆盖约 46% (20 日内 ≥3 个有效跳跃日)",
                 evidence="research/jump_sell (结论.md v2, analyze2.py, view2.py)"),
]
RECIPES += _JUMP

# ---- 2026-12-05 日内 5 分钟上跳 (research/jump_mom; 指标 factors_1min jump_up_5m + factors_daily JU_20) ----
# 全A 2016-01 .. 2026-12, open2open; IS = 2016–2020, OOS = 2021–; "全控" = 另控 秩(TURN20, RV_intraday, ROC_20, kpath_illiq,
# cyq_width_70, XUPR_120, SER_10, MAX_20, 隔夜 20 日累加, JF20, intraday_max10) (research/jump_mom/supp.py)
_JUMP += [
    FactorRecipe("JU_20", "JU_20", family="jump", sign=-1, horizon="20D",
                 note="市值行业 20D IC IS −0.108 / OOS −0.082 (t −11.9), 小票池 −0.084, 中证1000 同向; 全控 OOS −0.017 (t −7.1); "
                      "收益主要在高端 (D10 OOS −16%/年), 低端全控后 +2~3%/年 → 适合否决; 与 JF20 ρ 0.67, MAX_20 0.47; "
                      "下跳 (未入库) 反而延续",
                 evidence="research/jump_mom (README, analyze.py, supp.py)"),
]
RECIPES += _JUMP[-1:]

# ---- 2026-12-07 离 20 日高点的 ATR 距离 (research/dip_swing; 指标 factors_daily DD_ATR_20) ----
# 全A 2016-01 .. 2026-10, t+1 开盘买 open→open; IS = 2016–2020, OOS = 2021–; 逐日截面回归, 申万一级内去均值;
# "全控" = 另控 lnmv / ROC_5 / ROC_20 / REV_daily_10 / MAX_20 / intraday_max10 / TURN_20 / RV_intraday 的秩 (near_high_ctrl.py)
RECIPES += [
    FactorRecipe("DD_ATR_20", "DD_ATR_20", family="momentum", sign=+1, horizon="5D",
                 note="非线性, 主要看低端: < 0.5 (贴着 20 日新高, 约 7.5%) 全控后 5D −61~−76bp / 20D −88~−112bp (t −8~−12, IS/OOS 一致, "
                      "全A 与 SMALL 池同向); 0.5 以上基本平; 适合当买入否决 / 非线性模型特征。集中在热门高换手票, "
                      "quiet_small (V3 Top-30) 名单内不跑输, 当其进场否决无增量; 低吸 (趋势池回撤 1.5–2.5 ATR 买) 对安慰剂无 alpha",
                 evidence="research/dip_swing (output/结论.md, near_high_ctrl.py, qs_sim.py)"),
]

# ---- 2026-12-01 聪明价格冲击入库 (研报复现 research/smart_impact 的 Q_abs; 审核 research/smart_impact/audit_smart.py) ----
# Q = 价格冲击大的成交的均价 / 全部均价 (10 日), 高 = 这些成交集中在相对高价 → 后续弱。原研报月度持有。
_SMART_NOTE = (
    "控制后 5D t −14.9 / −11.3 / −7.5, 20D t −10.5 / −9.9 / −7.9, 全A 12/12 年同号; 全A 5D Q1 / Q10 超额 +3.1% / −15.0% (主要在空头端); "
    "与 APB_5_ma20 ρ −0.38 (最高); 月度多空夏普 2016–19 3.7 → 2020– 1.5, 多头月换手 86%, D1 扣费后全A +0.14%/月、中证1000 / 沪深300 ≈ 0; "
    "全控 (换手 / 波动 / ROC / APB_5 / 5 因子原值的秩) 后全A 20D IC −0.015 (t −8.4), 此时二次筛选看不到增益; 未测组合增量")
_SMART: List[FactorRecipe] = [
    FactorRecipe("smart_impact_10", "smart_impact_10", family="pressure", sign=-1, horizon="20D",
                 note=_SMART_NOTE, evidence="research/smart_impact"),
]
RECIPES += _SMART

# ---- 2026-12-03 深度量价因子入库 (research/deep_factor; 指标 factors_daily "市场是否买账" + factors_1min "申万一级行业残差路径形状") ----
# 数字: 全A 2016-01 .. 2026-11, open2open, 因子先转秩; "市值行业" = 只控 lnmv + 申万一级; "全控" = 另控 秩(RV_intraday, TURN20, ROC_5, ROC_20)
# + 同类已知因子; "+5因子" = 再控 kpath_illiq / SSR_20 / SER_10 原值的秩 (README §2–§4)。与 catalog_audit 尺子不完全相同。
_DEEP: List[FactorRecipe] = [
    FactorRecipe("ACC_cond_20", "ACC_cond_20", family="acceptance", sign=-1, horizon="20D",
                 note="放量日平均超额 − 缩量日平均超额; 20D IC 市值行业 −0.074 (t −16.7) → 全控 −0.032 → +量价相关类 −0.023 → +5因子 −0.019 (t −9.8, "
                      "2021 后 t −6.3), 11/11 年同号; 中证1000 +5因子 t −6.0, 沪深300 市值行业 20D t −6.0; 两条腿互控后各自 ≈0, 信息在差值 "
                      "(同 cond_mom 安静上涨延续); 十分位 D1 +2.2 / D2 +5.8 / D10 −13.2%/年, 空头端为主",
                 evidence="research/deep_factor (acc_check.py, README §2)"),
    FactorRecipe("FACC_corr_20", "FACC_corr_20", family="acceptance", sign=-1, horizon="20D",
                 note="20 日 corr(大单净流入率秩, 收益秩); 20D IC 市值行业 −0.059 (t −13.0) → 全控 −0.023 → +5因子 −0.012 (t −4.9), 控 ACC_cond_20 后仍 t −5.0; "
                      "十分位较单调 D1 +5.2 / D10 −8.2%/年; 中证1000 +5因子 t −3.6",
                 evidence="research/deep_factor (README §2)"),
    FactorRecipe("ER_ind_ma20", "ER_ind", transform="ma20", family="intraday_shape", sign=-1, horizon="20D",
                 note="申万一级行业残差路径效率的 20 日均值; 20D IC 市值行业 −0.069 (t −10.3) → 全控 −0.024 (t −5.6) → +5因子与另外三个入围 −0.011 (t −3.1; 中证1000 −4.2); "
                      "逐层归因: 去行业 > 去市场 > 原始路径, 平滑 > 日值, 控 |残差收益| 与残差 RV 后仍 t −5.2; 主要来自日内相对行业单边上涨; "
                      "十分位单调, D1 +5.7 / D10 −11.5%/年 (多头端也有); 研究版均值 min_periods 15, 配方 ma20 是 12",
                 evidence="research/deep_factor (final_check.py, README §3)"),
    FactorRecipe("CQ_ind", "CQ_ind", family="intraday_shape", sign=-1, horizon="5D",
                 note="行业残差路径收盘分位 (日值); 对原始收盘分位 intraday_close_quantile 有增量 (全控 5D t −11.5), 20D 弱, 平滑无用, 一两天寿命; "
                      "5D D10 −18%/年 (空头端); 与 intraday_convexity ρ 0.30",
                 evidence="research/deep_factor (attrib, README §3)"),
]
RECIPES += _DEEP

# ---- 2026-12-03 小单净流入入库 (research/deep_factor 多头端第三轮; 数字口径见 README "多头端" 与 "回测曲线") ----
_MF: List[FactorRecipe] = [
    FactorRecipe("MF_SM_20", "MF_SM_20", family="moneyflow", sign=-1, horizon="20D",
                 note="小单净流入率 20 日均值, 负向; 多头端因子 (按最高档看, 别按 IC 筛): 只控市值行业时流出最多 10% 只有 +2.1% / +2.8%/年 "
                      "(被高换手 / 近期涨幅盖住), 再控 换手 / 波动 / ROC_20 / kpath / cyq_width_70 后 +6.2% (t 4.5) / +6.9% (t 3.9), "
                      "控 NB_20 后更强; 5 因子前 30% 里再取前 1/3 扣费年化 +6.1% / +8.3% (同票数 5 因子前 10% 为 +3.1% / +3.4%), 2021 后 +3.2% / +3.9%",
                 evidence="research/deep_factor (size_compute.py, long_eval.py size, curves.py)"),
]
RECIPES += _MF

# ---- 2026-12-04 大单 × 低换手入库 (research/longside_pv: 七批多头端挖掘里唯一两池全控 / 2021 后都站得住的; 交互用配方的 interact 字段) ----
_MF_LG: List[FactorRecipe] = [
    FactorRecipe("MF_LG_60_x_lowturn", "MF_LG_60", interact=("-TURN_20",), family="moneyflow", sign=+1, horizon="20D",
                 note="秩(大单 60 日净流入) × 秩(低换手), 池内取分位后再市值行业中性化; 多头端因子 (按最高档看): 全A / 中证1000 只控市值行业最高 10% "
                      "20D +7.9% (t 5.2) / +5.8% (t 3.1), 扣费 +6.3% / +4.1%; 再控 换手 / 波动 / ROC_20 / kpath / cyq_width_70 后 +6.4% (t 4.2) / +5.8% (t 3.3), "
                      "扣费 +4.4% / +3.8%, 2021 后 +3.3% / +3.6% (t≈1.5); 换手 0.44; 与 kpath ρ 0.16、TURN_20 −0.68; 乘积比等权相加略好 (8 组 6 组); "
                      "配方复现 (research/longside_pv/verify_recipe.py): 全A 最高档 +7.93% (t 5.22) 扣费 +6.33%, 中证1000 +5.80% (t 3.06) 扣费 +4.12%, 与研究一致; "
                      "对变换形式敏感: 乘积不再取分位直接中性化时全A t 掉到 2.9 (interact 已固定为再取分位)",
                 evidence="research/longside_pv (make_b7.py, robust.py, README)"),
    FactorRecipe("MF_LG_60", "MF_LG_60", family="moneyflow", sign=+1, horizon="20D",
                 note="大单 (不含特大单) 60 日净流入率; 单独用: 只控市值行业最高档扣费 +1.7% / +0.8%, 全控后 +4.1% (t 3.1) / +6.0% (t 3.5); 主要用法见 MF_LG_60_x_lowturn",
                 evidence="research/deep_factor (size_compute.py), research/longside_pv"),
    FactorRecipe("TURN_20", "TURN_20", family="liquidity", sign=-1, horizon="20D", role="descriptor",
                 note="20 行自由流通换手均值 (原值); 控制变量 / 交互伙伴用; 低换手本身的多头端已由 kpath_illiq_log 代表",
                 evidence="research/deep_factor TURN20 同口径"),
]
RECIPES += _MF_LG

# ---- 2026-12-05 成交额 / 自由流通比例入库 (research/amt20; 数字: 2016-01 .. 2026-12-04, open2open, 20D;
# "市值行业" = 只控 ln 流通市值 + 申万一级; 逐层加控为先转秩的秩回归) ----
_AMT: List[FactorRecipe] = [
    FactorRecipe("AMT_20_log", "AMT_20", transform="log", family="liquidity", sign=-1, horizon="20D",
                 note="市值行业 20D IC 全A −0.102 (t −12.3) / 中证1000 −0.097 (t −11.3) / 沪深300 −0.030 (t −3.5), 全A / 中证1000 11/11 年同号; "
                      "全A D1 +7.1% / D10 −19.6%/年 (同口径 TURN20 D1 只有 +4.2%); 不中性化也单调 (D1 +11.4% / D10 −12.2%); "
                      "≈ 0.85·lnmv + 1.0·lnTURN20 (截面 R² 0.88), 控市值后 = 换手 + 自由流通比例; 与 kpath_illiq ρ −0.84、TURN_20 0.44; "
                      "+换手 −0.043 (t −9.1) / −0.026; +kpath/拥挤 −0.014 / −0.005; +5因子 −0.015 (t −4.6) / −0.005 (t −1.8); "
                      "与 kpath 互控两边都有残差, kpath 更强 (+0.049 t 10 vs −0.042 t −7); 5 日窗口更强、60 日更弱",
                 evidence="research/amt20 (README.md, evaluate.py)"),
    FactorRecipe("FREE_FLOAT_RATIO_log", "FREE_FLOAT_RATIO", transform="log", family="liquidity", sign=-1, horizon="20D",
                 note="自由流通股 / 流通股, 低 = 锁定筹码多; 市值行业 20D IC 全A −0.030 (t −6.0) / 中证1000 −0.028 (t −5.7), 10/11 年同号, "
                      "2021 后 −0.040 (t −6.5); 全A D1 +7.6% / D10 −5.7%/年 (多头端); 与 lnmv ρ −0.42, 控换手后不变 (−0.029); "
                      "是 AMT_20 控换手后残差的一部分 (中证1000 −0.026 → −0.010)",
                 evidence="research/amt20 (README.md, evaluate.py decomp)"),
]
RECIPES += _AMT

# ---- 2026-12-05 冷门 × 稳步跑赢入库 (research/quiet_small/s0 九批多头端挖掘; 数字: 2016-01 .. 2026-12-04, open2open, 20D,
# Top-50 等权每 20 日调仓 / 20 相位平均 / 扣 0.3% × 换手; 样本外 = 2021-01 起; 小票池 = 非沪深300/中证500、20 日均额 ≥ 2000 万、上市 ≥ 250 日) ----
_XUPR: List[FactorRecipe] = [
    FactorRecipe("kpath_x_XUPR_120", "kpath_illiq", blend=("XUPR_120",), winsorize="none", family="liquidity", sign=+1, horizon="20D",
                 note="z(kpath 市值行业残差) + z(XUPR_120 市值行业残差) 等权: 没人关注但一天天稳步跑赢市场; 多头端因子 (按最高档 / Top-K 看)。"
                      "Top-50 扣费: 小票池年化 14.6% (池等权 4.0%), 超额 9.0% (t 4.9), 样本外 +6.3% (t 2.2), 成本 0.5% 时 +4.7% (t 1.6); "
                      "指数外小票 17.9%, 样本外 +7.8% (t 2.9); 全A 14.8%, 样本外 +10.4% (t 4.0); 中证1000 无增量 (8.0% / +3.7%, kpath 单独 +5.2%); "
                      "回撤 −35.6% (kpath 单独 −40%); K = 20/30/100 结论相同。比 kpath + 120 日超额收益 / 夏普 / MOM_120_20 都好, "
                      "扣半个动量幅度后几乎不变 → 跑赢的频率本身有信息。半样本外 (组合在看过成分样本外后搭的), 等权不调参。"
                      "必须用 blend (先各自中性化再加): interact 分位乘积版小票池样本外只有 +2.9%、全A +3.7% (recipe_check.py)",
                 evidence="research/quiet_small/s0 (portfolio3.py, final_check.py, recipe_check.py, README); "
                          "报告 https://claude.ai/artifact/Ha96ZX87wE8c1aLJYCMwGp"),
    FactorRecipe("XUPR_120", "XUPR_120", family="momentum", sign=+1, horizon="20D", role="descriptor",
                 note="120 日跑赢全A等权的天数占比; 单独做多是反的 (小票池 Top-50 年化超额 −6.8% t −2.9: 跑赢频率高 = 热动量, 小票里反转); "
                      "控 RET_5/20 / ROC_60 / RET_120 / MOM_250_20 / XRET_120 + 偏度 / MAX 后 20D 最高档毛超额 3.5% (t 4.1), 样本外 3.0% (t 2.4); "
                      "主要用法见 kpath_x_XUPR_120",
                 evidence="research/quiet_small/s0 (robust2.py, xupr_check.py)"),
]
RECIPES += _XUPR

_BY_NAME: Dict[str, FactorRecipe] = {}
for _r in RECIPES:
    if _r.name in _BY_NAME:
        raise ValueError(f"因子目录里有重名配方: {_r.name}")
    if _r.family not in FAMILIES:
        raise ValueError(f"{_r.name}: family={_r.family!r} 不在 FAMILIES 里")
    _BY_NAME[_r.name] = _r

# 2026-11-05 研究回测 (research/factor_eval) 合成用的 13 个, 顺序同 output/combo/selected.json。
# 只是那次研究的入选集合, 不是在用的组合。
COMBO13: Sequence[str] = (
    "vol_peak_count_1000", "CORR_close_turnover_10", "kpath_illiq_log", "intraday_close_quantile_tsz20", "CROWD_AMT_5_250",
    "RV_intraday", "intraday_corr_close_vol", "REV_daily_10", "ROC_20_log", "ROC_60_log", "intraday_skew_close",
    "intraday_convexity", "RSRS_20",
)
assert all(n in _BY_NAME for n in COMBO13)


def get(name: str) -> FactorRecipe:
    if name not in _BY_NAME:
        raise KeyError(f"因子目录里没有 {name!r}; 已有: {sorted(_BY_NAME)}")
    return _BY_NAME[name]

# ---- 2026-12-09 高频波动的波动 (research/hf_volvol; 指标 factors_1min intraday_vol_sd / intraday_amp_sd + factors_daily HFVV_*_20) ----
# 全A 2016-01 .. 2026-11, open2open; "市值行业" = 只控 lnmv + 申万一级; "全控" = 另控 秩(日成交量 CV, TURN20, RV_intraday, ROC_20,
# 20 日日收益 std, SKEW_VOL_20) (research/hf_volvol/evaluate.py control)
_HFVV: List[FactorRecipe] = [
    FactorRecipe("HFVV_VOL_20", "HFVV_VOL_20", family="intraday_volume", sign=-1, horizon="20D",
                 note="市值行业 20D IC −0.062 (t −17.7), 11/11 年同号, 中证1000 −0.059, 沪深300 2021 后失效; 月频多空 1.28%/月 夏普 2.2, "
                      "D1 扣 0.3% 后 +0.19%/月, 收益大头在空头端; 与日成交量 CV ρ 0.82 且包含它 (CV 控它后 IC≈0); 全控 −0.020 (t −8.3), "
                      "2021 后 −0.009 (t −3.2); 未测组合增量",
                 evidence="research/hf_volvol"),
    FactorRecipe("HFVV_AMP_20", "HFVV_AMP_20", family="intraday_volume", sign=-1, horizon="20D",
                 note="分钟振幅版: 市值行业 20D IC −0.069 (t −19.6), 11/11 年同号, 2021 后不衰减; 月频 D1 +0.56%/月 (2021 后 +0.73%), "
                      "与 VOL 版 ρ 0.60; 全控 −0.031 (t −12.5), 2021 后 −0.025 (t −7.1); 未测组合增量",
                 evidence="research/hf_volvol"),
]
RECIPES += _HFVV


def by_status(status: str) -> List[FactorRecipe]:
    return [r for r in RECIPES if r.status == status]


def by_family(family: str, status: str = None) -> List[FactorRecipe]:
    """某个类别的配方; status 给了就再按状态筛。"""
    if family not in FAMILIES:
        raise KeyError(f"未知类别 {family!r}, 可选 {sorted(FAMILIES)}")
    return [r for r in RECIPES if r.family == family and (status is None or r.status == status)]


def table():
    """目录一览 (DataFrame): 类别 / 名字 / 指标 / 变换 / 方向 / 周期 / 状态 / 备注, 按类别排。"""
    import pandas as pd
    order = {f: i for i, f in enumerate(FAMILIES)}
    df = pd.DataFrame([{"family": r.family, "name": r.name, "source": r.source, "transform": r.transform, "sign": r.sign,
                        "horizon": r.horizon, "role": r.role, "status": r.status, "note": r.note} for r in RECIPES])
    return df.sort_values("family", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
