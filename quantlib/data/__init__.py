"""
数据层 (quantlib.data): 所有跟"数据从哪来、存哪、怎么读"有关的代码都在这里
==========================================================================

按 dataset/ 的四层组织 (目录树见 paths.py):

    paths.py   唯一的路径出处
    store/     分片存储引擎 (sharded) + 读数入口 (readers, 含原始分片读取)
    raw/       L0: tushare 抓数 (fetch, tushare_api)
    base/      L1: 复权行情 adj_bar (bar) + 筹码分布 (cyq, cyq_perf) + 指数池 / 申万行业 (membership)
    feature/   L2: 因子注册表、因子定义、输入数据源、因子入库 (updater)
    labels.py  L3: ExecutionSpec 定义的前瞻收益 (默认现算)

日常读数直接从这里拿:

    from quantlib.data import load_adj_bar, load_etf, load_factors, load_futures, load_index, load_options, trading_calendar
    px  = load_adj_bar("20240101", columns=["adj_close", "adj_vwap"])
    fac = load_factors(["ROC_5", "RV"], "20240101")                  # 按名字自动找层 (label 不落库, 见 quantlib.data.labels)
    mkt = load_index("CSI_ALL", "20240101")                          # 指数日线 (CSI_ALL/HS_300/SSE_COMP/CHINEXT/STAR_50/CSI_1000/SSE_50/CSI_500)
    fut = load_futures("20240101", products="IM")                    # 股指期货 IF/IH/IC/IM (table= bar/holding/mapping/basic)
    opt = load_options("20240101", products="510050.SH")             # 沪深 ETF 期权 (table= bar/basic; contract_cols= 并合约信息)
    etf = load_etf("510050.SH", "20240101")                          # 期权标的 ETF 日线 (不复权)
    df  = compute_factor_io(my_fn, "20240101", "20240331", columns=["close", "vol"])  # 1min 逐日 apply, 不落库
    cyq = load_cyq("20261030", "20261030")                           # 筹码分布长表 [asset, date, price, chip]
    perf = load_cyq_perf("20240101", columns=["winner_rate", "conc_90"])  # 筹码汇总, 一票一天一行
    sr = load_cyq_perf("20240101", columns=["res_price", "res_mass", "sup_price", "sup_mass"])  # 筹码峰压力/支撑位
"""
from quantlib.data.feature.updater import compute_factor_io
from quantlib.data.store import (
    load_adj_bar, load_etf, load_factor, load_factors, load_futures, load_index, load_options, trading_calendar,
)
from quantlib.data.base.cyq import load_cyq
from quantlib.data.base.cyq_perf import load_cyq_perf

__all__ = ["compute_factor_io", "load_adj_bar", "load_cyq", "load_cyq_perf", "load_factor", "load_factors",
           "load_etf", "load_futures", "load_index", "load_options", "trading_calendar"]
