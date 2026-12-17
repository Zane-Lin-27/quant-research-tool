"""
数据集路径常量 (唯一出处)
=========================

所有落盘位置集中在这里, 抓数 / 存储 / 因子 / label 各层都从这里取, 不再各自写字面量。
本模块不 import 任何 quantlib 子模块, 谁都能放心依赖它 (不会形成循环 import)。

DATASET_ROOT 由本文件位置推出 (<项目根>/dataset 的绝对路径), 从任何 cwd 运行都能找到数据;
2026-10-21 之前是相对路径 "dataset", 要求运行时 cwd 在项目根。

    dataset/
      raw/                         L0 tushare / 外部数据原样落盘
        equity/{bar, ratio, st, suspend, leverage, moneyflow,
                top_list, dc_groups_member, dc_groups_perf, 1min}/<yyyymmdd>.parquet.gzip
        equity/pool/{All/assets.parquet.gzip, HS_300, CSI_500, CSI_1000}
        equity/pool/SW/{classify, member}.parquet.gzip
                                     申万行业分类表 + 成分区间表 (in_date/out_date), 全量快照每日覆盖
        equity/namechange/namechange.parquet.gzip   证券简称变更全量快照 (回补 2016-08-09 前的 ST)
        equity/adjfactor_repairs.parquet.gzip       adj_factor 断点修补记录 (旧值/新值; 2026-10-31 那批改的是当时的
                                                    raw adjfactor 分片, 之后的改的是 adj_bar)
        index/{CSI_ALL, HS_300, SSE_COMP, CHINEXT, STAR_50, CSI_1000, SSE_50, CSI_500}/<yyyymmdd>.parquet.gzip
                                     指数日线 (index_daily), 一天一行; 名字 → 代码见 INDEX_CODES
        futures/{bar, holding, mapping}/<yyyymmdd>.parquet.gzip   中金所股指期货 IF/IH/IC/IM (FUT_PRODUCTS):
                                     日线 (具体合约 + 连续合约) / 会员持仓排名 / 连续合约 → 具体合约映射
        futures/basic.parquet.gzip   股指期货合约信息全量快照 (含已到期, 每日覆盖)
        options/bar/<yyyymmdd>.parquet.gzip   沪深交易所 ETF 期权日线 (标的见 OPT_UNDERLYINGS; 中金所股指期权不收)
        options/basic.parquet.gzip   ETF 期权合约信息全量快照 (标的 opt_code / 行权价 / 认购认沽 / 到期日)
        etf/<yyyymmdd>.parquet.gzip  期权标的 ETF 日线 (fund_daily, 不复权), 一天一个分片含 OPT_UNDERLYINGS 全部 (行权价 / 认购认沽 / 到期日)
        economy/{shibor, us_tb_real_rate}
      base/                        L1 由 raw 派生、各层共享的事实表 (分片平铺, 无 data/ 子目录)
        adj_bar/{_manifest.json, <yyyymmdd>.parquet.gzip}       复权行情面板 (bar × adj_factor + ratio 常用指标);
                                     adj_factor 只存这里 (raw/equity/adjfactor 2026-11-21 退役), 增量时当场从 tushare 抓
        delete_flag/{_manifest.json, <yyyymmdd>.parquet.gzip}   可交易过滤掩码 (tag=filter 的因子)
        cyq/{_manifest.json, <yyyymmdd>.parquet.gzip}           筹码分布长表 [asset, date, price, chip] (350 日窗口)
        cyq_perf/{_manifest.json, <yyyymmdd>.parquet.gzip}      筹码汇总 (获利比例/成本分位/集中度/压力支撑峰), 由 cyq 派生
        cyq_disp/{_manifest.json, _state.npz, <yyyymmdd>.parquet.gzip}  处置调整筹码 (卖出按浮盈加权, 无窗口连续递推), 格式同 cyq
        intraday_px/{_manifest.json, <yyyymmdd>.parquet.gzip}   上午执行时点价 (由 1min 派生, **不复权**, 2012-01-04 起);
                                     load_adj_bar(columns=["adj_p1000", ...]) 读时乘 adj_bar 的 adj_factor
      feature/                     L2 raw 因子值 (tag 不是 label/filter 的因子)
        _registry.json
        <name>/{_manifest.json, data/}
      label/                       L3 前瞻收益 —— 2026-11-21 退役, 不再落库: 一律由 quantlib.data.labels 从
                                     adj_bar 现算 (旧名 close2open_5 等仍可用, 见 LABEL_ALIASES)。层的定义
                                     (tag=label → 此目录) 保留, 目前为空
      model/                       模型输出 (不是指标, 不进 feature / 注册表, 由各模型包自己写、自己读)
        volatility/VOLF_{1,5,20}/{_manifest.json, coefs.csv, data/}   波动率预测 (volatility_model.forecast)
      cache/                       可丢弃的派生缓存, 不属于四层事实数据
        factor/<股票池>/<配方名>__<键>.{parquet, json}   因子配方的物化结果 + 血缘 (quantlib.factor.materialize)

因子类目录 (FactorStore) 落在哪一层由 FactorMeta.tags 决定, 见 factor_root_for();
读数时按名字在三层里找, 见 locate_factor_root()。2026-10-17 从旧布局
(dataset/equity/..., dataset/factor/...) 整体 mv 过来, 数值未动; 旧相对路径到新路径的
对照见 LEGACY_DIRS / legacy_path()。
"""
from __future__ import annotations

import os
from typing import Iterable, Optional, Tuple

# 日度分片的文件名规则: <yyyymmdd>.parquet.gzip (raw / base / feature / label 四层通用, 只此一处定义)
SHARD_SUFFIX = ".parquet.gzip"


def day_key(value) -> str:
    """任意日期写法 → 分片日期键 yyyymmdd.

    认 "20240102" / "2024-01-02" / 20240102 (int) / datetime.date / pd.Timestamp / np.datetime64。
    各层按区间筛分片都是拿这个键做字符串比较, 入口统一过这一道, 传 Timestamp 或 int 不再报错。
    """
    if isinstance(value, str):
        return value.replace("-", "").replace("/", "")[:8]
    if isinstance(value, int):                       # 20240102; bool 不算
        return f"{value:08d}"
    if hasattr(value, "strftime"):                   # date / datetime / pd.Timestamp
        return value.strftime("%Y%m%d")
    return str(value).replace("-", "")[:8]           # np.datetime64 等: str() 给出 ISO 写法


def day_bounds(start_date=None, end_date=None) -> Tuple[str, str]:
    """区间两端 → (起, 止) 日期键, None 表示不设限; 用法: sd <= key <= ed。"""
    return (day_key(start_date) if start_date is not None and start_date != "" else "00000000",
            day_key(end_date) if end_date is not None and end_date != "" else "99999999")


# quantlib/data/paths.py → 往上三级是项目根
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_ROOT = os.path.join(PROJECT_ROOT, "dataset")

RAW_ROOT = os.path.join(DATASET_ROOT, "raw")
BASE_ROOT = os.path.join(DATASET_ROOT, "base")
FEATURE_ROOT = os.path.join(DATASET_ROOT, "feature")
LABEL_ROOT = os.path.join(DATASET_ROOT, "label")
# 模型输出: 与 feature 同样的分片格式, 但不登记、不被 locate_factor_root 找到, 读写走各模型包的入口
MODEL_ROOT = os.path.join(DATASET_ROOT, "model")
# 可丢弃的派生缓存 (不是事实数据, 删掉只会触发重算): 目前只有因子配方的物化结果
CACHE_ROOT = os.path.join(DATASET_ROOT, "cache")
FACTOR_CACHE_DIR = os.path.join(CACHE_ROOT, "factor")

# ---- L0 raw: 抓数层原样落盘 ----
EQUITY_DIR = os.path.join(RAW_ROOT, "equity")
ECONOMY_DIR = os.path.join(RAW_ROOT, "economy")
INTRADAY_1MIN_DIR = os.path.join(EQUITY_DIR, "1min")
POOL_DIR = os.path.join(EQUITY_DIR, "pool")
# 全市场资产表 (含行业/上市日)
ASSETS_PATH = os.path.join(POOL_DIR, "All", "assets.parquet.gzip")
# tushare namechange 全量快照 (整表一个文件, 不分片); st 分片 2016-08-09 之前由它推出
NAMECHANGE_PATH = os.path.join(EQUITY_DIR, "namechange", "namechange.parquet.gzip")
# 申万行业 (SW2021 口径, 含退市票): 分类表 + 成分区间表, 都是整表快照
SW_INDUSTRY_DIR = os.path.join(POOL_DIR, "SW")
SW_CLASSIFY_PATH = os.path.join(SW_INDUSTRY_DIR, "classify.parquet.gzip")
SW_MEMBER_PATH = os.path.join(SW_INDUSTRY_DIR, "member.parquet.gzip")
# tushare 日频原始分片 (yyyymmdd.parquet.gzip, 原样落盘)
BAR_DIR = os.path.join(EQUITY_DIR, "bar")
# adj_factor 不在 raw 层存 (2026-11-21 退役 raw/equity/adjfactor, 与 adj_bar 里的逐位相同), 见 ADJ_BAR_DIR
# adj_factor 断点修补的逐行改动记录 (旧值/新值), 见 quantlib.data.raw.fetch.repair_adjfactor
ADJFACTOR_REPAIR_LOG = os.path.join(EQUITY_DIR, "adjfactor_repairs.parquet.gzip")
RATIO_DIR = os.path.join(EQUITY_DIR, "ratio")
ST_DIR = os.path.join(EQUITY_DIR, "st")
SUSPEND_DIR = os.path.join(EQUITY_DIR, "suspend")
LEVERAGE_DIR = os.path.join(EQUITY_DIR, "leverage")
MONEYFLOW_DIR = os.path.join(EQUITY_DIR, "moneyflow")
TOP_LIST_DIR = os.path.join(EQUITY_DIR, "top_list")
DC_GROUPS_MEMBER_DIR = os.path.join(EQUITY_DIR, "dc_groups_member")
DC_GROUPS_PERF_DIR = os.path.join(EQUITY_DIR, "dc_groups_perf")
# 指数日线: raw/index/<名字>/<yyyymmdd>.parquet.gzip; 名字 → tushare 代码
INDEX_DIR = os.path.join(RAW_ROOT, "index")
INDEX_CODES = {
    "CSI_ALL": "000985.CSI",    # 中证全指
    "HS_300": "000300.SH",      # 沪深300
    "SSE_COMP": "000001.SH",    # 上证指数 (上证综指)
    "CHINEXT": "399006.SZ",     # 创业板指 (2010-05-31 起)
    "STAR_50": "000688.SH",     # 科创50 (2019-12-31 起)
    "CSI_1000": "000852.SH",    # 中证1000 (基日 2004-12-31, 2014-10 发布, 之前为回溯值)
    "SSE_50": "000016.SH",      # 上证50 (IH 的标的)
    "CSI_500": "000905.SH",     # 中证500 (IC 的标的)
}


def index_dir(name: str) -> str:
    """某个指数的分片目录 raw/index/<name>; name 须在 INDEX_CODES 里."""
    if name not in INDEX_CODES:
        raise KeyError(f"未知指数 {name!r}, 可选: {sorted(INDEX_CODES)}")
    return os.path.join(INDEX_DIR, name)


# 中金所股指期货: 品种代码 (合约代码前两位) → 标的指数代码; 国债期货不收
FUTURES_DIR = os.path.join(RAW_ROOT, "futures")
FUT_BAR_DIR = os.path.join(FUTURES_DIR, "bar")
FUT_HOLDING_DIR = os.path.join(FUTURES_DIR, "holding")
FUT_MAPPING_DIR = os.path.join(FUTURES_DIR, "mapping")
FUT_BASIC_PATH = os.path.join(FUTURES_DIR, "basic.parquet.gzip")
FUT_PRODUCTS = {
    "IF": "000300.SH",      # 沪深300股指期货 (2010-04-16 起)
    "IH": "000016.SH",      # 上证50股指期货 (2015-04-16 起)
    "IC": "000905.SH",      # 中证500股指期货 (2015-04-16 起)
    "IM": "000852.SH",      # 中证1000股指期货 (2022-07-22 起)
}
OPTIONS_DIR = os.path.join(RAW_ROOT, "options")
OPT_BAR_DIR = os.path.join(OPTIONS_DIR, "bar")
OPT_BASIC_PATH = os.path.join(OPTIONS_DIR, "basic.parquet.gzip")
# ETF 期权标的: ETF 代码 → 说明 (期权上市日); opt_basic 的 opt_code = "OP" + ETF 代码
OPT_UNDERLYINGS = {
    "510050.SH": "华夏上证50ETF (2015-02-09)",
    "510300.SH": "华泰柏瑞沪深300ETF (2019-12-23)",
    "510500.SH": "南方中证500ETF (2022-09-19)",
    "588000.SH": "华夏科创50ETF (2023-06-05)",
    "588080.SH": "易方达科创板50ETF (2023-06-05)",
    "159919.SZ": "嘉实沪深300ETF (2019-12-23)",
    "159922.SZ": "嘉实中证500ETF (2022-09-19)",
    "159915.SZ": "易方达创业板ETF (2022-09-19)",
    "159901.SZ": "易方达深证100ETF (2022-12-12)",
}
# 期权标的 ETF 日线: raw/etf/<yyyymmdd>.parquet.gzip, 一天一个分片 (同 equity/bar)
ETF_DIR = os.path.join(RAW_ROOT, "etf")

SHIBOR_DIR = os.path.join(ECONOMY_DIR, "shibor")
US_TB_REAL_RATE_DIR = os.path.join(ECONOMY_DIR, "us_tb_real_rate")
# 日频交易日历的来源: 直接用原始行情分片的文件名, 无需额外维护日历文件
DAILY_CALENDAR_DIR = BAR_DIR

# ---- L1 base ----
ADJ_BAR_DIR = os.path.join(BASE_ROOT, "adj_bar")
# 筹码分布 (quantlib.data.base.cyq): 长表 [asset, date, price, chip], 分片平铺
CYQ_DIR = os.path.join(BASE_ROOT, "cyq")
# 筹码汇总 (quantlib.data.base.cyq_perf): 获利比例 / 成本分位 / 集中度 / 压力支撑峰, 一票一天一行 (cplr 等跨日派生因子在 feature 层)
CYQ_PERF_DIR = os.path.join(BASE_ROOT, "cyq_perf")
# 处置调整筹码 (quantlib.data.base.cyq_disp): 格式同 cyq, 另存递推状态 _state.npz
CYQ_DISP_DIR = os.path.join(BASE_ROOT, "cyq_disp")
# 上午执行时点价 (quantlib.data.base.intraday_px): 10:00 / 11:30 点价与均价, 不复权, 读时复权
INTRADAY_PX_DIR = os.path.join(BASE_ROOT, "intraday_px")

# ---- 因子注册表 (审计用快照, 覆盖所有层的因子) ----
REGISTRY_PATH = os.path.join(FEATURE_ROOT, "_registry.json")

# =============================================================================
#  因子类目录 (FactorStore) 的分层
# =============================================================================
FACTOR_LAYER_ROOTS = {"feature": FEATURE_ROOT, "label": LABEL_ROOT, "base": BASE_ROOT}


def factor_layer(tags: Optional[Iterable[str]]) -> str:
    """按 FactorMeta.tags 定层: label → label, filter → base, 其余 → feature."""
    tags = set(tags or ())
    if "label" in tags:
        return "label"
    if "filter" in tags:
        return "base"
    return "feature"


def factor_root_for(tags: Optional[Iterable[str]]) -> str:
    """写盘用: 某个因子 (按 tags) 应该落在哪个根目录下。"""
    return FACTOR_LAYER_ROOTS[factor_layer(tags)]


# base 层是单份事实表, 分片直接平铺在 <root>/<name>/ 下 (与 adj_bar 一致);
# feature / label 的分片在 <root>/<name>/data/。
FLAT_LAYERS = frozenset({"base"})


def is_flat_layout(root: str, tags: Optional[Iterable[str]] = None) -> bool:
    """<root>/<name>/ 下的 raw 分片是否平铺 (不带 data/ 子目录).

    按 tags 定层, 或 root 本身就是 base 层根目录 (按名字找到、没有注册信息时靠这条)。
    """
    if factor_layer(tags) in FLAT_LAYERS:
        return True
    # abspath: 调用方传相对路径 (如 "dataset/base", 按 cwd 解析) 也能和绝对的层根目录比上
    return os.path.abspath(root) in {os.path.abspath(FACTOR_LAYER_ROOTS[l]) for l in FLAT_LAYERS}


def locate_factor_root(name: str) -> str:
    """读盘用: 不依赖注册表, 按 feature → label → base 的顺序找已有的 <root>/<name>/.

    都找不到时返回 FEATURE_ROOT (读出来是空表, 与旧行为一致)。
    """
    for root in (FEATURE_ROOT, LABEL_ROOT, BASE_ROOT):
        if os.path.isdir(os.path.join(root, name)):
            return root
    return FEATURE_ROOT


# =============================================================================
#  旧布局 → 新布局 (只为兼容 notebook / 脚本里的旧相对路径)
# =============================================================================
# key/value 都相对 DATASET_ROOT; 按最长前缀匹配
LEGACY_DIRS = {
    "equity/adj_bar": "base/adj_bar",
    "equity": "raw/equity",
    "economy": "raw/economy",
}


def legacy_path(rel: str) -> str:
    """把旧布局下相对 dataset/ 的路径 (如 "equity/bar") 换成新布局的相对路径.

    已经是新布局 (raw/... base/... feature/... label/...) 的原样返回。
    "factor/<name>/..." 按 locate_factor_root 定位到所在层。
    """
    rel = rel.replace("\\", "/").strip("/")
    if rel.startswith("factor/") or rel == "factor":
        rest = rel[len("factor/"):] if rel != "factor" else ""
        name = rest.split("/", 1)[0]
        root = locate_factor_root(name) if name else FEATURE_ROOT
        parts = rest.split("/")
        if name and is_flat_layout(root) and len(parts) > 1 and parts[1] == "data":
            rest = "/".join([parts[0]] + parts[2:])        # base 层没有 data/ 这一级
        return os.path.relpath(os.path.join(root, rest), DATASET_ROOT).replace(os.sep, "/")
    for old in sorted(LEGACY_DIRS, key=len, reverse=True):
        if rel == old or rel.startswith(old + "/"):
            return LEGACY_DIRS[old] + rel[len(old):]
    return rel
