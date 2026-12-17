"""
数据库维护命令行 (Factor Database CLI)
======================================

cli 只是命令行壳: 抓数 / 复权 / 算因子 / 落盘的实现都在 quantlib.data,
这里只负责解析参数、按顺序调用。

    quantlib/data/
      paths.py      所有落盘路径 (dataset/raw | base | feature | label)
      store/        分片存储引擎 + 读数入口 (load_factor / load_adj_bar / trading_calendar / load_shards)
      raw/          tushare 抓数 (fetch.py, tushare_api.py)
      base/         复权行情 adj_bar (bar.py) + 筹码分布 (cyq.py, cyq_perf.py, 处置调整版 cyq_disp.py) + 指数池 / 申万行业 (membership.py)
      feature/      因子注册表 / 因子定义 / 输入数据源 / 因子入库 (updater)
      labels.py     ExecutionSpec 前瞻收益 (默认现算)

依赖方向 cli → quantlib, 不反向。

命令行 (项目根目录下运行)
------------------------
    python -m cli list                              # 因子的落库覆盖情况 (含所在层)
    python -m cli list --source intraday_1min       # 只看日内因子
    python -m cli list --source cyq                 # 只看筹码因子 (cplr)

    python -m cli update --all                      # 日常: 全流程跑一遍
    python -m cli update --raw                      # 只更新原始数据 (+ adj_bar, 含指数日线)
    python -m cli update --index                    # 只补指数日线 (几秒; 可 --index CSI_ALL,HS_300)
    python -m cli update --cyq                      # 只补筹码分布 dataset/base/{cyq,cyq_perf} (--all 已含)
    python -m cli update --cyq-disp                 # 只补处置调整筹码 dataset/base/cyq_disp (--all 已含)
    python -m cli update --factors ROC_5,RV         # 只算指定因子 (日频/日内混着写)

    # 重算: 先删再算. 给了区间就只删重那段, 不给则整个因子从头来
    python -m cli update --all --rebuild
    python -m cli update --factors vol_5 --rebuild \\
        --start-date 20200101 --end-date 20201231

    python -m cli drop ROC_10                       # 删除某因子目录

代码内编程式使用
----------------
    # 读数 (策略/研究代码请从 quantlib.data 取, 不要依赖 cli)
    from quantlib.data import load_factors, load_adj_bar
    px  = load_adj_bar("20240101", columns=["adj_close", "adj_vwap"])
    fac = load_factors(["ROC_5", "RV"], "20240101")
    mkt = load_index("CSI_ALL", "20240101")         # 指数日线, 长表 [name, asset, date, ...]
    df  = px.merge(fac, on=["asset", "date"], how="left")

    # 入库
    from quantlib.data.feature.updater import FactorUpdater
    FactorUpdater().run(["ROC_5", "RV"])            # 自动按 source 分流

    # 截面处理不落库, 构建期按池子现做。因子 = 指标 + 配方 (quantlib/factor/catalog.py), 面板按配方物化并缓存:
    from quantlib.factor.catalog import COMBO13
    from quantlib.factor.materialize import build_panel
    panel = build_panel(COMBO13, universe="CSI_1000", start="20150101")   # dataset/cache/factor, 带血缘
"""
# 读数入口在 quantlib.data; 这里保留 re-export, 旧的 `from cli import load_factors` 照常可用
from quantlib.data.store import (
    FactorStore,
    PanelStore,
    ShardedStore,
    load_adj_bar,
    load_factor,
    load_factors,
    load_index,
)

# 因子定义只在被 import 时才注册进注册表, 所以这里统一引一次:
# 无论是 `python -m cli` 还是 notebook 里 `from cli import load_factors`,
# 拿到的注册表内容都一致。
import quantlib.data.feature.factors_daily      # noqa: F401  日频因子定义
import quantlib.data.feature.factors_1min       # noqa: F401  日内 1min 因子定义
import quantlib.data.feature.factors_cyq        # noqa: F401  筹码分布因子定义 (读 dataset/base/cyq 与 cyq_disp)

__all__ = [
    "FactorStore", "PanelStore", "ShardedStore",
    "load_adj_bar", "load_factor", "load_factors", "load_index",
]
