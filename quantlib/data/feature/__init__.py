"""feature 层 (L2): 因子怎么算、怎么入库.

    registry          FactorRegistry / FactorMeta (因子注册表)
    factors_daily     日频因子定义 (含 tag=label / filter 的历史落库项, 按 tags 落到 label / base 层)
    factors_1min      日内 1min 因子定义
    factors_cyq       筹码分布因子定义 (已实现亏损比率 cplr, 读 dataset/base/cyq)
    sources           因子输入数据源 (日频面板 prepare_dataset / 1min 逐日 / cyq 逐日)
    updater           FactorUpdater: raw 因子增量入库; compute_factor_io: 1min 逐日试算 (不落库)

因子定义只在被 import 时注册; 本 __init__ 故意不 import 它们 (避免循环 import),
`import cli` 或显式 import factors_daily / factors_1min / factors_cyq 即可。
"""
