"""
存储层 (quantlib.data.store)
=======================

    sharded : 按交易日分片的物理存储 (ShardedStore / FactorStore / PanelStore)
    readers : 读数入口 (load_factor / load_factors / load_adj_bar / load_index / load_futures / load_options / load_etf / trading_calendar)

路径常量统一在 quantlib.data.paths。依赖方向: cli / 策略 → quantlib.data.store, 不反向。
"""
from quantlib.data.store.readers import (
    load_adj_bar, load_etf, load_factor, load_factors, load_futures, load_index, load_options, trading_calendar,
)
from quantlib.data.store.sharded import FactorStore, PanelStore, ShardedStore, adj_bar_store

__all__ = [
    "load_adj_bar", "load_etf", "load_factor", "load_factors", "load_futures", "load_index", "load_options", "trading_calendar",
    "FactorStore", "PanelStore", "ShardedStore", "adj_bar_store",
]
