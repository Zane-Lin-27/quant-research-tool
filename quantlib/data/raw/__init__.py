"""raw 层 (L0): tushare / 外部数据原样落盘.

    fetch        逐日抓数 (stock_database_updater / update_pools / RawDatasetUpdater / FetchFSData)
    tushare_api  tushare 接口薄封装
原始分片的读取 (load_shards / load_dataset / list_day_keys) 在 quantlib.data.store.readers, 这里 re-export。

fetch 依赖 tushare, 不在这里 import, 用到时 `from quantlib.data.raw.fetch import ...`。
"""
from quantlib.data.store.readers import list_day_keys, load_dataset, load_shards

__all__ = ["list_day_keys", "load_dataset", "load_shards"]
