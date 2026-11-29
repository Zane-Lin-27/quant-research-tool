"""
因子注册表: 因子名 → 元信息 (FactorMeta) + 计算函数
===================================================

FactorMeta 与数据源标识 SOURCE_* 定义在 quantlib.data.store.sharded, 这里 re-export。
"""
from __future__ import annotations

from datetime import datetime
from typing import Callable, Dict, List

from quantlib.data.paths import REGISTRY_PATH
from quantlib.data.store.sharded import (SOURCE_1MIN, SOURCE_CYQ, SOURCE_CYQ_DISP, SOURCE_DAILY, FactorMeta,
                                         atomic_write_json)

__all__ = ["FactorMeta", "FactorRegistry", "SOURCE_DAILY", "SOURCE_1MIN", "SOURCE_CYQ", "SOURCE_CYQ_DISP"]


# =============================================================================
#  全局注册表 (类级单例)
# =============================================================================
class FactorRegistry:
    """
    管理:
        * 因子元信息 (FactorMeta)
        * 因子计算函数 (callable: (dataset, op) -> ndarray | Series)
        * 持久化到 _registry.json (便于其它脚本审计)
    """
    _metas: Dict[str, FactorMeta] = {}
    _funcs: Dict[str, Callable] = {}

    # ---------- 装饰器形式注册 ----------
    @classmethod
    def register(cls, meta: FactorMeta):
        """
        装饰器形式注册因子.

        计算函数签名随 meta.source 而定:
            SOURCE_DAILY: fn(dataset, op) -> Union[np.ndarray, pd.Series]
                          返回值长度必须与日频面板行数一致, 框架自动取 [asset, date, value] 入库.
            SOURCE_1MIN:  fn(bars, ctx)   -> Union[pd.Series, pd.DataFrame]
                          bars 是"单个交易日"的 1min 数据 (不含跨日信息),
                          返回 index=asset 的 Series 或 [asset, value] 两列的 DataFrame,
                          框架补上该交易日的 date 后按日频格式入库.
            SOURCE_CYQ:   fn(chips, ctx)  -> 同 SOURCE_1MIN; chips 是当天的 cyq 分片 (ChipDay),
                          ctx 见 sources.CyqContext.
            SOURCE_CYQ_DISP: 同 SOURCE_CYQ, chips 换成处置调整筹码 dataset/base/cyq_disp 的分片.
        """
        def _wrap(fn: Callable):
            cls._metas[meta.name] = meta
            cls._funcs[meta.name] = fn
            return fn
        return _wrap

    # ---------- 查询 ----------
    @classmethod
    def all_names(cls) -> List[str]:
        return sorted(cls._metas.keys())

    @classmethod
    def names_by_source(cls, source: str) -> List[str]:
        """按数据源筛选因子名."""
        return sorted([n for n, m in cls._metas.items() if m.source == source])

    @classmethod
    def group_by_source(cls, names: List[str]) -> Dict[str, List[str]]:
        """把一批因子名按 source 分组, 供上层分流到不同计算流水线."""
        grouped: Dict[str, List[str]] = {}
        for n in names:
            grouped.setdefault(cls.get_meta(n).source, []).append(n)
        return {k: sorted(v) for k, v in grouped.items()}

    @classmethod
    def get_meta(cls, name: str) -> FactorMeta:
        if name not in cls._metas:
            raise KeyError(f"未注册的因子: {name}")
        return cls._metas[name]

    @classmethod
    def get_func(cls, name: str) -> Callable:
        if name not in cls._funcs:
            raise KeyError(f"未注册的因子: {name}")
        return cls._funcs[name]

    # ---------- 持久化 ----------
    @classmethod
    def dump(cls, path: str = REGISTRY_PATH) -> None:
        """_registry.json = 有计算函数的已注册指标。模型输出 (如 VOLF) 不在 feature 管, 见 dataset/model。"""
        payload = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "factors": {n: m.to_dict() for n, m in cls._metas.items()},
        }
        atomic_write_json(payload, path)