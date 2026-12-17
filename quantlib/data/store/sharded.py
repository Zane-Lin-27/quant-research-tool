"""
分片存储 (Sharded Store)
========================

按 (asset, date) 主键、按交易日分片的列式存储。本模块**只管落盘与按范围读**,
不认识因子怎么算、也不认识处理口径。读数的便捷入口在 quantlib.data.store.readers。

本模块只依赖 quantlib.data.paths, 各层都能放心 import。除了存储类, 还放着两样各层共用的基础件:
    atomic_write_parquet / atomic_write_json   原子落盘 (临时文件 + os.replace)
    FactorMeta / SOURCE_*                      因子元数据 (写进 manifest) 与输入数据源标识

存储结构 (完整目录树见 quantlib.data.paths)
--------
dataset/{feature,label}/                 # 因子类目录按 FactorMeta.tags 分层, 见 paths.factor_root_for
    <factor_name>/
        _manifest.json                   # raw 元信息 (含 source)
        data/
            YYYYMMDD.parquet.gzip        # raw 因子值, 日频/日内因子同格式

dataset/base/delete_flag/                # base 层 (tag=filter): 分片平铺, 无 data/
    _manifest.json
    YYYYMMDD.parquet.gzip

dataset/base/adj_bar/                    # 复权行情面板 (bar × adj_factor)
    _manifest.json
    YYYYMMDD.parquet.gzip                # [asset, date, adj_open/high/low/close/
                                         #  pre_close/vwap, vol, amount, adj_factor]
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quantlib.data.paths import ADJ_BAR_DIR, INTRADAY_PX_DIR, SHARD_SUFFIX, day_bounds, day_key, factor_root_for, is_flat_layout

__all__ = [
    "MANIFEST_NAME", "DATA_DIRNAME",
    "SHARD_SUFFIX", "DEFAULT_VALUE_DTYPE", "DEFAULT_ASSET_COL", "DEFAULT_DATE_COL",
    "ADJ_BAR_COLUMNS", "ADJ_BAR_DTYPES", "ADJ_BAR_INFO_COLS", "ADJ_BAR_PRICE_COLS", "ADJ_BAR_RAW_COLS",
    "INTRADAY_PX_COLS", "INTRADAY_PX_DTYPES", "INTRADAY_ADJ_COLS", "intraday_px_store",
    "DEFAULT_READ_WORKERS", "PARALLEL_READ_THRESHOLD",
    "ShardedStore", "FactorStore", "PanelStore", "adj_bar_store",
    "atomic_write_parquet", "atomic_write_json",
    "FactorMeta", "SOURCE_DAILY", "SOURCE_1MIN", "SOURCE_CYQ", "SOURCE_CYQ_DISP",
    "as_datetime_ns", "read_shard_tables", "tables_to_frame",
]


# =============================================================================
#  全局常量
# =============================================================================
MANIFEST_NAME = "_manifest.json"
DATA_DIRNAME = "data"
# SHARD_SUFFIX 定义在 quantlib.data.paths, 这里 re-export (老代码都从本模块 import)
DEFAULT_VALUE_DTYPE = "float32"
DEFAULT_ASSET_COL = "asset"
DEFAULT_DATE_COL = "date"

# ---- 复权行情面板 (adj_bar) ----
# bar × adj_factor 的结果直接落成日度多列面板, 供回测/建模一次读取,
# 免去每次从 raw bar 现算现 merge. adj_factor 只存在这里 (raw 层不再单独存 adjfactor, 2026-11-21 退役),
# 新的一天由 AdjBarUpdater 从 tushare 抓来直接并进分片, 所以 adj_factor 必须保持 float64 原值.
ADJ_BAR_PRICE_COLS = ["open", "high", "low", "close", "pre_close", "vwap"]
ADJ_BAR_RAW_COLS = ["vol", "amount"]                 # 成交量/额不复权, 原样保留
# 常用每日指标, 原样取自 raw/equity/ratio (tushare daily_basic 口径/单位)
ADJ_BAR_INFO_COLS = ["turnover_rate_f", "pe_ttm", "ps_ttm", "circ_mv"]
ADJ_BAR_COLUMNS = (
    [f"adj_{c}" for c in ADJ_BAR_PRICE_COLS] + ADJ_BAR_RAW_COLS + ["adj_factor"]
    + ADJ_BAR_INFO_COLS
)
ADJ_BAR_DTYPES = {
    **{f"adj_{c}": "float32" for c in ADJ_BAR_PRICE_COLS},
    "vol": "float64",
    "amount": "float64",       # 成交额量级到 1e9, float32 精度不够
    "adj_factor": "float64",
    "turnover_rate_f": "float32",
    "pe_ttm": "float32",
    "ps_ttm": "float32",
    "circ_mv": "float64",      # 万元, 量级到 1e8, float32 精度不够
}

# ---- 上午执行时点价 (intraday_px, 由 1min 派生, 见 quantlib.data.base.intraday_px) ----
# 存**不复权**价: adj_factor 只有 adj_bar 一份, 断点修补只改 adj_bar, 这里读时现乘就永远一致。
#   p1000 / p1130  10:00 / 11:30 那根 1min bar 的收盘价 (bar 按结束时刻标记)
#   v1000 / v1130  09:30 (含竞价那根) 到 10:00 / 11:30 的成交均价 = Σamount / Σvol
#   l1000 / l1130  同一窗口内的最低价 (按均价买入时判断"整段封涨停买不进")
INTRADAY_PX_COLS = ["p1000", "p1130", "v1000", "v1130", "l1000", "l1130"]
INTRADAY_PX_DTYPES = {c: "float32" for c in INTRADAY_PX_COLS}
# load_adj_bar 认的复权列名 → intraday_px 的原始列
INTRADAY_ADJ_COLS = {f"adj_{c}": c for c in INTRADAY_PX_COLS}

# 并行读取分片时的默认线程数上限. pd.read_parquet(pyarrow) 会释放 GIL,
# 线程池对 I/O + 解压 + 反序列化都能提速. SSD 上 8~16 是甜点区.
DEFAULT_READ_WORKERS = min(16, (os.cpu_count() or 4) * 2)
# 分片数少于该阈值时直接串行, 避免线程池开销反而更慢
PARALLEL_READ_THRESHOLD = 4


# =============================================================================
#  原子落盘: 先写同目录的临时文件, 再 os.replace 到目标路径
#  增量逻辑普遍按"文件在不在"判断这天抓没抓过 / 算没算过, 一个写了一半的 parquet 会被当成已完成,
#  从此再也不会被补; 写了一半的 manifest / 注册表读回来是坏 JSON, 版本号丢失后因子缓存会被判成过期。
#  所有落盘都走这两个函数, 进程中途被杀也只会留下旧文件或完整的新文件。
# =============================================================================
def _replace_into(path: str, write) -> None:
    """write(临时文件路径) 成功后原子替换到 path; 失败则清掉临时文件, 原文件不动."""
    tmp = tempfile.NamedTemporaryFile(mode="wb", suffix=".tmp", dir=os.path.dirname(path) or ".", delete=False)
    tmp.close()
    try:
        write(tmp.name)
        os.replace(tmp.name, path)
    except BaseException:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)
        raise


def atomic_write_parquet(df: pd.DataFrame, path: str, index=False,
                         compression: Optional[str] = "gzip", **kwargs) -> None:
    """原子写 parquet。index / compression / kwargs 原样传给 to_parquet
    (kwargs 透传到 pyarrow.parquet.write_table, 如 use_byte_stream_split)。"""
    _replace_into(path, lambda tmp: df.to_parquet(tmp, index=index, compression=compression, **kwargs))


def atomic_write_json(obj, path: str, indent: int = 2) -> None:
    """原子写 JSON (UTF-8, 不转义中文); 目录不存在会先建。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def write(tmp: str) -> None:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=indent)

    _replace_into(path, write)


# =============================================================================
#  因子元数据 (FactorMeta) 与数据源标识
#  存储层把 FactorMeta 写进 manifest, 因子注册表 (quantlib.data.feature.registry) 用它登记计算函数。
#  数据源标识决定因子用哪套输入数据 / 哪条计算流水线:
#      SOURCE_DAILY : 日频面板 (quantlib.data.feature.sources.prepare_dataset), 可跨日 rolling
#      SOURCE_1MIN  : 1min 日内 bar, 逐日独立计算, 输出仍是日频 (asset, date, value)
#      SOURCE_CYQ   : 筹码分布 dataset/base/cyq, 逐日读当天 (+ 前一交易日) 的分片, 输出日频
#      SOURCE_CYQ_DISP : 处置调整筹码 dataset/base/cyq_disp, 读法同 SOURCE_CYQ (格式相同)
#  新增频率只需增加一个常量 + 一个 DatasetSource 实现, 存储层与注册表无需改动。
#
#  注: 原 SOURCE_15MIN ("intraday_15min") 已于 2026-09 退役, 日内数据统一走 dataset/raw/equity/1min。
#  采样频率变了, 波动率类日内因子 (RV / Parkinson) 的量纲也跟着变, 所以旧的 15min 因子值不能与新值
#  混在一起 —— FactorUpdater 会比对 manifest 里的 source, 不一致时拒绝增量更新, 要求 --rebuild。
# =============================================================================
SOURCE_DAILY = "daily"
SOURCE_1MIN = "intraday_1min"
SOURCE_CYQ = "cyq"
SOURCE_CYQ_DISP = "cyq_disp"


@dataclass
class FactorMeta:
    """单个因子的元数据描述."""
    name: str
    version: str = "1.0"
    dependencies: List[str] = field(default_factory=list)   # 原始字段依赖, 用于审计
    lookback: int = 0                                       # 计算所需的历史窗口 (交易日)
    description: str = ""
    tags: List[str] = field(default_factory=list)
    source: str = SOURCE_DAILY                              # 输入数据源, 见上方

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FactorMeta":
        """由 manifest / 注册表里的 dict 还原; 多出来的键 (coverage / last_updated / producer ...) 忽略."""
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


# =============================================================================
#  分片读取
# =============================================================================
def as_datetime_ns(values) -> pd.Series:
    """date 列统一成 datetime64[ns].

    pandas 2 的 Timestamp 带单位: pd.Timestamp("20240102") 是 [s], 落成 parquet 变 [ms],
    读回来仍是 [ms] —— 与 [ns] 的列 merge / isin 没问题, 但 .equals 和直接比较
    np.datetime64 会对不上。所有分片的写入和读出都过这一道, 库里只有一种单位。
    """
    s = pd.to_datetime(values)
    return s if s.dtype == "datetime64[ns]" else s.astype("datetime64[ns]")


def read_shard_tables(
    paths: Sequence[str],
    columns: Optional[Sequence[str]] = None,
    dictionary_columns: Sequence[str] = (),
    max_workers: Optional[int] = None,
    skip_errors: bool = False,
) -> List[pa.Table]:
    """并行读一批 parquet 分片, 按 paths 的顺序返回 pyarrow Table (不转 pandas).

    dictionary_columns 里的字符串列按字典编码读出 (转 pandas 后是 Categorical)。asset 这种
    每个分片几千行、全库只有几千个取值的列, 直接读成 object 要为每一行新建一个 Python 字符串,
    千万行面板的读取时间大半花在这上面; 按字典读只建一次, 实测整段读取快 2~3 倍, 数值逐位相同。

    skip_errors=False (默认) 时任何一个分片读不出来都直接报错并指出是哪个文件 —— 研究用的
    面板悄悄少一天比报错危险得多。确实要容忍坏分片 (比如先看看还剩什么) 才传 True, 这时
    坏分片被跳过并打印一条警告。
    """
    paths = list(paths)
    if not paths:
        return []
    cols = list(columns) if columns is not None else None
    dict_cols = list(dictionary_columns) or None

    def _load(path: str) -> Optional[pa.Table]:
        try:
            return pq.read_table(path, columns=cols, read_dictionary=dict_cols)
        except Exception as e:
            if not skip_errors:
                raise IOError(f"读取分片失败: {path} ({type(e).__name__}: {e})") from e
            print(f"⚠️  读取分片 {path} 失败, 已跳过: {e}")
            return None

    workers = DEFAULT_READ_WORKERS if max_workers is None else max(1, int(max_workers))
    workers = min(workers, len(paths))
    if workers <= 1 or len(paths) <= PARALLEL_READ_THRESHOLD:      # 分片少时线程池开销反而更大
        tables = [_load(p) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tables = list(pool.map(_load, paths))
    return [t for t in tables if t is not None]


def tables_to_frame(tables: Sequence[pa.Table]) -> pd.DataFrame:
    """read_shard_tables 的结果拼成一张 DataFrame (行顺序 = 分片顺序, index 为 0..n-1).

    各分片 schema 一致时走 pyarrow 的零拷贝拼接; 列集合 / 类型对不上而 pyarrow 拼不了时退回
    逐片转 pandas 再 concat (与旧实现相同, 缺的列补 NaN)。
    """
    if not tables:
        return pd.DataFrame()
    try:
        df = pa.concat_tables(tables, promote_options="permissive").to_pandas()
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
        df = pd.concat([t.to_pandas() for t in tables], axis=0)
    return df.reset_index(drop=True)


# =============================================================================
#  分片存储基类: 按交易日分片的列式存储
# -----------------------------------------------------------------------------
#  两个实现:
#      FactorStore : 单值列 (因子), 目录 <root>/<name>/data/<yyyymmdd>.parquet.gzip
#      PanelStore  : 多值列 (复权行情面板等), 目录 <dir>/<yyyymmdd>.parquet.gzip
#  分片命名 / 原子写 / 并行读 / manifest 全部共用.
# =============================================================================
class ShardedStore:
    """
    按 (asset, date) 主键、按交易日分片的物理存储管理器.

    职责:
        * 日度分片落盘 / 读取
        * upsert (按 (asset, date) 主键覆盖)
        * 维护 _manifest.json
    """

    def __init__(
        self,
        data_dir: str,
        container_dir: Optional[str] = None,
        manifest_path: Optional[str] = None,
        asset_col: str = DEFAULT_ASSET_COL,
        date_col: str = DEFAULT_DATE_COL,
        value_cols: Optional[Sequence[str]] = None,
        dtypes: Optional[Dict[str, str]] = None,
        default_dtype: str = DEFAULT_VALUE_DTYPE,
        name: Optional[str] = None,
    ):
        self.name = name or os.path.basename(os.path.normpath(data_dir))
        self.asset_col = asset_col
        self.date_col = date_col
        self.value_cols = list(value_cols) if value_cols else None
        self.dtypes = dict(dtypes or {})
        self.default_dtype = default_dtype

        self.data_dir = data_dir
        # drop() 删除的目录: 因子是整个因子目录, 面板就是数据目录本身
        self.container_dir = container_dir or data_dir
        self.manifest_path = manifest_path or os.path.join(self.container_dir, MANIFEST_NAME)
        # 注意: 这里**不**建目录。构造 Store 只是"打算访问", 未必会写 ——
        # list/coverage 会为每个因子构造一次 Store, 若在此 makedirs, 光是
        # `python -m cli list` 就会给从不入库的字段 (label/filter) 建出一堆空目录。
        # 目录在 upsert 真正落盘时才创建。

    # ---------- 内部工具 ----------
    @staticmethod
    def _to_day_key(date_value) -> str:
        """将 date 列的单个元素转为 YYYYMMDD 字符串."""
        return day_key(date_value)

    def _shard_path(self, day_key: str) -> str:
        return os.path.join(self.data_dir, f"{day_key}{SHARD_SUFFIX}")

    def list_shards(self) -> List[str]:
        """返回排序后的分片文件名列表 (形如 20240115.parquet.gzip)."""
        if not os.path.exists(self.data_dir):
            return []
        return sorted([f for f in os.listdir(self.data_dir) if f.endswith(SHARD_SUFFIX)])

    def list_shard_keys(self, start_date=None, end_date=None) -> List[str]:
        """返回排序后的分片日期键列表 (yyyymmdd); 给了区间就只留 [start_date, end_date] 内的."""
        keys = [f[: -len(SHARD_SUFFIX)] for f in self.list_shards()]
        if start_date is None and end_date is None:
            return keys
        sd, ed = day_bounds(start_date, end_date)
        return [k for k in keys if sd <= k <= ed]

    # ---------- 公共 API ----------
    def latest_date(self) -> Optional[str]:
        """返回已落库的最大日期 (yyyymmdd), 没有则返回 None.

        直接从文件名读取, 无需打开分片, O(1) 复杂度.
        """
        keys = self.list_shard_keys()
        return keys[-1] if keys else None

    def earliest_date(self) -> Optional[str]:
        keys = self.list_shard_keys()
        return keys[0] if keys else None

    def upsert(
        self,
        df: pd.DataFrame,
        value_cols: Optional[Sequence[str]] = None,
        overwrite: bool = False,
        update_manifest: bool = True,
        replace: bool = False,
    ) -> int:
        """
        将 [asset, date, *value_cols] 增量写入.

        默认策略 (overwrite=False):
            * 若某日期的分片文件已存在, 则整日跳过, 不重复读取/写入.
            * 只把 df 中"从未入库过的日期"落盘.
            * 适用于常规增量更新: lookback 回退产生的历史日期只是为最新日期提供
              计算上下文, 本身不需要再落盘一次.

        覆盖策略 (overwrite=True):
            * 已存在的分片会与新数据按 (asset, date) 主键 upsert 后重写.
            * 上层的"重算"走的是 drop_range() + 重写, 语义比原地 upsert 更干净;
              这里保留 overwrite 只是为了让存储层本身具备补写单票的能力.

        整日替换 (replace=True):
            * df 里出现的每一天, 分片整个换成 df 里这天的行 (原子替换, 不与旧行合并)。
            * 给"重算时要先读旧分片里的东西"的场景用 (如 adj_bar 的 adj_factor 只存在分片里):
              先删后写会有一个旧数据已删、新数据未落的窗口, 整日替换没有。

        Args:
            update_manifest: 是否在写完后刷新 manifest. 逐日循环写入 (日内因子)
                时应传 False, 由调用方在循环结束后统一 flush_manifest(),
                否则每天都要全量扫一遍分片统计 coverage, 复杂度退化成 O(N^2).

        Returns:
            int: 本次实际写入 (新增 + 覆盖) 的行数, 0 表示无变化.
        """
        if df is None or len(df) == 0:
            return 0

        os.makedirs(self.data_dir, exist_ok=True)   # 真要写了才建目录

        if value_cols is None:
            value_cols = self.value_cols or [
                c for c in df.columns if c not in (self.asset_col, self.date_col)
            ]
        value_cols = list(value_cols)

        required = {self.asset_col, self.date_col, *value_cols}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"缺少必要列: {missing}, 期望: {required}")

        work = df[[self.asset_col, self.date_col] + value_cols].copy()
        # 标准化 date 列
        work[self.date_col] = as_datetime_ns(work[self.date_col])
        # value 列 dtype 收敛
        for col in value_cols:
            work[col] = work[col].astype(self.dtypes.get(col, self.default_dtype))
        # 同一 (asset, date) 去重, 保留最后一个
        work = work.drop_duplicates(subset=[self.asset_col, self.date_col], keep="last")

        # 按自然日分片. 不对整列 strftime (千万行要半分钟), 分组后每组只格式化一次
        days = work[self.date_col].dt.normalize()

        existing_keys = set(self.list_shard_keys())
        total_written = 0
        skipped_days = 0

        for day, chunk in work.groupby(days, sort=True):
            day_key = day.strftime("%Y%m%d")
            path = self._shard_path(day_key)
            shard_exists = day_key in existing_keys

            # 默认策略: 已存在的日期直接跳过, 避免重复 I/O
            if shard_exists and not (overwrite or replace):
                skipped_days += 1
                continue

            if shard_exists and overwrite and not replace:
                old = pd.read_parquet(path)
                old[self.date_col] = as_datetime_ns(old[self.date_col])
                # upsert: 新数据优先
                merged = pd.concat([old, chunk], axis=0, ignore_index=True)
                merged = merged.drop_duplicates(
                    subset=[self.asset_col, self.date_col], keep="last"
                )
            else:
                merged = chunk

            merged = merged.sort_values([self.asset_col]).reset_index(drop=True)
            atomic_write_parquet(merged, path)
            total_written += len(merged)

        if skipped_days > 0:
            print(f"   ↳ {self.name}: 跳过 {skipped_days} 个已存在日期 (overwrite=False)")

        # 只在真正发生写入时才刷新 manifest, 避免无意义地更新 last_updated
        if total_written > 0 and update_manifest:
            self._update_manifest()

        return total_written

    def read(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        assets: Optional[Sequence[str]] = None,
        max_workers: Optional[int] = None,
        columns: Optional[Sequence[str]] = None,
        skip_errors: bool = False,
        categorical_asset: bool = False,
    ) -> pd.DataFrame:
        """
        范围读取, 仅加载需要的日分片.

        Args:
            start_date: yyyymmdd / yyyy-mm-dd / Timestamp, None 表示从最早
            end_date:   同上, None 表示到最新
            assets:     若提供, 只返回这些资产
            max_workers: 并行读取的线程数. None 使用 DEFAULT_READ_WORKERS;
                         传 1 强制串行; 分片数 <= PARALLEL_READ_THRESHOLD 时自动串行.
            columns:    若提供, 只读这些值列 (asset/date 始终返回)
            skip_errors: 默认 False, 任何分片读不出来都报错 (见 read_shard_tables);
                         True 时跳过坏分片并打印警告.
            categorical_asset: True 时 asset 列保留为 Categorical (不展开成 object 字符串),
                         给还要按 asset 做对齐 / 分组的调用方省一次千万行的哈希.

        Returns:
            DataFrame[asset, date, *value_cols], 按 (date, asset) 排序
        """
        keys = [self.asset_col, self.date_col]
        value_cols = [c for c in (columns or self.value_cols or []) if c not in keys]
        empty = pd.DataFrame(columns=keys + value_cols)
        selected = self.list_shard_keys(start_date, end_date)
        if not selected:
            return empty

        tables = read_shard_tables(
            [self._shard_path(k) for k in selected],
            columns=(keys + value_cols) if columns else None,
            dictionary_columns=[self.asset_col],
            max_workers=max_workers,
            skip_errors=skip_errors,
        )
        if not tables:
            return empty
        df = tables_to_frame(tables)
        if assets is not None:
            df = df[df[self.asset_col].isin(set(assets))]
        df[self.date_col] = as_datetime_ns(df[self.date_col])

        # 分片按日期顺序读、片内按 asset 排好序落盘, 拼起来通常已经有序: 先检查再决定要不要排。
        asset = df[self.asset_col]
        if isinstance(asset.dtype, pd.CategoricalDtype):
            # Categorical 的编码是首次出现的顺序, 不是字典序: 换成各类别的字典序名次再比 (整数比较)
            cats = asset.cat.categories
            rank = np.empty(len(cats), dtype=np.int64)
            rank[np.argsort(cats.to_numpy())] = np.arange(len(cats))
            a = rank[asset.cat.codes.to_numpy()]
            if not categorical_asset:
                df[self.asset_col] = cats.to_numpy()[asset.cat.codes.to_numpy()]
        else:
            a = asset.to_numpy()
        d = df[self.date_col].to_numpy()
        if len(df) > 1 and not ((d[1:] > d[:-1]) | ((d[1:] == d[:-1]) & (a[1:] >= a[:-1]))).all():
            df = df.iloc[np.lexsort((a, d))]
        return df.reset_index(drop=True)

    def drop(self) -> None:
        """整库删除该存储目录 (含 manifest)."""
        if os.path.exists(self.container_dir):
            shutil.rmtree(self.container_dir)

    def drop_range(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> int:
        """删除 [start_date, end_date] 区间内的分片, 返回删除个数.

        区间为空 (两端都是 None) 等价于清空 data_dir 里的全部分片 —— 但不动
        manifest 与因子目录本身, 与 drop() 的"整库删除"区分开。上层的
        `--rebuild --start-date/--end-date` 走这里: 先删干净再重算, 比原地
        upsert 覆盖更干净 (退市票留下的陈旧行不会赖在分片里)。
        """
        removed = 0
        for k in self.list_shard_keys(start_date, end_date):
            os.remove(self._shard_path(k))
            removed += 1
        return removed

    def coverage(self) -> dict:
        """
        统计当前落库覆盖情况 (首末日期 / 总行数 / 分片数), 用于 manifest.

        行数取自各分片 parquet 页脚的元数据, 不解压任何数据列: 3345 个分片 0.2s
        (原先逐片读 asset 列要 ~7s, 每次增量更新每个因子都要付一遍)。
        """
        keys = self.list_shard_keys()
        if not keys:
            return {"start_date": None, "end_date": None, "rows": 0, "shards": 0}
        rows = sum(pq.read_metadata(self._shard_path(k)).num_rows for k in keys)
        return {
            "start_date": keys[0],
            "end_date": keys[-1],
            "rows": int(rows),
            "shards": len(keys),
        }

    def read_manifest(self) -> Optional[dict]:
        """读回已落盘的 manifest; 没有或损坏则返回 None."""
        if not os.path.exists(self.manifest_path):
            return None
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _manifest_payload(self) -> dict:
        """子类可覆盖: manifest 中除 last_updated / coverage 外的内容."""
        return {"name": self.name, "columns": self.value_cols or []}

    def _update_manifest(self) -> None:
        manifest = {
            **self._manifest_payload(),
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "coverage": self.coverage(),
        }
        atomic_write_json(manifest, self.manifest_path)

    def flush_manifest(self) -> None:
        """供 upsert(update_manifest=False) 的批量写入循环收尾调用."""
        self._update_manifest()


# =============================================================================
#  单因子存储器 (单值列)
# =============================================================================
class FactorStore(ShardedStore):
    """
    单个因子的物理存储管理器, 列为 [asset, date, <name>]:

        <root>/<name>/_manifest.json
        <root>/<name>/data/<yyyymmdd>.parquet.gzip        feature / label 层

    root 不传时按 meta.tags 定层 (label → dataset/label, filter → dataset/base,
    其余 → dataset/feature), 见 quantlib.data.paths.factor_root_for。
    base 层 (delete_flag) 分片直接平铺在 <root>/<name>/ 下 (与 adj_bar 一致),
    见 quantlib.data.paths.is_flat_layout。

    drop() 删除整个因子目录 (含 manifest)。

    与日内因子的关系: 它们的**输出**同样是 (asset, date, value) 的日频数据,
    因此和日频因子共用这一套存储, 不需要为 1min 额外开一层.
    """

    def __init__(
        self,
        meta: FactorMeta,
        root: Optional[str] = None,
        asset_col: str = DEFAULT_ASSET_COL,
        date_col: str = DEFAULT_DATE_COL,
    ):
        self.meta = meta
        if root is None:
            root = factor_root_for(meta.tags)
        self.root = root
        self.factor_dir = os.path.join(root, meta.name)
        self.flat = is_flat_layout(root, meta.tags)
        super().__init__(
            data_dir=self.factor_dir if self.flat else os.path.join(self.factor_dir, DATA_DIRNAME),
            container_dir=self.factor_dir,
            manifest_path=os.path.join(self.factor_dir, MANIFEST_NAME),
            asset_col=asset_col,
            date_col=date_col,
            value_cols=[meta.name],
            name=meta.name,
        )

    def upsert(
        self,
        df: pd.DataFrame,
        value_col: str = "value",
        overwrite: bool = False,
        update_manifest: bool = True,
    ) -> int:
        """将 [asset, date, value_col] 写入, value_col 会被重命名为因子名."""
        if df is not None and len(df) and value_col != self.meta.name:
            df = df.rename(columns={value_col: self.meta.name})
        return super().upsert(
            df,
            value_cols=[self.meta.name],
            overwrite=overwrite,
            update_manifest=update_manifest,
        )

    def _manifest_payload(self) -> dict:
        return dict(self.meta.to_dict())


# =============================================================================
#  多列面板存储器 (复权行情面板 adj_bar 等)
# =============================================================================
class PanelStore(ShardedStore):
    """
    多值列的日度面板存储.

    落库结构: <data_dir>/<yyyymmdd>.parquet.gzip
    列: [asset, date, col1, col2, ...]

    与 FactorStore 唯一的区别是一个分片里放多列, 因此"一次读取拿到一整套字段",
    适合回测/建模直接取用的复权行情, 避免拆成 N 个单列因子后读 N 倍的分片.
    """

    def __init__(
        self,
        data_dir: str,
        columns: Optional[Sequence[str]] = None,
        asset_col: str = DEFAULT_ASSET_COL,
        date_col: str = DEFAULT_DATE_COL,
        dtypes: Optional[Dict[str, str]] = None,
        name: Optional[str] = None,
    ):
        super().__init__(
            data_dir=data_dir,
            container_dir=data_dir,
            asset_col=asset_col,
            date_col=date_col,
            value_cols=columns,
            dtypes=dtypes,
            name=name,
        )


def adj_bar_store(
    data_dir: str = ADJ_BAR_DIR,
    asset_col: str = DEFAULT_ASSET_COL,
    date_col: str = DEFAULT_DATE_COL,
) -> PanelStore:
    """复权行情面板的标准 PanelStore (读写两侧共用同一套列定义/dtype)."""
    return PanelStore(
        data_dir=data_dir,
        columns=list(ADJ_BAR_COLUMNS),
        asset_col=asset_col,
        date_col=date_col,
        dtypes=ADJ_BAR_DTYPES,
        name="adj_bar",
    )


def intraday_px_store(data_dir: str = INTRADAY_PX_DIR) -> PanelStore:
    """上午执行时点价 (不复权) 的标准 PanelStore, 读写共用."""
    return PanelStore(data_dir=data_dir, columns=list(INTRADAY_PX_COLS),
                      dtypes=INTRADAY_PX_DTYPES, name="intraday_px")
