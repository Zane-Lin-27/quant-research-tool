"""
因子配方: 指标 → 因子 的声明式定义
==================================

dataset/feature 存的是**指标** (与用途无关的个股日频原值)。一个**因子**是在指标之上再加
"时序变换 + 股票池 + 去极值 / 中性化 / 标准化" 的口径, 这些口径在这里用 FactorRecipe 声明,
只存定义不存数据; 数据由 quantlib.factor.materialize.build_panel 按股票池现算并缓存。

    >>> from quantlib.factor.recipes import FactorRecipe
    >>> r = FactorRecipe("intraday_close_quantile_tsz20", source="intraday_close_quantile", transform="tsz20",
    ...                  sign=-1, horizon="5D", status="production")

处理顺序 (与 research/factor_eval/combo_prep.py 一致):
    1. 时序变换   在该票的全部行情行上做 (股票池过滤之前), 只用当前行及之前
    2. 池外置 NaN
    3. 截面        去极值 → 对 [lnmv + controls] 与行业回归取残差 → 标准化 (quantlib.factor.preprocess.neutralize_frame)

截面那一步的每一项都能按配方单独定 (默认 = MAD 5 倍去极值 → 对 ln 市值 + 申万一级中性化 → z-score):
    winsorize / winsor_n   去极值方法与倍数; "none" 不做
    neutralize_size        要不要对 ln(流通市值) 回归
    group                  按什么分组去均值: "sw_l1" (默认) / "sw_l2" / "sw_l3" / 自己登记的分组 (如股票聚类,
                           见本文件后半部分 register_group) / None 不分组
    controls               额外的回归变量 (指标名; "rank:<名>" 先取池内截面分位)
    interact               交互: 源指标 (时序变换后) 的池内截面分位 × 每个伙伴指标的池内截面分位, 乘积再取一次池内分位
                           (拉成均匀分布; 原值乘积右偏, 直接中性化会改变最高档), 再进入去极值 / 中性化;
                           伙伴写指标名, 前缀 "-" = 先取负 (如 "-TURN_20" = 换手越低分位越高); 伙伴用原值, 不做时序变换。
                           用于 "信号只在某种状态下才是信号" 的非线性 (线性 controls 控不掉), 例: 大单吸筹 × 低换手
    blend                  等权合成: 源指标 (时序变换后) 与每个伙伴各自 池内分位 → 对 [lnmv] 与 group 中性化 (按本配方的
                           neutralize_size / group, 不含 controls) → 标准化 (z), 再相加 (伙伴缺失记 0, 源缺失记 NaN), 和再进入
                           去极值 / 中性化 / 标准化。伙伴写法同 interact ("-" 取负)。与 interact 的区别: 各成分先去掉市值行业再合成,
                           适合成分本身和市值强相关的情形 (例: kpath_illiq 原始分位与市值高度相关, 乘积版的最高档几乎全是市值效应,
                           research/quiet_small/s0/recipe_check.py: 小票池 Top-50 样本外 +2.9% vs 相加 +6.3%)。不能与 interact 同时用
    standardize            zscore / rank / rank_gauss / none
临时想整批换一种口径看看, 不用改目录: build_panel(..., overrides={"group": "sw_l3"})。

时序变换 (transform, 多步用 "|" 串联, 如 "log|ma20"):
    raw        原值
    log        ln(x + log_offset); x + log_offset <= 0 记 NaN。offset 必须显式给常数, 不从样本里估
    ma<N>      过去 N 行均值 (含当前行, 至少 ceil(0.6N) 个有效值)
    tsz<N>     (x − 前 N 行均值) / 前 N 行标准差, 窗口不含当前行 (当前值相对自己过去 N 天算不算大);
               窗口内近似常数 (标准差 <= 1e-6 × |均值|) 记 NaN
    tsrank<N>  当前值在过去 N 行 (含当前行) 里的百分位

已有的配方集中在 quantlib/factor/catalog.py。

中性化分组 (本文件后半部分)
--------------------------
FactorRecipe.group 写的是一个**分组名**, 中性化时按它逐日分组去均值。默认 "sw_l1" (申万一级);
内置还有 "sw_l2" / "sw_l3"; 其它分法 (股票聚类、自定义行业、风格分桶 ...) 先登记一次:

    from quantlib.factor.recipes import register_group, snapshot_labels
    register_group("clu30", snapshot_labels("research/clustering/output/labels_trk.parquet",
                                            column="clu30_trk_h1", date_col="rdate"), version="2026-11")

之后就和内置分组一样用:

    FactorRecipe("RV_clu", "RV_intraday", group="clu30")                    # 单个配方换分组
    build_panel(COMBO13, universe="ALL", overrides={"group": "clu30"})      # 整批临时换, 不改目录
    build_panel(COMBO13, extra=("lnmv", "sw_l1", "clu30"))                  # 把标签带进面板, 下游自己用

约定:
    * loader(start, end) 返回长表 [asset, date, <name>], date 为 datetime64, 一行一个 (票, 交易日)。
      标签必须是当日收盘时已知的 (逐日的行业 / 月末才重估一次的聚类都满足, 后者用 snapshot_labels 展开)。
    * 某票某天没有标签时, 面板里记成 "UNKNOWN" 一组 —— 留在样本里而不是剔掉, 理由见
      quantlib.factor.preprocess.encode_groups。
    * version 进因子缓存的键: 标签重算了就换一个 version, 用到它的缓存自动失效。
      内置的申万分组不单独记版本 (随 materialize.UNIVERSE_VERSION)。
    * 登记只在当前进程有效 —— 写在研究脚本开头, 或放进一个被各脚本 import 的公共模块里。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

__all__ = ["FactorRecipe", "apply_transform", "parse_transform", "STATUSES", "ROLES",
           "GroupSource", "register_group", "unregister_group", "get_group", "group_names", "load_group",
           "snapshot_labels", "DEFAULT_GROUP", "UNKNOWN"]

STATUSES = ("candidate", "production", "rejected")
ROLES = ("alpha", "risk", "descriptor")
_STEP = re.compile(r"^(raw|log|ma|tsz|tsrank)(\d*)$")
# 不影响计算结果的字段: 改它们不会让缓存失效
_META_FIELDS = ("sign", "horizon", "role", "family", "status", "note", "evidence")


def parse_transform(spec: str) -> List[Tuple[str, int]]:
    """"log|ma20" → [("log", 0), ("ma", 20)]; 不认识的写法直接报错。"""
    steps = []
    for part in (spec or "raw").split("|"):
        m = _STEP.match(part.strip())
        if not m:
            raise ValueError(f"无法解析的时序变换 {part!r} (支持 raw / log / ma<N> / tsz<N> / tsrank<N>, 用 | 串联)")
        op, n = m.group(1), int(m.group(2) or 0)
        if op in ("ma", "tsz", "tsrank") and n < 2:
            raise ValueError(f"{op} 需要窗口 >= 2, 如 {op}20")
        if op in ("raw", "log") and n:
            raise ValueError(f"{op} 不带窗口")
        steps.append((op, n))
    return steps


def apply_transform(x: pd.Series, asset: pd.Series, spec: str, log_offset: float = 0.0) -> pd.Series:
    """按 spec 逐步做时序变换。x / asset 行对齐, 且已按 (asset, date) 排好序; 窗口不跨票。"""
    x = x.astype("float64").replace([np.inf, -np.inf], np.nan)
    key = asset.to_numpy()
    roll = lambda s, fn: s.groupby(key, sort=False).transform(fn)
    for op, n in parse_transform(spec):
        if op == "log":
            v = x + log_offset
            x = np.log(v.where(v > 0))
        elif op == "ma":
            x = roll(x, lambda s: s.rolling(n, min_periods=int(math.ceil(0.6 * n))).mean())
        elif op == "tsz":
            mu = roll(x, lambda s: s.shift(1).rolling(n).mean())
            sd = roll(x, lambda s: s.shift(1).rolling(n).std())
            # 窗口内是常数时真实 sd = 0, 但 pandas 的滚动方差是递推算的, 会留下 ~1e-8 量级的残差, 而且残差大小
            # 取决于序列从哪天开始 —— 同一天的结果会随取数起点变 (NaN 或一个巨大的 z)。这里统一记 NaN。
            sd = sd.where(sd > 1e-6 * mu.abs())
            x = ((x - mu) / sd).replace([np.inf, -np.inf], np.nan)
        elif op == "tsrank":
            x = roll(x, lambda s: s.rolling(n).rank(pct=True))
    return x


@dataclass(frozen=True)
class FactorRecipe:
    """一个因子的完整口径。前半是计算口径 (进缓存键), 后半是元信息 (不进)。"""

    name: str                               # 因子名 (面板里的列名), 目录内唯一
    source: str                             # 输入指标: dataset/feature 里的名字
    transform: str = "raw"                  # 时序变换, 见模块头
    log_offset: float = 0.0                 # log 步的常数偏移
    winsorize: str = "mad"                  # mad | sigma | quantile | none
    winsor_n: float = 5.0
    neutralize_size: bool = True            # 对 ln(流通市值) 中性化
    group: Optional[str] = "sw_l1"          # 中性化的分组: 分组名 (见下方 register_group: sw_l1 / sw_l2 / sw_l3 /
                                            # 登记的自定义分组, 逐日取值); None = 不做分组中性化
    controls: Tuple[str, ...] = ()          # 额外的中性化变量: 指标名, "rank:<名>" = 先取池内截面分位
    interact: Tuple[str, ...] = ()          # 交互伙伴: 指标名 ("-" 前缀取负); 源分位 × 伙伴分位 (池内), 见模块头
    blend: Tuple[str, ...] = ()             # 等权合成伙伴: 各成分先分位 + 市值行业中性化 + z, 再相加, 见模块头
    standardize: str = "zscore"             # zscore | rank | rank_gauss | none
    min_count: int = 100                    # 当日池内有效样本不足则整天作废
    # ---- 元信息 ----
    sign: int = 0                           # 预期方向: +1 越大越好, −1 越小越好, 0 未定
    horizon: str = ""                       # 主要适用的持有期, 如 "5D"
    role: str = "alpha"                     # alpha | risk | descriptor
    family: str = ""                        # 因子类别 (同类别内相关高, 选组合时先按类别取舍); 取值见 catalog.FAMILIES
    status: str = "candidate"               # candidate | production (某个策略在用) | rejected
    note: str = ""                          # 一句话结论 / 否决原因
    evidence: str = ""                      # 出处: 研究脚本 / 报告链接

    def __post_init__(self):
        parse_transform(self.transform)
        if self.status not in STATUSES:
            raise ValueError(f"{self.name}: status 只能是 {STATUSES}")
        if self.role not in ROLES:
            raise ValueError(f"{self.name}: role 只能是 {ROLES}")
        if self.sign not in (-1, 0, 1):
            raise ValueError(f"{self.name}: sign 只能是 -1 / 0 / 1")
        object.__setattr__(self, "controls", tuple(self.controls))
        object.__setattr__(self, "interact", tuple(self.interact))
        object.__setattr__(self, "blend", tuple(self.blend))
        if self.interact and self.blend:
            raise ValueError(f"{self.name}: interact 与 blend 不能同时用")

    # ---- 计算口径 ----
    def processing(self) -> dict:
        d = asdict(self)
        for k in _META_FIELDS:
            d.pop(k)
        d["controls"] = list(self.controls)
        if self.interact:                   # 空的不进指纹: 加这个字段之前的配方键 (和已有缓存) 不变
            d["interact"] = list(self.interact)
        else:
            d.pop("interact")
        if self.blend:                      # 同上: 空的不进指纹
            d["blend"] = list(self.blend)
        else:
            d.pop("blend")
        return d

    def key(self) -> str:
        """计算口径的指纹; 元信息 (方向 / 状态 / 备注) 改了不变。"""
        return hashlib.sha1(json.dumps(self.processing(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def inputs(self) -> List[str]:
        """用到的指标名 (source + controls), 用来查版本。"""
        return [self.source] + [c.split(":", 1)[-1] for c in self.controls] + [p.lstrip("-") for p in self.interact + self.blend]

    def lookback(self) -> int:
        """时序变换需要往前多读的行数。"""
        return sum(n + (1 if op == "tsz" else 0) for op, n in parse_transform(self.transform))

    def to_dict(self) -> dict:
        return {**asdict(self), "controls": list(self.controls), "interact": list(self.interact), "blend": list(self.blend)}


# =============================================================================
#  中性化分组的来源: 名字 → (asset, date) 上的分组标签
# =============================================================================
DEFAULT_GROUP = "sw_l1"
UNKNOWN = "UNKNOWN"
_KEYS = ["asset", "date"]

GroupLoader = Callable[[str, Optional[str]], pd.DataFrame]


@dataclass(frozen=True)
class GroupSource:
    """一种分组方式: 名字 + 取数函数 + 版本."""
    name: str
    loader: GroupLoader
    version: str = "1"
    builtin: bool = False
    description: str = ""


def _sw_loader(level: int) -> GroupLoader:
    col = f"sw_l{level}"

    def load(start: str, end: Optional[str] = None) -> pd.DataFrame:
        from quantlib.data.base import load_sw_industry
        return load_sw_industry(start_date=start, end_date=end)[_KEYS + [col]]
    return load


_GROUPS: Dict[str, GroupSource] = {
    f"sw_l{k}": GroupSource(f"sw_l{k}", _sw_loader(k), builtin=True, description=f"申万 (SW2021) {'一二三'[k - 1]}级行业, 逐日")
    for k in (1, 2, 3)
}


def register_group(name: str, loader: GroupLoader, version: str = "1", description: str = "",
                   overwrite: bool = False) -> GroupSource:
    """登记一种分组方式, 之后可以写进 FactorRecipe.group / build_panel 的 overrides / extra.

    loader(start, end) → 长表 [asset, date, <name>] (列名不叫 <name> 时取第三列并改名)。
    同名已登记时默认报错; overwrite=True 覆盖 (内置的申万分组不能覆盖)。
    """
    if name in ("lnmv", "in_uni", *_KEYS) or not name:
        raise ValueError(f"分组名 {name!r} 与面板的固定列冲突")
    old = _GROUPS.get(name)
    if old is not None and (old.builtin or not overwrite):
        raise ValueError(f"分组 {name!r} 已存在" + (" (内置)" if old.builtin else ", 要覆盖请传 overwrite=True"))
    src = GroupSource(name, loader, str(version), builtin=False, description=description)
    _GROUPS[name] = src
    return src


def unregister_group(name: str) -> None:
    """撤销一个登记的分组 (内置的不能撤)."""
    if name in _GROUPS and _GROUPS[name].builtin:
        raise ValueError(f"{name!r} 是内置分组")
    _GROUPS.pop(name, None)


def get_group(name: str) -> GroupSource:
    if name not in _GROUPS:
        raise KeyError(f"未登记的分组 {name!r}; 已有: {group_names()}。自定义分组先用 "
                       f"quantlib.factor.recipes.register_group 登记")
    return _GROUPS[name]


def group_names() -> List[str]:
    return sorted(_GROUPS)


def load_group(name: str, start: str, end: Optional[str] = None) -> pd.DataFrame:
    """[start, end] 内的分组标签, 长表 [asset, date, <name>]; (asset, date) 唯一, 标签为字符串, 无缺失行.

    没有标签的 (票, 日) 不在返回表里 —— 左连接到面板后是 NaN, 由调用方记成 UNKNOWN。
    """
    src = get_group(name)
    df = src.loader(start, end)
    if name not in df.columns:
        other = [c for c in df.columns if c not in _KEYS]
        if len(other) != 1:
            raise ValueError(f"分组 {name!r} 的 loader 应返回 [asset, date, {name}], 实际列: {list(df.columns)}")
        df = df.rename(columns={other[0]: name})
    df = df[_KEYS + [name]].dropna(subset=[name])
    if df.duplicated(_KEYS).any():
        raise ValueError(f"分组 {name!r} 的标签里 (asset, date) 有重复, 一只票一天只能属于一组")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out[name] = out[name].astype(str)
    return out


def snapshot_labels(path: str, column: str, date_col: str = "date", asset_col: str = "asset",
                    max_age_days: Optional[int] = 62) -> GroupLoader:
    """把"隔一段时间才重估一次"的标签快照 (如月末聚类) 展开到每个交易日, 返回可登记的 loader.

    path: parquet, 至少有 [asset_col, date_col, column], 每个 date_col 是一期完整的快照。
    交易日 X 用**不晚于 X 的最近一期**快照 (不看未来); 那一期里没有的票当天无标签。快照距 X 超过
    max_age_days 天视为断档, 当天不给标签 (None = 不限)。
    """
    def load(start: str, end: Optional[str] = None) -> pd.DataFrame:
        from quantlib.data.store import trading_calendar
        snap = pd.read_parquet(path, columns=[asset_col, date_col, column])
        snap = snap.rename(columns={asset_col: "asset", date_col: "snap_date"}).dropna(subset=[column])
        snap["snap_date"] = pd.to_datetime(snap["snap_date"])
        days = trading_calendar(start, end)
        snap_dates = np.sort(snap["snap_date"].unique())
        pos = np.searchsorted(snap_dates, days.values, side="right") - 1
        ok = pos >= 0
        m = pd.DataFrame({"date": days[ok], "snap_date": snap_dates[pos[ok]]})
        if max_age_days is not None:
            m = m[(m["date"] - m["snap_date"]).dt.days <= max_age_days]
        out = m.merge(snap, on="snap_date")
        return out[["asset", "date", column]]
    return load
