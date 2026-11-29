"""
因子预处理算子 (去极值 / 标准化 / 中性化)

本模块只提供**计算**: 纯函数算子 + 可组合的 Step/Pipeline, 不碰任何 I/O、
不认识 dataset 目录、不读 registry。构建期按池子的取数 / 编排在
quantlib.factor.materialize (因子口径在 quantlib.factor.recipes / catalog)。

    ┌ 算子层 (纯函数)
    │     输入输出都是 (D 天 × A 只) 的 ndarray, 一行 = 一个截面, NaN = 缺失。
    │     >>> Z = neutralize(F, X=[ln_mv], groups=ind_codes)
    │
    └ 组合层 (Step / Pipeline)
          每个 Step 自己就是可调用对象, 单用和串起来用完全一样。
          >>> Pipeline([Winsorize("mad", 5), Neutralize(...), Standardize()])(F)
          >>> pipe[:2](F)                # 只跑到中性化前, 与完整结果做对照

宽表 DataFrame 进出会自动保留 index/columns; 长表 (asset, date, value) 用
`neutralize_frame` (中性化, 可选前后加去极值 / 标准化, 返回 Series) / `preprocess_frame`
(任意 pipeline) 直接进出, 内部转宽表算完再转回来。

--------------------------------------------------------------------------
关于中性化的几个约定
--------------------------------------------------------------------------
1. 被解释变量是**因子**, 不是收益:

       f_{i,t} = Σ_k γ_{k,t}·Ind_{i,k} + δ_t·ln(mv_{i,t}) + ε_{i,t}
       处理后因子 := ε_{i,t}

   整条流程不碰任何 label, 所以不存在未来函数。把 label 放进回归**左边**才是
   "因子收益率回归 (Fama-MacBeth)", 那是评估环节, 与这里无关。

2. 逐**截面**回归 (逐行), 不是时序回归。γ/δ 逐日重估, 允许时变。
   这也让增量更新天然精确: 每天的结果只依赖当天的截面, 没有 lookback。

3. 顺序: 去极值 → 中性化 → 再标准化。OLS 不抗离群, 先去极值; 残差的截面
   方差逐日不同 (被解释掉的比例每天不一样), 中性化后必须再标准化一次。

4. 行业哑变量取满秩一组、不额外加截距 (Σ_k Ind_k ≡ 1 已经张成截距)。
   实现走 Frisch-Waugh: 先组内去均值, 再对连续变量做小矩阵回归, 与直接对
   [哑变量, ln_mv] 做 OLS 数值等价, 但省掉逐日 4000×110 的 lstsq。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    # 算子
    "winsorize_mad", "winsorize_sigma", "winsorize_quantile",
    "zscore", "rank_pct", "rank_gauss", "neutralize", "group_demean",
    "encode_groups",
    # Step / Pipeline
    "Step", "Winsorize", "Standardize", "Neutralize", "Mask", "Pipeline",
    # 长表入口
    "neutralize_frame", "preprocess_frame", "to_wide", "to_long",
]


# =============================================================================
#  算子层
# -----------------------------------------------------------------------------
#  约定: 输入 A 是 (D, A) 的 float 数组, 一行 = 一个截面, NaN = 缺失。
#  所有算子都 NaN-safe、都不改输入 (返回新数组)、彼此独立。
#  逐日 groupby+apply 在 3300 天 × 5500 票 × 25 因子的规模下要跑几十分钟,
#  这里整块 numpy 化, 单因子全历史是秒级 —— 与 factor_review.py 的口径一致。
# =============================================================================

def _as2d(a) -> np.ndarray:
    """统一成 (D, A) float64 副本。单个截面 (1 维) 自动升维。"""
    arr = np.asarray(a, dtype="float64")
    return arr.reshape(1, -1).copy() if arr.ndim == 1 else arr.copy()


def winsorize_mad(A: np.ndarray, n: float = 5.0) -> np.ndarray:
    """MAD 去极值 (中位数 ± n·1.4826·MAD)。

    默认选 MAD 而不是 3σ: 均值和标准差本身就被离群值污染, 一只复权异常的票
    能把 σ 撑大到裁不掉任何东西。1.4826 是正态下 MAD → σ 的一致化常数。
    """
    A = _as2d(A)
    med = np.nanmedian(A, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(A - med), axis=1, keepdims=True)
    scale = n * 1.4826 * mad
    return np.clip(A, med - scale, med + scale)


def winsorize_sigma(A: np.ndarray, n: float = 3.0) -> np.ndarray:
    """均值 ± n·σ 去极值。分布接近正态时用, 一般不如 MAD 稳。"""
    A = _as2d(A)
    mu = np.nanmean(A, axis=1, keepdims=True)
    sd = np.nanstd(A, axis=1, keepdims=True)
    return np.clip(A, mu - n * sd, mu + n * sd)


def winsorize_quantile(A: np.ndarray, q: float = 0.01) -> np.ndarray:
    """分位数截尾 (双边各 q)。不假设任何分布, 但每天裁掉的票数固定。"""
    A = _as2d(A)
    lo = np.nanquantile(A, q, axis=1, keepdims=True)
    hi = np.nanquantile(A, 1 - q, axis=1, keepdims=True)
    return np.clip(A, lo, hi)


def zscore(A: np.ndarray) -> np.ndarray:
    """截面 Z-Score。σ=0 的截面只去均值, 不制造 inf。"""
    A = _as2d(A)
    mu = np.nanmean(A, axis=1, keepdims=True)
    sd = np.nanstd(A, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (A - mu) / np.where(sd > 0, sd, np.nan)
    flat = (sd <= 0) | ~np.isfinite(sd)
    if flat.any():
        out = np.where(flat, A - mu, out)
    return out


def rank_pct(A: np.ndarray) -> np.ndarray:
    """截面百分位秩 ∈ (0, 1]。NaN 保持 NaN。"""
    A = _as2d(A)
    rk = stats.rankdata(A, axis=1, nan_policy="omit")
    n = np.isfinite(A).sum(axis=1, keepdims=True).astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(A), rk / np.where(n > 0, n, np.nan), np.nan)


def rank_gauss(A: np.ndarray) -> np.ndarray:
    """秩 → 正态分位数 (rank inverse normal)。

    天然去极值 + 强制正态, 对任何单调变换不变。代价是丢掉了因子取值的
    "距离"信息 (只保留序): 下游是线性模型/OLS 中性化时通常是净收益;
    若因子尾部的幅度本身有意义 (如 RV), 慎用。
    """
    A = _as2d(A)
    p = rank_pct(A)
    n = np.isfinite(A).sum(axis=1, keepdims=True).astype("float64")
    # 减 0.5/n 而不是直接用 r/n, 避免最大值处 p=1 打到 +inf
    with np.errstate(invalid="ignore", divide="ignore"):
        p = p - 0.5 / np.where(n > 0, n, np.nan)
    return stats.norm.ppf(np.clip(p, 1e-6, 1 - 1e-6))


def encode_groups(
    labels: Sequence,
    fill: Optional[str] = "UNKNOWN",
) -> Tuple[np.ndarray, List[str]]:
    """把分组标签 (如行业名) 编码成 int, 返回 (codes, 分组名列表)。

    Args:
        fill: 缺失标签的归属。
            给字符串 (默认 "UNKNOWN") → 全部缺失票归进这一个桶, **留在样本里**;
            给 None → 编码成 -1, 中性化时这些票会被整体剔除。

    默认填充而不是剔除: A 股的行业表里缺失集中在退市票 (它们恰恰是历史样本的
    一部分), 直接剔掉会让处理后的因子只剩幸存者, 下游分层回测系统性偏乐观。
    代价是 UNKNOWN 桶混了各种真实行业, 组内去均值对它们只是个粗糙近似 ——
    这是"有偏但有样本"和"无偏但缺样本"之间的取舍, 前者更容易补救。
    """
    s = pd.Series(list(labels), dtype="object")
    if fill is not None:
        s = s.fillna(fill)
        codes, uniq = pd.factorize(s)                  # 无缺失, 不会出现 -1
    else:
        codes, uniq = pd.factorize(s, use_na_sentinel=True)   # 缺失 -> -1
    return codes.astype(np.intp), [str(u) for u in uniq]


def _group_stats(
    Z: np.ndarray, valid: np.ndarray, gcodes: np.ndarray, n_groups: int
) -> Tuple[np.ndarray, np.ndarray]:
    """逐日逐组求 (和, 计数)。gcodes 为 (D, A) 的非负 int。"""
    D = Z.shape[0]
    idx = (np.arange(D, dtype=np.intp)[:, None] * n_groups + gcodes).ravel()
    s = np.bincount(idx, weights=np.where(valid, Z, 0.0).ravel(), minlength=D * n_groups)
    c = np.bincount(idx, weights=valid.astype("float64").ravel(), minlength=D * n_groups)
    return s.reshape(D, n_groups), c.reshape(D, n_groups)


def group_demean(
    A: np.ndarray,
    groups: np.ndarray,
    n_groups: Optional[int] = None,
    min_group_size: int = 2,
) -> np.ndarray:
    """截面内按组去均值 (= 对一组满秩哑变量做回归取残差)。

    groups: (A,) 静态分组 或 (D, A) 时变分组, int 编码, 负数视为缺失。
    min_group_size: 当日样本数小于此值的组整组置 NaN。单票组的残差恒为 0,
        标准化后落在截面正中间 —— 那是个凭空捏造的中性信号, 必须剔掉。
    """
    A2 = _as2d(A)
    D, N = A2.shape
    g = np.asarray(groups)
    g2 = np.broadcast_to(g.reshape(1, -1) if g.ndim == 1 else g, (D, N))
    if n_groups is None:
        n_groups = int(g2.max()) + 1 if g2.size and g2.max() >= 0 else 1

    valid = np.isfinite(A2) & (g2 >= 0)
    gsafe = np.where(g2 >= 0, g2, 0).astype(np.intp)
    s, c = _group_stats(A2, valid, gsafe, n_groups)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / np.where(c > 0, c, np.nan)
    rows = np.arange(D)[:, None]
    out = A2 - mean[rows, gsafe]
    keep = valid & (c[rows, gsafe] >= min_group_size)
    return np.where(keep, out, np.nan)


def neutralize(
    F: np.ndarray,
    X: Optional[Sequence[np.ndarray]] = None,
    groups: Optional[np.ndarray] = None,
    n_groups: Optional[int] = None,
    min_group_size: int = 2,
    min_count: int = 100,
    ridge: float = 1e-8,
) -> np.ndarray:
    """截面中性化: 逐日把因子对行业/风格回归, 返回残差。

        f_{i,t} = Σ_k γ_{k,t}·Ind_{i,k} + Σ_j δ_{j,t}·x_{j,i,t} + ε_{i,t}

    Args:
        F: (D, A) 因子宽表。
        X: 连续解释变量列表, 每个都是 (D, A), 典型是 [ln(circ_mv)]。
           X 与 groups 都为空时退化成"只去截面均值"。
        groups: (A,) 或 (D, A) 行业编码, 负数 = 未知 (该票当日置 NaN)。
        min_count: 当日有效样本不足则整个截面置 NaN。截面太小的日子回归不可信,
                   留着只会给下游的 IC 序列添噪。
        ridge: Gram 阵求解的相对岭系数, 只为数值稳健 (如某日 ln_mv 在组内近乎无变化)。

    Returns:
        (D, A) 残差, 缺失位置为 NaN。**未标准化** —— 残差方差逐日不同,
        下游几乎总要再接一次 zscore, 但那是调用方的选择, 这里不替它决定。

    实现: Frisch-Waugh-Lovell。先按行业组内去均值 (等价于消掉全部哑变量),
    再对组内去均值后的连续变量做 J×J 的小回归 (J 通常 1~3), 逐日批量 solve。
    与直接对 [Ind, X] 做 lstsq 数值等价, 但把 D 次 (A×110) 的分解降成 D 次
    (J×J), 全历史从分钟级降到秒级。
    """
    Y = _as2d(F)
    D, N = Y.shape
    Xs = [_as2d(x) for x in (X or [])]
    for x in Xs:
        if x.shape != Y.shape:
            raise ValueError(f"解释变量形状 {x.shape} 与因子 {Y.shape} 不一致")

    # 1) 有效集合: 因子与所有解释变量都非 NaN (成对剔除, 不做插值)
    valid = np.isfinite(Y)
    for x in Xs:
        valid &= np.isfinite(x)
    if groups is not None:
        g = np.asarray(groups)
        g2 = np.broadcast_to(g.reshape(1, -1) if g.ndim == 1 else g, (D, N))
        valid &= (g2 >= 0)
    else:
        g2 = np.zeros((D, N), dtype=np.intp)   # 单一组 = 只保留截距
        n_groups = 1

    Ym = np.where(valid, Y, np.nan)
    Xm = [np.where(valid, x, np.nan) for x in Xs]

    # 2) 消掉行业哑变量 (含截距): 组内去均值
    Yd = group_demean(Ym, g2, n_groups, min_group_size)
    Xd = [group_demean(x, g2, n_groups, min_group_size) for x in Xm]
    valid &= np.isfinite(Yd)
    for x in Xd:
        valid &= np.isfinite(x)

    # 3) 对去均值后的连续变量做逐日 OLS (J×J 批量求解)
    if Xd:
        Yv = np.where(valid, Yd, 0.0)
        Xv = np.stack([np.where(valid, x, 0.0) for x in Xd], axis=-1)   # (D, A, J)
        G = np.einsum("daj,dak->djk", Xv, Xv)                            # (D, J, J)
        b = np.einsum("daj,da->dj", Xv, Yv)                              # (D, J)
        J = G.shape[1]
        # 岭正则只挡奇异, 量级取 Gram 迹的相对值, 对正常截面影响在 1e-8 量级
        tr = np.einsum("djj->d", G) / max(J, 1)
        G = G + (ridge * np.where(tr > 0, tr, 1.0))[:, None, None] * np.eye(J)
        beta = np.linalg.solve(G, b[..., None])[..., 0]                   # (D, J)
        resid = Yd - np.einsum("daj,dj->da", Xv, beta)
    else:
        resid = Yd

    # 4) 截面样本太少的日子整体作废
    out = np.where(valid, resid, np.nan)
    out[valid.sum(axis=1) < min_count] = np.nan
    return out


# =============================================================================
#  组合层: Step / Pipeline
# -----------------------------------------------------------------------------
#  每个 Step 都是独立可调用对象: Winsorize("mad", 5)(F) 直接就能用, 不需要
#  Pipeline; Pipeline 也只是把它们串起来, 没有额外语义。
# =============================================================================

WideLike = Union[np.ndarray, pd.DataFrame]


def _unwrap(x: WideLike) -> Tuple[np.ndarray, Optional[pd.DataFrame]]:
    return (x.values, x) if isinstance(x, pd.DataFrame) else (x, None)


def _rewrap(a: np.ndarray, ref: Optional[pd.DataFrame]) -> WideLike:
    if ref is None:
        return a
    return pd.DataFrame(a.astype("float32"), index=ref.index, columns=ref.columns)


class Step:
    """预处理步骤基类。子类只需实现 `apply(ndarray) -> ndarray`。"""

    def apply(self, A: np.ndarray) -> np.ndarray:      # pragma: no cover - 接口
        raise NotImplementedError

    def __call__(self, X: WideLike) -> WideLike:
        a, ref = _unwrap(X)
        return _rewrap(self.apply(a), ref)

    @staticmethod
    def _fmt(v) -> str:
        """数组只印形状 —— 直接 repr 会把整块 (D, A) 面板倒进日志。"""
        if isinstance(v, np.ndarray):
            return f"<{v.dtype} {v.shape}>"
        if isinstance(v, (list, tuple)) and any(isinstance(x, np.ndarray) for x in v):
            return "[" + ", ".join(Step._fmt(x) for x in v) + "]"
        return repr(v)

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={self._fmt(v)}" for k, v in vars(self).items()
                         if not k.startswith("_"))
        return f"{type(self).__name__}({args})"


# 子类统一 repr=False: dataclass 默认生成的 __repr__ 会覆盖上面的实现,
# 于是 print(pipeline) 会把掩码和风格暴露整块打出来。
@dataclass(repr=False)
class Winsorize(Step):
    """去极值。method: mad | sigma | quantile | none"""
    method: str = "mad"
    n: float = 5.0

    def apply(self, A: np.ndarray) -> np.ndarray:
        if self.method in (None, "none"):
            return _as2d(A)
        fn = {"mad": winsorize_mad, "sigma": winsorize_sigma,
              "quantile": winsorize_quantile}.get(self.method)
        if fn is None:
            raise ValueError(f"未知去极值方法: {self.method}")
        return fn(A, self.n)


@dataclass(repr=False)
class Standardize(Step):
    """标准化。method: zscore | rank | rank_gauss | none"""
    method: str = "zscore"

    def apply(self, A: np.ndarray) -> np.ndarray:
        if self.method in (None, "none"):
            return _as2d(A)
        fn = {"zscore": zscore, "rank": rank_pct, "rank_gauss": rank_gauss}.get(self.method)
        if fn is None:
            raise ValueError(f"未知标准化方法: {self.method}")
        return fn(A)


@dataclass(repr=False)
class Neutralize(Step):
    """中性化。解释变量在构造时绑定。"""
    X: Optional[Sequence[np.ndarray]] = None
    groups: Optional[np.ndarray] = None
    n_groups: Optional[int] = None
    min_group_size: int = 2
    min_count: int = 100

    def apply(self, A: np.ndarray) -> np.ndarray:
        return neutralize(A, self.X, self.groups, self.n_groups,
                          self.min_group_size, self.min_count)


@dataclass(repr=False)
class Mask(Step):
    """套用可交易掩码 (True = 保留)。放在最前面, 保证后续统计量只由可交易票决定。"""
    mask: np.ndarray = None

    def apply(self, A: np.ndarray) -> np.ndarray:
        return np.where(self.mask, _as2d(A), np.nan)


class Pipeline:
    """按顺序执行 Step。空 pipeline 是恒等变换。

    >>> pipe = Pipeline([Winsorize("mad", 5), Neutralize(X=[lnmv]), Standardize()])
    >>> out = pipe(factor_wide)
    >>> pipe[:2](factor_wide)          # 只跑前两步, 看中性化前长什么样
    """

    def __init__(self, steps: Sequence[Step] = ()):
        self.steps: List[Step] = [s for s in steps if s is not None]

    def __call__(self, X: WideLike) -> WideLike:
        a, ref = _unwrap(X)
        a = _as2d(a)
        for s in self.steps:
            a = s.apply(a)
        return _rewrap(a, ref)

    def __getitem__(self, i):
        return Pipeline(self.steps[i]) if isinstance(i, slice) else self.steps[i]

    def __len__(self) -> int:
        return len(self.steps)

    def __add__(self, other: "Pipeline") -> "Pipeline":
        return Pipeline(self.steps + list(other.steps))

    def __repr__(self) -> str:
        return "Pipeline([\n  " + ",\n  ".join(repr(s) for s in self.steps) + "\n])"


# =============================================================================
#  长表入口
# =============================================================================

def to_wide(df: pd.DataFrame, value_col: str,
            time_col: str = "date", asset_col: str = "asset") -> pd.DataFrame:
    return df.pivot(index=time_col, columns=asset_col, values=value_col).astype("float32")


def to_long(wide: pd.DataFrame, value_col: str,
            time_col: str = "date", asset_col: str = "asset") -> pd.DataFrame:
    out = wide.stack().rename(value_col).reset_index()
    out.columns = [time_col, asset_col, value_col]
    return out


def _wide_groups(
    df: pd.DataFrame, group_col: str, ref: pd.DataFrame,
    time_col: str, asset_col: str, fill: Optional[str],
) -> Tuple[np.ndarray, int]:
    """长表的分组列 → 与 ref 对齐的 (D, A) int 编码, 逐日取值 (行业可随时间变化)。

    面板里没有的格子编码为 -1 (那些格子的因子本来就是 NaN)。
    """
    codes, names = encode_groups(df[group_col].to_numpy(), fill=fill)
    G = np.full(ref.shape, -1, dtype=np.intp)
    G[ref.index.get_indexer(df[time_col]), ref.columns.get_indexer(df[asset_col])] = codes
    return G, len(names)


def preprocess_frame(
    df: pd.DataFrame,
    factor_cols: Union[str, Sequence[str]],
    pipeline: Pipeline,
    time_col: str = "date",
    asset_col: str = "asset",
    suffix: str = "",
) -> pd.DataFrame:
    """对长表的若干列跑同一条 pipeline, 结果写回长表。

    suffix="" 时原地覆盖; suffix="_n" 时新增 <col>_n 列并保留原列。
    """
    cols = [factor_cols] if isinstance(factor_cols, str) else list(factor_cols)
    out = df.copy()
    for c in cols:
        res = to_long(pipeline(to_wide(df, c, time_col, asset_col)),
                      "__v__", time_col, asset_col)
        out = out.merge(res, on=[time_col, asset_col], how="left")
        out[c + suffix] = out.pop("__v__")
    return out


def neutralize_frame(
    df: pd.DataFrame,
    factor_col: str,
    x_cols: Sequence[str] = (),
    group_col: Optional[str] = None,
    time_col: str = "date",
    asset_col: str = "asset",
    winsorize: str = "none",
    winsor_n: float = 5.0,
    standardize: str = "none",
    min_count: int = 100,
    min_group_size: int = 2,
    fill_group: Optional[str] = "UNKNOWN",
) -> pd.Series:
    """长表版 neutralize: 逐日把 factor_col 对 x_cols (+ group_col 行业) 回归取残差。

    解释变量和行业 (逐日取值, 可随时间变化) 直接取自同一张长表, 返回与 df.index
    对齐的 Series, 可以直接赋回去。默认只中性化; 要整套 去极值 → 中性化 → 标准化
    就传 winsorize / standardize (取值同 Winsorize / Standardize)。

    >>> df["f_neu"] = neutralize_frame(df, "f", ["rk_lnmv", "rk_RV"])
    >>> df["f_neu"] = neutralize_frame(df, "f", ["lnmv"], group_col="sw_l1",
    ...                                winsorize="mad", standardize="zscore")

    因子或任一解释变量非有限 (NaN / ±inf) 的行结果为 NaN, 不影响同日其他票;
    当日有效样本 < min_count 则整天为 NaN。其余约定见 neutralize。
    按池子批量取数 + 处理走 quantlib.factor.materialize.build_panel。
    """
    x_cols = list(x_cols)
    W = df.set_index([time_col, asset_col])[[factor_col] + x_cols].unstack(asset_col)   # 一次转宽表
    F = W[factor_col]
    X = [W[c].to_numpy("float64") for c in x_cols]
    groups, n_groups = None, None
    if group_col:
        groups, n_groups = _wide_groups(df, group_col, F, time_col, asset_col, fill_group)
    pipe = Pipeline([
        Winsorize(winsorize, winsor_n),
        Neutralize(X=X, groups=groups, n_groups=n_groups,
                   min_group_size=min_group_size, min_count=min_count),
        Standardize(standardize),
    ])
    R = pipe(F.to_numpy("float64"))
    rows, cols = F.index.get_indexer(df[time_col]), F.columns.get_indexer(df[asset_col])
    return pd.Series(R[rows, cols], index=df.index, name=factor_col)
