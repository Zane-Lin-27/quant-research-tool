"""
因子评估与合成的统计工具 (纯函数, 不碰 I/O、不画图)
==================================================

    截面分组 / 相关
        quantile_labels(x, quantiles, by)      截面分档标签 1..q (并列值同档)
        grouped_corr(x, y, by, rank)           逐组相关系数 (rank=True 即 Spearman, IC 用)
        rowwise_corr(a, b)                     两张 (天 × 票) 宽表逐行相关
    重叠持有期
        holding_step(exposure_days)            持有一期占用的调仓间隔
        tranche_returns / tranche_nav          每天建仓、持有 N 日的重叠收益 → 不重叠子序列 / 可实现净值
    显著性
        newey_west_t(x, lags)                  均值的 Newey-West t 值
    逐截面回归 / Fama-MacBeth
        cross_sectional_ols(data, y, x_cols)   每个截面一次 OLS, 返回逐日系数 (CrossSectionalOLS)
        fama_macbeth(...)                      同上 + 系数均值 / NW t 汇总
    多因子合成 (全程不看未来)
        ic_series → rolling_ic_weights → composite_score

组内排秩 group_rank 在 quantlib.factor.accelerator (numba)。

逐截面回归
----------
    res = fama_macbeth(panel, y="fwd_open1_close_h5", x_cols=["f", "rk_RV", "lnmv"],
                       transform={"f": "rank", "lnmv": "zscore"}, min_obs=100)
    res.coefs                 # 逐日系数, index=date
    res.summary(lags=4)       # 系数均值 / NW t / >0 占比

每个截面 (默认每天) 各做一次 OLS:  y_i = a + Σ_j b_j·x_{j,i} + e_i, 系数的时间序列均值就是
Fama-MacBeth 估计, t 值用 Newey-West 修正 (N 日前瞻收益逐日滚动时相邻截面重叠, lags 取 N−1)。
这里的被解释变量通常是**前瞻收益** (评估环节)。把因子放在左边、对风格取残差的是中性化,
在 quantlib.factor.preprocess, 不是一回事。

实现: 不逐日循环。先按截面累加出各自的 X'X / X'y (每个元素一次 np.bincount), 再对 (截面数, p, p)
的小矩阵批量求解 —— 3000 个截面 × 5000 只票 × 5 个变量约 1 秒, 逐日 lstsq 要几十秒。

多因子合成
----------
    panel = build_panel(COMBO13, universe="ALL", start="20150101")           # 中性化后的 z 值面板
    panel = panel.merge(fwd, on=["asset", "date"])                           # 加一列前瞻收益
    ic = ic_series(panel, COMBO13, "fwd_open1_close_h5")                     # 逐日 Rank IC, 一列一个因子
    w = rolling_ic_weights(ic, lag=5, window=250, min_periods=120)           # 只用已兑现的 IC
    panel["score"] = composite_score(panel, w)                               # Σ w·z / Σ|w|

三步各自独立, 权重表也可以自己造 (等权、固定方向、别的模型的输出), 只要是 index=日期、columns=因子名。

**lag 是防前视的关键**: T 日的 N 日前瞻收益要到平仓那根 bar 收盘才知道, 所以 T 日的 IC 最早在
T + exit_offset 日收盘后可用 (exit_offset 见 quantlib.data.labels.LabelSpec, 如 open→close 5 日
= 5)。rolling_ic_weights 把 IC 序列整体后移 lag 天再滚动, lag 小于 exit_offset 就是用了未来收益。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from quantlib.factor.accelerator import group_rank

__all__ = [
    "group_codes", "group_rank", "quantile_labels", "grouped_corr", "rowwise_corr",
    "holding_step", "trim_nan_edges", "tranche_returns", "tranche_nav", "newey_west_t",
    "CrossSectionalOLS", "cross_sectional_ols", "fama_macbeth", "TRANSFORMS",
    "ic_series", "rolling_ic_weights", "composite_score", "WEIGHT_SCHEMES",
]


# =============================================================================
#  截面分组 / 相关
# =============================================================================
def group_codes(x: pd.Series, by):
    """分组键 → (每行组号 ndarray, 组标签 Index); 键为空的行组号为 -1, 组按键排序."""
    gb = x.groupby(by, sort=True)
    return gb.ngroup().to_numpy(), gb.size().index


def quantile_labels(x: pd.Series, quantiles: int, by=None) -> pd.Series:
    """截面分组标签 1..quantiles: 按平均秩落在第几个 1/quantiles 区间.

    并列值 (同一因子值) 总在同一组, 组别含义固定 —— 第 q 组就是秩落在第 q 个十分之一的那些票,
    并列块跨边界时整块按平均秩归组, 那天别的组会少几只甚至为空。
    不用 pd.qcut(duplicates="drop"): 边界重复时它会合并分组并从 1 重新编号, 当天的最高组被标成
    Q9 或更小, 和别的日子的 Q9 混在一起 (离散值多的因子, 如短窗口时序分位, 会被系统性错标)。
    连续因子与 qcut 的结果只在边界上差一只。
    by: 分组键 (如日期), 给了就在每组内各自分档。
    """
    codes = np.zeros(len(x), dtype=np.int64) if by is None else group_codes(x, by)[0]
    r = group_rank(x.to_numpy(dtype="float64"), codes)
    ok = ~np.isnan(r)
    n = np.bincount(codes[ok], minlength=codes.max() + 1)
    return pd.Series(np.ceil(r / np.where(ok, n[np.maximum(codes, 0)], 1) * quantiles).clip(1, quantiles),
                     index=x.index, name=x.name)


def grouped_corr(x: pd.Series, y: pd.Series, by, rank: bool = False) -> pd.Series:
    """每组内 x 与 y 的相关系数, 只用两者都非空的行; rank=True 即 Spearman.

    等价于逐组 stats.spearmanr(nan_policy="omit") / pearsonr; 组内任一方无波动 (含有效样本 < 2) 为 NaN。
    """
    codes, labels = group_codes(x, by)
    xv, yv = x.to_numpy(dtype="float64"), y.to_numpy(dtype="float64")
    m = ~np.isnan(xv) & ~np.isnan(yv) & (codes >= 0)
    xv, yv = np.where(m, xv, np.nan), np.where(m, yv, np.nan)
    if rank:
        xv, yv = group_rank(xv, codes), group_rank(yv, codes)
    k = len(labels)
    c = np.where(m, codes, k)                                   # 无效行丢进第 k 个桶
    cnt = np.bincount(c, minlength=k + 1)[:k]
    bsum = lambda w: np.bincount(c, weights=np.where(m, w, 0.0), minlength=k + 1)[:k]
    with np.errstate(invalid="ignore", divide="ignore"):
        dx = xv - (bsum(xv) / cnt)[np.minimum(c, k - 1)]
        dy = yv - (bsum(yv) / cnt)[np.minimum(c, k - 1)]
        den = np.sqrt(bsum(dx * dx) * bsum(dy * dy))
        r = bsum(dx * dy) / np.where(den > 1e-12 * np.maximum(cnt, 1), den, np.nan)
    return pd.Series(r, index=labels)


def rowwise_corr(a: np.ndarray, b: np.ndarray, min_count: int = 2) -> np.ndarray:
    """两张 (D, A) 宽表逐行的 Pearson 相关, 只用两者都有限的格子.

    有效样本 < min_count 或任一方无波动的行为 NaN。先排好秩再传进来就是 Spearman。
    """
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(m, a, 0.0)
        b = np.where(m, b, 0.0)
        a = np.where(m, a - (a.sum(axis=1) / n)[:, None], 0.0)
        b = np.where(m, b - (b.sum(axis=1) / n)[:, None], 0.0)
        den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        r = (a * b).sum(axis=1) / np.where(den > 1e-12 * np.maximum(n, 1), den, np.nan)
    return np.where(n >= min_count, r, np.nan)


# =============================================================================
#  重叠持有期: 分批建仓净值
#  每个信号日都建仓、持有 N 日的收益序列彼此重叠 —— 直接 cumprod 等于每天把全部资金
#  复利 N 次, 直接做 t 检验则把 N 个高度相关的样本当成独立的。
# =============================================================================
def holding_step(exposure_days: float) -> int:
    """持有一期占用的调仓间隔 (交易日): 平仓后按同一口径最早能重新建仓的间隔.

    open→open N 日 = N; open→close 1 日 (T+1 open → T+2 close, 暴露 2.0 天) = 2。
    """
    return max(1, int(np.ceil(exposure_days - 1e-9)))


def trim_nan_edges(ret: pd.Series) -> pd.Series:
    """去掉首尾没有收益的日期."""
    if not ret.notna().any():
        return ret.iloc[:0]
    return ret.loc[ret.first_valid_index():ret.last_valid_index()]


def tranche_returns(ret: pd.Series, step: int) -> List[np.ndarray]:
    """重叠收益拆成 step 个错开的不重叠子序列 (第 k 个取第 k, k+step, ... 期), 缺失按 0 计."""
    r = trim_nan_edges(ret).fillna(0.0).to_numpy(dtype=float)
    return [r[k::step] for k in range(min(step, len(r)))]


def tranche_nav(ret: pd.Series, step: int) -> pd.Series:
    """把"每个信号日建仓、持有 step 天"的重叠收益折成可实现的日频净值.

    资金等分 step 份, 第 k 份只在第 k, k+step, k+2·step ... 个信号日调仓 (不重叠、复利),
    净值 = 各份净值的平均 (同 alphalens)。按建仓信号日标注, step=1 时就是 (1+ret).cumprod()。
    首尾无收益的日期 (如末 N 日前瞻收益未兑现) 截掉, 中间缺失按 0 计。
    只用来画净值 / 看期末水平: 它的日差分把一份资金 N 日的收益记在一天里, 不能拿来
    算波动率 / 夏普 (用 tranche_returns)。
    """
    s = trim_nan_edges(ret)
    r = s.fillna(0.0).to_numpy(dtype=float)
    n = len(r)
    navs = np.ones((step, n))
    for k in range(min(step, n)):
        idx = np.arange(k, n, step)
        filled = np.zeros(n)
        filled[idx] = np.log1p(r[idx])
        navs[k] = np.exp(np.cumsum(filled))
    return pd.Series(navs.mean(axis=0), index=s.index, name=ret.name)


# =============================================================================
#  显著性
# =============================================================================
def newey_west_t(x, lags: int) -> float:
    """均值的 Newey-West (Bartlett 核) t 值; lags=0 时为普通 t (ddof=1)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.nan
    if lags <= 0:
        return x.mean() / (x.std(ddof=1) / np.sqrt(n))
    d = x - x.mean()
    v = d @ d / n
    for l in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - l / (lags + 1)) * (d[l:] @ d[:-l]) / n
    return x.mean() / np.sqrt(v / n)


# =============================================================================
#  逐截面回归 / Fama-MacBeth (向量化)
# =============================================================================
TRANSFORMS = ("rank", "zscore")
_ZERO_VAR_TOL = 1e-10          # 截面内方差 / 二阶矩 低于它就当这个变量当天没有变化


@dataclass
class CrossSectionalOLS:
    """逐截面 OLS 的结果; 系数表每行一个截面."""

    coefs: pd.DataFrame        # index=截面, columns=[const,] + x_cols; 样本不足的截面整行 NaN
    nobs: pd.Series            # 每个截面的有效样本数 (y 与全部 x 都有限的行)
    r2: pd.Series              # 每个截面的 R² (有截距时为中心化口径)

    def summary(self, lags: int = 0) -> pd.DataFrame:
        """系数的时间序列统计 (Fama-MacBeth): 均值 / 标准差 / t / 有效截面数 / >0 占比.

        lags: Newey-West 滞后阶数。N 日前瞻收益逐日滚动时取 N−1 (持有期按 holding_step 算);
              0 即普通 t 检验。
        """
        c = self.coefs
        return pd.DataFrame({
            "coef": c.mean(),
            "std": c.std(),
            "t": [newey_west_t(c[k].to_numpy(), lags) for k in c.columns],
            "n": c.notna().sum(),
            "pos_ratio": (c > 0).sum() / c.notna().sum(),
        })


def _transform_in_group(x: np.ndarray, codes: np.ndarray, n_groups: int, mode: str) -> np.ndarray:
    """截面内变换: rank → 百分位秩 − 0.5 (落在 ±0.5 内); zscore → (x − 均值) / 标准差 (ddof=1)."""
    if mode == "rank":
        return group_rank(x, codes, pct=True) - 0.5
    if mode == "zscore":
        n = np.bincount(codes, minlength=n_groups)
        mean = np.bincount(codes, weights=x, minlength=n_groups) / np.maximum(n, 1)
        d = x - mean[codes]
        var = np.bincount(codes, weights=d * d, minlength=n_groups) / np.maximum(n - 1, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return d / np.sqrt(np.where(var > 0, var, np.nan))[codes]     # 当天无波动 → NaN, 下面按零方差处理
    raise ValueError(f"未知变换 {mode!r}, 可选 {TRANSFORMS}")


def cross_sectional_ols(
    data: pd.DataFrame,
    y: str,
    x_cols: Sequence[str],
    by: Union[str, Sequence] = "date",
    add_const: bool = True,
    transform: Union[None, str, Dict[str, str]] = None,
    min_obs: Optional[int] = None,
    weight_col: Optional[str] = None,
) -> CrossSectionalOLS:
    """逐截面 OLS:  y ~ [1 +] x_cols, 每个截面一组系数.

    Args:
        data: 长表, 一行一个 (截面, 个体)。
        y / x_cols: 被解释变量与解释变量的列名。任何一个非有限 (NaN / ±inf) 的行不参与回归。
        by: 截面的分组键, 列名或与 data 等长的数组 (默认按 date)。
        add_const: 加截距 (输出里列名 const)。
        transform: 回归前在**每个截面的有效样本内**对解释变量做的变换, 一个字符串 (全部变量) 或
            {列名: 变换}: "rank" 百分位秩 − 0.5, "zscore" 标准化。变换后各变量量纲一致, 系数可直接比大小。
        min_obs: 截面有效样本数下限, 不足的截面系数整行 NaN; 默认 参数个数 + 10。
        weight_col: 给了就做 WLS (权重须为正, 如流通市值的平方根)。

    解释变量在某个截面内没有变化 (如某个哑变量当天全为 0) 时, 它当天的系数记 NaN, 其余变量照常估计;
    变量之间共线时取最小范数解 (同 np.linalg.lstsq)。
    """
    x_cols = list(x_cols)
    if not x_cols:
        raise ValueError("x_cols 不能为空")
    modes = {c: transform for c in x_cols} if isinstance(transform, str) else dict(transform or {})
    unknown = set(modes) - set(x_cols)
    if unknown:
        raise KeyError(f"transform 里有不在 x_cols 的列: {sorted(unknown)}")

    key = data[by] if isinstance(by, str) else by
    codes, labels = pd.factorize(np.asarray(key), sort=True)
    labels = pd.Index(labels, name=by if isinstance(by, str) else None)
    Y = data[y].to_numpy(dtype="float64")
    X = data[x_cols].to_numpy(dtype="float64")
    ok = np.isfinite(Y) & np.isfinite(X).all(axis=1) & (codes >= 0)
    if weight_col is not None:
        w = data[weight_col].to_numpy(dtype="float64")
        ok &= np.isfinite(w) & (w > 0)
    Y, X, codes = Y[ok], X[ok].copy(), codes[ok]
    w = w[ok] if weight_col is not None else None

    D, k = len(labels), len(x_cols)
    p = k + (1 if add_const else 0)
    min_obs = p + 10 if min_obs is None else int(min_obs)
    for j, c in enumerate(x_cols):
        if modes.get(c):
            X[:, j] = np.nan_to_num(_transform_in_group(X[:, j], codes, D, modes[c]), nan=0.0)

    def gsum(v: np.ndarray) -> np.ndarray:                 # 逐截面 (加权) 求和
        return np.bincount(codes, weights=v if w is None else v * w, minlength=D)

    nobs = np.bincount(codes, minlength=D)
    sw = nobs.astype("float64") if w is None else gsum(np.ones(len(Y)))
    safe_sw = np.where(sw > 0, sw, 1.0)

    # 有截距时先在截面内去均值再解 (X'X 条件数小得多), 截距由 ȳ − x̄'b 还原
    mean_y = gsum(Y) / safe_sw if add_const else np.zeros(D)
    mean_x = np.column_stack([gsum(X[:, j]) / safe_sw for j in range(k)]) if add_const else np.zeros((D, k))
    Yc = Y - mean_y[codes]
    Xc = X - mean_x[codes]

    Sxx = np.empty((D, k, k))
    for i in range(k):
        for j in range(i + 1):
            Sxx[:, i, j] = Sxx[:, j, i] = gsum(Xc[:, i] * Xc[:, j])
    Sxy = np.column_stack([gsum(Xc[:, j] * Yc) for j in range(k)])
    Syy = gsum(Yc * Yc)
    raw2 = np.column_stack([gsum(X[:, j] * X[:, j]) for j in range(k)])        # 未去均值的二阶矩, 定零方差的尺度

    diag = np.einsum("dii->di", Sxx)
    no_var = diag <= _ZERO_VAR_TOL * np.maximum(raw2, np.finfo(float).tiny)
    # 零方差的变量从方程里拿掉 (对应行列清零, pinv 给它 0 系数), 其余变量的估计不受影响
    live = ~no_var
    Sxx_live = Sxx * live[:, :, None] * live[:, None, :]
    beta = np.einsum("dij,dj->di", np.linalg.pinv(Sxx_live, hermitian=True), Sxy * live)

    with np.errstate(invalid="ignore", divide="ignore"):
        sse = Syy - np.einsum("di,di->d", beta, Sxy)
        r2 = np.where(Syy > 0, 1.0 - sse / Syy, np.nan)

    enough = nobs >= min_obs
    beta = np.where(no_var, np.nan, beta)
    beta[~enough] = np.nan
    cols, parts = list(x_cols), [beta]
    if add_const:
        const = mean_y - np.einsum("di,di->d", mean_x, np.nan_to_num(beta))
        const[~enough] = np.nan
        cols, parts = ["const"] + cols, [const[:, None], beta]
    return CrossSectionalOLS(
        coefs=pd.DataFrame(np.column_stack(parts), index=labels, columns=cols),
        nobs=pd.Series(nobs, index=labels, name="nobs"),
        r2=pd.Series(np.where(enough, r2, np.nan), index=labels, name="r2"),
    )


def fama_macbeth(
    data: pd.DataFrame,
    y: str,
    x_cols: Sequence[str],
    by: Union[str, Sequence] = "date",
    **kwargs,
) -> CrossSectionalOLS:
    """Fama-MacBeth: 逐截面回归 (见 cross_sectional_ols), 再对系数序列取均值与 t 值.

        res = fama_macbeth(panel, "fwd_open1_close_h5", ["IND_20", "OWN_20", "lnmv"],
                           transform={"IND_20": "rank", "OWN_20": "rank", "lnmv": "zscore"}, min_obs=100)
        res.summary(lags=4)[["coef", "t"]]          # 5 日收益逐日滚动 → NW 4 阶
    """
    return cross_sectional_ols(data, y, x_cols, by=by, **kwargs)


# =============================================================================
#  多因子合成: 逐日 IC → 滚动权重 → 合成分
# =============================================================================
WEIGHT_SCHEMES = ("icir", "ic", "sign")


def ic_series(
    data: pd.DataFrame,
    factor_cols: Sequence[str],
    ret_col: str,
    by: Union[str, Sequence] = "date",
    method: str = "spearman",
) -> pd.DataFrame:
    """每个因子与 ret_col 的逐截面相关系数, 返回 index=截面 (日期)、columns=因子 的表.

    每对 (因子, 收益) 只用两者都非空的样本; 当日任一方没有截面差异为 NaN。
    method: spearman (Rank IC, 默认) 或 pearson。
    """
    if method not in ("spearman", "pearson"):
        raise ValueError(f"method 只能是 spearman / pearson, 收到 {method!r}")
    key = data[by] if isinstance(by, str) else by
    ret = data[ret_col]
    out = pd.DataFrame({
        c: grouped_corr(data[c], ret, key, rank=method == "spearman") for c in factor_cols
    })
    return out.sort_index()


def rolling_ic_weights(
    ic: pd.DataFrame,
    lag: int,
    window: int = 250,
    min_periods: int = 120,
    scheme: str = "icir",
) -> pd.DataFrame:
    """由逐日 IC 滚动估计各因子的权重 (带方向), index / columns 同 ic.

    Args:
        ic: ic_series 的输出。
        lag: IC 序列后移的天数, 必须 >= 前瞻收益的 exit_offset (见模块头), 没有默认值 —— 逼调用方想清楚。
        window / min_periods: 滚动窗口与最少有效天数 (不足时权重为 NaN, 该因子当天不参与合成)。
        scheme:
            "icir"  滚动 IC 均值 / 滚动 IC 标准差 —— 稳定的因子权重大
            "ic"    滚动 IC 均值
            "sign"  sign(滚动 IC 均值) —— 等权, 只用历史 IC 定方向
    """
    if scheme not in WEIGHT_SCHEMES:
        raise ValueError(f"scheme 只能是 {WEIGHT_SCHEMES}, 收到 {scheme!r}")
    if lag < 1:
        raise ValueError(f"lag 必须 >= 1 (当日 IC 用到的收益还没发生), 收到 {lag}")
    past = ic.sort_index().shift(int(lag))
    roll = past.rolling(window, min_periods=min_periods)
    mean = roll.mean()
    if scheme == "ic":
        return mean
    if scheme == "sign":
        return np.sign(mean)
    std = roll.std()
    return mean / std.where(std > 0)


def composite_score(
    data: pd.DataFrame,
    weights: pd.DataFrame,
    by: str = "date",
    min_coverage: float = 0.6,
) -> pd.Series:
    """按逐日权重把多个因子合成一个分数:  score = Σ_k w_k·z_k / Σ_k |w_k|.

    Args:
        data: 长表, 含 by 列与 weights.columns 里的全部因子列 (应是同量纲的标准化值, 如 z 分)。
        weights: index=日期、columns=因子名 的权重表 (带方向); 面板里出现而权重表里没有的日期不打分。
        min_coverage: 一只票当天有值的因子占比低于它就不打分 (NaN)。

    求和与归一都只在"因子值与权重都有限"的因子上做, 所以个别因子缺失不会把分数整体拉向 0;
    当天全部权重缺失 (滚动窗口还没攒够) 的票为 NaN。返回与 data.index 对齐的 Series。
    """
    cols = list(weights.columns)
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise KeyError(f"面板缺少因子列 {missing}")
    Z = data[cols].to_numpy(dtype="float64")
    W = weights.reindex(pd.Index(data[by])).to_numpy(dtype="float64")
    has_z = np.isfinite(Z)
    ok = has_z & np.isfinite(W)
    num = np.where(ok, Z * W, 0.0).sum(axis=1)
    den = np.where(ok, np.abs(W), 0.0).sum(axis=1)
    covered = has_z.sum(axis=1) >= min_coverage * len(cols)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where((den > 0) & covered, num / den, np.nan)
    return pd.Series(score, index=data.index, name="score")
