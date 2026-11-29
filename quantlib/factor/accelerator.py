"""
numba 内核: 面板上的 rolling 统计 / rolling OLS / 组内排秩
==========================================================

本模块不依赖 quantlib 的其它部分, 只接收 ndarray。面板约定: 行已按 (资产, 时间) 排好序,
row_start[i] 是第 i 行所属资产块的起始行号 (见 group_row_start), 窗口算子靠它保证不跨资产。
上层入口: quantlib.factor.operators.FactorOperator (时序 / 截面算子),
quantlib.factor.stats (IC / 分档 / 逐截面回归)。
"""
import numba as nb
import numpy as np
import pandas as pd


# fastmath 但保留 NaN/Inf 语义: 全开 fastmath 会假设没有 NaN, np.isnan 之类的判断可能被优化掉
_FASTMATH_SAFE = {"nsz", "arcp", "contract", "reassoc"}


def group_row_start(keys):
    """keys 已按 (资产, 时间) 排好序; 返回每一行所在资产块的起始行号 (int64).
    rolling 窗口下界取 max(row_start[t], t-N+1), 就不会跨资产."""
    codes = pd.factorize(np.asarray(keys))[0]
    n = len(codes)
    is_new = np.ones(n, dtype=np.bool_)
    if n > 1:
        is_new[1:] = codes[1:] != codes[:-1]
    return np.maximum.accumulate(np.where(is_new, np.arange(n), 0)).astype(np.int64)


# ============================================================
#  组内排秩 (截面 rank)
#  千万行面板按日期分组排秩是因子评估里最重的一步 (IC / 分层 / CS_RANK / Top-K 选股都要):
#  pandas groupby.rank 每列 ~8s, 全局 argsort 版 ~2s。这里先 O(n) 计数排序把行按组聚拢,
#  再逐组各排各的 (每组几千个数, 互不相干, prange 并行), 800 万行 ~0.15s。
# ============================================================

@nb.njit(cache=True)
def _group_order(codes, valid, n_groups):
    """有效行按组聚拢: order[bounds[g]:bounds[g+1]] 是第 g 组的行号 (组内保持原行序)."""
    counts = np.zeros(n_groups + 1, dtype=np.int64)
    for i in range(len(codes)):
        if valid[i]:
            counts[codes[i] + 1] += 1
    bounds = np.cumsum(counts)
    cursor = bounds[:-1].copy()
    order = np.empty(bounds[-1], dtype=np.int64)
    for i in range(len(codes)):
        if valid[i]:
            c = codes[i]
            order[cursor[c]] = i
            cursor[c] += 1
    return order, bounds


@nb.njit(cache=True, parallel=True)
def _group_rank_kernel(v, order, bounds, first, pct, out):
    """逐组排秩写进 out (从 1 起). first=False 并列取平均秩, True 并列按原行序先后."""
    for g in nb.prange(len(bounds) - 1):
        lo, hi = bounds[g], bounds[g + 1]
        m = hi - lo
        if m == 0:
            continue
        rows = order[lo:hi]
        vals = np.empty(m)
        for i in range(m):
            vals[i] = v[rows[i]]
        o = np.argsort(vals, kind="mergesort")               # 稳定排序: 并列保持原行序
        denom = float(m) if pct else 1.0                     # 用除法, 与 pandas 的 rank / count 逐位相同
        if first:
            for r in range(m):
                out[rows[o[r]]] = (r + 1) / denom
        else:
            i = 0
            while i < m:
                j = i
                while j + 1 < m and vals[o[j + 1]] == vals[o[i]]:
                    j += 1
                r = ((i + j) / 2.0 + 1.0) / denom
                for t in range(i, j + 1):
                    out[rows[o[t]]] = r
                i = j + 1


def group_rank(v, codes, method="average", ascending=True, pct=False):
    """组内排秩, 语义同 pandas groupby(codes).rank(method, ascending, pct).

    v: (n,) 数值; codes: (n,) 非负整数组号, 负数视为不属于任何组。v 为 NaN 或组号 < 0 的位置
    输出 NaN, 不占名次 (±inf 照常参与排序)。秩从 1 起; pct=True 时再除以组内有效个数。
    method: "average" 并列取平均秩; "first" 并列按原行序先后 (Top-K 选股用, 名次不重复)。
    """
    if method not in ("average", "first"):
        raise ValueError(f"method 只支持 average / first, 收到 {method!r}")
    v = np.ascontiguousarray(v, dtype=np.float64)
    codes = np.ascontiguousarray(codes, dtype=np.int64)
    if len(v) != len(codes):
        raise ValueError(f"v 长度 {len(v)} 与 codes 长度 {len(codes)} 不一致")
    out = np.full(len(v), np.nan)
    valid = ~np.isnan(v) & (codes >= 0)
    if not valid.any():
        return out
    order, bounds = _group_order(codes, valid, int(codes.max()) + 1)
    _group_rank_kernel(v if ascending else -v, order, bounds, method == "first", bool(pct), out)
    return out


# ============================================================
#  rolling OLS
# ============================================================

@nb.njit(cache=True, fastmath=_FASTMATH_SAFE)
def _chol_inv(A, k, L, Linv, Ainv, tol):
    """k×k 对称正定矩阵求逆 (只读下三角), 结果写进 Ainv.
    主元 / 原对角 <= tol 视为共线 (= 1 - R²_j, 第 j 列被前面各列解释的程度), 返回 False."""
    for j in range(k):
        s = A[j, j]
        for m in range(j):
            s -= L[j, m] * L[j, m]
        if not (s > tol * A[j, j]):
            return False
        d = np.sqrt(s)
        L[j, j] = d
        for i in range(j + 1, k):
            s2 = A[i, j]
            for m in range(j):
                s2 -= L[i, m] * L[j, m]
            L[i, j] = s2 / d
    # Linv: 下三角, L @ Linv = I
    for i in range(k):
        Linv[i, i] = 1.0 / L[i, i]
        for j in range(i):
            s = 0.0
            for m in range(j, i):
                s -= L[i, m] * Linv[m, j]
            Linv[i, j] = s / L[i, i]
        for j in range(i + 1, k):
            Linv[i, j] = 0.0
    # A^-1 = Linv' Linv
    for i in range(k):
        for j in range(i + 1):
            s = 0.0
            for m in range(i, k):
                s += Linv[m, i] * Linv[m, j]
            Ainv[i, j] = s
            Ainv[j, i] = s
    return True


@nb.njit(cache=True, parallel=True, fastmath=_FASTMATH_SAFE)
def numba_rolling_ols(y, X, ok, row_start, window, min_periods, add_const, wt,
                      coef, se, r2, adj_r2, sigma, resid, nobs):
    """面板 rolling OLS: y_t = a + X_t b + e, 窗口 [max(row_start[t], t-window+1), t], 含当前行.

    y (n,), X (n, k), ok (n,) 该行 y 与 X 是否全部有限. 窗口内只用 ok 的行,
    有效样本数 m < min_periods 或 m <= p (参数个数) 时输出 NaN.
    wt (window,): 距当前行 d 行的样本权重 wt[d] (WLS); 全 1 即普通 OLS.

    输出数组需预先填 NaN; 不需要的输出传 shape[0]==0 的空数组即可跳过:
        coef / se (n, p)  列序 [const?] + X 各列
        r2 / adj_r2       有常数项时为中心化 R², 否则为非中心化 R² (与 statsmodels 一致)
        sigma             残差标准差 sqrt(SSE / (m - p)); 加权时 SSE 按 m / Σw 归一 (权重均值 = 1)
        resid             当前行的残差 y_t - ŷ_t (当前行无效则 NaN)
        nobs              窗口内有效样本数 (每行都写)

    数值: 有常数项时先在窗口内去均值再解 (X'X 条件数小得多, 价格类变量也稳),
    截距由 ȳ - x̄'b 还原, 方差 s²(1/m + x̄' S⁻¹ x̄). 每个窗口完整重算, 不做加减递推,
    没有累积误差. 并行切在行块上, 单资产长序列也能吃满核.
    """
    n, k = X.shape
    p = k + 1 if add_const else k
    off = 1 if add_const else 0
    need_coef = coef.shape[0] > 0
    need_se = se.shape[0] > 0
    need_r2 = r2.shape[0] > 0
    need_adj = adj_r2.shape[0] > 0
    need_sigma = sigma.shape[0] > 0
    need_resid = resid.shape[0] > 0
    need_nobs = nobs.shape[0] > 0
    chunk = 2048
    n_chunks = (n + chunk - 1) // chunk
    for c in nb.prange(n_chunks):
        mx = np.empty(k)
        dx = np.empty(k)
        Sxy = np.empty(k)
        Sxx = np.empty((k, k))
        L = np.empty((k, k))
        Linv = np.empty((k, k))
        Inv = np.empty((k, k))
        b = np.empty(k)
        for t in range(c * chunk, min(n, (c + 1) * chunk)):
            lo = max(row_start[t], t - window + 1)
            # ---- pass 1: 样本数与均值 ----
            m = 0
            sw = 0.0
            my = 0.0
            for a in range(k):
                mx[a] = 0.0
            for i in range(lo, t + 1):
                if ok[i]:
                    w = wt[t - i]
                    m += 1
                    sw += w
                    my += w * y[i]
                    for a in range(k):
                        mx[a] += w * X[i, a]
            if need_nobs:
                nobs[t] = m
            if m < min_periods or m <= p:
                continue
            if add_const:
                my /= sw
                for a in range(k):
                    mx[a] /= sw
            else:
                # 不去均值 -> 下面的 Sxx / syy 就是原始的 X'X / y'y
                my = 0.0
                for a in range(k):
                    mx[a] = 0.0
            # ---- pass 2: 叉乘矩阵 ----
            syy = 0.0
            for a in range(k):
                Sxy[a] = 0.0
                for a2 in range(a + 1):
                    Sxx[a, a2] = 0.0
            for i in range(lo, t + 1):
                if ok[i]:
                    w = wt[t - i]
                    dy = y[i] - my
                    syy += w * dy * dy
                    for a in range(k):
                        dx[a] = X[i, a] - mx[a]
                    for a in range(k):
                        Sxy[a] += w * dx[a] * dy
                        for a2 in range(a + 1):
                            Sxx[a, a2] += w * dx[a] * dx[a2]
            if not _chol_inv(Sxx, k, L, Linv, Inv, 1e-10):
                continue
            for a in range(k):
                s = 0.0
                for a2 in range(k):
                    s += Inv[a, a2] * Sxy[a2]
                b[a] = s
            intercept = my
            for a in range(k):
                intercept -= mx[a] * b[a]
            # ---- pass 3: 残差平方和 (显式求, 不用 y'y - b'X'y 以免相消) ----
            sse = 0.0
            for i in range(lo, t + 1):
                if ok[i]:
                    e = y[i] - intercept
                    for a in range(k):
                        e -= X[i, a] * b[a]
                    sse += wt[t - i] * e * e
            df = m - p
            s2 = sse / df
            # ---- 写出 ----
            if need_coef:
                if add_const:
                    coef[t, 0] = intercept
                for a in range(k):
                    coef[t, off + a] = b[a]
            if need_se:
                if add_const:
                    q = 1.0 / sw
                    for a in range(k):
                        for a2 in range(k):
                            q += mx[a] * Inv[a, a2] * mx[a2]
                    se[t, 0] = np.sqrt(s2 * q)
                for a in range(k):
                    se[t, off + a] = np.sqrt(s2 * Inv[a, a])
            if (need_r2 or need_adj) and syy > 0.0:
                rr = 1.0 - sse / syy
                if need_r2:
                    r2[t] = rr
                if need_adj:
                    adj_r2[t] = 1.0 - (1.0 - rr) * (m - off) / df
            if need_sigma:
                sigma[t] = np.sqrt(s2 * m / sw)
            if need_resid and ok[t]:
                e = y[t] - intercept
                for a in range(k):
                    e -= X[t, a] * b[a]
                resid[t] = e


OLS_OUTPUTS = ("coef", "se", "tstat", "r2", "adj_r2", "sigma", "resid", "nobs")


def rolling_ols(y, X, window, row_start=None, min_periods=None, add_const=True,
                outputs=("coef",), halflife=None):
    """numba_rolling_ols 的 numpy 入口: 类型转换 / 按需分配输出 / 算 t 值.

    y (n,), X (n,) 或 (n, k); row_start 为 None 时视为单一序列 (见 group_row_start).
    halflife: 给定则做指数加权 WLS, 距当前行 d 行的样本权重 0.5 ** (d / halflife);
              se / t / r2 为 WLS 口径 (同 statsmodels WLS), 与权重整体缩放无关.
    outputs 取自 OLS_OUTPUTS, 返回 {name: ndarray}; coef/se/tstat 为 (n, p), 其余 (n,).
    """
    unknown = set(outputs) - set(OLS_OUTPUTS)
    if unknown:
        raise ValueError(f"未知的输出 {sorted(unknown)}, 可选 {OLS_OUTPUTS}")
    y = np.ascontiguousarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X = np.ascontiguousarray(X)
    n, k = X.shape
    if len(y) != n:
        raise ValueError(f"y 长度 {len(y)} 与 X 行数 {n} 不一致")
    p = k + 1 if add_const else k
    window = int(window)
    min_periods = window if min_periods is None else int(min_periods)
    if row_start is None:
        row_start = np.zeros(n, dtype=np.int64)
    row_start = np.ascontiguousarray(row_start, dtype=np.int64)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    lag = np.arange(window, dtype=np.float64)
    wt = np.ones(window) if halflife is None else 0.5 ** (lag / float(halflife))

    want = set(outputs)

    def alloc(shape, needed):
        return np.full(shape if needed else (0,) + shape[1:], np.nan)

    res = {
        "coef": alloc((n, p), bool(want & {"coef", "tstat"})),
        "se": alloc((n, p), bool(want & {"se", "tstat"})),
        "r2": alloc((n,), "r2" in want),
        "adj_r2": alloc((n,), "adj_r2" in want),
        "sigma": alloc((n,), "sigma" in want),
        "resid": alloc((n,), "resid" in want),
        "nobs": alloc((n,), "nobs" in want),
    }
    numba_rolling_ols(y, X, ok, row_start, window, min_periods, bool(add_const), wt,
                      res["coef"], res["se"], res["r2"], res["adj_r2"],
                      res["sigma"], res["resid"], res["nobs"])
    if "tstat" in want:
        with np.errstate(divide="ignore", invalid="ignore"):
            res["tstat"] = res["coef"] / res["se"]
    return {name: res[name] for name in outputs}


# ============================================================
#  rolling 统计量
#  窗口 [t-N+1, t] 含当前行; 不满 N 行 (含跨资产) 或含 NaN 输出 NaN,
#  与 pandas rolling(N) 默认 min_periods=N 一致. 每个窗口两遍扫描完整重算,
#  不做加减递推 (pandas 的在线算法在量级差异大时会丢精度), 并行切在行上.
# ============================================================

ROLL_KINDS = {"sum": 0, "mean": 1, "var": 2, "std": 3, "skew": 4, "kurt": 5, "min": 6, "max": 7}


@nb.njit(cache=True, parallel=True, fastmath=_FASTMATH_SAFE)
def numba_rolling_stat(x, row_start, N, kind):
    """kind 见 ROLL_KINDS. var/std 为 ddof=1; skew/kurt 为无偏的 Fisher 口径 (同 pandas),
    常数窗口 var=0, skew=0, kurt=-3 (同 pandas)."""
    n = len(x)
    out = np.full(n, np.nan)
    if N < 1:
        return out
    for t in nb.prange(n):
        lo = t - N + 1
        if lo < row_start[t]:
            continue
        s = 0.0
        mn = np.inf
        mx = -np.inf
        bad = False
        for i in range(lo, t + 1):
            v = x[i]
            if np.isnan(v):
                bad = True
                break
            s += v
            if v < mn:
                mn = v
            if v > mx:
                mx = v
        if bad:
            continue
        if kind == 0:
            out[t] = s
        elif kind == 1:
            out[t] = s / N
        elif kind == 6:
            out[t] = mn
        elif kind == 7:
            out[t] = mx
        else:
            if (kind <= 3 and N < 2) or (kind == 4 and N < 3) or (kind == 5 and N < 4):
                continue
            if mn == mx:                          # 常数窗口, 避免 ulp 级残差放大
                out[t] = -3.0 if kind == 5 else 0.0
                continue
            m = s / N
            m2 = 0.0
            m3 = 0.0
            m4 = 0.0
            for i in range(lo, t + 1):
                d = x[i] - m
                d2 = d * d
                m2 += d2
                m3 += d2 * d
                m4 += d2 * d2
            if kind == 2:
                out[t] = m2 / (N - 1)
            elif kind == 3:
                out[t] = np.sqrt(m2 / (N - 1))
            elif kind == 4:
                b2 = m2 / N
                out[t] = np.sqrt(N * (N - 1.0)) / (N - 2.0) * (m3 / N) / (b2 * np.sqrt(b2))
            else:
                g2 = N * m4 / (m2 * m2)           # = m4_biased / m2_biased²
                out[t] = ((N * N - 1.0) * g2 - 3.0 * (N - 1.0) ** 2) / ((N - 2.0) * (N - 3.0))
    return out


@nb.njit(cache=True, parallel=True, fastmath=_FASTMATH_SAFE)
def numba_rolling_corr(x, y, row_start, N):
    """滚动 Pearson 相关. 窗口内任一侧有 NaN 或为常数时输出 NaN (同 pandas)."""
    n = len(x)
    out = np.full(n, np.nan)
    if N < 2:
        return out
    for t in nb.prange(n):
        lo = t - N + 1
        if lo < row_start[t]:
            continue
        sx = 0.0
        sy = 0.0
        x_const = True
        y_const = True
        bad = False
        for i in range(lo, t + 1):
            xi = x[i]
            yi = y[i]
            if np.isnan(xi) or np.isnan(yi):
                bad = True
                break
            sx += xi
            sy += yi
            if xi != x[lo]:
                x_const = False
            if yi != y[lo]:
                y_const = False
        if bad or x_const or y_const:
            continue
        mx = sx / N
        my = sy / N
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        for i in range(lo, t + 1):
            dx = x[i] - mx
            dy = y[i] - my
            sxx += dx * dx
            syy += dy * dy
            sxy += dx * dy
        out[t] = sxy / np.sqrt(sxx * syy)
    return out


@nb.njit(cache=True, parallel=True, fastmath=_FASTMATH_SAFE)
def numba_rolling_area_diff(x, y, row_start, N):
    """窗口内 x 与 y 两条曲线围成的有向面积 (梯形积分, 步长 1), 再除以 x 的极差:
        est = trapz(x - y) / (max(x) - min(x))
    (原版先把 x, y 都按 x 的 min/极差放缩再积分, 平移项相互抵消, 两者相同.)
    窗口内有 NaN 或 x 为常数时输出 NaN."""
    n = len(x)
    out = np.full(n, np.nan)
    if N < 2:
        return out
    for t in nb.prange(n):
        lo = t - N + 1
        if lo < row_start[t]:
            continue
        mn = np.inf
        mx = -np.inf
        area = 0.0
        bad = False
        for i in range(lo, t + 1):
            xi = x[i]
            yi = y[i]
            if np.isnan(xi) or np.isnan(yi):
                bad = True
                break
            if xi < mn:
                mn = xi
            if xi > mx:
                mx = xi
            w = 0.5 if (i == lo or i == t) else 1.0
            area += w * (xi - yi)
        rng = mx - mn
        if bad or not (rng > 0.0):
            continue
        out[t] = area / rng
    return out


@nb.njit(cache=True, parallel=True)
def numba_ts_rank(x_data, row_start, N):
    """当前值在 [t-N+1, t] 窗口 (含当前行, 不跨资产) 内的百分位 (0-100].
    窗口不满 N 行或当前值为 NaN 输出 NaN; 分母为窗口内非 NaN 个数."""
    n = len(x_data)
    ranks = np.full(n, np.nan)
    for t in nb.prange(n):
        lo = t - N + 1
        if lo < row_start[t]:
            continue
        q = x_data[t]
        if np.isnan(q):
            continue
        cnt = 0
        valid = 0
        for i in range(lo, t + 1):
            v = x_data[i]
            if not np.isnan(v):
                valid += 1
                if v <= q:
                    cnt += 1
        ranks[t] = cnt / valid * 100
    return ranks
