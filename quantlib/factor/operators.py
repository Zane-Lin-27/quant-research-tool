"""按 (资产, 时间) 排好序的面板上的时序 / 截面算子.

FactorOperator 内部按 (asset, time) 重排并 reset_index, 所有算子返回与 self.data
逐行对齐的 ndarray (不是与传入 DataFrame 对齐).

时序 rolling 算子统一语义 (与 pandas rolling(N) 默认 min_periods=N 一致):
窗口为当前行及之前共 N 行, 不跨资产; 窗口不满 N 行或含 NaN 则输出 NaN.
"""
import numpy as np
import pandas as pd

from quantlib.data.labels import shift_within
from quantlib.factor.accelerator import (
    ROLL_KINDS, group_rank, group_row_start, numba_rolling_area_diff, numba_rolling_corr,
    numba_rolling_stat, numba_ts_rank, rolling_ols,
)


def count_consecutive_days(mask) -> np.ndarray:
    """到当前位置为止 mask 连续为 True 的个数 (False 处为 0), 如连续上涨天数.

    只看一条序列; 面板上要按资产分别数, 先按资产切开再调。
    """
    mask = np.asarray(mask, dtype=bool)
    pos = np.arange(len(mask))
    starts = mask & ~np.r_[False, mask[:-1]]                       # 每段连续 True 的起点
    seg_start = np.maximum.accumulate(np.where(starts, pos, 0))
    return np.where(mask, pos - seg_start + 1, 0)


_REG_SCALAR = ("alpha", "beta", "se_alpha", "se_beta", "t_alpha", "t_beta",
               "r2", "adj_r2", "sigma", "resid", "nobs")
_REG_VECTOR = ("coef", "se", "tstat")            # 展开成每个回归变量一列
_REG_NEEDS = {"alpha": "coef", "beta": "coef", "se_alpha": "se", "se_beta": "se",
              "t_alpha": "tstat", "t_beta": "tstat"}


class FactorOperator:
    def __init__(self, data: pd.DataFrame, asset_col: str ="asset", time_col: str ="date"):
        self.data = data.sort_values(by=[asset_col, time_col]).reset_index(drop=True)
        self.asset_col = asset_col
        self.time_col = time_col
        # 每行所属资产块的起始行号, numba 时序算子靠它保证窗口不跨资产
        self._row_start = group_row_start(self.data[asset_col].values)
        self._time_codes = None       # 日期的整数编码, 截面算子用, 第一次用到时再算

    def _roll(self, values, N, func, **kwargs):
        """对与 self.data 对齐的数组 (或列名) 按资产做 rolling, 不往 self.data 里塞临时列.
        ROLL_KINDS 里的统计量走 numba, 其余 (如 quantile) 走一次 groupby().rolling()."""
        if isinstance(values, str):
            values = self.data[values]
        x = np.ascontiguousarray(values, dtype=np.float64)
        N = int(N)
        if func in ROLL_KINDS and not kwargs:
            return numba_rolling_stat(x, self._row_start, N, ROLL_KINDS[func])
        s = pd.Series(x, index=self.data.index)
        r = getattr(s.groupby(self.data[self.asset_col].values, sort=False).rolling(N), func)(**kwargs)
        return r.droplevel(0).reindex(self.data.index).values

    def AVG(self, col, N):
        return self._roll(col, N, "mean")


    def WAVG(self, avg_col, weight_col, group_cols):
        def __calculate__(group, avg_field, weight_field):
            """
            To use the function can be via:
                data.groupby("field").apply(WAVG, "avg_field", "weight_field")
            """
            weight = group[weight_field]
            values = group[avg_field]
            if abs(weight.sum()) < 1e-5:
                output = values.mean()
            else:
                output = (values * weight).sum() / weight.sum()
            return output
        se = self.data.groupby(group_cols)[[avg_col, weight_col]].apply(__calculate__, avg_col, weight_col)
        return se.values


    def EMA(self, col, N):
        N = int(N)
        se = self.data.groupby([self.asset_col], group_keys=False)[col].ewm(
            span=N, min_periods=N, adjust=False).mean().reset_index()
        se.index = se["level_1"].values
        return se[col].values


    def QUANTILE(self, col, N, quantile):
        return self._roll(col, N, "quantile", q=quantile)


    def SUM(self, col, N):
        return self._roll(col, N, "sum")


    def STD(self, col, N):
        return self._roll(col, N, "std")


    def VAR(self, col, N):
        return self._roll(col, N, "var")


    def SKEW(self, col, N):
        # normal -> 0
        return self._roll(col, N, "skew")


    def KURT(self, col, N):
        # normal -> 0
        return self._roll(col, N, "kurt")


    def SHIFT(self, col, N):
        """该资产往前第 N 行的值 (N < 0 取往后第 |N| 行), 语义同 groupby(asset).shift(N)."""
        # _row_start 相同 = 同一只票, 直接当组号用
        return shift_within(self.data[col].to_numpy(), self._row_start, -int(N))


    def DELTA(self, col, N):
        N = int(N)
        shift_se = self.SHIFT(col, N)
        se = self.data[col] - shift_se
        return se.values


    def CS_RANK(self, col, pct=True, ascending=True):
        """当日截面内的秩 (并列取平均; pct=True 时除以当日有效个数), 语义同 groupby(date).rank."""
        if self._time_codes is None:
            self._time_codes = pd.factorize(self.data[self.time_col].to_numpy())[0]
        return group_rank(self.data[col].to_numpy(dtype=np.float64), self._time_codes,
                          ascending=ascending, pct=pct)


    def TS_RANK(self, col, N):
        """当前值在过去 N 行 (含当前行) 内的百分位, 0-100."""
        return numba_ts_rank(self.data[col].to_numpy(dtype=float), self._row_start, int(N))


    def TS_MIN(self, col, N):
        return self._roll(col, N, "min")


    def TS_MAX(self, col, N):
        return self._roll(col, N, "max")


    def TS_CORR(self, X, y, N):
        """X 与 y 的滚动 Pearson 相关; 窗口内任一侧有 NaN 或为常数则 NaN."""
        return numba_rolling_corr(
            self.data[X].to_numpy(dtype=np.float64),
            self.data[y].to_numpy(dtype=np.float64),
            self._row_start, int(N),
        )


    def TS_REG(self, X, y, N=20, controls=None, const=True, stats="beta", min_periods=None,
               halflife=None):
        """按资产滚动回归 y_t = alpha + beta * X_t + gamma' controls_t + e_t.

        窗口为过去 N 行 (含当前行, 不跨资产). 窗口内 y / X / controls 任一为 NaN 的行
        被剔除, 有效样本 < min_periods (默认 N) 或不多于参数个数时输出 NaN;
        X 与 controls 共线 (含窗口内常数列) 时也输出 NaN.
        halflife 给定时做指数加权 WLS: 距当前行 d 行的样本权重 0.5 ** (d / halflife).

        stats: 单个字符串或列表.
            alpha / beta          截距 / X 的系数
            se_alpha / se_beta    对应标准误
            t_alpha / t_beta      对应 t 值
            r2 / adj_r2           R² / 调整 R² (const=False 时为非中心化口径)
            sigma                 残差标准差 sqrt(SSE / (m - p)), 如特质波动率
            resid                 当前行残差 y_t - ŷ_t, 如特质收益
            nobs                  窗口内有效样本数
            coef / se / tstat     所有回归变量的系数 / 标准误 / t 值, 展开为
                                  coef_<name> / se_<name> / t_<name> 多列 (截距名为 const)
        返回: stats 为单个标量指标时返回 ndarray (与其它算子一致), 否则返回
        以 self.data.index 为索引的 DataFrame, 列名即指标名.

        例:
            op.TS_REG("mkt_ret", "ret", 60, controls=["smb", "hml"],
                      stats=["beta", "t_beta", "r2", "sigma"])
        """
        if isinstance(controls, str):
            controls = [controls]
        regs = [X] + list(controls or [])
        if len(set(regs)) != len(regs):
            raise ValueError(f"回归变量有重复: {regs}")
        single = isinstance(stats, str)
        stats_ls = [stats] if single else list(stats)
        unknown = [s for s in stats_ls if s not in _REG_SCALAR + _REG_VECTOR]
        if unknown:
            raise ValueError(f"未知指标 {unknown}, 可选 {_REG_SCALAR + _REG_VECTOR}")
        if not const and any(s.endswith("alpha") for s in stats_ls):
            raise ValueError("const=False 时没有 alpha")

        res = rolling_ols(
            self.data[y].to_numpy(dtype=float),
            self.data[regs].to_numpy(dtype=float),
            window=N,
            row_start=self._row_start,
            min_periods=min_periods,
            add_const=const,
            outputs=tuple({_REG_NEEDS.get(s, s) for s in stats_ls}),
            halflife=halflife,
        )
        names = (["const"] if const else []) + regs
        j_beta = 1 if const else 0
        out = {}
        for s in stats_ls:
            if s in _REG_NEEDS:
                out[s] = res[_REG_NEEDS[s]][:, 0 if s.endswith("alpha") else j_beta]
            elif s in _REG_VECTOR:
                prefix = "t" if s == "tstat" else s
                for j, name in enumerate(names):
                    out[f"{prefix}_{name}"] = res[s][:, j]
            else:
                out[s] = res[s]
        if single and len(out) == 1:
            return next(iter(out.values()))
        return pd.DataFrame(out, index=self.data.index)


    def BETA(self, X, y, N=20, const=True, controls=None, halflife=None, min_periods=None):
        """y 对 X 的滚动回归系数; 更多指标见 TS_REG."""
        return self.TS_REG(X, y, N, controls=controls, const=const, stats="beta",
                           min_periods=min_periods, halflife=halflife)


    def Z_SCORE(self, col, N):
        N = int(N)
        se_mean = self.AVG(col, N)
        se_std = self.STD(col, N)
        se = (self.data[col] - se_mean) / se_std
        return se.values


    def RSI(self, close, period=14):
        pl = self.DELTA(close, 1)
        gain = np.where(pl > 0, pl, 0.0)
        loss = np.where(pl < 0, -pl, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rs = self._roll(gain, period, "mean") / self._roll(loss, period, "mean")
        return 100 - 100 / (1 + rs)


    def ROC(self, close, period=10):
        shift_close = self.SHIFT(close, N=period)
        roc = self.data[close] / shift_close
        return roc.values


    def MOM(self, close, period=10):
        shift_close = self.SHIFT(close, N=period)
        mom = self.data[close] - shift_close
        return mom.values


    def RSRS(self, low, high, period=20, z_score=True):
        beta = self.BETA(low, high, period)
        if z_score:
            return (beta - self._roll(beta, period, "mean")) / self._roll(beta, period, "std")
        return beta


    def ATR(self, low, high, pre_close, period):
        tr = np.max(np.vstack([
            np.abs(self.data[high] - self.data[pre_close]).values,
            np.abs(self.data[pre_close] - self.data[low]).values,
            (self.data[high] - self.data[low]).values
        ]), axis=0)
        return self._roll(tr, period, "mean")


    def MARank(self, col="adj_close", sig_period=20, periods=(5, 10, 20, 50)):
        """对指定字段col计算分段周期内均线按顺序排序的比例"""
        ma_ls = []
        for k in range(len(periods)):
            ma = self.AVG(col, periods[k])
            ma_ls.append(ma)
            
        # count if
        res = None
        for k in range(1, len(periods)):
            if res is None:
                res = ma_ls[k] > ma_ls[k-1]
            else:
                res = res & (ma_ls[k] > ma_ls[k-1])

        return self._roll(res, sig_period, "mean")


    def AreaDiff(self, X, y, N=64):
        # 腾讯自选股/东方财富手机端图形界面回溯64d交易日
        return numba_rolling_area_diff(
            self.data[X].to_numpy(dtype=np.float64),
            self.data[y].to_numpy(dtype=np.float64),
            self._row_start, int(N),
        )

