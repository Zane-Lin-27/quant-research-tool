"""JF20 / JUMP_VOLCONC_20 的滚动部分单元测试 (合成数据, 不碰真实数据).

跑法: python quantlib/data/feature/tests/test_jump.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_daily import _jump_factor, _rolling_window_stat  # noqa: E402
from quantlib.factor.operators import FactorOperator  # noqa: E402


def _data(seed=0):
    rng = np.random.default_rng(seed)
    panel, inp = [], []
    for a, n in (("A", 70), ("B", 8), ("C", 45)):
        dates = pd.bdate_range("2024-01-01", periods=n)
        panel.append(pd.DataFrame({"asset": a, "date": dates}))
        flag = (rng.random(n) < 0.3).astype(float)
        avj = np.where(flag == 1, rng.normal(1.5, 1, n), np.nan)
        inp.append(pd.DataFrame({"asset": a, "date": dates, "jump_flag": flag, "jump_avj_first": avj}))
    panel = pd.concat(panel, ignore_index=True)
    inp = pd.concat(inp, ignore_index=True).drop(index=[5, 6])        # 1min 缺两天 → flag 空, 不计
    inp.attrs["end"] = inp["date"].max() - pd.Timedelta(days=3)      # 输入覆盖期末之后 → NaN
    return panel, inp


def _naive(panel, inp, col, kind, minp):
    m = panel.merge(inp, on=["asset", "date"], how="left")
    r = m.groupby("asset")[col].rolling(20, min_periods=minp)
    v = (r.median() if kind == "median" else r.mean()).reset_index(level=0, drop=True).sort_index().to_numpy()
    v[m["date"].to_numpy() > np.datetime64(inp.attrs["end"])] = np.nan
    return v


def test_rolling_matches_pandas():
    panel, inp = _data()
    op = FactorOperator(panel)
    for col, kind, minp in (("jump_flag", "mean", 10), ("jump_avj_first", "median", 3)):
        got = _jump_factor(panel, op, col, kind, minp, inputs=inp)
        exp = _naive(panel, inp, col, kind, minp)
        assert np.allclose(got, exp, equal_nan=True), col


def test_window_stat_chunking():
    rng = np.random.default_rng(3)
    codes = np.repeat(np.arange(30), rng.integers(3, 60, 30))
    x = rng.normal(size=len(codes))
    x[rng.random(len(codes)) < 0.5] = np.nan
    start = np.maximum.accumulate(np.where(np.r_[True, codes[1:] != codes[:-1]], np.arange(len(codes)), 0))
    a = _rolling_window_stat(x, start, 20, 3, "median", chunk=37)
    b = pd.Series(x).groupby(codes).transform(lambda s: s.rolling(20, min_periods=3).median()).to_numpy()
    assert np.allclose(a, b, equal_nan=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
