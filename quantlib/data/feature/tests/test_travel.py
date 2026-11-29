"""一年行程 DD_250 / UP_250 / RANGE_250 单元测试 (合成数据, 不碰真实数据).

跑法: python quantlib/data/feature/tests/test_travel.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_daily import _f_DD_250, _f_RANGE_250, _f_UP_250  # noqa: E402
from quantlib.factor.operators import FactorOperator  # noqa: E402

N = 250


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for a, n in (("A", 400), ("B", 200), ("C", 300)):
        close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        hi, lo = close * (1 + rng.uniform(0, 0.03, n)), close * (1 - rng.uniform(0, 0.03, n))
        rows.append(pd.DataFrame({"asset": a, "date": pd.bdate_range("2020-01-01", periods=n),
                                  "adj_close": close, "adj_high": hi, "adj_low": lo}))
    df = pd.concat(rows, ignore_index=True)
    df.loc[df.index[df["asset"] == "C"][100], "adj_close"] = np.nan   # 窗口内缺失 → NaN
    return df.sample(frac=1, random_state=1)                           # 乱序输入, op 自己排


def _naive(d):
    g = d.groupby("asset")
    mx = g["adj_close"].transform(lambda s: s.rolling(N).max())
    mn = g["adj_close"].transform(lambda s: s.rolling(N).min())
    hh = g["adj_high"].transform(lambda s: s.rolling(N).max())
    ll = g["adj_low"].transform(lambda s: s.rolling(N).min())
    return (d["adj_close"] / mx).to_numpy(), (d["adj_close"] / mn).to_numpy(), (hh / ll).to_numpy()


def test_matches_naive():
    op = FactorOperator(_panel())
    d = op.data
    got = (_f_DD_250(d, op), _f_UP_250(d, op), _f_RANGE_250(d, op))
    for g, e in zip(got, _naive(d)):
        g = np.asarray(g, float)
        assert np.array_equal(np.isnan(g), np.isnan(e))
        assert np.nanmax(np.abs(g - e)) < 1e-12


def test_bounds_and_edges():
    op = FactorOperator(_panel())
    d = op.data
    dd, up, rg = (np.asarray(f(d, op), float) for f in (_f_DD_250, _f_UP_250, _f_RANGE_250))
    assert np.nanmax(dd) <= 1 + 1e-12 and np.nanmin(up) >= 1 - 1e-12 and np.nanmin(rg) >= 1
    b = (d["asset"] == "B").to_numpy()
    assert np.isnan(dd[b]).all()                                       # 不足 250 行
    a = (d["asset"] == "A").to_numpy()
    assert np.isnan(dd[a][:N - 1]).all() and np.isfinite(dd[a][N - 1:]).all()
    c = (d["asset"] == "C").to_numpy()
    assert np.isnan(dd[c][:N + 100]).all() and np.isfinite(dd[c][N + 101:]).all()   # 缺失那行滑出窗口后恢复


if __name__ == "__main__":
    test_matches_naive()
    test_bounds_and_edges()
    print("ok")
