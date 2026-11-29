"""SER_N (带方向路径效率) 单元测试 (合成数据, 不碰真实数据).

跑法: python quantlib/data/feature/tests/test_ser.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_daily import _ser  # noqa: E402
from quantlib.factor.operators import FactorOperator  # noqa: E402


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for a, n in (("A", 80), ("B", 15), ("C", 60)):
        lr = rng.normal(0, 0.02, n)
        close = 10 * np.exp(np.cumsum(lr))
        pre = np.r_[np.nan, close[:-1]]
        rows.append(pd.DataFrame({"asset": a, "date": pd.bdate_range("2024-01-01", periods=n),
                                  "adj_close": close, "adj_pre_close": pre}))
    df = pd.concat(rows, ignore_index=True)
    df.loc[5, "adj_close"] = np.nan                    # 缺失收益按 0
    c = df["asset"] == "C"
    df.loc[c, "adj_close"] = df.loc[c, "adj_pre_close"] = 10.0   # 一直平盘: Σ|r| = 0
    return df


def _naive(df, w):
    r = np.log(df["adj_close"] / df["adj_pre_close"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    g = df["asset"]
    s = r.groupby(g).transform(lambda x: x.rolling(w).sum())
    a = r.abs().groupby(g).transform(lambda x: x.rolling(w).sum())
    n = df.groupby("asset").cumcount()
    return (s / a).where((n >= w) & (a > 1e-12)).to_numpy()


def test_matches_naive():
    op = FactorOperator(_panel())
    for w in (5, 10, 20):
        got, exp = _ser(op.data, op, w), _naive(op.data, w)
        assert np.array_equal(np.isnan(got), np.isnan(exp)), w
        assert np.nanmax(np.abs(got - exp)) < 1e-10, w


def test_bounds_and_edges():
    op = FactorOperator(_panel())
    d = op.data
    x = _ser(d, op, 10)
    assert np.nanmax(np.abs(x)) <= 1 + 1e-12
    assert np.isnan(x[(d["asset"] == "C").to_numpy()]).all()                 # 平盘: 无定义
    assert np.isnan(x[(d["asset"] == "B").to_numpy()][:10]).all()            # 前 N 行
    # 单边上涨 = 1
    up = pd.DataFrame({"asset": "U", "date": pd.bdate_range("2024-01-01", periods=12),
                       "adj_close": 1.01 ** np.arange(1, 13), "adj_pre_close": 1.01 ** np.arange(12)})
    opu = FactorOperator(up)
    assert np.allclose(_ser(opu.data, opu, 10)[10:], 1.0)


if __name__ == "__main__":
    test_matches_naive()
    test_bounds_and_edges()
    print("ok")
