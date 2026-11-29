"""SSR_N (高频上行 / 下行半方差比) 单元测试 (合成数据, 不碰真实数据).

跑法: python quantlib/data/feature/tests/test_ssr.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_daily import _ssr  # noqa: E402
from quantlib.factor.operators import FactorOperator  # noqa: E402


def _data(seed=0):
    rng = np.random.default_rng(seed)
    panel, rs = [], []
    for a, n in (("A", 90), ("B", 12), ("C", 40)):
        dates = pd.bdate_range("2024-01-01", periods=n)
        panel.append(pd.DataFrame({"asset": a, "date": dates}))
        neg = rng.gamma(2, 1e-4, n)
        rv = neg + rng.gamma(2, 1e-4, n)
        rs.append(pd.DataFrame({"asset": a, "date": dates, "RV_intraday": rv, "RSN_5": neg}))
    panel = pd.concat(panel, ignore_index=True)
    rs = pd.concat(rs, ignore_index=True)
    rs.loc[3, "RSN_5"] = np.nan                     # 缺失 → 这天不计
    rs.loc[7, "RV_intraday"] = rs.loc[7, "RSN_5"] * 0.5   # RS⁺ < 0 → 这天不计
    rs = rs.drop(index=[20, 21])                    # 1min 缺两天
    c = rs["asset"] == "C"
    rs.loc[c, "RV_intraday"] = rs.loc[c, "RSN_5"]   # 从没上涨: Σ RS⁺ = 0 → NaN
    return panel, rs


def _naive(panel, rs, w):
    m = panel.merge(rs, on=["asset", "date"], how="left")
    pos, neg = m["RV_intraday"] - m["RSN_5"], m["RSN_5"]
    good = pos.notna() & neg.notna() & (pos >= 0) & (neg >= 0)
    g = m["asset"]
    roll = lambda s: s.groupby(g).transform(lambda x: x.rolling(w, min_periods=1).sum())
    sp, sn, k = roll(pos.where(good, 0.0)), roll(neg.where(good, 0.0)), roll(good.astype(float))
    ok = (k >= 0.7 * w) & (sp > 0) & (sn > 0)
    return np.log((sp / sn).where(ok)).to_numpy()


def test_matches_naive():
    panel, rs = _data()
    op = FactorOperator(panel)
    for w in (5, 10, 20):
        got, exp = _ssr(op.data, op, w, rs), _naive(op.data, rs, w)
        assert np.array_equal(np.isnan(got), np.isnan(exp)), w
        assert np.nanmax(np.abs(got - exp)) < 1e-10, w


def test_edges():
    panel, rs = _data()
    op = FactorOperator(panel)
    d = op.data
    x = _ssr(d, op, 10, rs)
    assert np.isnan(x[(d["asset"] == "C").to_numpy()]).all()          # 从没上涨
    b = x[(d["asset"] == "B").to_numpy()]
    assert np.isnan(b[:6]).all() and np.isfinite(b[6:]).all()         # 有效天数 >= 7 才出值
    # 对称: RS⁺ = RS⁻ → 0
    sym = rs.assign(RV_intraday=2 * rs["RSN_5"])
    y = _ssr(d, op, 10, sym)
    assert np.nanmax(np.abs(y[(d["asset"] == "A").to_numpy()])) < 1e-12


def test_input_end_guard():
    panel, rs = _data()
    op = FactorOperator(panel)
    d = op.data
    end = pd.Timestamp("2024-03-01")
    rs2 = rs[rs["date"] <= end].copy()
    rs2.attrs["end"] = end
    x = _ssr(d, op, 10, rs2)
    after = (d["date"] > end).to_numpy()
    assert after.any() and np.isnan(x[after]).all()                  # 输入覆盖期之后不出值
    full = _ssr(d, op, 10, rs)
    assert np.allclose(x[~after], full[~after], equal_nan=True)


if __name__ == "__main__":
    test_matches_naive()
    test_edges()
    test_input_end_guard()
    print("ok")
