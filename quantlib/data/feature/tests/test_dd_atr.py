"""DD_ATR_20 (离 20 日高点的 ATR 距离) 单元测试 (合成数据, 不碰真实数据).

跑法: python quantlib/data/feature/tests/test_dd_atr.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_daily import _f_DD_ATR_20  # noqa: E402
from quantlib.factor.operators import FactorOperator  # noqa: E402


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for a, n in (("A.SZ", 120), ("B.SH", 15), ("C.BJ", 60), ("D.SZ", 80)):
        close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        hi, lo = close * (1 + rng.uniform(0, 0.03, n)), close * (1 - rng.uniform(0, 0.03, n))
        vol = np.ones(n)
        if a == "D.SZ":
            vol[30:35] = 0                                            # 停牌 5 天: 不占行
        rows.append(pd.DataFrame({"asset": a, "date": pd.bdate_range("2020-01-01", periods=n),
                                  "adj_close": close, "adj_high": hi, "adj_low": lo, "vol": vol}))
    return pd.concat(rows, ignore_index=True).sample(frac=1, random_state=1)


def _naive_one(g):
    g = g[g["vol"] > 0]
    h, l, c = g["adj_high"].to_numpy(), g["adj_low"].to_numpy(), g["adj_close"].to_numpy()
    out = np.full(len(g), np.nan)
    for k in range(len(g)):
        if k < 19:
            continue
        hh = h[k - 19:k + 1].max()
        tr = []
        for j in range(max(0, k - 13), k + 1):
            pc = c[j - 1] if j > 0 else np.nan
            tr.append(max(h[j], pc if np.isfinite(pc) else h[j]) - min(l[j], pc if np.isfinite(pc) else l[j]))
        if len(tr) >= 10:
            out[k] = (hh - c[k]) / np.mean(tr)
    return pd.Series(out, index=g.index)


def test_matches_naive():
    op = FactorOperator(_panel())
    d = op.data
    got = pd.Series(np.asarray(_f_DD_ATR_20(d, op), float), index=d.index)
    exp = pd.Series(np.nan, index=d.index)
    for a, g in d.groupby("asset", observed=True):
        if str(a).endswith(".BJ"):
            continue
        exp.loc[g.index] = _naive_one(g)
    assert np.array_equal(got.isna().to_numpy(), exp.isna().to_numpy())
    assert np.nanmax(np.abs(got - exp)) < 1e-12


def test_edges():
    op = FactorOperator(_panel())
    d = op.data
    v = np.asarray(_f_DD_ATR_20(d, op), float)
    a = d["asset"].astype(str).to_numpy()
    assert np.nanmin(v) >= 0
    assert np.isnan(v[a == "B.SH"]).all()                             # 不足 20 行
    assert np.isnan(v[a == "C.BJ"]).all()                             # 北交所不算
    dd = (a == "D.SZ")
    assert np.isnan(v[dd & (d["vol"].to_numpy() == 0)]).all()          # 停牌行为空


if __name__ == "__main__":
    test_matches_naive()
    test_edges()
    print("ok")
