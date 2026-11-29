"""APB_5 / APB_20 (日频) 与 APB_intraday (1min) 单元测试 (合成数据, 不碰真实数据).

跑法: python quantlib/data/feature/tests/test_apb.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_1min import APB_MIN_BUCKETS, apb_intraday  # noqa: E402
from quantlib.data.feature.factors_daily import APB_WINDOWS, _apb  # noqa: E402
from quantlib.factor.operators import FactorOperator  # noqa: E402


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for a, n in (("A", 60), ("B", 3), ("C", 30)):
        vw = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        vol = rng.integers(1, 1000, n).astype(float)
        af = np.where(np.arange(n) < n // 2, 1.0, 2.0)              # 中途除权: 复权价翻倍, 复权量减半
        out.append(pd.DataFrame({"asset": a, "date": pd.bdate_range("2024-01-01", periods=n),
                                 "adj_vwap": vw, "vol": vol, "amount": vol * vw / af, "adj_factor": af}))
    p = pd.concat(out, ignore_index=True)
    p.loc[5, ["vol", "amount"]] = 0.0                                  # 无成交日不计
    p.loc[9, "adj_vwap"] = np.nan
    return p


def _naive(p, w, m):
    ok = (p["vol"] > 0) & (p["amount"] > 0) & (p["adj_vwap"] > 0)
    vw = p["adj_vwap"].where(ok)
    q = (p["vol"] / p["adj_factor"]).where(ok)                         # 研究口径: 复权量 = vol / adj_factor
    g = p["asset"]
    roll = lambda s: s.groupby(g).transform(lambda x: x.rolling(w, min_periods=1).sum())
    k = ok.astype(float).groupby(g).transform(lambda x: x.rolling(w, min_periods=1).sum())
    num = roll(vw.fillna(0)) / k
    den = roll((vw * q).fillna(0)) / roll(q.fillna(0))
    return np.log(num / den).where(k >= m).to_numpy()


def test_daily_matches_naive():
    p = _panel()
    op = FactorOperator(p)
    for w, m in APB_WINDOWS.items():
        got, exp = _apb(op.data, op, w, m), _naive(op.data, w, m)
        assert np.array_equal(np.isnan(got), np.isnan(exp)), w
        assert np.nanmax(np.abs(got - exp)) < 1e-10, w


def test_daily_edges():
    p = _panel()
    op = FactorOperator(p)
    d = op.data
    got = _apb(d, op, 5, 4)
    b = (d["asset"] == "B").to_numpy()
    assert np.isnan(got[b]).all()                                      # 只有 3 行, 不够 4 个有效日
    flat = d.assign(adj_vwap=7.0, amount=d["vol"] * 7.0)
    assert np.nanmax(np.abs(_apb(flat, op, 5, 4))) < 1e-12              # 价格不变 → 0


def _bars(seed=1):
    rng = np.random.default_rng(seed)
    times = ([f"09:{m:02d}" for m in range(30, 60)] + [f"10:{m:02d}" for m in range(60)]
             + [f"11:{m:02d}" for m in range(31)] + [f"13:{m:02d}" for m in range(1, 60)]
             + [f"14:{m:02d}" for m in range(60)] + ["15:00"])
    assert len(times) == 241
    rows = []
    for a in ("X", "Y", "Z"):
        px = 10 * np.exp(np.cumsum(rng.normal(0, 0.001, 241)))
        vol = rng.integers(0, 500, 241).astype(float)
        if a == "Z":
            vol[40:] = 0                                                # 只有前 8 组有成交 → NaN
        rows.append(pd.DataFrame({"asset": a, "time": times, "vol": vol, "amount": vol * px}))
    late = pd.DataFrame({"asset": "X", "time": ["15:05", "15:10"], "vol": [1e6, 1e6], "amount": [1e9, 1e9]})
    return pd.concat(rows + [late], ignore_index=True)                  # 盘后 bar 应被丢掉


def _naive_intraday(bars):
    rows = {}
    for a, d in bars.groupby("asset"):
        d = d[d["time"] <= "15:00"].reset_index(drop=True)
        b = np.maximum(np.arange(len(d)) - 1, 0) // 5                    # 0..240 槽 → 48 组
        g = d.groupby(b)[["vol", "amount"]].sum()
        g = g[g["vol"] > 0]
        if len(g) < APB_MIN_BUCKETS:
            continue
        rows[a] = np.log((g["amount"] / g["vol"]).mean() / (d["amount"].sum() / d["vol"].sum()))
    return pd.Series(rows)


def test_intraday_matches_naive():
    bars = _bars()
    ctx = SimpleNamespace(asset_col="asset", time_col="time")
    got = apb_intraday(bars, ctx).sort_index()
    exp = _naive_intraday(bars).sort_index()
    assert list(got.index) == ["X", "Y"]
    assert np.allclose(got.to_numpy(), exp.to_numpy(), rtol=0, atol=1e-12)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(name, "ok")
