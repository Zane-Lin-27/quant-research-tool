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




def test_jump5_components_planted_jump():
    """合成 300 只票的 1min 收盘: 第 0 只在 10:00 那根 5 分钟上跳 3%, 第 1 只在 14:00 下跳 3%。"""
    from quantlib.data.feature.factors_1min import JUMP5_GRID, jump5_components
    rng = np.random.default_rng(7)
    n = 300
    r = rng.normal(0, 0.0005, (n, 241))
    r[:, 0] = 0.0
    r[0, 30] += 0.03                    # 槽 30 = 10:00, 落在 09:55→10:00 那根
    r[1, 211] -= 0.03                   # 槽 211 = 14:31 → 14:30→14:35 那根
    close = 10 * np.exp(np.cumsum(r, axis=1))
    pre = np.full(n, 10.0)
    ok = np.ones(n, bool)
    ok[2] = False
    out = jump5_components(close, pre, ok)
    assert np.isnan(out.loc[2]).all()
    assert out.loc[0, "NJ"] >= 1 and out.loc[0, "JU"] > 0.025 and out.loc[0, "JD"] == 0
    assert out.loc[1, "JD"] < -0.025 and out.loc[1, "JU"] == 0
    assert (out.loc[3:, "NJ"] == 0).mean() > 0.95
    v = out.dropna()
    assert np.allclose(v["J"], v["JU"] + v["JD"])
    P = close[:, JUMP5_GRID]
    intra = np.log(P[:, -1] / P[:, 0])
    ix = intra - intra[ok].mean()
    assert np.allclose((v["J"] + v["C"]).to_numpy(), ix[ok], atol=1e-10)     # 超额日内收益 = 跳跃 + 连续


def test_ju20_rolling_matches_pandas():
    from quantlib.data.feature.factors_daily import _ju_factor
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2024-01-01", periods=60)
    panel = pd.DataFrame([(a, d) for a in ("A", "B", "C") for d in days], columns=["asset", "date"])
    panel = panel.drop(index=[70, 71, 72, 150]).reset_index(drop=True)          # B 停牌几天, C 少一天
    inp = panel.assign(jump_up_5m=np.where(rng.random(len(panel)) < 0.2, rng.random(len(panel)) * 0.03, 0.0))
    inp = inp.drop(index=[5, 6, 7])                                               # 1min 缺几天 → 空
    inp.attrs["end"] = days[-3]
    got = _ju_factor(panel, inputs=inp)
    W = panel.merge(inp, on=["asset", "date"], how="left").pivot(index="date", columns="asset", values="jump_up_5m")
    W = W.reindex(sorted(panel["date"].unique()))
    exp = W.rolling(20, min_periods=15).sum().stack(future_stack=True).rename("e").reset_index()
    exp = panel.merge(exp, on=["asset", "date"], how="left")["e"].to_numpy()
    exp[panel["date"].to_numpy() > np.datetime64(days[-3])] = np.nan
    assert np.allclose(got, exp, equal_nan=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
