"""HFVV_VOL_20 / HFVV_AMP_20 的滚动部分 + minute_dispersion 单元测试 (合成数据, 不碰真实数据).

跑法: python quantlib/data/feature/tests/test_hfvv.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_daily import _hfvv_factor  # noqa: E402


def test_rolling_cv_matches_pandas():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2024-01-01", periods=60)
    panel, inp = [], []
    for a in ("A.SZ", "B.SH", "C.BJ", "D.SZ"):
        dd = days if a != "D.SZ" else days[10:]
        panel.append(pd.DataFrame({"asset": a, "date": dd}))
        v = rng.lognormal(0, 0.5, len(dd))
        inp.append(pd.DataFrame({"asset": a, "date": dd, "x": v}))
    panel = pd.concat(panel, ignore_index=True)
    inp = pd.concat(inp, ignore_index=True)
    inp = inp.drop(index=inp.index[(inp["asset"] == "A.SZ") & inp["date"].isin(days[20:26])])   # 停牌 6 天
    inp.attrs["end"] = days[-3]
    got = _hfvv_factor(panel, "x", inputs=inp)
    w = inp.pivot(index="date", columns="asset", values="x").reindex(days)
    r = w.rolling(20, min_periods=15)
    cv = (r.std() / r.mean()).where(w.notna())
    cv.index.name, cv.columns.name = "date", "asset"
    exp = cv.stack().rename("e").reset_index()
    m = panel.merge(exp, on=["asset", "date"], how="left")["e"].to_numpy()
    m[panel["asset"].str.endswith(".BJ").to_numpy()] = np.nan
    m[panel["date"].to_numpy() > np.datetime64(days[-3])] = np.nan
    assert np.allclose(got, m, equal_nan=True)
    assert np.isfinite(got).sum() > 50


class _MM:
    def __init__(self, assets, values):
        self.assets, self.values = assets, values

    def align(self, assets):
        return self.values[self.assets.get_indexer(pd.Index(assets))]


class _Ctx:
    asset_col = "asset"

    def __init__(self, mats, af):
        self.mats, self.af, self.cache = mats, af, {}

    def minute_matrix(self, col):
        return self.mats[col]

    def adj_factor(self):
        return self.af


def test_minute_dispersion():
    from quantlib.data.feature.factors_1min import minute_dispersion
    rng = np.random.default_rng(1)
    assets = pd.Index(["A.SZ", "B.SH", "C.BJ", "D.SZ"])
    n = len(assets)
    C = 10 * np.exp(np.cumsum(rng.normal(0, 0.001, (n, 241)), 1))
    H, L = C * 1.001, C * 0.999
    V = rng.integers(0, 1000, (n, 241)).astype(float)
    V[3, 1:] = 0                                       # 09:31 起零成交 → 不出值
    af = pd.Series([2.0, 1.0, 1.0, 1.0], index=assets)
    ctx = _Ctx({k: _MM(assets, v.astype("float32")) for k, v in dict(close=C, high=H, low=L, vol=V).items()}, af)
    out = minute_dispersion(ctx)
    assert list(out.index) == ["A.SZ", "B.SH"]
    Cf, Hf, Lf, Vf = (x.astype("float32").astype("float64") for x in (C, H, L, V))
    assert np.isclose(out.loc["A.SZ", "intraday_vol_sd"], Vf[0, 1:].std(ddof=1) / 2)
    amp = (Hf[1, 1:] - Lf[1, 1:]) / Cf[1, :-1]
    assert np.isclose(out.loc["B.SH", "intraday_amp_sd"], amp.std(ddof=1))


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
