"""RV_intraday / RSN_5 (subsampled_realized) 与 RV v3.0 (full_day_rv) 单元测试 (合成数据, 不碰真实数据).

跑法: python quantlib/data/feature/tests/test_rv5.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_1min import full_day_rv, subsampled_realized  # noqa: E402

T = 241


def _paths(n, sigma_day, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    step = sigma_day / np.sqrt(T - 1)
    lp = np.log(10) + np.c_[np.zeros(n), np.cumsum(rng.normal(0, step, (n, T - 1)), axis=1)]
    return np.exp(lp + rng.normal(0, noise, (n, T)))


def test_unbiased_without_noise():
    c = _paths(4000, 0.02)
    res = subsampled_realized(c, 5)
    assert abs(res["rv"].mean() / 0.02 ** 2 - 1) < 0.03
    assert abs(res["rsn"].mean() / res["rv"].mean() - 0.5) < 0.02
    assert abs(res["bpv"].mean() / res["rv"].mean() - 1) < 0.05   # 无跳跃时 BPV ≈ RV


def test_robust_to_bid_ask_noise():
    # 噪声 0.1% (≈ 10 元股票 1 tick): 1min RV 被抬高 ~2 * 240 * 0.001^2 / 0.02^2 = 120%
    c = _paths(4000, 0.02, noise=0.001)
    rv1 = np.sum(np.diff(np.log(c), axis=1) ** 2, axis=1).mean()
    rv5 = subsampled_realized(c, 5)["rv"].mean()
    assert rv1 / 0.02 ** 2 > 2.0
    assert rv5 / 0.02 ** 2 < 1.35


def test_ffill_and_nan_rows():
    c = _paths(3, 0.02)
    c[0, 100:110] = np.nan            # 停牌分钟: 前值填充, 不产生 NaN
    c[1, :] = np.nan                  # 整天无数据: 结果为 0 (调用方 _subsampled 会先剔掉这种行)
    res = subsampled_realized(c, 5)
    assert np.isfinite(res["rv"]).all()
    assert res["rv"][1] == 0


class _FakeCtx:
    """full_day_rv 只用到 ctx.minute_matrix("close") 与 ctx.daily_bar(...)。"""
    def __init__(self, close, assets, daily):
        self._m = type("M", (), {"values": close, "assets": pd.Index(assets)})()
        self._d = daily

    def minute_matrix(self, col):
        return self._m

    def daily_bar(self, columns):
        return self._d[list(columns)]


def _daily_and_close(seed=1):
    c = _paths(3, 0.02, seed=seed)
    c[1, :5] = np.nan                           # 开盘后前几分钟没成交: 用开盘价填
    daily = pd.DataFrame({"pre_close": [9.8, 10.1, 10.0], "open": [9.9, 10.05, 10.0],
                          "close": [c[0, -1] * 1.002, c[1, -1], c[2, -1]]},   # A 日线收盘 ≠ 15:00 bar
                         index=["A", "B", "SUSP"])
    return c, daily.drop(index="SUSP")          # 停牌: 有 1min 没日线 → 不出值


def test_full_day_rv_k1_telescopes_and_masks():
    c, daily = _daily_and_close()
    rv = full_day_rv(_FakeCtx(c, ["A", "B", "SUSP"], daily), k=1)
    assert list(rv.index) == ["A", "B"]
    lp = np.log(np.column_stack([daily["pre_close"], daily["open"],
                                 pd.DataFrame(c[:2]).ffill(axis=1).T.fillna(daily["open"].reset_index(drop=True)).T,
                                 daily["close"]]))
    r = np.diff(lp, axis=1)
    assert np.allclose(r.sum(axis=1), np.log(daily["close"] / daily["pre_close"]))   # 各段之和 = r_cc
    assert np.allclose(rv.to_numpy(), (r ** 2).sum(axis=1))
    assert rv["A"] > np.log(9.9 / 9.8) ** 2 + np.log(1.002) ** 2                       # 隔夜与尾段都算进去了


def test_full_day_rv_k5_grids():
    c, daily = _daily_and_close()
    rv = full_day_rv(_FakeCtx(c, ["A", "B", "SUSP"], daily))           # 默认 k = 5
    assert list(rv.index) == ["A", "B"]
    cf = pd.DataFrame(c[:2]).ffill(axis=1).T.fillna(daily["open"].reset_index(drop=True)).T.to_numpy()
    lo, lc = np.log(daily["open"].to_numpy()), np.log(daily["close"].to_numpy())
    on2 = np.log(daily["open"] / daily["pre_close"]).to_numpy() ** 2
    acc = np.zeros(2)
    for off in range(5):
        r = np.diff(np.column_stack([lo, np.log(cf[:, off::5]), lc]), axis=1)
        assert np.allclose(r.sum(axis=1), lc - lo)                     # 每张网格都覆盖 open → close
        acc += (r ** 2).sum(axis=1)
    assert np.allclose(rv.to_numpy(), on2 + acc / 5)


def test_full_day_rv_k5_robust_to_noise():
    n = 4000
    c = _paths(n, 0.02, noise=0.001, seed=3)
    daily = pd.DataFrame({"pre_close": c[:, 0], "open": c[:, 0], "close": c[:, -1]},
                         index=[f"S{i}" for i in range(n)])
    ctx = _FakeCtx(c, list(daily.index), daily)
    assert full_day_rv(ctx, k=1).mean() / 0.02 ** 2 > 2.0
    assert full_day_rv(ctx, k=5).mean() / 0.02 ** 2 < 1.35


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
