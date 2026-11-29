"""筹码因子 (factors_cyq) 的单元测试: 合成 ChipDay, 不读盘.

没装 pytest 时: python -m quantlib.data.feature.tests.test_cyq_factors
"""
from types import SimpleNamespace

import numpy as np

from quantlib.data.base.cyq_perf import ChipDay, chip_summary
import pandas as pd

from quantlib.data.feature.factors_cyq import _f_cyq_dens_05, _f_cyq_width_70

STEP = 0.01


def _day(prices_by_asset, weights_by_asset=None):
    assets, starts, logp, chip = [], [0], [], []
    for i, (a, px) in enumerate(prices_by_asset.items()):
        w = np.ones(len(px)) if weights_by_asset is None else np.asarray(weights_by_asset[a], float)
        assets.append(a)
        logp.extend(np.log(px))
        chip.extend(w / w.sum())
        starts.append(starts[-1] + len(px))
    return ChipDay(assets=np.array(assets, dtype=object), starts=np.array(starts, np.int64),
                   logp=np.array(logp, np.float64), chip=np.array(chip, np.float64))


def test_width_matches_chip_summary_quantiles():
    rng = np.random.default_rng(0)
    px = {"A": np.exp(np.log(10) + STEP * np.arange(40)), "B": np.exp(np.log(5) + STEP * np.arange(15))}
    w = {"A": rng.random(40), "B": rng.random(15)}
    day = _day(px, w)
    got = _f_cyq_width_70(day, SimpleNamespace(step=STEP))
    r = chip_summary(day, None, STEP)               # 列: low, high, avg, winner, q5, q15, q50, q85, q95
    ref = (r[:, 7] - r[:, 5]) / r[:, 6]
    np.testing.assert_allclose(got.loc[["A", "B"]].to_numpy(), ref, rtol=1e-12)
    assert (got > 0).all()


def test_width_is_scale_invariant_and_wider_for_spread_out_chips():
    narrow = np.exp(np.log(10) + STEP * np.arange(5))
    wide = np.exp(np.log(10) + STEP * np.arange(50))
    day = _day({"N": narrow, "W": wide, "N2": narrow * 3.7})
    got = _f_cyq_width_70(day, SimpleNamespace(step=STEP))
    assert got["W"] > got["N"]
    np.testing.assert_allclose(got["N2"], got["N"], rtol=1e-9)     # 不复权价整体缩放 → 宽度不变


def test_empty_day():
    day = ChipDay(assets=np.array([], dtype=object), starts=np.array([0], np.int64),
                  logp=np.array([], np.float64), chip=np.array([], np.float64))
    assert len(_f_cyq_width_70(day, SimpleNamespace(step=STEP))) == 0


def _ctx(close: dict):
    return SimpleNamespace(step=STEP, close=lambda: pd.Series(close))


def test_dens_band_mass_brute_force():
    """逐槽对数均匀 → 细分 1000 份数值积分, 与核函数一致; 收盘价落在槽中间也对."""
    rng = np.random.default_rng(1)
    base = np.exp(np.log(10) + STEP * np.arange(30))
    day = _day({"A": base}, {"A": rng.random(30)})
    c = 10 * np.exp(STEP * 12.37)                 # 不在槽边界上
    got = _f_cyq_dens_05(day, _ctx({"A": c}))["A"]
    lp, w = day.logp, day.chip
    sub = (np.arange(1000) + 0.5) / 1000
    pts = (lp[:, None] - STEP / 2 + STEP * sub[None, :])
    inside = np.abs(pts - np.log(c)) <= 0.05
    ref = (w[:, None] * inside / 1000).sum() / w.sum()
    np.testing.assert_allclose(got, ref, atol=2e-4)


def test_dens_all_inside_is_one_and_missing_close_nan():
    px = np.exp(np.log(20) + STEP * np.arange(5))          # 4% 宽, 收盘在中间 → 全部在 ±5% 内
    day = _day({"A": px, "B": px * 2})
    got = _f_cyq_dens_05(day, _ctx({"A": 20 * np.exp(STEP * 2)}))
    np.testing.assert_allclose(got["A"], 1.0, rtol=1e-12)
    assert np.isnan(got["B"])                              # 没有收盘价


def test_dens_far_from_chips_is_zero():
    px = np.exp(np.log(10) + STEP * np.arange(10))
    got = _f_cyq_dens_05(_day({"A": px}), _ctx({"A": 20.0}))
    assert got["A"] == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
