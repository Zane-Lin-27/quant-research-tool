"""quantlib.data.base.cyq 的测试 (合成数据, 与逐项暴力实现对账).

跑法: /opt/miniconda3/envs/quant/bin/python quantlib/data/base/tests/test_cyq.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quantlib.data.base.cyq import DayHist, _day_hist_kernel, compute_chips  # noqa: E402

STEP = 0.01


def test_day_hist_uniform_split():
    # 票 0: 一根 bar 落在单槽; 一根跨 3 槽. 票 1: vol=0 / NaN 价, 无有效成交. 编码 -1 跳过
    a0 = 1.0
    lo_p, hi_p = np.exp(100.25 * STEP), np.exp(102.75 * STEP)        # 槽 100..102, 覆盖 0.75 / 1 / 0.75
    codes = np.array([0, 0, 1, 1, -1])
    high = np.array([np.exp(50.6 * STEP), hi_p, 10.0, np.nan, 5.0])
    low = np.array([np.exp(50.4 * STEP), lo_p, 9.0, 9.0, 4.0])
    vol = np.array([100.0, 250.0, 0.0, 10.0, 99.0])
    lo, cnt, off, w = _day_hist_kernel(codes, high, low, vol, np.array([a0, 2.0]), STEP)
    assert lo[0] == 50 and cnt[0] == 53 and cnt[1] == 0
    h = w[off[0]:off[1]]
    assert abs(h.sum() - 1) < 1e-12
    assert abs(h[0] - 100 / 350) < 1e-12
    assert np.allclose(h[50:53], np.array([0.75, 1.0, 0.75]) / 2.5 * 250 / 350)
    assert np.all(h[1:50] == 0)


def _random_hists(n_days, assets, seed=0):
    rng = np.random.default_rng(seed)
    hists, dense = [], []
    for d in range(n_days):
        if d == 7:                                       # 整天缺数据
            hists.append(None)
            dense.append(None)
            continue
        los, cnts, ws, trs = [], [], [], []
        day = {}
        for i, _ in enumerate(assets):
            c = int(rng.integers(1, 6))
            lo = int(200 + 30 * np.sin(d / 5 + i) + rng.integers(-3, 4))
            x = rng.random(c)
            tr = 0.0 if rng.random() < 0.1 else float(rng.uniform(0.005, 0.3))   # 10% 停牌
            los.append(lo)
            cnts.append(c)
            ws.append(x / x.sum())
            trs.append(tr)
            if tr > 0:
                day[i] = (lo, x / x.sum(), tr)
        off = np.r_[0, np.cumsum(cnts)]
        hists.append(DayHist(str(d), np.array(assets, dtype=object), np.array(los), np.array(cnts),
                             off, np.concatenate(ws), np.array(trs), np.full(len(assets), 2.0)))
        dense.append(day)
    return hists, dense


def _brute(dense, i, d, window, decay):
    """C_d = Σ_k a_k Π_{m>k}(1 - a_m) D_k, a = decay·tr, k 取窗口 [d-window+1, d], 返回 {槽: 占比}."""
    acc = {}
    for k in range(d - window + 1, d + 1):
        if dense[k] is None or i not in dense[k]:
            continue
        lo, x, tr = dense[k][i]
        wt = decay * tr
        for m in range(k + 1, d + 1):
            if dense[m] is not None and i in dense[m]:
                wt *= 1 - decay * dense[m][i][2]
        for b, v in enumerate(x):
            acc[lo + b] = acc.get(lo + b, 0.0) + wt * v
    tot = sum(acc.values())
    return {b: v / tot for b, v in acc.items() if v > 0}


def test_window_matches_brute_force_and_is_chunk_invariant():
    for decay in (1.0, 0.97, 0.5):
        _check_window(decay)


def _check_window(decay):
    assets = ["A", "B", "C"]
    window, n_days = 12, 40
    hists, dense = _random_hists(n_days, assets)
    out_rows = list(range(window - 1, n_days))
    res = compute_chips(hists, out_rows, window=window, step=STEP, min_chip=0.0, decay=decay)
    for d in out_rows:
        if dense[d] is None:
            assert d not in res
            continue
        df = res[d]
        for i, a in enumerate(assets):
            got = df[df.asset == a]
            if i not in dense[d]:                         # 当天停牌: 不输出
                assert len(got) == 0
                continue
            exp = _brute(dense, i, d, window, decay)
            bins = np.rint(np.log(got.price.values.astype(float) * 2.0) / STEP - 0.5).astype(int)
            assert sorted(exp) == list(bins), (d, a)
            assert np.allclose(got.chip.values, [exp[b] for b in bins], rtol=1e-5, atol=1e-7), (d, a)
            assert abs(got.chip.sum() - 1) < 1e-5

    # 窗口只依赖自身 window 天: 从 d-window+1 冷启动单算一天, 与长段里算出的一致
    d = 33
    span = hists[d - window + 1:d + 1]
    alone = compute_chips(span, [window - 1], window=window, step=STEP, min_chip=0.0, decay=decay)[window - 1]
    pd.testing.assert_frame_equal(alone.reset_index(drop=True), res[d].reset_index(drop=True),
                                  check_exact=False, rtol=1e-5, atol=1e-7)


def test_eligibility_and_min_chip():
    assets = ["A", "B", "C"]
    window, n_days = 12, 20
    hists, _ = _random_hists(n_days, assets, seed=1)
    days = [f"2024{m:04d}" for m in range(101, 101 + n_days)]
    listed = pd.Series({"A": "20000101", "B": days[15]})        # B 上市太晚; C 不在上市表里
    res = compute_chips(hists, list(range(window - 1, n_days)), first_ok_day=listed,
                        window=window, step=STEP, min_chip=0.05, days=days)
    for df in res.values():
        assert set(df.asset) <= {"A"}
        assert (df.chip >= 0.05 - 1e-7).all() and abs(df.chip.sum() - 1) < 1e-5


def test_price_chain():
    import tempfile
    from quantlib.data.base.cyq import price_chain
    rows = {   # A: 第 2 天 10 送 10 (pre_close 折半); B: 第 2 天停牌, 第 3 天复牌; C: 第 3 天缺 pre_close
        "20240102": [("A", 10.0, 9.8), ("B", 5.0, 5.0), ("C", 3.0, 3.0)],
        "20240103": [("A", 5.1, 5.0), ("C", 3.1, 3.0)],
        "20240104": [("A", 5.2, 5.1), ("B", 5.5, 5.0), ("C", 3.2, np.nan)],
    }
    with tempfile.TemporaryDirectory() as d:
        for k, rs in rows.items():
            pd.DataFrame(rs, columns=["asset", "close", "pre_close"]).assign(date=k) \
                .to_parquet(f"{d}/{k}.parquet.gzip", index=False, compression="gzip")
        f = price_chain("20240101", "20240104", bar_dir=d)
        g = price_chain("20240101", "20240104", keep_from="20240104", bar_dir=d)
    assert list(f) == list(rows) and list(g) == ["20240104"]
    assert np.allclose(f["20240102"].values, 1.0)
    assert np.isclose(f["20240103"]["A"], 2.0) and np.isclose(f["20240104"]["A"], 2.0)
    assert np.isclose(f["20240104"]["B"], 1.0)                 # 停牌前收 5.0 = 复牌 pre_close
    assert np.isclose(f["20240104"]["C"], 1.0)                 # 缺 pre_close: 这步比值记 1
    assert np.isclose(g["20240104"]["A"], 2.0)                 # keep_from 只裁输出, 链仍从头算


def test_cyq_perf_day():
    import tempfile
    from quantlib.data.base.cyq_perf import cyq_perf_day
    step = 0.01
    # A: 4 个等权槽 → 对数价在 [u0, u0 + 4·step] 上均匀; B: 单槽; C: 无收盘价
    u0 = np.log(10.0)
    rows = [("A", np.exp(u0 + (i + 0.5) * step), 0.25) for i in range(4)] + \
           [("B", 5.0, 1.0), ("C", 3.0, 1.0)]
    df = pd.DataFrame(rows, columns=["asset", "price", "chip"]).assign(date=pd.Timestamp("2024-01-02"))
    df["price"] = df.price.astype("float32")
    df["chip"] = df.chip.astype("float32")
    close = pd.Series({"A": np.exp(u0 + 1.5 * step), "B": 6.0})
    with tempfile.TemporaryDirectory() as d:
        df.to_parquet(f"{d}/x.parquet", index=False)
        out = cyq_perf_day(f"{d}/x.parquet", close, step).set_index("asset")
    a = out.loc["A"]
    span = 4 * step
    for q in (5, 15, 50, 85, 95):
        assert np.isclose(a[f"cost_{q}pct"], np.exp(u0 + q / 100 * span), rtol=1e-5), q
    assert np.isclose(a.winner_rate, 1.5 / 4, atol=1e-5)
    assert np.isclose(a.weight_avg, (np.exp(u0 + span) - np.exp(u0)) / span, rtol=1e-5)
    assert np.isclose(a.his_low, 10.0, rtol=1e-5) and np.isclose(a.his_high, np.exp(u0 + span), rtol=1e-5)
    assert np.isclose(a.conc_90, (a.cost_95pct - a.cost_5pct) / (a.cost_95pct + a.cost_5pct))
    assert out.loc["B", "winner_rate"] == 1.0
    assert np.isnan(out.loc["C", "winner_rate"]) and np.isfinite(out.loc["C", "cost_50pct"])


def test_cyq_perf_peaks():
    import tempfile
    from quantlib.data.base.cyq_perf import cyq_perf_day
    step = 0.005
    # 两个高斯筹码峰: 低峰 (中心槽 40, 占 40%) / 高峰 (中心槽 120, 占 60%) + 中间一个 1% 的小凸起 (槽 80)
    k = np.arange(161)
    bump = lambda c, w: np.exp(-0.5 * ((k - c) / w) ** 2)
    dens = 0.40 * bump(40, 5) / bump(40, 5).sum() + 0.59 * bump(120, 5) / bump(120, 5).sum() \
        + 0.01 * bump(80, 1) / bump(80, 1).sum()
    keep = dens > 1e-12
    u0 = np.log(10.0)
    lp = u0 + k[keep] * step
    rows = []
    for a in ("MID", "TOP", "LOW", "NOC"):
        rows += [(a, p, c) for p, c in zip(np.exp(lp), dens[keep])]
    df = pd.DataFrame(rows, columns=["asset", "price", "chip"]).assign(date=pd.Timestamp("2024-01-02"))
    close = pd.Series({"MID": np.exp(u0 + 80 * step), "TOP": np.exp(u0 + 200 * step), "LOW": np.exp(u0 + 10 * step)})
    with tempfile.TemporaryDirectory() as d:
        df.to_parquet(f"{d}/x.parquet", index=False)
        out = cyq_perf_day(f"{d}/x.parquet", close, step).set_index("asset")
    m = out.loc["MID"]
    assert m.n_peaks == 2                                      # 1% 小凸起被合并 / 低于 3% 不算
    assert np.isclose(m.res_price, np.exp(u0 + 120 * step), rtol=1e-5)
    assert np.isclose(m.sup_price, np.exp(u0 + 40 * step), rtol=1e-5)
    assert abs(m.res_mass - 0.595) < 0.01 and abs(m.sup_mass - 0.405) < 0.01   # 盆地以谷为界, 小凸起各分一半
    assert 0.5 < m.res_mass05 < m.res_mass and m.res_max_price == m.res_price
    t = out.loc["TOP"]                                         # 收盘价在全部筹码上方: 无压力
    assert np.isnan(t.res_price) and np.isnan(t.res_mass05)
    assert np.isclose(t.sup_price, np.exp(u0 + 120 * step), rtol=1e-5)         # 最近支撑 = 峰位最高的
    assert np.isclose(t.sup_max_price, np.exp(u0 + 120 * step), rtol=1e-5) and t.n_peaks == 2
    lo = out.loc["LOW"]
    assert np.isnan(lo.sup_price) and np.isclose(lo.res_price, np.exp(u0 + 40 * step), rtol=1e-5)
    assert np.isclose(lo.res_max_price, np.exp(u0 + 120 * step), rtol=1e-5)
    n = out.loc["NOC"]                                         # 无收盘价: 只有 n_peaks
    assert n.n_peaks == 2 and n[["res_price", "sup_price", "sup_max_mass"]].isna().all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"✅ {name}")
