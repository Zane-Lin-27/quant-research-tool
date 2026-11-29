"""quantlib.data.base.cyq_disp 的测试 (合成数据, 与逐项暴力递推对账).

跑法: /opt/miniconda3/envs/quant/bin/python quantlib/data/base/tests/test_cyq_disp.py
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quantlib.data.base.cyq import DayHist  # noqa: E402
from quantlib.data.base.cyq_disp import _State, disp_table, run_disp  # noqa: E402

STEP = 0.01
ASSETS = ["A", "B", "C"]


def _random_days(n_days, seed=0):
    """DayHist 列表 + 昨收 Series 列表; 第 7 天整天缺, 10% 票日停牌, 票 C 第 4 天起才有成交 (新股)."""
    rng = np.random.default_rng(seed)
    hists, refs = [], []
    for d in range(n_days):
        if d == 7:
            hists.append(None)
            refs.append(None)
            continue
        los, cnts, ws, trs = [], [], [], []
        for i, a in enumerate(ASSETS):
            c = int(rng.integers(1, 6))
            lo = int(200 + 30 * np.sin(d / 5 + i) + rng.integers(-3, 4))
            x = rng.random(c)
            tr = 0.0 if (rng.random() < 0.1 or (a == "C" and d < 4)) else float(rng.uniform(0.005, 0.3))
            los.append(lo)
            cnts.append(c)
            ws.append(x / x.sum())
            trs.append(tr)
        off = np.r_[0, np.cumsum(cnts)]
        adj = np.full(len(ASSETS), 2.0)
        hists.append(DayHist(str(d), np.array(ASSETS, dtype=object), np.array(los), np.array(cnts),
                             off, np.concatenate(ws), np.array(trs), adj))
        # 昨收: 槽坐标 ~ 205 附近随机游走, 折回不复权价 (÷ adj); B 第 5 天缺昨收 → 退回同比例卖出
        r = pd.Series(np.exp((205 + rng.normal(0, 15, len(ASSETS))) * STEP) / 2.0, index=ASSETS)
        if d == 5:
            r["B"] = np.nan
        refs.append(r)
    return hists, refs


def _brute(hists, refs, tab, decay=0.97):
    """逐票逐日字典版递推, 返回 [{asset: {槽: 占比}}] (每天一份)."""
    M = (len(tab) - 1) // 2
    st = {a: {} for a in ASSETS}
    out = []
    for h, ref in zip(hists, refs):
        if h is not None:
            for i, a in enumerate(h.assets):
                t = min(h.tr[i] * decay, 1 - 1e-6)
                if not (t > 0 and h.cnt[i] > 0):
                    continue
                s = st[a]
                tot = sum(s.values())
                r = np.log(ref[a] * h.adj[i]) / STEP if ref is not None else np.nan
                if tot > 0:
                    if not np.isfinite(r):
                        for b in s:
                            s[b] *= 1 - t / tot
                    else:
                        sv = {b: tab[min(max(int(np.floor(r - b)), -M), M) + M] for b in s if s[b] > 0}
                        R = sum(sv[b] * s[b] for b in sv)
                        for b in sv:
                            f = t * sv[b] / R
                            s[b] *= (1 - f) if f < 1 else 0.0
                w = h.w[h.off[i]:h.off[i + 1]]
                for k, v in enumerate(w):
                    s[h.lo[i] + k] = s.get(h.lo[i] + k, 0.0) + t * v
                tot = sum(s.values())
                for b in s:
                    s[b] /= tot
        out.append({a: {b: v for b, v in st[a].items() if v > 0} for a in ASSETS})
    return out


def _as_dict(df, adj=2.0):
    """run_disp 输出 → {asset: {槽: 占比}} (价格折回槽号)."""
    b = np.round(np.log(df["price"].to_numpy(np.float64) * adj) / STEP - 0.5).astype(int)
    out = {}
    for a, k, c in zip(df["asset"], b, df["chip"]):
        out.setdefault(a, {})[k] = float(c)
    return out


def _check(got, want, tol=2e-6):
    for a, g in got.items():
        w = want[a]
        assert set(g) <= set(w), a
        for b, v in g.items():
            assert abs(v - w[b]) < tol, (a, b, v, w[b])
        assert abs(sum(g.values()) - 1) < 1e-5


def test_matches_brute_force():
    hists, refs = _random_days(30)
    tab = disp_table(10.0, STEP)
    want = _brute(hists, refs, tab)
    rows = [d for d in range(30) if hists[d] is not None]
    res = run_disp(hists, refs, _State(), tab, rows, step=STEP, min_chip=1e-12)
    assert sorted(res) == rows
    for d in rows:
        traded = {a for i, a in enumerate(ASSETS) if hists[d].tr[i] > 0}
        got = _as_dict(res[d])
        assert set(got) == traded, (d, set(got), traded)
        _check(got, want[d])


def test_lambda0_is_uniform_decay():
    """λ = 0 → s ≡ 1, 退化成 cyq 的同比例换手 (无窗口): C_t ∝ Σ_k a_k Π_{m>k}(1 − a_m) D_k,
    只是首个成交日 k0 的权重是 1 (空状态上的第一笔沉积归一后就是全部筹码), 不是 a_k0。"""
    hists, refs = _random_days(25, seed=3)
    tab = disp_table(0.0, STEP)
    res = run_disp(hists, refs, _State(), tab, [24], step=STEP, min_chip=1e-12)
    got = _as_dict(res[24])
    for a in got:
        acc, first = {}, True
        for k, h in enumerate(hists):
            if h is None:
                continue
            i = ASSETS.index(a)
            if h.tr[i] <= 0:
                continue
            wt = 1.0 if first else 0.97 * h.tr[i]
            first = False
            for m in range(k + 1, 25):
                if hists[m] is not None and hists[m].tr[ASSETS.index(a)] > 0:
                    wt *= 1 - 0.97 * hists[m].tr[ASSETS.index(a)]
            for j, v in enumerate(h.w[h.off[i]:h.off[i + 1]]):
                acc[h.lo[i] + j] = acc.get(h.lo[i] + j, 0.0) + wt * v
        tot = sum(acc.values())
        _check({a: got[a]}, {a: {b: v / tot for b, v in acc.items()}})


def test_split_with_saved_state_equals_one_shot():
    hists, refs = _random_days(40, seed=1)
    tab = disp_table(10.0, STEP)
    days = [f"2020{d:04d}" for d in range(40)]
    one = run_disp(hists, refs, _State(), tab, [39], days=days, step=STEP)
    st = _State()
    run_disp(hists[:17], refs[:17], st, tab, [], days=days[:17], step=STEP)
    assert st.day == days[16]
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "s.npz")
        st.save(p, {"x": 1})
        assert _State.load(p, {"x": 2}) is None                  # 参数变了不认旧状态
        st2 = _State.load(p, {"x": 1})
    assert st2.day == st.day and set(st2.chips) == set(st.chips)
    two = run_disp(hists[17:], refs[17:], st2, tab, [22], days=days[17:], step=STEP)
    pd.testing.assert_frame_equal(one[39].reset_index(drop=True), two[22].reset_index(drop=True))


def test_elig_masks_output():
    hists, refs = _random_days(12, seed=2)
    tab = disp_table(10.0, STEP)
    elig = np.array([[True, False, True]])
    res = run_disp(hists, refs, _State(), tab, [11], elig=elig, step=STEP)
    assert "B" not in set(res[11]["asset"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
