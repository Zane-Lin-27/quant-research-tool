"""ACC_cond_20 / FACC_corr_20 (日频) 与 ER_ind / CQ_ind (1min) 单元测试 (合成数据, 对照逐票朴素写法, 不碰真实数据).

跑法: python quantlib/data/feature/tests/test_deep_factor.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_1min import RP_SLOTS, resid_path_ind  # noqa: E402
from quantlib.data.feature.factors_daily import _f_ACC_cond_20, _f_TURN_20, _facc, _mf_sm  # noqa: E402
from quantlib.factor.operators import FactorOperator  # noqa: E402

DAYS = pd.bdate_range("2024-01-01", periods=70)


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for a in ("000001.SZ", "000002.SZ", "600000.SH", "600001.SH", "300001.SZ", "830001.BJ"):
        keep = rng.random(len(DAYS)) > 0.08                         # 随机停牌 (面板里没有这行)
        d = DAYS[keep]
        n = len(d)
        close = 10 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
        pre = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.002, n))
        out.append(pd.DataFrame({"asset": a, "date": d, "adj_close": close, "adj_pre_close": pre,
                                 "vol": rng.integers(1, 1000, n).astype(float),
                                 "turnover_rate_f": np.exp(rng.normal(0, 0.5, n))}))
    p = pd.concat(out, ignore_index=True).sort_values(["asset", "date"]).reset_index(drop=True)
    p.loc[7, "vol"] = 0.0                                             # 无成交行不计
    return p


def _naive_acc(p):
    ok = (p["vol"] > 0) & ~p["asset"].str.endswith(".BJ")
    q = p[ok].copy()
    q["ret"] = q["adj_close"] / q["adj_pre_close"] - 1
    q["x"] = q["ret"] - q.groupby("date")["ret"].transform("median")
    q["lt"] = np.log(q["turnover_rate_f"])
    out = pd.Series(np.nan, index=p.index)
    for a, g in q.groupby("asset"):
        g = g.set_index("date").reindex(DAYS)                         # 交易日网格
        lt, x = g["lt"].to_numpy(), g["x"].to_numpy()
        for t in range(len(DAYS)):
            if np.isnan(x[t]):
                continue
            hs, ls = [], []
            if t < 19:                                                # 20 日窗口要完整落在面板内
                continue
            for u in range(t - 19, t + 1):
                if np.isnan(x[u]):
                    continue
                pv = lt[max(0, u - 20):u]
                if np.isfinite(pv).sum() < 15:                        # 前 20 个交易日里有效 >= 15
                    continue
                s = lt[u] - np.nanmean(pv)
                (hs if s > 0 else ls).append(x[u])
            if len(hs) >= 3 and len(ls) >= 3:
                idx = p.index[(p["asset"] == a) & (p["date"] == DAYS[t])][0]
                out[idx] = np.mean(hs) - np.mean(ls)
    return out.to_numpy()


def test_acc_matches_naive():
    p = _panel()
    got, exp = _f_ACC_cond_20(p, None), _naive_acc(p)
    assert np.array_equal(np.isnan(got), np.isnan(exp))
    assert np.nanmax(np.abs(got - exp)) < 1e-12
    assert np.isnan(got[p["asset"].str.endswith(".BJ")]).all()
    assert np.isfinite(got).sum() > 100


def test_facc_matches_naive():
    p = _panel(1)
    rng = np.random.default_rng(5)
    mf = p[["asset", "date"]].copy()
    mf["nb"] = rng.normal(0, 0.1, len(mf))
    mf = mf.drop(index=[3, 50])                                       # 个别票日缺资金流
    got = _facc(p, mf)
    ok = (p["vol"] > 0) & ~p["asset"].str.endswith(".BJ")
    q = p[ok].merge(mf, on=["asset", "date"], how="left")
    q["ret"] = q["adj_close"] / q["adj_pre_close"] - 1
    q["rq"] = q.groupby("date")["ret"].rank(pct=True)
    q["rf"] = q.groupby("date")["nb"].rank(pct=True)
    exp = pd.Series(np.nan, index=p.index)
    for a, g in q.groupby("asset"):
        g = g.set_index("date").reindex(DAYS)
        for t in range(len(DAYS)):                                   # 窗口不足 20 行时只要有效对数 >= 15 也出值 (同 pandas)
            if np.isnan(g["rq"].iloc[t]):
                continue
            w = g.iloc[max(0, t - 19):t + 1][["rf", "rq"]].dropna()
            if len(w) >= 15:
                idx = p.index[(p["asset"] == a) & (p["date"] == DAYS[t])][0]
                exp[idx] = np.corrcoef(w["rf"], w["rq"])[0, 1]
    exp = exp.to_numpy()
    assert np.array_equal(np.isnan(got), np.isnan(exp))
    assert np.nanmax(np.abs(got - exp)) < 1e-10
    assert np.isfinite(got).sum() > 50


def test_mf_sm_matches_naive():
    p = _panel(2)
    rng = np.random.default_rng(7)
    mf = p[["asset", "date"]].copy()
    mf["sm"] = rng.normal(0, 0.1, len(mf))
    mf = mf.drop(index=[4, 60])
    got = _mf_sm(p, mf)
    ok = (p["vol"] > 0) & ~p["asset"].str.endswith(".BJ")
    q = p[ok].merge(mf, on=["asset", "date"], how="left")
    exp = pd.Series(np.nan, index=p.index)
    for a, g in q.groupby("asset"):
        g = g.set_index("date").reindex(DAYS)                         # 交易日网格, 停牌日为空
        for t in range(len(DAYS)):
            if np.isnan(g["vol"].iloc[t]):
                continue
            w = g["sm"].iloc[max(0, t - 19):t + 1].dropna()
            if len(w) >= 15:
                exp[p.index[(p["asset"] == a) & (p["date"] == DAYS[t])][0]] = w.mean()
    exp = exp.to_numpy()
    assert np.array_equal(np.isnan(got), np.isnan(exp))
    assert np.nanmax(np.abs(got - exp)) < 1e-12
    assert np.isfinite(got).sum() > 100


def test_mf_lg_window_generic():
    """MF_LG_60 走同一个 _mf_sm: 换档位列名 / 窗口 / 最少天数, 与 pandas 网格滚动一致。"""
    p = _panel(3)
    rng = np.random.default_rng(9)
    mf = p[["asset", "date"]].copy()
    mf["lg"] = rng.normal(0, 0.1, len(mf))
    got = _mf_sm(p, mf, "lg", 30, 20)
    ok = (p["vol"] > 0) & ~p["asset"].str.endswith(".BJ")
    q = p[ok].merge(mf, on=["asset", "date"])
    w = q.pivot(index="date", columns="asset", values="lg").reindex(DAYS).rolling(30, min_periods=20).mean()
    exp = np.array([w.at[d, a] if o else np.nan for a, d, o in zip(p["asset"], p["date"], ok)])
    assert np.array_equal(np.isnan(got), np.isnan(exp)) and np.nanmax(np.abs(got - exp)) < 1e-12


def test_turn_20():
    p = _panel(4).sort_values(["asset", "date"]).reset_index(drop=True)
    op = FactorOperator(p)
    got = _f_TURN_20(op.data, op)
    exp = p.groupby("asset")["turnover_rate_f"].transform(lambda s: s.rolling(20, min_periods=10).mean()).to_numpy()
    assert np.array_equal(np.isnan(got), np.isnan(exp)) and np.nanmax(np.abs(got - exp)) < 1e-12


def _bars(seed=0):
    rng = np.random.default_rng(seed)
    times = [f"{h:02d}:{m:02d}" for h, m in
             [(9, 30)] + [(9 + (30 + i) // 60, (30 + i) % 60) for i in range(1, 121)] +
             [(13 + i // 60, i % 60) for i in range(1, 121)]]
    assert len(times) == RP_SLOTS and times[-1] == "15:00"
    out = []
    for a in ("A1.SZ", "A2.SZ", "A3.SH", "B1.SH", "B2.SZ", "C1.SZ", "FLAT.SZ", "SHORT.SZ", "X.BJ"):
        c = 10 * np.exp(np.cumsum(rng.normal(0, 0.002, RP_SLOTS)))
        if a == "FLAT.SZ":
            c = np.full(RP_SLOTS, 11.0)
        out.append(pd.DataFrame({"asset": a, "time": times, "close": c, "vol": rng.integers(1, 100, RP_SLOTS).astype(float)}))
    b = pd.concat(out, ignore_index=True)
    b = b[~((b["asset"] == "SHORT.SZ") & (b["time"] > "14:50"))]       # bar 不全
    return b.reset_index(drop=True)


def test_resid_path_matches_naive():
    b = _bars()
    mv = pd.DataFrame({"asset": ["A1.SZ", "A2.SZ", "A3.SH", "B1.SH", "B2.SZ", "C1.SZ", "FLAT.SZ"],
                       "circ_mv": [1.0, 2.0, 3.0, 5.0, 1.0, 4.0, 2.0]})
    ind = pd.Series({"A1.SZ": "I1", "A2.SZ": "I1", "A3.SH": "I1", "B1.SH": "I2", "B2.SZ": "I2", "FLAT.SZ": "I2"})  # C1 无分类
    ctx = SimpleNamespace(asset_col="asset", time_col="time", date="20240102",
                          cache={("sw_l1",): ind}, prev_daily=lambda n, cols, max_days: mv)
    got = resid_path_ind(b, ctx)
    assert set(got.index) == {"A1.SZ", "A2.SZ", "A3.SH", "B1.SH", "B2.SZ", "C1.SZ", "FLAT.SZ"}
    assert got.loc["FLAT.SZ"].isna().all()
    # 朴素写法
    R = {a: np.r_[0.0, np.diff(np.log(g["close"].to_numpy()))] for a, g in b.groupby("asset") if a in set(mv["asset"])}
    w = mv.set_index("asset")["circ_mv"]
    rm = sum(w[a] * R[a] for a in R) / w.sum()
    for a in ("A1.SZ", "B2.SZ", "C1.SZ"):
        if a in ind:
            mem = [m for m in R if ind.get(m) == ind[a]]
            ri = sum(w[m] * R[m] for m in mem) / w[mem].sum()
        else:
            ri = rm
        P = np.cumsum(R[a] - ri)
        er = abs(P[-1]) / np.abs(np.diff(P)).sum()
        cq = np.mean(P <= P[-1] + 1e-12)
        assert abs(got.loc[a, "ER_ind"] - er) < 1e-12, a
        assert abs(got.loc[a, "CQ_ind"] - cq) < 1e-12, a
    assert ctx.cache[("resid_path_ind",)] is got                     # 两个指标共用一次计算


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
