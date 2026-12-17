"""smart_impact_10 单元测试: 临时目录里的合成 1min 分片 (只借用真实交易日历), 对照独立的 pandas 写法.

跑法: python quantlib/data/feature/tests/test_smart_impact.py
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd  # noqa: E402

from quantlib.data.feature.factors_1min import SI_WINDOW, smart_impact  # noqa: E402
from quantlib.data.feature.sources import MINUTE_LABELS, Intraday1minSource, clear_minute_cache  # noqa: E402
from quantlib.data.store.readers import trading_calendar  # noqa: E402

A, B, C, D, E, F, BJ = ("000001.SZ", "000002.SZ", "000003.SZ", "600000.SH", "600001.SH", "600002.SH", "920001.BJ")
OFF = {B: (2, 6), C: (2, 6, 7), E: (9,)}        # 停牌日 (另有第 4 天整天缺分片): B 剩 7 天, C 剩 6 天, E 当日停牌


def _make(root):
    days = list(trading_calendar("20240102", "20240131").strftime("%Y%m%d"))[:SI_WINDOW]
    rng = np.random.default_rng(3)
    af = pd.DataFrame(1.0, index=days, columns=[A, B, C, D, E, F, BJ])
    af.loc[days[5]:, A] = 2.0                                                  # 窗口中途除权
    for k, d in enumerate(days):
        if k == 4:
            continue
        rows = []
        for a in af.columns:
            if k in OFF.get(a, ()):
                continue
            c = np.round(6 / af.loc[d, a] + 0.01 * np.cumsum(rng.integers(-1, 2, 241)), 2)     # 一跳一分 → 很多并列
            if a == D:
                c[:] = 5.5                                                    # 一字板: S 全为 0
            vol = rng.integers(0, 4, 241) * 100                                # 有 0 成交分钟
            x = pd.DataFrame({"asset": a, "time": MINUTE_LABELS, "close": c, "vol": vol, "amount": vol * c})
            rows.append(x.iloc[:-1] if a == F and k == 9 else x)               # F 当日缺一根 bar
        pd.concat(rows).sample(frac=1, random_state=k).to_parquet(
            os.path.join(root, f"{d}.parquet.gzip"), index=False, compression="gzip")
    return Intraday1minSource(root=root), days, af


def _ctx(src, days, af, day):
    ctx = src.context(day)
    ctx.cache[("adj_factor",)] = af.loc[day]                                  # 不读真实 adj_bar
    h = af.loc[:day].iloc[:-1].rename_axis("date").rename_axis("asset", axis=1).stack().rename("adj_factor").reset_index()
    h["date"] = pd.to_datetime(h["date"])
    n = SI_WINDOW - 1
    ctx.cache[("prev_daily", n, ("adj_factor",), n)] = h
    return ctx


def _naive(src, days, af, a):
    parts = []
    for d in days:
        if not os.path.exists(src.shard_path(d)):
            continue
        x = pd.read_parquet(src.shard_path(d))
        x = x[x["asset"] == a].sort_values("time").reset_index(drop=True)
        if len(x) != 241 or x["vol"].sum() == 0:
            continue
        c = x["close"]
        x["v"] = x["vol"] / af.loc[d, a]
        x["S"] = (c.pct_change().fillna(0).abs() / np.sqrt(np.sqrt(x["v"].where(x["v"] > 0)))).astype("float32")
        pre = [c[max(t - 1, 0)] / c[max(t - 6, 0)] - 1 for t in range(241)]
        post = [c[min(t + 5, 240)] / c[t] - 1 for t in range(241)]
        x["absD"] = np.abs(np.array(post) - np.array(pre)).astype("float32")
        parts.append(x)
    w = pd.concat(parts, ignore_index=True).dropna(subset=["S"])
    c = w[w["S"] > 0].sort_values("S", ascending=False, kind="stable")
    c = c[c["v"].cumsum().shift(fill_value=0) < 0.2 * w["v"].sum()]
    c = c[c["absD"] >= c["absD"].median()]
    return c["amount"].sum() / c["v"].sum() / (w["amount"].sum() / w["v"].sum())


def test_matches_naive_and_edges():
    root = tempfile.mkdtemp()
    try:
        clear_minute_cache()
        src, days, af = _make(root)
        got = smart_impact(_ctx(src, days, af, days[-1]))
        assert list(got.index) == [A, B]             # C 6 天; D 一字板; E 停牌; F 缺 bar; 北交所 → 都没有值
        for a in got.index:
            assert abs(got[a] - _naive(src, days, af, a)) < 1e-6, a
    finally:
        clear_minute_cache()
        shutil.rmtree(root)


def test_short_history_returns_none():
    root = tempfile.mkdtemp()
    try:
        clear_minute_cache()
        src, days, af = _make(root)
        for d in days[:6]:                           # 只留最后 4 天, 分片不足 7 天
            if os.path.exists(src.shard_path(d)):
                os.remove(src.shard_path(d))
        assert smart_impact(_ctx(src, days, af, days[-1])) is None
    finally:
        clear_minute_cache()
        shutil.rmtree(root)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
