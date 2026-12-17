"""quantlib.data.base.intraday_px 与上午执行口径的测试 (合成数据, 全在临时目录).

跑法: /opt/miniconda3/envs/quant/bin/python quantlib/data/base/tests/test_intraday_px.py
"""

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quantlib.data.base.intraday_px import IntradayPxUpdater, intraday_px_day  # noqa: E402
from quantlib.data.labels import (  # noqa: E402
    EXECUTIONS, LabelSpec, entry_blocked, execution_returns, label_arrays,
)
from quantlib.data.store.readers import load_adj_bar  # noqa: E402
from quantlib.data.store.sharded import adj_bar_store  # noqa: E402


def _times():
    am = [f"{9 + (30 + k) // 60:02d}:{(30 + k) % 60:02d}" for k in range(121)]          # 09:30 .. 11:30
    pm = [f"{13 + k // 60:02d}:{k % 60:02d}" for k in range(1, 121)]                     # 13:01 .. 15:00
    return am + pm


def make_1min(path):
    """A: 价格 = 10 + 0.01 k, 每分钟 100 股; B: 上午零成交 (临时停牌), 下午才有; C: 只有前 10 根."""
    t = _times()
    k = np.arange(len(t))
    a = pd.DataFrame({"asset": "A", "time": t, "close": 10 + 0.01 * k, "low": 10 + 0.01 * k - 0.005,
                      "vol": 100, "amount": (10 + 0.01 * k) * 100.0})
    b = pd.DataFrame({"asset": "B", "time": t, "close": 5.0, "low": 5.0,
                      "vol": np.where(k <= 120, 0, 200), "amount": np.where(k <= 120, 0.0, 1000.0)})
    c = a.iloc[:10].assign(asset="C")
    df = pd.concat([a, b, c], ignore_index=True)
    df["date"] = "2024-01-02"
    df["open"] = df["close"]
    df["high"] = df["close"]
    df.to_parquet(path, compression="gzip", index=False)
    return df


def test_intraday_px_day():
    with tempfile.TemporaryDirectory() as tmp:
        make_1min(f"{tmp}/20240102.parquet.gzip")
        out = intraday_px_day(f"{tmp}/20240102.parquet.gzip").set_index("asset")
    # A: 10:00 是下标 30, 11:30 是下标 120; 均价 = 等量加权 = 价格均值
    assert np.isclose(out.loc["A", "p1000"], 10.30)
    assert np.isclose(out.loc["A", "p1130"], 11.20)
    assert np.isclose(out.loc["A", "v1000"], 10 + 0.01 * 15)
    assert np.isclose(out.loc["A", "v1130"], 10 + 0.01 * 60)
    assert np.isclose(out.loc["A", "l1000"], 9.995)
    # B 上午没成交: 不留行; C 只有到 09:39 的 bar: 10:00 点价取最后一根 (09:39)
    assert "B" not in out.index
    assert np.isclose(out.loc["C", "p1000"], 10.09) and np.isclose(out.loc["C", "p1130"], 10.09)


def _adj_bar_rows():
    return pd.DataFrame({
        "asset": ["A", "B", "C", "A"],
        "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-02", "2011-06-01"]),
        "adj_open": [20.0, 10.0, 20.0, 1.0], "adj_close": [22.0, 10.0, 20.2, 1.0],
        "adj_vwap": [21.0, 10.5, 20.1, 1.5], "adj_low": [19.0, 9.0, 19.9, 0.9],
        "adj_factor": [2.0, 2.0, 2.0, 1.0], "amount": [1.0, 1.0, 1.0, 1.0],
    })


def test_load_adj_bar_intraday():
    with tempfile.TemporaryDirectory() as tmp:
        make_1min(f"{tmp}/20240102.parquet.gzip")
        IntradayPxUpdater(min_dir=tmp, out_dir=f"{tmp}/ipx").update()
        store = adj_bar_store(f"{tmp}/adj")
        rows = _adj_bar_rows()
        for c in store.value_cols:
            if c not in rows.columns:
                rows[c] = np.nan
        for _, g in rows.groupby("date"):
            store.upsert(g, update_manifest=False)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            px = load_adj_bar(columns=["adj_close", "adj_p1000", "adj_v1130"], adj_bar_dir=f"{tmp}/adj",
                              intraday_px_dir=f"{tmp}/ipx")
        px = px.set_index(["asset", "date"])
        assert list(px.columns) == ["adj_close", "adj_p1000", "adj_v1130"]
        a = px.loc[("A", pd.Timestamp("2024-01-02"))]
        assert np.isclose(a["adj_p1000"], 10.30 * 2.0, rtol=1e-6)          # 读时乘 adj_factor
        assert np.isclose(a["adj_v1130"], 10.60 * 2.0, rtol=1e-6)
        # B 没有分钟价 → 退回全天均价; 2011 年 (没有 1min) 同样退回
        assert px.loc[("B", pd.Timestamp("2024-01-02")), "adj_p1000"] == np.float32(10.5)
        assert px.loc[("A", pd.Timestamp("2011-06-01")), "adj_v1130"] == np.float32(1.5)
        # 2012 起 3 行里 B 一行退回 (33%) → 警告
        assert any("退回日线价" in str(x.message) for x in w)
        raw = load_adj_bar(columns=["adj_p1000"], adj_bar_dir=f"{tmp}/adj", intraday_px_dir=f"{tmp}/ipx",
                           intraday_fallback=False).set_index(["asset", "date"])
        assert np.isnan(raw.loc[("B", pd.Timestamp("2024-01-02")), "adj_p1000"])


def test_label_names_and_exposure():
    lab = LabelSpec.parse("fwd_open1_p1000_h4")
    assert (lab.entry_price, lab.exit_price, lab.horizon) == ("adj_open", "adj_p1000", 4)
    assert lab.name == "fwd_open1_p1000_h4" and np.isclose(lab.exposure_days, 4.125)
    assert LabelSpec.parse("fwd_v11301_v1130_h5").exposure_days == 5.0
    # 老口径数字不变
    assert LabelSpec.parse("close2open_5").exposure_days == 6.0
    assert EXECUTIONS["open2vwap"].exposure_days(1) == 1.5
    # open→p1000: 1D 被 T+1 顶到 T+2 10:00; 5D 落在 T+5 10:00
    s = EXECUTIONS["open2p1000"]
    assert s.exit_offset(1) == 2 and np.isclose(s.exposure_days(1), 1.125)
    assert s.exit_offset(5) == 5
    assert EXECUTIONS["p1130"].exit_offset(5) == 6 and EXECUTIONS["p1130"].exposure_days(5) == 5.0


def _panel():
    d = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    return pd.DataFrame({
        "asset": "A", "date": d,
        "adj_open": [10.0, 11.0, 12.0], "adj_close": [10.5, 11.5, 12.5],
        "adj_p1000": [10.2, 11.2, 12.2], "adj_v1000": [10.1, 11.1, 12.1], "adj_l1000": [9.9, 11.0, 11.9],
    })


def test_execution_returns_and_labels():
    df = _panel()
    r = execution_returns(df, "p1000")
    assert np.allclose(r["entry_ret"], df["adj_close"] / df["adj_p1000"] - 1)
    assert np.allclose(r["exit_ret"].iloc[1:], df["adj_p1000"].iloc[1:].values / df["adj_close"].iloc[:-1].values - 1)
    arr = label_arrays(df, ["fwd_open1_p1000_h1"])["fwd_open1_p1000_h1"]
    assert np.isclose(arr[0], 12.2 / 11.0 - 1) and np.isnan(arr[1])


def test_entry_blocked_intraday():
    df = _panel().assign(adj_pre_close=[10.0, 10.0, 10.0], adj_factor=1.0)
    codes = np.zeros(len(df), dtype=np.int64)
    cal = pd.DatetimeIndex(df["date"])
    # 信号 01-02 → 01-03 建仓, 涨停价 11.0: 前 30 分钟最低价 11.0 (整段封板) → 按 v1000 买不进
    assert bool(entry_blocked(df, "adj_v1000", 1, codes, calendar=cal)[0])
    df2 = df.assign(adj_l1000=[9.9, 10.5, 11.9])
    assert not entry_blocked(df2, "adj_v1000", 1, codes, calendar=cal)[0]


def test_engine_warns_unfunded():
    from quantlib.backtest.portfolio import _warn_unfunded
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _warn_unfunded(EXECUTIONS["open2p1000"])
        _warn_unfunded(EXECUTIONS["p1000"])
        _warn_unfunded(EXECUTIONS["open2open"])
    assert len(w) == 1 and "open2p1000" in str(w[0].message)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
