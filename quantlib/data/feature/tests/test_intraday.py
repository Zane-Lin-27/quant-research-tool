"""compute_factor_io 的单元测试 —— 临时目录里造几天合成 1min 数据, 不碰真实数据.

跑法: python quantlib/data/feature/tests/test_intraday.py
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import quantlib.data.feature.updater as intraday  # noqa: E402
from quantlib.data.feature.sources import Intraday1minSource  # noqa: E402
from quantlib.data.feature.updater import FactorUpdater, compute_factor_io, to_daily_frame  # noqa: E402

DAYS = ["20240102", "20240103", "20240104", "20240105"]
ASSETS = ["000001.SZ", "000002.SZ", "600000.SH"]


def make_source(root):
    rng = np.random.default_rng(0)
    times = [f"{h:02d}:{m:02d}" for h in (9, 10, 11, 13, 14) for m in range(0, 60, 5)][:40]
    for d in DAYS:
        rows = []
        for a in ASSETS:
            px = 10 * np.exp(np.cumsum(rng.normal(0, 0.002, len(times))))
            vol = rng.integers(0, 1000, len(times))
            for t, c, v in zip(times, px, vol):
                rows.append(dict(asset=a, time=t, date=pd.Timestamp(d).date(), open=c, close=c,
                                 high=c * 1.001, low=c * 0.999, vol=int(v), amount=float(v * c * 100)))
        df = pd.DataFrame(rows).sample(frac=1, random_state=1)          # 打乱: load_day 要自己排序
        df.to_parquet(os.path.join(root, f"{d}.parquet.gzip"), index=False, compression="gzip")
    return Intraday1minSource(root=root)


def rv(bars, ctx):
    return (bars["ret"].fillna(0) ** 2).groupby(bars[ctx.asset_col]).sum()


def test_matches_manual_loop(src):
    got = compute_factor_io(rv, workers=1, progress=False)
    ref = pd.concat([to_daily_frame(rv(src.load_day(d), src.context(d)), d, name="rv") for d in DAYS])
    ref["date"] = ref["date"].astype("datetime64[ns]")
    ref = ref.sort_values(["date", "asset"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, ref)
    assert list(got.columns) == ["asset", "date", "rv"] and str(got["date"].dtype) == "datetime64[ns]"


def test_parallel_equals_serial(src):
    a = compute_factor_io(rv, workers=1, progress=False)
    b = compute_factor_io(rv, workers=3, progress=False)
    pd.testing.assert_frame_equal(a, b)


def test_columns_and_assets_pruning(src):
    full = compute_factor_io(rv, workers=1, progress=False)
    pruned = compute_factor_io(rv, columns=["ret"], workers=1, progress=False)  # ret -> 自动读 close
    pd.testing.assert_frame_equal(full, pruned)
    bars = src.load_day(DAYS[0], columns=["vwap"])
    assert {"asset", "time", "amount", "vol", "vwap"} <= set(bars.columns) and "close" not in bars.columns
    sub = compute_factor_io(rv, assets=["600000.SH"], progress=False)
    pd.testing.assert_frame_equal(sub.reset_index(drop=True),
                                  full[full["asset"] == "600000.SH"].reset_index(drop=True))


def test_return_shapes_and_names(src):
    # Series 自带的 name ("ret") 不用; 默认取函数名, lambda 叫 value, 注册函数去掉 _f_
    assert list(compute_factor_io(rv, progress=False).columns) == ["asset", "date", "rv"]
    assert list(compute_factor_io(lambda b, c: rv(b, c), progress=False).columns) == ["asset", "date", "value"]

    def _f_RV(bars, ctx):
        return rv(bars, ctx)
    assert list(compute_factor_io(_f_RV, progress=False).columns) == ["asset", "date", "RV"]
    forced = compute_factor_io(rv, name="my_rv", progress=False)
    assert list(forced.columns) == ["asset", "date", "my_rv"]

    def multi(bars, ctx):
        g = bars.groupby(ctx.asset_col)
        return pd.DataFrame({"last": g["close"].last(), "n": g["close"].size()})
    m = compute_factor_io(multi, progress=False)
    assert list(m.columns) == ["asset", "date", "last", "n"] and len(m) == len(DAYS) * len(ASSETS)

    def with_asset_col(bars, ctx):
        return bars.groupby(ctx.asset_col, as_index=False)["vol"].sum()
    w = compute_factor_io(with_asset_col, progress=False)
    assert list(w.columns) == ["asset", "date", "vol"]

    def with_inf(bars, ctx):
        s = rv(bars, ctx)
        s.iloc[0] = np.inf                      # 当 NaN, 整行丢掉
        return s
    assert len(compute_factor_io(with_inf, progress=False)) == len(DAYS) * (len(ASSETS) - 1)


def test_single_arg_fn_and_own_date_column(src):
    """fn(bars) 也行; fn 自己插的 date 列 (这里是 datetime.date 对象) 被丢掉, 以框架的为准."""
    def one_arg(bars):
        out = (bars["ret"].fillna(0) ** 2).groupby(bars["asset"]).sum().to_frame("rv").reset_index()
        out.insert(1, "date", bars["date"].iloc[0])
        return out
    got = compute_factor_io(one_arg, progress=False)
    ref = compute_factor_io(rv, progress=False)
    pd.testing.assert_frame_equal(got, ref)
    assert str(got["date"].dtype) == "datetime64[ns]"


def test_day_selection(src):
    a = compute_factor_io(rv, "2024-01-03", "2024-01-04", progress=False)
    b = compute_factor_io(rv, days=["20240104", "20240103"], progress=False)
    pd.testing.assert_frame_equal(a, b)
    assert sorted(a["date"].dt.strftime("%Y%m%d").unique()) == ["20240103", "20240104"]
    empty = compute_factor_io(rv, "20300101", "20300131", progress=False)
    assert empty.empty


def test_errors(src):
    def bad(bars, ctx):
        if ctx.date == "20240103":
            raise ZeroDivisionError("boom")
        return rv(bars, ctx)
    for workers in (1, 3):
        try:
            compute_factor_io(bad, workers=workers, progress=False)
            raise AssertionError("应当抛错")
        except RuntimeError as e:
            assert "20240103" in str(e) and "ZeroDivisionError" in str(e)
    out = compute_factor_io(bad, on_error="warn", workers=3, progress=False)
    assert "20240103" not in set(out["date"].dt.strftime("%Y%m%d"))
    assert len(out["date"].unique()) == len(DAYS) - 1


def test_updater_still_single_value():
    up = FactorUpdater()
    s = pd.Series([1.0, np.inf], index=pd.Index(["A", "B"], name="asset"))
    out = up._to_daily_frame(s, "20240102")
    assert list(out.columns) == ["asset", "date", "value"] and out["asset"].tolist() == ["A"]
    try:
        up._to_daily_frame(pd.DataFrame({"x": [1.0], "y": [2.0]}, index=["A"]), "20240102")
        raise AssertionError("多列应当报错")
    except ValueError:
        pass


# ---- 分钟矩阵 (ctx.minute_matrix / prev_minute_cube / minute_stats) ----
# 跨日回看按真实交易日历取前 n 天, 所以日期用日历里的真实交易日; 数据仍是合成的。
def _minute_source(root):
    from quantlib.data.feature.sources import MINUTE_LABELS
    from quantlib.data.store.readers import trading_calendar
    days = list(trading_calendar("20240102", "20240131").strftime("%Y%m%d"))[:10]
    rng = np.random.default_rng(7)
    assets = ["000001.SZ", "000002.SZ", "600000.SH", "920001.BJ"]
    times = list(MINUTE_LABELS)
    for k, d in enumerate(days):
        if k == 4:                                              # 缺一天分片
            continue
        frames = []
        for i, a in enumerate(assets):
            if (a == "000002.SZ" and k in (2, 6, 7)) or (a == "600000.SH" and k == 9):   # 停牌
                continue
            t = times + (["15:01", "15:30"] if a.endswith(".BJ") else [])           # BJ 盘后段应被丢弃
            vol = rng.integers(0, 3, len(t)) * (i + 1) * 100                         # 大量并列 / 0 成交
            frames.append(pd.DataFrame({"asset": a, "time": t, "date": pd.Timestamp(d).date(),
                                        "vol": vol.astype("int64"), "close": 10.0}))
        df = pd.concat(frames).sample(frac=1, random_state=k)
        df.to_parquet(os.path.join(root, f"{d}.parquet.gzip"), index=False, compression="gzip")
    return Intraday1minSource(root=root), days


def test_minute_stats_matches_groupby():
    from quantlib.data.feature.sources import MINUTE_LABELS, MINUTE_SLOTS, clear_minute_cache
    root = tempfile.mkdtemp()
    try:
        clear_minute_cache()
        src, days = _minute_source(root)
        today = days[-1]
        ctx = src.context(today)
        n, min_count = 6, 4
        hist = pd.concat([pd.read_parquet(src.shard_path(d)).assign(day=d) for d in days[-1 - n:-1]
                          if os.path.exists(src.shard_path(d))])
        hist = hist[hist["time"].isin(MINUTE_LABELS)]
        ref = hist.groupby(["asset", "time"])["vol"].agg(["mean", "std", "count"])

        st = ctx.minute_stats(n, "vol", min_count=min_count)
        assert st.days == tuple(days[-1 - n:-1])
        assert list(st.assets) == ["000001.SZ", "000002.SZ", "920001.BJ"]      # 600000.SH 今天停牌
        assert st.mean.shape == (3, MINUTE_SLOTS)
        for i, a in enumerate(st.assets):
            r = ref.loc[a].reindex(list(MINUTE_LABELS))
            np.testing.assert_array_equal(st.count[i], r["count"].to_numpy())
            ok = r["count"].to_numpy() >= min_count
            np.testing.assert_allclose(st.mean[i][ok], r["mean"].to_numpy()[ok], rtol=1e-12)
            np.testing.assert_allclose(st.std[i][ok], r["std"].to_numpy()[ok], rtol=1e-10)
            assert np.isnan(st.mean[i][~ok]).all() and np.isnan(st.std[i][~ok]).all()
        # 000002.SZ 窗口内停牌 2 天 + 缺分片 1 天 → 有效 3 天 < min_count, 整行 NaN
        assert st.count[1].max() == 3 and np.isnan(st.mean[1]).all()

        cube = ctx.prev_minute_cube(n, "vol")
        assert cube.values.shape == (n, 3, MINUTE_SLOTS) and not cube.values.flags.writeable
        assert cube.available.tolist() == [d != days[4] for d in st.days]
        assert np.isnan(cube.values[list(st.days).index(days[4])]).all()
        assert ctx.minute_stats(n, "vol", min_count=min_count) is st                # 同一天共用一份

        z = st.zscore(ctx.minute_matrix("vol"))
        tv = pd.read_parquet(src.shard_path(today)).set_index(["asset", "time"])["vol"]
        a, t = "000001.SZ", "10:31"
        s = MINUTE_LABELS.index(t)
        want = (tv[(a, t)] - st.mean[0, s]) / st.std[0, s] if st.std[0, s] > 0 else np.nan
        np.testing.assert_allclose(z[0, s], want)
        assert np.isfinite(z[np.isfinite(st.std) & (st.std > 0)]).all()
        assert np.isnan(z[st.std == 0]).all()
    finally:
        clear_minute_cache()
        shutil.rmtree(root)


def test_minute_matrix_cache_and_alignment():
    from quantlib.data.feature.sources import clear_minute_cache, minute_cache_info
    root = tempfile.mkdtemp()
    try:
        clear_minute_cache()
        src, days = _minute_source(root)
        m1 = src.minute_matrix(days[0], "vol")
        m2 = src.context(days[0]).minute_matrix("vol")
        assert m1 is m2 and minute_cache_info()["hits"] >= 1
        try:
            src.minute_matrix(days[4], "vol")
            raise AssertionError("缺分片应当抛 FileNotFoundError")
        except FileNotFoundError:
            pass
        al = m1.align(["920001.BJ", "XXXXXX.SZ"])
        assert al.dtype == np.float64 and np.isnan(al[1]).all() and np.isfinite(al[0]).all()
        # 多线程同时要同一批分片: 每个分片只读一次
        from concurrent.futures import ThreadPoolExecutor
        clear_minute_cache()
        have = [d for d in days if d != days[4]]
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(lambda d: src.minute_matrix(d, "vol"), have * 6))
        assert minute_cache_info()["misses"] == len(have) and all(g is got[i % len(have)] for i, g in enumerate(got))
        df = m1.to_frame()
        assert df.shape == (4, 241) and df.columns[0] == "09:30" and df.columns[-1] == "15:00"
    finally:
        clear_minute_cache()
        shutil.rmtree(root)


if __name__ == "__main__":
    root = tempfile.mkdtemp()
    try:
        source = make_source(root)
        intraday.get_source = lambda name: source      # compute_factor_io 固定读 1min 源, 测试里换成合成数据
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn(source) if fn.__code__.co_argcount else fn()
                print(f"ok  {name}")
    finally:
        shutil.rmtree(root)
