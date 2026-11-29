"""信号生成器: 截面排名口径、定期调仓、缓冲带持仓.

跑法: python -m pytest quantlib/backtest/tests/test_signals.py -q
      (没装 pytest 也可以直接 python quantlib/backtest/tests/test_signals.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from quantlib.backtest.signal_generator import SignalGenerator, buffered_holdings  # noqa: E402


def _panel(n_days=30, n_assets=40, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "asset": np.repeat([f"{i:06d}.SZ" for i in range(n_assets)], n_days),
        "date": np.tile(pd.bdate_range("2024-01-01", periods=n_days), n_assets),
    })
    df["f"] = np.round(rng.normal(size=len(df)), 1)                 # 有并列
    df.loc[rng.random(len(df)) < 0.1, "f"] = np.nan
    df["delete_flag"] = (rng.random(len(df)) < 0.2).astype(float)
    return df.sample(frac=0.95, random_state=seed).reset_index(drop=True)      # 乱序 + 缺行


def test_topk_matches_pandas_rank_on_buyable_rows():
    df = _panel()
    for ascending in (True, False):
        out = SignalGenerator.topk_signal(df, "f", k=5, ascending=ascending)
        ok = df["f"].notna() & (df["delete_flag"] != 1)
        ref = df.loc[ok].groupby("date")["f"].rank(ascending=ascending, method="first").reindex(df.index)
        np.testing.assert_array_equal(out["signal_rank"].to_numpy(), ref.to_numpy())
        np.testing.assert_array_equal(out["LONG_SIG"].to_numpy(), (ref <= 5).to_numpy())
        assert not out["SHORT_SIG"].any()
        assert out.loc[out["LONG_SIG"]].groupby("date").size().max() <= 5
    assert "LONG_SIG" not in df.columns                              # 不改传入的面板


def test_top_bottom_matches_pandas_pct_rank():
    df = _panel(seed=1)
    out = SignalGenerator.top_bottom_signal(df, "f", long_quantile=0.2, short_quantile=0.8)
    ok = df["f"].notna() & (df["delete_flag"] != 1)
    ref = df.loc[ok].groupby("date")["f"].rank(pct=True).reindex(df.index)
    np.testing.assert_array_equal(out["signal_rank"].to_numpy(), ref.to_numpy())
    np.testing.assert_array_equal(out["LONG_SIG"].to_numpy(), (ref <= 0.2).to_numpy())
    np.testing.assert_array_equal(out["SHORT_SIG"].to_numpy(), (ref >= 0.8).to_numpy())


def test_rebalance_signal_replaces_the_list_on_rebalance_days():
    """调仓日没进 Top-K 的票当天就出名单 (旧实现会一直留着, 名单越滚越大)."""
    dates = pd.bdate_range("2024-01-01", periods=6)
    rows = []
    for i, d in enumerate(dates):
        rows += [("A", d, 3.0 if i < 2 else 1.0), ("B", d, 1.0 if i < 2 else 3.0), ("C", d, 2.0)]
    df = pd.DataFrame(rows, columns=["asset", "date", "f"])
    out = SignalGenerator.rebalance_signal(df, "f", k=1, rebalance_freq=2, ascending=False)
    held = out.pivot(index="date", columns="asset", values="LONG_SIG")
    assert held["A"].tolist() == [True, True, False, False, False, False]
    assert held["B"].tolist() == [False, False, True, True, True, True]
    assert not held["C"].any()
    assert (held.sum(axis=1) == 1).all()


def test_rebalance_signal_matches_loop_reference():
    df = _panel(n_days=23, seed=2)
    k, freq = 4, 5
    out = SignalGenerator.rebalance_signal(df, "f", k=k, rebalance_freq=freq, ascending=False)
    dates = np.sort(df["date"].unique())
    picked, expect = set(), {}
    for i, d in enumerate(dates):
        if i % freq == 0:
            day = df[(df["date"] == d) & df["f"].notna() & (df["delete_flag"] != 1)]
            rk = day["f"].rank(ascending=False, method="first")
            picked = set(day.loc[rk <= k, "asset"])
        expect[d] = picked
    ref = np.array([a in expect[d] for a, d in zip(df["asset"], df["date"])])
    np.testing.assert_array_equal(out["LONG_SIG"].to_numpy(), ref)
    assert out.loc[out["LONG_SIG"], "signal_rank"].between(1, k).all()
    assert out.loc[~out["LONG_SIG"], "signal_rank"].isna().all()


def _loop_buffered(df, enter, stay, rank, freq, cap, first_trade=0):
    """逐日逐票的参考实现: 名单在每个调仓成交日 (first_trade 起每 freq 天) 的前一个交易日更新."""
    dates = np.sort(df["date"].unique())
    d = df.assign(enter=enter, stay=stay, rank=rank)
    held, out = set(), {}
    for i, dt in enumerate(dates):
        if i >= first_trade - 1 and (i - (first_trade - 1)) % freq == 0:
            day = d[d["date"] == dt].set_index("asset")
            keep = {a for a in held if a in day.index and bool(day.at[a, "stay"])}
            cand = day[day["enter"] & ~day.index.isin(keep)]
            if cap is None:
                held = keep | set(cand.index)
            else:
                order = cand.sort_values("rank", kind="stable").index[:max(cap - len(keep), 0)]
                held = keep | set(order)
        out[dt] = set(held)
    return np.array([a in out[dt] for a, dt in zip(df["asset"], df["date"])])


def test_buffered_holdings_matches_loop_reference():
    df = _panel(n_days=26, n_assets=60, seed=3).sort_values(["date", "asset"]).reset_index(drop=True)
    rk = df.groupby("date")["f"].rank(ascending=False, method="first")
    enter, stay = (rk <= 8), (rk <= 20)
    got = buffered_holdings(df, enter, stay, rank=rk, rebalance_freq=5, max_holdings=8)
    np.testing.assert_array_equal(got.to_numpy(), _loop_buffered(df, enter, stay, rk, 5, 8))
    assert got.groupby(df["date"]).sum().max() <= 8
    dates = np.sort(df["date"].unique())
    assert not got[df["date"] < dates[4]].any() and got[df["date"] == dates[4]].any()   # 首次更新在第 freq−1 天
    # 剔除式: 不设上限
    pct = df.groupby("date")["f"].rank(pct=True)
    e2, s2 = (pct > 0.5), (pct >= 0.3)
    got2 = buffered_holdings(df, e2, s2, rebalance_freq=3)
    np.testing.assert_array_equal(got2.to_numpy(), _loop_buffered(df, e2, s2, rk, 3, None))
    # first_trade_date: 名单在它的前一个交易日第一次更新, 之后每 freq 天
    got3 = buffered_holdings(df, enter, stay, rank=rk, rebalance_freq=5, max_holdings=8, first_trade_date=dates[7])
    np.testing.assert_array_equal(got3.to_numpy(), _loop_buffered(df, enter, stay, rk, 5, 8, first_trade=7))
    assert not got3[df["date"] < dates[6]].any() and got3[df["date"] == dates[6]].any()


def test_buffered_holdings_requires_rank_with_cap():
    df = _panel(n_days=5, n_assets=5)
    flag = pd.Series(True, index=df.index)
    try:
        buffered_holdings(df, flag, flag, max_holdings=3)
    except ValueError:
        return
    raise AssertionError("没给 rank 却设了 max_holdings, 应当报错")


# ----------------------------------------------------------------------------- 引擎里的缓冲带 (stay_col)
def _bt_panel(n_days=41, n_assets=50, seed=5):
    """无摩擦的回测面板: 每天都有 bar、收益随机、没有 delete_flag, 信号能不能成交只取决于引擎的调仓逻辑."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "asset": np.repeat([f"{i:06d}.SZ" for i in range(n_assets)], n_days),
        "date": np.tile(pd.bdate_range("2024-01-01", periods=n_days), n_assets),
    })
    df["f"] = rng.normal(size=len(df))
    df["adj_close"], df["amount"] = 1.0, 1.0
    r = rng.normal(0, 0.01, len(df))
    for c in ("ret", "entry_ret", "exit_ret", "overnight_ret", "intradaily_ret"):
        df[c] = r
    return df


def _trade_days(result, dates):
    pos = {d: i for i, d in enumerate(dates)}
    return sorted({pos[d] for d in result.trade_log["date"]})


def test_engine_stay_col_equals_prebaked_list_on_the_same_clock():
    """逐日进场 / 留仓信号交给引擎 == 先用 buffered_holdings 算好名单再交给引擎 (同一个起点和频率)."""
    from quantlib.backtest.portfolio import PortfolioBacktestEngine
    df = _bt_panel()
    dates = np.sort(df["date"].unique())
    k, buf, freq, start = 6, 15, 5, dates[8]
    # 起点前后因子不变: 两条路的初始建仓 (引擎第 1 天用起点当天的信号, 名单法用起点前一天的名单) 才是同一批票;
    # 缓冲带依赖路径, 初始持仓不同后面就没法比
    frozen = df[df["date"] == dates[7]].set_index("asset")["f"]
    early = df["date"] <= start
    df.loc[early, "f"] = df.loc[early, "asset"].map(frozen).to_numpy()
    sig = SignalGenerator.topk_signal(df, "f", k=k, ascending=False, delete_col=None, buffer=buf)
    kw = dict(start_date=start, max_holdings=k, rebalance_freq=freq, gap_filter=None, verbose=False)
    native = PortfolioBacktestEngine(sig, rank_col="signal_rank", stay_col="STAY_SIG",
                                     execution="open2close").run(**kw)
    listed = buffered_holdings(sig, sig["LONG_SIG"], sig["STAY_SIG"], rank=sig["signal_rank"],
                               rebalance_freq=freq, max_holdings=k, first_trade_date=start)
    prebaked = PortfolioBacktestEngine(sig.assign(LONG_SIG=listed.to_numpy()), rank_col="signal_rank",
                                       execution="open2close").run(**kw)
    pd.testing.assert_frame_equal(native.weight_matrix, prebaked.weight_matrix)
    np.testing.assert_allclose(native.portfolio_returns["ret"], prebaked.portfolio_returns["ret"])
    strict = PortfolioBacktestEngine(sig, rank_col="signal_rank", stay_col="STAY_SIG",
                                     execution="open2close").run(candidates="rebalance", **kw)
    pd.testing.assert_frame_equal(strict.weight_matrix, prebaked.weight_matrix)     # 持仓上限卡满时两种补仓方式没有区别
    # 名单更新后的下一个交易日就成交: 除第 1 天的初始建仓外, 成交日全部落在引擎的调仓日上
    run_dates = native.weight_matrix.index
    days = _trade_days(native, run_dates)
    assert days[0] == 1 and len(days) > 4 and all(d % freq == 0 for d in days[1:])
    assert days == _trade_days(prebaked, run_dates)
    assert native.holding_counts.iloc[1:].eq(k).all()


def test_engine_rebalance_candidates_equal_prebaked_list_without_cap():
    """不设持仓上限 (剔除式): candidates="rebalance" 时引擎只在调仓日换名单, 与名单法逐日相同;
    默认的 candidates="daily" 会在非调仓日用当天信号买新票, 换手更高."""
    from quantlib.backtest.portfolio import PortfolioBacktestEngine
    df = _bt_panel(seed=8)
    dates = np.sort(df["date"].unique())
    freq, start = 5, dates[8]
    frozen = df[df["date"] == dates[7]].set_index("asset")["f"]          # 理由同上: 让两条路的初始名单相同
    early = df["date"] <= start
    df.loc[early, "f"] = df.loc[early, "asset"].map(frozen).to_numpy()
    sig = SignalGenerator.top_bottom_signal(df, "f", long_quantile=0.5, stay_quantile=0.7, ascending=False,
                                            delete_col=None)
    kw = dict(start_date=start, max_holdings=10_000, rebalance_freq=freq, gap_filter=None, verbose=False)
    eng = PortfolioBacktestEngine(sig, stay_col="STAY_SIG", execution="open2close")
    native = eng.run(candidates="rebalance", **kw)
    listed = buffered_holdings(sig, sig["LONG_SIG"], sig["STAY_SIG"], rebalance_freq=freq, first_trade_date=start)
    prebaked = PortfolioBacktestEngine(sig.assign(LONG_SIG=listed.to_numpy()), execution="open2close").run(**kw)
    pd.testing.assert_frame_equal(native.weight_matrix, prebaked.weight_matrix)
    days = _trade_days(native, native.weight_matrix.index)
    assert days[0] == 1 and all(d % freq == 0 for d in days[1:])        # 只在调仓日成交
    daily = eng.run(candidates="daily", **kw)
    assert any(d % freq for d in _trade_days(daily, daily.weight_matrix.index)[1:])     # 默认: 非调仓日也在买
    assert daily.turnover.sum() > 1.2 * native.turnover.sum()
    assert native.config["candidates"] == "rebalance" and daily.config["candidates"] == "daily"
    try:
        eng.run(candidates="weekly", **kw)
    except ValueError:
        pass
    else:
        raise AssertionError("未知的 candidates 应当报错")


def test_engine_stay_col_long_sig_is_a_noop_and_buffer_cuts_turnover():
    from quantlib.backtest.portfolio import PortfolioBacktestEngine, factor_backtest
    df = _bt_panel(seed=6)
    sig = SignalGenerator.topk_signal(df, "f", k=6, ascending=False, delete_col=None)
    kw = dict(max_holdings=6, rebalance_freq=5, gap_filter=(-0.01, 0.01), verbose=False)      # gap 过滤也要一致
    base = PortfolioBacktestEngine(sig, rank_col="signal_rank", execution="open2close").run(**kw)
    same = PortfolioBacktestEngine(sig, rank_col="signal_rank", stay_col="LONG_SIG",
                                   execution="open2close").run(**kw)
    pd.testing.assert_frame_equal(base.weight_matrix, same.weight_matrix)

    fb = dict(k=6, ascending=False, rebalance_freq=5, delete_col=None, execution="open2close",
              verbose=False, auto_fetch=False, gap_filter=None)
    plain = factor_backtest(df, "f", **fb)
    tight = factor_backtest(df, "f", buffer=6, **fb)              # buffer = k 就是普通 Top-K
    wide = factor_backtest(df, "f", buffer=20, **fb)
    pd.testing.assert_frame_equal(plain.weight_matrix, tight.weight_matrix)
    assert wide.turnover.sum() < 0.85 * plain.turnover.sum()      # 因子逐日独立, 留仓概率 0.12 → 0.4
    assert wide.config["stay_col"] == "STAY_SIG" and plain.config["stay_col"] is None
    try:
        PortfolioBacktestEngine(sig, stay_col="NOPE", execution="open2close")
    except KeyError:
        pass
    else:
        raise AssertionError("stay_col 不在面板里应当报错")


def test_signal_buffer_columns():
    df = _panel(seed=7)
    out = SignalGenerator.topk_signal(df, "f", k=5, buffer=12, ascending=False)
    np.testing.assert_array_equal(out["STAY_SIG"].to_numpy(), (out["signal_rank"] <= 12).to_numpy())
    assert (out["STAY_SIG"] | ~out["LONG_SIG"]).all()             # 能买的一定能留
    assert "STAY_SIG" not in SignalGenerator.topk_signal(df, "f", k=5).columns
    tb = SignalGenerator.top_bottom_signal(df, "f", long_quantile=0.5, stay_quantile=0.7, ascending=False)
    np.testing.assert_array_equal(tb["STAY_SIG"].to_numpy(), (tb["signal_rank"] <= 0.7).to_numpy())
    for bad in (lambda: SignalGenerator.topk_signal(df, "f", k=5, buffer=3),
                lambda: SignalGenerator.top_bottom_signal(df, "f", long_quantile=0.5, stay_quantile=0.2)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("留仓门槛比进场门槛还严, 应当报错")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
