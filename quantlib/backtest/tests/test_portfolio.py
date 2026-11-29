"""回测引擎冒烟测试 —— 合成面板 + 逐股逐股数的独立参考实现.

跑法: python -m pytest quantlib/backtest/tests/test_portfolio.py -q
      (没装 pytest 也可以直接 python quantlib/backtest/tests/test_portfolio.py)

这里的参考实现 (_ref_topk / _ref_weight) 是故意用最笨的方式写的: 逐日记股数、
逐日按开盘价调仓、逐日结算收盘市值。向量化引擎跑出来的净值必须和它对上, 对不上
就是引擎的收益归属或成本核算出了问题。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quantlib.backtest.portfolio import (  # noqa: E402
    PortfolioBacktestEngine, add_execution_returns,
)
from quantlib.backtest.signal_generator import SignalGenerator  # noqa: E402


# ============================================================
#  合成面板
# ============================================================

def make_panel(n_assets=8, n_days=60, seed=0, start="2020-01-01",
               drop_rows=None, vol=0.02):
    """生成干净的 (asset, date) 面板.

    drop_rows: [(asset, date_idx), ...] —— 直接把这些行删掉, 模拟停牌
        (adj_bar 里停牌当天根本没有那一行)。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    assets = [f"A{i:03d}" for i in range(n_assets)]
    rows = []
    for a in assets:
        px = 10.0 * np.exp(np.cumsum(rng.normal(0, vol, n_days)))
        for i, d in enumerate(dates):
            c = px[i]
            o = c * (1 + rng.normal(0, vol / 2))
            rows.append(dict(asset=a, date=d, adj_open=o, adj_close=c,
                             adj_high=max(o, c) * 1.001, adj_low=min(o, c) * 0.999,
                             adj_vwap=(o + c) / 2, amount=1e8))
    df = pd.DataFrame(rows)
    if drop_rows:
        drop = {(a, dates[i]) for a, i in drop_rows}
        df = df[~df.set_index(["asset", "date"]).index.isin(drop)].reset_index(drop=True)
    return df, dates, assets


def _prep(df, execution="open2open"):
    return add_execution_returns(df, execution, auto_fetch=False)


# ============================================================
#  独立参考实现 (逐股数, 开盘成交)
# ============================================================

def _ref_run(px, target_w, cb=0.0, cs=0.0):
    """target_w: DataFrame(date × asset), T 日的目标权重在 T+1 开盘执行."""
    dates, assets = target_w.index, target_w.columns
    o, c = px["adj_open"], px["adj_close"]
    shares = pd.Series(0.0, index=assets)
    cash, nav = 1.0, [1.0]
    for i in range(1, len(dates)):
        d, prev = dates[i], dates[i - 1]
        v_open = cash + float((shares * o.loc[d]).sum())
        tgt = (target_w.loc[prev].clip(lower=0) * v_open) / o.loc[d]
        delta = tgt - shares
        cost = (float((delta.clip(lower=0) * o.loc[d]).sum()) * cb
                + float((-delta.clip(upper=0) * o.loc[d]).sum()) * cs)
        cash = v_open - float((tgt * o.loc[d]).sum()) - cost
        shares = tgt
        nav.append(cash + float((shares * c.loc[d]).sum()))
    return pd.Series(nav, index=dates)


def _pivot(df, cols):
    return {c: df.pivot(index="date", columns="asset", values=c) for c in cols}


# ============================================================
#  测试
# ============================================================

def test_single_asset_buy_and_hold():
    """单票永远持有: 组合净值必须精确等于 close(末日) / open(建仓日)."""
    df, _, _ = make_panel(n_assets=1, n_days=30, seed=1)
    panel = _prep(df)
    panel["LONG_SIG"] = True

    res = PortfolioBacktestEngine(panel, commission=[0, 0]).run(
        max_holdings=1, gap_filter=None, verbose=False)

    nav = float((1 + res.portfolio_returns["ret"]).prod())
    p = df.sort_values("date").reset_index(drop=True)
    theo = float(p["adj_close"].iloc[-1] / p["adj_open"].iloc[1])
    assert abs(nav - theo) < 1e-12, f"{nav} != {theo}"
    assert res.holding_counts.iloc[0] == 0, "信号 T+1 执行, 首日不该有持仓"


def test_signal_mode_matches_reference():
    """Top-K 等权信号模式对齐逐股数参考实现 (含成本)."""
    df, dates, _ = make_panel(n_assets=10, n_days=120, seed=7)
    panel = _prep(df)
    rng = np.random.default_rng(11)
    panel["fac"] = rng.normal(size=len(panel))
    sig = SignalGenerator.topk_signal(panel, "fac", k=3, ascending=True)

    px = _pivot(sig, ["adj_open", "adj_close"])
    long_sig = sig.pivot(index="date", columns="asset", values="LONG_SIG").astype(bool)
    tw = long_sig.div(long_sig.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    for cb, cs in [(0.0, 0.0), (0.0005, 0.0015)]:
        res = PortfolioBacktestEngine(
            sig, commission=[cb, cs], rank_col="signal_rank").run(
            max_holdings=3, gap_filter=None, verbose=False)
        nav_e = float((1 + res.portfolio_returns["ret"]).prod())
        nav_r = float(_ref_run(px, tw, cb, cs).iloc[-1])
        # 残差是"权重每日重置到目标但不为漂移付手续费"这个向量化简化, 不是记账错误
        assert abs(nav_e / nav_r - 1) < 0.01, (cb, cs, nav_e, nav_r)


def test_model_mode_matches_reference():
    """模型头寸模式: 权重逐日漂移时仍须对齐参考实现.

    旧版把整段新权重按 close→close 记账, 加仓的那部分白赚一段隔夜跳空,
    12 个种子上相对参考实现的绝对误差均值 14%、最大 37%。
    """
    errs = []
    for seed in range(6):
        df, dates, assets = make_panel(n_assets=6, n_days=150, seed=seed)
        panel = _prep(df)
        rng = np.random.default_rng(100 + seed)
        raw = rng.random((len(dates), len(assets))) ** 2
        raw /= raw.sum(axis=1, keepdims=True)
        tw = pd.DataFrame(raw, index=dates, columns=sorted(assets))
        panel = panel.merge(
            tw.stack().rename("target_weight").reset_index()
              .rename(columns={"level_0": "date", "level_1": "asset"}),
            on=["asset", "date"], how="left")

        res = PortfolioBacktestEngine(panel, commission=[0, 0],
                                      weight_col="target_weight").run(
            gap_filter=None, max_gross_exposure=1.0, verbose=False)
        nav_e = float((1 + res.portfolio_returns["ret"]).prod())
        nav_r = float(_ref_run(_pivot(panel, ["adj_open", "adj_close"]), tw).iloc[-1])
        errs.append(nav_e / nav_r - 1)

    errs = np.array(errs)
    assert np.abs(errs).max() < 0.02, f"逐日漂移权重记账偏差过大: {errs}"


def test_halt_freezes_position_without_any_flag_column():
    """停牌 (bar 缺失) 必须冻结持仓, 且不需要任何 halt 列.

    旧版没有 halt 列时会"按停牌前的旧价把它卖掉", 复牌后再买回来 ——
    这里 A000 停牌 5 天, 期间换手必须恒为 0。
    """
    halt_idx = list(range(10, 15))
    df, dates, _ = make_panel(n_assets=4, n_days=25, seed=3,
                              drop_rows=[("A000", i) for i in halt_idx])
    panel = _prep(df)
    panel["LONG_SIG"] = True

    res = PortfolioBacktestEngine(panel, commission=[0, 0]).run(
        max_holdings=4, gap_filter=None, verbose=False)

    held = res.holding_matrix["A000"].values
    assert held[9:16].all(), "停牌期间持仓被卖掉了"
    # 停牌段 + 复牌首日都不该有任何成交
    assert np.allclose(res.turnover.values[10:17], 0.0), \
        f"停牌/复牌期间出现虚假换手: {res.turnover.values[10:17]}"


def test_delisted_position_is_liquidated():
    """退市 (末个 bar 之后) 必须强制清仓, 不能永远冻结在组合里."""
    df, dates, _ = make_panel(n_assets=4, n_days=30, seed=31)
    df = df[~((df.asset == "A000") & (df.date > dates[15]))].reset_index(drop=True)
    panel = _prep(df)
    panel["LONG_SIG"] = True

    res = PortfolioBacktestEngine(panel, commission=[0, 0]).run(
        max_holdings=4, rebalance_freq=5, gap_filter=None, verbose=False)
    assert res.holding_matrix["A000"].iloc[-1] == 0, "退市票没被清掉"

    panel["tw"] = 0.25
    res2 = PortfolioBacktestEngine(panel, commission=[0, 0], weight_col="tw").run(
        gap_filter=None, max_gross_exposure=1.0, verbose=False)
    assert res2.weight_matrix["A000"].iloc[-1] == 0, "模型模式下退市票没被清掉"


def test_no_lookahead():
    """截断未来数据后重跑, 前段收益必须逐日完全相同."""
    df, dates, _ = make_panel(n_assets=8, n_days=80, seed=33)
    panel = _prep(df)
    rng = np.random.default_rng(7)
    panel["fac"] = rng.normal(size=len(panel))
    sig = SignalGenerator.topk_signal(panel, "fac", k=3, ascending=True)

    kw = dict(max_holdings=3, gap_filter=None, verbose=False)
    full = PortfolioBacktestEngine(sig, commission=[5e-4, 5e-4],
                                   rank_col="signal_rank").run(**kw)
    cut = PortfolioBacktestEngine(sig[sig.date <= dates[49]], commission=[5e-4, 5e-4],
                                  rank_col="signal_rank").run(**kw)
    a = full.portfolio_returns["ret"].iloc[:50].values
    b = cut.portfolio_returns["ret"].values
    assert np.abs(a - b).max() < 1e-15, f"存在前视: 最大偏差 {np.abs(a - b).max()}"


def test_benchmark_excludes_unlisted_assets():
    """面板内等权基准不能把"还没上市"的票当成收益为 0 的成分股."""
    df, dates, _ = make_panel(n_assets=4, n_days=40, seed=5)
    df = df[~((df.asset == "A003") & (df.date < dates[20]))].reset_index(drop=True)
    panel = _prep(df)
    panel["LONG_SIG"] = True

    res = PortfolioBacktestEngine(panel, commission=[0, 0]).run(
        max_holdings=4, gap_filter=None, verbose=False)
    truth = panel.pivot(index="date", columns="asset", values="ret").mean(axis=1)
    dev = (res.benchmark_returns["ret"] - truth.fillna(0.0)).abs().iloc[:20].max()
    assert dev < 1e-12, f"上市前的空格子污染了基准, 最大偏差 {dev}"


def test_duplicate_rows_raise():
    """重复的 (asset, date) 会被 pivot 静默吞掉, 必须报错而不是给个错答案."""
    df, _, _ = make_panel(n_assets=3, n_days=20, seed=6)
    panel = _prep(df)
    panel["LONG_SIG"] = True
    dup = pd.concat([panel, panel.iloc[[5]]], ignore_index=True)
    try:
        PortfolioBacktestEngine(dup, commission=[0, 0])
    except ValueError as e:
        assert "重复" in str(e)
    else:
        raise AssertionError("重复行没有报错")


def test_topk_signal_fills_k_slots():
    """delete_flag 的票不该占掉 Top-K 的名额."""
    df, _, _ = make_panel(n_assets=20, n_days=40, seed=10)
    panel = _prep(df)
    rng = np.random.default_rng(3)
    panel["fac"] = rng.normal(size=len(panel))
    panel["delete_flag"] = (rng.random(len(panel)) < 0.3).astype(int)

    sig = SignalGenerator.topk_signal(panel, "fac", k=5, ascending=True)
    n = sig.groupby("date")["LONG_SIG"].sum()
    assert n.mean() > 4.9, f"每日信号数 {n.mean():.2f}, 期望 5"


def _veto_panel():
    """6 只票, LONG_SIG 恒为前 3 + 备选 A003 (rank 4), max_holdings=2, 便于看补位."""
    df, dates, _ = make_panel(n_assets=6, n_days=30, seed=41)
    panel = _prep(df)
    rank = {"A000": 1, "A001": 2, "A002": 3, "A003": 4, "A004": 5, "A005": 6}
    panel["signal_rank"] = panel["asset"].map(rank).astype(float)
    panel["LONG_SIG"] = panel["signal_rank"] <= 4
    panel["veto"] = False
    return panel, dates


def _veto_run(panel, **kw):
    eng = PortfolioBacktestEngine(panel, commission=[0, 0], rank_col="signal_rank", veto_col="veto")
    return eng.run(max_holdings=2, rebalance_freq=5, gap_filter=None, verbose=False, **kw)


def test_veto_all_false_equals_no_veto():
    panel, _ = _veto_panel()
    a = _veto_run(panel).portfolio_returns["ret"]
    b = PortfolioBacktestEngine(panel, commission=[0, 0], rank_col="signal_rank").run(
        max_holdings=2, rebalance_freq=5, gap_filter=None, verbose=False).portfolio_returns["ret"]
    assert np.abs(a - b).max() < 1e-15


def test_veto_blocks_buy_and_next_rank_fills():
    """首日就否决 A000: 不买 A000, 由排名第 3 的 A002 补位."""
    panel, dates = _veto_panel()
    panel.loc[panel["asset"] == "A000", "veto"] = True
    h = _veto_run(panel).holding_matrix
    assert h["A000"].sum() == 0, "被否决的票被买进来了"
    assert h.loc[dates[1], ["A001", "A002"]].tolist() == [1, 1], "补位没按 rank 走"


def test_veto_never_sells_a_held_position():
    """已持有的 A000 在调仓日前被否决: 照常持有, 换手为 0."""
    panel, dates = _veto_panel()
    panel.loc[(panel["asset"] == "A000") & (panel["date"] >= dates[8]), "veto"] = True
    res = _veto_run(panel)
    assert res.holding_matrix["A000"].iloc[1:].eq(1).all(), "否决把持仓卖掉了"
    assert np.allclose(res.turnover.values[2:], 0.0), "否决凭空造出了换手"


def test_veto_is_lagged_one_day():
    """T 日的否决只挡 T+1 的买入: 只在首个执行日 dates[1] 打标, 不应影响任何成交."""
    panel, dates = _veto_panel()
    panel.loc[(panel["asset"] == "A000") & (panel["date"] == dates[1]), "veto"] = True
    h = _veto_run(panel).holding_matrix
    assert h.loc[dates[1], "A000"] == 1, "否决被提前用到了信号当天 (前视)"


def test_all_weighting_schemes_run():
    """非等权方案不能因为一个裸 import 就炸掉."""
    df, _, _ = make_panel(n_assets=6, n_days=40, seed=2)
    panel = _prep(df)
    rng = np.random.default_rng(0)
    panel["fac"] = rng.normal(size=len(panel))
    sig = SignalGenerator.topk_signal(panel, "fac", k=3, ascending=True)

    for w in ["equal", "inverse_volatility", "risk_parity", "minimum_variance",
              "momentum", "max_diversification"]:
        res = PortfolioBacktestEngine(sig, commission=[0, 0],
                                      rank_col="signal_rank").run(
            max_holdings=3, weighting=w, gap_filter=None, verbose=False)
        wm = res.weight_matrix
        rows = wm.sum(axis=1)
        assert np.allclose(rows[rows > 0], 1.0), f"{w} 权重没归一化"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:
            bad += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - bad}/{len(fns)} passed")
    sys.exit(1 if bad else 0)
