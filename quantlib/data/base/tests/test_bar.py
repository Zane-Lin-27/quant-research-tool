"""quantlib.data.base.bar 的测试 (合成数据). 真实数据对账见 quantlib/labels/tests/parity_2024q1.py [d]~[f].

跑法: /opt/miniconda3/envs/quant/bin/python quantlib/base/tests/test_bar.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quantlib.data.base.bar import ADJ_INFO_FIELDS, ADJ_PRICE_FIELDS, apply_adj_factor, build_adj_bar  # noqa: E402


def make_raw(with_vwap=True):
    bar = pd.DataFrame({
        "asset": ["A", "B", "C"], "date": ["20240102"] * 3,
        "open": [10.0, 5.5, 3.3], "high": [10.5, 5.6, 3.4], "low": [9.8, 5.1, 3.2],
        "close": [10.2, 5.2, 3.35], "pre_close": [10.1, 5.4, 3.3],
        "vol": [100.0, 200.0, 300.0], "amount": [1e3, 2e3, 3e3],
    })
    if with_vwap:
        bar["vwap"] = [10.1, 5.3, 3.31]
    adj = pd.DataFrame({"asset": ["A", "B"], "date": ["20240102"] * 2,
                        "adj_factor": [1.7, 113.25]})            # C 缺复权因子
    return bar, adj


def test_build_adj_bar():
    bar, adj = make_raw()
    out = build_adj_bar(bar, adj)
    assert list(out.columns) == (["asset", "date"] + [f"adj_{c}" for c in ADJ_PRICE_FIELDS]
                                 + ["vol", "amount", "adj_factor"] + list(ADJ_INFO_FIELDS))
    assert out["date"].dtype.kind == "M"
    for c in ADJ_PRICE_FIELDS:
        exp = bar[c].values * np.array([1.7, 113.25, np.nan])
        assert np.array_equal(out[f"adj_{c}"].values, exp, equal_nan=True), c
    assert np.isnan(out.loc[2, "adj_factor"]) and out.loc[2, "vol"] == 300.0


def test_infos_left_join():
    bar, adj = make_raw()
    infos = pd.DataFrame({                         # A 重复两行取后者; C 缺指标; D 不在 bar 里
        "asset": ["A", "A", "B", "D"], "date": ["20240102"] * 4,
        "turnover_rate_f": [1.0, 1.5, 2.0, 9.0], "pe_ttm": [10.0, 11.0, np.nan, 9.0],
        "ps_ttm": [1.0, 1.1, 2.0, 9.0], "circ_mv": [1e5, 1.1e5, 2e5, 9e5],
    })
    out = build_adj_bar(bar, adj, infos=infos)
    assert list(out.columns[-len(ADJ_INFO_FIELDS):]) == list(ADJ_INFO_FIELDS)
    assert list(out["asset"]) == ["A", "B", "C"]
    assert out.loc[0, "turnover_rate_f"] == 1.5 and out.loc[0, "circ_mv"] == 1.1e5
    assert out.loc[1, "circ_mv"] == 2e5 and np.isnan(out.loc[1, "pe_ttm"])
    assert out.loc[2, list(ADJ_INFO_FIELDS)].isna().all()
    assert out["date"].dtype.kind == "M"

    no_info = build_adj_bar(bar, adj)              # 缺 ratio 分片: 指标列整列 NaN, 不丢行
    assert len(no_info) == 3 and no_info[list(ADJ_INFO_FIELDS)].isna().all().all()


def test_missing_field_semantics():
    bar, adj = make_raw(with_vwap=False)
    out = build_adj_bar(bar, adj)                 # adj_bar: 缺 vwap 整列 NaN
    assert out["adj_vwap"].isna().all()
    df = bar.merge(adj, on=["asset", "date"], how="left")
    try:
        apply_adj_factor(df)                      # prepare_dataset: 缺列报错
    except KeyError:
        pass
    else:
        raise AssertionError("缺价格列应报 KeyError")


def test_field_order_and_index():
    bar, adj = make_raw()
    df = bar.merge(adj, on=["asset", "date"], how="left")
    df.index = [7, 8, 9]
    order = ("open", "high", "low", "pre_close", "close", "vwap")   # prepare_dataset 的历史列序
    out = apply_adj_factor(df, order)
    assert list(out.columns) == [f"adj_{c}" for c in order]
    assert list(out.index) == [7, 8, 9]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
