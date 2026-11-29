"""分片存储: 读取 (字典编码路径) / 坏分片报错 / 覆盖统计 / 多因子对齐 / 日期键归一化.

全部在临时目录里造数据, 不碰 dataset/。
跑法: python -m pytest quantlib/data/store/tests/test_sharded.py -q
      (没装 pytest 也可以直接 python quantlib/data/store/tests/test_sharded.py)
"""
import datetime
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from quantlib.data.paths import day_bounds, day_key  # noqa: E402
from quantlib.data.store.readers import load_factor, load_factors  # noqa: E402
from quantlib.data.store.sharded import (  # noqa: E402
    FactorMeta, FactorStore, PanelStore, atomic_write_json, atomic_write_parquet,
)


def _factor_frame(name, days, assets, seed, drop=0.2):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"asset": np.tile(assets, len(days)), "date": np.repeat(days, len(assets))})
    df[name] = rng.normal(size=len(df)).astype("float32")
    return df[rng.random(len(df)) > drop].reset_index(drop=True)      # 各因子的样本集合不同


def _write_factors(root, specs):
    frames = {}
    for i, (name, days, assets) in enumerate(specs):
        df = _factor_frame(name, days, assets, seed=i)
        FactorStore(FactorMeta(name=name), root=root).upsert(df, value_col=name)
        frames[name] = df
    return frames


DAYS = pd.bdate_range("2024-01-02", periods=8)
ASSETS = np.array([f"{i:06d}.SZ" for i in (5, 1, 9, 3, 7, 2)])        # 故意不按字典序


def test_day_key_accepts_common_spellings():
    for v in ("20240102", "2024-01-02", 20240102, pd.Timestamp("2024-01-02"), datetime.date(2024, 1, 2),
              np.datetime64("2024-01-02"), "2024-01-02 00:00:00"):
        assert day_key(v) == "20240102", v
    assert day_bounds() == ("00000000", "99999999")
    assert day_bounds("2024-01-02", pd.Timestamp("2024-03-01")) == ("20240102", "20240301")


def test_read_roundtrip_sorted_and_filtered():
    with tempfile.TemporaryDirectory() as root:
        src = _write_factors(root, [("f1", DAYS, ASSETS)])["f1"]
        got = load_factor("f1", factor_root=root)
        ref = src.sort_values(["date", "asset"]).reset_index(drop=True)
        assert got["asset"].dtype == object and str(got["date"].dtype) == "datetime64[ns]"
        pd.testing.assert_frame_equal(got, ref[["asset", "date", "f1"]])
        # 区间 (Timestamp 也行) + assets 过滤
        sub = load_factor("f1", pd.Timestamp("2024-01-04"), "2024-01-08", assets=["000001.SZ", "000009.SZ"],
                          factor_root=root)
        m = ref["date"].between("2024-01-04", "2024-01-08") & ref["asset"].isin(["000001.SZ", "000009.SZ"])
        pd.testing.assert_frame_equal(sub, ref[m].reset_index(drop=True)[["asset", "date", "f1"]])
        assert load_factor("f1", "20990101", factor_root=root).empty


def test_corrupt_shard_raises_unless_skipped():
    with tempfile.TemporaryDirectory() as root:
        _write_factors(root, [("f1", DAYS, ASSETS)])
        store = FactorStore(FactorMeta(name="f1"), root=root)
        bad = store._shard_path(store.list_shard_keys()[3])
        with open(bad, "wb") as f:
            f.write(b"not a parquet file")
        try:
            store.read()
        except IOError as e:
            assert os.path.basename(bad) in str(e)
        else:
            raise AssertionError("坏分片应当报错")
        partial = store.read(skip_errors=True)
        assert partial["date"].nunique() == len(DAYS) - 1


def test_coverage_counts_rows_from_metadata():
    with tempfile.TemporaryDirectory() as root:
        src = _write_factors(root, [("f1", DAYS, ASSETS)])["f1"]
        cov = FactorStore(FactorMeta(name="f1"), root=root).coverage()
        assert cov == {"start_date": "20240102", "end_date": DAYS[-1].strftime("%Y%m%d"),
                       "rows": len(src), "shards": src["date"].nunique()}
        assert FactorStore(FactorMeta(name="nope"), root=root).coverage()["rows"] == 0


def test_load_factors_matches_chained_merge():
    with tempfile.TemporaryDirectory() as root:
        src = _write_factors(root, [
            ("f1", DAYS, ASSETS),
            ("f2", DAYS[2:], ASSETS[:4]),                              # 日期 / 票都只是子集
            ("f3", DAYS[:5], np.append(ASSETS[1:], "000011.SZ")),       # 多一只别处没有的票
        ])
        for how in ("outer", "inner", "left"):
            got = load_factors(["f1", "f2", "f3"], factor_root=root, how=how)
            ref = src["f1"]
            for n in ("f2", "f3"):
                ref = ref.merge(src[n], on=["asset", "date"], how=how)
            ref = ref.sort_values(["date", "asset"]).reset_index(drop=True)[["asset", "date", "f1", "f2", "f3"]]
            pd.testing.assert_frame_equal(got, ref)
        # 区间内某个因子没有数据: 整列 NaN, 其余照常
        early = load_factors(["f1", "f2"], end_date="20240103", factor_root=root)
        assert early["f2"].isna().all() and early["f2"].dtype == np.float32 and early["f1"].notna().all()
        assert load_factors(["f1", "f2"], "20990101", factor_root=root).empty
        assert load_factors([], factor_root=root).empty


def test_panel_store_keeps_dtypes_and_columns():
    with tempfile.TemporaryDirectory() as root:
        df = pd.DataFrame({"asset": np.tile(ASSETS, 2), "date": np.repeat(DAYS[:2], len(ASSETS)),
                           "px": np.arange(12, dtype="float32"), "amount": np.arange(12, dtype="float64") * 1e9})
        store = PanelStore(root, columns=["px", "amount"], dtypes={"amount": "float64"})
        assert store.upsert(df) == 12
        assert store.upsert(df) == 0                                  # 已有日期默认跳过
        got = store.read(columns=["amount"])
        assert list(got.columns) == ["asset", "date", "amount"] and got["amount"].dtype == np.float64
        ref = df.sort_values(["date", "asset"]).reset_index(drop=True)
        np.testing.assert_array_equal(got["amount"].to_numpy(), ref["amount"].to_numpy())
        assert store.drop_range("20240102", "20240102") == 1 and store.list_shard_keys() == ["20240103"]


def test_atomic_writes_leave_no_partial_file():
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "sub", "m.json")
        atomic_write_json({"名字": "因子", "v": 1}, path)
        atomic_write_json({"v": 2}, path)
        assert pd.read_json(path, typ="series")["v"] == 2

        class Boom(pd.DataFrame):
            def to_parquet(self, *a, **k):
                raise RuntimeError("disk full")
        target = os.path.join(root, "x.parquet.gzip")
        atomic_write_parquet(pd.DataFrame({"a": [1]}), target)
        try:
            atomic_write_parquet(Boom({"a": [2]}), target)
        except RuntimeError:
            pass
        assert pd.read_parquet(target)["a"].tolist() == [1]           # 旧文件原样
        assert sorted(os.listdir(root)) == ["sub", "x.parquet.gzip"]   # 没有残留的临时文件


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
