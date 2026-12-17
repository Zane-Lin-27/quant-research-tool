"""因子配方 / 物化缓存 / 血缘 的测试.

前半 (test_transform_* / test_recipe_* / test_compute_*) 用合成数据; 后半 (test_cache_*) 读真实落库数据,
在临时目录里验证: 命中、增量补算 = 全量重算、输入版本变了自动失效、另存面板的过期检查。没有数据时后半自动跳过。

跑法: python quantlib/factor/tests/test_recipes.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quantlib.factor import materialize as mz  # noqa: E402
from quantlib.factor.preprocess import neutralize_frame  # noqa: E402
from quantlib.factor.recipes import FactorRecipe, apply_transform, parse_transform  # noqa: E402


# ----------------------------------------------------------------------------- 合成数据
def test_transform_parse():
    assert parse_transform("raw") == [("raw", 0)]
    assert parse_transform("log|ma20") == [("log", 0), ("ma", 20)]
    for bad in ("ma", "tsz1", "log5", "zscore20", "ma20|"):
        try:
            parse_transform(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} 应该报错")


def test_transform_values():
    asset = pd.Series(["A"] * 6 + ["B"] * 6)
    x = pd.Series([1.0, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60])
    # tsz3: 窗口是前 3 行, 不含当前行, 不跨票
    z = apply_transform(x, asset, "tsz3")
    assert z.iloc[:3].isna().all() and z.iloc[6:9].isna().all()
    assert np.isclose(z.iloc[3], (4 - 2) / np.std([1, 2, 3], ddof=1))
    assert np.isclose(z.iloc[9], (40 - 20) / np.std([10, 20, 30], ddof=1))
    # 常数窗口 → NaN, 且与序列从哪开始无关 (pandas 滚动方差的残差不能漏出来)
    c = pd.Series([0.3, 7.1, 2.2] + [0.5] * 6 + [0.9])
    zc = apply_transform(c, pd.Series(["A"] * len(c)), "tsz3")
    assert zc.iloc[6:10].isna().all() and np.isfinite(zc.iloc[3:6]).all()
    assert apply_transform(c.iloc[3:], pd.Series(["A"] * 7), "tsz3").iloc[3:6].isna().all()
    # ma4: 含当前行, 至少 ceil(0.6 * 4) = 3 个值
    m = apply_transform(x, asset, "ma4")
    assert m.iloc[:2].isna().all() and np.isclose(m.iloc[2], 2.0) and np.isclose(m.iloc[3], 2.5)
    assert np.isclose(m.iloc[8], 20.0)                                  # B 的第 3 行, 没混进 A
    # log: 偏移后 <= 0 记 NaN; 串联
    lg = apply_transform(pd.Series([0.0, 1.0, -1.0]), pd.Series(["A"] * 3), "log", log_offset=1.0)
    assert np.isclose(lg.iloc[0], 0.0) and np.isclose(lg.iloc[1], np.log(2.0)) and np.isnan(lg.iloc[2])
    chained = apply_transform(x, asset, "log|ma4")
    assert np.isclose(chained.iloc[3], np.log([1, 2, 3, 4]).mean())
    # tsrank3: 含当前行的百分位
    r = apply_transform(pd.Series([3.0, 1, 2, 5]), pd.Series(["A"] * 4), "tsrank3")
    assert np.isclose(r.iloc[2], 2 / 3) and np.isclose(r.iloc[3], 1.0)


def test_recipe_key_and_meta():
    a = FactorRecipe("f", "x", transform="tsz20", sign=-1, status="production", note="a")
    b = FactorRecipe("f", "x", transform="tsz20", sign=+1, status="rejected", note="b", evidence="z", family="momentum")
    assert a.key() == b.key()                                           # 元信息不进键
    assert a.key() != FactorRecipe("f", "x", transform="tsz21").key()
    assert a.key() != FactorRecipe("f", "x", transform="tsz20", controls=("rank:RV",)).key()
    assert a.lookback() == 21 and FactorRecipe("g", "x", transform="log|ma20").lookback() == 20
    assert FactorRecipe("g", "x", controls=("rank:RV", "TURN")).inputs() == ["x", "RV", "TURN"]
    for kw in ({"status": "live"}, {"role": "x"}, {"sign": 2}, {"transform": "foo"}):
        try:
            FactorRecipe("f", "x", **kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} 应该报错")


def test_catalog_families():
    from quantlib.factor.catalog import COMBO13, FAMILIES, RECIPES, by_family, by_status, table
    assert all(r.family in FAMILIES for r in RECIPES)
    assert not by_status("production")                                   # 目前没有在用的组合
    assert set(COMBO13) <= {r.name for r in by_status("candidate")}
    assert sum(len(by_family(f)) for f in FAMILIES) == len(RECIPES)
    assert list(table()["family"].drop_duplicates()) == [f for f in FAMILIES if by_family(f)]


def _synthetic(n_assets=240, n_days=50, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    assets = [f"A{i:03d}" for i in range(n_assets)]
    frame = pd.DataFrame([(a, d) for a in assets for d in dates], columns=["asset", "date"])
    frame["lnmv"] = rng.normal(10, 1, len(frame)).astype("float32")
    frame["sw_l1"] = np.repeat([f"I{i % 6}" for i in range(n_assets)], n_days)
    frame["in_uni"] = rng.random(len(frame)) > 0.2
    raw = frame[["asset", "date"]].copy()
    raw["x"] = rng.normal(size=len(frame)) + 0.5 * frame["lnmv"].to_numpy()
    raw["c"] = rng.normal(size=len(frame))
    return frame, raw, dates


def test_compute_recipe_matches_manual():
    frame, raw, dates = _synthetic()
    start = dates[25].strftime("%Y%m%d")
    rec = FactorRecipe("x_tsz5", "x", transform="tsz5", controls=("rank:c",))
    out = mz.compute_recipe(frame, raw, rec, start)
    # 只有池内、起始日之后的行
    exp = frame[frame["in_uni"] & (frame["date"] >= dates[25])]
    assert len(out) == len(exp) and list(out.columns) == ["asset", "date", "x_tsz5"]
    # 手工重算: 变换在全部行上做 (池外的行也参与时序窗口), 再过滤, 再截面
    d = frame.merge(raw, on=["asset", "date"])
    d["f"] = apply_transform(d["x"], d["asset"], "tsz5").astype("float32")
    w = d[d["in_uni"] & (d["date"] >= dates[25])].reset_index(drop=True)
    w["rk"] = w.groupby("date")["c"].rank(pct=True)
    manual = neutralize_frame(w, "f", ["lnmv", "rk"], group_col="sw_l1", winsorize="mad", standardize="zscore")
    assert np.allclose(out["x_tsz5"].to_numpy("float64"), manual.to_numpy("float32").astype("float64"), equal_nan=True)
    # 中性化后与市值、行业无关, 每天标准差为 1
    chk = w.assign(z=out["x_tsz5"].to_numpy())
    assert abs(chk.groupby("date")[["z", "lnmv"]].corr().xs("z", level=1)["lnmv"].mean()) < 1e-6
    assert np.allclose(chk.groupby("date")["z"].std(ddof=0), 1.0, atol=1e-4)
    assert chk.groupby(["date", "sw_l1"])["z"].mean().abs().max() < 1e-5


def test_compute_recipe_interact():
    """interact: 源 (变换后) 池内分位 × 伙伴池内分位 ("-" 取负), 乘积再取分位, 再中性化; 空 interact 不改变已有配方的键。"""
    frame, raw, dates = _synthetic()
    start = dates[25].strftime("%Y%m%d")
    rec = FactorRecipe("x_ma5_x_lowc", "x", transform="ma5", interact=("-c",))
    out = mz.compute_recipe(frame, raw, rec, start)
    d = frame.merge(raw, on=["asset", "date"])
    d["f"] = apply_transform(d["x"], d["asset"], "ma5").astype("float32")
    w = d[d["in_uni"] & (d["date"] >= dates[25])].reset_index(drop=True)
    prod = w.groupby("date")["f"].rank(pct=True) * (-w["c"]).groupby(w["date"]).rank(pct=True)
    w["p"] = prod.groupby(w["date"]).rank(pct=True).astype("float32")                # 乘积再取分位
    manual = neutralize_frame(w, "p", ["lnmv"], group_col="sw_l1", winsorize="mad", standardize="zscore")
    assert np.allclose(out["x_ma5_x_lowc"].to_numpy("float64"), manual.to_numpy("float32").astype("float64"), equal_nan=True)
    assert rec.inputs() == ["x", "c"]
    plain = FactorRecipe("k", "x", transform="ma5")
    assert "interact" not in plain.processing() and plain.key() != rec.key()


def test_compute_recipe_blend():
    """blend: 源 (变换后) 与伙伴各自 池内分位 → 市值行业中性化 → z, 相加 (伙伴缺失记 0), 再走整套截面处理; 空 blend 不改键。"""
    frame, raw, dates = _synthetic()
    start = dates[25].strftime("%Y%m%d")
    raw = raw.copy()
    raw.loc[raw.index[::7], "c"] = np.nan                                            # 伙伴缺失 → 记 0
    rec = FactorRecipe("x_ma5_plus_lowc", "x", transform="ma5", blend=("-c",), winsorize="none")
    out = mz.compute_recipe(frame, raw, rec, start)
    d = frame.merge(raw, on=["asset", "date"])
    d["f"] = apply_transform(d["x"], d["asset"], "ma5").astype("float32")
    w = d[d["in_uni"] & (d["date"] >= dates[25])].reset_index(drop=True)

    def zz(v):
        w["_r"] = v.groupby(w["date"]).rank(pct=True)
        return neutralize_frame(w, "_r", ["lnmv"], group_col="sw_l1", standardize="zscore").to_numpy("float64")

    w["s"] = (zz(w["f"].astype("float64")) + np.nan_to_num(zz(-w["c"]), nan=0.0)).astype("float32")
    manual = neutralize_frame(w, "s", ["lnmv"], group_col="sw_l1", winsorize="none", standardize="zscore")
    assert np.allclose(out["x_ma5_plus_lowc"].to_numpy("float64"), manual.to_numpy("float32").astype("float64"),
                       equal_nan=True, atol=1e-5)
    assert out["x_ma5_plus_lowc"].notna().sum() == w["f"].notna().sum()                # 只有源缺失才缺
    assert rec.inputs() == ["x", "c"]
    plain = FactorRecipe("k", "x", transform="ma5", winsorize="none")
    assert "blend" not in plain.processing() and plain.key() != rec.key()
    try:
        FactorRecipe("bad", "x", interact=("c",), blend=("c",))
        raise AssertionError("interact + blend 应报错")
    except ValueError:
        pass


# ----------------------------------------------------------------------------- 真实数据 (临时缓存目录)
def _has_data():
    return bool(mz._manifest("ROC_20")) and bool(mz._manifest("intraday_close_quantile"))


RECS = [FactorRecipe("t_roc20_log", "ROC_20", transform="log"),
        FactorRecipe("t_cq_tsz20", "intraday_close_quantile", transform="tsz20")]


def _with_tmp_cache(fn):
    old = mz.FACTOR_CACHE_DIR
    with tempfile.TemporaryDirectory() as tmp:
        mz.FACTOR_CACHE_DIR = tmp
        try:
            return fn(tmp)
        finally:
            mz.FACTOR_CACHE_DIR = old


def test_cache_hit_and_incremental():
    if not _has_data():
        print("    (无落库数据, 跳过)")
        return

    def run(tmp):
        a = mz.build_panel(RECS, "HS_300", "20240101", "20240628", verbose=False)
        files = sorted(os.listdir(os.path.join(tmp, "HS_300")))
        assert len(files) == 6                                           # 底表 + 2 个配方, 各一份数据一份血缘
        mt = {f: os.path.getmtime(os.path.join(tmp, "HS_300", f)) for f in files}
        b = mz.build_panel(RECS, "HS_300", "20240101", "20240628", verbose=False)
        assert a.equals(b)
        assert mt == {f: os.path.getmtime(os.path.join(tmp, "HS_300", f)) for f in files}   # 命中: 文件没被重写
        sub = mz.build_panel(RECS[:1], "HS_300", "20240301", "20240531", verbose=False)     # 子区间 / 子集也命中
        ref = a[(a["date"] >= "2024-03-01") & (a["date"] <= "2024-05-31")].reset_index(drop=True)
        assert sub["t_roc20_log"].equals(ref["t_roc20_log"]) and sub[["asset", "date"]].equals(ref[["asset", "date"]])
        ext = mz.build_panel(RECS, "HS_300", "20240101", "20240930", verbose=False)         # 往后补算
        assert ext["date"].max() > a["date"].max()
        return ext

    ext = _with_tmp_cache(run)
    full = _with_tmp_cache(lambda tmp: mz.build_panel(RECS, "HS_300", "20240101", "20240930", verbose=False))
    assert ext[["asset", "date"]].equals(full[["asset", "date"]])
    for c in ("t_roc20_log", "t_cq_tsz20", "lnmv"):
        assert np.array_equal(ext[c].to_numpy(), full[c].to_numpy(), equal_nan=True), c    # 增量补算 = 全量重算
    assert (ext["sw_l1"] == full["sw_l1"]).all()


def test_cache_invalidated_by_input_version():
    if not _has_data():
        print("    (无落库数据, 跳过)")
        return

    def run(tmp):
        a = mz.build_panel(RECS, "HS_300", "20240101", "20240329", verbose=False)
        side = mz.save_panel(a, os.path.join(tmp, "saved", "panel.parquet"))
        assert os.path.exists(side) and mz.check_lineage(os.path.join(tmp, "saved", "panel.parquet"), verbose=False).empty
        real = mz.input_versions

        def bumped(names):                                               # 假装 ROC_20 被重新定义成了 9.9 版
            v = real(names)
            if "ROC_20" in v:
                v["ROC_20"] = {**v["ROC_20"], "version": "9.9"}
            return v
        mz.input_versions = bumped
        try:
            issues = mz.check_lineage(os.path.join(tmp, "saved", "panel.parquet"), verbose=False)
            assert len(issues) == 1 and issues.iloc[0]["因子"] == "t_roc20_log" and issues.iloc[0]["现在"] == "9.9"
            n0 = len(os.listdir(os.path.join(tmp, "HS_300")))
            mz.build_panel(RECS, "HS_300", "20240101", "20240329", verbose=False)
            assert len(os.listdir(os.path.join(tmp, "HS_300"))) == n0 + 2            # 只有 ROC_20 那个配方换了键重算
            metas = [json.load(open(os.path.join(tmp, "HS_300", f))) for f in os.listdir(os.path.join(tmp, "HS_300"))
                     if f.startswith("t_roc20_log") and f.endswith(".json")]
            assert sorted(m["inputs"]["ROC_20"]["version"] for m in metas)[-1] == "9.9"
        finally:
            mz.input_versions = real
        # 配方口径改了 (同名不同变换) 也是新键
        n1 = len(os.listdir(os.path.join(tmp, "HS_300")))
        mz.build_panel([FactorRecipe("t_roc20_log", "ROC_20", transform="log|ma5")], "HS_300", "20240101", "20240329", verbose=False)
        assert len(os.listdir(os.path.join(tmp, "HS_300"))) == n1 + 2

    _with_tmp_cache(run)


# ----------------------------------------------------------------------------- 中性化分组可配置
def test_compute_recipe_group_options():
    """group 可以是底表里任何一列分组; None = 不分组。默认 (sw_l1) 的结果不受影响."""
    frame, raw, dates = _synthetic()
    frame["g2"] = np.repeat([f"C{i % 11}" for i in range(frame["asset"].nunique())], len(dates))
    start = dates[25].strftime("%Y%m%d")
    d = frame.merge(raw, on=["asset", "date"])
    w = d[d["in_uni"] & (d["date"] >= dates[25])].reset_index(drop=True)
    w["f"] = w["x"].astype("float32")

    def manual(group_col, x_cols=("lnmv",)):
        return neutralize_frame(w, "f", list(x_cols), group_col=group_col, winsorize="mad",
                                standardize="zscore").to_numpy("float32")

    for group in ("sw_l1", "g2", None):
        out = mz.compute_recipe(frame, raw, FactorRecipe("f", "x", group=group), start)["f"].to_numpy()
        assert np.allclose(out, manual(group), equal_nan=True), group
    a = mz.compute_recipe(frame, raw, FactorRecipe("f", "x"), start)["f"]
    b = mz.compute_recipe(frame, raw, FactorRecipe("f", "x", group="g2"), start)["f"]
    assert not np.allclose(a, b, equal_nan=True)                         # 换了分组结果确实不同
    chk = w.assign(z=b.to_numpy())
    assert chk.groupby(["date", "g2"])["z"].mean().abs().max() < 1e-5    # 对所选分组中性
    assert chk.groupby(["date", "sw_l1"])["z"].mean().abs().max() > 1e-3  # 对没选的那个不保证
    raw_only = mz.compute_recipe(frame, raw, FactorRecipe("f", "x", group=None, neutralize_size=False), start)["f"]
    assert np.allclose(raw_only, manual(None, x_cols=()), equal_nan=True)
    try:
        mz.compute_recipe(frame, raw, FactorRecipe("f", "x", group="nope"), start)
    except KeyError as e:
        assert "nope" in str(e)
    else:
        raise AssertionError("底表里没有的分组列应当报错")


def test_group_registry_and_overrides():
    from quantlib.factor import recipes as G
    assert {"sw_l1", "sw_l2", "sw_l3"} <= set(G.group_names())
    days = pd.bdate_range("2024-01-02", periods=3)
    lab = pd.DataFrame({"asset": ["A", "B", "A", "B", "A"], "date": [*days[:2].repeat(2), days[2]],
                        "whatever": [1, 2, 1, 2, 3]})
    try:
        G.register_group("t_grp", lambda s, e=None: lab, version="v1")
        got = G.load_group("t_grp", "20240101")
        assert list(got.columns) == ["asset", "date", "t_grp"] and got["t_grp"].tolist() == ["1", "2", "1", "2", "3"]
        for bad in (lambda: G.register_group("t_grp", lambda s, e=None: lab),          # 重名
                    lambda: G.register_group("sw_l1", lambda s, e=None: lab, overwrite=True),   # 内置
                    lambda: G.register_group("lnmv", lambda s, e=None: lab)):           # 与固定列冲突
            try:
                bad()
            except ValueError:
                continue
            raise AssertionError("应当报错")
        G.register_group("t_grp", lambda s, e=None: pd.concat([lab, lab.iloc[:1]]), overwrite=True)
        try:
            G.load_group("t_grp", "20240101")
        except ValueError as e:
            assert "重复" in str(e)
        else:
            raise AssertionError("(asset, date) 重复应当报错")

        # 自定义分组的版本进缓存键与血缘; 内置分组不改变原有的键
        versions = {n: {"version": "1.0"} for n in ("x", *mz._BASE_INPUTS)}
        key = lambda r: mz._items([r], "ALL", versions)[1]
        base = key(FactorRecipe("f", "x"))
        assert "group" not in base.lineage and key(FactorRecipe("f", "x", group="sw_l2")).key != base.key
        G.register_group("t_grp", lambda s, e=None: lab, version="v1", overwrite=True)
        k1 = key(FactorRecipe("f", "x", group="t_grp"))
        G.register_group("t_grp", lambda s, e=None: lab, version="v2", overwrite=True)
        k2 = key(FactorRecipe("f", "x", group="t_grp"))
        assert k1.key != k2.key and k2.lineage["group"] == {"name": "t_grp", "version": "v2"}
    finally:
        G.unregister_group("t_grp")
    try:
        mz._items([FactorRecipe("f", "x", group="t_grp")], "ALL", versions)
    except KeyError as e:
        assert "register_group" in str(e)
    else:
        raise AssertionError("没登记的分组应当报错")

    # overrides: 名字不变、口径变; 只能改计算口径字段
    r0 = mz._resolve(["ROC_20_log"])[0]
    r1 = mz._resolve(["ROC_20_log"], {"group": "sw_l3", "standardize": "rank"})[0]
    assert r1.name == r0.name and (r1.group, r1.standardize) == ("sw_l3", "rank") and r1.key() != r0.key()
    assert mz._is_variant(r1) and not mz._is_variant(r0)
    try:
        mz._resolve(["ROC_20_log"], {"source": "RV"})
    except KeyError:
        pass
    else:
        raise AssertionError("overrides 不能改 source")


def test_build_panel_with_groups_real_data():
    if not _has_data():
        print("    (无落库数据, 跳过)")
        return
    from quantlib.data.store import load_adj_bar
    from quantlib.factor import recipes as G

    def run(tmp):
        kw = dict(universe="HS_300", start="20240101", end="20240329", verbose=False)
        base = mz.build_panel(RECS[:1], **kw)
        l3 = mz.build_panel(RECS[:1], overrides={"group": "sw_l3"}, extra=("lnmv", "sw_l1", "sw_l3"), **kw)
        assert base[["asset", "date"]].equals(l3[["asset", "date"]])
        assert l3["sw_l3"].notna().all() and l3["sw_l3"].nunique() > base["sw_l1"].nunique()
        x, y = base["t_roc20_log"], l3["t_roc20_log"]
        both = x.notna() & y.notna()
        assert 0.3 < np.corrcoef(x[both], y[both])[0, 1] < 0.999          # 同一个因子, 口径不同
        # 不分组 == 所有票归进同一个自定义分组 (只剩截距)
        none = mz.build_panel(RECS[:1], overrides={"group": None}, **kw)
        keys = load_adj_bar("20231001", "20240329", columns=["adj_close"])[["asset", "date"]]
        G.register_group("t_one", lambda s, e=None: keys.assign(t_one="all"), version="1")
        try:
            one = mz.build_panel(RECS[:1], overrides={"group": "t_one"}, extra=("lnmv", "t_one"), **kw)
            assert np.allclose(none["t_roc20_log"], one["t_roc20_log"], equal_nan=True, atol=1e-6)
            assert (one["t_one"] == "all").all()
            assert one.attrs["lineage"]["recipes"]["t_roc20_log"]["group"] == {"name": "t_one", "version": "1"}
            path = os.path.join(tmp, "saved", "one.parquet")
            mz.save_panel(one, path)
            assert mz.check_lineage(path, verbose=False).empty
            G.register_group("t_one", lambda s, e=None: keys.assign(t_one="all"), version="2", overwrite=True)
            issues = mz.check_lineage(path, verbose=False)
            assert len(issues) == 1 and "t_one" in issues.iloc[0]["问题"]     # 标签版本换了 → 面板过期
        finally:
            G.unregister_group("t_one")
        # 四种口径各存各的, 互不覆盖; 默认口径再取一次仍命中且数值不变
        again = mz.build_panel(RECS[:1], **kw)
        assert again["t_roc20_log"].equals(base["t_roc20_log"])
        files = [f for f in os.listdir(os.path.join(tmp, "HS_300")) if f.startswith("t_roc20_log") and f.endswith(".parquet")]
        assert len(files) == 4
        # 目录里同名配方的变体: 记为 variant, 仍算当前口径, prune_cache 不会清它
        mz.build_panel(["ROC_20_log"], overrides={"group": None}, **kw)
        st = mz.cache_status()
        row = st[st["name"] == "ROC_20_log"].iloc[0]
        assert bool(row["variant"]) and bool(row["current"])
        assert not st.loc[st["name"] == "t_roc20_log", "variant"].any()
        try:
            mz.build_panel(RECS[:1], extra=("lnmv", "nope"), **kw)
        except KeyError:
            pass
        else:
            raise AssertionError("extra 里没登记的分组应当报错")

    _with_tmp_cache(run)


def test_snapshot_labels_expand_without_lookahead():
    if not _has_data():
        print("    (无落库数据, 跳过)")
        return
    from quantlib.data.store import trading_calendar
    from quantlib.factor import recipes as G
    days = trading_calendar("20240101", "20240430")
    s1, s2 = days[10], days[40]                                          # 两期快照
    snap = pd.DataFrame({"asset": ["A", "B", "A", "C"], "rdate": [s1, s1, s2, s2], "clu": [1, 2, 3, 4]})
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "labels.parquet")
        snap.to_parquet(path)
        out = G.snapshot_labels(path, column="clu", date_col="rdate", max_age_days=None)("20240101", "20240430")
        a = out[out["asset"] == "A"].set_index("date")["clu"]
        assert a.index.min() == s1                                       # 第一期之前没有标签
        assert (a[a.index < s2] == 1).all() and (a[a.index >= s2] == 3).all()    # 新一期当天起生效, 之前不用
        assert out.loc[out["asset"] == "B", "date"].max() == days[39]    # 第二期里没有 B: 之后无标签
        assert out.loc[out["asset"] == "C", "date"].min() == s2
        short = G.snapshot_labels(path, column="clu", date_col="rdate", max_age_days=20)("20240101", "20240430")
        assert (short["date"] - short["date"].map(lambda d: s2 if d >= s2 else s1)).dt.days.max() <= 20


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
