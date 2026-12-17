"""
因子配方的物化: 按股票池现算, 结果是可丢弃的缓存, 带血缘
========================================================

    >>> from quantlib.factor.catalog import COMBO13
    >>> from quantlib.factor.materialize import build_panel, save_panel, check_lineage
    >>> panel = build_panel(COMBO13, universe="CSI_1000", start="20150101")     # 长表 [asset, date, 13 列 z 值, lnmv, sw_l1]
    >>> save_panel(panel, "research/xxx/output/panel.parquet")                  # 另存时带一份血缘 (.lineage.json)
    >>> check_lineage("research/xxx/output/panel.parquet")                      # 之后随时查这份面板过期没有

库里 (dataset/feature) 仍然只有指标原值。这里产出的面板放在 dataset/cache/factor/<股票池>/, 一个配方一个文件,
删掉只会触发重算。缓存键 = 配方的计算口径 + 用到的每个指标的版本号 + 股票池口径 + 处理流程版本:
任何一项变了键就变, 旧文件不会再被读到 (cache_status() 能看到, prune_cache() 清掉)。日期范围不进键,
每个文件记着自己覆盖的 [start, end], 请求的结束日比它晚时只补算新增的日子。

股票池 (只含非北交所): ALL = delete_flag == 0 且流通市值有效; HS_300 / CSI_500 / CSI_1000 = ALL ∩ 当日指数成分。
处理顺序见 quantlib/factor/recipes.py。

中性化口径可以按配方定, 也可以整批临时换 (不用改目录; 名字不变, 缓存键随口径变, 互不串):
    >>> build_panel(COMBO13, overrides={"group": "sw_l3"})                       # 行业换成申万三级
    >>> build_panel(COMBO13, overrides={"group": None, "neutralize_size": False})  # 只去极值 + 标准化
    >>> build_panel(COMBO13, overrides={"group": "clu30"}, extra=("lnmv", "clu30"))   # 自定义分组, 见 quantlib.factor.recipes
默认仍是 对 ln(流通市值) + 申万一级 (sw_l1) 中性化。

版本号管不到的情况: 指标被原地重算 (--rebuild) 却没改 version, 或 delete_flag / 行业 / 指数成分被回补。
这时缓存键不变, 需要手动 build_panel(..., refresh=True) 或 prune_cache(everything=True)。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from quantlib.data.base import load_index_pool
from quantlib.data.paths import FACTOR_CACHE_DIR, locate_factor_root
from quantlib.data.store import load_adj_bar, load_factor, load_factors
from quantlib.data.store.sharded import MANIFEST_NAME, atomic_write_json, atomic_write_parquet
from quantlib.factor.preprocess import neutralize_frame
from quantlib.factor.recipes import DEFAULT_GROUP, UNKNOWN, FactorRecipe, apply_transform, get_group, load_group

__all__ = ["build_panel", "save_panel", "check_lineage", "cache_status", "prune_cache", "input_versions",
           "universe_frame", "compute_recipe", "UNIVERSES", "PIPELINE_VERSION"]

PIPELINE_VERSION = "1"        # 处理流程 (变换 / 掩码 / 截面步骤) 的语义改了就 +1, 全部缓存随之失效
UNIVERSE_VERSION = "1"        # 股票池口径改了就 +1
UNIVERSES: Dict[str, Optional[str]] = {"ALL": None, "HS_300": "HS_300", "CSI_500": "CSI_500", "CSI_1000": "CSI_1000"}
UNIVERSE_COLS = ["lnmv", DEFAULT_GROUP]        # 随股票池底表一起缓存的列; 其它分组的标签现取, 不缓存
_BASE_INPUTS = ("adj_bar", "delete_flag")
_KEYS = ["asset", "date"]


# =============================================================================
#  小工具
# =============================================================================
def _ymd(d) -> str:
    return pd.Timestamp(str(d)).strftime("%Y%m%d")


def _sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _manifest(name: str) -> dict:
    path = os.path.join(locate_factor_root(name), name, MANIFEST_NAME)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def input_versions(names: Sequence[str]) -> Dict[str, dict]:
    """各输入当前的 {version, last_updated, end_date} (取自落库 manifest); 没落库的记 None。"""
    out = {}
    for n in dict.fromkeys(names):
        m = _manifest(n)
        out[n] = {"version": m.get("version"), "last_updated": m.get("last_updated"),
                  "end_date": (m.get("coverage") or {}).get("end_date")} if m else {"version": None, "last_updated": None, "end_date": None}
    return out


def _rowhash(df: pd.DataFrame) -> str:
    return hashlib.sha1(pd.util.hash_pandas_object(df[_KEYS], index=False).to_numpy().tobytes()).hexdigest()


def _warm_start(start: str, lookback: int) -> str:
    """往前多读的起点: 时序窗口按该票自己的行数, 给停牌留足余量。"""
    if lookback <= 0:
        return start
    days = math.ceil(lookback * 3 * 365.0 / 242.0) + 60
    return (pd.Timestamp(start) - pd.Timedelta(days=days)).strftime("%Y%m%d")


# =============================================================================
#  股票池底表 + 单个配方的计算 (纯计算, 不碰缓存)
# =============================================================================
def _attach_group(df: pd.DataFrame, name: str, start: str, end: Optional[str]) -> pd.DataFrame:
    """左连接一列分组标签 (字符串); 没有标签的 (票, 日) 记 UNKNOWN, 留在样本里。"""
    out = df.merge(load_group(name, start, end), on=_KEYS, how="left")
    out[name] = out[name].astype(str).replace("nan", UNKNOWN)
    return out


def universe_frame(universe: str, start: str, end: Optional[str] = None,
                   groups: Sequence[str] = (DEFAULT_GROUP,)) -> pd.DataFrame:
    """[asset, date, lnmv, <groups...>, in_uni], 行 = 非北交所的全部行情行, 按 (asset, date) 排序。

    in_uni 标记当日是否在池内; 池外的行也留着, 时序变换要用。
    groups: 要带上的分组标签列 (见 quantlib.factor.recipes), 默认只有申万一级。
    """
    if universe not in UNIVERSES:
        raise KeyError(f"未知股票池 {universe!r}, 可选 {sorted(UNIVERSES)}")
    px = load_adj_bar(start, end, columns=["circ_mv"])
    px = px[~px["asset"].str.endswith(".BJ")]
    mv = px["circ_mv"].to_numpy("float64")
    df = px[_KEYS].copy()
    df["lnmv"] = np.log(np.where(mv > 0, mv, np.nan)).astype("float32")
    df = df.merge(load_factor("delete_flag", start, end), on=_KEYS, how="left")
    for g in dict.fromkeys(groups):
        df = _attach_group(df, g, start, end)
    df["in_uni"] = (df["delete_flag"] == 0) & np.isfinite(df["lnmv"])
    pool = UNIVERSES[universe]
    if pool is not None:
        mem = load_index_pool(start, end, pools=[pool])[_KEYS].assign(_m=True)
        df = df.merge(mem, on=_KEYS, how="left")
        df["in_uni"] &= df.pop("_m").notna()             # 左连接后: 是成分的行为 True, 其余 NaN
    return df.drop(columns="delete_flag").sort_values(_KEYS).reset_index(drop=True)


def compute_recipe(frame: pd.DataFrame, raw: pd.DataFrame, recipe: FactorRecipe, start: str) -> pd.DataFrame:
    """在 universe_frame 的底表上算一个配方, 返回池内且 date >= start 的 [asset, date, <recipe.name>]。

    frame: universe_frame 的输出 (含预热段, 须带 recipe.group 那一列); raw: 长表 [asset, date, <recipe.inputs()>]。
    """
    if recipe.group is not None and recipe.group not in frame.columns:
        raise KeyError(f"{recipe.name}: 底表里没有分组列 {recipe.group!r}, universe_frame(..., groups=[...]) 时带上它")
    d = frame.merge(raw, on=_KEYS, how="left")                     # 左连接保持 frame 的 (asset, date) 顺序
    x = apply_transform(d[recipe.source], d["asset"], recipe.transform, recipe.log_offset).astype("float32")
    keep = (d["in_uni"] & (d["date"] >= pd.Timestamp(start))).to_numpy()
    w = d.loc[keep, _KEYS + ["lnmv"] + ([recipe.group] if recipe.group else [])].reset_index(drop=True)
    w["_f"] = x.to_numpy()[keep]
    if recipe.interact:                                            # 源分位 × 伙伴分位 (都在池内逐日取)
        day = w["date"].to_numpy()
        f = w["_f"].groupby(day).rank(pct=True)
        for p in recipe.interact:
            v = pd.Series(d[p.lstrip("-")].to_numpy("float64")[keep] * (-1.0 if p.startswith("-") else 1.0))
            f = f * v.groupby(day).rank(pct=True)
        # 乘积再取一次分位 (拉成均匀分布) 再中性化: 两个分位相乘严重右偏, 直接对市值回归会改变最高档成员
        # (MF_LG_60_x_lowturn 全A D10 t 5.2 → 2.9, research/longside_pv/debug_recipe.py)
        w["_f"] = f.groupby(day).rank(pct=True).to_numpy("float32")
    if recipe.blend:                                               # 各成分 分位 → 市值行业中性化 → z, 再等权相加
        day = w["date"].to_numpy()
        base_x = ["lnmv"] if recipe.neutralize_size else []

        def _z(v: pd.Series) -> np.ndarray:
            w["_b"] = v.groupby(day).rank(pct=True).to_numpy("float64")
            return neutralize_frame(w, "_b", base_x, group_col=recipe.group, winsorize="none",
                                    standardize="zscore", min_count=recipe.min_count).to_numpy("float64")

        tot = _z(w["_f"].astype("float64"))
        for p in recipe.blend:
            v = pd.Series(d[p.lstrip("-")].to_numpy("float64")[keep] * (-1.0 if p.startswith("-") else 1.0))
            tot = tot + np.nan_to_num(_z(v), nan=0.0)
        w["_f"] = tot.astype("float32")
        w.drop(columns="_b", inplace=True)
    x_cols = ["lnmv"] if recipe.neutralize_size else []
    for c in recipe.controls:
        name = c.split(":", 1)[-1]
        v = pd.Series(d[name].to_numpy("float64")[keep])
        w[f"_c_{name}"] = v.groupby(w["date"].to_numpy()).rank(pct=True).to_numpy() if c.startswith("rank:") else v.to_numpy()
        x_cols.append(f"_c_{name}")
    out = neutralize_frame(w, "_f", x_cols, group_col=recipe.group, winsorize=recipe.winsorize, winsor_n=recipe.winsor_n,
                           standardize=recipe.standardize, min_count=recipe.min_count)
    res = w[_KEYS].copy()
    res[recipe.name] = out.to_numpy("float32")
    return res


# =============================================================================
#  缓存
# =============================================================================
class _Item:
    """一个缓存单元: 股票池底表 (lnmv / sw_l1) 或一个配方的一列。"""

    def __init__(self, name: str, universe: str, key_obj: dict, lineage: dict, cols: List[str], lookback: int,
                 compute: Callable[[pd.DataFrame, str], pd.DataFrame], inputs: Sequence[str] = ()):
        self.name, self.universe, self.cols, self.lookback, self.compute, self.inputs = name, universe, cols, lookback, compute, list(inputs)
        self.key = _sha(key_obj)
        self.lineage = {**lineage, "key": self.key}
        base = os.path.join(FACTOR_CACHE_DIR, universe, f"{name}__{self.key[:12]}")
        self.data_path, self.meta_path = base + ".parquet", base + ".json"
        self.meta: Optional[dict] = None
        if os.path.exists(self.data_path) and os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)
        self.todo: Optional[tuple] = None          # (算哪天起, 是否接在旧文件后面)

    def plan(self, start: str, end: str, refresh: bool) -> None:
        m = self.meta
        if refresh or m is None or m["start"] > start:
            self.todo = (start, False)
        elif m["end"] < end:
            self.todo = ((pd.Timestamp(m["end"]) + pd.Timedelta(days=1)).strftime("%Y%m%d"), True)

    def write(self, df: pd.DataFrame, start: str, end: str) -> None:
        """start / end 记的是 "这个区间已经算过" (请求的区间), 不是数据里实际出现的首末交易日。"""
        os.makedirs(os.path.dirname(self.data_path), exist_ok=True)
        df = df.sort_values(["date", "asset"]).reset_index(drop=True)
        atomic_write_parquet(df, self.data_path, index=False, compression="zstd")
        self.meta = {**self.lineage, "name": self.name, "universe": self.universe, "columns": self.cols,
                     "start": start, "end": end, "rows": int(len(df)), "rowhash": _rowhash(df),
                     "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        atomic_write_json(self.meta, self.meta_path)

    def read(self, columns: Optional[List[str]] = None) -> pd.DataFrame:
        return pd.read_parquet(self.data_path, columns=columns)


def _items(recipes: Sequence[FactorRecipe], universe: str, versions: Dict[str, dict]) -> List[_Item]:
    ver = lambda names: {n: versions[n]["version"] for n in names}
    common = {"universe": universe, "universe_version": UNIVERSE_VERSION, "pipeline_version": PIPELINE_VERSION,
              "base_inputs": ver(_BASE_INPUTS)}
    uni = _Item("_universe", universe, common, {**common, "inputs": {n: versions[n] for n in _BASE_INPUTS}}, UNIVERSE_COLS, 0,
                lambda frame, s: frame.loc[frame["in_uni"] & (frame["date"] >= pd.Timestamp(s)), _KEYS + UNIVERSE_COLS])
    out = [uni]
    for r in recipes:
        names = r.inputs()

        def _compute(frame, s, r=r, names=names):
            ws = _ymd(frame["date"].min())
            raw = load_factors(list(dict.fromkeys(names)), ws, _ymd(frame["date"].max()))
            return compute_recipe(frame, raw, r, s)
        key_obj = {**common, "recipe": r.processing(), "inputs": ver(names)}
        lineage = {**common, "recipe": r.to_dict(), "recipe_key": r.key(),
                   "inputs": {n: versions[n] for n in (*names, *_BASE_INPUTS)}}
        group = _group_version(r)
        if group:                # 只有登记的自定义分组才进键 (内置申万分组随 UNIVERSE_VERSION), 已有缓存的键不变
            key_obj["group"] = lineage["group"] = group
        if _is_variant(r):       # 与目录里同名配方口径不同 (build_panel 的 overrides): 记一笔, 缓存管理按它自己的口径判断
            lineage["variant"] = True
        out.append(_Item(r.name, universe, key_obj, lineage, [r.name], r.lookback(), _compute, names))
    return out


def _is_variant(recipe: FactorRecipe) -> bool:
    """名字在目录里, 但计算口径与目录里的那条不同 (整批 overrides 出来的变体)。"""
    from quantlib.factor.catalog import _BY_NAME
    base = _BY_NAME.get(recipe.name)
    return base is not None and base.key() != recipe.key()


def _group_version(recipe: FactorRecipe) -> Optional[dict]:
    """配方用的是登记的自定义分组时返回 {name, version}, 否则 None。"""
    if recipe.group is None:
        return None
    src = get_group(recipe.group)                     # 没登记的名字在这里报错
    return None if src.builtin else {"name": src.name, "version": src.version}


# 可以用 overrides 整批改的字段 = 配方的计算口径, 去掉身份 (name / source) 与元信息
_OVERRIDABLE = ("transform", "log_offset", "winsorize", "winsor_n", "neutralize_size", "group", "controls",
                "interact", "blend", "standardize", "min_count")


def _resolve(recipes, overrides: Optional[dict] = None) -> List[FactorRecipe]:
    from quantlib.factor.catalog import get
    out = [get(r) if isinstance(r, str) else r for r in recipes]
    if overrides:
        bad = sorted(set(overrides) - set(_OVERRIDABLE))
        if bad:
            raise KeyError(f"overrides 里有不能整批改的字段 {bad}, 可改: {list(_OVERRIDABLE)}")
        out = [dataclasses.replace(r, **overrides) for r in out]
    names = [r.name for r in out]
    if len(set(names)) != len(names):
        raise ValueError(f"配方重名: {sorted(n for n in set(names) if names.count(n) > 1)}")
    return out


def build_panel(
    recipes: Sequence[Union[str, FactorRecipe]],
    universe: str = "ALL",
    start: str = "20150101",
    end: Optional[str] = None,
    refresh: bool = False,
    extra: Sequence[str] = ("lnmv", DEFAULT_GROUP),
    verbose: bool = True,
    overrides: Optional[dict] = None,
) -> pd.DataFrame:
    """按配方出因子面板: 长表 [asset, date, <各配方名>, <extra>], 行 = 池内样本, 按 (asset, date) 排序。

    recipes: 目录里的名字 (quantlib.factor.catalog) 或 FactorRecipe 对象, 可混用。
    end: 默认取到所有输入都已落库的最后一天。
    refresh: True = 无视缓存全部重算 (指标被原地重算、版本号没变时用)。
    extra: 面板里附带的列: "lnmv" 与任意已登记的分组名 (quantlib.factor.recipes, 默认带申万一级)。
    overrides: 把每个配方的这些计算口径字段整批换掉再算, 如 {"group": "sw_l3"} / {"group": None} /
        {"standardize": "rank"}; 可改的字段见 _OVERRIDABLE。列名仍是配方名, 缓存按口径各存各的。
    返回的 df.attrs["lineage"] 是血缘 (配方口径 + 输入版本), save_panel 会把它写到面板旁边。
    """
    if universe not in UNIVERSES:
        raise KeyError(f"未知股票池 {universe!r}, 可选 {sorted(UNIVERSES)}")
    recipes = _resolve(recipes, overrides)
    for c in extra:
        if c != "lnmv":
            get_group(c)                              # extra 里的分组名写错了, 在动手算之前就报
    start = _ymd(start)
    all_inputs = [n for r in recipes for n in r.inputs()]
    versions = input_versions([*all_inputs, *_BASE_INPUTS])
    missing = [n for n in all_inputs if versions[n]["end_date"] is None]
    if missing:
        raise FileNotFoundError(f"这些指标没有落库 (找不到 manifest): {sorted(set(missing))}")
    last = min(v["end_date"] for v in versions.values() if v["end_date"])
    end = min(_ymd(end), last) if end else last
    if end < start:
        raise ValueError(f"start={start} 晚于可用的最后一天 {end}")

    items = _items(recipes, universe, versions)
    for it in items:
        it.plan(start, end, refresh)
    todo = [it for it in items if it.todo]
    if todo:
        first = min(_warm_start(it.todo[0], it.lookback) for it in todo)
        if verbose:
            names = ", ".join(it.name + ("+" if it.todo[1] else "") for it in todo)     # 带 + 的是在旧文件后面补算
            print(f"[factor cache] {universe}: {len(items) - len(todo)} 个命中, {len(todo)} 个要算 ({names}), "
                  f"底表 {first}~{end}", flush=True)
        need = {DEFAULT_GROUP} | {r.group for r in recipes if r.group and r.name in {it.name for it in todo}}
        frame = universe_frame(universe, first, end, groups=sorted(need))
        for it in todo:
            s, append = it.todo
            new = it.compute(frame, s)
            if append:
                old = it.read()
                new = pd.concat([old[old["date"] < pd.Timestamp(s)], new], ignore_index=True)
            it.write(new, it.meta["start"] if append else s, end)
        del frame
    elif verbose:
        print(f"[factor cache] {universe}: {len(items)} 个全部命中", flush=True)

    # ---- 拼面板: 底表为左表; 行完全一致时按位置拼, 否则按键左连接 ----
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    uni = items[0]
    base = uni.read()
    base = base[(base["date"] >= lo) & (base["date"] <= hi)].reset_index(drop=True)
    out = base[_KEYS].copy()
    for it in items[1:]:
        same = (it.meta["rowhash"] == uni.meta["rowhash"] and it.meta["start"] == uni.meta["start"] and it.meta["end"] == uni.meta["end"])
        if same:
            col = it.read(columns=["date", it.name])
            out[it.name] = col.loc[(col["date"] >= lo) & (col["date"] <= hi), it.name].to_numpy()
        else:
            out = out.merge(it.read(), on=_KEYS, how="left")
    for c in extra:
        if c in UNIVERSE_COLS:
            out[c] = base[c].to_numpy()
        else:                                         # 其它分组的标签不随底表缓存, 现取
            out = _attach_group(out, c, start, end)
    out = out.sort_values(_KEYS).reset_index(drop=True)
    out.attrs["lineage"] = {"universe": universe, "start": start, "end": end, "pipeline_version": PIPELINE_VERSION,
                            "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "recipes": {it.name: it.lineage for it in items[1:]}}
    return out


# =============================================================================
#  血缘: 面板另存 / 过期检查
# =============================================================================
def save_panel(df: pd.DataFrame, path: str, **parquet_kwargs) -> str:
    """把 build_panel 的结果另存为 parquet, 并在旁边写 <path>.lineage.json。返回血缘文件路径。"""
    if "lineage" not in df.attrs:
        raise ValueError("df.attrs 里没有 lineage (不是 build_panel 的直接输出? 先存血缘再做会丢 attrs 的操作)")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_parquet(path, **parquet_kwargs)
    side = path + ".lineage.json"
    atomic_write_json(df.attrs["lineage"], side)
    return side


def check_lineage(panel: Union[str, pd.DataFrame, dict], verbose: bool = True) -> pd.DataFrame:
    """面板过期没有: 对比它生成时记录的 输入版本 / 配方口径 / 流程版本 与现在的。

    panel: save_panel 存的 parquet 路径 (读旁边的 .lineage.json)、带 attrs 的 DataFrame、或血缘 dict。
    返回一行一个问题的表 [因子, 问题, 当时, 现在]; 空表 = 仍然是最新口径。
    只比版本号和口径, 不比数据是否追加到了更新的日期。
    """
    if isinstance(panel, str):
        side = panel if panel.endswith(".json") else panel + ".lineage.json"
        if not os.path.exists(side):
            raise FileNotFoundError(f"找不到血缘文件 {side} —— 这份面板不是用 save_panel 存的")
        with open(side, "r", encoding="utf-8") as f:
            lin = json.load(f)
    else:
        lin = panel.attrs["lineage"] if isinstance(panel, pd.DataFrame) else panel
    from quantlib.factor.catalog import _BY_NAME
    rows = []
    if lin.get("pipeline_version") != PIPELINE_VERSION:
        rows.append({"因子": "(全部)", "问题": "处理流程版本变了", "当时": lin.get("pipeline_version"), "现在": PIPELINE_VERSION})
    for name, rec in lin["recipes"].items():
        now = input_versions(list(rec["inputs"]))
        for n, old in rec["inputs"].items():
            if old.get("version") != now[n]["version"]:
                rows.append({"因子": name, "问题": f"输入 {n} 的版本变了", "当时": old.get("version"), "现在": now[n]["version"]})
        grp = rec.get("group")                   # 登记的自定义分组: 标签版本换了也算过期 (没登记就查不了, 跳过)
        if grp:
            try:
                now_ver = get_group(grp["name"]).version
            except KeyError:
                now_ver = None
            if now_ver is not None and now_ver != grp["version"]:
                rows.append({"因子": name, "问题": f"分组 {grp['name']} 的版本变了", "当时": grp["version"], "现在": now_ver})
        cur = _BY_NAME.get(name)                 # 不在目录里的是临时配方, 没有 "现在的口径" 可比, 只查输入版本
        if cur is not None and cur.key() != rec.get("recipe_key"):
            diff = {k: (rec["recipe"].get(k), v) for k, v in cur.processing().items() if rec["recipe"].get(k) != v}
            rows.append({"因子": name, "问题": "配方口径改了", "当时": {k: a for k, (a, _) in diff.items()}, "现在": {k: b for k, (_, b) in diff.items()}})
    res = pd.DataFrame(rows, columns=["因子", "问题", "当时", "现在"])
    if verbose:
        print(f"血缘检查 ({lin.get('universe')}, {lin.get('start')}~{lin.get('end')}, 生成于 {lin.get('built_at')}): "
              + ("最新" if res.empty else f"{len(res)} 处过期"))
        if len(res):
            print(res.to_string(index=False))
    return res


# =============================================================================
#  缓存管理
# =============================================================================
def cache_status() -> pd.DataFrame:
    """缓存目录里每个文件: 股票池 / 名字 / 覆盖区间 / 大小 / 是否还对应当前口径 (current)。

    variant=True 的是 build_panel(overrides=...) 出来的口径变体 (与目录里同名配方并存), 它们按自己
    记的口径判断过期与否, 不会因为和目录不一样就被 prune_cache 清掉。
    """
    from quantlib.factor.catalog import _BY_NAME
    rows = []
    if not os.path.isdir(FACTOR_CACHE_DIR):
        return pd.DataFrame(columns=["universe", "name", "start", "end", "rows", "MB", "current", "reason", "path",
                                     "variant"])
    for uni in sorted(os.listdir(FACTOR_CACHE_DIR)):
        d = os.path.join(FACTOR_CACHE_DIR, uni)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json"):
                continue
            with open(os.path.join(d, fn), "r", encoding="utf-8") as f:
                m = json.load(f)
            if not isinstance(m, dict) or "key" not in m or "name" not in m:
                continue                               # 不是缓存单元的元信息 (别的 JSON 混进了缓存目录)
            data = os.path.join(d, fn[:-5] + ".parquet")
            name, reason = m["name"], ""
            versions = input_versions(list(m["inputs"]))
            if name == "_universe":
                cur = _items([], uni, {**{n: {"version": None} for n in _BASE_INPUTS}, **versions})[0].key
            else:
                # 目录里有就按目录现在的口径比; 临时配方、以及 overrides 出来的变体按文件自己记的口径,
                # 只看输入版本 / 流程版本 / 分组版本
                own = FactorRecipe(**m["recipe"])
                r = own if m.get("variant") else (_BY_NAME.get(name) or own)
                need = {**versions, **input_versions([*r.inputs(), *_BASE_INPUTS])}
                try:
                    cur = _items([r], uni, need)[1].key
                except KeyError:                       # 用到的自定义分组在这个进程里没登记: 判断不了, 不当成过期
                    cur, reason = m["key"], f"分组 {r.group} 未登记, 未校验"
            if cur != m["key"] and not reason:
                changed = [n for n, old in m["inputs"].items() if old.get("version") != versions[n]["version"]]
                reason = f"输入版本变了: {changed}" if changed else "配方口径 / 流程版本变了"
            rows.append({"universe": uni, "name": name, "start": m["start"], "end": m["end"], "rows": m["rows"],
                         "MB": round(os.path.getsize(data) / 1e6, 1) if os.path.exists(data) else 0.0,
                         "current": cur == m["key"], "reason": reason, "path": data,
                         "variant": bool(m.get("variant", False))})
    return pd.DataFrame(rows)


def prune_cache(everything: bool = False, verbose: bool = True) -> int:
    """删掉不再对应当前口径的缓存文件 (everything=True 则全删)。返回删掉的文件数。"""
    st = cache_status()
    n = 0
    for _, r in st.iterrows():
        if everything or not r["current"]:
            for p in (r["path"], r["path"][:-8] + ".json"):
                if os.path.exists(p):
                    os.remove(p)
            n += 1
            if verbose:
                print(f"  删除 {r['universe']}/{r['name']}  ({r['reason'] or '全部清空'})")
    return n
