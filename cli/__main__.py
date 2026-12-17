"""
命令行入口: python -m cli <command>

三条命令, 一个心智模型 —— **默认增量, --rebuild 重算**:

    list    看每个因子落库覆盖到哪天
    update  更新原始数据 / 指数日线 / 股指期货期权 / 筹码分布 / 计算因子 (按需组合)
    drop    删掉某个因子的全部落库数据

update 的日期语义 (只有 --start-date / --end-date 两个日期参数, 两段流水线共用):
    --end-date    原始数据抓到这天为止; 因子只算到这天
    --start-date  因子从这天开始算 (日频的 lookback 回推仍在完整日历上做,
                  不受它影响); 已下载的原始分片不会因为它被重抓
    --rebuild     先删再算. 配合上面两个参数只重算那一段, 不给区间则整个因子
                  目录清空重来。换了因子公式, 走这条。

因子的截面处理 (去极值/中性化/标准化) 不落库, 在策略构建期按池子现做,
见 quantlib.factor.materialize.build_panel (因子口径声明在 quantlib/factor/catalog.py)。
    --workers     日内 (1min) 因子 / 筹码分布逐日直方图的并行线程数, **默认就并行 4 线程**,
                  平时不用写; 内存紧张调小, 传 1 退回串行。日频因子不受影响。

筹码分布 (--cyq, 含在 --all 里): dataset/base/cyq, 350 日窗口, 见 quantlib.data.base.cyq;
    随后派生汇总面板 dataset/base/cyq_perf (获利比例/成本分位/集中度/筹码峰压力支撑位, 见 quantlib.data.base.cyq_perf)。
    增量按日补, 每天约 15 秒 (重读窗口内 350 天 1min); 全量约 7 分钟、~13GB。
处置调整筹码 (--cyq-disp, 含在 --all 里): dataset/base/cyq_disp, 卖出按浮盈加权, 见 quantlib.data.base.cyq_disp;
    带递推状态 _state.npz, 增量每天几秒; 补了 1min / ratio 历史缺口后它会自动从 2012 重算 (几分钟)。
"""
from __future__ import annotations

import argparse
from typing import List, Optional

import cli  # noqa: F401  (注册因子)
from quantlib.data.base.bar import AdjBarUpdater
from quantlib.data.base.cyq import CyqUpdater
from quantlib.data.base.cyq_disp import CyqDispUpdater
from quantlib.data.base.cyq_perf import CyqPerfUpdater
from quantlib.data.base.intraday_px import IntradayPxUpdater
from quantlib.data.feature.updater import DEFAULT_DAY_WORKERS, FactorUpdater
from quantlib.data.paths import INDEX_CODES, factor_layer
from quantlib.data.raw.fetch import RawDatasetUpdater, update_derivatives, update_index
from quantlib.data.store import FactorStore
from quantlib.data.feature.registry import (
    SOURCE_1MIN,
    SOURCE_CYQ,
    SOURCE_CYQ_DISP,
    SOURCE_DAILY,
    FactorRegistry,
)


def _cmd_list(args) -> None:
    """列出因子的落库情况。"""
    names = FactorRegistry.all_names()
    if args.source:
        names = [n for n in names if FactorRegistry.get_meta(n).source == args.source]
    if not names:
        print("(无已注册因子)")
        return
    print(f"已注册因子 ({len(names)}):")
    for n in names:
        meta = FactorRegistry.get_meta(n)
        raw = FactorStore(meta).coverage()
        raw_s = f"{raw['start_date']}~{raw['end_date']}({raw['rows']:,}行)" if raw["rows"] else "未入库"
        print(f"  - {n:<24} [{factor_layer(meta.tags):<7}] src={meta.source:<14} lookback={meta.lookback:<4} "
              f"| {raw_s} | {meta.description}")


def _cmd_update(args) -> None:
    """raw 数据 / 因子计算, 按需组合。

    日常一条命令跑完全流程: `python -m cli update --all`
    """
    do_raw = args.raw or args.all
    do_factors = bool(args.factors) or args.all
    do_index = args.index is not None and not do_raw     # --raw 里已含指数日线
    do_deriv = args.deriv and not do_raw                 # --raw 里已含股指期货 / ETF 期权
    do_cyq = args.cyq or args.all
    do_cyq_disp = args.cyq_disp or args.all
    if not (do_raw or do_factors or do_index or do_deriv or do_cyq or do_cyq_disp):
        raise SystemExit("请指定 --raw / --index / --deriv / --cyq / --cyq-disp / --factors a,b,c / --all")

    names: Optional[List[str]] = (
        [s.strip() for s in args.factors.split(",") if s.strip()] if args.factors else None
    )

    # 1) 原始数据: 行情/资金流/指数成分 + 复权面板 (adj_bar = bar × adj_factor, adj_factor 由它当场从 tushare 抓,
    #    必须紧跟在 raw 之后, 所以合并成一步而不是两个开关)
    if do_raw:
        RawDatasetUpdater(end_date=args.end_date).update()          # dataset/raw
        AdjBarUpdater().update(start_date=args.start_date,          # dataset/base/adj_bar
                               end_date=args.end_date, rebuild=args.rebuild)
        IntradayPxUpdater(workers=args.workers).update(             # dataset/base/intraday_px (由 1min 派生)
            start_date=args.start_date, end_date=args.end_date, rebuild=args.rebuild)

    if do_index:
        index_names = [s.strip() for s in args.index.split(",") if s.strip()] or None
        unknown = set(index_names or ()) - set(INDEX_CODES)
        if unknown:
            raise SystemExit(f"未知指数 {sorted(unknown)}, 可选: {list(INDEX_CODES)}")
        update_index(index_names, end_date=args.end_date)               # dataset/raw/index

    if do_deriv:
        update_derivatives(end_date=args.end_date)                      # dataset/raw/{futures,options,etf}

    # 筹码分布 (base 层, 依赖 raw 的 1min / bar / ratio, 所以排在 raw 之后) + 由它派生的汇总面板
    if do_cyq:
        CyqUpdater(workers=args.workers).update(start_date=args.start_date,   # dataset/base/cyq
                                                end_date=args.end_date, rebuild=args.rebuild)
        CyqPerfUpdater(workers=args.workers).update(start_date=args.start_date,   # dataset/base/cyq_perf
                                                    end_date=args.end_date, rebuild=args.rebuild)
    if do_cyq_disp:
        CyqDispUpdater(workers=args.workers).update(start_date=args.start_date,   # dataset/base/cyq_disp
                                                    end_date=args.end_date, rebuild=args.rebuild)

    # 2) 因子计算 (原始数据 -> dataset/{feature,label}/<factor>/data 或 dataset/base/<factor>, 按 tags 定层)
    if do_factors:
        FactorUpdater(day_workers=args.workers).run(
            names=names, rebuild=args.rebuild,
            start_date=args.start_date, end_date=args.end_date)


def _cmd_drop(args) -> None:
    if FactorUpdater().drop(args.name):
        print(f"✅ 已删除因子目录: {args.name}")
    else:
        print(f"⚠️  dataset/{{feature,label,base}} 下都没有 {args.name}, 无需删除")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cli", description="因子数据库维护 CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("list", help="列出已注册因子及落库覆盖情况")
    sp.add_argument("--source", type=str, default=None,
                    choices=[SOURCE_DAILY, SOURCE_1MIN, SOURCE_CYQ, SOURCE_CYQ_DISP],
                    help="只列出某个数据源的因子")
    sp.set_defaults(func=_cmd_list)

    sp = sub.add_parser("update", help="更新原始数据 / 计算因子")
    sp.add_argument("--raw", action="store_true",
                    help="更新原始数据 (行情/资金流/1min 分钟线/指数日线/股指期货/ETF 期权/指数成分/申万行业) + 复权面板 adj_bar "
                         "+ 上午执行时点价 intraday_px")
    sp.add_argument("--index", type=str, nargs="?", const="", default=None,
                    help=f"只补指数日线 (dataset/raw/index); 不带值 = 全部, 或逗号分隔: {','.join(INDEX_CODES)}")
    sp.add_argument("--deriv", action="store_true",
                    help="只补中金所股指期货 IF/IH/IC/IM (日线/持仓排名/连续合约映射) + 沪深 ETF 期权日线 + 期权标的 ETF 日线 (dataset/raw/{futures,options,etf})")
    sp.add_argument("--factors", type=str, default=None,
                    help="计算并入库的因子, 逗号分隔")
    sp.add_argument("--cyq", action="store_true",
                    help="计算筹码分布 dataset/base/cyq (1min 成交量分布 + 换手衰减 A=0.97, 350 日窗口) "
                         "及汇总 dataset/base/cyq_perf")
    sp.add_argument("--cyq-disp", action="store_true",
                    help="计算处置调整筹码 dataset/base/cyq_disp (卖出按浮盈加权, 2012 起连续递推)")
    sp.add_argument("--all", action="store_true", help="= --raw + --cyq + --cyq-disp + 全部因子")
    sp.add_argument("--start-date", type=str, default=None,
                    help="计算起点 yyyymmdd (对因子生效; 日频 lookback 回推不受影响)")
    sp.add_argument("--end-date", type=str, default=None,
                    help="截止日 yyyymmdd (原始数据抓到这天, 因子也算到这天)")
    sp.add_argument("--rebuild", action="store_true",
                    help="先删再算; 配合 --start-date/--end-date 只重算那一段")
    sp.add_argument("--workers", type=int, default=DEFAULT_DAY_WORKERS,
                    help=f"日内因子 / 筹码分布的并行线程数, 不传即为 {DEFAULT_DAY_WORKERS} 线程并行; "
                         "每个线程持有一天的 bar (1min 约 300MB), 内存紧张就调小, "
                         "传 1 退回串行. 日频因子是整段向量化计算, 不受此参数影响")
    sp.set_defaults(func=_cmd_update)

    sp = sub.add_parser("drop", help="删除某因子的全部落库数据")
    sp.add_argument("name")
    sp.set_defaults(func=_cmd_drop)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
