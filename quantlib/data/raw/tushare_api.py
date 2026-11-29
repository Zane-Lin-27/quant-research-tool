import time
import pandas as pd
import tushare as ts


def get_market_assets(token=None):
    pro = _pro(token)
    data = pd.concat([
        pro.stock_basic(exchange='', list_status="D", fields='ts_code,name,list_status,industry,market,list_date,is_hs,act_ent_type,delist_date').rename(columns={"ts_code": "asset"}),
        pro.stock_basic(exchange='', list_status="L", fields='ts_code,name,list_status,industry,market,list_date,is_hs,act_ent_type,delist_date').rename(columns={"ts_code": "asset"}),
    ]).reset_index(drop=True)
    return data


# tushare 偶发超时 / 按分钟限流: 隔 RETRY_SLEEP 秒重试; 当日额度用完重试也没用, 直接报错
RETRY_SLEEP = 60


def _call(api, desc, attempts=3, **kwargs):
    """调一次 tushare 接口, 失败最多试 attempts 次, 全部失败抛 RuntimeError."""
    for k in range(attempts):
        try:
            return api(**kwargs)
        except Exception as e:
            msg = str(e)
            print(f"Error for {desc}: {msg}")
            if "最多访问该接口" in msg and "分钟" not in msg:
                raise RuntimeError(f"tushare 当日调用额度已用完 ({desc}): {msg}") from e
            if k < attempts - 1:
                time.sleep(RETRY_SLEEP)
    raise RuntimeError(f"tushare 调用 {attempts} 次均失败: {desc}")


def _pro(token):
    if token is None:
        from quantlib.config import tushare_token
        return ts.pro_api(tushare_token(), timeout=90)
    return ts.pro_api(token, timeout=90)


_ASSET_DATE = {"trade_date": "date", "ts_code": "asset"}


def get_trade_data(trade_date, token=None):
    data = _call(_pro(token).daily, trade_date, trade_date=trade_date)
    data["overnight_ret"] = (data["open"] / data["pre_close"] - 1).apply(lambda x: round(x*100, 4))
    data["intradaily_ret"] = (data["close"] / data["open"] - 1).apply(lambda x: round(x*100, 4))
    data["ret"] = (data["close"] / data["pre_close"] - 1).apply(lambda x: round(x*100, 4))
    data["vwap"] = data["amount"] / data["vol"] * 10
    return data.rename(columns=_ASSET_DATE).drop(["change", "pct_chg"], axis=1)


def get_adjfactor(trade_date, token=None):
    return _call(_pro(token).adj_factor, trade_date, trade_date=trade_date).rename(columns=_ASSET_DATE)


def get_adjfactor_history(ts_code, start_date="20100101", token=None):
    """单只票 start_date 起的全部 adj_factor (tushare 当前口径, 同一个基准).

    接口单次最多 6000 行, 2010 年起约 4100 个交易日, 一次拉得完。
    """
    df = _call(_pro(token).adj_factor, ts_code, ts_code=ts_code, start_date=start_date)
    return df.rename(columns=_ASSET_DATE)[["asset", "date", "adj_factor"]]


def get_dividend(ts_code, token=None):
    """单只票已实施的分红送转 (每股送转 stk_div, 每股税前派现 cash_div_tax, 除权日 ex_date)."""
    fields = "ts_code,div_proc,stk_div,cash_div_tax,ex_date"
    df = _call(_pro(token).dividend, ts_code, ts_code=ts_code, fields=fields).rename(columns={"ts_code": "asset"})
    return df[(df["div_proc"] == "实施") & df["ex_date"].notna()].drop_duplicates(["asset", "ex_date"])


def get_ratio(trade_date, token=None):
    return _call(_pro(token).daily_basic, trade_date, trade_date=trade_date).rename(columns=_ASSET_DATE)


def get_suspend(trade_date, token=None):
    return _call(_pro(token).suspend_d, trade_date, trade_date=trade_date).rename(columns=_ASSET_DATE)


def get_leverage(trade_date, token=None):
    return _call(_pro(token).margin_detail, trade_date, trade_date=trade_date).rename(columns=_ASSET_DATE)


def get_asset_pools(index_code, month, token=None):
    month_s = str(month.to_timestamp(how='s').date()).replace("-", "")
    month_e = str(month.to_timestamp(how='e').date()).replace("-", "")
    pro = _pro(token)
    df = pro.index_weight(
        index_code=index_code, 
        start_date=month_s, 
        end_date=month_e
    ).drop("index_code", axis=1).rename(columns={"con_code": "asset", "trade_date": "date"})
    return df


INDEX_DAILY_MAX_ROWS = 8000     # index_daily 单次最大行数


def get_index_daily(ts_code, start_date, end_date, token=None):
    """单个指数 [start_date, end_date] 的日线, 一次请求 (≤8000 行 ≈ 32 年, 够用).

    列与 bar 分片同口径: asset/date + OHLC/pre_close/vol/amount, ret 为百分比收益
    (close/pre_close-1, ×100 保留 4 位), 不留 change / pct_chg。按 date 升序。
    """
    df = _call(_pro(token).index_daily, f"index_daily {ts_code} {start_date}~{end_date}",
               ts_code=ts_code, start_date=start_date, end_date=end_date)
    if len(df) >= INDEX_DAILY_MAX_ROWS:
        raise RuntimeError(f"index_daily {ts_code} {start_date}~{end_date} 返回 {len(df)} 行, 已触及单次上限")
    df = df.rename(columns=_ASSET_DATE).drop(["change", "pct_chg"], axis=1)
    df["ret"] = ((df["close"] / df["pre_close"] - 1) * 100).round(4)
    cols = ["asset", "date", "open", "high", "low", "close", "pre_close", "vol", "amount", "ret"]
    return df[cols].sort_values("date").reset_index(drop=True)


def get_moneyflow(trade_date, token=None):
    return _call(_pro(token).moneyflow, trade_date, trade_date=trade_date).rename(columns=_ASSET_DATE)


def get_chip(trade_date, token=None):
    return _call(_pro(token).cyq_perf, trade_date, trade_date=trade_date).rename(columns=_ASSET_DATE)


def get_top_list(trade_date, token=None):
    return _call(_pro(token).top_list, trade_date, trade_date=trade_date).rename(columns=_ASSET_DATE)


def get_shibor(trade_date, token=None):
    return _call(_pro(token).shibor, trade_date, date=trade_date)


def get_us_tb_real_rate(trade_date, token=None):
    return _call(_pro(token).us_trycr, trade_date, date=trade_date)


def get_st_stocks(trade_date, token=None):
    return _call(_pro(token).stock_st, trade_date, trade_date=trade_date).rename(columns=_ASSET_DATE)


def get_namechange(ts_code, token=None):
    """单只票的证券简称变更史 (含 ST / *ST 戴帽摘帽). 不带 ts_code 的分页查询会漏行, 只能逐只拉."""
    fields = "ts_code,name,start_date,end_date,ann_date,change_reason"
    return _call(_pro(token).namechange, ts_code, ts_code=ts_code, fields=fields).rename(columns={"ts_code": "asset"})


def get_sw_classify(token=None):
    """申万行业分类表: SW2014 + SW2021 的 L1/L2/L3, 带 src 列区分口径."""
    frames = []
    for src in ["SW2014", "SW2021"]:
        for level in ["L1", "L2", "L3"]:
            df = _call(_pro(token).index_classify, f"index_classify {src} {level}", level=level, src=src)
            frames.append(df.assign(src=src))
    return pd.concat(frames, ignore_index=True)


SW_MEMBER_PAGE = 2000   # index_member_all 单次最大行数


def get_sw_member(l1_code, is_new, token=None):
    """某个申万一级行业的成分区间 (in_date / out_date).

    不按日期取, 一次给出全部历史: is_new=Y 是每只票最新一条分类 (退市票也有),
    is_new=N 是历次改分类的旧记录。单个一级行业正常不到 2000 行, offset 分页只是兜底。
    """
    frames, offset = [], 0
    while True:
        df = _call(_pro(token).index_member_all, f"index_member_all {l1_code} {is_new} {offset}",
                   l1_code=l1_code, is_new=is_new, offset=offset, limit=SW_MEMBER_PAGE)
        frames.append(df)
        if len(df) < SW_MEMBER_PAGE:
            break
        offset += SW_MEMBER_PAGE
    return pd.concat(frames, ignore_index=True).rename(columns={"ts_code": "asset"})


def get_dc_groups_perf(trade_date, token=None):
    data = _call(_pro(token).dc_daily, trade_date, attempts=4, trade_date=trade_date)
    return data.rename(columns={"trade_date": "date", "ts_code": "group"})


def get_dc_groups_member(group, trade_date, token=None):
    data = _call(_pro(token).dc_member, trade_date, ts_code=group, trade_date=trade_date)
    return data.rename(columns={"trade_date": "date", "ts_code": "group", "con_code": "asset"})


def get_financial_index(period, token=None):
    return _call(_pro(token).fina_indicator_vip, period, attempts=5, period=period).rename(columns={"ts_code": "asset"})


def get_income_statement(period, token=None):
    return _call(_pro(token).income_vip, period, attempts=5, period=period).rename(columns={"ts_code": "asset"})


# 1min 分片的列顺序与 dtype (与 2026-09 之前外部落库的历史文件一致)
INTRADAY_1MIN_COLS = ["asset", "time", "date", "open", "close", "high", "low", "vol", "amount"]
STK_MINS_MAX_ROWS = 8000    # stk_mins 单次最大行数


def get_1min(asset, start_date, end_date, token=None):
    """单只票 [start_date, end_date] (yyyymmdd) 的 1 分钟线, 可跨多天.

    stk_mins 单次最多 8000 行: SH/SZ 每天 241 根、BJ 2022~2025 每天 271 根 (含盘后
    固定价格交易 15:01~15:30), 一次最多取 29 个交易日才不会被截断。
    返回列 INTRADAY_1MIN_COLS: time 为 "HH:MM", date 为 datetime.date, vol 为 int64 (股),
    amount 为元; 按 (time 所在日, time) 升序。停牌 / 无数据返回空表。
    """
    df = _call(_pro(token).stk_mins, f"stk_mins {asset} {start_date}~{end_date}",
               ts_code=asset, freq="1min",
               start_date=f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:8]} 09:00:00",
               end_date=f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:8]} 19:00:00")
    if len(df) >= STK_MINS_MAX_ROWS:
        raise RuntimeError(f"stk_mins {asset} {start_date}~{end_date} 返回 {len(df)} 行, 已触及单次上限, 请缩短区间")
    if len(df) == 0:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in
                             zip(INTRADAY_1MIN_COLS, ["object"] * 3 + ["float64"] * 4 + ["int64", "float64"])})
    tt = df["trade_time"]
    out = pd.DataFrame({
        "asset": df["ts_code"],
        "time": tt.str[11:16],
        "date": pd.to_datetime(tt.str[:10]).dt.date,
        "open": df["open"].astype("float64"),
        "close": df["close"].astype("float64"),
        "high": df["high"].astype("float64"),
        "low": df["low"].astype("float64"),
        "vol": df["vol"].round().astype("int64"),
        "amount": df["amount"].astype("float64"),
    })
    return out.sort_values(["date", "time"]).reset_index(drop=True)

# =============================================================================
#  中金所股指期货 (只留股指品种 IF/IH/IC/IM, 国债期货 T/TF/TS/TL 丢掉) + 沪深 ETF 期权
# -----------------------------------------------------------------------------
#  期货品种按代码前两位认 (paths.FUT_PRODUCTS); 期权是沪深交易所全部 ETF 期权 (paths.OPT_UNDERLYINGS),
#  中金所股指期权 IO/HO/MO 不收。列只把 ts_code→asset、trade_date→date, 其余原样
#  (期货 vol 手 / amount 万元; 期权 vol 张 / amount 万元, 都是 tushare 口径)。
# =============================================================================
def _keep_products(df: pd.DataFrame, col: str, products) -> pd.DataFrame:
    if len(df) == 0:
        return df.reset_index(drop=True)
    return df[df[col].str[:2].isin(list(products))].reset_index(drop=True)


def get_fut_daily(trade_date, products, token=None):
    """某天中金所股指期货日线: 具体合约 (IF2612.CFX) + 连续合约 (IF.CFX 主力 / IFL 当月 / IFL1~3 下月/当季/下季)."""
    df = _call(_pro(token).fut_daily, f"fut_daily {trade_date}", trade_date=trade_date, exchange="CFFEX")
    df = _keep_products(df.rename(columns=_ASSET_DATE), "asset", products)
    return df.sort_values("asset").reset_index(drop=True)


OPT_EXCHANGES = ("SSE", "SZSE")    # ETF 期权只在沪深交易所; 中金所股指期权不收


def get_opt_daily(trade_date, token=None):
    """某天沪深交易所全部 ETF 期权日线 (两个交易所拼在一起; 深交所 2019-12-23 之前没有).

    asset 是数字代码 (10011425.SH / 90007393.SZ), 标的、行权价、到期日要和 opt_basic 按 asset 合并。
    """
    frames = [_call(_pro(token).opt_daily, f"opt_daily {ex} {trade_date}", trade_date=trade_date, exchange=ex)
              for ex in OPT_EXCHANGES]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).rename(columns=_ASSET_DATE).sort_values("asset").reset_index(drop=True)


def get_fut_holding(trade_date, token=None):
    """某天中金所会员持仓排名 (成交量 / 多头 / 空头各前 20 名; 含国债期货与股指期权, 由调用方按品种筛).

    symbol 是不带后缀的合约 (IF2612), 另加 asset = symbol + ".CFX"。
    """
    df = _call(_pro(token).fut_holding, f"fut_holding {trade_date}", trade_date=trade_date, exchange="CFFEX")
    df = df.rename(columns={"trade_date": "date"})
    df.insert(0, "asset", df["symbol"] + ".CFX")
    return df


def get_fut_mapping(trade_date, products, token=None):
    """某天连续合约 → 具体合约的映射 (IF.CFX 主力 / IFL 当月 / IFL1~3 → IF2612.CFX 等)."""
    df = _call(_pro(token).fut_mapping, f"fut_mapping {trade_date}", trade_date=trade_date)
    df = _keep_products(df.rename(columns=_ASSET_DATE), "asset", products)
    return df.sort_values("asset").reset_index(drop=True)


def get_fut_basic(products, token=None):
    """中金所期货合约信息全量快照: 具体合约 (fut_type=1, 含已到期) + 连续合约 (fut_type=2), 带 fut_type 列."""
    frames = [_call(_pro(token).fut_basic, f"fut_basic CFFEX {t}", exchange="CFFEX", fut_type=t).assign(fut_type=t)
              for t in ("1", "2")]
    # 连续合约的规格列全是 None, 先去掉全空列再拼 (否则 pandas 警告), 拼完列与具体合约一致
    df = pd.concat([f.dropna(axis=1, how="all") for f in frames], ignore_index=True)[frames[0].columns]
    df = df.rename(columns={"ts_code": "asset"})
    return _keep_products(df, "asset", products).sort_values(["fut_type", "asset"]).reset_index(drop=True)


OPT_BASIC_PAGE = 12000     # opt_basic 单次最大行数 (上交所全量已超过, 必须分页)


def get_opt_basic(token=None):
    """沪深交易所 ETF 期权合约信息全量快照 (含已到期), 按交易所 offset 分页拉全.

    opt_code = "OP" + 标的 ETF 代码 (OP510050.SH); 分红调整后的合约 per_unit 不是 10000、symbol 带 A。
    """
    frames = []
    for ex in OPT_EXCHANGES:
        offset = 0
        while True:
            df = _call(_pro(token).opt_basic, f"opt_basic {ex} {offset}", exchange=ex, offset=offset, limit=OPT_BASIC_PAGE)
            frames.append(df)
            if len(df) < OPT_BASIC_PAGE:
                break
            offset += OPT_BASIC_PAGE
    df = pd.concat(frames, ignore_index=True).drop_duplicates("ts_code").rename(columns={"ts_code": "asset"})
    return df.sort_values("asset").reset_index(drop=True)


def get_fund_daily(trade_date, codes, token=None):
    """某天 codes 里这几只 ETF 的日线 (不复权; fund_daily 按日取全市场再筛), 列与指数日线同口径.

    asset/date + OHLC/pre_close/vol(手)/amount(千元), ret 为百分比收益 (close/pre_close-1, ×100 保留 4 位)。
    当天停牌的票没有行。
    """
    df = _call(_pro(token).fund_daily, f"fund_daily {trade_date}", trade_date=trade_date)
    df = df[df["ts_code"].isin(list(codes))].rename(columns=_ASSET_DATE)
    if len(df) == 0:
        return df.reset_index(drop=True)
    df = df.drop(["change", "pct_chg"], axis=1)
    df["ret"] = ((df["close"] / df["pre_close"] - 1) * 100).round(4)
    cols = ["asset", "date", "open", "high", "low", "close", "pre_close", "vol", "amount", "ret"]
    return df[cols].sort_values("asset").reset_index(drop=True)
