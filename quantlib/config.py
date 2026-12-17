import os

proj_folder = "/Users/zane/Projects/quant_tools"

# 交易成本 (2026-12-08 起所有回测 / 看板统一): 双边万2.5 = 买入、卖出各收 0.025%, 一个来回 0.05%。
# 用法: 成本 = COST_SIDE × Σ|Δ权重| (买和卖都算); 引擎 commission 默认 [COST_SIDE, COST_SIDE]。
COST_SIDE = 0.00025

# tushare token 不写进代码: 一律从环境变量 TUSHARE_TOKEN 读 (在 ~/.zshenv 里 export, 所有 zsh 进程都能拿到)。
TUSHARE_TOKEN_ENV = "TUSHARE_TOKEN"


def tushare_token() -> str:
    """当前进程环境里的 tushare token; 没设时报错并说明怎么设 (调用时才读, import 本模块不需要 token)."""
    token = os.environ.get(TUSHARE_TOKEN_ENV, "").strip()
    if not token:
        raise RuntimeError(
            f"环境变量 {TUSHARE_TOKEN_ENV} 未设置。在 ~/.zshenv 里加一行 "
            f"`export {TUSHARE_TOKEN_ENV}=<你的 token>`, 然后重开终端 / 重启 Jupyter 内核。")
    return token
