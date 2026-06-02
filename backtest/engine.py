"""
事件驱动回测引擎
----------------
逐个交易日推进,严格区分"信号日"与"成交日",贴近实盘:
- T 日收盘后由模型给出 pred 分数
- 每隔 REBALANCE_DAYS 调仓一次:选 pred 排名 Top TOP_QUANTILE 的股票等权持有
- T+1 日开盘成交(用次日收益近似 T+1 实际盈亏)
- 计入佣金、印花税、滑点

输出:每日组合收益序列 + 净值曲线 + 换手率 + 持仓数,供 evaluation 模块出指标。

关键防穿越细节:
1. next_ret = ret1.shift(-1) 把 T+1 日收益拉到 T 日,T 日决策驱动 T+1 收益
2. 调仓判定用 i % REBALANCE_DAYS,基于交易日序号,与日历无关(避开节假日陷阱)
"""
import numpy as np
import pandas as pd
from config import config


def run_backtest(data: pd.DataFrame) -> pd.DataFrame:
    """
    输入:含 date / code / pred / ret1 的长表(ret1 是日收益)
    返回:DataFrame(index=date),含:
      - strategy_ret : 当日策略收益(已扣费)
      - gross_ret    : 当日策略收益(未扣费,用于评估成本影响)
      - turnover     : 换手率
      - n_holdings   : 持仓股票数
      - nav          : 累计净值
    """
    # 只保留有预测的样本(滚动训练初期 504 天没有 pred,会被剔除)
    df = data.dropna(subset=["pred"]).copy()
    df = df.sort_values(["date", "code"])
    dates = np.array(sorted(df["date"].unique()))

    # T 日决策驱动 T+1 收益:把次日收益拉到当日,按 code 分组防止串号
    df["next_ret"] = df.groupby("code")["ret1"].shift(-1)

    holdings: set = set()           # 当前持仓股票代码集合
    records = []
    buy_cost = config.COMMISSION + config.SLIPPAGE                  # 0.0013
    sell_cost = config.COMMISSION + config.SLIPPAGE + config.STAMP_TAX  # 0.0018

    for i, d in enumerate(dates):
        day = df[df["date"] == d]

        # 调仓判定:每 REBALANCE_DAYS 个交易日一次
        if i % config.REBALANCE_DAYS == 0:
            day_valid = day.dropna(subset=["pred"])
            k = max(1, int(len(day_valid) * config.TOP_QUANTILE))
            target = set(day_valid.nlargest(k, "pred")["code"])

            buys = target - holdings   # 新进股票
            sells = holdings - target  # 换出股票

            # 换手率:进出股票占持仓的比例(单边换手)
            turnover = (len(buys) + len(sells)) / max(len(target), 1)
            # 交易成本(每只股票按等权计算,买卖各一次)
            trade_cost = (len(buys) * buy_cost + len(sells) * sell_cost) / max(len(target), 1)

            holdings = target
        else:
            turnover, trade_cost = 0.0, 0.0

        # 当日持仓收益:等权持有,取持仓股票当日的 next_ret 均值
        if holdings:
            held = day[day["code"].isin(holdings)]["next_ret"].dropna()
            port_ret = held.mean() if len(held) > 0 else 0.0
        else:
            port_ret = 0.0

        records.append({
            "date": d,
            "strategy_ret": port_ret - trade_cost,  # 扣费后
            "gross_ret": port_ret,                  # 未扣费(对照)
            "turnover": turnover,
            "n_holdings": len(holdings),
        })

    res = pd.DataFrame(records).set_index("date")
    res["nav"] = (1 + res["strategy_ret"]).cumprod()       # 扣费净值
    res["gross_nav"] = (1 + res["gross_ret"]).cumprod()    # 未扣费净值(对照)
    return res