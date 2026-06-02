"""
绩效评估模块
------------
两个核心职责:
1. 策略绩效(年化、夏普、最大回撤、Calmar、换手)
2. 分层回测(quantile portfolios,验证 alpha 真伪)

为什么需要分层回测?
单看 Top 20% 夏普不能证明信号有效——可能只是市场普涨。
若 5 层组合呈现 组1 < 组2 < 组3 < 组4 < 组5 的单调收益,
才能证明 pred 真的在排序股票,而不是噪声。这是 alpha 验证的金标准。
"""
import numpy as np
import pandas as pd
from config import config

TRADING_DAYS = 242   # A股年化交易日(节假日扣除后)


def perf_stats(res: pd.DataFrame) -> dict:
    """
    输入:回测引擎的输出(含 strategy_ret / nav / turnover / n_holdings 列)
    输出:绩效指标字典
    """
    r = res["strategy_ret"].dropna()
    n = len(r)

    # 年化收益:总收益按年数还原
    ann_ret = (1 + r).prod() ** (TRADING_DAYS / n) - 1
    # 年化波动:日波动 × sqrt(年化天数)
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    # 夏普:年化收益 / 年化波动(假设无风险利率为 0,简化处理)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else np.nan

    # 最大回撤:净值从历史高点到最低点的最大跌幅
    nav = res["nav"]
    rolling_max = nav.cummax()
    drawdown = (nav - rolling_max) / rolling_max
    mdd = drawdown.min()
    mdd_date = drawdown.idxmin()

    # Calmar:年化收益 / |最大回撤|,衡量"收益和回撤的性价比"
    calmar = ann_ret / abs(mdd) if mdd < 0 else np.nan

    # 同样指标算一遍未扣费的对照
    gr = res["gross_ret"].dropna()
    gross_ann_ret = (1 + gr).prod() ** (TRADING_DAYS / n) - 1
    gross_sharpe = gross_ann_ret / (gr.std() * np.sqrt(TRADING_DAYS)) if gr.std() > 1e-12 else np.nan

    return {
        "年化收益(扣费)": round(ann_ret, 4),
        "年化收益(未扣费)": round(gross_ann_ret, 4),
        "年化波动": round(ann_vol, 4),
        "夏普(扣费)": round(sharpe, 3),
        "夏普(未扣费)": round(gross_sharpe, 3),
        "最大回撤": round(mdd, 4),
        "最大回撤日期": str(mdd_date.date()) if pd.notna(mdd_date) else "N/A",
        "Calmar": round(calmar, 3),
        "日均换手": round(res["turnover"].mean(), 3),
        "年化换手次数": round(res["turnover"].sum(), 1),
        "平均持仓数": int(res["n_holdings"].mean()),
        "回测天数": n,
    }


def quantile_returns(data: pd.DataFrame, n_groups: int = None) -> pd.DataFrame:
    """
    分层回测:把每日的 pred 分 N 层,看各层未来 5 日收益均值是否单调。

    输入:含 pred 和 fwd_ret 的长表
    输出:DataFrame(index=分组号,columns=指标)
      - 平均未来收益
      - 累计收益
      - 样本数
    """
    if n_groups is None:
        n_groups = config.N_QUANTILES

    df = data.dropna(subset=["pred", "fwd_ret"]).copy()

    # 每日横截面分 N 组(0=最弱,N-1=最强)
    df["q"] = df.groupby("date")["pred"].transform(
        lambda x: pd.qcut(x, n_groups, labels=False, duplicates="drop")
    )

    # 按分组统计平均未来收益和样本数
    stats = df.groupby("q").agg(
        mean_fwd_ret=("fwd_ret", "mean"),
        n_samples=("fwd_ret", "size"),
    )
    # 累计收益(用平均日收益 / 5,因为 fwd_ret 是 5 日累计)
    stats["daily_equiv"] = stats["mean_fwd_ret"] / config.HOLDING_DAYS
    stats["annualized"] = (1 + stats["daily_equiv"]) ** TRADING_DAYS - 1

    return stats.round(5)


def monthly_returns_matrix(res: pd.DataFrame) -> pd.DataFrame:
    """
    月度收益矩阵:行=年,列=月,值=该月策略收益率。
    给业绩呈现增加直观性,面试时一目了然看出策略的稳定性和异常月份。
    """
    r = res["strategy_ret"].copy()
    monthly = (1 + r).resample("ME").prod() - 1   # 月末按月度复利
    monthly_df = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "ret": monthly.values,
    })
    matrix = monthly_df.pivot(index="year", columns="month", values="ret")
    # 加一列年度收益
    matrix["YEAR"] = (1 + matrix.fillna(0)).prod(axis=1) - 1
    return matrix.round(4)