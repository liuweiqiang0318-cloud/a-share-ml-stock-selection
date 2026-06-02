"""
诊断 2024-09 单月异常:看是某天暴击还是均匀涨,定位风险源。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_loader.loader import load_panel
from features.factors import compute_factors, cross_section_standardize, FACTOR_COLS
from labels.labels import make_labels
from models.rolling import rolling_predict
from backtest.engine import run_backtest


def main():
    print("加载数据并跑完整 pipeline(约 5-8 分钟)...")
    panel = load_panel()
    feat = cross_section_standardize(compute_factors(panel), FACTOR_COLS)
    base = make_labels(feat).dropna(subset=["label"])
    data = rolling_predict(base, kind="lgb")
    res = run_backtest(data)

    # 看 2024-09 月度细节
    sep24 = res.loc["2024-09"]
    print("\n===== 2024-09 每日策略收益 =====")
    print(sep24[["strategy_ret", "gross_ret", "turnover", "n_holdings"]].round(4))

    print(f"\n===== 关键统计 =====")
    print(f"2024-09 累计收益:   {(1+sep24['strategy_ret']).prod()-1:.4f}")
    print(f"2024-09 单日最大涨: {sep24['strategy_ret'].max():.4f}")
    print(f"2024-09 单日最大跌: {sep24['strategy_ret'].min():.4f}")
    print(f"2024-09 上涨天数:   {(sep24['strategy_ret']>0).sum()}/{len(sep24)}")
    print(f"2024-09 最大涨日期: {sep24['strategy_ret'].idxmax().date()}")

    # 看最大涨那天的"市场基准"(简化:沪深300成分股次日收益的平均)
    print("\n===== 最大涨幅那天的市场普涨情况 =====")
    max_day = sep24["strategy_ret"].idxmax()
    print(f"最大涨那天: {max_day.date()}")
    # 看那一天我们持仓所有股票的次日收益分布
    # (因为代码里 strategy_ret 算的就是 next_ret 均值,所以直接看那天即可)
    print(f"  策略收益: {sep24.loc[max_day, 'strategy_ret']:.4f}")
    print(f"  毛收益(未扣费): {sep24.loc[max_day, 'gross_ret']:.4f}")
    print(f"  当日持仓数: {sep24.loc[max_day, 'n_holdings']}")
    print(f"  当日换手率: {sep24.loc[max_day, 'turnover']:.4f}")


if __name__ == "__main__":
    main()