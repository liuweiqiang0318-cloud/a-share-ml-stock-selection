"""
对比不同调仓频率下的策略表现:
- 5 天(基线,Day 5 已跑)
- 10 天
- 20 天
看降换手能否提升扣费夏普。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from config import config
from data_loader.loader import load_panel
from features.factors import compute_factors, cross_section_standardize, FACTOR_COLS
from labels.labels import make_labels
from models.rolling import rolling_predict
from backtest.engine import run_backtest
from evaluation.metrics import perf_stats


def main():
    print("===== 准备数据(只跑一次)=====")
    panel = load_panel()
    feat = cross_section_standardize(compute_factors(panel), FACTOR_COLS)
    base = make_labels(feat).dropna(subset=["label"])

    print("\n===== LightGBM 滚动训练(只跑一次,后面共享 pred)=====")
    # 关键优化:LightGBM 训练一次,3 种调仓策略共用同一份 pred,省时间
    data = rolling_predict(base, kind="lgb")

    # 备份原值,跑完恢复
    orig_freq = config.REBALANCE_DAYS

    results = {}
    for freq in [5, 10, 20]:
        config.REBALANCE_DAYS = freq
        print(f"\n===== 调仓频率 = {freq} 天 =====")
        res = run_backtest(data)
        stats = perf_stats(res)
        results[f"freq_{freq}d"] = stats
        for k, v in stats.items():
            print(f"  {k}: {v}")

    # 恢复原值
    config.REBALANCE_DAYS = orig_freq

    # 对比汇总
    print("\n" + "=" * 70)
    print("【对比汇总】")
    print("=" * 70)
    cmp = pd.DataFrame(results)
    # 只看关键几行
    key_rows = ["年化收益(扣费)", "夏普(扣费)", "夏普(未扣费)",
                "最大回撤", "Calmar", "日均换手", "平均持仓数"]
    print(cmp.loc[key_rows])

    print("\n【判断】")
    best_freq = max(results.keys(), key=lambda k: results[k]["夏普(扣费)"])
    print(f"  扣费夏普最高:{best_freq} = {results[best_freq]['夏普(扣费)']}")
    print(f"  基线(5天):  freq_5d = {results['freq_5d']['夏普(扣费)']}")
    delta = results[best_freq]['夏普(扣费)'] - results['freq_5d']['夏普(扣费)']
    if delta > 0.05:
        print(f"  ✅ 提升 {delta:+.3f},降换手有效")
    elif delta < -0.05:
        print(f"  ❌ 下降 {delta:+.3f},降换手让信号过期,得不偿失")
    else:
        print(f"  ⚠️ 变化 {delta:+.3f},基本持平,降换手效果不显著")


if __name__ == "__main__":
    main()