"""
因子质量检查:在数据流入模型前,验证因子矩阵的合理性。
检查项:
1. 输出 shape 和 dtype
2. 每个因子的 NaN 占比、inf 检查
3. 标准化后横截面均值≈0、标准差≈1
4. 每个因子的描述性统计(看分布有没有异常)
5. 因子相关性矩阵(粗看冗余度)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from data_loader.loader import load_panel
from features.factors import compute_factors, cross_section_standardize, FACTOR_COLS


def main():
    print("===== 1. 加载面板数据 =====")
    panel = load_panel()
    print(f"原始面板: {panel.shape}, {panel['code'].nunique()} 只股票\n")

    print("===== 2. 计算因子 =====")
    feat = compute_factors(panel)
    print(f"因子计算后: {feat.shape}")
    print(f"因子列: {FACTOR_COLS}\n")

    print("===== 3. NaN 与 inf 检查(标准化前)=====")
    diag = pd.DataFrame({
        "NaN占比": feat[FACTOR_COLS].isna().mean().round(4),
        "inf数量": np.isinf(feat[FACTOR_COLS]).sum(),
        "最小值": feat[FACTOR_COLS].min().round(4),
        "最大值": feat[FACTOR_COLS].max().round(4),
    })
    print(diag)
    print()

    print("===== 4. 横截面标准化 =====")
    feat_std = cross_section_standardize(feat, FACTOR_COLS)
    # 标准化后每个交易日内均值≈0、标准差≈1
    daily_mean = feat_std.groupby("date")[FACTOR_COLS].mean().mean()
    daily_std = feat_std.groupby("date")[FACTOR_COLS].std().mean()
    print("标准化后 横截面均值(应≈0):")
    print(daily_mean.round(4))
    print("\n标准化后 横截面标准差(应≈1):")
    print(daily_std.round(4))
    print()

    print("===== 5. 因子相关性矩阵(标准化后,绝对值看冗余度)=====")
    corr = feat_std[FACTOR_COLS].corr()
    print(corr.round(2))
    print()

    print("===== 6. 高相关性因子对(|corr| > 0.7,提示冗余)=====")
    pairs = []
    for i in range(len(FACTOR_COLS)):
        for j in range(i + 1, len(FACTOR_COLS)):
            c = corr.iloc[i, j]
            if abs(c) > 0.7:
                pairs.append((FACTOR_COLS[i], FACTOR_COLS[j], round(c, 3)))
    if pairs:
        for a, b, c in pairs:
            print(f"  {a} <-> {b}: {c}")
    else:
        print("  无 |corr|>0.7 的因子对")

    print("\n===== 检查完成 =====")


if __name__ == "__main__":
    main()