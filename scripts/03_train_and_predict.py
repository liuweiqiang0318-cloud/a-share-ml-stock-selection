"""
端到端跑通:数据 → 因子 → 标签 → 滚动训练 → 预测 → IC 评估
对比 Ridge baseline 和 LightGBM 主力,看复杂模型是否带来增量。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from data_loader.loader import load_panel
from features.factors import compute_factors, cross_section_standardize, FACTOR_COLS
from labels.labels import make_labels
from models.rolling import rolling_predict


def compute_ic(data: pd.DataFrame) -> dict:
    """
    计算横截面 IC 和 RankIC,衡量模型预测力本身(独立于策略实现)。

    - IC      : 每日 pred 与 fwd_ret 的 Pearson 相关,取所有日的均值
    - RankIC  : Spearman 秩相关,对极端值更稳健(优先看这个)
    - ICIR    : IC 均值 / IC 标准差,衡量预测稳定性(>0.5 算优秀)
    - IC>0占比: 预测方向对的天数占比(>55% 算明显有效)

    解读基准(横截面 alpha 模型经验值):
    - |RankIC| > 0.02 : 信号微弱但可用
    - |RankIC| > 0.05 : 信号优秀,工业级
    - |RankIC| > 0.08 : 信号顶级,头部私募水平
    """
    df = data.dropna(subset=["pred", "fwd_ret"])
    daily_ic, daily_ric = [], []
    for _, day in df.groupby("date"):
        if len(day) < 10:  # 单日股票太少跳过
            continue
        daily_ic.append(day["pred"].corr(day["fwd_ret"]))
        daily_ric.append(day["pred"].corr(day["fwd_ret"], method="spearman"))

    ic = np.array(daily_ic)
    ric = np.array(daily_ric)
    return {
        "IC均值": round(np.nanmean(ic), 4),
        "RankIC均值": round(np.nanmean(ric), 4),
        "ICIR": round(np.nanmean(ic) / np.nanstd(ic), 3) if np.nanstd(ic) > 0 else np.nan,
        "RankIC>0占比": round((ric > 0).mean(), 3),
        "有效交易日数": len(ic),
    }


def run_pipeline(base: pd.DataFrame, kind: str):
    """对给定模型跑一次滚动训练,返回预测结果和 IC 指标。"""
    print(f"\n{'='*60}")
    print(f"模型: {kind.upper()}")
    print(f"{'='*60}")
    data = rolling_predict(base.copy(), kind=kind)
    metrics = compute_ic(data)
    print(f"\n【{kind.upper()} 预测力评估】")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return data, metrics


def main():
    print("===== 1/5 加载数据 =====")
    panel = load_panel()
    print(f"面板: {panel.shape}")

    print("\n===== 2/5 计算因子 =====")
    feat = compute_factors(panel)
    feat = cross_section_standardize(feat, FACTOR_COLS)
    print(f"因子计算 + 标准化完成: {feat.shape}")

    print("\n===== 3/5 构造标签 =====")
    base = make_labels(feat).dropna(subset=["label"])
    print(f"含标签样本: {base.shape} ({base['date'].nunique()} 个交易日)")

    print("\n===== 4/5 Ridge baseline =====")
    _, m_ridge = run_pipeline(base, kind="ridge")

    print("\n===== 5/5 LightGBM 主力 =====")
    _, m_lgb = run_pipeline(base, kind="lgb")

    # ===== 对比汇总 =====
    print("\n" + "=" * 60)
    print("【对比汇总】")
    print("=" * 60)
    cmp = pd.DataFrame({"Ridge": m_ridge, "LightGBM": m_lgb})
    print(cmp)

    print("\n【判断】")
    if m_lgb["RankIC均值"] > m_ridge["RankIC均值"] + 0.005:
        print(f"  ✅ LightGBM 显著优于 Ridge(+{m_lgb['RankIC均值']-m_ridge['RankIC均值']:.4f}),"
              f"非线性 alpha 真实存在,主力模型选择正确")
    else:
        print(f"  ⚠️ LightGBM 相比 Ridge 提升有限,信号可能以线性为主")


if __name__ == "__main__":
    main()