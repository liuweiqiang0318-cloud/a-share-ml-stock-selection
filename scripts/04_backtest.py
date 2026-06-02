"""
端到端回测:数据 → 因子 → 标签 → LightGBM 滚动预测 → 事件驱动回测 → 业绩评估
输出:
- 终端打印完整业绩指标 + 分层回测 + 月度收益矩阵
- results/nav_curve.png 净值曲线图
- results/quantile_returns.png 分层回测图
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")    # 后端设为 Agg(不弹窗,只存文件)
import matplotlib.pyplot as plt
import pandas as pd

from config import config
from data_loader.loader import load_panel
from features.factors import compute_factors, cross_section_standardize, FACTOR_COLS
from labels.labels import make_labels
from models.rolling import rolling_predict
from backtest.engine import run_backtest
from evaluation.metrics import perf_stats, quantile_returns, monthly_returns_matrix

# matplotlib 中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_nav(res: pd.DataFrame, save_path):
    """画净值曲线(扣费 vs 未扣费 + 回撤)"""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1]})

    # 上图:净值
    ax = axes[0]
    ax.plot(res.index, res["gross_nav"], label="未扣费净值", lw=1.2, alpha=0.6, color="gray")
    ax.plot(res.index, res["nav"], label="扣费净值", lw=1.8, color="C0")
    ax.axhline(1.0, color="k", lw=0.6, ls="--", alpha=0.5)
    ax.set_ylabel("净值"); ax.set_title("LightGBM 横截面选股策略 · 净值曲线(沪深300,周度调仓)")
    ax.legend(loc="upper left"); ax.grid(alpha=0.3)

    # 下图:回撤
    ax = axes[1]
    nav = res["nav"]
    dd = (nav - nav.cummax()) / nav.cummax()
    ax.fill_between(res.index, dd, 0, color="C3", alpha=0.4)
    ax.set_ylabel("回撤"); ax.set_xlabel("日期"); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  净值图已保存: {save_path}")


def plot_quantiles(qstats: pd.DataFrame, save_path):
    """画分层回测柱状图"""
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(qstats.index.astype(int), qstats["annualized"] * 100,
                  color=["#d62728"] + ["#ff7f0e"] * (len(qstats)-2) + ["#2ca02c"])
    ax.set_xlabel("分组(0=预测最弱 → N-1=预测最强)")
    ax.set_ylabel("年化收益 (%)")
    ax.set_title(f"分层回测:{len(qstats)} 层组合的年化收益")
    ax.axhline(0, color="k", lw=0.6)
    ax.grid(alpha=0.3, axis="y")
    for bar, v in zip(bars, qstats["annualized"] * 100):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.3, f"{v:.2f}%",
                ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  分层图已保存: {save_path}")


def main():
    print("===== 1/6 加载数据 =====")
    panel = load_panel()
    print(f"面板: {panel.shape}")

    print("\n===== 2/6 计算因子 + 标准化 =====")
    feat = compute_factors(panel)
    feat = cross_section_standardize(feat, FACTOR_COLS)

    print("\n===== 3/6 构造标签 =====")
    base = make_labels(feat).dropna(subset=["label"])
    print(f"含标签样本: {base.shape}")

    print("\n===== 4/6 LightGBM 滚动训练 =====")
    data = rolling_predict(base, kind="lgb")

    print("\n===== 5/6 事件驱动回测 =====")
    res = run_backtest(data)
    print(f"回测结果: {res.shape}")

    print("\n===== 6/6 绩效评估 =====")
    # 1) 整体绩效
    stats = perf_stats(res)
    print("\n【整体业绩】")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # 2) 分层回测
    qstats = quantile_returns(data, n_groups=config.N_QUANTILES)
    print(f"\n【分层回测({config.N_QUANTILES} 层)】")
    print(qstats)

    # 单调性诊断
    annualized_by_group = qstats["annualized"].values
    is_monotonic = all(annualized_by_group[i] <= annualized_by_group[i+1]
                       for i in range(len(annualized_by_group)-1))
    print(f"  单调性: {'✅ 完美单调' if is_monotonic else '⚠️ 非完美单调(可看图判断趋势)'}")
    spread = annualized_by_group[-1] - annualized_by_group[0]
    print(f"  Top-Bottom 价差: {spread:.4f} (年化)")

    # 3) 月度收益矩阵
    matrix = monthly_returns_matrix(res)
    print("\n【月度收益矩阵】")
    print(matrix.fillna(0).apply(lambda c: c.map(lambda x: f"{x*100:+.2f}%")))

    # 4) 出图
    print("\n【生成图表】")
    plot_nav(res, config.RESULTS_DIR / "nav_curve.png")
    plot_quantiles(qstats, config.RESULTS_DIR / "quantile_returns.png")


if __name__ == "__main__":
    main()