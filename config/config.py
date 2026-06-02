"""全局配置:所有可调参数集中在此,便于实验与复现。"""
from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 股票池 ----------
# 起步用沪深300;跑通后改为 "000905"(中证500) 或 "000852"(中证1000)
INDEX_CODE = "000300"          # 沪深300

# ---------- 回测区间 ----------
START_DATE = "20190101"
END_DATE = "20241231"

# ---------- 标签 ----------
HOLDING_DAYS = 5               # 预测未来 N 日收益(周度)
LABEL_TYPE = "cs_rank"         # cs_rank=横截面排序标签 / raw=原始收益

# ---------- 滚动训练 ----------
TRAIN_WINDOW = 504             # 训练窗口(交易日,约2年)
RETRAIN_FREQ = 20              # 每隔多少交易日重新训练(约月度)
MIN_TRAIN_SAMPLES = 5000       # 启动训练所需最小样本数

# ---------- 组合构建 ----------
TOP_QUANTILE = 0.2             # 做多预测分数最高的 20%
N_QUANTILES = 5                # 分层回测分组数
REBALANCE_DAYS = 20            # 月度调仓(经实验对比 5/10/20 天,20 最优:扣费夏普 1.237)

# ---------- 交易成本 ----------
COMMISSION = 0.0003            # 单边佣金万3
SLIPPAGE = 0.0010              # 滑点千1
STAMP_TAX = 0.0005             # 印花税(卖出单边)

# ---------- 模型 ----------
RANDOM_SEED = 42
LGB_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}
RIDGE_ALPHA = 1.0