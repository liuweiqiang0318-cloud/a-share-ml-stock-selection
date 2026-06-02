"""
滚动训练 + 样本外预测
---------------------
核心防穿越逻辑:
- 在每个"重训练点" t,用 [t - TRAIN_WINDOW, t) 区间的样本训练模型
- 然后预测 [t, t + RETRAIN_FREQ) 区间的样本
- 滚动向前,永远不用未来数据训练
这是回测可信度的关键。面试官最关注的就是这一点。

提供两种模型,接口统一:
- Ridge   : 线性 baseline,简单可解释,作对照
- LightGBM: 主力模型,处理表格特征最强,量价私募实盘标准

为什么先 Ridge 再 LightGBM:
专业流程是"先简单 baseline 再上复杂模型",看复杂模型是否真的带来增量。
如果 LightGBM 比 Ridge 强很多,说明非线性 alpha 真实存在;
如果差不多,说明信号本身是线性的,LightGBM 是过度工程化。
两者对比展示是面试加分项。
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import lightgbm as lgb
from config import config
from features.factors import FACTOR_COLS


def _make_estimator(kind: str):
    """根据 kind 返回对应的模型实例,接口统一(fit / predict)。"""
    if kind == "ridge":
        return Ridge(alpha=config.RIDGE_ALPHA, random_state=config.RANDOM_SEED)
    elif kind == "lgb":
        return lgb.LGBMRegressor(**config.LGB_PARAMS)
    else:
        raise ValueError(f"未知模型类型: {kind}")


def rolling_predict(data: pd.DataFrame, kind: str = "lgb") -> pd.DataFrame:
    """
    在含因子和标签的长表上,做滚动训练 + 样本外预测,新增 pred 列。

    输入要求:data 需含 date / code / 15 个因子 / label
    输出:同 data,但新增 pred 列(样本外预测分数,部分行可能为 NaN)

    具体流程:
    1. 取出所有交易日,按时间排序
    2. 从第 TRAIN_WINDOW 天起开始训练,每隔 RETRAIN_FREQ 天重训
    3. 训练数据 = 锚点前 TRAIN_WINDOW 天的所有样本
    4. 预测数据 = 锚点后 RETRAIN_FREQ 天的所有样本
    5. 严格保证训练数据的日期早于预测数据,杜绝穿越
    """
    data = data.sort_values("date").reset_index(drop=True)
    trade_dates = np.array(sorted(data["date"].unique()))
    data["pred"] = np.nan

    # 锚点序列:从 TRAIN_WINDOW 之后开始,每 RETRAIN_FREQ 个交易日设一个锚点
    start_idx = config.TRAIN_WINDOW
    anchor_idxs = list(range(start_idx, len(trade_dates), config.RETRAIN_FREQ))

    print(f"[滚动训练] 模型={kind.upper()}, "
          f"训练窗口={config.TRAIN_WINDOW}, "
          f"重训频率={config.RETRAIN_FREQ}, "
          f"共 {len(anchor_idxs)} 个训练点")

    for i, ai in enumerate(anchor_idxs):
        # 训练区间:锚点之前 TRAIN_WINDOW 天
        train_dates = trade_dates[ai - config.TRAIN_WINDOW : ai]
        # 预测区间:锚点之后 RETRAIN_FREQ 天
        test_dates = trade_dates[ai : ai + config.RETRAIN_FREQ]
        if len(test_dates) == 0:
            break

        # 准备训练样本(必须 dropna,因为因子或标签可能有缺失)
        train = data[data["date"].isin(train_dates)].dropna(
            subset=FACTOR_COLS + ["label"]
        )
        if len(train) < config.MIN_TRAIN_SAMPLES:
            print(f"  [跳过] 训练点 {ai}: 样本数 {len(train)} 不足")
            continue

        # 准备预测样本(因子不能缺,但 label 可缺——预测末尾本来就没未来)
        test = data[data["date"].isin(test_dates)].dropna(subset=FACTOR_COLS)
        if len(test) == 0:
            continue

        # 训练 + 预测
        model = _make_estimator(kind)
        model.fit(train[FACTOR_COLS], train["label"])
        preds = model.predict(test[FACTOR_COLS])

        # 把预测写回原表对应位置
        data.loc[test.index, "pred"] = preds

        if (i + 1) % 5 == 0 or i == len(anchor_idxs) - 1:
            print(f"  [{i+1}/{len(anchor_idxs)}] 训练 {train_dates[0].date()} ~ "
                  f"{train_dates[-1].date()} ({len(train)} 样本) → "
                  f"预测 {test_dates[0].date()} ~ {test_dates[-1].date()}")

    n_pred = data["pred"].notna().sum()
    print(f"[完成] 共产出 {n_pred} 个样本外预测")
    return data