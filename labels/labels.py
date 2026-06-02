"""
标签构造模块
------------
预测目标:未来 HOLDING_DAYS 日的收益率(默认 5 日,周度)。

关键防穿越逻辑:
T 日的标签 = (close[T+N] / close[T] - 1),这是未来信息,
仅用于"训练时的 y",绝不能进入特征。
回测时严格用 T 日的因子预测 T 之后,模型在 T 日训练时只看 T 之前的数据。

LABEL_TYPE 两种:
- raw     : 原始未来收益(回归目标),受市场整体涨跌影响大
- cs_rank : 每个交易日内对未来收益做横截面排序、归一化到 [0,1]
            模型学"相对强弱"而非绝对涨跌幅,对应横截面选股范式
            (头部量价私募实盘做法,本项目默认)
"""
import pandas as pd
from config import config


def make_labels(panel_with_factors: pd.DataFrame) -> pd.DataFrame:
    """
    在含因子的长表上,新增 fwd_ret(未来收益)和 label(用于训练)两列。

    关键工程细节:
    - 用 shift(-N) 取未来价格——这是显式的"看未来",但只用在 label 列,
      模型训练时 X = 因子(T 及之前),y = label(未来),严格分离。
    - 按 code 分组,防止跨股票串号。
    """
    df = panel_with_factors.sort_values(["code", "date"]).copy()
    n = config.HOLDING_DAYS

    # 未来 N 日的收盘价:shift(-N) 把 T+N 日的 close 拉到 T 日这一行
    df["fwd_close"] = df.groupby("code")["close"].shift(-n)
    df["fwd_ret"] = df["fwd_close"] / df["close"] - 1

    # 横截面排序标签:每个交易日内对 fwd_ret 排名,归一化到 [0, 1]
    if config.LABEL_TYPE == "cs_rank":
        df["label"] = df.groupby("date")["fwd_ret"].rank(pct=True)
    elif config.LABEL_TYPE == "raw":
        df["label"] = df["fwd_ret"]
    else:
        raise ValueError(f"未知 LABEL_TYPE: {config.LABEL_TYPE}")

    return df