"""
量价因子工程
------------
纯量价因子(只用行情数据,无前视偏差、无财报披露时滞问题)。
所有因子在 T 日只使用 T 及以前的数据计算,确保可在 T 日收盘后实际获得。

5 大类 15 个因子:
- 动量类(4):mom5/10/20/60       —— 动量效应
- 反转类(1):reversal5            —— 短期反转
- 波动率类(3):vol10/20, amplitude20 —— 低波异象
- 量价类(4):turn_mean20/std20, pv_corr20, amount_chg20 —— 散户行为信号
- 形态类(3):bias5/20, price_pos20 —— 超买超卖与突破位置

关键工程细节:
所有时序计算必须按 code 分组(g = df.groupby("code")),
否则会把不同股票的数据"接起来"算,产生灾难性数据错误。
"""
import numpy as np
import pandas as pd


# 15 个因子的列名清单,后续模型训练只用这些列
FACTOR_COLS = [
    "mom5", "mom10", "mom20", "mom60",
    "reversal5",
    "vol10", "vol20", "amplitude20",
    "turn_mean20", "turn_std20", "pv_corr20", "amount_chg20",
    "bias5", "bias20", "price_pos20",
]


def compute_factors(panel: pd.DataFrame) -> pd.DataFrame:
    """
    在面板上计算 15 个量价因子。
    输入:含 date, code, open/high/low/close, volume, amount, pct_chg 的长表
    输出:在原表基础上新增 15 个因子列
    """
    df = panel.sort_values(["code", "date"]).copy()

    # ===== 计算换手率(原 panel 没存,从 volume/amount 估算) =====
    # 注:严格换手率需流通股本,这里用相对换手代理(成交额 / 20日平均成交额),
    # 已经能反映"今天热度相对自身近期均值"的信号
    g = df.groupby("code", group_keys=False)
    df["turnover"] = df["amount"] / g["amount"].transform(lambda x: x.rolling(20).mean())

    # 重新分组(turnover 算完后)
    g = df.groupby("code", group_keys=False)

    # 日收益(虽然 panel 已有 pct_chg,这里重算确保一致)
    df["ret1"] = g["close"].pct_change(fill_method=None)

    # ===== 1. 动量类:不同窗口的累计收益 =====
    for w in (5, 10, 20, 60):
        df[f"mom{w}"] = g["close"].transform(lambda x: x.pct_change(w, fill_method=None))

    # ===== 2. 反转类:近5日收益取负(短期反转效应) =====
    df["reversal5"] = -g["close"].transform(lambda x: x.pct_change(5, fill_method=None))

    # ===== 3. 波动率类 =====
    for w in (10, 20):
        df[f"vol{w}"] = g["ret1"].transform(lambda x: x.rolling(w).std())
    # 振幅:20日 (高-低)/收盘 的均值
    df["amplitude20"] = (
        ((df["high"] - df["low"]) / df["close"])
        .groupby(df["code"]).transform(lambda x: x.rolling(20).mean())
    )

    # ===== 4. 量价类 =====
    df["turn_mean20"] = g["turnover"].transform(lambda x: x.rolling(20).mean())
    df["turn_std20"] = g["turnover"].transform(lambda x: x.rolling(20).std())
    # 量价相关:收盘价和成交量的20日滚动相关性
    def _pv_corr(x):
        return x["close"].rolling(20).corr(x["volume"])
    df["pv_corr20"] = (
        df.groupby("code", group_keys=False)[["close", "volume"]]
        .apply(_pv_corr)
    )
# 对数成交额的20日差分(等价于 log-ratio),对极端值远比 pct_change 稳健
    df["amount_chg20"] = g["amount"].transform(
        lambda x: np.log(x.replace(0, np.nan)).diff(20)
    )
    # ===== 5. 形态类:均线乖离 + 价格位置 =====
    for w in (5, 20):
        ma = g["close"].transform(lambda x: x.rolling(w).mean())
        df[f"bias{w}"] = df["close"] / ma - 1
    # 价格在过去 20 日 [最低, 最高] 区间内的相对位置 ∈ [0, 1]
    roll_min = g["low"].transform(lambda x: x.rolling(20).min())
    roll_max = g["high"].transform(lambda x: x.rolling(20).max())
    df["price_pos20"] = (df["close"] - roll_min) / (roll_max - roll_min + 1e-12)

    return df


def cross_section_standardize(df: pd.DataFrame, cols: list = None) -> pd.DataFrame:
    """
    每个交易日对所有股票做横截面去极值 + Z-score 标准化。
    防止极端值(比如某天某只票涨停)主导模型训练。

    操作:
    1. 用 1% 与 99% 分位数 winsorize(截断极端值)
    2. 标准化为均值0、标准差1

    输入:已计算因子的长表
    输出:同长表,因子列被标准化(每个交易日横截面均值≈0,标准差≈1)
    """
    if cols is None:
        cols = FACTOR_COLS

    df = df.copy()
    grp = df.groupby("date")

    def _winsor_z(x: pd.Series) -> pd.Series:
        lo, hi = x.quantile(0.01), x.quantile(0.99)
        x = x.clip(lo, hi)
        std = x.std()
        if std and std > 1e-12:
            return (x - x.mean()) / std
        return pd.Series(0.0, index=x.index)

    for c in cols:
        df[c] = grp[c].transform(_winsor_z)
    return df