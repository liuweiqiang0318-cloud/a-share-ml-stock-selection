"""
数据加载模块
------------
职责:
1. 通过 AkShare 获取沪深300成分股列表与日频行情(使用新浪源)
2. 本地 parquet 缓存(首次抓取后秒级读取,绕开网络限频与硬盘瓶颈)
3. 数据清洗:复权、字段标准化、容错重试

为什么用新浪源 stock_zh_a_daily 而非东方财富 stock_zh_a_hist:
本地网络对东方财富域名存在 RemoteDisconnected 问题(Day 1 已验证),
新浪源在同样环境下稳定可用。这是真实工程问题,选择稳定接口是关键。

AkShare 的两个数据陷阱(面试常问,要心里有数):
- 幸存者偏差:成分股列表是"当前"快照,严谨做法是历史成分快照。
  起步版本先用当前成分跑通,README 中应注明这一局限。
- 前视偏差:本项目纯量价因子 + 未来收益标签,行情数据本身无披露时滞,
  只要保证标签用的是 T 之后数据、特征用 T 及之前数据即可。
"""
import time
import pandas as pd
import akshare as ak
from tqdm import tqdm
from config import config


def get_index_constituents(index_code: str = None) -> list[str]:
    """
    获取沪深300成分股代码列表,返回带交易所前缀的6位代码(如 'sh600519')。
    新浪接口要求带前缀:600/601/603/605/688 → sh,000/001/002/003/300 → sz。
    """
    if index_code is None:
        index_code = config.INDEX_CODE

    cache = config.CACHE_DIR / f"constituents_{index_code}.parquet"
    if cache.exists():
        print(f"[缓存] 读取本地成分股列表 {cache.name}")
        return pd.read_parquet(cache)["code"].tolist()

    print(f"[下载] 获取指数 {index_code} 成分股列表...")
    df = ak.index_stock_cons(symbol=index_code)
    # 原始返回的"品种代码"是6位纯数字(如 "600519"),需加交易所前缀
    raw_codes = df["品种代码"].astype(str).str.zfill(6).tolist()
    codes = [_add_exchange_prefix(c) for c in raw_codes]

    pd.DataFrame({"code": codes}).to_parquet(cache)
    print(f"[完成] 共 {len(codes)} 只成分股")
    return codes


def _add_exchange_prefix(code: str) -> str:
    """根据股票代码首位/前缀判断交易所,加上 sh/sz。"""
    if code.startswith(("60", "68", "11", "13")):  # 60x/688/科创/可转债
        return f"sh{code}"
    elif code.startswith(("00", "30", "12")):       # 主板/创业板/可转债
        return f"sz{code}"
    else:
        return f"sh{code}"  # 兜底


def _fetch_one_stock(code: str, max_retries: int = 3) -> pd.DataFrame | None:
    """
    抓取单只股票前复权日线(新浪源)。
    带重试机制:网络偶发断连时自动重试,而不是直接放弃整只股票。
    失败返回 None(容错,不中断全局)。
    """
    for attempt in range(max_retries):
        try:
            df = ak.stock_zh_a_daily(
                symbol=code,
                start_date=config.START_DATE,
                end_date=config.END_DATE,
                adjust="qfq",          # 前复权:还原历史价格,消除拆股送股影响
            )
            if df is None or df.empty:
                return None
            # 新浪接口字段已经是英文,统一标准化
            df = df.rename(columns={"date": "date"})  # 已经叫 date 就不变
            df["code"] = code
            df["date"] = pd.to_datetime(df["date"])
            # 计算日收益率(后面因子要用),用 pct_change
            df = df.sort_values("date").reset_index(drop=True)
            df["pct_chg"] = df["close"].pct_change(fill_method=None)
            # 保留关键列
            keep = ["date", "code", "open", "high", "low", "close",
                    "volume", "amount", "pct_chg"]
            return df[[c for c in keep if c in df.columns]]
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1.5)  # 重试前等待
                continue
            print(f"[警告] {code} 抓取最终失败: {type(e).__name__}: {e}")
            return None


def download_panel(force: bool = False) -> pd.DataFrame:
    """
    下载全部成分股行情,拼成长表 (date, code, ohlcv...),并缓存。
    返回的面板数据是后续所有模块的输入。

    参数 force: True 则忽略缓存重新下载(适合数据更新场景)。
    """
    cache = (config.CACHE_DIR
             / f"panel_{config.INDEX_CODE}_{config.START_DATE}_{config.END_DATE}.parquet")
    if cache.exists() and not force:
        print(f"[缓存] 读取本地面板数据 {cache.name}")
        return pd.read_parquet(cache)

    codes = get_index_constituents()
    print(f"[下载] 开始抓取 {len(codes)} 只股票(首次较慢,受 AkShare 限频影响)")
    frames = []
    failed = []
    for code in tqdm(codes):
        df = _fetch_one_stock(code)
        if df is not None:
            frames.append(df)
        else:
            failed.append(code)
        time.sleep(0.2)   # 限频保护:避免被数据源拒绝服务

    if not frames:
        raise RuntimeError("所有股票抓取失败,请检查网络或接口可用性")

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["code", "date"]).reset_index(drop=True)
    panel.to_parquet(cache)

    print(f"\n[完成] 面板数据已缓存: {panel.shape[0]} 行, "
          f"{panel['code'].nunique()} 只股票, "
          f"失败 {len(failed)} 只")
    if failed:
        print(f"\n[完成] 面板数据已缓存: {panel.shape[0]} 行, "
          f"{panel['code'].nunique()} 只股票, "
          f"失败 {len(failed)} 只")
    if failed:
        print(f"[失败列表] {failed[:10]}{'...' if len(failed) > 10 else ''}")
    return panel


def load_panel() -> pd.DataFrame:
    """对外主接口:优先读缓存,没有则下载。"""
    return download_panel(force=False)