"""
一次性任务:拉取并缓存沪深300日频行情数据。
首次运行会真实抓取(十几到半小时,取决于网络);
有缓存后秒级返回,可重复运行不浪费时间。
"""
import sys
import os

# 把项目根目录加入 Python 路径,使得 from config / from data_loader 能找到
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_loader.loader import load_panel


if __name__ == "__main__":
    panel = load_panel()
    print("\n========== 数据概览 ==========")
    print(panel.head())
    print(f"\n面板维度: {panel.shape}")
    print(f"股票数: {panel['code'].nunique()}")
    print(f"日期范围: {panel['date'].min().date()} ~ {panel['date'].max().date()}")
    print(f"字段: {list(panel.columns)}")