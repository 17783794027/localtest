"""
本地回测引擎 - ETF动量轮动
"""

import math
import numpy as np
import pandas as pd
from datetime import datetime

from .metrics import calc_metrics


def run_backtest(price_df: pd.DataFrame, volume_df: pd.DataFrame = None,
                 start_date: str = None, end_date: str = None,
                 initial_capital: float = 1_000_000,
                 holdings_num: int = 1,
                 lookback_days: int = 25,
                 commission_rate: float = 0.0001) -> dict:
    """
    运行ETF动量轮动回测

    参数:
        price_df: 收盘价矩阵 (index=date, columns=etf_codes)
        volume_df: 成交量矩阵 (可选)
        start_date: 开始日期
        end_date: 结束日期
        initial_capital: 初始资金
        holdings_num: 同时持有ETF数量
        lookback_days: 动量回看天数
        commission_rate: 交易费率
    """
    # 检查数据有效性
    if price_df is None or price_df.empty:
        return {"error": "无数据"}

    # 确保索引是日期类型
    if not isinstance(price_df.index, pd.DatetimeIndex):
        try:
            price_df.index = pd.to_datetime(price_df.index)
        except Exception:
            return {"error": "数据索引不是日期类型，无法运行回测"}

    # 过滤日期范围
    if start_date:
        start_dt = pd.Timestamp(start_date)
        price_df = price_df[price_df.index >= start_dt]
    if end_date:
        end_dt = pd.Timestamp(end_date)
        price_df = price_df[price_df.index <= end_dt]

    if price_df.empty:
        return {"error": "所选日期范围内无数据"}

    dates = price_df.index
    etf_codes = price_df.columns.tolist()

    # 结果存储
    equity = pd.Series(index=dates, dtype=float)
    positions = {}  # etf -> shares
    cash = initial_capital
    trades = []
    daily_values = []

    for i, date in enumerate(dates):
        if i < lookback_days + 1:
            equity[date] = cash
            continue

        # 获取历史数据窗口
        hist_start = max(0, i - lookback_days - 5)
        window = price_df.iloc[hist_start:i + 1]

        # 计算每只ETF的动量得分
        scores = {}
        for etf in etf_codes:
            series = window[etf].dropna().values
            if len(series) < lookback_days + 1:
                continue

            momentum_score, ann_ret, r2 = _calc_momentum(series, lookback_days)
            if momentum_score is None:
                continue

            scores[etf] = {
                "score": momentum_score,
                "annual_return": ann_ret,
                "r_squared": r2,
            }

        if not scores:
            equity[date] = cash + _position_value(positions, price_df, date)
            continue

        # 按动量得分排序，选前N只
        sorted_etfs = sorted(scores.items(), key=lambda x: x[1]["score"], reverse=True)
        target_etfs = [e[0] for e in sorted_etfs[:holdings_num]]

        # 执行调仓
        current_prices = price_df.loc[date]
        current_holdings = set(positions.keys())

        # 卖出：不在目标中的
        for etf in current_holdings:
            if etf not in target_etfs and positions[etf] > 0:
                price = current_prices[etf]
                if pd.notna(price) and price > 0:
                    value = positions[etf] * price * (1 - commission_rate)
                    trades.append({
                        "date": str(date.date()),
                        "type": "sell",
                        "etf": etf,
                        "shares": positions[etf],
                        "price": round(price, 4),
                        "value": round(value, 2),
                    })
                    cash += value
                    positions[etf] = 0

        # 移除空仓
        positions = {k: v for k, v in positions.items() if v > 0}

        # 买入：目标中但没有的
        current_value = cash + _position_value(positions, price_df, date)
        if current_value <= 0:
            equity[date] = 0
            continue

        target_value_per = current_value / holdings_num
        for etf in target_etfs:
            if etf in positions:
                continue
            price = current_prices[etf]
            if pd.notna(price) and price > 0:
                buy_value = min(target_value_per, cash)
                if buy_value > 100:
                    shares = int(buy_value / price / 100) * 100
                    if shares > 0:
                        cost = shares * price * (1 + commission_rate)
                        if cost <= cash:
                            trades.append({
                                "date": str(date.date()),
                                "type": "buy",
                                "etf": etf,
                                "shares": shares,
                                "price": round(price, 4),
                                "value": round(cost, 2),
                            })
                            cash -= cost
                            positions[etf] = shares

        # 记录每日权益
        total_value = cash + _position_value(positions, price_df, date)
        equity[date] = total_value
        daily_values.append({
            "date": str(date.date()),
            "equity": round(total_value, 2),
            "cash": round(cash, 2),
            "holdings": round(_position_value(positions, price_df, date), 2),
        })

    # 计算绩效
    metrics = calc_metrics(equity)

    return {
        "equity_curve": equity,
        "daily_values": daily_values,
        "trades": trades,
        "metrics": metrics,
        "initial_capital": initial_capital,
        "final_value": round(equity.iloc[-1], 2),
        "parameters": {
            "holdings_num": holdings_num,
            "lookback_days": lookback_days,
        },
    }


def _calc_momentum(price_series, lookback_days):
    """计算动量得分（WLS加权对数回归）"""
    if len(price_series) < lookback_days + 1:
        return None, None, None

    recent = price_series[-(lookback_days + 1):]
    y = np.log(recent)
    x = np.arange(len(y))
    weights = np.linspace(1, 2, len(y))
    W = weights ** 2

    W_sum = np.sum(W)
    x_bar = np.sum(W * x) / W_sum
    y_bar = np.sum(W * y) / W_sum
    dx = x - x_bar
    dy = y - y_bar
    var_x = np.sum(W * dx ** 2)
    if var_x == 0:
        return 0, 0, 0

    slope = np.sum(W * dx * dy) / var_x
    intercept = y_bar - slope * x_bar
    annualized = math.exp(slope * 250) - 1
    y_pred = slope * x + intercept
    ss_res = np.sum(W * (y - y_pred) ** 2)
    ss_tot = np.sum(W * (y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot else 0
    score = annualized * r2

    return score, annualized, r2


def _position_value(positions, price_df, date):
    """计算持仓市值"""
    total = 0
    prices = price_df.loc[date]
    for etf, shares in positions.items():
        price = prices[etf]
        if pd.notna(price) and shares > 0:
            total += shares * price
    return total
