"""
绩效指标计算
"""

import numpy as np
import pandas as pd


def calc_metrics(equity_curve: pd.Series) -> dict:
    """计算回测绩效指标"""
    if len(equity_curve) < 2:
        return {"error": "数据不足"}

    total_ret = equity_curve.iloc[-1] / equity_curve.iloc[0] - 1

    # 年化收益
    days = len(equity_curve)
    years = days / 245
    annual_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0

    # 最大回撤
    peak = equity_curve.expanding().max()
    drawdown = (equity_curve - peak) / peak
    max_dd = drawdown.min()

    # 夏普比率
    daily_ret = equity_curve.pct_change().dropna()
    if len(daily_ret) > 0:
        sharpe = np.sqrt(245) * daily_ret.mean() / (daily_ret.std() + 1e-10)
    else:
        sharpe = 0

    # 胜率
    trades_info = _extract_trades(equity_curve)
    win_rate = trades_info.get("win_rate", 0)
    total_trades = trades_info.get("total", 0)

    # 盈亏比
    profit_factor = trades_info.get("profit_factor", 0)

    # 月度收益
    monthly = _calc_monthly(equity_curve)

    return {
        "total_return": round(total_ret, 6),
        "total_return_pct": round(total_ret * 100, 2),
        "annual_return": round(annual_ret, 6),
        "annual_return_pct": round(annual_ret * 100, 2),
        "max_drawdown": round(max_dd, 6),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "sharpe": round(sharpe, 4),
        "win_rate": round(win_rate, 4),
        "win_rate_pct": round(win_rate * 100, 2),
        "total_trades": total_trades,
        "profit_factor": round(profit_factor, 4),
        "monthly_returns": monthly,
    }


def _extract_trades(equity: pd.Series) -> dict:
    """从权益曲线提取交易统计"""
    # 统计每日收益的正负比例作为近似胜率
    daily_ret = equity.pct_change().dropna()
    wins = (daily_ret > 0).sum()
    total = len(daily_ret)
    win_rate = wins / total if total > 0 else 0

    # 盈亏比
    avg_win = daily_ret[daily_ret > 0].mean() if (daily_ret > 0).any() else 0
    avg_loss = abs(daily_ret[daily_ret < 0].mean()) if (daily_ret < 0).any() else 1
    profit_factor = avg_win / avg_loss if avg_loss > 0 else 0

    return {"win_rate": win_rate, "total": total, "profit_factor": profit_factor}


def _calc_monthly(equity: pd.Series) -> list[dict]:
    """计算月度收益"""
    if not isinstance(equity.index, pd.DatetimeIndex):
        return []

    monthly = equity.resample("ME").ffill()
    monthly_ret = monthly.pct_change().dropna()
    return [
        {"month": str(idx)[:7], "return": round(val * 100, 2)}
        for idx, val in monthly_ret.items()
    ]
