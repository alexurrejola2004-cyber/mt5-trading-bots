"""Backtest de la estrategia sobre velas BID con índice UTC.

Supuestos (conservadores):
- Entrada a la apertura de la vela siguiente a la señal, pagando el spread.
- Si en una misma vela se tocan SL y TP, cuenta como SL.
- Los gaps que saltan el stop/objetivo se ejecutan a la apertura.
- Sin comisiones ni swap (añádelos al spread si tu bróker cobra comisión).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from .strategy import Signal, StrategyParams, first_signal_of_day, take_profit


@dataclass
class Trade:
    day: object
    direction: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry: float
    stop_loss: float
    take_profit: float
    exit_time: pd.Timestamp
    exit: float
    reason: str
    r: float
    range_pips: float


def simulate(bars: pd.DataFrame, p: StrategyParams, spread_pips: float) -> list[Trade]:
    spread = spread_pips * p.pip_size
    trades: list[Trade] = []
    for day, day_bars in bars.groupby(bars.index.date):
        sig = first_signal_of_day(day_bars, p)
        if sig is None:
            continue
        pos = day_bars.index.get_loc(sig.bar_time)
        after = day_bars.iloc[pos + 1:]
        if after.empty or after.index[0].time() >= p.close_time:
            continue
        trade = _run_trade(day, sig, after, p, spread)
        if trade is not None:
            trades.append(trade)
    return trades


def _run_trade(day, sig: Signal, after: pd.DataFrame, p: StrategyParams,
               spread: float) -> Trade | None:
    buy = sig.direction == "buy"
    entry_time = after.index[0]
    first_open = float(after["open"].iloc[0])
    entry = first_open + spread if buy else first_open
    sl = sig.stop_loss
    risk = (entry - sl) if buy else (sl - entry)
    if risk <= 0:
        return None
    tp = take_profit(sig.direction, entry, sl, p.rr)

    exit_price = exit_time = reason = None
    for ts, o, h, l in zip(after.index, after["open"], after["high"], after["low"]):
        if ts.time() >= p.close_time:
            exit_price, exit_time, reason = (o if buy else o + spread), ts, "close_time"
            break
        if buy:   # largos salen al BID
            if l <= sl:
                exit_price, reason = min(o, sl), "sl"
            elif h >= tp:
                exit_price, reason = max(o, tp), "tp"
        else:     # cortos salen al ASK = BID + spread
            if h + spread >= sl:
                exit_price, reason = max(o + spread, sl), "sl"
            elif l + spread <= tp:
                exit_price, reason = min(o + spread, tp), "tp"
        if reason:
            exit_time = ts
            break

    if exit_price is None:
        last = after.iloc[-1]
        exit_price = float(last["close"]) + (0 if buy else spread)
        exit_time, reason = after.index[-1], "end_of_data"

    r = (exit_price - entry) / risk if buy else (entry - exit_price) / risk
    return Trade(day, sig.direction, sig.bar_time, entry_time, entry, sl, tp,
                 exit_time, float(exit_price), reason, float(r),
                 sig.range.size_pips(p.pip_size))


def summarize(trades: list[Trade], initial_balance: float, risk_percent: float) -> dict:
    if not trades:
        return {"trades": 0}
    rs = pd.Series([t.r for t in trades])
    equity = initial_balance * (1 + rs * risk_percent / 100).cumprod()
    peak = equity.cummax().clip(lower=initial_balance)
    gains, losses = rs[rs > 0].sum(), -rs[rs < 0].sum()
    return {
        "trades": len(rs),
        "win_rate_%": round(100 * (rs > 0).mean(), 1),
        "avg_R": round(rs.mean(), 3),
        "total_R": round(rs.sum(), 2),
        "profit_factor": round(gains / losses, 2) if losses > 0 else float("inf"),
        "max_drawdown_%": round(100 * ((peak - equity) / peak).max(), 2),
        "final_balance": round(float(equity.iloc[-1]), 2),
        "exits": pd.Series([t.reason for t in trades]).value_counts().to_dict(),
    }


def trades_frame(trades: list[Trade]) -> pd.DataFrame:
    return pd.DataFrame([asdict(t) for t in trades])
