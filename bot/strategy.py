"""Estrategia: ruptura del rango de la sesión asiática.

Reglas (todas las horas en UTC):
1. Rango: máximo y mínimo de las velas entre range_start y range_end.
2. El rango debe medir entre min_range_pips y max_range_pips.
3. Dentro de la ventana trade_start-trade_end, la PRIMERA vela que cierra
   por encima del máximo + buffer da compra; por debajo del mínimo - buffer, venta.
4. Stop: lado opuesto del rango ("opposite") o mitad del rango ("mid").
5. Take profit: rr veces el riesgo. Una operación por día.
6. Toda posición abierta se cierra a close_time.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Optional

import pandas as pd


def _parse_time(value: str) -> time:
    hours, minutes = value.split(":")
    return time(int(hours), int(minutes))


@dataclass(frozen=True)
class StrategyParams:
    range_start: time
    range_end: time
    trade_start: time
    trade_end: time
    close_time: time
    min_range_pips: float
    max_range_pips: float
    buffer_pips: float
    sl_mode: str
    rr: float
    pip_size: float

    @classmethod
    def from_config(cls, cfg: dict) -> "StrategyParams":
        s, f, e = cfg["session"], cfg["filters"], cfg["exits"]
        params = cls(
            range_start=_parse_time(s["range_start"]),
            range_end=_parse_time(s["range_end"]),
            trade_start=_parse_time(s["trade_start"]),
            trade_end=_parse_time(s["trade_end"]),
            close_time=_parse_time(s["close_time"]),
            min_range_pips=float(f["min_range_pips"]),
            max_range_pips=float(f["max_range_pips"]),
            buffer_pips=float(f["buffer_pips"]),
            sl_mode=e["sl_mode"],
            rr=float(e["rr"]),
            pip_size=float(cfg["pip_size"]),
        )
        if params.sl_mode not in ("opposite", "mid"):
            raise ValueError("exits.sl_mode debe ser 'opposite' o 'mid'")
        if not (params.range_start < params.range_end <= params.trade_start
                < params.trade_end <= params.close_time):
            raise ValueError(
                "Las horas deben cumplir: range_start < range_end <= trade_start "
                "< trade_end <= close_time (todas en UTC, dentro del mismo día)"
            )
        if params.rr <= 0:
            raise ValueError("exits.rr debe ser mayor que 0")
        return params


@dataclass(frozen=True)
class SessionRange:
    high: float
    low: float

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2

    def size_pips(self, pip_size: float) -> float:
        return (self.high - self.low) / pip_size


@dataclass(frozen=True)
class Signal:
    direction: str            # "buy" o "sell"
    bar_time: pd.Timestamp    # apertura (UTC) de la vela que cerró fuera del rango
    close: float
    stop_loss: float
    range: SessionRange


def session_range(day_bars: pd.DataFrame, p: StrategyParams) -> Optional[SessionRange]:
    """Rango asiático de un día. day_bars: velas de UN día con índice UTC."""
    t = day_bars.index.time
    mask = (t >= p.range_start) & (t < p.range_end)
    if not mask.any():
        return None
    r = day_bars.loc[mask]
    return SessionRange(high=float(r["high"].max()), low=float(r["low"].min()))


def range_ok(rng: SessionRange, p: StrategyParams) -> bool:
    return p.min_range_pips <= rng.size_pips(p.pip_size) <= p.max_range_pips


def in_trade_window(ts: pd.Timestamp, p: StrategyParams) -> bool:
    return p.trade_start <= ts.time() < p.trade_end


def breakout_signal(rng: SessionRange, bar_time: pd.Timestamp, close: float,
                    p: StrategyParams) -> Optional[Signal]:
    buffer = p.buffer_pips * p.pip_size
    if close > rng.high + buffer:
        sl = rng.low if p.sl_mode == "opposite" else rng.mid
        return Signal("buy", bar_time, close, sl, rng)
    if close < rng.low - buffer:
        sl = rng.high if p.sl_mode == "opposite" else rng.mid
        return Signal("sell", bar_time, close, sl, rng)
    return None


def first_signal_of_day(day_bars: pd.DataFrame, p: StrategyParams) -> Optional[Signal]:
    """Primera ruptura válida del día (o None)."""
    rng = session_range(day_bars, p)
    if rng is None or not range_ok(rng, p):
        return None
    for ts, close in day_bars["close"].items():
        if in_trade_window(ts, p):
            sig = breakout_signal(rng, ts, float(close), p)
            if sig is not None:
                return sig
    return None


def take_profit(direction: str, entry: float, stop_loss: float, rr: float) -> float:
    risk = abs(entry - stop_loss)
    return entry + rr * risk if direction == "buy" else entry - rr * risk
