"""Envoltorio fino sobre la librería MetaTrader5."""

from __future__ import annotations

import time as _time
from datetime import datetime, timedelta

import MetaTrader5 as mt5
import pandas as pd

from .timeutil import server_index_to_utc

TIMEFRAMES = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
}


class MT5Error(RuntimeError):
    pass


def connect(terminal_path: str | None = None) -> None:
    ok = mt5.initialize(terminal_path) if terminal_path else mt5.initialize()
    if not ok:
        raise MT5Error(f"No se pudo conectar a MetaTrader 5: {mt5.last_error()}. "
                       "Abre el terminal e inicia sesión en tu cuenta.")


def shutdown() -> None:
    mt5.shutdown()


def ensure_symbol(symbol: str):
    info = mt5.symbol_info(symbol)
    if info is None:
        raise MT5Error(f"El símbolo {symbol} no existe en este bróker "
                       "(¿lleva sufijo, p. ej. EURUSD.r o EURUSDm?).")
    if not info.visible and not mt5.symbol_select(symbol, True):
        raise MT5Error(f"No se pudo activar {symbol} en la Observación del mercado.")
    return mt5.symbol_info(symbol)


def check_account(allow_live: bool):
    acc = mt5.account_info()
    if acc is None:
        raise MT5Error("No hay ninguna cuenta iniciada en el terminal MT5.")
    is_demo = acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
    if not is_demo and not allow_live:
        raise MT5Error("La cuenta conectada NO es demo. El bot se detiene. "
                       "Para cuenta real pon live.allow_live_account = true en config.json.")
    return acc, is_demo


def detect_offset_hours(symbol: str) -> int | None:
    """Desfase servidor-UTC a partir del último tick (solo fiable con mercado abierto)."""
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return None
    diff = tick.time - _time.time()
    hours = round(diff / 3600)
    if abs(diff - hours * 3600) > 120:   # tick antiguo: mercado cerrado
        return None
    return hours


def resolve_offset(setting, symbol: str):
    if setting != "auto":
        return setting
    hours = detect_offset_hours(symbol)
    if hours is None:
        raise MT5Error("No pude detectar la hora del servidor (¿mercado cerrado?). "
                       "Pon server_utc_offset en config.json ('ny_close' o un número).")
    return hours


def get_rates_utc(symbol: str, timeframe: str, count: int, offset_setting) -> pd.DataFrame:
    rates = mt5.copy_rates_from_pos(symbol, TIMEFRAMES[timeframe], 0, count)
    # Si se piden más velas de las que guarda el terminal ("Máx. barras en el
    # gráfico"), MT5 responde "Invalid params": se reintenta con menos.
    while (rates is None or len(rates) == 0) and count > 1000:
        count //= 2
        rates = mt5.copy_rates_from_pos(symbol, TIMEFRAMES[timeframe], 0, count)
    if rates is None or len(rates) == 0:
        raise MT5Error(f"Sin datos de {symbol} {timeframe}: {mt5.last_error()}")
    df = pd.DataFrame(rates)
    server_idx = pd.DatetimeIndex(pd.to_datetime(df["time"], unit="s"))
    df.index = server_index_to_utc(server_idx, offset_setting)
    df.index.name = "time"
    return df[["open", "high", "low", "close", "tick_volume", "spread"]]


def positions(symbol: str, magic: int) -> list:
    return [p for p in (mt5.positions_get(symbol=symbol) or []) if p.magic == magic]


def entries_since(symbol: str, magic: int, since_utc: datetime, offset_setting) -> int:
    """Número de entradas del bot desde `since_utc` (para limitar a 1 por día)."""
    deals = mt5.history_deals_get(since_utc - timedelta(days=2),
                                  datetime.now() + timedelta(days=2)) or []
    count = 0
    for d in deals:
        if d.symbol != symbol or d.magic != magic or d.entry != mt5.DEAL_ENTRY_IN:
            continue
        server_t = pd.DatetimeIndex([pd.to_datetime(d.time, unit="s")])
        if server_index_to_utc(server_t, offset_setting)[0] >= since_utc:
            count += 1
    return count


def _filling(info) -> int:
    if info.filling_mode & 1:
        return mt5.ORDER_FILLING_FOK
    if info.filling_mode & 2:
        return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN


def send_market(symbol: str, direction: str, lots: float, sl: float, tp: float,
                magic: int, deviation: int, comment: str = "asia_breakout"):
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    buy = direction == "buy"
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lots,
        "type": mt5.ORDER_TYPE_BUY if buy else mt5.ORDER_TYPE_SELL,
        "price": tick.ask if buy else tick.bid,
        "sl": round(sl, info.digits),
        "tp": round(tp, info.digits),
        "deviation": deviation,
        "magic": magic,
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": _filling(info),
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        detail = mt5.last_error() if result is None else f"{result.retcode} {result.comment}"
        raise MT5Error(f"Orden rechazada: {detail}")
    return result


def close_position(pos, deviation: int):
    info = mt5.symbol_info(pos.symbol)
    tick = mt5.symbol_info_tick(pos.symbol)
    is_buy = pos.type == mt5.POSITION_TYPE_BUY
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": pos.symbol,
        "volume": pos.volume,
        "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
        "position": pos.ticket,
        "price": tick.bid if is_buy else tick.ask,
        "deviation": deviation,
        "magic": pos.magic,
        "comment": "cierre_horario",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": _filling(info),
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        detail = mt5.last_error() if result is None else f"{result.retcode} {result.comment}"
        raise MT5Error(f"No se pudo cerrar la posición {pos.ticket}: {detail}")
    return result
