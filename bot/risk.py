"""Cálculo del tamaño de posición según el riesgo por operación."""

from __future__ import annotations

import math


def lot_size(balance: float, risk_percent: float, sl_distance: float,
             tick_size: float, tick_value: float,
             volume_min: float, volume_step: float, volume_max: float) -> float:
    """Lotes para perder como máximo `risk_percent`% del balance si salta el stop.

    Redondea siempre hacia abajo al paso de volumen del bróker. Si ni el lote
    mínimo cabe dentro del riesgo, devuelve 0 (no se opera; nunca se sube el riesgo).
    """
    if min(balance, risk_percent, sl_distance, tick_size, tick_value, volume_step) <= 0:
        return 0.0
    risk_money = balance * risk_percent / 100
    loss_per_lot = sl_distance / tick_size * tick_value
    steps = math.floor(risk_money / loss_per_lot / volume_step + 1e-9)
    lots = min(steps * volume_step, volume_max)
    if lots < volume_min - 1e-12:
        return 0.0
    decimals = max(0, -math.floor(math.log10(volume_step)))
    return round(lots, decimals)
