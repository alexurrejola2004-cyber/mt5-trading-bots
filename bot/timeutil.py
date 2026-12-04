"""Conversión de la hora del servidor de MT5 a UTC.

MT5 entrega las velas en la hora del servidor del bróker. La mayoría usa
"ny_close": UTC+2 en invierno y UTC+3 cuando EE. UU. está en horario de verano,
así el día de trading cierra a las 17:00 de Nueva York. También se acepta un
desfase fijo en horas (por ejemplo 0, 2 o 3).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def _nth_sunday(year: int, month: int, n: int) -> datetime:
    first = datetime(year, month, 1)
    return first + timedelta(days=(6 - first.weekday()) % 7 + 7 * (n - 1))


def us_dst_bounds_utc(year: int) -> tuple[datetime, datetime]:
    """Inicio y fin (UTC) del horario de verano de EE. UU."""
    start = _nth_sunday(year, 3, 2) + timedelta(hours=7)   # 02:00 EST
    end = _nth_sunday(year, 11, 1) + timedelta(hours=6)    # 02:00 EDT
    return start, end


def offset_hours(utc_dt: datetime, setting) -> int:
    if setting == "ny_close":
        start, end = us_dst_bounds_utc(utc_dt.year)
        return 3 if start <= utc_dt < end else 2
    return int(setting)


def _us_dst_mask(utc_idx: pd.DatetimeIndex) -> np.ndarray:
    dst = np.zeros(len(utc_idx), dtype=bool)
    for year in np.unique(utc_idx.year):
        start, end = us_dst_bounds_utc(int(year))
        dst |= np.asarray((utc_idx >= start) & (utc_idx < end))
    return dst


def server_index_to_utc(idx: pd.DatetimeIndex, setting) -> pd.DatetimeIndex:
    if setting != "ny_close":
        return idx - pd.Timedelta(hours=int(setting))
    dst = _us_dst_mask(idx - pd.Timedelta(hours=2))
    return idx - pd.to_timedelta(np.where(dst, 3, 2), unit="h")


def utc_index_to_ny(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """UTC -> hora de Nueva York (UTC-5 en invierno, UTC-4 en verano)."""
    return idx - pd.to_timedelta(np.where(_us_dst_mask(idx), 4, 5), unit="h")
