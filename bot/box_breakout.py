"""Ruptura de la «caja asiática» en USDJPY (reglas del PDF «Breakout USDJPY»).

Todas las horas en hora de Nueva York. Para cada noche de domingo a jueves:
1. Caja: máximo y mínimo de las velas de 19:00 a 22:55. Válida con al menos
   `min_bars` velas y `min_pips` de ancho.
2. Solo se opera si la caja es más estrecha que `median_ratio` x la mediana de
   las `median_sessions` cajas anteriores.
3. De 23:00 a 03:00: compra stop en el máximo y venta stop en el mínimo; la
   primera que entra cancela la otra (si el precio ya está fuera, a mercado).
   No se colocan órdenes con el spread por encima de `max_spread_pips`.
4. Stop fijo al otro lado de la caja. Sin take profit.
5. Cierre a las 12:00, o `news_minutes_before` minutos antes de la primera
   noticia USD fuerte del calendario.
6. Riesgo fijo por operación; la mitad si las últimas 20 suman menos de -4R.

Simulación sobre velas BID: dentro de cada vela el precio recorre
apertura -> mínimo -> máximo -> cierre (o apertura -> máximo -> mínimo -> cierre
si la vela es bajista), igual que el backtest propio del PDF. Las compras se
ejecutan al ASK (BID + spread) y las ventas al BID.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def _t(value: str) -> time:
    hours, minutes = value.split(":")
    return time(int(hours), int(minutes))


def _td(t: time) -> timedelta:
    return timedelta(hours=t.hour, minutes=t.minute)


@dataclass(frozen=True)
class BoxParams:
    box_start: time
    box_end: time
    entry_end: time
    exit_time: time
    min_box_bars: int
    min_box_pips: float
    median_ratio: float | None
    median_sessions: int
    news_exit: bool
    news_minutes_before: int
    max_spread_pips: float
    pip_size: float

    @classmethod
    def from_config(cls, cfg: dict) -> "BoxParams":
        b, e, x = cfg["box"], cfg["entries"], cfg["exits"]
        p = cls(
            box_start=_t(b["start"]), box_end=_t(b["end"]),
            entry_end=_t(e["end"]), exit_time=_t(x["exit_time"]),
            min_box_bars=int(b["min_bars"]), min_box_pips=float(b["min_pips"]),
            median_ratio=None if b["median_ratio"] is None else float(b["median_ratio"]),
            median_sessions=int(b["median_sessions"]),
            news_exit=bool(x["news_exit"]),
            news_minutes_before=int(x["news_minutes_before"]),
            max_spread_pips=float(e["max_spread_pips"]),
            pip_size=float(cfg["pip_size"]),
        )
        # La caja va por la tarde/noche; entradas y cierre caen al día siguiente.
        if not (p.box_start < p.box_end and p.entry_end < p.box_start
                and p.entry_end < p.exit_time < p.box_start):
            raise ValueError("Horario no válido: se espera caja por la noche (p. ej. "
                             "19:00-23:00) y fin de entradas y cierre al día siguiente.")
        return p


@dataclass
class BoxTrade:
    session: object          # fecha (NY) en que se forma la caja
    direction: str
    box_high: float
    box_low: float
    box_pips: float
    median_pips: float
    entry_time: pd.Timestamp
    entry: float
    stop_loss: float
    exit_time: pd.Timestamp
    exit: float
    reason: str              # "stop", "cierre_hora", "noticia", "fin_datos"
    r: float


def load_news(path: str | Path) -> np.ndarray:
    """Horas (NY) de las noticias USD fuertes, ordenadas."""
    # El archivo viene en Latin-1 (lo genera MT5); solo usamos la fecha y hora.
    lines = [ln for ln in Path(path).read_text(encoding="latin-1").splitlines()
             if ln.strip() and not ln.startswith("#")]
    stamps = pd.to_datetime([ln.split(",", 1)[0] for ln in lines], format="%Y.%m.%d %H:%M")
    return np.unique(stamps.values)


class _Session:
    """Máquina de estados de una noche: idle -> pending -> long/short -> done."""

    def __init__(self, high: float, low: float):
        self.high, self.low = high, low
        self.state = "idle"
        self.entry = self.sl = self.exit = None
        self.entry_time = self.exit_time = None

    # Niveles de disparo en precio BID para el estado actual.
    def _up_level(self, s):
        if self.state == "pending":
            return self.high - s          # ASK toca el máximo de la caja
        if self.state == "short":
            return self.sl - s            # ASK toca el stop del corto
        return None

    def _down_level(self):
        if self.state == "pending":
            return self.low               # BID toca el mínimo de la caja
        if self.state == "long":
            return self.sl                # BID toca el stop del largo
        return None

    def _fill(self, side: str, price: float, ts) -> None:
        if self.state == "pending":
            self.state = "long" if side == "up" else "short"
            self.entry, self.entry_time = price, ts
            self.sl = self.low if self.state == "long" else self.high
        else:
            self.state, self.exit, self.exit_time = "done", price, ts

    def bar(self, ts, o: float, h: float, l: float, c: float, s: float) -> None:
        # Hueco en la apertura (o precio ya fuera de la caja al activar): a mercado.
        up, down = self._up_level(s), self._down_level()
        if up is not None and o >= up:
            self._fill("up", o + s, ts)           # compra o cierre de corto, al ASK
        elif down is not None and o <= down:
            self._fill("down", o, ts)

        path = (o, l, h, c) if c >= o else (o, h, l, c)
        for a, b in zip(path, path[1:]):
            pos = a
            while self.state != "done":
                if b > pos:
                    lvl = self._up_level(s)
                    if lvl is None or not (pos < lvl <= b):
                        break
                    price = self.high if self.state == "pending" else self.sl
                    self._fill("up", price, ts)
                elif b < pos:
                    lvl = self._down_level()
                    if lvl is None or not (b <= lvl < pos):
                        break
                    price = self.low if self.state == "pending" else self.sl
                    self._fill("down", price, ts)
                else:
                    break
                pos = lvl


def run_backtest(bars: pd.DataFrame, p: BoxParams,
                 news: np.ndarray | None = None) -> list[BoxTrade]:
    """bars: velas BID con índice en hora de NY y columna `spread_pips`."""
    idx = bars.index.values
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    spr = bars["spread_pips"].to_numpy(float)
    pip = p.pip_size
    news = news if (p.news_exit and news is not None) else np.array([], dtype="datetime64[ns]")
    widths: list[float] = []
    trades: list[BoxTrade] = []
    bar_td = pd.Timedelta(np.median(np.diff(idx[:2000]))) if len(idx) > 1 else pd.Timedelta(0)

    for day in pd.DatetimeIndex(np.unique(bars.index.normalize())):
        if day.weekday() not in (6, 0, 1, 2, 3):      # domingo a jueves
            continue
        b0, b1 = day + _td(p.box_start), day + _td(p.box_end)
        i0, i1 = np.searchsorted(idx, b0.to_datetime64()), np.searchsorted(idx, b1.to_datetime64())
        if i1 - i0 < p.min_box_bars:
            continue
        hi, lo = float(h[i0:i1].max()), float(l[i0:i1].min())
        width = (hi - lo) / pip
        history = widths[-p.median_sessions:]
        widths.append(width)
        if len(history) < p.median_sessions or width < p.min_box_pips:
            continue
        med = float(np.median(history))
        if p.median_ratio is not None and not width < p.median_ratio * med:
            continue

        next_day = day + timedelta(days=1)
        entry_end = next_day + _td(p.entry_end)
        deadline, reason = next_day + _td(p.exit_time), "cierre_hora"
        k = np.searchsorted(news, b1.to_datetime64())
        if k < len(news) and news[k] < deadline.to_datetime64():
            deadline = pd.Timestamp(news[k]) - timedelta(minutes=p.news_minutes_before)
            reason = "noticia"
        if deadline <= b1:
            continue

        j0, j1 = i1, np.searchsorted(idx, deadline.to_datetime64())   # velas que empiezan antes del cierre
        sess, last = _Session(hi, lo), None
        for j in range(j0, j1):
            ts = pd.Timestamp(idx[j])
            if sess.state in ("idle", "pending") and ts >= entry_end:
                break
            if sess.state == "idle":
                if spr[j] > p.max_spread_pips:
                    continue
                sess.state = "pending"
            sess.bar(ts, o[j], h[j], l[j], c[j], spr[j] * pip)
            last = j
            if sess.state == "done":
                break

        if sess.entry is None:
            continue
        if sess.state == "done":
            why = "stop"
        else:                                   # cierre por hora o por noticia
            s = spr[last] * pip
            sess.exit = c[last] if sess.state == "long" else c[last] + s
            sess.exit_time = pd.Timestamp(idx[last]) + bar_td   # cierre de la última vela
            why = "fin_datos" if sess.exit_time < deadline and last == len(idx) - 1 else reason
        long_ = sess.entry > sess.sl
        risk = abs(sess.entry - sess.sl)
        r = ((sess.exit - sess.entry) if long_ else (sess.entry - sess.exit)) / risk
        trades.append(BoxTrade(day.date(), "buy" if long_ else "sell", hi, lo, width, med,
                               sess.entry_time, float(sess.entry), sess.sl,
                               sess.exit_time, float(sess.exit), why, float(r)))
    return trades


def summarize(trades: list[BoxTrade], initial_balance: float, risk_percent: float,
              brake_window: int = 20, brake_threshold_r: float = -4.0) -> dict:
    if not trades:
        return {"operaciones": 0}
    rs = np.array([t.r for t in trades])
    equity, peak, max_dd, braked, history = initial_balance, initial_balance, 0.0, 0, []
    for r in rs:
        risk = risk_percent
        if history and sum(history[-brake_window:]) < brake_threshold_r:
            risk, braked = risk_percent / 2, braked + 1
        equity *= 1 + r * risk / 100
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
        history.append(r)
    cum = np.cumsum(rs)
    dd_r = float((np.maximum.accumulate(np.concatenate([[0], cum]))[1:] - cum).max())
    streak = worst = 0
    for r in rs:
        streak = streak + 1 if r < 0 else 0
        worst = max(worst, streak)
    wins, losses = rs[rs > 0], rs[rs < 0]
    by_year = pd.Series(rs, index=[pd.Timestamp(t.session).year for t in trades]).groupby(level=0).sum()
    return {
        "operaciones": len(rs),
        "acierto_%": round(100 * len(wins) / len(rs), 1),
        "profit_factor": round(wins.sum() / -losses.sum(), 2) if len(losses) else float("inf"),
        "R_por_operacion": round(rs.mean(), 3),
        "R_total": round(rs.sum(), 1),
        "ganadora_media_R": round(wins.mean(), 2) if len(wins) else 0,
        "perdedora_media_R": round(losses.mean(), 2) if len(losses) else 0,
        "mayor_operacion_R": round(rs.max(), 2),
        "caida_max_R": round(-dd_r, 1),
        "peor_racha": worst,
        "caida_max_%": round(100 * max_dd, 2),
        "balance_final": round(equity, 2),
        "ops_con_freno": braked,
        "cierres": pd.Series([t.reason for t in trades]).value_counts().to_dict(),
        "compras/ventas": f"{sum(t.direction == 'buy' for t in trades)}/"
                          f"{sum(t.direction == 'sell' for t in trades)}",
        "R_por_año": {int(y): round(v, 1) for y, v in by_year.items()},
    }


def trades_frame(trades: list[BoxTrade]) -> pd.DataFrame:
    return pd.DataFrame([asdict(t) for t in trades])
