"""Bot en vivo: ruptura del rango asiático en MetaTrader 5.

Uso:
    py live.py            # bucle continuo
    py live.py --once     # una sola comprobación (para probar)

Por defecto live.dry_run = true: solo registra lo que haría, sin enviar órdenes.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from bot import load_config
from bot import mt5_client as mt
from bot.risk import lot_size
from bot.strategy import (StrategyParams, first_signal_of_day, range_ok,
                          session_range, take_profit)

log = logging.getLogger("bot")


def setup_logging() -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler("logs/bot.log", encoding="utf-8")],
    )


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Bot:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.p = StrategyParams.from_config(cfg)
        self.symbol = cfg["symbol"]
        self.tf = cfg["timeframe"]
        self.magic = int(cfg["magic"])
        self.live = cfg["live"]
        self.risk_percent = float(cfg["risk"]["risk_percent"])
        self.offset = None
        self.last_bar: pd.Timestamp | None = None
        self.last_heartbeat: datetime | None = None

    def start(self) -> None:
        mt.connect(self.live.get("terminal_path"))
        acc, is_demo = mt.check_account(bool(self.live["allow_live_account"]))
        mt.ensure_symbol(self.symbol)
        self.offset = mt.resolve_offset(self.cfg["server_utc_offset"], self.symbol)
        detected = mt.detect_offset_hours(self.symbol)
        log.info("Cuenta %s (%s) | balance %.2f %s | %s %s | dry_run=%s",
                 acc.login, "DEMO" if is_demo else "REAL", acc.balance, acc.currency,
                 self.symbol, self.tf, self.live["dry_run"])
        if detected is not None and self.offset != "auto":
            from bot.timeutil import offset_hours
            expected = offset_hours(utc_now(), self.offset)
            if expected != detected:
                log.warning("server_utc_offset=%s implica UTC+%d pero el servidor parece "
                            "UTC+%d. Revisa config.json.", self.offset, expected, detected)

    def tick(self) -> None:
        now = utc_now()
        self.close_if_session_over(now)

        rates = mt.get_rates_utc(self.symbol, self.tf, 500, self.offset)
        closed = rates.iloc[:-1]          # la última vela todavía se está formando
        self.heartbeat(now, rates)
        latest = closed.index[-1]
        if latest == self.last_bar:
            return
        self.last_bar = latest

        day_bars = closed[closed.index.date == latest.date()]
        sig = first_signal_of_day(day_bars, self.p)
        if sig is None or sig.bar_time != latest:
            return

        log.info("Señal %s | vela %s cierre %.5f | rango %.5f-%.5f (%.1f pips)",
                 sig.direction.upper(), sig.bar_time, sig.close, sig.range.low,
                 sig.range.high, sig.range.size_pips(self.p.pip_size))

        day_start = datetime.combine(latest.date(), datetime.min.time())
        if mt.positions(self.symbol, self.magic) or \
                mt.entries_since(self.symbol, self.magic, day_start, self.offset) > 0:
            log.info("Ya hay una operación hoy; se ignora la señal.")
            return
        self.enter(sig)

    def heartbeat(self, now: datetime, rates: pd.DataFrame) -> None:
        """Mensaje de estado cada `heartbeat_minutes` para saber que el bot sigue vivo."""
        every = float(self.live.get("heartbeat_minutes", 30))
        if every <= 0 or (self.last_heartbeat is not None and
                          (now - self.last_heartbeat).total_seconds() < every * 60):
            return
        self.last_heartbeat = now
        p, t = self.p, now.time()
        today = rates[rates.index.date == now.date()]
        rng = session_range(today, p)
        rng_txt = (f"rango {rng.low:.5f}-{rng.high:.5f} ({rng.size_pips(p.pip_size):.1f} pips)"
                   if rng else "sin rango todavía")

        if t < p.range_end:
            phase = f"formando rango asiático hasta las {p.range_end:%H:%M} UTC, {rng_txt}"
        elif t < p.trade_start:
            phase = f"{rng_txt}; la ventana abre a las {p.trade_start:%H:%M} UTC"
        elif t < p.trade_end:
            day_start = datetime.combine(now.date(), datetime.min.time())
            if mt.entries_since(self.symbol, self.magic, day_start, self.offset) > 0:
                phase = f"{rng_txt}; operación de hoy ya hecha"
            elif rng is None or not range_ok(rng, p):
                phase = (f"{rng_txt}; fuera del filtro {p.min_range_pips:g}-"
                         f"{p.max_range_pips:g} pips, hoy no se opera")
            else:
                phase = (f"{rng_txt}; esperando ruptura hasta las "
                         f"{p.trade_end:%H:%M} UTC")
        else:
            phase = f"ventana cerrada; la próxima abre a las {p.trade_start:%H:%M} UTC"

        pos = mt.positions(self.symbol, self.magic)
        pos_txt = (f"{len(pos)} posición(es), flotante {sum(x.profit for x in pos):+.2f}"
                   if pos else "sin posiciones")
        log.info("Estado %s %.5f | %s | %s", self.symbol, float(rates["close"].iloc[-1]),
                 phase, pos_txt)

    def enter(self, sig) -> None:
        info = mt.ensure_symbol(self.symbol)
        tick = mt.mt5.symbol_info_tick(self.symbol)
        acc = mt.mt5.account_info()
        entry = tick.ask if sig.direction == "buy" else tick.bid
        sl = sig.stop_loss
        tp = take_profit(sig.direction, entry, sl, self.p.rr)
        sl_dist = (entry - sl) if sig.direction == "buy" else (sl - entry)
        min_dist = info.trade_stops_level * info.point
        if sl_dist <= max(min_dist, 0):
            log.warning("Stop demasiado cerca del precio (%.5f); no se opera.", sl_dist)
            return

        lots = lot_size(acc.balance, self.risk_percent, sl_dist, info.trade_tick_size,
                        info.trade_tick_value, info.volume_min, info.volume_step,
                        info.volume_max)
        if lots <= 0:
            log.warning("Ni el lote mínimo cabe en el riesgo de %.2f%%; no se opera.",
                        self.risk_percent)
            return

        risk_money = sl_dist / info.trade_tick_size * info.trade_tick_value * lots
        log.info("%s %.2f lotes @ %.5f | SL %.5f | TP %.5f | riesgo ~%.2f %s",
                 sig.direction.upper(), lots, entry, sl, tp, risk_money, acc.currency)
        if self.live["dry_run"]:
            log.info("[dry_run] Orden NO enviada.")
            return
        result = mt.send_market(self.symbol, sig.direction, lots, sl, tp, self.magic,
                                int(self.live["deviation_points"]))
        log.info("Orden ejecutada: ticket %s precio %.5f", result.order, result.price)

    def close_if_session_over(self, now: datetime) -> None:
        if now.time() < self.p.close_time:
            return
        for pos in mt.positions(self.symbol, self.magic):
            if self.live["dry_run"]:
                log.info("[dry_run] Cerraría la posición %s por horario.", pos.ticket)
                continue
            mt.close_position(pos, int(self.live["deviation_points"]))
            log.info("Posición %s cerrada por horario (%s UTC).", pos.ticket,
                     self.p.close_time)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--once", action="store_true", help="una sola comprobación")
    args = parser.parse_args()

    setup_logging()
    bot = Bot(load_config(args.config))
    try:
        bot.start()
        while True:
            try:
                bot.tick()
            except mt.MT5Error as exc:
                log.error("%s", exc)
            if args.once:
                break
            time.sleep(float(bot.live["poll_seconds"]))
    except KeyboardInterrupt:
        log.info("Bot detenido por el usuario.")
    finally:
        mt.shutdown()


if __name__ == "__main__":
    main()
