import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bot.box_breakout import BoxParams, load_news, run_backtest, summarize
from bot.timeutil import utc_index_to_ny

ROOT = Path(__file__).parent.parent
CFG = json.loads((ROOT / "config_usdjpy.json").read_text(encoding="utf-8"))
CFG["box"]["median_ratio"] = 1.0
P = replace(BoxParams.from_config(CFG), median_sessions=2)


def session(day, high=150.15, low=149.85, overrides=(), from_price=None):
    """Velas M5 (hora NY) de `day` 19:00 a las 13:00 del día siguiente, planas en 150.00.

    La caja queda en [low, high]. from_price=(hora, precio): desde esa hora del día
    siguiente todas las velas quedan planas en `precio`.
    """
    start = pd.Timestamp(f"{day} 19:00")
    idx = pd.date_range(start, start + pd.Timedelta(hours=18), freq="5min", inclusive="left")
    df = pd.DataFrame({"open": 150.0, "high": 150.02, "low": 149.98, "close": 150.0}, index=idx)
    df.loc[start + pd.Timedelta(hours=1), "high"] = high
    df.loc[start + pd.Timedelta(hours=2), "low"] = low
    nxt = (start + pd.Timedelta(days=1)).date()
    if from_price:
        t, price = from_price
        df.loc[df.index >= pd.Timestamp(f"{nxt} {t}") if t < "19:00" else
               df.index >= pd.Timestamp(f"{day} {t}"), ["open", "high", "low", "close"]] = price
    for ts, ohlc in overrides:
        df.loc[pd.Timestamp(ts), ["open", "high", "low", "close"]] = ohlc
    df["spread_pips"] = 0.0
    return df


def bars_with(test_session):
    """Dos noches de 30 pips (para la mediana) y luego la noche de prueba (2026-03-03)."""
    return pd.concat([session("2026-03-01"), session("2026-03-02"), test_session])


def test_buy_stop_then_close_at_noon():
    s = session("2026-03-03", 150.10, 149.90,
                overrides=[("2026-03-03 23:30", (150.00, 150.15, 149.99, 150.12))],
                from_price=("23:35", 150.20))
    s.loc["2026-03-03 23:30", ["open", "high", "low", "close"]] = (150.00, 150.15, 149.99, 150.12)
    [t] = run_backtest(bars_with(s), P)
    assert t.direction == "buy" and t.entry == pytest.approx(150.10)
    assert t.stop_loss == pytest.approx(149.90)
    assert t.reason == "cierre_hora" and t.exit_time == pd.Timestamp("2026-03-04 12:00")
    assert t.r == pytest.approx(0.5)


def test_oco_and_stop_in_same_bar():
    s = session("2026-03-03", 150.10, 149.90,
                overrides=[("2026-03-03 23:30", (150.00, 150.12, 149.85, 149.95))])
    [t] = run_backtest(bars_with(s), P)
    assert t.direction == "buy" and t.reason == "stop" and t.r == pytest.approx(-1.0)


def test_box_wider_than_median_is_skipped():
    s = session("2026-03-03", 150.20, 149.80,
                overrides=[("2026-03-03 23:30", (150.00, 150.30, 149.99, 150.25))])
    assert run_backtest(bars_with(s), P) == []


def test_no_breakout_before_entry_end_means_no_trade():
    s = session("2026-03-03", 150.10, 149.90,
                overrides=[("2026-03-04 03:00", (150.00, 150.30, 149.99, 150.25))])
    assert run_backtest(bars_with(s), P) == []


def test_market_entry_when_already_outside_box():
    s = session("2026-03-03", 150.10, 149.90, from_price=("23:00", 150.20))
    [t] = run_backtest(bars_with(s), P)
    assert t.direction == "buy" and t.entry == pytest.approx(150.20)
    assert t.entry_time == pd.Timestamp("2026-03-03 23:00")


def test_sell_with_spread_exits_at_ask():
    s = session("2026-03-03", 150.10, 149.90, from_price=("23:30", 149.80))
    bars = bars_with(s)
    bars["spread_pips"] = 1.0
    [t] = run_backtest(bars, P)
    # venta al BID 149.80 (hueco), cierre al ASK 149.81; riesgo 150.10 - 149.80
    assert t.direction == "sell" and t.entry == pytest.approx(149.80)
    assert t.exit == pytest.approx(149.81)
    assert t.r == pytest.approx(-0.01 / 0.30)


def test_wide_spread_delays_orders():
    s = session("2026-03-03", 150.10, 149.90,
                overrides=[("2026-03-03 23:00", (150.00, 150.15, 149.99, 150.00))])
    bars = bars_with(s)
    bars.loc["2026-03-03 23:00", "spread_pips"] = 5.0   # por encima de 3: no se colocan órdenes
    assert run_backtest(bars, P) == []


def test_news_exit_one_minute_before():
    s = session("2026-03-03", 150.10, 149.90, from_price=("23:30", 150.20))
    news = np.array(["2026-03-04T08:30"], dtype="datetime64[ns]")
    [t] = run_backtest(bars_with(s), P, news)
    assert t.reason == "noticia" and t.exit_time == pd.Timestamp("2026-03-04 08:30")


def test_risk_brake_halves_risk():
    tr = lambda r: SimpleNamespace(r=r, reason="stop", direction="buy", session="2026-03-03")
    s = summarize([tr(-5.0), tr(1.0)], 10000, 1.0)
    # 10.000 * 0,95 = 9.500; luego +1R al 0,5 % -> 9.547,50
    assert s["balance_final"] == pytest.approx(9547.5)
    assert s["ops_con_freno"] == 1


def test_utc_to_new_york():
    idx = pd.DatetimeIndex(["2026-01-15 12:00", "2026-07-15 12:00"])
    assert list(utc_index_to_ny(idx)) == [pd.Timestamp("2026-01-15 07:00"),
                                          pd.Timestamp("2026-07-15 08:00")]


def test_news_calendar_loads():
    news = load_news(ROOT / "data" / "breakout_usd_events.csv")
    assert len(news) > 1000
    assert pd.Timestamp(news[0]) == pd.Timestamp("2015-01-02 10:00")
