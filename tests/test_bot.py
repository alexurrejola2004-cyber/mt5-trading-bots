import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from bot.risk import lot_size
from bot.simulator import simulate, summarize
from bot.strategy import StrategyParams, first_signal_of_day, take_profit
from bot.timeutil import offset_hours, server_index_to_utc

CFG = json.loads((Path(__file__).parent.parent / "config.json").read_text(encoding="utf-8"))
CFG["exits"].update(sl_mode="opposite", rr=1.5)   # tests independientes de config.json
P = StrategyParams.from_config(CFG)


def make_day(day="2026-03-04", breakout=None, after=None):
    """Día M5 con rango asiático 1.1000-1.1020 (20 pips).

    breakout: (hora, cierre) de la vela que rompe.
    after: lista de (hora, open, high, low, close) para velas posteriores.
    """
    idx = pd.date_range(f"{day} 00:00", f"{day} 21:00", freq="5min")
    df = pd.DataFrame({"open": 1.1010, "high": 1.1015, "low": 1.1005, "close": 1.1010},
                      index=idx)
    df.loc[f"{day} 02:00", ["high"]] = 1.1020
    df.loc[f"{day} 04:00", ["low"]] = 1.1000
    if breakout:
        t, close = breakout
        df.loc[f"{day} {t}", ["high", "close"]] = [max(close, 1.1015), close]
    for t, o, h, l, c in after or []:
        df.loc[f"{day} {t}", ["open", "high", "low", "close"]] = [o, h, l, c]
    return df


def test_no_signal_inside_range():
    assert first_signal_of_day(make_day(), P) is None


def test_buy_signal_on_close_above_range_plus_buffer():
    sig = first_signal_of_day(make_day(breakout=("08:00", 1.1025)), P)
    assert sig.direction == "buy"
    assert sig.bar_time == pd.Timestamp("2026-03-04 08:00")
    assert sig.stop_loss == pytest.approx(1.1000)


def test_mid_stop_uses_range_midpoint():
    p_mid = replace(P, sl_mode="mid")
    sig = first_signal_of_day(make_day(breakout=("08:00", 1.0990)), p_mid)
    assert sig.direction == "sell"
    assert sig.stop_loss == pytest.approx(1.1010)


def test_close_within_buffer_is_not_a_signal():
    assert first_signal_of_day(make_day(breakout=("08:00", 1.10205)), P) is None


def test_breakout_outside_trade_window_ignored():
    assert first_signal_of_day(make_day(breakout=("12:00", 1.1030)), P) is None


def test_range_too_wide_is_filtered():
    df = make_day(breakout=("08:00", 1.1100))
    df.loc["2026-03-04 03:00", "high"] = 1.1080   # rango de 80 pips
    assert first_signal_of_day(df, P) is None


def test_take_profit_uses_rr():
    assert take_profit("buy", 1.1020, 1.1000, 1.5) == pytest.approx(1.1050)
    assert take_profit("sell", 1.1000, 1.1020, 2) == pytest.approx(1.0960)


def test_simulated_buy_hits_tp():
    # entrada 08:05 a 1.1025 + 0.8 pips spread -> riesgo ~25.8 pips, TP ~1.10637
    df = make_day(breakout=("08:00", 1.1025),
                  after=[("08:05", 1.1025, 1.1030, 1.1020, 1.1028),
                         ("09:00", 1.1050, 1.1070, 1.1045, 1.1065)])
    [t] = simulate(df, P, spread_pips=0.8)
    assert t.reason == "tp" and t.r == pytest.approx(1.5)


def test_same_bar_sl_and_tp_counts_as_sl():
    df = make_day(breakout=("08:00", 1.1025),
                  after=[("08:05", 1.1025, 1.1030, 1.1020, 1.1028),
                         ("09:00", 1.1030, 1.1080, 1.0990, 1.1000)])
    [t] = simulate(df, P, spread_pips=0.8)
    assert t.reason == "sl" and t.r == pytest.approx(-1.0)


def test_position_closed_at_close_time():
    df = make_day(breakout=("08:00", 1.1025))
    [t] = simulate(df, P, spread_pips=0.0)
    assert t.reason == "close_time"
    assert t.exit_time == pd.Timestamp("2026-03-04 20:00")


def test_summary():
    df = make_day(breakout=("08:00", 1.1025),
                  after=[("08:05", 1.1025, 1.1030, 1.1020, 1.1028),
                         ("09:00", 1.1050, 1.1070, 1.1045, 1.1065)])
    s = summarize(simulate(df, P, 0.0), 10000, 1.0)
    assert s["trades"] == 1 and s["final_balance"] == pytest.approx(10150)


def test_lot_size_eurusd():
    # 10.000 USD, 1% = 100 USD, stop 20 pips, 1 lote = 10 USD/pip -> 0.5 lotes
    assert lot_size(10000, 1, 0.0020, 0.00001, 1.0, 0.01, 0.01, 100) == 0.5


def test_lot_size_rounds_down_and_refuses_below_min():
    assert lot_size(10000, 1, 0.0030, 0.00001, 1.0, 0.01, 0.01, 100) == 0.33
    assert lot_size(100, 0.5, 0.0030, 0.00001, 1.0, 0.01, 0.01, 100) == 0.0


def test_ny_close_offsets():
    assert offset_hours(datetime(2026, 1, 15), "ny_close") == 2
    assert offset_hours(datetime(2026, 7, 15), "ny_close") == 3
    idx = pd.DatetimeIndex(["2026-01-15 10:00", "2026-07-15 10:00"])
    assert list(server_index_to_utc(idx, "ny_close")) == [
        pd.Timestamp("2026-01-15 08:00"), pd.Timestamp("2026-07-15 07:00")]
    assert server_index_to_utc(idx, 0)[0] == pd.Timestamp("2026-01-15 10:00")
