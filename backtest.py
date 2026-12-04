"""Backtest de la ruptura del rango asiático.

Uso:
    py backtest.py                         # datos de MetaTrader 5 (terminal abierto)
    py backtest.py --save data/eurusd.csv  # además guarda los datos descargados
    py backtest.py --csv data/eurusd.csv   # usa un CSV (time,open,high,low,close en UTC)
    py backtest.py --rr 2 --sl-mode mid    # prueba otros parámetros sin tocar config.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bot import load_config
from bot.simulator import simulate, summarize, trades_frame
from bot.strategy import StrategyParams


def load_bars(args, cfg: dict) -> pd.DataFrame:
    if args.csv:
        df = pd.read_csv(args.csv, parse_dates=["time"]).set_index("time")
        return df.sort_index()

    from bot import mt5_client as mt
    mt.connect(cfg["live"].get("terminal_path"))
    try:
        mt.ensure_symbol(cfg["symbol"])
        offset = mt.resolve_offset(cfg["server_utc_offset"], cfg["symbol"])
        df = mt.get_rates_utc(cfg["symbol"], cfg["timeframe"],
                              args.bars or int(cfg["backtest"]["bars"]), offset)
    finally:
        mt.shutdown()
    df = df.iloc[:-1]   # descarta la vela en formación
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.save)
        print(f"Datos guardados en {args.save}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--csv")
    ap.add_argument("--save")
    ap.add_argument("--bars", type=int)
    ap.add_argument("--start", help="fecha inicial YYYY-MM-DD")
    ap.add_argument("--end", help="fecha final YYYY-MM-DD")
    ap.add_argument("--rr", type=float)
    ap.add_argument("--sl-mode", choices=["opposite", "mid"])
    ap.add_argument("--spread", type=float, help="spread en pips")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.rr is not None:
        cfg["exits"]["rr"] = args.rr
    if args.sl_mode:
        cfg["exits"]["sl_mode"] = args.sl_mode
    spread = args.spread if args.spread is not None else cfg["backtest"]["spread_pips"]
    params = StrategyParams.from_config(cfg)

    bars = load_bars(args, cfg)
    if args.start:
        bars = bars[bars.index >= args.start]
    if args.end:
        bars = bars[bars.index < pd.Timestamp(args.end) + pd.Timedelta(days=1)]
    print(f"{cfg['symbol']} {cfg['timeframe']}: {len(bars)} velas, "
          f"{bars.index[0]} -> {bars.index[-1]} (UTC)")

    trades = simulate(bars, params, spread)
    stats = summarize(trades, float(cfg["backtest"]["initial_balance"]),
                      float(cfg["risk"]["risk_percent"]))
    print(f"Parámetros: sl_mode={params.sl_mode} rr={params.rr} spread={spread} pips")
    for key, value in stats.items():
        print(f"  {key:>15}: {value}")

    if trades:
        out = Path("results") / f"trades_{cfg['symbol']}.csv"
        out.parent.mkdir(exist_ok=True)
        trades_frame(trades).to_csv(out, index=False)
        print(f"Operaciones guardadas en {out}")


if __name__ == "__main__":
    main()
