"""Backtest de la ruptura de la caja asiática en USDJPY (reglas del PDF).

Uso:
    py backtest_usdjpy.py                             # histórico de MT5 (terminal abierto)
    py backtest_usdjpy.py --save data/USDJPY_M5.csv   # y guarda los datos
    py backtest_usdjpy.py --csv data/USDJPY_M5.csv    # desde CSV (time en UTC, con spread)
    py backtest_usdjpy.py --spread 2                  # spread fijo de 2 pips (prueba de costes)
    py backtest_usdjpy.py --ratio 0.9 --no-news       # otras configuraciones del PDF
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bot import load_config
from bot.box_breakout import BoxParams, load_news, run_backtest, summarize, trades_frame
from bot.timeutil import utc_index_to_ny


def load_bars_utc(args, cfg: dict) -> pd.DataFrame:
    if args.csv:
        return pd.read_csv(args.csv, parse_dates=["time"]).set_index("time").sort_index()
    from bot import mt5_client as mt
    mt.connect()
    try:
        mt.ensure_symbol(cfg["symbol"])
        offset = mt.resolve_offset(cfg["server_utc_offset"], cfg["symbol"])
        df = mt.get_rates_utc(cfg["symbol"], cfg["timeframe"],
                              args.bars or int(cfg["backtest"]["bars"]), offset)
    finally:
        mt.shutdown()
    df = df.iloc[:-1]
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.save)
        print(f"Datos guardados en {args.save}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_usdjpy.json")
    ap.add_argument("--csv")
    ap.add_argument("--save")
    ap.add_argument("--bars", type=int)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--spread", type=float, help="spread fijo en pips (por defecto, el de cada vela)")
    ap.add_argument("--ratio", type=float, help="ratio sobre la mediana")
    ap.add_argument("--no-news", action="store_true", help="sin cierre antes de noticias")
    ap.add_argument("--risk", type=float, help="riesgo %% por operación")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.ratio is not None:
        cfg["box"]["median_ratio"] = args.ratio
    if args.no_news:
        cfg["exits"]["news_exit"] = False
    if args.risk is not None:
        cfg["risk"]["risk_percent"] = args.risk
    params = BoxParams.from_config(cfg)

    bars = load_bars_utc(args, cfg)
    bars.index = utc_index_to_ny(pd.DatetimeIndex(bars.index))
    spread = args.spread if args.spread is not None else cfg["backtest"]["spread_pips"]
    if spread is None:
        bars["spread_pips"] = bars["spread"] * float(cfg["point"]) / params.pip_size
    else:
        bars["spread_pips"] = float(spread)
    if args.start:
        bars = bars[bars.index >= args.start]
    if args.end:
        bars = bars[bars.index < pd.Timestamp(args.end) + pd.Timedelta(days=1)]

    news = load_news(cfg["exits"]["news_file"]) if params.news_exit else None
    print(f"{cfg['symbol']} {cfg['timeframe']}: {len(bars)} velas, "
          f"{bars.index[0]} -> {bars.index[-1]} (hora NY)")
    print(f"Spread: {'el de cada vela (media %.2f pips)' % bars['spread_pips'].mean() if spread is None else f'{spread} pips fijo'}"
          f" | ratio {params.median_ratio} | noticias {'sí' if params.news_exit else 'no'}"
          f" | riesgo {cfg['risk']['risk_percent']} %")

    trades = run_backtest(bars, params, news)
    stats = summarize(trades, float(cfg["backtest"]["initial_balance"]),
                      float(cfg["risk"]["risk_percent"]),
                      int(cfg["risk"]["brake_window"]), float(cfg["risk"]["brake_threshold_r"]))
    for key, value in stats.items():
        print(f"  {key:>18}: {value}")
    if trades:
        out = Path("results") / "trades_USDJPY.csv"
        out.parent.mkdir(exist_ok=True)
        trades_frame(trades).to_csv(out, index=False)
        print(f"Operaciones guardadas en {out}")


if __name__ == "__main__":
    main()
