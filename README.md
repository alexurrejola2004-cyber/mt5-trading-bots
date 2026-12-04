# Bots de trading para MetaTrader 5 en Python

Dos estrategias de ruptura de sesión, cada una con **backtest propio**, **gestión de riesgo** y
**tests automáticos**, conectadas a MetaTrader 5 con la librería oficial de Python.

> Proyecto de aprendizaje y portafolio. Los resultados son de backtest, no una promesa de
> rentabilidad. No es una recomendación de inversión.

## Qué demuestra este proyecto
- **Integración con MetaTrader 5**: lectura de velas, cálculo de lotes con los datos del bróker,
  envío y cierre de órdenes, detección de cuenta demo/real.
- **Backtesting realista**: spread por vela, ejecución BID/ASK, huecos de precio, recorrido
  intravela apertura→mínimo→máximo→cierre, cierre por horario y por calendario de noticias.
- **Gestión de riesgo**: tamaño de posición por % del balance, redondeo hacia abajo, freno de
  riesgo tras una mala racha.
- **Zonas horarias**: conversión hora del servidor → UTC → Nueva York con horario de verano de EE. UU.
- **Calidad**: 25 tests con pytest, configuración en JSON, registro en archivo, modo `dry_run`.

## Estrategias
| | EURUSD – rango asiático | USDJPY – caja asiática |
|---|---|---|
| Rango | 00:00–07:00 UTC | 19:00–23:00 hora de Nueva York |
| Filtro | rango de 8 a 40 pips | caja más estrecha que la mediana de las 20 anteriores |
| Entrada | primer cierre fuera del rango (07:00–11:00) | órdenes stop en los dos lados, OCO (23:00–03:00) |
| Salida | stop a mitad del rango, objetivo 1,5R, cierre 20:00 | stop al otro lado, sin objetivo, cierre 12:00 o antes de noticias |
| Backtest | 8 meses · 135 ops · PF 1,34 | 16 meses · 154 ops · PF 1,36 |
| Bot en vivo | sí ([live.py](live.py)) | solo backtest |

## Estructura
```
bot/
  strategy.py      reglas EURUSD (funciones puras, testeables)
  simulator.py     backtest EURUSD
  box_breakout.py  reglas + backtest USDJPY
  risk.py          tamaño de posición
  timeutil.py      zonas horarias
  mt5_client.py    conexión con MetaTrader 5
live.py            bot en vivo
backtest.py        backtest EURUSD
backtest_usdjpy.py backtest USDJPY
tests/             pytest
```

## Uso
Requisitos: Windows, MetaTrader 5 abierto con una cuenta iniciada, Python 3.12.
```powershell
py -m pip install -r requirements.txt
py -m pytest -q tests
py backtest.py                 # EURUSD con el histórico de MT5
py backtest_usdjpy.py          # USDJPY (necesita data/breakout_usd_events.csv)
py live.py --once              # bot en vivo, una comprobación
```
Seguridad: `dry_run` viene activado (no envía órdenes) y el bot se niega a operar en cuentas
reales salvo que se active `allow_live_account`. Todo se configura en `config.json` y
`config_usdjpy.json`.

## Limitaciones
Velas de 5 minutos, sin comisiones ni swap, y pocos meses de histórico (límite de velas del
terminal). Un backtest positivo no garantiza resultados futuros.
