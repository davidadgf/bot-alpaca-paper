"""Backtest largo (2 años) con velas de 30 minutos de Alpaca.

- Primer año = "entrenamiento" (donde se elige la mejor variante).
- Segundo año = "prueba" (datos que la elección no vio). Una variante solo es buena
  si también funciona aquí.
Usa las mismas reglas de simulación que backtest.py (orden en la apertura de la vela siguiente,
0.02 % de costo por lado).

Uso: python backtest_largo.py   (necesita ALPACA_API_KEY y ALPACA_SECRET_KEY)
"""
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from backtest import indicators, run

SYMBOLS = ["NVDA", "MCD", "HDV", "ACNB"]
BOT = ["NVDA", "MCD", "HDV", "ACNB"]
YEARS = 2
OUT = "resultados_backtest"

_X = lambda r: r["Close"] > r["mid"]


def caida_fuerte(k, rsi_max):
    """Compra solo si el cierre queda bajo la banda de k desviaciones Y el RSI(14) < rsi_max."""
    return lambda r: r["Close"] < r["mid"] - k * r["sd"] and r["rsi"] < rsi_max


# Regla actual del bot: banda de 2 desviaciones, salida en la media, stop 20 % revisado al cierre
STRATS = {"ACTUAL: banda 2.0": dict(entry=lambda r: r["Close"] < r["lower"],
                                     exit_=_X, stop=0.20, stop_close=True)}


def download(sym, start, end):
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    cli = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    last_err = None
    for feed in (DataFeed.SIP, DataFeed.IEX):
        try:
            df = cli.get_stock_bars(StockBarsRequest(
                symbol_or_symbols=sym, timeframe=TimeFrame(30, TimeFrameUnit.Minute),
                start=start, end=end, feed=feed, adjustment="all")).df
            if df.empty:
                continue
            df = df.xs(sym, level="symbol")
            df.index = df.index.tz_convert("America/New_York")
            t = df.index.time
            df = df[(t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())]
            df = df.rename(columns=str.capitalize)[["Open", "High", "Low", "Close", "Volume"]]
            print(f"{sym}: {len(df)} velas ({feed.value}) {df.index[0].date()} a {df.index[-1].date()}")
            return df
        except Exception as e:
            last_err = e
    raise RuntimeError(f"{sym}: no se pudieron bajar datos: {last_err}")


def main():
    load_dotenv()
    if not os.getenv("ALPACA_API_KEY"):
        sys.exit("Faltan las claves de Alpaca")
    os.makedirs(OUT, exist_ok=True)
    end = datetime.now(timezone.utc) - timedelta(minutes=20)  # datos SIP gratis: con 15 min de retraso
    start = end - timedelta(days=365 * YEARS + 30)            # +30 días para calentar indicadores
    split = end - timedelta(days=365)

    curves = {"entrenamiento": {}, "prueba": {}}
    vols = {}
    rows = []
    for sym in SYMBOLS:
        d = indicators(download(sym, start, end))
        d.to_csv(f"{OUT}/{sym}_30m.csv")
        train = d[d.index < split].iloc[200:]
        test = d[d.index >= split]
        vols[sym] = train["Close"].pct_change().std()  # volatilidad medida SOLO con el año 1
        for period, part in (("entrenamiento", train), ("prueba", test)):
            res = run(part, with_equity=True, **STRATS["ACTUAL: banda 2.0"])
            curves[period][sym] = res.pop("_eq")
            rows.append({"accion": sym, "periodo": period, **res})

    pd.set_option("display.width", 250)
    print("\n================ CADA ACCIÓN CON LA REGLA ACTUAL ================")
    print(pd.DataFrame(rows).to_string(index=False))

    inv = {s: 1 / v for s, v in vols.items()}
    schemes = {
        "Igual (1/4 cada una) = BOT ACTUAL": {s: 1 / len(SYMBOLS) for s in SYMBOLS},
        "Según riesgo (inverso a la volatilidad del año 1)": {s: inv[s] / sum(inv.values()) for s in SYMBOLS},
    }
    print("\n================ PESOS ================")
    w = pd.DataFrame(schemes).mul(100).round(1)
    w["volatilidad_30m_%"] = pd.Series(vols).mul(100).round(3)
    print(w.to_string())

    out = []
    for name, wts in schemes.items():
        for period in ("entrenamiento", "prueba"):
            eq = pd.DataFrame(curves[period]).sort_index().ffill().fillna(1.0)
            port = sum(eq[s] * wts[s] for s in SYMBOLS)
            ret = (port.iloc[-1] - 1) * 100
            dd = (port / port.cummax() - 1).min() * 100
            out.append({"reparto": name, "periodo": period, "retorno_%": round(ret, 2),
                        "peor_caida_cartera_%": round(dd, 2),
                        "retorno/caida": round(ret / abs(dd), 2) if dd else None})
    res = pd.DataFrame(out)
    res.to_csv(f"{OUT}/reparto.csv", index=False)
    print("\n================ CARTERA: REPARTO IGUAL vs SEGÚN RIESGO ================")
    print("(el año 1 usa pesos medidos en el mismo año; el año 2 es la prueba real)")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
