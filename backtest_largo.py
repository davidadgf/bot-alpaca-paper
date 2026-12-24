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

SYMBOLS = ["NVDA", "MCD", "HDV", "ACNB"]   # ACNB solo para comparar con la versión anterior
CARTERAS = {"3 acciones = BOT ACTUAL": ["NVDA", "MCD", "HDV"],
            "4 acciones (antes)": ["NVDA", "MCD", "HDV", "ACNB"]}
YEARS = 2
OUT = "resultados_backtest"

# Regla del bot: banda de 2 desviaciones, salida en la media, stop 20 % revisado al cierre
REGLA = dict(entry=lambda r: r["Close"] < r["lower"], exit_=lambda r: r["Close"] > r["mid"],
             stop=0.20, stop_close=True)
MODOS = {"todas las velas": {}, "como el bot (sin la última vela del día)": {"skip_last": True}}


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

    curves, rows = {}, []
    for sym in SYMBOLS:
        d = indicators(download(sym, start, end))
        parts = {"año 1": d[d.index < split].iloc[200:], "año 2": d[d.index >= split]}
        for period, part in parts.items():
            for modo, extra in MODOS.items():
                res = run(part, with_equity=True, **REGLA, **extra)
                curves[(modo, period, sym)] = res.pop("_eq")
                rows.append({"accion": sym, "periodo": period, "modo": modo, **res})
            curves[("comprar y mantener", period, sym)] = part["Close"] / part["Open"].iloc[0]

    pd.set_option("display.width", 250)
    por_accion = pd.DataFrame(rows)
    por_accion.to_csv(f"{OUT}/por_accion.csv", index=False)
    print("\n================ CADA ACCIÓN ================")
    print(por_accion.to_string(index=False))

    out = []
    for cartera, syms in CARTERAS.items():
        for period in ("año 1", "año 2"):
            for modo in [*MODOS, "comprar y mantener"]:
                eq = pd.DataFrame({s: curves[(modo, period, s)] for s in syms}).sort_index().ffill().fillna(1.0)
                port = eq.mean(axis=1)
                out.append({"cartera": cartera, "periodo": period, "modo": modo,
                            "desde": port.index[0].date(), "hasta": port.index[-1].date(),
                            "retorno_%": round((port.iloc[-1] - 1) * 100, 2),
                            "peor_caida_%": round((port / port.cummax() - 1).min() * 100, 2)})
    res = pd.DataFrame(out)
    res.to_csv(f"{OUT}/carteras.csv", index=False)
    print("\n================ CARTERAS (partes iguales) ================")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
