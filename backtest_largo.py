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

SYMBOLS = ["NVDA", "MCD", "HDV", "ACNB", "RDDT", "SPY", "QQQ"]
BOT = ["NVDA", "MCD", "HDV", "ACNB"]
YEARS = 2
OUT = "resultados_backtest"

STRATS = {
    "BB media, stop 10% (BOT ACTUAL)": dict(
        entry=lambda r: r["Close"] < r["lower"], exit_=lambda r: r["Close"] > r["mid"], stop=0.10),
    "BB media, sin stop": dict(
        entry=lambda r: r["Close"] < r["lower"], exit_=lambda r: r["Close"] > r["mid"]),
    "BB media, stop 5%": dict(
        entry=lambda r: r["Close"] < r["lower"], exit_=lambda r: r["Close"] > r["mid"], stop=0.05),
    "BB media, stop 10% + tendencia": dict(
        entry=lambda r: r["Close"] < r["lower"], exit_=lambda r: r["Close"] > r["mid"], stop=0.10, trend=True),
    "BB banda sup, stop 10%": dict(
        entry=lambda r: r["Close"] < r["lower"], exit_=lambda r: r["Close"] > r["upper"], stop=0.10),
    "BB+RSI<35, media, stop 10%": dict(
        entry=lambda r: r["Close"] < r["lower"] and r["rsi"] < 35, exit_=lambda r: r["Close"] > r["mid"], stop=0.10),
    "RSI<30 / >50, stop 10%": dict(
        entry=lambda r: r["rsi"] < 30, exit_=lambda r: r["rsi"] > 50, stop=0.10),
}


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

    rows = []
    for sym in SYMBOLS:
        d = indicators(download(sym, start, end))
        d.to_csv(f"{OUT}/{sym}_30m.csv")
        for period, part in (("entrenamiento", d[d.index < split]), ("prueba", d[d.index >= split])):
            part = part.iloc[200:] if period == "entrenamiento" else part
            bh = (part["Close"].iloc[-1] / part["Open"].iloc[0] - 1) * 100
            rows.append({"accion": sym, "periodo": period, "estrategia": "Comprar y mantener",
                         "retorno_%": round(bh, 2)})
            for name, s in STRATS.items():
                rows.append({"accion": sym, "periodo": period, "estrategia": name, **run(part, **s)})

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/detalle.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)

    print("\n================ DETALLE POR ACCIÓN ================")
    for (sym, per), g in df.groupby(["accion", "periodo"], sort=False):
        print(f"\n--- {sym} | {per}")
        print(g.drop(columns=["accion", "periodo"]).to_string(index=False))

    # Cartera del bot: 1/4 del capital en cada acción -> retorno = promedio
    bot = df[df.accion.isin(BOT)]
    summary = (bot.groupby(["estrategia", "periodo"])
               .agg(retorno_cartera_pct=("retorno_%", "mean"),
                    peor_caida_accion_pct=("max_caida_%", "min"),
                    operaciones=("operaciones", "sum"),
                    acciones_positivas=("retorno_%", lambda x: int((x > 0).sum())))
               .round(2).unstack("periodo"))
    summary = summary.sort_values(("retorno_cartera_pct", "prueba"), ascending=False)
    summary.to_csv(f"{OUT}/resumen_cartera.csv")
    print("\n================ CARTERA DEL BOT (NVDA, MCD, HDV, ACNB; 1/4 cada una) ================")
    print(summary.to_string())


if __name__ == "__main__":
    main()
