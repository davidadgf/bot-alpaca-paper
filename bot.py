"""Bot de swing trading con Bandas de Bollinger en velas de 30 minutos.

SOLO OPERA EN LA CUENTA PAPER DE ALPACA (dinero simulado). Está fijado en el código.

Reglas (las mismas del backtest):
- Bandas de Bollinger de 20 velas y 2 desviaciones, sobre velas de 30 minutos ya cerradas.
- COMPRA si no tienes la acción y la vela cerró por debajo de la banda inferior.
- VENDE todo si tienes la acción y la vela cerró por encima de la media (banda del centro).
- Stop de emergencia: vende si una vela cierra más de EMERGENCY_STOP por debajo del precio de compra
  es solo una red de seguridad para caídas extremas).
- Cada acción recibe la misma parte del capital (capital / número de acciones).

Uso:
    python bot.py            -> corre todo el día; espera la apertura y revisa cada 30 minutos
    python bot.py --once     -> revisa una sola vez y termina (para probar)
"""
import argparse
import csv
import logging
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
from dotenv import load_dotenv

# ------------------------- CONFIGURACIÓN -------------------------
SYMBOLS = ["NVDA", "MCD", "HDV", "ACNB"]   # RDDT queda fuera a propósito
BB_PERIOD = 20
BB_STD = 2.0
EMERGENCY_STOP = 0.20        # 20 % (backtest 2 años: mismo rendimiento que sin stop); None lo desactiva
CAPITAL_FRACTION = 0.95      # usa como máximo el 95 % del capital (deja margen)
CHECK_DELAY_SEC = 90         # espera tras el cierre de cada vela para que Alpaca la publique
DATA_FEED = "iex"            # feed gratuito de Alpaca
PAPER = True                 # NO cambiar: el bot está pensado solo para paper
# -----------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(HERE, "bot.log")
TRADES_FILE = os.path.join(HERE, "operaciones.csv")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("bot")


# ------------------------- LÓGICA DE SEÑALES -------------------------
def bollinger(closes: pd.Series) -> pd.DataFrame:
    mid = closes.rolling(BB_PERIOD).mean()
    sd = closes.rolling(BB_PERIOD).std()
    return pd.DataFrame({"close": closes, "mid": mid, "lower": mid - BB_STD * sd, "upper": mid + BB_STD * sd})


def decide(closes: pd.Series, has_position: bool, entry_price: float | None) -> tuple[str, dict]:
    """Devuelve 'BUY', 'SELL' o 'HOLD' según la última vela cerrada."""
    bb = bollinger(closes).iloc[-1]
    info = {k: round(float(v), 4) for k, v in bb.items()}
    if math.isnan(bb["lower"]):
        return "HOLD", info
    if has_position:
        if EMERGENCY_STOP and entry_price and bb["close"] <= entry_price * (1 - EMERGENCY_STOP):
            info["motivo"] = "stop de emergencia"
            return "SELL", info
        if bb["close"] > bb["mid"]:
            info["motivo"] = "cerró sobre la media"
            return "SELL", info
    elif bb["close"] < bb["lower"]:
        info["motivo"] = "cerró bajo la banda inferior"
        return "BUY", info
    return "HOLD", info


# ------------------------- CONEXIÓN CON ALPACA -------------------------
def clients():
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.trading.client import TradingClient

    load_dotenv(os.path.join(HERE, ".env"))
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        sys.exit("Faltan ALPACA_API_KEY y ALPACA_SECRET_KEY en el archivo .env (ver .env.example)")
    trading = TradingClient(key, secret, paper=PAPER)
    data = StockHistoricalDataClient(key, secret)
    acct = trading.get_account()
    log.info("Conectado a Alpaca PAPER. Cuenta %s, capital $%s", acct.account_number, acct.equity)
    expected = os.getenv("ALPACA_ACCOUNT_NUMBER", "").strip()
    if expected and expected != acct.account_number:
        sys.exit(f"Cuenta equivocada: se esperaba {expected} y las claves son de {acct.account_number}. No se operó nada.")
    return trading, data


def closed_bars(data, symbol: str) -> pd.Series:
    """Cierres de las velas de 30 min ya terminadas (horario regular)."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    now = datetime.now(timezone.utc)
    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame(30, TimeFrameUnit.Minute),
        start=now - timedelta(days=10),
        feed=DataFeed(DATA_FEED),
    )
    df = data.get_stock_bars(req).df
    if df.empty:
        return pd.Series(dtype=float)
    df = df.xs(symbol, level="symbol") if isinstance(df.index, pd.MultiIndex) else df
    df.index = df.index.tz_convert("America/New_York")
    t = df.index.time
    df = df[(t >= datetime.strptime("09:30", "%H:%M").time()) & (t < datetime.strptime("16:00", "%H:%M").time())]
    # quitar la vela que todavía está abierta
    df = df[df.index + pd.Timedelta(minutes=30) <= pd.Timestamp(now).tz_convert("America/New_York")]
    return df["close"]


def notify(text: str):
    """Envía un mensaje a tu Telegram si TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID están configurados."""
    import json
    import urllib.request

    token, chat = os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        return
    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=json.dumps({"chat_id": chat, "text": text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=15).read()
    except Exception as e:  # un fallo de Telegram nunca debe detener el bot
        log.warning("No se pudo enviar el aviso de Telegram: %s", e)


def record(symbol, side, qty, price, motivo, extra=""):
    new = not os.path.exists(TRADES_FILE)
    with open(TRADES_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["fecha", "accion", "lado", "cantidad", "precio_ref", "motivo"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), symbol, side, qty, price, motivo])
    icon = "🟢" if side == "COMPRA" else "🔴"
    notify(f"{icon} {side} {symbol}\n{qty} acciones a ~${price:,.2f}\nMotivo: {motivo}{extra}\n(cuenta paper del bot)")


def check_all(trading, data):
    from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
    from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest

    positions = {p.symbol: p for p in trading.get_all_positions()}
    # Protección: esta cuenta debe ser SOLO del bot. Si tiene acciones que el bot no opera
    # (por ejemplo RDDT de tu otro sistema), es la cuenta equivocada: no se toca nada.
    ajenas = sorted(set(positions) - set(SYMBOLS))
    if ajenas:
        msg = (f"Cuenta equivocada: tiene posiciones que el bot no maneja ({', '.join(ajenas)}). "
               "Usa las claves de la cuenta paper separada del bot. No se operó nada.")
        log.error(msg)
        notify("⚠️ " + msg)
        sys.exit(1)
    open_orders = {o.symbol for o in trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))}
    equity = float(trading.get_account().equity)
    budget = equity * CAPITAL_FRACTION / len(SYMBOLS)

    for sym in SYMBOLS:
        try:
            if sym in open_orders:
                log.info("%s: ya hay una orden pendiente, no hago nada", sym)
                continue
            closes = closed_bars(data, sym)
            if len(closes) < BB_PERIOD:
                log.warning("%s: solo %d velas, no alcanza para calcular", sym, len(closes))
                continue
            pos = positions.get(sym)
            entry = float(pos.avg_entry_price) if pos else None
            action, info = decide(closes, pos is not None, entry)
            log.info("%s: %s  %s", sym, action, info)

            if action == "BUY":
                qty = math.floor(budget / info["close"])
                if qty < 1:
                    log.warning("%s: presupuesto $%.2f no alcanza para 1 acción", sym, budget)
                    continue
                trading.submit_order(MarketOrderRequest(
                    symbol=sym, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
                record(sym, "COMPRA", qty, info["close"], info.get("motivo", ""))
                log.info("%s: orden de COMPRA enviada (%d acciones)", sym, qty)
            elif action == "SELL":
                trading.close_position(sym)
                pnl = (info["close"] / entry - 1) * 100
                usd = (info["close"] - entry) * float(pos.qty)
                record(sym, "VENTA", pos.qty, info["close"], info.get("motivo", ""),
                       f"\nResultado aprox.: {pnl:+.2f}% ({usd:+,.2f} USD)")
                log.info("%s: orden de VENTA enviada (%s acciones)", sym, pos.qty)
        except Exception as e:  # un error en una acción no detiene a las demás
            log.exception("%s: error: %s", sym, e)
            notify(f"⚠️ Error con {sym}: {e}")


def next_check_time(now: datetime) -> datetime:
    """Próxima vela de 30 min cerrada (:00 o :30) + un pequeño margen."""
    base = now.replace(second=0, microsecond=0)
    minutes = 30 - (base.minute % 30)
    return base + timedelta(minutes=minutes, seconds=CHECK_DELAY_SEC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="revisar una sola vez y salir")
    args = ap.parse_args()

    trading, data = clients()
    if args.once:
        if os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":  # prueba manual desde GitHub
            notify("✅ Prueba: el bot está conectado a la cuenta paper y los avisos de Telegram funcionan.")
        if not trading.get_clock().is_open:
            log.info("Mercado cerrado, no hago nada.")
            return
        check_all(trading, data)
        return

    log.info("Bot iniciado. Acciones: %s", ", ".join(SYMBOLS))
    while True:
        clock = trading.get_clock()
        now = datetime.now(timezone.utc)
        if not clock.is_open:
            wake = clock.next_open.astimezone(timezone.utc) + timedelta(minutes=30, seconds=CHECK_DELAY_SEC)
            log.info("Mercado cerrado. Próxima revisión: %s (hora local)", wake.astimezone().strftime("%Y-%m-%d %H:%M"))
            time.sleep(max(60, (wake - now).total_seconds()))
            continue
        check_all(trading, data)
        wake = next_check_time(datetime.now(timezone.utc))
        log.info("Próxima revisión: %s (hora local)", wake.astimezone().strftime("%H:%M"))
        time.sleep(max(30, (wake - datetime.now(timezone.utc)).total_seconds()))


if __name__ == "__main__":
    main()
