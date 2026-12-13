"""Resumen semanal de la cuenta paper del bot, enviado a Telegram.

Solo LEE la cuenta (no compra ni vende nada).
Uso:  python resumen.py          -> envía el resumen a Telegram (y lo imprime)
"""
import os
import sys
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

from bot import SYMBOLS, notify

START_CAPITAL = float(os.getenv("BOT_START_CAPITAL", "10000"))


def main():
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest, GetPortfolioHistoryRequest

    load_dotenv()
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        sys.exit("Faltan las claves de Alpaca")
    tc = TradingClient(key, secret, paper=True)
    acct = tc.get_account()
    expected = os.getenv("ALPACA_ACCOUNT_NUMBER", "").strip()
    if expected and expected != acct.account_number:
        sys.exit("Cuenta equivocada; no se envía resumen.")
    equity = float(acct.equity)

    # Cambio de la semana
    week_txt = "n/d"
    try:
        h = tc.get_portfolio_history(GetPortfolioHistoryRequest(period="1W", timeframe="1D"))
        eqs = [e for e in (h.equity or []) if e]
        if eqs:
            base = eqs[0]
            week_txt = f"{(equity / base - 1) * 100:+.2f}% ({equity - base:+,.2f} USD)"
    except Exception as e:
        print("No se pudo leer el historial:", e)

    # Operaciones de los últimos 7 días (y 60 días antes para encontrar el precio de compra)
    now = datetime.now(timezone.utc)
    orders = tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, after=now - timedelta(days=67),
                                            limit=500, direction="asc"))
    fills = [o for o in orders if o.filled_at and o.filled_avg_price and float(o.filled_qty or 0) > 0]
    fills.sort(key=lambda o: o.filled_at)
    last_buy, closed, buys_week = {}, [], 0
    week_start = now - timedelta(days=7)
    for o in fills:
        px, side = float(o.filled_avg_price), o.side.value
        if side == "buy":
            last_buy[o.symbol] = px
            if o.filled_at >= week_start:
                buys_week += 1
        elif side == "sell" and o.filled_at >= week_start:
            entry = last_buy.get(o.symbol)
            pnl = (px / entry - 1) * 100 if entry else None
            usd = (px - entry) * float(o.filled_qty) if entry else None
            closed.append((o.symbol, pnl, usd))

    wins = sum(1 for _, p, _ in closed if p is not None and p > 0)
    lines = [
        "📊 Resumen semanal del bot (cuenta paper)",
        f"Capital: ${equity:,.2f}",
        f"Semana: {week_txt}",
        f"Desde el inicio: {(equity / START_CAPITAL - 1) * 100:+.2f}%",
        "",
        f"Compras esta semana: {buys_week}",
        f"Ventas esta semana: {len(closed)}  (ganadoras {wins}, perdedoras {len(closed) - wins})",
    ]
    for sym, p, usd in closed:
        lines.append(f"  • {sym}: {p:+.2f}% ({usd:+,.2f} USD)" if p is not None else f"  • {sym}: sin precio de compra")

    positions = tc.get_all_positions()
    lines.append("")
    if positions:
        lines.append("Posiciones abiertas:")
        for p in positions:
            lines.append(f"  • {p.symbol}: {p.qty} acc., {float(p.unrealized_plpc) * 100:+.2f}% "
                         f"({float(p.unrealized_pl):+,.2f} USD)")
    else:
        lines.append("Sin posiciones abiertas.")
    lines.append(f"\nAcciones del bot: {', '.join(SYMBOLS)}")

    text = "\n".join(lines)
    print(text)
    notify(text)


if __name__ == "__main__":
    main()
