"""Backtest de estrategias "comprar bajo / vender alto" en velas de 30 minutos.

Reglas generales (iguales para todas):
- Solo compras (long), sin apalancamiento, 100% del capital por operación.
- La señal se calcula al cierre de la vela; la orden se llena en la apertura de la siguiente.
- Costo de 0.02% por lado (comisión + deslizamiento).
- Stop loss opcional, revisado contra el mínimo de cada vela.
"""
import sys
import numpy as np
import pandas as pd

COST = 0.0002


def load(sym):
    d = pd.read_csv(f"data/{sym}_30m.csv", index_col=0)
    d.index = pd.to_datetime(d.index, utc=True).tz_convert("America/New_York")
    return d


def indicators(d):
    d = d.copy()
    c = d["Close"]
    d["mid"] = c.rolling(20).mean()
    sd = c.rolling(20).std()
    d["sd"] = sd
    d["lower"] = d["mid"] - 2 * sd
    d["upper"] = d["mid"] + 2 * sd
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn)
    d["sma200"] = c.rolling(200).mean()
    d["date"] = d.index.date
    d["last_bar"] = d["date"] != d["date"].shift(-1)
    return d


def run(d, entry, exit_, stop=None, flat_eod=False, trend=False, stop_close=False, with_equity=False, skip_last=False):
    """stop_close=True imita al bot: el stop se revisa con el CIERRE de la vela y se vende en la apertura siguiente.
    skip_last=True ignora la última vela del día (el bot no la revisa: cierra junto con el mercado)."""
    cash, pos, entry_px = 1.0, 0.0, 0.0
    trades, equity = [], []
    rows = d.reset_index().to_dict("records")
    pending = None
    for i, r in enumerate(rows):
        # ejecutar orden pendiente en la apertura
        if pending == "buy" and pos == 0:
            entry_px = r["Open"] * (1 + COST)
            pos, cash = cash / entry_px, 0.0
        elif pending == "sell" and pos > 0:
            px = r["Open"] * (1 - COST)
            trades.append(px / entry_px - 1)
            cash, pos = pos * px, 0.0
        pending = None
        # stop loss dentro de la vela
        if pos > 0 and stop and not stop_close and r["Low"] <= entry_px * (1 - stop):
            px = min(r["Open"], entry_px * (1 - stop)) * (1 - COST)
            trades.append(px / entry_px - 1)
            cash, pos = pos * px, 0.0
        equity.append(cash + pos * r["Close"])
        if i == len(rows) - 1 or np.isnan(r["lower"]) or (skip_last and r["last_bar"]):
            continue
        if pos > 0:
            hit = stop_close and stop and r["Close"] <= entry_px * (1 - stop)
            if exit_(r) or hit or (flat_eod and r["last_bar"]):
                pending = "sell"
        else:
            ok_trend = (not trend) or (not np.isnan(r["sma200"]) and r["Close"] > r["sma200"])
            if entry(r) and ok_trend and not (flat_eod and r["last_bar"]):
                pending = "buy"
    if pos > 0:  # cerrar al final
        px = rows[-1]["Close"] * (1 - COST)
        trades.append(px / entry_px - 1)
        equity[-1] = pos * px
    eq = pd.Series(equity)
    dd = (eq / eq.cummax() - 1).min()
    t = np.array(trades)
    wins, losses = t[t > 0].sum(), -t[t < 0].sum()
    out = {
        "retorno_%": round((eq.iloc[-1] - 1) * 100, 2),
        "max_caida_%": round(dd * 100, 2),
        "operaciones": len(t),
        "aciertos_%": round((t > 0).mean() * 100, 1) if len(t) else 0,
        "prom_op_%": round(t.mean() * 100, 3) if len(t) else 0,
        "profit_factor": round(wins / losses, 2) if losses else float("inf"),
    }
    if with_equity:
        out["_eq"] = pd.Series(equity, index=d.index)
    return out


STRATS = {
    "BB: compra<banda inf, vende>media": dict(
        entry=lambda r: r["Close"] < r["lower"], exit_=lambda r: r["Close"] > r["mid"]),
    "BB: compra<banda inf, vende>banda sup": dict(
        entry=lambda r: r["Close"] < r["lower"], exit_=lambda r: r["Close"] > r["upper"]),
    "RSI: compra<30, vende>50": dict(
        entry=lambda r: r["rsi"] < 30, exit_=lambda r: r["rsi"] > 50),
    "RSI: compra<30, vende>70": dict(
        entry=lambda r: r["rsi"] < 30, exit_=lambda r: r["rsi"] > 70),
    "BB+RSI: <banda inf y RSI<35, vende>media": dict(
        entry=lambda r: r["Close"] < r["lower"] and r["rsi"] < 35, exit_=lambda r: r["Close"] > r["mid"]),
}
VARIANTS = {
    "básica": {},
    "stop 1.5%": dict(stop=0.015),
    "stop 1.5% + cierra al final del día": dict(stop=0.015, flat_eod=True),
    "stop 1.5% + solo si tendencia alcista": dict(stop=0.015, trend=True),
}

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    for sym in sys.argv[1:] or ["SPY", "QQQ"]:
        d = indicators(load(sym))
        bh = (d["Close"].iloc[-1] / d["Open"].iloc[0] - 1) * 100
        bh_dd = (d["Close"] / d["Close"].cummax() - 1).min() * 100
        print(f"\n===== {sym}  ({d.index[0].date()} a {d.index[-1].date()}, {len(d)} velas) =====")
        print(f"Comprar y mantener: retorno {bh:.2f}%  máx caída {bh_dd:.2f}%")
        res = []
        for sn, s in STRATS.items():
            for vn, v in VARIANTS.items():
                res.append({"estrategia": sn, "variante": vn, **run(d, **s, **v)})
        print(pd.DataFrame(res).sort_values("retorno_%", ascending=False).to_string(index=False))
