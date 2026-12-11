"""
SIGNAL CHECKER  -  "Trend core + COT panic override" strategy
==============================================================
For each ETF (QQQ = Nasdaq-100, XLK = US tech, SMH = chips):
  1. TREND:  price ABOVE its 200-day average  -> HOLD it
             price BELOW its 200-day average  -> sell, keep CASH (money-market fund)
  2. COT PANIC OVERRIDE: when the S&P 500 speculators index (52-week range) drops
     BELOW 20 -> BUY/HOLD all three anyway, for up to 20 trading days or until the
     index is back to 50+.
  -> You HOLD an ETF if (1) says hold OR (2) is active.

Run:  double-click check_signal.bat   (or: python signal_checker.py)
Best: check every day after the US close (22:00-23:00 Bulgarian time),
      at least every Friday evening.  Every run is saved in trend_cot_log.csv.
Not financial advice.
"""
import argparse
import csv
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import cot_backtest as cb
import robustness_tests as rt

ETFS = {"QQQ": "Nasdaq-100 (EU: SXRV)", "XLK": "US tech (EU: QDVE)", "SMH": "Chips (EU: VVSM)"}
BUY_BELOW, SELL_AT, HOLD_DAYS, SMA = 20, 50, 20, 200


def cot_state(days, idx_daily):
    """COT override on/off for every day (same rule as the backtest)."""
    on = np.zeros(len(days), bool)
    left = 0
    info = {}
    for k, d in enumerate(days):
        v = idx_daily.iloc[k]
        if left > 0:
            left -= 1
            if not np.isnan(v) and v >= SELL_AT:
                left = 0                      # fear is gone -> override ends
        if left == 0 and not np.isnan(v) and v < BUY_BELOW:
            left = HOLD_DAYS                  # new panic signal -> hold for up to 20 days
            info = {"entry": d}
        on[k] = left > 0
    return pd.Series(on, index=days), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    os.system("cls" if os.name == "nt" else "clear")
    print("Checking... (downloads the latest COT report + prices)\n")
    now = datetime.now()

    if a.demo:
        _, rows = cb.demo_data(1)
        prices = {t: cb.demo_data(10 + i)[0]["close"] for i, t in enumerate(ETFS)}
    else:
        cot = cb.load_cot(2005)
        rows = cot[cot["code"] == cb.ASSETS["SP500"][1]]
        prices = {t: cb.load_price(t, "2005-01-01")["close"] for t in ETFS}

    days = prices["QQQ"].index
    idx_w = rt.minmax_index(rt.spec_net(rows), 52)
    idx_d = rt.to_daily(idx_w, days, fix=True)          # only data that was really published
    cot_on, cot_info = cot_state(days, idx_d)            # cot_on[d] = override active at close d

    held, rets = {}, {}
    for t in ETFS:
        c = prices[t].reindex(days).ffill()
        trend = c > c.rolling(SMA).mean()
        want = (trend | cot_on)                          # decision at today's close
        held[t] = want
        h = want.astype(float).shift(1).fillna(0)        # held during next day
        rets[t] = h * c.pct_change().fillna(0) - h.diff().abs().fillna(0) * cb.COST

    # ---------------- screen
    os.system("cls" if os.name == "nt" else "clear")
    L = "=" * 66
    latest_rep = idx_w.dropna().index[-1]
    v = idx_d.iloc[-1]
    print(L)
    print(f"  SIGNAL CHECKER  (trend + COT panic)   {now:%a %d %b %Y %H:%M}")
    print(f"  prices up to {days[-1]:%a %d %b %Y}")
    print(L)
    print(f"  COT report: data of Tue {latest_rep:%d %b %Y}")
    print(f"  S&P 500 speculators index: {v:5.1f}/100   (panic BUY below {BUY_BELOW}, normal again at {SELL_AT}+)")
    if cot_on.iloc[-1]:
        print(f"  >>> COT PANIC OVERRIDE ACTIVE <<<  started {cot_info.get('entry', days[-1]):%d %b %Y}"
              f" -> hold everything for up to 4 weeks")
    print()
    print(f"  {'ETF':4s} {'what':24s} {'price':>9s} {'200d avg':>9s}  {'trend':6s} {'DO THIS':s}")
    actions = []
    for t, desc in ETFS.items():
        c = prices[t].reindex(days).ffill()
        sma = c.rolling(SMA).mean()
        now_hold, prev_hold = bool(held[t].iloc[-1]), bool(held[t].iloc[-2])
        trend_up = c.iloc[-1] > sma.iloc[-1]
        if now_hold and not prev_hold:
            act = "BUY  (new signal!)"
        elif not now_hold and prev_hold:
            act = "SELL (go to cash)"
        elif now_hold:
            act = "HOLD"
        else:
            act = "stay in CASH"
        why = "" if trend_up else ("  <- held because of COT panic" if now_hold else "")
        actions.append(act)
        print(f"  {t:4s} {desc:24s} {c.iloc[-1]:9.2f} {sma.iloc[-1]:9.2f}  {'UP' if trend_up else 'DOWN':6s} {act}{why}")

    # ---------------- backtest summary of THIS strategy
    port = pd.DataFrame(rets).mean(axis=1)
    def summary(start):
        r = port[port.index >= start]
        eq = (1 + r).cumprod()
        yrs = len(r) / 252
        buys = sum(((held[t] & ~held[t].shift(1, fill_value=False))[held[t].index >= start]).sum() for t in ETFS) / len(ETFS)
        bh = pd.DataFrame({t: prices[t].reindex(days).ffill().pct_change() for t in ETFS}).mean(axis=1)
        bh = (1 + bh[bh.index >= start].fillna(0)).cumprod()
        return (eq.iloc[-1] * 1000, (eq.iloc[-1] ** (1 / yrs) - 1) * 100, ((eq / eq.cummax()) - 1).min() * 100,
                buys / yrs, bh.iloc[-1] * 1000, ((bh / bh.cummax()) - 1).min() * 100)
    print(f"\n  BACKTEST of this strategy (QQQ+XLK+SMH, equal money, fees included):")
    print(f"  {'since':10s} {'EUR 1000 ->':>12s} {'per year':>9s} {'worst drop':>11s} {'buys/yr':>8s}   {'buy&hold':>9s} {'its drop':>9s}")
    for start in ["2008-01-01", "2018-01-01"]:
        e, cg, dd, ty, bhe, bhdd = summary(start)
        print(f"  {start[:4]:10s} {e:12,.0f} {cg:8.1f}% {dd:10.1f}% {ty:8.1f}   {bhe:9,.0f} {bhdd:8.1f}%")
    print("  (buys/yr = how many times per year each ETF gets bought; every buy is later followed by a sell)")
    print(L)

    new = not os.path.exists("trend_cot_log.csv")
    with open("trend_cot_log.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["checked_at", "price_date", "cot_index", "cot_override"] + [f"{t}_action" for t in ETFS] + [f"{t}_price" for t in ETFS])
        w.writerow([f"{now:%Y-%m-%d %H:%M}", f"{days[-1]:%Y-%m-%d}", f"{v:.1f}", bool(cot_on.iloc[-1])] + actions
                   + [f"{prices[t].iloc[-1]:.2f}" for t in ETFS])
    print("  (saved to trend_cot_log.csv - your paper-trading record)\n")


if __name__ == "__main__":
    main()
