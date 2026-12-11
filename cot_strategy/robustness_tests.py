"""
ROBUSTNESS + IMPROVEMENT TESTS for the COT strategy (ideas from 3 research agents)
=================================================================================
Runs every test on QQQ + XLK + SMH (equal money) and prints one table per period.

  python robustness_tests.py            (real data)
  python robustness_tests.py --demo     (fake data, tests the code)

Rows:
  BASE   COT baseline (S&P E-mini, low 20, lookback 52, hold 20 days, exit at 50)
  FIX    same, but COT reports delayed by US government shutdowns / cyber incident
         are only used on the day they were REALLY published (no look-ahead)
  DIP1   PRICE ONLY: own price in bottom 20% of its 52-week range  (is COT needed?)
  DIP2   PRICE ONLY: price 10%+ below its 52-week high
  AND    COT signal only when the price is ALSO in a dip
  COTONLY COT signal only when the price is NOT in a dip  (does COT add NEW info?)
  NQ     signal from Nasdaq-100 futures positioning instead of S&P
  AVG    average of S&P and Nasdaq positioning indexes
  TURN   COT signal + speculators stopped getting more bearish (weekly change > 0)
  H10/H40/H65  holding-period check (10 / 40 / 65 trading days instead of 20)
  TREND  trend core alone: hold when price > 200-day average, else cash
  VWAP / HLC3   same trend rule but with a 200-day VOLUME-WEIGHTED average price
                (close-based / typical-price (high+low+close)/3 based), alone and + COT
  T+COT  trend core + COT override (also hold whenever the COT signal is on)
  B&H    buy and hold
"""
import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import cot_backtest as cb

ETFS = ["QQQ", "XLK", "SMH"]
ES, NQ = cb.ASSETS["SP500"][1], cb.ASSETS["NASDAQ100"][1]
COST = cb.COST

# COT reports published LATE (as-of date range -> date it was actually all public, conservative)
DELAYS = [
    ("2013-10-01", "2013-11-05", "2013-11-08"),   # Oct 2013 government shutdown
    ("2018-12-24", "2019-03-05", "2019-03-08"),   # Dec 2018 - Jan 2019 shutdown + catch-up
    ("2023-01-31", "2023-03-14", "2023-03-24"),   # ION Markets cyber incident
    ("2025-09-30", "2025-12-23", "2025-12-29"),   # Oct-Nov 2025 shutdown + catch-up
]


def spec_net(rows):
    c = rows.sort_values("date").drop_duplicates("date").set_index("date")
    return (c["Noncommercial Positions-Long (All)"] - c["Noncommercial Positions-Short (All)"]) / c["Open Interest (All)"]


def to_daily(weekly, days, fix):
    """Tuesday data -> usable from Saturday (= next trading day), or real publish date if delayed."""
    usable_dates = weekly.index + pd.Timedelta(days=4)
    if fix:
        usable_dates = pd.Series(usable_dates, index=weekly.index)
        for a, b, rel in DELAYS:
            m = (weekly.index >= a) & (weekly.index <= b)
            usable_dates[m] = pd.Timestamp(rel) + pd.Timedelta(days=1)
        usable_dates = pd.DatetimeIndex(usable_dates.values)
    s = pd.Series(weekly.values, index=usable_dates)
    s = s.groupby(level=0).last()
    return s.reindex(days.union(s.index)).ffill().reindex(days)


def minmax_index(x, lookback):
    lo = x.rolling(lookback, min_periods=max(20, lookback // 2)).min()
    hi = x.rolling(lookback, min_periods=max(20, lookback // 2)).max()
    return 100 * (x - lo) / (hi - lo)


def frame(px, index_daily, allow=None):
    df = px.copy()
    df["ret"] = df["close"].pct_change()
    df["cot_index"] = index_daily.values
    if allow is not None:
        df["allow_entry"] = allow.fillna(False).values
    return df


def trade_returns(pos, r):
    ent = pos.attrs["entries"]
    tid = ent.cumsum().where(pos != 0)
    return r.groupby(tid).sum()


def run_sig(df, hold=20):
    kw = dict(lo=20, hi=101, hold_days=hold, stop_pct=None, tp_pct=None, long_only=True, short_only=False)
    return cb.run(df, **kw)


def summarize(rets, poss=None):
    port = pd.DataFrame(rets).fillna(0).mean(axis=1)
    s = cb.stats(port)
    trades, wins = 0, []
    if poss:
        for k in poss:
            tr = trade_returns(poss[k], rets[k])
            trades = max(trades, len(tr))
            wins += list(tr.values)
    s["trades"] = trades
    s["win_%"] = (np.array(wins) > 0).mean() * 100 if wins else np.nan
    return s, port


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    os.system("cls" if os.name == "nt" else "clear")
    print("Loading data...")

    if a.demo:
        px0, es_rows = cb.demo_data(1)
        _, nq_rows = cb.demo_data(2)
        prices = {t: cb.demo_data(10 + i)[0] for i, t in enumerate(ETFS)}
    else:
        cot = cb.load_cot(2005)
        es_rows = cot[cot["code"] == ES]
        nq_rows = cot[cot["code"] == NQ]
        prices = {t: cb.load_price(t, "2005-01-01") for t in ETFS}

    es_net, nq_net = spec_net(es_rows), spec_net(nq_rows)
    es_idx, nq_idx = minmax_index(es_net, 52), minmax_index(nq_net, 52)
    es_turn = es_net.diff() > 0

    tests = {}   # name -> function(ticker) -> (pos, r)

    def cot_test(idx_weekly, fix=False, allow_fn=None, hold=20):
        def f(t):
            px = prices[t]
            d = to_daily(idx_weekly, px.index, fix)
            allow = allow_fn(t, px) if allow_fn else None
            return run_sig(frame(px, d, allow), hold)
        return f

    def price_index(px):
        return minmax_index(px["close"], 252)

    def dip_index(px):        # map drawdown to a 0-100 style index: buy at -10%, exit at -5%
        dd = px["close"] / px["close"].rolling(252, min_periods=120).max() - 1
        return pd.Series(np.where(dd <= -0.10, 0, np.where(dd >= -0.05, 60, 30)), index=px.index).where(dd.notna())

    def price_test(fn):
        def f(t):
            px = prices[t]
            return run_sig(frame(px, fn(px)))
        return f

    in_dip = lambda t, px: price_index(px) < 20
    no_dip = lambda t, px: ~(price_index(px) < 20)
    turn_ok = lambda t, px: to_daily(es_turn.astype(float), px.index, False) > 0
    avg_idx = (es_idx + nq_idx.reindex(es_idx.index).ffill()) / 2

    tests["BASE   COT baseline"] = cot_test(es_idx)
    tests["FIX    + real publish dates"] = cot_test(es_idx, fix=True)
    tests["DIP1   price-only 52w range"] = price_test(price_index)
    tests["DIP2   price-only -10% dip"] = price_test(dip_index)
    tests["AND    COT + price dip"] = cot_test(es_idx, allow_fn=in_dip)
    tests["COTONLY COT, no price dip"] = cot_test(es_idx, allow_fn=no_dip)
    tests["NQ     Nasdaq positioning"] = cot_test(nq_idx)
    tests["AVG    S&P+Nasdaq average"] = cot_test(avg_idx)
    tests["TURN   COT + turning up"] = cot_test(es_idx, allow_fn=turn_ok)
    tests["H10    hold 10 days"] = cot_test(es_idx, hold=10)
    tests["H40    hold 40 days"] = cot_test(es_idx, hold=40)
    tests["H65    hold 65 days"] = cot_test(es_idx, hold=65)

    results = {name: {t: f(t) for t in ETFS} for name, f in tests.items()}

    # trend core and trend + COT override
    def trend_line(px, kind):
        if kind == "sma":
            return px["close"].rolling(200).mean()
        price = px["close"] if kind == "vwap" else (px["high"] + px["low"] + px["close"]) / 3
        vol = px["volume"].replace(0, np.nan)
        return (price * vol).rolling(200, min_periods=150).sum() / vol.rolling(200, min_periods=150).sum()

    def trend_rets(with_cot, kind="sma"):
        out = {}
        for t in ETFS:
            px = prices[t]
            ret = px["close"].pct_change().fillna(0)
            trend = (px["close"] > trend_line(px, kind)).astype(float).shift(1).fillna(0)
            held = trend
            if with_cot:
                cpos, _ = results["BASE   COT baseline"][t]
                held = np.maximum(trend, (cpos > 0).astype(float))
            out[t] = held * ret - held.diff().abs().fillna(0) * COST
        return out

    trend_only, trend_cot = trend_rets(False), trend_rets(True)
    has_vol = all("volume" in prices[t] for t in ETFS)
    extra = []
    if has_vol:
        extra = [("VWAP   200d VWAP trend", trend_rets(False, "vwap")),
                 ("V+COT  VWAP trend + COT", trend_rets(True, "vwap")),
                 ("HLC3   200d VWAP-HLC3 trend", trend_rets(False, "hlc3")),
                 ("H+COT  VWAP-HLC3 + COT", trend_rets(True, "hlc3"))]
    bh = {t: prices[t]["close"].pct_change().fillna(0) for t in ETFS}

    periods = [("2008-2017", "2008-01-01", "2017-12-31"), ("2018-now", "2018-01-01", None),
               ("2008-now (full)", "2008-01-01", None)]

    lines = []
    def out(x=""):
        print(x); lines.append(x)

    os.system("cls" if os.name == "nt" else "clear")
    out(f"ROBUSTNESS TESTS  (QQQ+XLK+SMH, equal money)   {datetime.now():%Y-%m-%d %H:%M}")
    for label, s0, e0 in periods:
        def cut(x):
            x = x[x.index >= pd.Timestamp(s0)]
            return x if e0 is None else x[x.index <= pd.Timestamp(e0)]
        out(f"\n=== {label} ===")
        out(f"  {'test':30s} {'per yr%':>8s} {'sharpe':>7s} {'max_dd%':>8s} {'trades':>7s} {'win%':>6s}")
        for name, res in results.items():
            rets = {t: cut(res[t][1]) for t in ETFS}
            poss = {t: cut(res[t][0]) for t in ETFS}
            for t in ETFS:
                poss[t].attrs["entries"] = cut(res[t][0].attrs["entries"])
            s, _ = summarize(rets, poss)
            out(f"  {name:30s} {s['CAGR_%']:8.1f} {s['sharpe']:7.2f} {s['max_dd_%']:8.1f} {s['trades']:7d} {s['win_%']:6.0f}")
        for name, rr in [("TREND  200-day trend core", trend_only), ("T+COT  trend core + COT", trend_cot)] + extra + [
                         ("B&H    buy and hold", bh)]:
            s, _ = summarize({t: cut(rr[t]) for t in ETFS})
            out(f"  {name:30s} {s['CAGR_%']:8.1f} {s['sharpe']:7.2f} {s['max_dd_%']:8.1f} {'-':>7s} {'-':>6s}")

    # concentration check on baseline (QQQ)
    pos, r = results["BASE   COT baseline"]["QQQ"]
    tr = trade_returns(pos, r)
    tr = tr[tr.index > 0] if len(tr) else tr
    logp = np.log1p(tr)
    top3 = logp.sort_values(ascending=False).head(3)
    share = top3.sum() / logp.sum() * 100 if logp.sum() > 0 else np.nan
    r_ex = r.copy()
    r_ex[(r_ex.index >= "2020-02-15") & (r_ex.index <= "2020-06-30")] = 0
    out("\n=== Baseline checks (QQQ) ===")
    out(f"  trades: {len(tr)}   share of total profit from the best 3 trades: {share:.0f}%  (want < 50%)")
    out(f"  per year WITH 2020 crash/rebound: {cb.stats(r)['CAGR_%']:.1f}%   WITHOUT it: {cb.stats(r_ex)['CAGR_%']:.1f}%")

    out("\nHOW TO READ:")
    out("  * DIP1/DIP2 as good as BASE  -> the edge is mostly 'buy the dip', COT adds little.")
    out("  * COTONLY clearly positive   -> COT gives NEW information beyond price.")
    out("  * FIX much worse than BASE   -> old results used reports before they were published.")
    out("  * A variant is an improvement only if it is better in BOTH 2008-2017 and 2018-now.")
    with open("robustness_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n(saved to robustness_results.txt)")


if __name__ == "__main__":
    main()
