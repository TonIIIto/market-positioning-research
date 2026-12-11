"""
VWAP-HLC3 STRATEGY LAB  (brand new - no COT, no old rules)
==========================================================
VWAP-HLC3 = volume-weighted average of the "typical price" (high + low + close) / 3.

Strategies tested (all LONG or CASH, decided at the close, fees included):
  T20 / T50 / T200   TREND: hold while close > N-day VWAP-HLC3
  CROSS              TREND: hold while 20-day VWAP-HLC3 > 50-day VWAP-HLC3
  MONTH              ANCHORED: hold while close > VWAP-HLC3 anchored at the start of the month
  S20/S50/S200/SCROSS  the SAME trend rules with a normal moving average (no volume),
                     to check whether VWAP adds anything over a plain average
  REVERT             MEAN REVERSION: buy when price is 2 "bands" BELOW the 20-day VWAP
                     (z-score < -2), sell when back to the VWAP (z >= 0) or after 10 days
  BREAK              BREAKOUT: buy when price is 2 bands ABOVE the 20-day VWAP, sell when z < 0

  --intraday         crypto on 1-HOUR bars (Binance), where VWAP is used by day traders:
  DAYVWAP            hold while price > today's VWAP-HLC3 (resets every day at 00:00 UTC)
  DAYREV             buy when 2 bands below today's VWAP, sell at the VWAP or after 12 hours

Each result is split into 2008-2017 and 2018-now. A strategy is only interesting if it
beats buy & hold on Sharpe (return per risk) in BOTH periods on MANY markets.

Run:
  python vwap_lab.py                                  # default mix of stocks, ETFs, metals, crypto
  python vwap_lab.py --tickers STOCKS                 # 40 big US stocks
  python vwap_lab.py --tickers CRYPTO                 # 20 cryptos (daily)
  python vwap_lab.py --tickers SPY,GLD,BTC-USD        # your own list
  python vwap_lab.py --intraday                       # BTC/ETH/SOL 1-hour bars from Binance
  python vwap_lab.py --demo                           # fake data, tests the code
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cot_strategy"))
import cot_backtest as cb

DEFAULT = "SPY,QQQ,IWM,DIA,EEM,TLT,GLD,SLV,XLE,XLF,NVDA,AAPL,MSFT,AMZN,TSLA,JPM,KO,BTC-USD,ETH-USD"


# ---------------------------------------------------------------- indicators
def vwap_hlc3(df, n):
    tp = (df["high"] + df["low"] + df["close"]) / 3
    v = df["volume"].replace(0, np.nan)
    return (tp * v).rolling(n, min_periods=max(5, int(n * 0.75))).sum() / v.rolling(n, min_periods=max(5, int(n * 0.75))).sum()


def anchored_vwap(df, period):
    """VWAP-HLC3 that restarts at the start of every period ('M' month, 'D' day)."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    v = df["volume"].fillna(0)
    key = df.index.to_period(period)
    return (tp * v).groupby(key).cumsum() / v.groupby(key).cumsum().replace(0, np.nan)


def zscore_vs(df, line, n=20):
    d = df["close"] - line
    return d / d.rolling(n, min_periods=10).std()


def revert_positions(z, enter=-2.0, exit_=0.0, max_bars=10, long_on_high=False):
    """state machine: enter when z crosses the band, exit at the line or after max_bars."""
    zz = z.values
    pos = np.zeros(len(zz))
    held, bars = 0, 0
    for i in range(len(zz)):
        if np.isnan(zz[i]):
            pos[i] = held
            continue
        if held:
            bars += 1
            done = (zz[i] < exit_) if long_on_high else (zz[i] >= exit_)
            if done or (max_bars and bars >= max_bars):
                held = 0
        if not held:
            go = (zz[i] > -enter) if long_on_high else (zz[i] < enter)
            if go:
                held, bars = 1, 0
        pos[i] = held
    return pd.Series(pos, index=z.index)


# ---------------------------------------------------------------- engine
def evaluate(df, want, fee, bars_per_year):
    """want = 1/0 decided at bar close -> held during the next bar."""
    held = want.astype(float).shift(1).fillna(0)
    ret = df["close"].pct_change().fillna(0)
    r = held * ret - held.diff().abs().fillna(0) * fee
    return r, held


def metrics(r, held, bars_per_year):
    if len(r) < bars_per_year // 4:
        return None
    eq = (1 + r).cumprod()
    yrs = len(r) / bars_per_year
    sd = r.std()
    buys = ((held > 0) & (held.shift(1, fill_value=0) == 0)).sum()
    return {"cagr": (eq.iloc[-1] ** (1 / yrs) - 1) * 100,
            "sharpe": r.mean() / sd * np.sqrt(bars_per_year) if sd > 0 else 0.0,
            "dd": ((eq / eq.cummax()) - 1).min() * 100,
            "tpy": buys / yrs,
            "inmkt": (held > 0).mean() * 100}


def strategies_daily(df):
    s = {}
    for n in (20, 50, 200):
        s[f"T{n}"] = df["close"] > vwap_hlc3(df, n)
    s["CROSS"] = vwap_hlc3(df, 20) > vwap_hlc3(df, 50)
    s["MONTH"] = df["close"] > anchored_vwap(df, "M")
    z = zscore_vs(df, vwap_hlc3(df, 20))
    s["REVERT"] = revert_positions(z, -2.0, 0.0, 10) > 0
    s["BREAK"] = revert_positions(z, -2.0, 0.0, 0, long_on_high=True) > 0
    # SAME rules with a NORMAL moving average (no volume) - is VWAP actually better?
    sma = lambda n: df["close"].rolling(n, min_periods=int(n * 0.75)).mean()
    s["S20"] = df["close"] > sma(20)
    s["S50"] = df["close"] > sma(50)
    s["S200"] = df["close"] > sma(200)
    s["SCROSS"] = sma(20) > sma(50)
    s["B&H"] = pd.Series(True, index=df.index)
    return s


def strategies_intraday(df):
    s = {}
    day = anchored_vwap(df, "D")
    s["DAYVWAP"] = df["close"] > day
    dev = df["close"] - day
    z = dev / dev.rolling(48, min_periods=24).std()
    s["DAYREV"] = revert_positions(z, -2.0, 0.0, 12) > 0
    s["T24h"] = df["close"] > vwap_hlc3(df, 24)
    s["T7d"] = df["close"] > vwap_hlc3(df, 24 * 7)
    s["B&H"] = pd.Series(True, index=df.index)
    return s


# ---------------------------------------------------------------- data
def binance_1h(symbol, start="2020-01-01"):
    url = "https://fapi.binance.com/fapi/v1/klines"
    t = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    rows = []
    while True:
        r = requests.get(url, params={"symbol": symbol, "interval": "1h", "startTime": t, "limit": 1500}, timeout=20)
        r.raise_for_status()
        b = r.json()
        if not b:
            break
        rows += b
        t = b[-1][0] + 1
        if len(b) < 1500:
            break
        time.sleep(0.15)
    df = pd.DataFrame(rows).iloc[:, :6]
    df.columns = ["t", "open", "high", "low", "close", "volume"]
    df.index = pd.to_datetime(df["t"], unit="ms")
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def demo(seed, freq="B", n=None):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2008-01-01", "2026-12-01") if freq == "B" else pd.date_range("2022-01-01", periods=n, freq="h")
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012 if freq == "B" else 0.004, len(idx))))
    w = rng.uniform(0.002, 0.015, len(idx))
    return pd.DataFrame({"open": c, "high": c * (1 + w), "low": c * (1 - w), "close": c,
                         "volume": rng.uniform(1e6, 5e6, len(idx))}, index=idx)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=DEFAULT)
    ap.add_argument("--start", default="2008-01-01")
    ap.add_argument("--split", default="2018-01-01")
    ap.add_argument("--intraday", action="store_true")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    os.system("cls" if os.name == "nt" else "clear")

    if a.intraday:
        assets = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
        bpy, split = 24 * 365, "2023-07-01"
        fee = 0.0005
    else:
        tk = a.tickers.upper()
        for k, v in cb.PRESETS.items():
            tk = tk.replace(k, v)
        assets = [x.strip() for x in tk.split(",") if x.strip()]
        bpy, split = 252, a.split

    rows, lines = [], []
    def out(x=""):
        print(x); lines.append(x)

    for k, name in enumerate(assets):
        print(f"  loading {name} ...", flush=True)
        try:
            if a.demo:
                df = demo(k, "h" if a.intraday else "B", 24 * 365 * 4)
            elif a.intraday:
                df = binance_1h(name)
            else:
                df = cb.load_price(name, a.start)
                if "volume" not in df or df["volume"].fillna(0).sum() == 0:
                    print(f"    {name}: no volume data, skipped"); continue
            if not a.intraday:
                df = df[df.index >= a.start]
                is_crypto = name.endswith("-USD")
                fee = 0.001 if is_crypto else cb.COST
                bpy = 365 if is_crypto else 252
            strats = strategies_intraday(df) if a.intraday else strategies_daily(df)
            for sname, want in strats.items():
                r, held = evaluate(df, want.fillna(False), fee, bpy)
                for per, m in [("old", r.index < split), ("new", r.index >= split)]:
                    mm = metrics(r[m], held[m], bpy)
                    if mm:
                        rows.append({"asset": name, "strategy": sname, "period": per, **mm})
        except Exception as e:
            print(f"    {name} failed: {e}")

    res = pd.DataFrame(rows)
    if res.empty:
        print("no results"); return
    os.system("cls" if os.name == "nt" else "clear")
    old_lbl = f"{a.start[:4]}-{int(split[:4]) - 1}" if not a.intraday else "2020-mid 2023"
    new_lbl = f"{split[:4]}-now" if not a.intraday else "mid 2023-now"
    out(f"VWAP-HLC3 LAB  {'(1-hour crypto)' if a.intraday else '(daily)'}   periods: OLD={old_lbl}  NEW={new_lbl}\n")

    # per asset table (sharpe old/new)
    piv = res.pivot_table(index=["asset"], columns=["strategy", "period"], values="sharpe")
    strat_names = [s for s in res["strategy"].unique()]
    out("SHARPE per market (old / new). Higher = better return per risk. Compare with B&H column.")
    hdr = f"  {'market':9s}" + "".join(f"{s:>13s}" for s in strat_names)
    out(hdr)
    for asset in piv.index:
        line = f"  {asset:9s}"
        for s in strat_names:
            o = piv.get((s, "old"), pd.Series()).get(asset, np.nan)
            n = piv.get((s, "new"), pd.Series()).get(asset, np.nan)
            line += f"  {o:5.2f}/{n:5.2f}" if not (np.isnan(o) and np.isnan(n)) else f"{'-':>13s}"
        out(line)

    # summary per strategy
    out("\nSUMMARY per strategy (averages over all markets)")
    out(f"  {'strategy':9s} {'per yr% old':>11s} {'new':>6s} {'sharpe old':>11s} {'new':>6s} {'max dd%':>8s} {'buys/yr':>8s} {'in mkt%':>8s}  {'beats B&H sharpe in BOTH':>25s}")
    bh = res[res.strategy == "B&H"].set_index(["asset", "period"])["sharpe"]
    for s in strat_names:
        d = res[res.strategy == s]
        g = d.groupby("period").mean(numeric_only=True)
        wins, total = 0, 0
        for asset in d.asset.unique():
            try:
                so = d[(d.asset == asset) & (d.period == "old")]["sharpe"].iloc[0]
                sn = d[(d.asset == asset) & (d.period == "new")]["sharpe"].iloc[0]
                bo, bn = bh[(asset, "old")], bh[(asset, "new")]
            except (IndexError, KeyError):
                continue
            total += 1
            wins += (so > bo) and (sn > bn)
        gg = lambda p, c: g.loc[p, c] if p in g.index else np.nan
        both = f"{wins}/{total} markets" if s != "B&H" else "-"
        out(f"  {s:9s} {gg('old','cagr'):11.1f} {gg('new','cagr'):6.1f} {gg('old','sharpe'):11.2f} {gg('new','sharpe'):6.2f} "
            f"{d['dd'].mean():8.1f} {d['tpy'].mean():8.1f} {d['inmkt'].mean():8.0f}  {both:>25s}")
    if not a.intraday:
        out("\nVWAP vs NORMAL AVERAGE (same rule): on how many markets is VWAP's Sharpe higher? (new period / old period)")
        for v_, s_ in [("T20", "S20"), ("T50", "S50"), ("T200", "S200"), ("CROSS", "SCROSS")]:
            cnt = []
            for per in ("new", "old"):
                dv = res[(res.strategy == v_) & (res.period == per)].set_index("asset")["sharpe"]
                ds = res[(res.strategy == s_) & (res.period == per)].set_index("asset")["sharpe"]
                j = dv.index.intersection(ds.index)
                cnt.append(f"{int((dv[j] > ds[j]).sum())}/{len(j)}")
            out(f"  {v_:6s} vs {s_:7s}:  VWAP better on {cnt[0]} (new)   {cnt[1]} (old)    ~half = no real difference")
    out("\nHOW TO READ: a strategy is promising only if 'beats B&H sharpe in BOTH' is high (like 60%+ of markets).")
    out("If it is around 25% or lower, it is no better than chance. Lower max dd% with similar Sharpe is also a plus.")
    with open("vwap_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n(saved to vwap_results.txt)")


if __name__ == "__main__":
    main()
