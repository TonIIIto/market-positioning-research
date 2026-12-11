"""
COT positioning backtest (stocks, gold, silver, oil, crypto)
============================================================
Same idea as the crypto funding strategy, but for big traditional markets.

Data:
  - Positioning: CFTC "Commitments of Traders" (COT) report, free, weekly, since 1986.
    It shows how many LONG and SHORT futures contracts the SPECULATORS (hedge funds / traders) hold.
  - Prices: Yahoo Finance (free, via yfinance).

Signal ("COT index", 0-100):
  where is the speculators' net position (longs - shorts, as % of all open contracts)
  compared with the last 3 years?   0 = most bearish in 3 years,  100 = most bullish in 3 years.
  Contrarian rule:
    LONG  when COT index < 10   (speculators extremely bearish -> crowded short)
    SHORT when COT index > 90   (speculators extremely bullish -> crowded long)
  Exit after --hold weeks, or when the index gets back to 50, or stop-loss / take-profit.

IMPORTANT: COT data is "as of Tuesday" but only published on Friday,
so the script only uses it from the next trading day after Friday (no peeking into the future).

Run:
  pip install requests pandas numpy matplotlib yfinance
  python cot_backtest.py                                   # all markets
  python cot_backtest.py --assets SP500,GOLD,SILVER --long-only
  python cot_backtest.py --assets GOLD --start 2010-01-01 --end 2019-12-31     # tune on these years
  python cot_backtest.py --assets GOLD --start 2020-01-01                      # test on unseen years
  python cot_backtest.py --demo                            # fake data, tests the code without internet

Not financial advice. Don't trade real money (and never with leverage) from a backtest.
"""

import argparse
import io
import os
import sys
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import requests

CACHE = "cot_data"
OVERLAY = {"core": 0.0, "cash": 0.0}
COST = 0.0003          # 0.03% per side (ETF/futures fees + slippage)

#            name          yahoo ticker   CFTC code   description
ASSETS = {
    "SP500":     ("SPY",      "13874A", "S&P 500 (E-mini futures positioning, SPY price)"),
    "NASDAQ100": ("QQQ",      "209742", "Nasdaq-100 (E-mini, QQQ price)"),
    "GOLD":      ("GLD",      "088691", "Gold (COMEX, GLD price)"),
    "SILVER":    ("SLV",      "084691", "Silver (COMEX, SLV price)"),
    "OIL":       ("CL=F",     "067651", "WTI crude oil (NYMEX)"),
    "COPPER":    ("HG=F",     "085692", "Copper (COMEX)"),
    "EURO":      ("EURUSD=X", "099741", "Euro FX"),
    "BITCOIN":   ("BTC-USD",  "133741", "Bitcoin (CME futures positioning)"),
    "ETHER":     ("ETH-USD",  "146021", "Ether (CME futures positioning)"),
}
PRESETS = {
    "STOCKS": "AAPL,MSFT,NVDA,AMZN,GOOGL,META,TSLA,AVGO,JPM,V,MA,UNH,XOM,LLY,COST,HD,PG,JNJ,NFLX,AMD,"
              "CRM,ORCL,ADBE,INTC,QCOM,BAC,WMT,KO,PEP,DIS,CSCO,NKE,MCD,BA,CAT,GS,IBM,TXN,MU,PYPL",
    "CRYPTO": "BTC-USD,ETH-USD,SOL-USD,BNB-USD,XRP-USD,ADA-USD,DOGE-USD,AVAX-USD,LINK-USD,DOT-USD,"
              "LTC-USD,BCH-USD,TRX-USD,ATOM-USD,XLM-USD,ETC-USD,FIL-USD,UNI-USD,AAVE-USD,NEAR-USD",
    "ETFS":   "SPY,QQQ,DIA,IWM,XLK,XLF,XLE,XLV,XLY,XLI,SMH,ARKK,EEM,EFA,TLT",
}
NO_COT = {"NVDA": "single stocks have no COT report (no free long/short history). "
                  "NASDAQ100 is the closest proxy (NVDA is its biggest stock)."}


# ---------------------------------------------------------------- data
def _cot_year(year):
    """Legacy futures-only COT file for one year (cached)."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"cot_{year}.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype=str)
    url = f"https://www.cftc.gov/files/dea/history/deacot{year}.zip"
    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    if r.status_code != 200:
        return None
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), dtype=str, low_memory=False)
    if year < datetime.now().year:                 # don't cache the current (still growing) year
        df.to_csv(path, index=False)
    return df


def load_cot(start_year):
    frames = []
    for y in range(start_year, datetime.now().year + 1):
        print(f"  COT {y}...", end="\r")
        d = _cot_year(y)
        if d is not None:
            frames.append(d)
    if not frames:
        raise RuntimeError("could not download COT data from cftc.gov")
    cot = pd.concat(frames)
    cot.columns = [c.strip() for c in cot.columns]
    cot["code"] = cot["CFTC Contract Market Code"].str.strip()
    cot["date"] = pd.to_datetime(cot["As of Date in Form YYYY-MM-DD"].str.strip())
    for c in ["Open Interest (All)", "Noncommercial Positions-Long (All)", "Noncommercial Positions-Short (All)"]:
        cot[c] = pd.to_numeric(cot[c].str.replace(",", "").str.strip(), errors="coerce")
    return cot


def load_price(ticker, start):
    import yfinance as yf
    p = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if p.empty:
        raise RuntimeError(f"no price data for {ticker}")
    if isinstance(p.columns, pd.MultiIndex):
        p.columns = p.columns.get_level_values(0)
    cols = ["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in p.columns else [])
    return p[cols].rename(columns=str.lower).dropna(subset=["close"])


def demo_data(seed):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2008-01-01", "2026-12-01")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx))))
    px = pd.DataFrame({"open": close, "high": close * 1.008, "low": close * 0.992, "close": close,
                       "volume": rng.uniform(1e6, 5e6, len(idx))}, index=idx)
    w = pd.date_range(idx[0], idx[-1], freq="W-TUE")
    net = np.cumsum(rng.normal(0, 0.02, len(w)))
    oi = np.full(len(w), 1e6)
    longs = (0.3 + 0.1 * np.tanh(net)) * oi
    shorts = (0.3 - 0.1 * np.tanh(net)) * oi
    cot = pd.DataFrame({"date": w, "Open Interest (All)": oi,
                        "Noncommercial Positions-Long (All)": longs,
                        "Noncommercial Positions-Short (All)": shorts})
    return px, cot


# ---------------------------------------------------------------- signal
def build(px, cot_rows, lookback_weeks=156):
    c = cot_rows.sort_values("date").drop_duplicates("date").set_index("date")
    net = (c["Noncommercial Positions-Long (All)"] - c["Noncommercial Positions-Short (All)"]) / c["Open Interest (All)"]
    lo = net.rolling(lookback_weeks, min_periods=52).min()
    hi = net.rolling(lookback_weeks, min_periods=52).max()
    idx = 100 * (net - lo) / (hi - lo)
    # Tuesday data -> published Friday -> usable from next trading day (Saturday = +4 days, then ffill)
    idx.index = idx.index + pd.Timedelta(days=4)
    df = px.copy()
    df["ret"] = df["close"].pct_change()
    df["cot_index"] = idx.reindex(df.index.union(idx.index)).ffill().reindex(df.index)
    return df


def run(df, lo, hi, hold_days, stop_pct, tp_pct, long_only, short_only, exit_mid=True,
        size_by_strength=False, trend=None, trail=None, vix_mode=None):
    """Bar-by-bar simulation. Signal at close -> enter at that close -> hold from next bar.
    Extra options:
      size_by_strength : bet more when fear is more extreme (index 0-5 full, 5-10 2/3, else 1/3)
      trend            : only buy if close > N-day average (price stopped falling)
      trail            : trailing stop, sell if price drops trail% from the best price since entry
      vix_mode         : 'or'  -> buy on COT panic OR VIX panic,  'and' -> only when BOTH panic
    """
    o, h, l, c = (df[k].values for k in ["open", "high", "low", "close"])
    ci = df["cot_index"].values
    vp = df["vix_panic"].values if "vix_panic" in df else np.zeros(len(df), bool)
    allow = df["allow_entry"].values.astype(bool) if "allow_entry" in df else np.ones(len(df), bool)
    sma = df["close"].rolling(trend).mean().values if trend else None
    n = len(df)
    held, sret = np.zeros(n), np.zeros(n)
    events = np.zeros(n)                     # size bought/sold in each bar (for fees)
    entries = np.zeros(n, bool)
    side, size, entry, days, stop_px, tp_px, peak, by_cot = 0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, False
    for i in range(1, n):
        if side:
            held[i] = side * size
            days += 1
            ex = None
            if stop_pct:
                if side == 1 and l[i] <= stop_px: ex = min(stop_px, o[i])
                if side == -1 and h[i] >= stop_px: ex = max(stop_px, o[i])
            if ex is None and trail and side == 1:
                tstop = peak * (1 - trail / 100)
                if l[i] <= tstop: ex = min(tstop, o[i])
            if ex is None and tp_pct:
                if side == 1 and h[i] >= tp_px: ex = max(tp_px, o[i])
                if side == -1 and l[i] <= tp_px: ex = min(tp_px, o[i])
            if ex is not None:
                sret[i] = (ex / c[i - 1] - 1) * side * size
                events[i] += size
                side = 0
            else:
                sret[i] = (c[i] / c[i - 1] - 1) * side * size
                peak = max(peak, c[i])
                back = exit_mid and by_cot and ((side == 1 and ci[i] >= 50) or (side == -1 and ci[i] <= 50))
                if back or days >= hold_days:
                    events[i] += size
                    side = 0
        if side == 0 and not np.isnan(ci[i]) and allow[i]:
            cot_long = ci[i] < lo
            if vix_mode == "or":
                go_long = cot_long or vp[i]
            elif vix_mode == "and":
                go_long = cot_long and vp[i]
            else:
                go_long = cot_long
            want = 1 if go_long else (-1 if ci[i] > hi else 0)
            if (want == 1 and short_only) or (want == -1 and long_only):
                want = 0
            if want == 1 and trend and not (c[i] > sma[i]):
                want = 0                       # still falling -> don't catch the knife
            if want:
                if size_by_strength and want == 1:
                    x = ci[i] if cot_long else lo   # VIX-only entries get the smallest size
                    size = 1.0 if x < 5 else (2 / 3 if x < 10 else 1 / 3)
                else:
                    size = 1.0
                side, entry, days, peak, by_cot = want, c[i], 0, c[i], (cot_long or want == -1)
                events[i] += size
                entries[i] = True
                stop_px = entry * (1 - side * stop_pct / 100) if stop_pct else 0
                tp_px = entry * (1 + side * tp_pct / 100) if tp_pct else 0
    pos = pd.Series(held, index=df.index)
    pos.attrs["entries"] = pd.Series(entries, index=df.index).shift(1, fill_value=False)
    fees = pd.Series(events, index=df.index) * COST
    return pos, pd.Series(sret, index=df.index) - fees


def overlay(df, pos, r, core=0.0, cash_yield=0.0):
    """core: fraction always invested in the asset (e.g. 0.7). The signal trades the rest.
       cash_yield: yearly %% earned on money that is not invested (money-market fund)."""
    idle = (1 - pos.abs()).clip(lower=0)
    signal_part = r + idle * (cash_yield / 100 / 252)
    return core * df["ret"].fillna(0) + (1 - core) * signal_part


def stats(r, pos=None):
    eq = (1 + r).cumprod()
    yrs = max(len(r) / 252, 1e-9)
    out = {"total_%": (eq.iloc[-1] - 1) * 100, "CAGR_%": (eq.iloc[-1] ** (1 / yrs) - 1) * 100,
           "sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0,
           "max_dd_%": ((eq / eq.cummax()) - 1).min() * 100}
    if pos is not None:
        ent = pos.attrs.get("entries", (pos != 0) & (pos.shift(1).fillna(0) == 0))
        tid = ent.cumsum().where(pos != 0)
        tr = r.groupby(tid).sum()
        out.update({"trades": int(ent.sum()), "hit_rate_%": (tr > 0).mean() * 100 if len(tr) else 0,
                    "time_in_market_%": (pos != 0).mean() * 100})
    return out


def random_baseline(df, pos, kw, runs=300, seed=0):
    rng = np.random.default_rng(seed)
    ent = pos.attrs.get("entries", (pos != 0) & (pos.shift(1).fillna(0) == 0))
    n_tr, n_long = int(ent.sum()), int((ent & (pos > 0)).sum())
    valid = np.where(~np.isnan(df["cot_index"].values))[0]
    if n_tr == 0 or len(valid) < n_tr:
        return np.array([0.0])
    res = []
    for _ in range(runs):
        fake = df.copy()
        ci = np.full(len(df), 50.0)
        pick = rng.choice(valid, n_tr, replace=False)
        ci[pick[:n_long]] = 0.0
        ci[pick[n_long:]] = 100.0
        fake["cot_index"] = ci
        kw2 = dict(kw); kw2["vix_mode"] = None; kw2["trend"] = None
        p, r = run(fake, exit_mid=False, **kw2)
        r = overlay(fake, p, r, OVERLAY["core"], OVERLAY["cash"])
        res.append(((1 + r).prod() - 1) * 100)
    return np.array(res)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=",".join(ASSETS), help="comma list: " + ",".join(ASSETS))
    ap.add_argument("--start", default="2008-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--low", type=float, default=10, help="go LONG when COT index below this")
    ap.add_argument("--high", type=float, default=90, help="go SHORT when COT index above this")
    ap.add_argument("--hold", type=int, default=4, help="max weeks to hold")
    ap.add_argument("--stop", type=float, default=None, help="stop-loss %%")
    ap.add_argument("--tp", type=float, default=None, help="take-profit %%")
    ap.add_argument("--tickers", default=None,
                    help="trade these Yahoo tickers (or STOCKS / CRYPTO / ETFS presets) using --signal-from's COT signal")
    ap.add_argument("--signal-from", default=None, help="COT market used as signal for --tickers (default SP500, or BITCOIN for crypto)")
    ap.add_argument("--lookback", type=int, default=156, help="COT index lookback in weeks (default 156 = 3 years)")
    ap.add_argument("--size-by-strength", action="store_true", help="bet more when fear is more extreme")
    ap.add_argument("--vix", choices=["or", "and"], default=None, help="add VIX panic signal: 'or' = more trades, 'and' = stronger trades")
    ap.add_argument("--vix-pct", type=float, default=90, help="VIX panic = VIX above this percentile of the last year (default 90)")
    ap.add_argument("--trend-filter", type=int, default=None, help="only buy if price > N-day average, e.g. 10")
    ap.add_argument("--trail", type=float, default=None, help="trailing stop %% from best price, e.g. 5")
    ap.add_argument("--core", type=float, default=0.0, help="fraction ALWAYS invested, e.g. 0.7 (signal trades the rest)")
    ap.add_argument("--cash-yield", type=float, default=0.0, help="yearly %% earned on idle money, e.g. 2.5")
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--short-only", action="store_true")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    os.system("cls" if os.name == "nt" else "clear")

    class Tee:
        def __init__(self, *f): self.f = f
        def write(self, x):
            for f in self.f: f.write(x)
        def flush(self):
            for f in self.f: f.flush()
    log = open("cot_results.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)

    names = [x.strip().upper() for x in a.assets.split(",")]
    cot = None
    if not a.demo:
        print("Downloading COT reports from cftc.gov (cached after the first run)...")
        # need ~3 years before start for the index lookback
        cot = load_cot(int(a.start[:4]) - 3)
        print(" " * 30)

    kw = dict(lo=a.low, hi=a.high, hold_days=a.hold * 5, stop_pct=a.stop, tp_pct=a.tp,
              long_only=a.long_only, short_only=a.short_only, size_by_strength=a.size_by_strength,
              trend=a.trend_filter, trail=a.trail, vix_mode=a.vix)
    OVERLAY["core"], OVERLAY["cash"] = a.core, a.cash_yield

    vix = None
    if a.vix and not a.demo:
        import yfinance as yf
        v = yf.download("^VIX", start=str(int(a.start[:4]) - 2) + "-01-01", progress=False)
        if isinstance(v.columns, pd.MultiIndex):
            v.columns = v.columns.get_level_values(0)
        vc = v["Close"].dropna()
        vix = vc > vc.rolling(252, min_periods=120).quantile(a.vix_pct / 100)

    # build the list of jobs: (label, yahoo ticker, COT code, description)
    jobs = []
    if a.tickers:
        tick = a.tickers.upper()
        for key, lst in PRESETS.items():
            tick = tick.replace(key, lst)
        tickers = [t.strip() for t in tick.split(",") if t.strip()]
        for t in tickers:
            src = (a.signal_from or ("BITCOIN" if t.endswith("-USD") else "SP500")).upper()
            if src not in ASSETS:
                print(f"unknown --signal-from {src}"); return
            jobs.append((t, t, ASSETS[src][1], f"signal: {src} speculators"))
    else:
        for name in names:
            if name in NO_COT:
                print(f"\n=== {name}: skipped - {NO_COT[name]}"); continue
            if name not in ASSETS:
                print(f"\n=== {name}: unknown. Options: {', '.join(ASSETS)}"); continue
            jobs.append((name, ASSETS[name][0], ASSETS[name][1], ASSETS[name][2]))

    runs = 300 if len(jobs) <= 10 else 100
    summary, all_r = [], {}
    for k, (name, ticker, code, desc) in enumerate(jobs):
        try:
            if a.demo:
                px, rows = demo_data(k)
            else:
                px = load_price(ticker, str(int(a.start[:4]) - 3) + "-01-01")
                rows = cot[cot["code"] == code]
                if rows.empty:
                    print(f"\n=== {name}: no COT rows for code {code}"); continue
            df = build(px, rows, a.lookback)
            if a.vix:
                if a.demo:
                    df["vix_panic"] = np.random.default_rng(k).random(len(df)) > 0.97
                else:
                    df["vix_panic"] = vix.reindex(df.index).ffill().fillna(False).astype(bool).values
            df = df[df.index >= pd.Timestamp(a.start)]
            if a.end:
                df = df[df.index <= pd.Timestamp(a.end)]
            if len(df) < 100:
                print(f"\n=== {name}: not enough data"); continue
            pos, r = run(df, **kw)
            r = overlay(df, pos, r, a.core, a.cash_yield)
            s_ = stats(r, pos)
            bh = stats(df["ret"].fillna(0))
            rand = random_baseline(df, pos, kw, runs=runs)
            beats = np.mean(rand < s_["total_%"]) * 100
            all_r[name] = r

            print(f"\n=== {name}  ({desc})  {df.index[0].date()} -> {df.index[-1].date()} ===")
            print(f"  total {s_['total_%']:.1f}%  sharpe {s_['sharpe']:.2f}  max_dd {s_['max_dd_%']:.1f}%  "
                  f"trades {s_['trades']}  win {s_['hit_rate_%']:.0f}%  in market {s_['time_in_market_%']:.0f}%")
            print(f"  buy&hold {bh['total_%']:.1f}%  |  beats {beats:.0f}% of random runs (median {np.median(rand):.1f}%)")
            summary.append((name, s_["total_%"], s_["sharpe"], s_["trades"], beats, bh["total_%"], s_["hit_rate_%"]))
        except Exception as e:
            print(f"\n=== {name}: failed ({e})")

    if summary:
        print("\n================ SUMMARY ================")
        print(f"  {'market':10s} {'total%':>8s} {'sharpe':>7s} {'trades':>7s} {'win%':>6s} {'beats_rand%':>12s} {'buy&hold%':>10s}")
        for n_, t, sh, tr, b, bh, w in sorted(summary, key=lambda x: -x[4]):
            flag = "  <-- promising" if b >= 95 and t > 0 else ""
            print(f"  {n_:10s} {t:8.1f} {sh:7.2f} {tr:7d} {w:6.0f} {b:12.0f} {bh:10.1f}{flag}")
        traded = [x for x in summary if x[3] > 0]
        if traded:
            bts = np.array([x[4] for x in traded])
            print(f"\n  Markets traded: {len(traded)}   total trades: {sum(x[3] for x in traded)}")
            print(f"  Beat random >50%: {np.mean(bts > 50)*100:.0f}% of markets   >90%: {np.mean(bts >= 90)*100:.0f}%   "
                  f"(if the signal were useless, expect about 50% and 10%)")
        if len(all_r) >= 1:
            port = pd.DataFrame(all_r).fillna(0).mean(axis=1)      # equal money in every market
            ps = stats(port)
            print(f"  PORTFOLIO (equal money in all): total {ps['total_%']:.1f}%  CAGR {ps['CAGR_%']:.1f}%  "
                  f"sharpe {ps['sharpe']:.2f}  max_dd {ps['max_dd_%']:.1f}%")
        print("\n  Rule of thumb: only 'promising' if it beats >=95% of random runs AND works on several markets.")
    print("\n(Results also saved in cot_results.txt)")
    sys.stdout = sys.__stdout__
    log.close()


if __name__ == "__main__":
    main()
