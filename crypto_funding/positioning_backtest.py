"""
Positioning backtest: funding-rate fade + open interest + taker flow (CVD)
==========================================================================
Idea (from research): when traders are too crowded on one side, price often
moves against them.
  - Funding rate  -> which side pays to stay in (crowded longs = high funding)
  - Open interest -> are NEW positions being opened or closed?
  - Taker flow    -> are market buyers or sellers more aggressive (CVD)?

Rules (4h bars):
  SHORT when funding z-score > +2   AND OI jumped (new longs piling in) AND price stalling
  LONG  when funding z-score < -2   AND OI fell (longs/shorts already flushed)
  Optional CVD confirm: long needs buyers stepping in, short needs sellers.
  Exit after 24h, or when funding z-score goes back to 0, or 2xATR stop-loss.

Run:
  pip install requests pandas numpy matplotlib
  python positioning_backtest.py                 # BTCUSDT, funding + CVD (fast)
  python positioning_backtest.py --oi            # also download open interest (slower, cached)
  python positioning_backtest.py --symbol ETHUSDT --start 2021-01-01 --oi --cvd
  python positioning_backtest.py --start 2021-01-01 --end 2023-12-31   # tune on these years only
  python positioning_backtest.py --start 2024-01-01                     # then test on unseen years
  python positioning_backtest.py --demo          # fake data, just to test the code

Not financial advice. Do NOT trade real money (and never with leverage) from a backtest.
"""

import argparse
import io
import os
import time
import zipfile
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

FAPI = "https://fapi.binance.com"
VISION = "https://data.binance.vision/data/futures/um/daily/metrics"
BAR = "4h"
BARS_PER_DAY = 6
FEE = 0.0005        # 0.05% taker fee per side
SLIP = 0.0002       # 0.02% slippage per side
CACHE = "data"


# ---------------------------------------------------------------- data download
def _ms(date_str):
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def fetch_klines(symbol, start):
    """4h candles incl. taker-buy volume (free, full history)."""
    rows, t = [], _ms(start)
    while True:
        r = requests.get(f"{FAPI}/fapi/v1/klines",
                         params={"symbol": symbol, "interval": BAR, "startTime": t, "limit": 1500}, timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        t = batch[-1][0] + 1
        if len(batch) < 1500:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time",
                                     "qv", "trades", "taker_buy", "taker_buy_qv", "ignore"])
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume", "taker_buy"]:
        df[c] = df[c].astype(float)
    return df.set_index("time")[["open", "high", "low", "close", "volume", "taker_buy"]]


def fetch_funding(symbol, start):
    """Settled 8h funding rates (free, full history)."""
    rows, t = [], _ms(start)
    while True:
        r = requests.get(f"{FAPI}/fapi/v1/fundingRate",
                         params={"symbol": symbol, "startTime": t, "limit": 1000}, timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        t = batch[-1]["fundingTime"] + 1
        if len(batch) < 1000:
            break
        time.sleep(0.2)
    f = pd.DataFrame(rows)
    f["time"] = pd.to_datetime(f["fundingTime"], unit="ms", utc=True)
    f["rate"] = f["fundingRate"].astype(float)
    return f.set_index("time")["rate"]


def _oi_day(symbol, d, session):
    """Download one day's metrics file into the cache (safe to interrupt)."""
    path = os.path.join(CACHE, f"{symbol}-metrics-{d}.csv")
    if os.path.exists(path):
        return path
    for attempt in range(3):
        try:
            r = session.get(f"{VISION}/{symbol}/{symbol}-metrics-{d}.zip", timeout=20)
            tmp = path + ".tmp"
            if r.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    with open(tmp, "wb") as out:
                        out.write(z.read(z.namelist()[0]))
            elif r.status_code == 404:
                open(tmp, "w").close()           # day not available, remember it
            else:
                raise RuntimeError(r.status_code)
            os.replace(tmp, path)                # only appears when complete
            return path
        except Exception:
            time.sleep(1 + attempt)
    return None


def fetch_oi(symbol, start, end, workers=32):
    """Open interest from data.binance.vision daily 'metrics' files.
    Downloads many days IN PARALLEL and caches them in ./data."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    os.makedirs(CACHE, exist_ok=True)
    d0, d1 = datetime.strptime(start, "%Y-%m-%d"), datetime.strptime(end, "%Y-%m-%d")
    days = [(d0 + timedelta(days=i)).strftime("%Y-%m-%d") for i in range((d1 - d0).days + 1)]
    todo = [d for d in days if not os.path.exists(os.path.join(CACHE, f"{symbol}-metrics-{d}.csv"))]
    print(f"  {len(days) - len(todo)} days cached, downloading {len(todo)} with {workers} parallel connections...")

    local = threading.local()
    def get(d):
        if not hasattr(local, "s"):
            local.s = requests.Session()
        return _oi_day(symbol, d, local.s)

    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in as_completed([ex.submit(get, d) for d in todo]):
            done += 1
            if done % 100 == 0 or done == len(todo):
                print(f"    {done}/{len(todo)}  ({time.time() - t0:.0f}s)")

    frames = []
    for d in days:
        path = os.path.join(CACHE, f"{symbol}-metrics-{d}.csv")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            try:
                frames.append(pd.read_csv(path))
            except Exception:
                os.remove(path)                  # broken file -> re-download next run
    if not frames:
        return None
    m = pd.concat(frames)
    m["time"] = pd.to_datetime(m["create_time"], utc=True)
    return m.set_index("time")["sum_open_interest_value"].astype(float).sort_index()


def demo_data(n_days=1500, seed=1):
    """Random-walk fake data so you can test the code without internet."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n_days * BARS_PER_DAY, freq="4h", tz="UTC")
    close = 30000 * np.exp(np.cumsum(rng.normal(0, 0.012, len(idx))))
    vol = rng.uniform(5000, 15000, len(idx))
    k = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                      "volume": vol, "taker_buy": vol * rng.uniform(0.4, 0.6, len(idx))}, index=idx)
    fidx = pd.date_range(idx[0], idx[-1], freq="8h", tz="UTC")
    funding = pd.Series(0.0001 + np.cumsum(rng.normal(0, 0.00005, len(fidx))) * 0.1, index=fidx)
    oi = pd.Series(1e9 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    return k, funding, oi


# ---------------------------------------------------------------- features
def build_features(k, funding, oi):
    df = k.copy()
    df["ret"] = df["close"].pct_change()

    # Funding: z-score vs trailing 90 days (270 settlements), only SETTLED values (no lookahead)
    fz = (funding - funding.rolling(270, min_periods=90).mean()) / funding.rolling(270, min_periods=90).std()
    df["funding_z"] = fz.reindex(df.index, method="ffill")
    # funding paid/received during each bar (settlements inside the bar)
    fsum = funding.groupby(funding.index.floor(BAR)).sum()
    df["funding_in_bar"] = fsum.reindex(df.index).fillna(0)

    # Taker flow / CVD: delta = buy volume - sell volume
    delta = 2 * df["taker_buy"] - df["volume"]
    df["taker_imb_24h"] = delta.rolling(BARS_PER_DAY).sum() / df["volume"].rolling(BARS_PER_DAY).sum()

    # Price momentum + ATR for stop-loss
    df["ret_24h"] = df["close"].pct_change(BARS_PER_DAY)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift()).abs(),
                    (df["low"] - df["close"].shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()

    # Open interest: 24h % change and its z-score (90 days)
    if oi is not None:
        oi4 = oi.resample(BAR).last().reindex(df.index, method="ffill")
        df["oi_chg_24h"] = oi4.pct_change(BARS_PER_DAY)
        w = 90 * BARS_PER_DAY
        df["oi_z"] = (df["oi_chg_24h"] - df["oi_chg_24h"].rolling(w, min_periods=60).mean()) / \
                     df["oi_chg_24h"].rolling(w, min_periods=60).std()
    return df


# ---------------------------------------------------------------- strategy
def signals(df, use_oi, use_cvd, z=2.0):
    short = df["funding_z"] > z
    long = df["funding_z"] < -z
    short &= df["ret_24h"] <= 0                       # price stalling while longs pay a lot
    if use_oi:
        short &= df["oi_z"] > 1                        # new longs piling in
        long &= df["oi_chg_24h"] < 0                   # positions already flushed
    if use_cvd:
        short &= df["taker_imb_24h"] < 0               # sellers getting aggressive
        long &= df["taker_imb_24h"] > 0                # buyers stepping in
    return long.fillna(False), short.fillna(False)


def run(df, long_sig, short_sig, hold=BARS_PER_DAY, atr_mult=2.0, stop_pct=None, tp_pct=None, funding_exit=True):
    """Bar-by-bar simulation. Signal at bar close -> enter at that close -> hold from the next bar.
    Stop-loss / take-profit are checked INSIDE each bar using its high/low and filled at the exact level
    (if both are touched in the same bar we assume the stop hit first = conservative).
    Returns (position held during each bar, price return of the strategy for each bar)."""
    o, h, l, c = (df[k].values for k in ["open", "high", "low", "close"])
    atr, fz = df["atr"].values, df["funding_z"].values
    L, S = long_sig.values, short_sig.values
    n = len(df)
    held, sret = np.zeros(n), np.zeros(n)
    side, entry, stop_px, tp_px, bars = 0, 0.0, 0.0, 0.0, 0
    for i in range(1, n):
        if side != 0:                                   # we hold a position during bar i
            held[i] = side
            bars += 1
            exit_px = None
            if side == 1:
                if o[i] <= stop_px: exit_px = o[i]       # gapped through the stop
                elif l[i] <= stop_px: exit_px = stop_px
                elif tp_px and h[i] >= tp_px: exit_px = max(tp_px, o[i])
            else:
                if o[i] >= stop_px: exit_px = o[i]
                elif h[i] >= stop_px: exit_px = stop_px
                elif tp_px and l[i] <= tp_px: exit_px = min(tp_px, o[i])
            if exit_px is not None:
                sret[i] = (exit_px / c[i - 1] - 1) * side
                side = 0
            else:
                sret[i] = (c[i] / c[i - 1] - 1) * side
                back = funding_exit and ((side == 1 and fz[i] >= 0) or (side == -1 and fz[i] <= 0))
                if back or bars >= hold:
                    side = 0                            # exit at this bar's close
        if side == 0 and not np.isnan(atr[i]) and (L[i] or S[i]):
            side = 1 if L[i] else -1
            entry, bars = c[i], 0
            dist = entry * stop_pct / 100 if stop_pct else atr_mult * atr[i]
            stop_px = entry - side * dist
            tp_px = entry * (1 + side * tp_pct / 100) if tp_pct else 0.0
    return pd.Series(held, index=df.index), pd.Series(sret, index=df.index)


def pnl(df, pos, price_ret=None):
    price = price_ret if price_ret is not None else pos * df["ret"].fillna(0)
    # one fee when entering and one when exiting (a flip long->short counts twice)
    fees = pos.diff().abs().fillna(pos.abs()) * (FEE + SLIP)
    fund = -pos * df["funding_in_bar"].fillna(0)               # longs pay positive funding, shorts receive
    return price - fees + fund, price.sum(), fund.sum(), fees.sum()


def stats(r, pos=None):
    eq = (1 + r).cumprod()
    yrs = len(r) / (BARS_PER_DAY * 365)
    sharpe = r.mean() / r.std() * np.sqrt(BARS_PER_DAY * 365) if r.std() > 0 else 0
    out = {"total_%": (eq.iloc[-1] - 1) * 100, "CAGR_%": (eq.iloc[-1] ** (1 / yrs) - 1) * 100 if yrs > 0 else 0,
           "sharpe": sharpe, "max_dd_%": ((eq / eq.cummax()) - 1).min() * 100}
    if pos is not None:
        entries = (pos != 0) & (pos.shift(1).fillna(0) == 0)
        trade_id = entries.cumsum().where(pos != 0)
        tr = r.groupby(trade_id).sum()
        out.update({"trades": int(entries.sum()), "hit_rate_%": (tr > 0).mean() * 100 if len(tr) else 0,
                    "time_in_market_%": (pos != 0).mean() * 100})
    return out


def random_baseline(df, pos, run_kwargs, runs=300, seed=0):
    """Same number of trades, same long/short mix and SAME exit rules, but random entry times.
    Is our strategy better than luck?"""
    rng = np.random.default_rng(seed)
    entries = (pos != 0) & (pos.shift(1).fillna(0) == 0)
    n_trades = int(entries.sum())
    n_long = int((entries & (pos > 0)).sum())
    valid = np.where(~np.isnan(df["atr"].values))[0]
    results = []
    for _ in range(runs):
        idx = rng.choice(valid, n_trades, replace=False)
        L = np.zeros(len(df), bool); S = np.zeros(len(df), bool)
        L[idx[:n_long]] = True; S[idx[n_long:]] = True
        p, sr = run(df, pd.Series(L, index=df.index), pd.Series(S, index=df.index), **run_kwargs)
        r, *_ = pnl(df, p, sr)
        results.append((1 + r).prod() - 1)
    return np.array(results) * 100


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT", help="one or more, comma separated: BTCUSDT,ETHUSDT,SOLUSDT")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None, help="stop the test at this date, e.g. 2023-12-31")
    ap.add_argument("--oi", action="store_true", help="use open interest (downloads daily files)")
    ap.add_argument("--cvd", action="store_true", help="require taker-flow confirmation")
    ap.add_argument("--z", type=float, default=2.0, help="funding z-score threshold")
    ap.add_argument("--stop", type=float, default=None, help="stop-loss in %% from entry, e.g. 19 (default: 2x ATR)")
    ap.add_argument("--tp", type=float, default=None, help="take-profit in %% from entry, e.g. 5 (default: none)")
    ap.add_argument("--hold", type=float, default=1, help="max days to hold a trade (default 1)")
    ap.add_argument("--no-funding-exit", action="store_true", help="don't exit when funding z-score returns to 0")
    ap.add_argument("--short-only", action="store_true", help="only take short trades")
    ap.add_argument("--long-only", action="store_true", help="only take long trades")
    ap.add_argument("--demo", action="store_true", help="fake data, no internet")
    a = ap.parse_args()
    os.system("cls" if os.name == "nt" else "clear")     # clear old output so only this run is shown

    # print to screen AND save to results.txt
    import sys
    class Tee:
        def __init__(self, *f): self.f = f
        def write(self, x):
            for f in self.f: f.write(x)
        def flush(self):
            for f in self.f: f.flush()
    log = open("results.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)

    symbols = [x.strip().upper() for x in a.symbol.split(",")]
    for sym in symbols:
        a.symbol = sym
        try:
            run_symbol(a, oi_flag=a.oi)
        except Exception as e:
            print(f"\n!!! {sym} failed: {e}")
    print("\n(All results above are also saved in results.txt)")
    sys.stdout = sys.__stdout__
    log.close()


def run_symbol(a, oi_flag):
    a.oi = oi_flag
    if a.demo:
        k, funding, oi = demo_data()
        a.oi = True
    else:
        print("Downloading candles + funding from Binance...")
        k = fetch_klines(a.symbol, a.start)
        funding = fetch_funding(a.symbol, a.start)
        oi = None
        if a.oi:
            print("Downloading open interest (first run is slow, then cached in ./data)...")
            oi = fetch_oi(a.symbol, a.start, k.index[-1].strftime("%Y-%m-%d"))
            if oi is None:
                print("No OI data found, continuing without it.")
                a.oi = False

    df = build_features(k, funding, oi)
    if a.end:
        df = df[df.index <= pd.Timestamp(a.end, tz="UTC")]
    long_sig, short_sig = signals(df, a.oi, a.cvd, a.z)
    if a.short_only:
        long_sig[:] = False
    if a.long_only:
        short_sig[:] = False
    pos, sret = run(df, long_sig, short_sig, hold=int(a.hold * BARS_PER_DAY), stop_pct=a.stop, tp_pct=a.tp,
                    funding_exit=not a.no_funding_exit)
    r, price_pnl, fund_pnl, fee_cost = pnl(df, pos, sret)

    print(f"\n=== {a.symbol} {df.index[0].date()} -> {df.index[-1].date()} | OI={a.oi} CVD={a.cvd} z={a.z} ===")
    for kk, v in stats(r, pos).items():
        print(f"  {kk:18s} {v:10.2f}")
    print(f"  price P&L (sum)     {price_pnl*100:8.2f}%")
    print(f"  funding P&L (sum)   {fund_pnl*100:8.2f}%   <- if this is most of the profit, the 'signal' is just collecting funding")
    print(f"  fees+slippage       {-fee_cost*100:8.2f}%")

    # longs vs shorts: which side makes the money?
    entries = (pos != 0) & (pos.shift(1).fillna(0) == 0)
    tid = entries.cumsum().where(pos != 0)
    by_trade = pd.DataFrame({"r": r, "side": pos, "tid": tid}).dropna().groupby("tid").agg(r=("r", "sum"), side=("side", "first"))
    for name, sd in [("LONG ", 1), ("SHORT", -1)]:
        t = by_trade[by_trade["side"] == sd]["r"]
        if len(t):
            print(f"  {name} trades: {len(t):3d}  win {100*(t>0).mean():5.1f}%  total {100*t.sum():7.2f}%")

    bh = stats(df["ret"].fillna(0))
    print(f"\n  Buy & hold: total {bh['total_%']:.1f}%  sharpe {bh['sharpe']:.2f}  max_dd {bh['max_dd_%']:.1f}%")

    rand = random_baseline(df, pos, dict(hold=int(a.hold * BARS_PER_DAY), stop_pct=a.stop, tp_pct=a.tp,
                                         funding_exit=not a.no_funding_exit))
    strat_total = ((1 + r).prod() - 1) * 100
    print(f"  Random-entry baseline: median {np.median(rand):.1f}%  | strategy beats {np.mean(rand < strat_total)*100:.0f}% of random runs")
    print("  (need to beat ~95% of random runs before taking it seriously)")

    print("\n  Per year (does it work every year, or just one lucky one?):")
    for y, ry in r.groupby(r.index.year):
        print(f"    {y}: {((1 + ry).prod() - 1) * 100:7.2f}%")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        ax[0].plot((1 + r).cumprod(), label="strategy")
        ax[0].plot((1 + df["ret"].fillna(0)).cumprod(), label="buy & hold", alpha=0.6)
        ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title(f"{a.symbol} positioning strategy")
        ax[1].plot(df["funding_z"], lw=0.6); ax[1].axhline(a.z, c="r", ls="--"); ax[1].axhline(-a.z, c="g", ls="--")
        ax[1].set_title("funding z-score (red = crowded longs, green = crowded shorts)")
        out = f"{a.symbol}_backtest.png"
        plt.tight_layout(); plt.savefig(out, dpi=110)
        plt.close(fig)
        print(f"\n  Chart saved: {out}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
