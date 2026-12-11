"""
Runs cot_backtest.py with every improvement idea and prints ONE comparison table.

  python compare_ideas.py                      # tune period: 2008-2017
  python compare_ideas.py --start 2018-01-01   # confirm period (unseen years)
"""
import argparse
import re
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--start", default=None)
ap.add_argument("--end", default="2017-12-31")
ap.add_argument("--tickers", default="QQQ,XLK,SMH")
a = ap.parse_args()

period = []
if a.start:
    period = ["--start", a.start]
    end = None
else:
    end = a.end
if end:
    period += ["--end", end]

DEMO = ["--demo"] if os.environ.get("DEMO") else []
base = [sys.executable, "cot_backtest.py", "--tickers", a.tickers, "--long-only",
        "--low", "20", "--lookback", "52"] + period + DEMO

IDEAS = [
    ("0. just buy & hold (to compare)",   ["--core", "1"]),
    ("1. baseline (low 20, lookback 52)", []),
    ("2. bet more on extreme fear",        ["--size-by-strength"]),
    ("3. + VIX panic (OR, more trades)",   ["--vix", "or"]),
    ("4. + VIX panic (AND, stronger)",     ["--vix", "and"]),
    ("5. trend filter (> 10-day avg)",     ["--trend-filter", "10"]),
    ("6. trailing stop 5%, hold 8w",       ["--trail", "5", "--hold", "8"]),
    ("7. idle cash earns 2.5%/yr",         ["--cash-yield", "2.5"]),
    ("8. 70% always in + signal + cash",   ["--core", "0.7", "--cash-yield", "2.5"]),
]

rows = []
for name, extra in IDEAS:
    print(f"running {name} ...", flush=True)
    subprocess.run(base + extra, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        txt = open("cot_results.txt", encoding="utf-8").read()
    except FileNotFoundError:
        txt = ""
    m = re.search(r"PORTFOLIO.*?total\s+(-?[\d.]+)%\s+CAGR\s+(-?[\d.]+)%\s+sharpe\s+(-?[\d.]+)\s+max_dd\s+(-?[\d.]+)%", txt)
    beats = [float(x) for x in re.findall(r"beats\s+(\d+)% of random", txt)]
    trades = [int(x) for x in re.findall(r"trades\s+(\d+)\s+win", txt)]
    if m:
        rows.append((name, *map(float, m.groups()),
                     sum(beats) / len(beats) if beats else 0, trades[0] if trades else 0))
    else:
        rows.append((name, None, None, None, None, None, None))

import os
os.system("cls" if os.name == "nt" else "clear")
label = f"{a.start} -> today" if a.start else f"2008 -> {a.end}"
print(f"\n=== Ideas compared on {a.tickers}  ({label}) ===\n")
print(f"  {'idea':36s} {'total%':>8s} {'per yr%':>8s} {'sharpe':>7s} {'max_dd%':>8s} {'beats rnd%':>10s} {'trades':>7s}")
for r in rows:
    if r[1] is None:
        print(f"  {r[0]:36s}   failed")
    else:
        print(f"  {r[0]:36s} {r[1]:8.1f} {r[2]:8.1f} {r[3]:7.2f} {r[4]:8.1f} {r[5]:10.0f} {r[6]:7d}")
print("\n  Pick ideas that beat the baseline on 2008-2017, then check them ONCE with --start 2018-01-01.")
print("  'beats rnd%' = average over the tickers (want 90+).")
