# Can trader positioning time the market?

A research project testing whether **how traders are positioned** (who is betting up vs. down) can be used to time stocks and crypto, built with free data and tested as strictly as I could: out-of-sample years, random-entry baselines, fees, look-ahead checks and a "devil's advocate" review.

**Final result:** a simple *trend + COT panic* strategy on US tech ETFs returned **18.4%/yr with a Sharpe of 0.98 (2008–2026)** vs **17.2%/yr and 0.76 for buy & hold**, with a smaller worst drop (−35% vs −51%), and it beat buy & hold in **both** halves of the data. Many other ideas failed; they are documented below too.

> ⚠️ This is a backtest, not a promise. Real trading adds slippage, taxes and mistakes, and the past may not repeat. Not financial advice.

---

## 1. The idea

When almost everyone is already betting one way, there is no one left to push the price further in that direction. Two kinds of free data show positioning:

| Data | Market | What it shows |
|---|---|---|
| **CFTC Commitments of Traders (COT)** | US futures (S&P 500, Nasdaq, gold, oil, BTC…) | Weekly long/short positions of speculators (hedge funds, CTAs) since 1986 |
| **Funding rate + open interest** | Crypto perpetual futures (Binance) | Which side is paying to stay in a crowded trade, and whether positions are opening or closing |

## 2. The final strategy: Trend + COT panic override

For each of **QQQ** (Nasdaq-100), **XLK** (US tech) and **SMH** (semiconductors):

1. **Trend:** hold while the price is above its 200-day moving average; otherwise hold cash.
2. **COT panic override:** compute the S&P 500 E-mini speculators' net position (`(longs − shorts) / open interest`) and scale it to 0–100 over the last 52 weeks. When it drops **below 20** (speculators unusually bearish), **buy anyway** and hold for up to 20 trading days, or until the index is back to 50.

The two parts cover each other's weakness: the trend rule avoids long bear markets but misses V-shaped rebounds; the COT signal catches those rebounds.

### Results (QQQ+XLK+SMH, equal weight, 0.03% cost per trade)

| Period | Strategy | per year | Sharpe | Worst drop |
|---|---|---|---|---|
| 2008–2017 | **Trend + COT** | **14.4%** | **0.97** | **−16%** |
| | Buy & hold | 12.5% | 0.64 | −51% |
| 2018–2026 | **Trend + COT** | **23.1%** | **1.03** | **−35%** |
| | Buy & hold | 22.8% | 0.87 | −38% |
| 2008–2026 | **Trend + COT** | **18.4%** | **0.98** | **−35%** |
| | Buy & hold | 17.2% | 0.76 | −51% |

Full output: [`results/robustness_results.txt`](results/robustness_results.txt)

## 3. How I tried to break it

| Test | Question | Result |
|---|---|---|
| **Random-entry baseline** | Is the COT signal better than buying at random times (same number of trades, same exits)? | Beat 95–100% of 300 random runs on QQQ/XLK/SMH |
| **Old vs new years** | Does it work in 2008–2017 *and* 2018–2026? | Yes, both |
| **"Is it just buy-the-dip?"** | Do simple price-only dip rules do as well? | No: 52-week-range dip rule −0.8%/yr (2008–17), −10% dip rule had −51% drawdowns |
| **COT-only signals** | Does COT give new information when price is *not* in a dip? | Yes, almost all of the edge remains (8.3%/yr, Sharpe 0.79) |
| **Real publish dates** | COT reports were delayed for weeks during US government shutdowns (2013, 2018–19, 2025) and a 2023 cyber incident. Does it survive using only data that was really public? | Small drop (2018+: 13.0% → 11.1%/yr), still works |
| **Concentration** | Does profit come from a few lucky trades? | Best 3 trades = 25% of profit |
| **Without 2020** | Is it just the COVID rebound? | 7.7%/yr → 6.6%/yr without it |
| **40 large US stocks** | Does it work beyond hand-picked ETFs? | 50% of stocks beat 90%+ of random runs (≈10% expected by chance). Works on tech/cyclicals, not on defensives (KO, PG, WMT) |
| **Parameter neighbours** | Fragile to the exact numbers? | Similar results with lookback 80 / threshold 25 |

## 4. What did NOT work (just as important)

| Idea | Result |
|---|---|
| Tight ±1.68% stop-loss / take-profit | Edge disappeared (no better than random); fees and daily noise |
| Threshold 30 instead of 20 | Looked better on 2008–17, **failed** on 2018+ → overfitting |
| Bet size by signal strength, VIX filter, trend filter, trailing stop | All worse than the simple rule |
| Nasdaq positioning instead of S&P | Better in one half, worse in the other |
| COT on gold, oil, euro, bonds | No edge |
| Shorting when speculators are very bullish | Lost money (−63% on Nasdaq) |
| **VWAP / VWAP-HLC3** instead of a normal moving average | No improvement; on crypto a plain 50-day average was equal or slightly better |
| Crypto funding-rate strategy | Worked on ETH (Sharpe 0.85, chart below) and BTC, **failed** on SOL, BNB, XRP |

![ETH funding strategy](results/ETHUSDT_backtest.png)

## 5. Honest limitations

- **Multiple testing:** I tried many variants. The 2018+ period was used to reject one of them, so it is not a perfectly clean holdout. Published research finds COT effects on the S&P to be small and unstable, so live results will likely be weaker.
- **Few independent signals:** ~3 COT signals per year, clustered in crises.
- **Survivorship:** the stock and crypto lists are today's survivors.
- **Costs:** a flat 0.03% per trade; no taxes, no currency effects for a EUR investor.

## 6. Code

| Folder | File | What it does |
|---|---|---|
| `cot_strategy/` | `cot_backtest.py` | Downloads COT (cftc.gov) + prices (Yahoo) and backtests COT strategies on futures, stocks, ETFs, crypto |
| | `robustness_tests.py` | All the robustness tests above in one table |
| | `compare_ideas.py` | Compares improvement ideas on old and new years |
| | `signal_checker.py` / `check_signal.bat` | Live checker: BUY / SELL / HOLD / CASH for each ETF today |
| `crypto_funding/` | `positioning_backtest.py` | Crypto funding rate + open interest + taker-flow strategy (Binance data) |
| `experiments/` | `vwap_lab.py` | VWAP-HLC3 strategy lab (daily + 1-hour crypto) |

### Run it

```bash
pip install -r requirements.txt
cd cot_strategy
python robustness_tests.py          # all tests
python signal_checker.py            # today's signal
python cot_backtest.py --tickers STOCKS --long-only --low 20 --lookback 52
```

Every script has a `--demo` mode that runs on fake data without internet.

## 7. Data sources

- CFTC Commitments of Traders, legacy futures-only: https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalCompressed/index.htm
- Prices: Yahoo Finance via `yfinance`
- Crypto: Binance USDⓈ-M futures API and https://data.binance.vision

---

*Built by [TonIIIto](https://github.com/TonIIIto) as a learning project in quantitative research.*
