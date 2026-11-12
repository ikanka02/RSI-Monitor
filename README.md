# RSI Monitor

A Python-based stock monitoring application that automatically tracks RSI (Relative Strength Index) for a configurable watchlist and generates alerts when predefined thresholds are reached.

## Features

- Monitor multiple stocks
- Configurable RSI thresholds
- Daily automated scans
- Telegram notifications
- Easy-to-update watchlist
- Logging and error handling

## Tech Stack

- Python
- Pandas
- yfinance (or your market data source)
- TA-Lib / pandas-ta
- Telegram Bot API

## Project Structure

...

## Daily RSI and TradingView

Both scripts use RSI length **14**, timeframe **1D**, source **Close**, and
Wilder's RMA with a 14-change SMA seed. Two years of history are requested to
reduce initialization differences. Yahoo's `Close` prices are split-adjusted;
`auto_adjust=False` avoids also adjusting for dividends. Compare against a
standard TradingView 1D chart with dividend adjustment turned off.

The valuation report now **includes the latest available daily candle**, even
while today's session is in progress. Previously it explicitly discarded today's
candle: on 11 November 2026, NVIDIA's completed-day RSI was about **23.95**, while
the current-day RSI was about **31.41** at the time of verification. These refer
to different candles; the old valuation-report RSI formula itself was correct.
The older `rsi_monitor.py` also now uses the correct SMA seed and handles
yfinance's single-ticker MultiIndex download format.

Each stock/crypto line in the valuation RSI report includes the candle date and
its closing/latest price, so stale or previous-session data is visible. A 1D
timeframe does not mean the candle is complete: today's RSI changes with price.
Yahoo and TradingView may have different quote delays and feeds, so compare the
same symbol, candle date, price, adjustment setting, and observation time.
The yellow RSI moving-average line on TradingView is a separate indicator.

Scheduled valuation reports first attempt at **09:20 IST** for India and
**09:45 New York time** for the US, with later backup slots. Pre-open scheduled
attempts leave the sent flag unset; the two US UTC slots handle daylight saving.
GitHub schedules can run late. The first successful report still sends only once
per local day; a later live chart will naturally have a different current RSI.
Manual runs remain available via Actions → Cheap Valuations Alert → Run workflow.

Run the offline regression checks with:

```sh
python -m unittest -v test_rsi
```

These checks also run before a valuation-report job. No Telegram messages are
sent by the tests. For a manual preview without sending:

```sh
python valuation_alerts.py --market us --dry-run
```
