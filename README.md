# RSI Monitor

Daily Telegram RSI alerts for US and India stocks and USD cryptos.
Edit valuation_watchlist.txt to choose the symbols.

## Compact report

| Alert | US and India stocks (all listed stocks) | Crypto |
|---|---|---|
| Oversold (red square) | RSI strictly below 30 | Regular watchlist: RSI strictly below 25 |
| Overbought (green square) | RSI strictly above 70 | BOUGHT: RSI strictly above 75 |

All stocks in the regular watchlist or BOUGHT list are checked for both stock
thresholds, regardless of whether they are held. The heading BOUGHT stays
unchanged. Entries in BOUGHT are resolved against the regular US, India, and
crypto lists, so NVDA, TITAN, XLM, and SOL go to the correct market.
Crypto membership rules are unchanged: a coin only in BOUGHT is checked only
for overbought conditions.

For new crypto symbols not already in the regular watchlist, use a Yahoo suffix
(for example ADA-USD - Cardano) or a CRYPTO [USD] : subheading under BOUGHT.
For new Indian stocks use .NS/.BO or an INDIA STOCK WATCHLIST : subheading.
New unsuffixed stocks default to the US. OVERBOUGHT is also accepted as an alias;
there is no need to rename BOUGHT.

Only nonempty matching sections are sent, sorted lowest first for oversold and
highest first for overbought. Each line contains a name, symbol, RSI and the
stock's grade when assigned, for example `Microsoft (MSFT) · 27.69 · [A+]`. There
are no neutral rows, prices, candle details, valuation summaries, portfolio tags,
or explanatory paragraphs. No message is sent when nothing qualifies. Data
failures are logged in GitHub Actions instead of Telegram. Normal Telegram text
messages do not support custom backgrounds; red and green square markers are used.

## Stock quality grades

The watchlist contains manually assigned grades for 49 US/international and
68 Indian companies. Edit the optional suffix in `valuation_watchlist.txt`,
for example `QBTS - D-Wave Quantum [C]`, to revise a grade.

| Grade | Business-quality assessment |
|---|---|
| A+ | Exceptional quality |
| A | Established business |
| B | Moderate risk |
| C | High risk |

Grades are a qualitative snapshot, not a live valuation or buy/sell signal;
they do not affect RSI calculations, thresholds, or sorting. Gold/silver ETFs,
crypto and any new symbol without an assigned grade display RSI only.

## Calculation and timing

RSI length 14, timeframe 1D, source Close, Wilder RMA initialized with an SMA of
the first 14 price changes. Both entrypoints share this calculation. Two years
of history are requested. Yahoo Close is split-adjusted; auto_adjust=False avoids
dividend adjustment. Extended-hours bars are excluded.

The latest available daily candle is included even when still forming. Compare
the same candle, price, time, and dividend adjustment setting on TradingView.
Yahoo may be delayed. This corrected the November 11, 2026 NVDA mismatch:
previous-day RSI was about 23.95 versus 31.41 on the current candle at verification.

Cheap Valuations Alert is the sole scheduled sender (workflow name retained for
continuity). First attempts are after 09:20 IST for India and 09:45 New York time
for the US, with backup slots and daylight-saving handling. The old India and
US/Crypto workflows are manual-only to prevent duplicate scheduled messages.
Each market is processed once per local day. Explicit manual runs can send
another snapshot. GitHub schedules can run late.

## Preview and tests

```sh
pip install -r requirements.txt
python -m unittest -v test_rsi
python valuation_alerts.py --market us --dry-run
```

Tests and dry runs do not send Telegram messages. Configure TELEGRAM_BOT_TOKEN
and TELEGRAM_CHAT_ID as repository secrets. For manual operation use Actions ->
Cheap Valuations Alert -> Run workflow, then choose the market.
