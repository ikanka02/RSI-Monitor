"""
Daily RSI Monitor for US + Indian stocks.

- Reads tickers from tickers.txt
- Pulls daily OHLC data via yfinance
- Computes RSI(14) using Wilder's smoothing (matches TradingView's default RSI)
- Sends a Telegram message listing any stock with RSI > 65 (overbought)
  or RSI < 35 (oversold)

Designed to be run once a day by a scheduler (GitHub Actions, cron, etc).
Requires two environment variables:
  TELEGRAM_BOT_TOKEN
  TELEGRAM_CHAT_ID
"""

import os
import sys
import time
import requests
import pandas as pd
import yfinance as yf
from rsi_common import wilder_values

# ---- Config ----
TICKERS_FILE = "tickers.txt"
HOLDINGS_FILE = "holdings.txt"
RSI_PERIOD = 14
OVERBOUGHT = 65
OVERSOLD = 35
LOOKBACK = "2y"        # long warmup makes the seed's effect negligible
BATCH_SIZE = 20        # tickers per yfinance batch request
BATCH_PAUSE_SEC = 2    # polite pause between batches to avoid rate limiting


def is_indian_ticker(ticker: str) -> bool:
    return ticker.upper().endswith(".NS") or ticker.upper().endswith(".BO")


def filter_by_market(tickers: list[str], market: str) -> list[str]:
    """market: 'india' keeps .NS/.BO tickers; 'us_crypto' keeps everything else."""
    if market == "india":
        return [t for t in tickers if is_indian_ticker(t)]
    elif market == "us_crypto":
        return [t for t in tickers if not is_indian_ticker(t)]
    else:
        return tickers  # no filter - run everything


def load_tickers(path: str) -> list[str]:
    tickers = []
    if not os.path.exists(path):
        return tickers
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tickers.append(line)
    return tickers


def compute_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder's smoothing RSI - matches TradingView's default RSI(14)."""
    values = wilder_values(close, period)
    out = pd.Series(float("nan"), index=close.index, dtype=float)
    if values:
        out.iloc[period:] = values
    return out


def fetch_rsi_for_batch(tickers: list[str]) -> dict[str, float]:
    results = {}
    try:
        data = yf.download(
            tickers=tickers,
            period=LOOKBACK,
            interval="1d",
            group_by="ticker",
            auto_adjust=False,  # Close is split-adjusted; do not adjust for dividends
            prepost=False,
            threads=True,
            progress=False,
        )
    except Exception as e:
        print(f"Batch download failed for {tickers}: {e}", file=sys.stderr)
        return results

    for t in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                close = data[t]["Close"].dropna()
            else:
                close = data["Close"].dropna()
            close = close.sort_index()
            if len(close) < RSI_PERIOD + 1:
                print(f"Not enough data for {t}, skipping", file=sys.stderr)
                continue
            rsi_series = compute_rsi(close)
            latest_rsi = rsi_series.iloc[-1]
            if pd.notna(latest_rsi):
                results[t] = round(float(latest_rsi), 2)
        except Exception as e:
            print(f"Failed to compute RSI for {t}: {e}", file=sys.stderr)
    return results


def get_all_rsi(tickers: list[str]) -> dict[str, float]:
    all_results = {}
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i : i + BATCH_SIZE]
        print(f"Fetching batch {i // BATCH_SIZE + 1}: {batch}")
        all_results.update(fetch_rsi_for_batch(batch))
        time.sleep(BATCH_PAUSE_SEC)
    return all_results


def send_telegram_message(text: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID, skipping send.", file=sys.stderr)
        print(text)
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    # Telegram messages cap at 4096 chars - chunk if needed
    max_len = 3800
    chunks = [text[i : i + max_len] for i in range(0, len(text), max_len)] or [text]
    for chunk in chunks:
        resp = requests.post(
            url,
            data={"chat_id": chat_id, "text": chunk, "parse_mode": "Markdown"},
            timeout=15,
        )
        if not resp.ok:
            print(f"Telegram send failed: {resp.status_code} {resp.text}", file=sys.stderr)


def _overbought_lines(rsi_subset: dict[str, float]) -> list[str]:
    overbought = sorted(
        [(t, r) for t, r in rsi_subset.items() if r > OVERBOUGHT],
        key=lambda x: -x[1],
    )
    lines = []
    for t, r in overbought:
        lines.append(f"    {t}: {r}")
    return lines


def _oversold_lines(rsi_subset: dict[str, float]) -> list[str]:
    oversold = sorted(
        [(t, r) for t, r in rsi_subset.items() if r < OVERSOLD],
        key=lambda x: x[1],
    )
    lines = []
    for t, r in oversold:
        lines.append(f"    {t}: {r}")
    return lines


def build_message(rsi_values: dict[str, float], holdings: set[str], market: str = "all") -> str | None:
    """Returns None if there's nothing to report (caller should skip sending)."""
    holding_values = {t: r for t, r in rsi_values.items() if t in holdings}
    watchlist_values = {t: r for t, r in rsi_values.items() if t not in holdings}

    # Holdings: only care about SELL signal (overbought, RSI > 65)
    sell_lines = _overbought_lines(holding_values)
    # Watchlist: only care about BUY signal (oversold, RSI < 35)
    buy_lines = _oversold_lines(watchlist_values)

    if not sell_lines and not buy_lines:
        return None

    title = {
        "india": "*Indian Market RSI(14) Report*\n",
        "us_crypto": "*US + Crypto RSI(14) Report*\n",
    }.get(market, "*Daily RSI(14) Monitor*\n")

    lines = [title, "RSI(14, 1D, Close) · latest available daily candle · Yahoo Finance.",
             "Today's candle and RSI can change until the session closes.\n"]
    if sell_lines:
        lines.append(f"*📌 Holdings — SELL signal (RSI > {OVERBOUGHT}):*")
        lines.extend(sell_lines)
        lines.append("")
    if buy_lines:
        lines.append(f"*👀 Watchlist — BUY signal (RSI < {OVERSOLD}):*")
        lines.extend(buy_lines)

    lines.append(f"\nChecked {len(rsi_values)} tickers "
                 f"({len(holding_values)} holdings, {len(watchlist_values)} watchlist-only).")
    return "\n".join(lines)


def main():
    market = os.environ.get("MARKET", "all").strip().lower()  # "india", "us_crypto", or "all"

    watchlist = filter_by_market(load_tickers(TICKERS_FILE), market)
    holdings = filter_by_market(load_tickers(HOLDINGS_FILE), market)
    holdings_set = set(holdings)

    # Union, de-duplicated, preserving order (holdings first so they're not skipped)
    all_tickers = list(dict.fromkeys(holdings + watchlist))
    print(f"Market filter: {market}")
    print(f"Loaded {len(watchlist)} watchlist tickers and {len(holdings)} holdings "
          f"({len(all_tickers)} unique total).")

    rsi_values = get_all_rsi(all_tickers)
    print(f"Computed RSI for {len(rsi_values)} tickers.")

    failed = set(all_tickers) - set(rsi_values.keys())
    if failed:
        print(f"Failed/skipped tickers: {sorted(failed)}", file=sys.stderr)

    message = build_message(rsi_values, holdings_set, market)
    if message is None:
        print("No sell signals on holdings, no buy signals on watchlist - not sending a message.")
    else:
        send_telegram_message(message)
    print("Done.")


if __name__ == "__main__":
    main()
