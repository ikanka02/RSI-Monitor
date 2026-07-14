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

# ---- Config ----
TICKERS_FILE = "tickers.txt"
RSI_PERIOD = 14
OVERBOUGHT = 65
OVERSOLD = 35
LOOKBACK = "6mo"       # history pulled per ticker, gives RSI time to stabilize
BATCH_SIZE = 20        # tickers per yfinance batch request
BATCH_PAUSE_SEC = 2    # polite pause between batches to avoid rate limiting


def load_tickers(path: str) -> list[str]:
    tickers = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tickers.append(line)
    return tickers


def compute_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder's smoothing RSI - matches TradingView's default RSI(14)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    # Where avg_loss is 0, RSI is 100 (pure uptrend)
    rsi = rsi.where(avg_loss != 0, 100)
    return rsi


def fetch_rsi_for_batch(tickers: list[str]) -> dict[str, float]:
    results = {}
    try:
        data = yf.download(
            tickers=tickers,
            period=LOOKBACK,
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
    except Exception as e:
        print(f"Batch download failed for {tickers}: {e}", file=sys.stderr)
        return results

    for t in tickers:
        try:
            if len(tickers) == 1:
                close = data["Close"].dropna()
            else:
                close = data[t]["Close"].dropna()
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


def build_message(rsi_values: dict[str, float]) -> str:
    overbought = sorted(
        [(t, r) for t, r in rsi_values.items() if r > OVERBOUGHT],
        key=lambda x: -x[1],
    )
    oversold = sorted(
        [(t, r) for t, r in rsi_values.items() if r < OVERSOLD],
        key=lambda x: x[1],
    )

    lines = ["*Daily RSI(14) Monitor*\n"]

    if not overbought and not oversold:
        lines.append("No stocks crossed the RSI thresholds today.")
    else:
        if overbought:
            lines.append(f"*Overbought (RSI > {OVERBOUGHT}):*")
            for t, r in overbought:
                lines.append(f"  {t}: {r}")
            lines.append("")
        if oversold:
            lines.append(f"*Oversold (RSI < {OVERSOLD}):*")
            for t, r in oversold:
                lines.append(f"  {t}: {r}")

    lines.append(f"\nChecked {len(rsi_values)} of {len(rsi_values)} tickers.")
    return "\n".join(lines)


def main():
    tickers = load_tickers(TICKERS_FILE)
    print(f"Loaded {len(tickers)} tickers.")

    rsi_values = get_all_rsi(tickers)
    print(f"Computed RSI for {len(rsi_values)} tickers.")

    failed = set(tickers) - set(rsi_values.keys())
    if failed:
        print(f"Failed/skipped tickers: {sorted(failed)}", file=sys.stderr)

    message = build_message(rsi_values)
    send_telegram_message(message)
    print("Done.")


if __name__ == "__main__":
    main()
