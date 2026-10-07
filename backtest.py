#!/usr/bin/env python3
"""
Backtest of the Cheap Valuations rules on the US watchlist, last two quarters.

Rules replayed day by day (signal at a day's close, trade at the next day's open,
same as the live alert that runs at the open on the previous close):
  A  🔥 Reversal confirmed : swing stock, score <= 33, RSI dipped below 35 in the
                             last 10 sessions, now >= 35 and rising, no red flag
  B  🟠 Early reversal     : swing stock, score <= 33, RSI <= 35, up 2 days in a
                             row, 3+ points off its 10-day low, no red flag
  C  ⭐ Long-term          : long-term stock with >= 2 of the 4 beaten-down signals
  D  ⭐ Long-term (strict) : same, >= 3 of 4 signals
Each buy puts $1 in. Swing sell rule = the live "Bought" rule: score >= 67
(expensive), sold at the next open. A2 = same buys as A, also sold when RSI > 65.
Long-term buys are held (selling them on score would make them churn, because a
long-term name can be beaten down and still expensive). Anything still held is
valued at the last day's close.
Benchmark: the same $1, same days, in the S&P 500 (SPY).

Limitation: Yahoo only gives today's fundamentals, so past valuation scores are
rebuilt by scaling today's P/E, PEG, EV/EBITDA and P/S with each day's price.
"""
import os
import sys
import time
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

import valuation_alerts as va

START = os.getenv("BT_START", "2026-04-01")
END = os.getenv("BT_END", "2026-09-30")
HIST_START = "2025-03-01"
BENCH = "SPY"
LT_MIN = (2, 3)


def snapshot(items):
    rows = {}
    for t, item in items.items():
        info = va.fetch_info(item.yahoo)
        time.sleep(0.3)
        if not info or not (va._num(info.get("currentPrice")) or va._num(info.get("regularMarketPrice"))):
            print(f"  ! no fundamentals for {t}")
            continue
        rows[t] = va.valuation_row(item, info)
    return rows


def download(symbols):
    end = (date.today() + timedelta(days=1)).isoformat()
    data = yf.download(symbols, start=HIST_START, end=end, auto_adjust=True,
                       progress=False, threads=True)
    opn, close = data["Open"], data["Close"]
    if getattr(close.index, "tz", None) is not None:
        opn.index = opn.index.tz_localize(None)
        close.index = close.index.tz_localize(None)
    return opn, close


def rsi_frame(close):
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for c in close.columns:
        s = close[c].dropna()
        vals = va.rsi_series(s.values)
        if vals:
            out.loc[s.index[va.RSI_PERIOD:], c] = vals
    return out


def score_frame(close, rows):
    tickers = list(close.columns)
    ref = close.ffill().iloc[-1]
    ratio = close / ref
    has_price = close.notna()
    stacks = []
    for metric, worst in (("pe", "pe_worst"), ("peg", None), ("ev_ebitda", "ev_worst"), ("ps", None)):
        base = pd.Series({t: va._num(rows[t][metric]) for t in tickers}, dtype=float)
        base = base.where(base > 0)
        vals = ratio.mul(base, axis=1)
        n = vals.notna().sum(axis=1)
        rank = vals.rank(axis=1, method="average")
        pct = rank.sub(1).div((n - 1).where(n > 1), axis=0)
        pct = pct.mask(vals.notna() & pd.DataFrame({c: n == 1 for c in tickers}), 0.5)
        if worst:
            flag = pd.Series({t: bool(rows[t][worst]) for t in tickers})
            pct = pct.mask(has_price & flag, 1.0)
        stacks.append(pct.values.astype(float))
    arr = np.stack(stacks)
    count = (~np.isnan(arr)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(arr, axis=0) * 100
    mean[count < va.MIN_METRICS] = np.nan
    return pd.DataFrame(mean, index=close.index, columns=tickers)


def simulate(name, entry, sell, opn, close, days, all_days, bench_open, bench_close):
    sell = sell.fillna(False)
    trades = []
    pos_in_all = {d: i for i, d in enumerate(all_days)}
    last_day = days[-1]
    for t in entry.columns:
        held = None
        for d in days:
            nxt_i = pos_in_all[d] + 1
            nxt = all_days[nxt_i] if nxt_i < len(all_days) else None
            if held is None:
                if bool(entry.at[d, t]) and nxt is not None and nxt <= last_day:
                    px = opn.at[nxt, t]
                    if pd.notna(px) and px > 0:
                        held = {"ticker": t, "signal": d, "buy_day": nxt, "buy_px": float(px),
                                "bench_buy": float(bench_open.at[nxt])}
            elif d >= held["buy_day"] and bool(sell.at[d, t]) and nxt is not None and nxt <= last_day:
                px = opn.at[nxt, t]
                if pd.notna(px):
                    held.update(sell_day=nxt, sell_px=float(px), bench_sell=float(bench_open.at[nxt]), open=False)
                    trades.append(held)
                    held = None
        if held is not None:
            px = close[t].loc[:last_day].dropna()
            held.update(sell_day=last_day, sell_px=float(px.iloc[-1]),
                        bench_sell=float(bench_close.at[last_day]), open=True)
            trades.append(held)
    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["value"] = df["sell_px"] / df["buy_px"]
    df["bench_value"] = df["bench_sell"] / df["bench_buy"]
    df["days"] = [(pd.Timestamp(s) - pd.Timestamp(b)).days for s, b in zip(df["sell_day"], df["buy_day"])]
    df["strategy"] = name
    return df


def money(x):
    return f"${x:,.2f}"


def pct(x):
    return f"{x * 100:+.1f}%"


def summarise(name, df, rows):
    lines = [f"### {name}"]
    if df.empty:
        return lines + ["No buy signals in the period.", ""]
    n = len(df)
    value, bench = df["value"].sum(), df["bench_value"].sum()
    wins = (df["value"] > 1).mean()
    closed = (~df["open"]).sum()
    lines += [
        "| Measure | Result |", "|---|---|",
        f"| Buys ($1 each) | {n} |",
        f"| Sold by rule / still held | {closed} / {n - closed} |",
        f"| Invested | {money(n)} |",
        f"| Worth on {END} | {money(value)} |",
        f"| Profit | {money(value - n)} ({pct(value / n - 1)}) |",
        f"| Same $ in S&P 500 | {money(bench)} ({pct(bench / n - 1)}) |",
        f"| Beat S&P 500 by | {pct((value - bench) / n)} |",
        f"| Winning trades | {wins * 100:.0f}% |",
        f"| Average trade | {pct(df['value'].mean() - 1)} |",
        f"| Average holding | {df['days'].mean():.0f} days |",
        "",
        "| Stock | Signal | Bought | Sold | Result | S&P same days |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in df.sort_values("buy_day").iterrows():
        nm = rows.get(r.ticker, {}).get("name", r.ticker)
        sold = "held" if r.open else str(pd.Timestamp(r.sell_day).date())
        lines.append(f"| {nm} ({r.ticker}) | {pd.Timestamp(r.signal).date()} | {pd.Timestamp(r.buy_day).date()} | "
                     f"{sold} | {pct(r.value - 1)} | {pct(r.bench_value - 1)} |")
    return lines + [""]


def main():
    lists, _ = va.load_watchlist()
    items = lists["US"]
    print(f"Snapshot of fundamentals for {len(items)} US stocks...")
    rows = snapshot(items)
    tickers = list(rows)
    ysym = {t: items[t].yahoo for t in tickers}
    opn, close = download(sorted(set(ysym.values()) | {BENCH}))
    missing = [t for t in tickers if ysym[t] not in close.columns or close[ysym[t]].dropna().empty]
    if missing:
        print(f"  ! no price history for {', '.join(missing)}")
    tickers = [t for t in tickers if t not in missing]
    cal = close[BENCH].dropna().index
    opn = opn.reindex(cal).ffill(limit=3)
    close = close.reindex(cal).ffill(limit=3)
    bench_open, bench_close = opn[BENCH], close[BENCH]
    opn = pd.DataFrame({t: opn[ysym[t]] for t in tickers})
    close = pd.DataFrame({t: close[ysym[t]] for t in tickers})

    rsi = rsi_frame(close)
    prev, prev2 = rsi.shift(1), rsi.shift(2)
    low = rsi.rolling(va.REVERSAL_LOOKBACK + 1, min_periods=va.REVERSAL_LOOKBACK + 1).min()
    score = score_frame(close, rows)
    hi = close.rolling(252, min_periods=1).max()
    lo = close.rolling(252, min_periods=1).min()

    lt = pd.Series({t: bool(rows[t]["long_term"]) for t in tickers})
    red = pd.Series({t: bool(rows[t]["red_flag"]) for t in tickers})
    swing_ok = ~lt & ~red

    cheap = score <= va.CHEAP_MAX_SCORE
    confirmed = cheap & swing_ok & (low < va.STOCK_RSI_OVERSOLD) & (rsi >= va.STOCK_RSI_OVERSOLD) & (rsi > prev)
    early = (cheap & swing_ok & ~confirmed & (rsi <= va.STOCK_RSI_OVERSOLD) & (rsi > prev) & (prev > prev2)
             & ((rsi - low) >= va.EARLY_MIN_REBOUND))
    signals = ((1 - close / hi) * 100 >= va.LT_DRAWDOWN_PCT).astype(int) \
        + ((close / lo - 1) * 100 <= va.NEAR_52W_LOW_PCT).astype(int) \
        + (rsi < va.STOCK_RSI_OVERSOLD).astype(int) + cheap.astype(int)
    signals = signals.where(close.notna(), 0)
    sell = score >= va.HIGH_VAL_MIN_SCORE

    all_days = list(cal)
    days = [d for d in all_days if pd.Timestamp(START) <= d <= pd.Timestamp(END)]
    args = (opn, close, days, all_days, bench_open, bench_close)
    never = sell & False
    rsi_exit = sell | (rsi > va.STOCK_RSI_OVERBOUGHT)
    strategies = [
        ("A · 🔥 Reversal confirmed (swing) · sell at score ≥ 67", confirmed.fillna(False), sell),
        ("A2 · 🔥 same buys · sell at score ≥ 67 or RSI > 65", confirmed.fillna(False), rsi_exit),
        ("B · 🟠 Early reversal (swing) · sell at score ≥ 67", early.fillna(False), sell),
    ] + [(f"{'C' if k == 2 else 'D'} · ⭐ Long-term, {k}+ of 4 beaten-down signals · held",
          (signals >= k) & lt, never) for k in LT_MIN]

    out = [f"## Backtest {START} → {END} · US watchlist ({len(tickers)} stocks)", "",
           "$1 per buy signal, bought at next day's open, sold at the next open after the sell rule fires; "
           "anything still held is valued at the last day's close.", ""]
    all_trades = []
    for name, mask, exit_rule in strategies:
        df = simulate(name, mask, exit_rule, *args)
        out += summarise(name, df, rows)
        if not df.empty:
            all_trades.append(df)

    first = [d for d in all_days if d >= pd.Timestamp(START)][0]
    hold = (close.loc[days[-1]] / opn.loc[first]).dropna()
    spy = bench_close.at[days[-1]] / bench_open.at[first]
    out += ["### Reference: no strategy",
            f"- $1 in every US watchlist stock on {first.date()}, held to {END}: "
            f"{money(hold.sum())} from {money(len(hold))} ({pct(hold.mean() - 1)})",
            f"- S&P 500 (SPY) same period: {pct(spy - 1)}", "",
            "_Past valuation scores are rebuilt from today's fundamentals scaled by each day's price, "
            "so the score part of the test has some look-ahead. Fees and taxes ignored._"]
    text = "\n".join(out)
    print(text)
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if all_trades:
        pd.concat(all_trades).to_csv("backtest_trades.csv", index=False)


if __name__ == "__main__":
    main()
