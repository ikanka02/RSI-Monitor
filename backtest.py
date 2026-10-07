#!/usr/bin/env python3
"""
Backtest of the Cheap Valuations rules on the US or India watchlist (v2).
Set BT_MARKET=IN for Indian stocks (benchmark Nifty 50); default US (S&P 500).

Rules replayed day by day (signal at a day's close, trade at the next day's open,
same as the live alert that runs at the open on the previous close):
  A  🔥 Reversal confirmed : swing stock, score <= 33, RSI dipped below 35 in the
                             last 10 sessions, now >= 35 and rising, no red flag
  B  🟠 Early reversal     : swing stock, score <= 33, RSI <= 35, up 2 days in a
                             row, 3+ points off its 10-day low, no red flag
  C  ⭐ Long-term          : long-term stock with >= 2 of the 4 beaten-down signals
  D  ⭐ Long-term (strict) : same, >= 3 of 4 signals
Each buy puts $1 in. A and B sell with the live "Bought" rule (score >= 67);
long-term buys are held. Anything still held is valued at the last day's close.
The 🔥 buys are also replayed with other sell rules (RSI, profit target,
trailing stop, time limit) to see which exit works best.
Benchmark: the same $1, same days, in the S&P 500 (SPY).

Past valuation scores are rebuilt two ways:
  Today's        today's P/E, PEG, EV/EBITDA, P/S scaled by each day's price.
                 Has look-ahead: it uses earnings that were not known yet.
  Point-in-time  trailing-12-month P/E, EV/EBITDA and P/S from the quarterly
                 results already published on that day (a quarter counts from
                 60 days after it ends). No PEG. No look-ahead on earnings.
"""
import os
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
MARKET = os.getenv("BT_MARKET", "US").upper()
BENCH, BENCH_NAME, CCY = {"US": ("SPY", "S&P 500", "$"), "IN": ("^NSEI", "Nifty 50", "₹")}[MARKET]
LT_EXTRA = [t.strip().upper() for t in os.getenv("BT_LT_EXTRA", "").split(",") if t.strip()]   # test-only long-term
LT_MIN = (2, 3)
QTR_LAG_DAYS = int(os.getenv("BT_QTR_LAG", "60"))   # results assumed public 60 days after quarter end
STALE_DAYS = 200                                    # ignore results older than this
QTR_ROWS = {
    "ni": ("Net Income Common Stockholders", "Net Income",
           "Net Income From Continuing Operation Net Minority Interest"),
    "rev": ("Total Revenue", "Operating Revenue"),
    "ebitda": ("EBITDA", "Normalized EBITDA"),
}
SWING_EXITS = [
    ("Score ≥ 67 (current rule)", {"score": True}),
    ("RSI above 65", {"rsi": 65}),
    ("RSI above 70", {"rsi": 70}),
    ("+20% profit target", {"target": 0.20}),
    ("15% trailing stop", {"trail": 0.15}),
    ("Sell after 90 days", {"max_days": 90}),
]
HOLD = {}
MODES = ("Point-in-time", "Today's")


# ------------------------------------------------------------------ data
def fundamentals(info):
    g = lambda k: va._num(info.get(k))
    quote, fin = info.get("currency"), info.get("financialCurrency")
    fx = 1.0 if (not quote or not fin or quote == fin) else va.fx_rate(fin, quote)
    debt, cash = g("totalDebt") or 0.0, g("totalCash") or 0.0
    return {"mcap": g("marketCap"), "fx": fx,
            "net_debt": (debt - cash) * fx if fx else None}


def snapshot(items):
    rows, fund = {}, {}
    for t, item in items.items():
        info = va.fetch_info(item.yahoo)
        time.sleep(0.3)
        if not info or not (va._num(info.get("currentPrice")) or va._num(info.get("regularMarketPrice"))):
            print(f"  ! no fundamentals for {t}")
            continue
        rows[t] = va.valuation_row(item, info)
        fund[t] = fundamentals(info)
    return rows, fund


def fetch_quarterly(symbol, retries=3):
    """Quarterly net income, revenue and EBITDA (financial currency), oldest first."""
    for attempt in range(retries):
        try:
            q = yf.Ticker(symbol).quarterly_income_stmt
            if q is not None and not q.empty:
                cols = {}
                for key, names in QTR_ROWS.items():
                    hit = next((n for n in names if n in q.index), None)
                    if hit is not None:
                        s = q.loc[hit]
                        if isinstance(s, pd.DataFrame):
                            s = s.iloc[0]
                        cols[key] = pd.to_numeric(s, errors="coerce")
                if cols:
                    df = pd.DataFrame(cols)
                    idx = pd.to_datetime(df.index)
                    if getattr(idx, "tz", None) is not None:
                        idx = idx.tz_localize(None)
                    df.index = idx
                    return df.sort_index()
        except Exception as exc:
            print(f"  ! {symbol} quarterly: {type(exc).__name__}: {exc}")
        if attempt < retries - 1:
            time.sleep(5 * (2 ** attempt))
    return None


def download(symbols):
    end = (date.today() + timedelta(days=1)).isoformat()
    data = yf.download(symbols, start=HIST_START, end=end, auto_adjust=True,
                       progress=False, threads=True)
    opn, close = data["Open"], data["Close"]
    if getattr(close.index, "tz", None) is not None:
        opn.index = opn.index.tz_localize(None)
        close.index = close.index.tz_localize(None)
    return opn, close


# ------------------------------------------------------------- scoring
def rsi_frame(close):
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for c in close.columns:
        s = close[c].dropna()
        vals = va.rsi_series(s.values)
        if vals:
            out.loc[s.index[va.RSI_PERIOD:], c] = vals
    return out


def tile(series, like):
    return pd.DataFrame(np.tile(series.reindex(like.columns).values, (len(like), 1)),
                        index=like.index, columns=like.columns)


def composite(parts, has_price):
    """Percentile-rank each metric across stocks per day (0 cheapest), then average."""
    stacks = []
    for vals, worst in parts:
        vals = vals.where(vals > 0)
        n = vals.notna().sum(axis=1)
        pct = vals.rank(axis=1, method="average").sub(1).div((n - 1).where(n > 1), axis=0)
        single = vals.notna() & np.tile((n == 1).values[:, None], (1, vals.shape[1]))
        pct = pct.mask(single, 0.5)
        if worst is not None:
            pct = pct.mask(has_price & worst.fillna(False).astype(bool), 1.0)
        stacks.append(pct.values.astype(float))
    arr = np.stack(stacks)
    count = (~np.isnan(arr)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(arr, axis=0) * 100
    mean[count < va.MIN_METRICS] = np.nan
    return pd.DataFrame(mean, index=has_price.index, columns=has_price.columns)


def score_today(close, rows):
    tickers = list(close.columns)
    ratio = close / close.ffill().iloc[-1]
    parts = []
    for metric, worst in (("pe", "pe_worst"), ("peg", None), ("ev_ebitda", "ev_worst"), ("ps", None)):
        base = pd.Series({t: va._num(rows[t][metric]) for t in tickers}, dtype=float)
        flag = tile(pd.Series({t: bool(rows[t][worst]) for t in tickers}), close) if worst else None
        parts.append((ratio.mul(base, axis=1), flag))
    return composite(parts, close.notna())


def ttm_frame(quarterly, key, index, fx):
    out = pd.DataFrame(np.nan, index=index, columns=list(quarterly), dtype=float)
    for t, q in quarterly.items():
        if q is None or key not in q or not fx.get(t):
            continue
        s = q[key].dropna()
        if s.empty:
            continue
        known = s.index + pd.Timedelta(days=QTR_LAG_DAYS)
        vals = []
        for d in index:
            avail = s[known <= d]
            if len(avail) >= 2 and (d - avail.index[-1]).days <= STALE_DAYS:
                last = avail.iloc[-4:]
                vals.append(float(last.sum()) * 4 / len(last) * fx[t])   # annualise if < 4 quarters
            else:
                vals.append(np.nan)
        out[t] = vals
    return out


def score_pit(close, fund, quarterly):
    tickers = list(close.columns)
    mcap = (close / close.ffill().iloc[-1]).mul(pd.Series({t: fund[t]["mcap"] for t in tickers}, dtype=float), axis=1)
    fx = {t: fund[t]["fx"] for t in tickers}
    q = {t: quarterly.get(t) for t in tickers}
    ni, rev, ebitda = (ttm_frame(q, k, close.index, fx) for k in ("ni", "rev", "ebitda"))
    ev = mcap.add(pd.Series({t: fund[t]["net_debt"] for t in tickers}, dtype=float), axis=1)
    parts = [((mcap / ni).where(ni > 0), ni <= 0),
             ((ev / ebitda).where(ebitda > 0), ebitda <= 0),
             ((mcap / rev).where(rev > 0), None)]
    return composite(parts, close.notna()), ni


def build_signals(close, rsi, score, red, lt):
    prev, prev2 = rsi.shift(1), rsi.shift(2)
    low = rsi.rolling(va.REVERSAL_LOOKBACK + 1, min_periods=va.REVERSAL_LOOKBACK + 1).min()
    hi = close.rolling(252, min_periods=1).max()
    lo = close.rolling(252, min_periods=1).min()
    lt_f = tile(lt, close).astype(bool)
    swing_ok = ~lt_f & ~red
    cheap = score <= va.CHEAP_MAX_SCORE
    confirmed = cheap & swing_ok & (low < va.STOCK_RSI_OVERSOLD) & (rsi >= va.STOCK_RSI_OVERSOLD) & (rsi > prev)
    early = (cheap & swing_ok & ~confirmed & (rsi <= va.STOCK_RSI_OVERSOLD) & (rsi > prev) & (prev > prev2)
             & ((rsi - low) >= va.EARLY_MIN_REBOUND))
    count = (((1 - close / hi) * 100 >= va.LT_DRAWDOWN_PCT).astype(int)
             + ((close / lo - 1) * 100 <= va.NEAR_52W_LOW_PCT).astype(int)
             + (rsi < va.STOCK_RSI_OVERSOLD).astype(int) + cheap.astype(int))
    count = count.where(close.notna(), 0)
    return {"confirmed": confirmed.fillna(False), "early": early.fillna(False),
            "lt2": (count >= LT_MIN[0]) & lt_f, "lt3": (count >= LT_MIN[1]) & lt_f,
            "expensive": (score >= va.HIGH_VAL_MIN_SCORE).fillna(False)}


# ----------------------------------------------------------- simulation
def exit_hit(rule, held, d, c, r, expensive):
    if rule.get("score") and expensive:
        return True
    if rule.get("rsi") is not None and pd.notna(r) and r > rule["rsi"]:
        return True
    if pd.notna(c):
        if rule.get("target") is not None and c / held["buy_px"] - 1 >= rule["target"]:
            return True
        if rule.get("trail") is not None and c <= held["peak"] * (1 - rule["trail"]):
            return True
    if rule.get("max_days") is not None and (d - held["buy_day"]).days >= rule["max_days"]:
        return True
    return False


def simulate(entry, rule, expensive, ctx):
    opn, close, rsi, days, all_days, bench_open, bench_close = ctx
    trades = []
    pos = {d: i for i, d in enumerate(all_days)}
    last_day = days[-1]
    for t in entry.columns:
        held = None
        for d in days:
            i = pos[d] + 1
            nxt = all_days[i] if i < len(all_days) else None
            can_trade = nxt is not None and nxt <= last_day
            if held is None:
                if can_trade and bool(entry.at[d, t]):
                    px = opn.at[nxt, t]
                    if pd.notna(px) and px > 0:
                        held = {"ticker": t, "signal": d, "buy_day": nxt, "buy_px": float(px),
                                "peak": float(px), "bench_buy": float(bench_open.at[nxt])}
            elif d >= held["buy_day"]:
                c = close.at[d, t]
                if pd.notna(c):
                    held["peak"] = max(held["peak"], float(c))
                if can_trade and exit_hit(rule, held, d, c, rsi.at[d, t], bool(expensive.at[d, t])):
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
    return df.drop(columns="peak")


# -------------------------------------------------------------- report
def money(x):
    return CCY + f"{x:,.2f}"


def pct(x):
    return f"{x * 100:+.1f}%"


def stat_cells(df):
    if df.empty:
        return "0 | – | – | – | – | –"
    n = len(df)
    v, b = df["value"].sum(), df["bench_value"].sum()
    return (f"{n} | {money(n)} → {money(v)} | **{pct(v / n - 1)}** | {pct(b / n - 1)} | "
            f"{(df['value'] > 1).mean() * 100:.0f}% | {df['days'].mean():.0f}")


def trade_rows(df, rows):
    out = []
    for _, r in df.sort_values("buy_day").iterrows():
        nm = rows.get(r.ticker, {}).get("name", r.ticker)
        sold = "held" if r.open else str(pd.Timestamp(r.sell_day).date())
        out.append(f"| {nm} ({r.ticker}) | {pd.Timestamp(r.buy_day).date()} | {sold} | "
                   f"{pct(r.value - 1)} | {pct(r.bench_value - 1)} |")
    return out


def main():
    lists, _ = va.load_watchlist()
    items = lists[MARKET]
    for t in LT_EXTRA:
        if t in items and not items[t].is_long_term:
            items[t].categories.append("[LT] backtest")
    if any(t not in items for t in LT_EXTRA):
        print(f"  ! not in the {MARKET} list: {[t for t in LT_EXTRA if t not in items]}")
    print(f"Snapshot of fundamentals for {len(items)} {MARKET} stocks...")
    rows, fund = snapshot(items)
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

    print("Quarterly results...")
    quarterly = {}
    for t in tickers:
        quarterly[t] = fetch_quarterly(ysym[t])
        time.sleep(0.3)
        q = quarterly[t]
        print(f"  {t:<8} {0 if q is None else len(q)} quarters"
              + (f" {q.index[0].date()} → {q.index[-1].date()}" if q is not None and len(q) else ""))

    rsi = rsi_frame(close)
    all_days = list(cal)
    days = [d for d in all_days if pd.Timestamp(START) <= d <= pd.Timestamp(END)]
    ctx = (opn, close, rsi, days, all_days, bench_open, bench_close)
    lt = pd.Series({t: bool(rows[t]["long_term"]) for t in tickers})
    static_loss = tile(pd.Series({t: "loss-making" in rows[t]["risk"] for t in tickers}), close)
    debt_flag = tile(pd.Series({t: "debt/equity" in rows[t]["risk"] for t in tickers}), close)

    s_pit, ni = score_pit(close, fund, quarterly)
    loss_pit = (ni < 0).where(ni.notna(), static_loss).astype(bool)
    modes = {
        "Point-in-time": (s_pit, loss_pit | debt_flag),
        "Today's": (score_today(close, rows), tile(pd.Series({t: bool(rows[t]["red_flag"]) for t in tickers}), close)),
    }
    win = s_pit.loc[days]
    covered = int(win.notna().any().sum())
    full_from = next((d for d in days if win.loc[d].notna().mean() >= 0.8), None)

    main_rules = [("A · 🔥 Reversal confirmed · sell at score ≥ 67", "confirmed", {"score": True}),
                  ("B · 🟠 Early reversal · sell at score ≥ 67", "early", {"score": True}),
                  ("C · ⭐ Long-term, 2+ of 4 signals · hold", "lt2", HOLD),
                  ("D · ⭐ Long-term, 3+ of 4 signals · hold", "lt3", HOLD)]
    results, exits, all_trades = {}, {}, []
    for mode, (score, red) in modes.items():
        sig = build_signals(close, rsi, score, red, lt)
        for name, key, rule in main_rules:
            df = simulate(sig[key], rule, sig["expensive"], ctx)
            results[(name, mode)] = df
            if not df.empty:
                all_trades.append(df.assign(mode=mode, rule=name))
        for name, rule in SWING_EXITS:
            df = simulate(sig["confirmed"], rule, sig["expensive"], ctx)
            exits[(name, mode)] = df
            if not df.empty:
                all_trades.append(df.assign(mode=mode, rule="🔥 exit: " + name))

    first = [d for d in all_days if d >= pd.Timestamp(START)][0]
    hold = (close.loc[days[-1]] / opn.loc[first]).dropna()
    spy = bench_close.at[days[-1]] / bench_open.at[first]

    head = f"| Rule | Scores | Buys | {CCY} in → out | Return | {BENCH_NAME} same days | Win | Avg days |"
    out = [f"## Backtest v2 · {START} → {END} · {MARKET} watchlist ({len(tickers)} stocks)", "",
           f"{CCY}1 per buy at the next day's open, sold at the next open after the sell rule fires; "
           f"anything still held is valued at the last close. {BENCH_NAME} = same {CCY} in {BENCH} on the same days.", "",
           "**Scores:** *Point-in-time* = quarterly results already published that day "
           f"(TTM P/E, EV/EBITDA, P/S; {QTR_LAG_DAYS}-day reporting lag; no PEG). "
           "*Today's* = today's fundamentals scaled by price (look-ahead).",
           f"Point-in-time coverage: {covered} of {len(tickers)} stocks; 80%+ of stocks scored from "
           f"{full_from.date() if full_from is not None else 'never'}.", "",
           *([f"Treated as long-term for this test: {', '.join(t for t in LT_EXTRA if t in tickers)}"
              + (f" (no data: {', '.join(t for t in LT_EXTRA if t not in tickers)})"
                 if any(t not in tickers for t in LT_EXTRA) else ""), ""] if LT_EXTRA else []),
           "### Main rules", head, "|---|---|---|---|---|---|---|---|"]
    for name, _, _ in main_rules:
        for mode in MODES:
            out.append(f"| {name} | {mode} | {stat_cells(results[(name, mode)])} |")
    out += ["", "### 🔥 buys: which sell rule works best?",
            head.replace("| Rule |", "| Sell rule |").replace("Buys", "Trades"),
            "|---|---|---|---|---|---|---|---|"]
    for name, _ in SWING_EXITS:
        for mode in MODES:
            out.append(f"| {name} | {mode} | {stat_cells(exits[(name, mode)])} |")
    out += ["", "### Reference: no strategy",
            f"- {CCY}1 in every {MARKET} watchlist stock on {first.date()}, held to {END}: "
            f"{money(hold.sum())} from {money(len(hold))} ({pct(hold.mean() - 1)})",
            f"- {BENCH_NAME} ({BENCH}) same period: {pct(spy - 1)}", ""]
    for mode in MODES:
        for name, _, _ in main_rules:
            df = results[(name, mode)]
            if df.empty:
                continue
            out += [f"#### {name} · {mode}", f"| Stock | Bought | Sold | Result | {BENCH_NAME} same days |",
                    "|---|---|---|---|---|"] + trade_rows(df, rows) + [""]
        for name, _ in SWING_EXITS[1:]:
            df = exits[(name, mode)]
            if df.empty:
                continue
            out += [f"#### 🔥 sell rule: {name} · {mode}", f"| Stock | Bought | Sold | Result | {BENCH_NAME} same days |",
                    "|---|---|---|---|---|"] + trade_rows(df, rows) + [""]
    out.append("_Fees and taxes ignored. Small samples: treat differences of a few % as noise._")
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
