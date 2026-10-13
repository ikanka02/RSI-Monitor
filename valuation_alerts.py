#!/usr/bin/env python3
"""
Cheap Valuations -> Telegram

India run (NSE open) : Indian stocks
US run    (NYSE open): US stocks + crypto RSI
Each run sends two Telegram messages: (1) RSI(14, 1D) of every stock on the
list, lowest first (plus crypto on the US run; crypto is RSI-only), then
(2) a short buy / sell summary for stocks built from the rules below.

Rules
  1. Stocks get a composite valuation score (0 = cheapest, 100 = priciest),
     ranked against the other stocks of the same market in the watchlist.
     Metrics: P/E (forward, else TTM), PEG, EV/EBITDA, Price/Sales.
     -> Long-term stocks (Mega, Precision Engineering, or any category marked
        [LT]) get their own section, cheapest (lowest score) first. Signals:
        20%+ below 52-week high, within 10% of 52-week low, RSI below 35,
        cheap valuation. They are kept out of the swing tiers below.
     -> High-risk names are tagged (loss-making, high beta, small cap,
        heavy debt, listed < 1 year) so the position can be kept small.
     -> Every stock line shows RSI(14) on daily candles (last completed day).
     -> Every section is sorted by valuation score, cheapest (lowest) first.
     -> Cheap stocks (cheapest third) are tiered by RSI behaviour:
        🔥 reversal confirmed : RSI dipped below 35 in the last 10 days, is back
                                at/above 35 and rising; no loss / heavy debt
        🟠 early reversal     : RSI still at/below 35 but up 2 days in a row and
                                at least 3 points off its 10-day low; no loss / heavy debt
        👀 oversold, waiting  : RSI below 35, not turning yet
        Each tier line shows the 10-day RSI low, the rebound from it, and
        📈 / 📉 for price above / below its 200-day average.
  2. Crypto: Wilder RSI-14 on daily candles, RSI report only (marks below
     CRYPTO_RSI_BUY and above CRYPTO_RSI_SELL).
  3. Expensive: every stock in the priciest third (score >= HIGH_VAL_MIN_SCORE)
     is listed under 🔴; 🔺 on a line means it is also overbought.

Usage
  python valuation_alerts.py                 # market picked from CRON_SCHEDULE env
  python valuation_alerts.py --market us     # manual run (ignores holiday check)
  python valuation_alerts.py --market india --dry-run   # print, don't send
"""
import argparse
import html
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ----------------------------------------------------------------- settings
WATCHLIST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "valuation_watchlist.txt")
CHEAP_MAX_SCORE = 33.3        # "cheap" at or below this score (cheapest third)
NEAR_52W_LOW_PCT = 10.0       # long-term: "near low" within this % of 52W low
LT_DRAWDOWN_PCT = 20.0        # long-term: "beaten down" at 20%+ below 52W high
LT_BUY_SIGNALS = 3            # long-term buy zone: 3+ of the 4 signals (backtest: 2+ lagged the S&P)
LONG_TERM_CATEGORIES = ("mega", "precision engineering")   # category name starts with
LT_MARKER = "[lt]"            # or put [LT] in any category heading, e.g. "AI COOLING [LT] :"
HIGH_VAL_MIN_SCORE = 66.7     # Bought stock flagged at or above this score
MIN_METRICS = 2               # metrics needed before a stock gets a score
RSI_PERIOD = 14
CRYPTO_RSI_BUY = 30
CRYPTO_RSI_SELL = 70
STOCK_RSI_OVERSOLD = 35       # stock RSI below this = oversold (old RSI monitor's buy line)
STOCK_RSI_OVERBOUGHT = 65     # stock RSI above this = overbought
TOP_PICKS = 10                # max lines per reversal tier
REVERSAL_LOOKBACK = 10        # sessions to look back for the RSI low
EARLY_MIN_REBOUND = 3         # early reversal: RSI at least this far above its low
DMA_DAYS = 200
MARKET_CLOSE = {"IN": (15, 30), "US": (16, 0)}   # local time; before this, today's bar is partial
SLEEP_BETWEEN_CALLS = 0.4     # seconds, keeps Yahoo happy

# High-risk tag: any one of these is enough
HIGH_RISK_BETA = 2.0                        # moves 2x the market or more
SMALL_CAP = {"US": 2e9, "IN": 5e10}         # US $2B, India Rs 5,000 Cr
HIGH_RISK_DEBT_EQUITY = 200                 # Yahoo reports % (200 = 2x); banks/NBFCs skipped
NEW_LISTING_DAYS = 365

# Must match the cron lines in .github/workflows/valuation-alerts.yml
# GitHub often starts scheduled runs hours late, so each market has several
# slots; the workflow lets only the first run of the day send (cache flag).
# Any time before the open gives the same report (it uses the last close).
CRON_INDIA = ("20 21 * * 0-4",   # 02:50 IST
              "50 0 * * 1-5",    # 06:20 IST
              "50 3 * * 1-5",    # 09:20 IST
              "50 6 * * 1-5")    # 12:20 IST
CRON_US = ("35 9 * * 1-5",       # 05:35 New York (summer) / 04:35 (winter)
           "35 13 * * 1-5",      # 09:35 summer
           "35 14 * * 1-5",      # 09:35 winter
           "35 17 * * 1-5")      # 13:35 summer
QUIET_HOURS_IST = (22, 7)        # messages sent 22:00–07:00 IST arrive silently

YAHOO_CRYPTO_OVERRIDES = {"HYPE": "HYPE32196-USD"}
IN_SYMBOL_RENAMES = {"MCDOWELL-N": "UNITDSPR"}   # NSE renamed United Spirits

# Lets plain names ("Tesla") work in the watchlist too
NAME_ALIASES = {
    "alphabet": "GOOGL", "google": "GOOGL", "tesla": "TSLA", "spacex": "SPCX",
    "meta": "META", "microsoft": "MSFT", "amazon": "AMZN", "nvidia": "NVDA",
    "eaton": "ETN", "eli lilly": "LLY", "el lilly": "LLY", "duolingo": "DUOL",
    "spotify": "SPOT", "quantinuum": "QNT", "bitcoin": "BTC", "ethereum": "ETH",
}

MARKET_LABEL = {"IN": "🇮🇳 India open", "US": "🇺🇸 US open"}
MARKET_TZ = {"IN": "Asia/Kolkata", "US": "America/New_York"}
CALENDAR = {"IN": "XBOM", "US": "XNYS"}


# ----------------------------------------------------------------- watchlist
@dataclass
class Item:
    ticker: str
    name: str
    market: str                      # "US" | "IN" | "CRYPTO"
    yahoo: str
    categories: list = field(default_factory=list)

    @property
    def is_long_term(self):
        for c in self.categories:
            low = c.lower()
            if LT_MARKER in low or low.startswith(LONG_TERM_CATEGORIES):
                return True
        return False


SECTION_PATTERNS = [
    ("BOUGHT", re.compile(r"^bought\b", re.I)),
    ("CRYPTO", re.compile(r"^crypto\b", re.I)),
    ("IN", re.compile(r"^india(n)?\b.*watchlist", re.I)),
    ("US", re.compile(r"^us\b.*watchlist", re.I)),
]
SEP_RE = re.compile(r"\s+[-–—]\s+")
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9&.\-=]{0,19}$")
RULE_RE = re.compile(r"^[-=_\s]+$")


def yahoo_symbol(ticker, market):
    if market == "IN":
        ticker = IN_SYMBOL_RENAMES.get(ticker, ticker)
        return ticker if ticker.endswith((".NS", ".BO")) else ticker + ".NS"
    if market == "CRYPTO":
        if ticker in YAHOO_CRYPTO_OVERRIDES:
            return YAHOO_CRYPTO_OVERRIDES[ticker]
        return ticker if ticker.endswith("-USD") else ticker + "-USD"
    return ticker


def parse_item(line):
    """Return (ticker, name) or None."""
    parts = SEP_RE.split(line, maxsplit=1)
    left = parts[0].strip()
    right = parts[1].strip() if len(parts) > 1 else ""
    if TICKER_RE.match(left):
        return left, right or left
    if right and TICKER_RE.match(right):          # "IonQ - IONQ"
        return right, left
    alias = NAME_ALIASES.get(left.lower())
    if alias:
        return alias, left
    return None


def load_watchlist(path=WATCHLIST_FILE):
    """Returns ({market: {ticker: Item}}, [bought (ticker, name)])."""
    lists = {"US": {}, "IN": {}, "CRYPTO": {}}
    bought_raw = []
    section, category = None, None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or RULE_RE.match(line):
                continue
            header = next((s for s, rx in SECTION_PATTERNS if rx.match(line)), None)
            if header:
                section, category = header, None
                continue
            if section is None:
                continue
            if line.endswith(":"):
                category = line.rstrip(":").strip()
                continue
            parsed = parse_item(line)
            if not parsed:
                print(f"  ! Could not read line, skipped: {line!r}")
                continue
            ticker, name = parsed
            if section == "BOUGHT":
                bought_raw.append((ticker, name))
                continue
            book = lists[section]
            if ticker in book:
                if category and category not in book[ticker].categories:
                    book[ticker].categories.append(category)
            else:
                book[ticker] = Item(ticker, name, section,
                                    yahoo_symbol(ticker, section),
                                    [category] if category else [])
    return lists, bought_raw


def resolve_bought(lists, bought_raw):
    """Attach each holding to a market; holdings not in the watchlist are added."""
    held = {"US": set(), "IN": set(), "CRYPTO": set()}
    for ticker, name in bought_raw:
        market = next((m for m in ("US", "IN", "CRYPTO") if ticker in lists[m]), None)
        if market is None:
            if ticker.endswith((".NS", ".BO")):
                market = "IN"
            elif ticker.endswith("-USD"):
                market = "CRYPTO"
            else:
                market = "US"
            lists[market][ticker] = Item(ticker, name, market,
                                         yahoo_symbol(ticker, market), ["Bought"])
        held[market].add(ticker)
    return held


# ----------------------------------------------------------------- data
def _num(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def fetch_info(symbol, retries=3):
    for attempt in range(retries):
        try:
            info = yf.Ticker(symbol).info
            if info:
                return info
        except Exception as exc:                       # rate limit / network
            print(f"  ! {symbol}: {type(exc).__name__}: {exc}")
        if attempt < retries - 1:
            time.sleep(5 * (2 ** attempt))
    return None


def fetch_closes(symbol, period="1y", retries=3):
    for attempt in range(retries):
        try:
            hist = yf.Ticker(symbol).history(period=period, interval="1d",
                                             auto_adjust=False)
            closes = hist["Close"].dropna() if hist is not None and not hist.empty else None
            if closes is not None and len(closes):
                return closes
        except Exception as exc:
            print(f"  ! {symbol}: {type(exc).__name__}: {exc}")
        if attempt < retries - 1:
            time.sleep(5 * (2 ** attempt))
    return None


_fx_cache = {}


def fx_rate(src, dst):
    """Units of dst per 1 src (e.g. TWD->USD)."""
    if not src or not dst or src == dst:
        return 1.0
    key = (src, dst)
    if key not in _fx_cache:
        closes = fetch_closes(f"{src}{dst}=X", period="5d")
        _fx_cache[key] = float(closes.iloc[-1]) if closes is not None else None
    return _fx_cache[key]


def valuation_row(item, info):
    """Pull the four metrics. Recomputes ratios when the company reports in a
    different currency from its quote (ADRs like TSM/SONY), where Yahoo's own
    P/S and EV/EBITDA are known to be wrong."""
    g = lambda k: _num(info.get(k))
    price = g("currentPrice") or g("regularMarketPrice")
    mcap = g("marketCap")
    quote_ccy, fin_ccy = info.get("currency"), info.get("financialCurrency")
    same_ccy = not fin_ccy or not quote_ccy or fin_ccy == quote_ccy
    fx = 1.0 if same_ccy else fx_rate(fin_ccy, quote_ccy)

    def conv(v):
        return v * fx if (v is not None and fx) else None

    revenue, ebitda = conv(g("totalRevenue")), conv(g("ebitda"))
    net_income = conv(g("netIncomeToCommon"))
    debt, cash = conv(g("totalDebt")) or 0.0, conv(g("totalCash")) or 0.0

    # --- P/E: forward if sane, else TTM
    ttm_pe = (mcap / net_income) if (mcap and net_income and net_income > 0) else None
    if ttm_pe is None and same_ccy and (g("trailingPE") or 0) > 0:
        ttm_pe = g("trailingPE")
    fwd_pe = g("forwardPE") if same_ccy else None      # forward EPS unreliable for ADRs
    pe, pe_src = (fwd_pe, "fwd") if (fwd_pe and fwd_pe > 0) else (ttm_pe, "ttm")
    eps = g("trailingEps")
    loss_making = pe is None and (
        (net_income is not None and net_income < 0)
        or (eps is not None and eps < 0)
        or (g("forwardPE") is not None and g("forwardPE") < 0))
    if pe is not None and pe < 1:                      # data error guard
        pe = None

    # --- PEG
    peg = g("trailingPegRatio") or g("pegRatio")
    if peg is not None and not (0 < peg < 50):
        peg = None

    # --- EV/EBITDA
    ev = g("enterpriseValue") if same_ccy else ((mcap + debt - cash) if mcap else None)
    ev_ebitda, ev_negative = None, False
    if ev and ebitda:
        if ebitda > 0:
            ev_ebitda = ev / ebitda
        else:
            ev_negative = True
    elif same_ccy and (g("enterpriseToEbitda") or 0) > 0:
        ev_ebitda = g("enterpriseToEbitda")

    # --- P/S
    ps = (mcap / revenue) if (mcap and revenue and revenue > 0) else None
    if ps is None and same_ccy:
        ps = g("priceToSalesTrailing12Months")
    if ps is not None and ps < 0.05:                   # data error guard
        ps = None

    low52, high52 = g("fiftyTwoWeekLow"), g("fiftyTwoWeekHigh")
    pct_above_low = ((price / low52 - 1) * 100) if (price and low52) else None
    pct_below_high = ((1 - price / high52) * 100) if (price and high52) else None

    # --- high-risk flags
    risk = []
    if (g("netIncomeToCommon") or 0) < 0 or (eps or 0) < 0:
        risk.append("loss-making")
    beta = g("beta")
    if beta is not None and beta >= HIGH_RISK_BETA:
        risk.append(f"beta {beta:.1f}")
    base_ccy = "INR" if item.market == "IN" else "USD"
    to_base = 1.0 if quote_ccy in (None, base_ccy) else fx_rate(quote_ccy, base_ccy)
    if mcap and to_base and mcap * to_base < SMALL_CAP.get(item.market, 0):
        cap = mcap * to_base
        risk.append(f"small cap ₹{cap / 1e7:,.0f} Cr" if item.market == "IN"
                    else f"small cap ${cap / 1e9:.1f}B")
    de = g("debtToEquity")
    if de is not None and de > HIGH_RISK_DEBT_EQUITY and info.get("sector") != "Financial Services":
        risk.append(f"debt/equity {de / 100:.1f}x")
    first_ms = g("firstTradeDateMilliseconds") or ((g("firstTradeDateEpochUtc") or 0) * 1000)
    if first_ms and (time.time() * 1000 - first_ms) < NEW_LISTING_DAYS * 86_400_000:
        risk.append("listed <1y")

    return {
        "ticker": item.ticker, "name": item.name, "long_term": item.is_long_term,
        "category": ", ".join(item.categories), "price": price,
        "currency": quote_ccy, "pe": pe, "pe_src": pe_src,
        "pe_worst": bool(loss_making), "peg": peg, "ev_ebitda": ev_ebitda,
        "ev_worst": ev_negative, "ps": ps, "low52": low52,
        "pct_above_low": pct_above_low, "pct_below_high": pct_below_high, "risk": ", ".join(risk),
        "red_flag": any(x == "loss-making" or x.startswith("debt/equity") for x in risk),
    }


def score_universe(rows):
    """Composite percentile score: 0 = cheapest, 100 = priciest."""
    df = pd.DataFrame(rows).set_index("ticker")
    pct = {}
    for metric, worst_col in (("pe", "pe_worst"), ("peg", None),
                              ("ev_ebitda", "ev_worst"), ("ps", None)):
        s = pd.to_numeric(df[metric], errors="coerce")
        valid = s[s > 0]
        col = pd.Series(np.nan, index=df.index)
        if len(valid) == 1:
            col.loc[valid.index] = 0.5
        elif len(valid) > 1:
            col.loc[valid.index] = (valid.rank(method="average") - 1) / (len(valid) - 1)
        if worst_col:
            col[df[worst_col].astype(bool)] = 1.0       # losses / negative EBITDA
        pct[metric] = col
    pct = pd.DataFrame(pct)
    df["n_metrics"] = pct.notna().sum(axis=1)
    df["score"] = (pct.mean(axis=1) * 100).where(df["n_metrics"] >= MIN_METRICS)
    return df


def _rsi_value(avg_g, avg_l):
    return 100.0 if avg_l == 0 else 100 - 100 / (1 + avg_g / avg_l)


def rsi_series(closes, period=RSI_PERIOD):
    """Daily RSI values, same as TradingView ta.rsi (RMA seeded with SMA)."""
    delta = np.diff(np.asarray(closes, dtype=float))
    if len(delta) < period:
        return []
    gains, losses = np.clip(delta, 0, None), np.clip(-delta, 0, None)
    avg_g, avg_l = gains[:period].mean(), losses[:period].mean()
    out = [_rsi_value(avg_g, avg_l)]
    for i in range(period, len(delta)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        out.append(_rsi_value(avg_g, avg_l))
    return out


def wilder_rsi(closes, period=RSI_PERIOD):
    s = rsi_series(closes, period)
    return s[-1] if s else None


def completed_closes(closes, market):
    """Drop today's still-forming daily bar so RSI reflects the last full session."""
    if closes is None or not len(closes):
        return closes
    last = closes.index[-1]
    if not hasattr(last, "date"):
        return closes
    now = datetime.now(ZoneInfo(MARKET_TZ.get(market, "UTC")))
    if last.date() == now.date() and (now.hour, now.minute) < MARKET_CLOSE.get(market, (24, 0)):
        return closes.iloc[:-1]
    return closes


def technicals(closes):
    out = {"rsi": None, "rsi_prev": None, "rsi_prev2": None, "rsi_low": None,
           "rebound": None, "above_dma200": None}
    if closes is None or len(closes) < RSI_PERIOD + 3:
        return out
    s = rsi_series(closes)
    low = min(s[-(REVERSAL_LOOKBACK + 1):])
    out.update(rsi=s[-1], rsi_prev=s[-2], rsi_prev2=s[-3], rsi_low=low, rebound=s[-1] - low)
    if len(closes) >= DMA_DAYS:
        out["above_dma200"] = bool(float(closes.iloc[-1]) > float(closes.iloc[-DMA_DAYS:].mean()))
    return out


# ----------------------------------------------------------------- formatting
def f(x, d=1):
    return "–" if x is None or pd.isna(x) else f"{x:,.{d}f}"


def esc(s):
    return html.escape(str(s), quote=False)


def label(ticker, name=None):
    """Company / coin name first, then its code."""
    if name and str(name).strip() and str(name) != str(ticker):
        return f"<b>{esc(name)}</b> ({esc(ticker)})"
    return f"<b>{esc(ticker)}</b>"


def metric_bits(r):
    bits = [f"P/E {f(r.pe)}" if pd.notna(r.pe) else ("Loss-making" if r.pe_worst else None)]
    if pd.notna(r.peg):
        bits.append(f"PEG {f(r.peg, 2)}")
    elif pd.notna(r.ev_ebitda):
        bits.append(f"EV/EBITDA {f(r.ev_ebitda)}")
    elif pd.notna(r.ps):
        bits.append(f"P/S {f(r.ps)}")
    return " · ".join(b for b in bits if b)


def rsi_bit(rsi, prev=None):
    if rsi is None or pd.isna(rsi):
        return "RSI –"
    arrow = "" if prev is None or pd.isna(prev) else ("↑" if rsi > prev else "↓")
    mark = "🔻" if rsi < STOCK_RSI_OVERSOLD else ("🔺" if rsi > STOCK_RSI_OVERBOUGHT else "")
    return f"RSI {rsi:.0f}{arrow}{mark}"


def trend_tag(r, long=True):
    v = r.above_dma200
    if v is None or pd.isna(v):
        return ""
    if bool(v):
        return "📈 Uptrend pullback" if long else "📈"
    return "📉 Downtrend rebound" if long else "📉"


def tier_line(t, r, held):
    tag = " 💼" if t in held else ""
    line = (f"• {label(t, r['name'])}{tag} · score {f(r.score, 0)} · {rsi_bit(r.rsi, r.rsi_prev)}"
            f" · low {f(r.rsi_low, 0)} (+{f(r.rebound, 0)})")
    detail = " · ".join(x for x in (metric_bits(r), trend_tag(r)) if x)
    return line + f"\n    {detail}" + risk_line(r)


def stock_line(prefix, ticker, r, held, extra="", show_score=True):
    tag = " 💼" if ticker in held else ""
    score = f" · score {f(r.score, 0)}" if show_score else ""
    line = f"{prefix} {label(ticker, r['name'])}{tag}{score} · {rsi_bit(r.rsi, r.rsi_prev)} · {metric_bits(r)}"
    return line + (f" · {extra}" if extra else "")


def risk_line(r):
    return f"\n    ⚠️ High risk: {esc(r.risk)}" if r.risk else ""


def split_message(text, limit=4000):
    chunks, cur = [], ""
    for block in text.split("\n"):
        if cur and len(cur) + len(block) + 1 > limit:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{block}" if cur else block
    if cur:
        chunks.append(cur)
    return chunks


def quiet_now():
    hour = datetime.now(ZoneInfo("Asia/Kolkata")).hour
    start, end = QUIET_HOURS_IST
    return hour >= start or hour < end


def send_telegram(text, dry_run=False, silent=False):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    print("\n" + "=" * 60 + "\n" + text + "\n" + "=" * 60)
    if dry_run:
        print("Dry run: message not sent.")
        return
    if not token or not chat_id:
        sys.exit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing – check repo secrets.")
    for chunk in split_message(text):
        resp = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                             json={"chat_id": chat_id, "text": chunk,
                                   "parse_mode": "HTML",
                                   "disable_web_page_preview": True,
                                   "disable_notification": silent},
                             timeout=30)
        if not resp.ok:
            sys.exit(f"Telegram error {resp.status_code}: {resp.text}")
    print("Sent to Telegram.")


def write_step_summary(market, df, crypto_rows):
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    out = [f"## Valuation ranking – {MARKET_LABEL.get(market, market)}", "",
           "| # | Ticker | Score | Tier | RSI | Prev | 10d low | 200DMA | P/E | PEG | EV/EBITDA | P/S | % above 52W low | High risk | Category |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    if df is not None:
        for i, (t, r) in enumerate(df.sort_values("score", na_position="last").iterrows(), 1):
            pe = f(r.pe) + (f" ({r.pe_src})" if pd.notna(r.pe) else "") if not r.pe_worst else "loss"
            dma = "–" if r.above_dma200 is None or pd.isna(r.above_dma200) else ("above" if bool(r.above_dma200) else "below")
            out.append(f"| {i} | {t} | {f(r.score, 0)} | {r.get('tier', '') or '–'} | {f(r.rsi, 0)} | {f(r.rsi_prev, 0)} | "
                       f"{f(r.rsi_low, 0)} | {dma} | {pe} | {f(r.peg, 2)} | "
                       f"{'neg' if r.ev_worst else f(r.ev_ebitda)} | {f(r.ps)} | "
                       f"{f(r.pct_above_low)} | {r.risk or '–'} | {r.category} |")
    if crypto_rows:
        out += ["", "## Crypto RSI (14, 1D)", "", "| Coin | RSI | Price |", "|---|---|---|"]
        out += [f"| {c['ticker']} | {f(c['rsi'])} | {f(c['price'], 4)} |" for c in crypto_rows]
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


# ----------------------------------------------------------------- run logic
def resolve_market(args):
    if args.market:
        return {"india": "IN", "us": "US"}[args.market], True
    cron = os.getenv("CRON_SCHEDULE", "").strip()
    if cron in CRON_INDIA:
        return "IN", False
    if cron in CRON_US:
        return "US", False
    sys.exit(f"Unknown schedule {cron!r}. Use --market india|us for manual runs.")


def is_trading_day(market):
    today = datetime.now(ZoneInfo(MARKET_TZ[market])).date().isoformat()
    try:
        import exchange_calendars as xc
        return bool(xc.get_calendar(CALENDAR[market]).is_session(today))
    except Exception as exc:                          # fail open
        print(f"Holiday check skipped ({exc}); assuming market is open.")
        return True


def run_stocks(items, held):
    rows, missing, rsi_only = [], [], []
    for item in items.values():
        info = fetch_info(item.yahoo)
        time.sleep(SLEEP_BETWEEN_CALLS)
        if not info or not (_num(info.get("currentPrice")) or _num(info.get("regularMarketPrice"))):
            missing.append(item.ticker)
            tech = technicals(completed_closes(fetch_closes(item.yahoo), item.market))   # RSI report still wants it
            time.sleep(SLEEP_BETWEEN_CALLS)
            if tech["rsi"] is not None:
                rsi_only.append({"ticker": item.ticker, "name": item.name, **tech})
            continue
        row = valuation_row(item, info)
        closes = fetch_closes(item.yahoo)
        time.sleep(SLEEP_BETWEEN_CALLS)
        row.update(technicals(completed_closes(closes, item.market)))
        rows.append(row)
        print(f"  {item.ticker:<12} ok  RSI {f(row['rsi'])}")
    if not rows:
        return None, missing, [], rsi_only
    df = score_universe(rows)
    missing += [t for t in df.index if pd.isna(df.at[t, "score"])]

    lines = []
    scored = df[df["score"].notna()]
    num = lambda c: pd.to_numeric(scored[c], errors="coerce")
    rsi, prev, prev2, low = num("rsi"), num("rsi_prev"), num("rsi_prev2"), num("rsi_low")
    swing = ~scored["long_term"].astype(bool)            # long-term names have their own section
    cheap = (scored["score"] <= CHEAP_MAX_SCORE) & swing
    clean = ~scored["red_flag"].astype(bool)
    confirmed = cheap & clean & (low < STOCK_RSI_OVERSOLD) & (rsi >= STOCK_RSI_OVERSOLD) & (rsi > prev)
    early = (cheap & clean & ~confirmed & (rsi <= STOCK_RSI_OVERSOLD) & (rsi > prev) & (prev > prev2)
             & ((rsi - low) >= EARLY_MIN_REBOUND))
    waiting = cheap & ~confirmed & ~early & (rsi < STOCK_RSI_OVERSOLD)
    df["tier"] = ""
    for name, mask in (("confirmed", confirmed), ("early", early), ("waiting", waiting)):
        df.loc[mask[mask].index, "tier"] = name

    def short(t, r, lead="•", extra=""):
        tag = " 💼" if t in held else ""
        risk = " ⚠️" if r.risk else ""
        bits = [f"score {f(r.score, 0)}", rsi_bit(r.rsi, r.rsi_prev)]
        trend = trend_tag(r, long=False)
        bits += [b for b in (trend, extra) if b]
        return f"{lead} {label(t, r['name'])}{tag}{risk} · " + " · ".join(bits)

    # --- BUY · swing (cheapest first)
    lines.append("\n<b>🟢 BUY · swing, hold a few months</b>")
    swing_buys = ([short(t, r, "🔥") for t, r in scored[confirmed].sort_values("score").head(TOP_PICKS).iterrows()]
                  + [short(t, r, "🟠") for t, r in scored[early].sort_values("score").head(TOP_PICKS).iterrows()])
    lines += swing_buys or ["None today"]

    # --- BUY · long-term (only markets that have long-term names)
    lt = df[df["long_term"].astype(bool)]
    lt_watch = []
    if len(lt):
        hits = []
        for t, r in lt.iterrows():
            icons = []
            if pd.notna(r.pct_below_high) and r.pct_below_high >= LT_DRAWDOWN_PCT:
                icons.append("↘️")
            if pd.notna(r.pct_above_low) and r.pct_above_low <= NEAR_52W_LOW_PCT:
                icons.append("📉")
            if pd.notna(r.rsi) and r.rsi < STOCK_RSI_OVERSOLD:
                icons.append("🔻")
            if pd.notna(r.score) and r.score <= CHEAP_MAX_SCORE:
                icons.append("✅")
            if icons:
                df.loc[t, "tier"] = f"long-term {len(icons)}/4"
                hits.append((r.score if pd.notna(r.score) else 1e9, t, r, icons))
        hits.sort(key=lambda h: (h[0], -len(h[3])))                       # cheapest first
        lines.append(f"\n<b>⭐ BUY · long-term, {LT_BUY_SIGNALS}+ of 4 beaten-down signals</b>")
        lines += [short(t, r, "⭐", f"{f(r.pct_below_high, 0)}% off high · {len(icons)}/4 {''.join(icons)}")
                  for _, t, r, icons in hits if len(icons) >= LT_BUY_SIGNALS] or ["None today"]
        lt_watch = [t for _, t, r, icons in hits if len(icons) < LT_BUY_SIGNALS]

    # --- EXPENSIVE: every stock in the priciest third (cheapest first)
    pricey = scored[scored["score"].round() >= round(HIGH_VAL_MIN_SCORE)].sort_values("score")   # matches the shown score
    lines.append(f"\n<b>🔴 EXPENSIVE · score {HIGH_VAL_MIN_SCORE:.0f}+ · sell or avoid</b> ({len(pricey)})")
    lines += [short(t, r) for t, r in pricey.iterrows()] or ["None today"]

    # --- watch list, one line each
    wait = list(scored[waiting].sort_values("score").head(TOP_PICKS).index)
    if wait or lt_watch:
        lines.append("\n<b>👀 Watch next</b>")
        if wait:
            lines.append(f"Cheap + oversold, not turning yet: {esc(', '.join(wait))}")
        if lt_watch:
            lines.append(f"Long-term, 1–{LT_BUY_SIGNALS - 1} of 4 signals: {esc(', '.join(lt_watch))}")

    sell = []
    return df, missing, (lines, sell), rsi_only


def run_crypto(items, held):
    rows, missing = [], []
    for item in items.values():
        closes = fetch_closes(item.yahoo)
        time.sleep(SLEEP_BETWEEN_CALLS)
        series = rsi_series(closes) if closes is not None else []
        rsi = series[-1] if series else None
        if rsi is None:
            missing.append(item.ticker)
            continue
        rows.append({"ticker": item.ticker, "name": item.name, "rsi": rsi,
                     "rsi_prev": series[-2] if len(series) > 1 else None, "price": float(closes.iloc[-1])})
        print(f"  {item.ticker:<12} RSI {rsi:.1f}")
    rows.sort(key=lambda c: c["rsi"])
    lines = [f"\n<b>🪙 Crypto · RSI(14, 1D) below {CRYPTO_RSI_BUY}</b>"]
    buys = [c for c in rows if c["rsi"] < CRYPTO_RSI_BUY]
    lines += [f"• {label(c['ticker'], c['name'])}{' 💼' if c['ticker'] in held else ''}"
              f" · RSI {f(c['rsi'])} · ${f(c['price'], 4 if c['price'] < 1 else 2)}" for c in buys]
    if not buys:
        lines.append("None today" + (f" · lowest {label(rows[0]['ticker'], rows[0]['name'])} {f(rows[0]['rsi'])}" if rows else ""))
    sell = [f"• {label(c['ticker'], c['name'])} · RSI {f(c['rsi'])}"
            for c in sorted(rows, key=lambda c: -c["rsi"])
            if c["ticker"] in held and c["rsi"] > CRYPTO_RSI_SELL]
    return rows, missing, lines, sell


def rsi_report(market, now, stock_rows, crypto_rows, held, stocks_open, gaps):
    """Daily RSI(14, 1D) of every stock on the list (plus crypto on the US run), lowest first."""
    def line(r, lo, hi):
        rsi, prev = r["rsi"], r.get("rsi_prev")
        arrow = "" if prev is None or pd.isna(prev) else ("↑" if rsi > prev else "↓")
        mark = "🔻" if rsi < lo else ("🔺" if rsi > hi else "")
        tag = " 💼" if r["ticker"] in held else ""
        return f"• {label(r['ticker'], r['name'])}{tag} · {rsi:.1f}{arrow}{mark}"

    out = [f"📊 <b>RSI(14, 1D) · {MARKET_LABEL[market]}</b>",
           now.strftime("%a %d %b %Y, %H:%M ") + ("IST" if market == "IN" else "ET"),
           "<i>Every stock on your list · last close · lowest first · ↑↓ vs day before</i>"]
    rows = sorted((r for r in stock_rows if r.get("rsi") is not None and not pd.isna(r["rsi"])),
                  key=lambda r: r["rsi"])
    lo, hi = STOCK_RSI_OVERSOLD, STOCK_RSI_OVERBOUGHT
    if stocks_open:
        for title, test in ((f"🔻 Oversold · below {lo}", lambda v: v < lo),
                            (f"⚪ Neutral · {lo}–{hi}", lambda v: lo <= v <= hi),
                            (f"🔺 Overbought · above {hi}", lambda v: v > hi)):
            part = [r for r in rows if test(r["rsi"])]
            out.append(f"\n<b>{title}</b> ({len(part)})")
            out += [line(r, lo, hi) for r in part] or ["None"]
    else:
        out.append("\n<i>US market holiday – stocks skipped</i>")
    if crypto_rows:
        out.append(f"\n<b>🪙 Crypto</b> <i>· buy watch below {CRYPTO_RSI_BUY} · sell watch above {CRYPTO_RSI_SELL}</i>")
        out += [line(c, CRYPTO_RSI_BUY, CRYPTO_RSI_SELL) for c in sorted(crypto_rows, key=lambda c: c["rsi"])]
    if gaps:
        out.append(f"\n❔ No RSI data: {esc(', '.join(sorted(set(gaps))))}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["india", "us"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    market, forced = resolve_market(args)
    if market is None:
        return
    lists, bought_raw = load_watchlist()
    held = resolve_bought(lists, bought_raw)
    stocks_open = forced or is_trading_day(market)
    if market == "IN" and not stocks_open:
        print("NSE holiday – no message.")
        return
    if not stocks_open and datetime.now(ZoneInfo(MARKET_TZ[market])).weekday() >= 5:
        print("Weekend – no message.")             # a late Friday run that slipped past midnight
        return

    now = datetime.now(ZoneInfo(MARKET_TZ[market]))
    stamp = now.strftime("%a %d %b %Y, %H:%M ") + ("IST" if market == "IN" else "ET")
    msg = [f"📉 <b>Cheap Valuations · Buy / Sell · {MARKET_LABEL[market]}</b>", stamp,
           f"<i>Score 0 = cheapest, 100 = priciest vs your {'India' if market == 'IN' else 'US'} list · RSI(14, 1D)</i>"]
    missing, df, crypto_rows, stock_rsi, rsi_gaps = [], None, [], [], []

    if stocks_open:
        print(f"Scoring {len(lists[market])} {market} stocks...")
        df, miss, result, rsi_only = run_stocks(lists[market], held[market])
        missing += miss
        if df is not None:
            stock_rsi = [{"ticker": t, "name": r["name"], "rsi": r.rsi, "rsi_prev": r.rsi_prev}
                         for t, r in df.iterrows()]
        stock_rsi += rsi_only
        have = {r["ticker"] for r in stock_rsi if r.get("rsi") is not None and not pd.isna(r["rsi"])}
        rsi_gaps += [t for t in lists[market] if t not in have]
        if result:
            msg += result[0]

    if market == "US":                       # crypto: RSI only, in report 1
        print(f"Checking {len(lists['CRYPTO'])} cryptos...")
        crypto_rows, miss, _, _ = run_crypto(lists["CRYPTO"], held["CRYPTO"])
        rsi_gaps += miss

    if df is not None:
        msg.append(f"\n<i>🔥 RSI dipped below {STOCK_RSI_OVERSOLD} in the last {REVERSAL_LOOKBACK} days, now back above and rising"
                   f" · 🟠 still below {STOCK_RSI_OVERSOLD} but up 2 days, {EARLY_MIN_REBOUND}+ off the low"
                   f" · 📈/📉 price above/below its 200-day average (📉 → smaller size)"
                   + (f" · ⭐ ↘️ {LT_DRAWDOWN_PCT:.0f}%+ off 52W high, 📉 within {NEAR_52W_LOW_PCT:.0f}% of 52W low,"
                      f" 🔻 RSI below {STOCK_RSI_OVERSOLD}, ✅ cheap" if df["long_term"].astype(bool).any() else "")
                   + f" · 🔴 with 🔺 = expensive and RSI above {STOCK_RSI_OVERBOUGHT} → strongest sell</i>")
    if any("⚠️" in line for line in msg):
        msg.append("<i>⚠️ High risk = loss-making, beta 2+, small cap, debt over 2x equity "
                   "or listed under 1 year → keep the position small</i>")
    if missing:
        msg.append(f"\n❔ No/partial data: {esc(', '.join(sorted(set(missing))))}")

    write_step_summary(market, df, crypto_rows)
    held_all = held[market] | (held["CRYPTO"] if market == "US" else set())
    report = rsi_report(market, now, stock_rsi, crypto_rows, held_all, stocks_open, rsi_gaps)
    silent = quiet_now()
    rsi_error = None
    try:                                     # report 1: RSI of every stock; never blocks report 2
        send_telegram(report, dry_run=args.dry_run, silent=silent)
    except SystemExit as exc:
        rsi_error = exc
    if stocks_open:                          # report 2: buy / sell summary (stocks only)
        send_telegram("\n".join(msg), dry_run=args.dry_run, silent=silent)
    if rsi_error:
        raise rsi_error
    flag = os.getenv("SENT_FLAG")
    if flag and not args.dry_run:            # tells the workflow today's report went out
        with open(flag, "w") as fh:
            fh.write(stamp + "\n")


if __name__ == "__main__":
    main()
