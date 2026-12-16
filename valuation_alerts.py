#!/usr/bin/env python3
"""Compact daily RSI alerts -> Telegram.

All listed stocks: RSI below 30 or above 70, with optional quality grade.
Crypto: regular watchlist below 25; BOUGHT above 75.
Uses the latest daily candle, including today's forming candle.
One compact message per market run; no valuation message or neutral entries.

python valuation_alerts.py --market us --dry-run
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
from rsi_common import wilder_values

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
CRYPTO_RSI_BUY = 25
CRYPTO_RSI_SELL = 75
STOCK_RSI_OVERSOLD = 30
STOCK_RSI_OVERBOUGHT = 70
TOP_PICKS = 10                # max lines per reversal tier
REVERSAL_LOOKBACK = 10        # sessions to look back for the RSI low
EARLY_MIN_REBOUND = 3         # early reversal: RSI at least this far above its low
DMA_DAYS = 200
SLEEP_BETWEEN_CALLS = 0.4     # seconds, keeps Yahoo happy

# High-risk tag: any one of these is enough
HIGH_RISK_BETA = 2.0                        # moves 2x the market or more
SMALL_CAP = {"US": 2e9, "IN": 5e10}         # US $2B, India Rs 5,000 Cr
HIGH_RISK_DEBT_EQUITY = 200                 # Yahoo reports % (200 = 2x); banks/NBFCs skipped
NEW_LISTING_DAYS = 365

# Must match the cron lines in .github/workflows/valuation-alerts.yml
# GitHub often starts scheduled runs hours late, so each market has several
# slots; the workflow lets only the first run of the day send (cache flag).
# Start after the open. Do not let a pre-open run consume the day's send flag.
CRON_INDIA = ("50 3 * * 1-5",    # 09:20 IST
              "50 6 * * 1-5")    # 12:20 IST
CRON_US = ("45 13 * * 1-5",      # 09:45 summer; pre-open in winter (skipped)
           "45 14 * * 1-5",      # 09:45 winter; backup in summer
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
    oversold_watch: bool = True
    overbought_watch: bool = False
    grade: str | None = None

    @property
    def is_long_term(self):
        for c in self.categories:
            low = c.lower()
            if LT_MARKER in low or low.startswith(LONG_TERM_CATEGORIES):
                return True
        return False


SECTION_PATTERNS = [
    ("BOUGHT", re.compile(r"^overbought\b", re.I)),
    ("BOUGHT", re.compile(r"^bought\b", re.I)),
    ("CRYPTO", re.compile(r"^crypto\b", re.I)),
    ("IN", re.compile(r"^india(n)?\b.*watchlist", re.I)),
    ("US", re.compile(r"^us\b.*watchlist", re.I)),
]
SEP_RE = re.compile(r"\s+[-–—]\s+")
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9&.\-=]{0,19}$")
RULE_RE = re.compile(r"^[-=_\s]+$")
GRADE_RE = re.compile(r"\s+\[(A\+|A|B|C)\]$")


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
    high_market = None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or RULE_RE.match(line):
                continue
            header = next((s for s, rx in SECTION_PATTERNS if rx.match(line)), None)
            if header:
                # Market subheadings inside OVERBOUGHT/BOUGHT remain in that list.
                if section == "BOUGHT" and header != "BOUGHT":
                    high_market = header
                    category = None
                    continue
                section, category = header, None
                if header == "BOUGHT":
                    high_market = ("CRYPTO" if re.search(r"crypto", line, re.I) else
                                   "IN" if re.search(r"india", line, re.I) else
                                   "US" if re.search(r"stocks?|\bus\b", line, re.I) else None)
                continue
            if section is None:
                continue
            if line.endswith(":"):
                if section == "BOUGHT":
                    if re.match(r"^stocks?\b", line, re.I):
                        high_market = "US"
                    elif re.match(r"^india", line, re.I):
                        high_market = "IN"
                category = line.rstrip(":").strip()
                continue
            grade_match = GRADE_RE.search(line) if section != "CRYPTO" else None
            grade = grade_match.group(1) if grade_match else None
            if grade_match:
                line = line[:grade_match.start()].rstrip()
            parsed = parse_item(line)
            if not parsed:
                print(f"  ! Could not read line, skipped: {line!r}")
                continue
            ticker, name = parsed
            if section == "BOUGHT":
                bought_raw.append((ticker, name, high_market, grade))
                continue
            book = lists[section]
            if ticker in book:
                if category and category not in book[ticker].categories:
                    book[ticker].categories.append(category)
                if book[ticker].grade is None:
                    book[ticker].grade = grade
            else:
                book[ticker] = Item(ticker, name, section,
                                    yahoo_symbol(ticker, section),
                                    [category] if category else [], grade=grade)
    # Resolve mixed end-of-file OVERBOUGHT lists using the regular watchlist.
    # Explicit subheadings and Yahoo suffixes also allow new symbols.
    selected = []
    for ticker, name, hint, grade in bought_raw:
        canonical = ticker[:-4] if ticker.endswith("-USD") else ticker
        market = hint or next((m for m in lists if ticker in lists[m] or canonical in lists[m]), None)
        market = market or ("CRYPTO" if ticker.endswith("-USD") else
                            "IN" if ticker.endswith((".NS", ".BO")) else "US")
        key = canonical if market == "CRYPTO" else ticker
        if key not in lists[market]:
            lists[market][key] = Item(key, name, market, yahoo_symbol(key, market),
                                      oversold_watch=False)
        if market != "CRYPTO" and lists[market][key].grade is None:
            lists[market][key].grade = grade
        lists[market][key].overbought_watch = True
        selected.append((key, name))
    return lists, selected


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


def fetch_closes(symbol, period="2y", retries=3):
    for attempt in range(retries):
        try:
            hist = yf.Ticker(symbol).history(period=period, interval="1d",
                                             auto_adjust=False, prepost=False)
            closes = hist["Close"].dropna().sort_index() if hist is not None and not hist.empty else None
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


def rsi_series(closes, period=RSI_PERIOD):
    """Daily RSI values, same as TradingView ta.rsi (RMA seeded with SMA)."""
    return wilder_values(closes, period)


def wilder_rsi(closes, period=RSI_PERIOD):
    s = rsi_series(closes, period)
    return s[-1] if s else None


def technicals(closes):
    out = {"rsi": None, "rsi_prev": None, "rsi_prev2": None, "rsi_low": None,
           "rebound": None, "above_dma200": None, "bar_date": None, "bar_close": None}
    if closes is None or len(closes) < RSI_PERIOD + 3:
        return out
    s = rsi_series(closes)
    low = min(s[-(REVERSAL_LOOKBACK + 1):])
    out.update(rsi=s[-1], rsi_prev=s[-2], rsi_prev2=s[-3], rsi_low=low, rebound=s[-1] - low)
    out.update(bar_date=closes.index[-1].date().isoformat(), bar_close=float(closes.iloc[-1]))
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
            tech = technicals(fetch_closes(item.yahoo))   # RSI report still wants it
            time.sleep(SLEEP_BETWEEN_CALLS)
            if tech["rsi"] is not None:
                rsi_only.append({"ticker": item.ticker, "name": item.name, **tech})
            continue
        row = valuation_row(item, info)
        closes = fetch_closes(item.yahoo)
        time.sleep(SLEEP_BETWEEN_CALLS)
        row.update(technicals(closes))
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
                     "rsi_prev": series[-2] if len(series) > 1 else None, "price": float(closes.iloc[-1]),
                     "bar_date": closes.index[-1].date().isoformat(), "bar_close": float(closes.iloc[-1])})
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


def collect_rsi(items):
    """Fetch only daily closes; valuation/fundamental data is not needed."""
    rows, missing = [], []
    for item in items.values():
        try:
            closes = fetch_closes(item.yahoo)
            series = rsi_series(closes) if closes is not None else []
            if not series or not np.isfinite(series[-1]):
                missing.append(item.ticker)
                continue
            rows.append({"ticker": item.ticker, "name": item.name, "rsi": series[-1],
                         "oversold_watch": item.oversold_watch,
                         "overbought_watch": item.overbought_watch,
                         "grade": item.grade})
            print(f"  {item.ticker:<12} RSI {series[-1]:.2f} · {closes.index[-1]}")
        except Exception as exc:
            missing.append(item.ticker)
            print(f"  ! {item.ticker}: {type(exc).__name__}: {exc}")
        finally:
            time.sleep(SLEEP_BETWEEN_CALLS)
    return rows, missing


def rsi_report(market, now, stock_rows, crypto_rows, held=None, stocks_open=True, gaps=None):
    """Only matching names, RSI and stock grades; return None when no matches."""
    stocks = stock_rows if stocks_open else []
    groups = (
        ("🟥 Oversold stocks · RSI < 30", stocks, None, lambda r: r < STOCK_RSI_OVERSOLD, False),
        ("🟥 Oversold crypto · RSI < 25", crypto_rows, "oversold_watch", lambda r: r < CRYPTO_RSI_BUY, False),
        ("🟩 Overbought stocks · RSI > 70", stocks, None, lambda r: r > STOCK_RSI_OVERBOUGHT, True),
        ("🟩 Overbought crypto · RSI > 75", crypto_rows, "overbought_watch", lambda r: r > CRYPTO_RSI_SELL, True),
    )
    sections = []
    for title, rows, membership, matches, reverse in groups:
        matching = [r for r in rows if (membership is None or r.get(membership, membership == "oversold_watch"))
                    and _num(r.get("rsi")) is not None and matches(float(r["rsi"]))]
        matching.sort(key=lambda r: float(r["rsi"]), reverse=reverse)
        if matching:
            lines = [f"<b>{esc(title)}</b>"]
            for r in matching:
                grade = r.get("grade") if membership is None else None
                suffix = f" · <b>[{grade}]</b>" if grade in ("A+", "A", "B", "C") else ""
                lines.append(f"• {label(r['ticker'], r['name'])} · {r['rsi']:.2f}{suffix}")
            sections.append("\n".join(lines))
    if not sections:
        return None
    market_name = "India" if market == "IN" else "US + Crypto"
    zone = "IST" if market == "IN" else "ET"
    header = f"<b>RSI(14, 1D) · {market_name}</b>\n{now:%d %b, %H:%M} {zone}"
    return header + "\n\n" + "\n\n".join(sections)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["india", "us"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    market, forced = resolve_market(args)
    if market is None:
        return
    now = datetime.now(ZoneInfo(MARKET_TZ[market]))
    earliest = (9, 45) if market == "US" else (9, 20)
    if not forced and (now.hour, now.minute) < earliest:
        print("Before today's reporting window; leaving the send flag unset.")
        return
    stocks_open = forced or is_trading_day(market)
    if (market == "IN" and not stocks_open) or (not stocks_open and now.weekday() >= 5):
        print("Non-trading day; no message.")
        return

    lists, _ = load_watchlist()
    stock_rows, stock_missing = collect_rsi(lists[market]) if stocks_open else ([], [])
    crypto_rows, crypto_missing = collect_rsi(lists["CRYPTO"]) if market == "US" else ([], [])
    missing = stock_missing + crypto_missing
    if missing:
        print("No RSI data: " + ", ".join(sorted(set(missing))), file=sys.stderr)
    report = rsi_report(market, now, stock_rows, crypto_rows, stocks_open=stocks_open)
    if report:
        send_telegram(report, dry_run=args.dry_run, silent=quiet_now())
    elif missing:
        # Let a backup attempt retry instead of recording a false 'no matches'.
        sys.exit("No matching data and some symbols failed; leaving the send flag unset.")
    else:
        print("No RSI thresholds crossed; no Telegram message.")
    flag = os.getenv("SENT_FLAG")
    if flag and not args.dry_run:
        with open(flag, "w", encoding="utf-8") as fh:
            fh.write(now.isoformat() + "\n")


if __name__ == "__main__":
    main()
