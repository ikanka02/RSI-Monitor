"""RSI(14, close) on daily bars, using Wilder RMA seeded with an SMA.

Input prices must be chronological, split-adjusted closes (not dividend-adjusted).
"""
import math


def wilder_values(closes, period=14):
    """Return RSI values starting at close index `period` (period+1 prices)."""
    if not isinstance(period, int) or period < 1:
        raise ValueError("RSI period must be a positive integer")
    prices = [float(p) for p in closes]
    if any(not math.isfinite(p) for p in prices):
        raise ValueError("RSI closes must be finite")
    if len(prices) <= period:
        return []
    changes = [b - a for a, b in zip(prices, prices[1:])]
    gains = [max(d, 0.0) for d in changes]
    losses = [max(-d, 0.0) for d in changes]
    gain = sum(gains[:period]) / period
    loss = sum(losses[:period]) / period

    def value():
        # TradingView's built-in RSI gives precedence to zero loss.
        return 100.0 if loss == 0 else 100.0 - 100.0 / (1.0 + gain / loss)

    out = [value()]
    for up, down in zip(gains[period:], losses[period:]):
        gain = (gain * (period - 1) + up) / period
        loss = (loss * (period - 1) + down) / period
        out.append(value())
    return out
