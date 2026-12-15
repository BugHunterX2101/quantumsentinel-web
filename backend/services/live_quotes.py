# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — the live last-trade quote, with the exchange's time of
the trade, from Yahoo Finance.

Two callers: the paper broker's prices (trading_service, which adds its
cache, its fallbacks for valuation and its age limit for execution) and the
strategy runtime, which records the quote seen next to each order a shadow
session intends (shadow_runs). It lives apart from trading_service so the
runtime can read a quote without being able to reach trading code
(tests/test_research_boundary.py).
"""
from __future__ import annotations

import math

import numpy as np
import yfinance as yf


def valid_price(value) -> float | None:
    """``value`` as a finite positive price, or None."""
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(price) and price > 0):
        return None
    # Yahoo delivers many prices as float32 widened to float64, e.g. 341.07
    # arrives as 341.0700073242. When a value is exactly float32-representable,
    # its shortest float32 repr is the decimal the provider meant; genuine
    # float64 prices are left untouched.
    as_f32 = np.float32(price)
    if float(as_f32) == price:
        price = float(np.format_float_positional(as_f32, unique=True))
    return price


def live_quote(asset: str) -> tuple[float, float] | None:
    """Latest regular-session trade: (price, exchange trade time in epoch s),
    or None when the provider gives no price with a trade time."""
    try:
        ticker = yf.Ticker(asset)
        bars = ticker.history(period="1d", interval="1m")
        meta = getattr(ticker, "history_metadata", None) or {}
    except Exception:
        return None
    price = valid_price(meta.get("regularMarketPrice"))
    market_time = meta.get("regularMarketTime")
    if price is not None and isinstance(market_time, (int, float)) and market_time > 0:
        return price, float(market_time)
    # No metadata: the last one-minute bar carries both price and time.
    try:
        closes = bars["Close"].dropna()
    except Exception:
        return None
    if len(closes):
        price = valid_price(closes.iloc[-1])
        stamp = closes.index[-1]
        if price is not None and hasattr(stamp, "timestamp"):
            return price, float(stamp.timestamp())
    return None
