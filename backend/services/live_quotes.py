# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — the live last-trade quote, with the exchange's time of
the trade, from Yahoo Finance.

Two callers: the paper broker's prices (trading_service, which adds its
cache, its fallbacks for valuation and its age limit for execution) and the
strategy runtime, which records the quote seen next to each order a shadow
session intends (shadow_runs). It lives apart from trading_service so the
runtime can read a quote without being able to reach trading code
(tests/test_research_boundary.py).

The runtime also reads ``session_quote``: the quote's previous close, with
the times that say which session it is the close before. shadow_runs uses
it as a session's close when the history API has none yet (R7-3c-3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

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


class LiveQuote(NamedTuple):
    """A trade: its price, the exchange's time of it in epoch seconds, and
    what the price is counted in, spelled as Yahoo does: "USD", "JPY", and
    "GBp" for pence. ``currency`` is None when the response names none."""
    price: float
    market_time: float
    currency: str | None


def live_quote(asset: str) -> LiveQuote | None:
    """Latest regular-session trade, or None when the provider gives no price
    with a trade time."""
    try:
        ticker = yf.Ticker(asset)
        bars = ticker.history(period="1d", interval="1m")
        meta = getattr(ticker, "history_metadata", None) or {}
    except Exception:
        return None
    currency = meta.get("currency")
    if not isinstance(currency, str) or not currency:
        currency = None
    price = valid_price(meta.get("regularMarketPrice"))
    market_time = meta.get("regularMarketTime")
    if price is not None and isinstance(market_time, (int, float)) and market_time > 0:
        return LiveQuote(price, float(market_time), currency)
    # No metadata: the last one-minute bar carries both price and time.
    try:
        closes = bars["Close"].dropna()
    except Exception:
        return None
    if len(closes):
        price = valid_price(closes.iloc[-1])
        stamp = closes.index[-1]
        if price is not None and hasattr(stamp, "timestamp"):
            return LiveQuote(price, float(stamp.timestamp()), currency)
    return None


@dataclass(frozen=True)
class SessionQuote:
    """What one chart response says about a symbol's sessions. Times are
    epoch seconds.

    * ``previous_close``: the close of the session before the one the quote
      is in;
    * ``market_time``: the time of the last regular-session trade;
    * ``period_start``, ``period_end``: the regular session of the current
      trading period, in the exchange's time zone ``timezone``.

    Measured on 2026-12-18 (yfinance 1.5.1): before a session opens, the
    current period is already that session, while the previous close is
    still the one before the last session's, and a pre-open trade can carry
    a time before the period starts (AZN.L at 07:23 London). Once the session
    has opened and traded, the previous close equals the history API's close
    of the last session, to float32."""
    previous_close: float
    market_time: float
    period_start: float
    period_end: float
    timezone: str


def session_quote(asset: str) -> SessionQuote | None:
    """``asset``'s SessionQuote, every field from one chart response (two
    reads could straddle the moment the quote moves on), or None when the
    provider gives no such response or a field is missing."""
    try:
        ticker = yf.Ticker(asset)
        ticker.history(period="1d", interval="1m")
        meta = getattr(ticker, "history_metadata", None) or {}
    except Exception:
        return None
    regular = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    previous_close = valid_price(meta.get("previousClose"))
    times = [meta.get("regularMarketTime"), regular.get("start"), regular.get("end")]
    timezone = meta.get("exchangeTimezoneName")
    if (previous_close is None or not isinstance(timezone, str) or not timezone
            or not all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) and t > 0
                       for t in times)):
        return None
    market_time, start, end = (float(t) for t in times)
    return SessionQuote(previous_close, market_time, start, end, timezone)
