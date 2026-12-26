# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — market prices and the internal paper broker's fill rules.

Execution is paper-only by construction: this codebase contains no external
broker client, so there is no configuration that can route an order to a
real-money venue. Orders fill against live Yahoo Finance prices, and the cash
ledger is owned by ``paper_broker``.

An executable price is a real trade no older than MAX_QUOTE_AGE_SECONDS by
the exchange's own trade timestamp. A closed market's last close is still a
valid valuation mark, but never an execution price.
"""
import threading
import time
from typing import NamedTuple

import yfinance as yf

from ..config import MAX_QUOTE_AGE_SECONDS
from .live_quotes import live_quote as _live_quote, valid_price as _valid_price

# asset -> (price, fetched_at, market_time, currency): market_time is the
# exchange timestamp (epoch seconds) of the trade, currency what the price is
# counted in; each is None when the source gives none.
_price_cache: dict[str, tuple[float, float, float | None, str | None]] = {}
PRICE_CACHE_TTL = 20
# asset -> when a fetch last found no price. Kept apart from _price_cache so a
# failure never replaces the last good observation that marks fall back to.
_quote_failures: dict[str, float] = {}
QUOTE_FAILURE_TTL = 20
_QUOTE_FAILURES_PRUNE_AT = 1024
# One fetch per asset at a time: requests that find the cache expired wait
# for the fetch already in flight instead of each starting their own. A
# fixed set of locks, so arbitrary tickers cannot grow it.
_fetch_locks = tuple(threading.Lock() for _ in range(64))


class Quote(NamedTuple):
    """An executable price and what it is counted in, spelled as Yahoo does:
    "USD", "JPY", "GBp" for pence, None when the quote names nothing. Both
    come from one answer of the source: a price read at one moment and its
    unit at another could be pounds taken for pence."""
    price: float
    currency: str | None


class Mark(NamedTuple):
    """A price to value a holding with, never to execute at. ``price`` is
    None when none was ever observed."""
    price: float | None
    stale: bool
    currency: str | None


class MarketDataUnavailable(Exception):
    """No trustworthy price could be obtained. Callers must reject, never guess."""


def _human_age(seconds: float) -> str:
    if seconds < 3600:
        return f"{seconds / 60:.0f} minutes"
    if seconds < 172_800:
        return f"{seconds / 3600:.1f} hours"
    return f"{seconds / 86_400:.1f} days"


class StaleMarketData(MarketDataUnavailable):
    """A real price exists but its last trade is too old, or of unknown time,
    to execute against (typically: the market is closed). ``price``, counted
    in ``currency``, is still a valid valuation mark."""

    def __init__(self, asset: str, price: float, market_time: float | None, max_age: float,
                 currency: str | None = None):
        self.asset = asset
        self.price = price
        self.currency = currency
        self.market_time = market_time
        self.age_seconds = None if market_time is None else max(0.0, time.time() - market_time)
        detail = ("the time of its last trade is unknown" if self.age_seconds is None
                  else f"its last trade was {_human_age(self.age_seconds)} ago")
        super().__init__(f"{asset} is not trading now: {detail}; orders execute only against "
                         f"a quote less than {_human_age(max_age)} old")


def _fast_info_price(asset: str) -> float | None:
    try:
        fast = yf.Ticker(asset).fast_info
    except Exception:
        return None
    # fast_info is an object, not a dict; individual attributes can raise.
    for attr in ("last_price", "regularMarketPrice"):
        try:
            price = _valid_price(getattr(fast, attr, None))
        except Exception:
            price = None
        if price is not None:
            return price
    return None


def _last_close(asset: str) -> float | None:
    try:
        hist = yf.Ticker(asset).history(period="5d")
    except Exception:
        return None
    if not len(hist):
        return None
    return _valid_price(hist["Close"].iloc[-1])


def _quote(asset: str) -> tuple[float, float | None, str | None]:
    """(price, market_time, currency), fetched at most every PRICE_CACHE_TTL
    seconds.

    Raises MarketDataUnavailable when no finite positive price exists. That
    outcome is also remembered for QUOTE_FAILURE_TTL seconds: a ticker with
    no data costs three provider calls of several seconds each, which every
    read of a position in it would otherwise repeat.
    """
    cached = _fresh_quote(asset, time.time())
    if cached is not None:
        return cached
    with _fetch_locks[hash(asset) % len(_fetch_locks)]:
        # Another request may have fetched while this one waited.
        now = time.time()
        cached = _fresh_quote(asset, now)
        if cached is not None:
            return cached
        live = _live_quote(asset)
        if live is not None:
            price, market_time, currency = live
        else:
            # A price without a trade time: good for valuation, never executable.
            price, market_time, currency = _fast_info_price(asset) or _last_close(asset), None, None
            if price is None:
                _remember_failure(asset, now)
                raise MarketDataUnavailable(f"no market price available for {asset}")
        _price_cache[asset] = (price, now, market_time, currency)
        _quote_failures.pop(asset, None)
        return price, market_time, currency


def _remember_failure(asset: str, now: float) -> None:
    # Orders accept any well-formed ticker, so failures for made-up symbols
    # would otherwise accumulate for the life of the process.
    if len(_quote_failures) >= _QUOTE_FAILURES_PRUNE_AT:
        for key, failed_at in list(_quote_failures.items()):
            if now - failed_at >= QUOTE_FAILURE_TTL:
                _quote_failures.pop(key, None)
    _quote_failures[asset] = now


def _fresh_quote(asset: str, now: float) -> tuple[float, float | None, str | None] | None:
    """The cached (price, market_time, currency) while it is fresh, else None.
    Raises MarketDataUnavailable while a recent fetch's failure stands."""
    cached = _price_cache.get(asset)
    if cached and now - cached[1] < PRICE_CACHE_TTL:
        return cached[0], cached[2], cached[3]
    failed_at = _quote_failures.get(asset)
    if failed_at is not None and now - failed_at < QUOTE_FAILURE_TTL:
        raise MarketDataUnavailable(f"no market price available for {asset}")
    return None


def get_quote(asset: str) -> Quote:
    """Latest executable price: a real trade at most MAX_QUOTE_AGE_SECONDS old.

    Raises StaleMarketData when the last trade is older than that or its time
    is unknown, and MarketDataUnavailable when no finite positive price exists.
    """
    price, market_time, currency = _quote(asset)
    if market_time is None or time.time() - market_time > MAX_QUOTE_AGE_SECONDS:
        raise StaleMarketData(asset, price, market_time, MAX_QUOTE_AGE_SECONDS, currency)
    return Quote(price, currency)


def get_last_price(asset: str) -> float:
    """get_quote's price alone."""
    return get_quote(asset).price


def get_mark(asset: str) -> Mark:
    """Best available price for valuation only — never for execution.

    A closed market's last trade is a stale but valid mark; after a failed
    fetch it falls back to the last cached observation of any age, and to no
    price at all when nothing was ever observed.
    """
    try:
        quote = get_quote(asset)
        return Mark(quote.price, False, quote.currency)
    except StaleMarketData as exc:
        return Mark(exc.price, True, exc.currency)
    except MarketDataUnavailable:
        cached = _price_cache.get(asset)
        return Mark(cached[0], True, cached[3]) if cached else Mark(None, True, None)


def simulate_fill(asset: str, side: str, qty: float, order_type: str,
                   limit_price: float | None, stop_price: float | None = None,
                   last_price: float | None = None) -> dict:
    """Paper-broker fill rule against the latest real market price."""
    if last_price is None:
        last_price = get_last_price(asset)
    if order_type == "market":
        return {"status": "FILLED", "filled_price": last_price}
    if order_type in ("stop", "stop_limit"):
        triggered = (side == "buy" and last_price >= (stop_price or float("inf"))) or \
                    (side == "sell" and last_price <= (stop_price or 0))
        if not triggered:
            return {"status": "ACCEPTED", "filled_price": None}
        if order_type == "stop":
            return {"status": "FILLED", "filled_price": last_price}
    if limit_price is None:
        return {"status": "FILLED", "filled_price": last_price}
    marketable = (side == "buy" and last_price <= limit_price) or \
                 (side == "sell" and last_price >= limit_price)
    if marketable:
        # Price improvement: a buy never pays above its limit, a sell never
        # receives below it, and both get the better market price when available.
        fill_px = min(last_price, limit_price) if side == "buy" else max(last_price, limit_price)
        return {"status": "FILLED", "filled_price": round(fill_px, 6 if fill_px < 1 else 2)}
    return {"status": "ACCEPTED", "filled_price": None}


def check_pending_limit_fill(asset: str, side: str, limit_price: float,
                             last_price: float | None = None) -> float | None:
    """Fill price for a resting limit order if it is now marketable, else None."""
    if last_price is None:
        last_price = get_last_price(asset)
    if side == "buy" and last_price <= limit_price:
        return round(min(last_price, limit_price), 6 if last_price < 1 else 2)
    if side == "sell" and last_price >= limit_price:
        return round(max(last_price, limit_price), 6 if last_price < 1 else 2)
    return None
