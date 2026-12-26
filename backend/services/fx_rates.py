# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — exchange rates for the paper account (R7-B2-2).

The paper account holds cash per currency and converts only what a buy is
missing (design review, section 3.6.1). This module is what it converts
with: the currencies it can hold, the units Yahoo prices listings in, and a
*sheet*, every supported currency's rate at one moment, each rate checked
before it can be used. fx_sheets.py saves the sheets money moves at.

The rules, each measured on live Yahoo data on 2026-12-20, 2026-12-21 and
2026-12-25:

* A rate is Yahoo's ``CCY=X``: units of the currency one US dollar buys, as
  quoted. The yuan's is ``CNH=X``: ``CNY=X`` was a median 16.5 bp off the
  ECB's rate. ``CCYUSD=X`` is rounded too coarsely to use (KRW 598 bp off).
* A currency is supported only when the ECB's reference rates confirm
  Yahoo's. Over the 60 days to 2026-12-24 the 25 besides the dollar agree
  with them to a median of 7.1 bp or better, each compared with Yahoo's
  five-minute rate at the fixing (14:15 Frankfurt). Yahoo seldom updates
  the rupee and the ringgit at that hour, so those two are compared with
  the nearest rate within an hour of it: 42 days at 1.6 bp and 35 days at
  6.2 bp. The ones left out, with the reason each is, are in EXCLUDED.
* A rate more than 2% off the median of the 30 five-minute bars before it
  is refused. In 60 days no supported currency had one. With fewer than 10
  bars before it there is nothing to check it against, and it is refused
  too: the check fails closed. So after a weekend gap of more than 2% (the
  only one in two years was the Mexican peso's in February 2025, 2.83%)
  the new week's rate is refused until 15 of its five-minute bars have
  entered the median: 75 minutes, or longer for a currency Yahoo updates
  less often.
* A rate older than 30 hours of currency trading is refused. Yahoo's
  currency week is closed from Friday 21:00 to Monday 00:00 UTC, and those
  hours do not count. The longest normal silence inside the week is 27
  hours, around 25 December and 1 January; the Swedish krona's rate once
  stopped for 70, in February 2026. A rate timed more than MAX_CLOCK_SKEW
  seconds after the sheet is refused as well: its age cannot be known.
* Each currency stands alone. One without a usable rate is on the sheet
  with the reason, the others stay usable, and only an amount in that one
  is refused (RateUnavailable).

A sheet costs one request per pair (25), eight at a time, and yfinance
sends several more for a pair it finds nothing for. That is at most once
every SHEET_TTL seconds in each server process: every process keeps a sheet
of its own. Take a sheet before opening a database transaction, never
while holding a row lock: it can wait up to FETCH_DEADLINE seconds.
"""
from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from dataclasses import dataclass
from decimal import Decimal
from statistics import median
from types import MappingProxyType
from typing import Callable, Mapping

import yfinance as yf

from .live_quotes import valid_price

DOLLAR = "USD"
# Every currency the paper account can hold.
CURRENCIES = (
    "USD", "EUR", "GBP", "JPY", "HKD", "INR", "AUD", "CAD", "CHF", "CNY", "SEK", "NOK", "DKK",
    "PLN", "SGD", "KRW", "NZD", "ZAR", "MXN", "ILS", "THB", "TRY", "HUF", "CZK", "PHP", "MYR",
)
# Currencies measured and left out, with what was found. A listing priced in
# one of them is refused.
EXCLUDED: Mapping[str, str] = MappingProxyType({
    "BRL": "47 of its five-minute rates in 60 days were more than 2% off the median before them, "
           "one by 12.6%",
    "IDR": "Yahoo's rate is a median 35.8 bp off the ECB's (38 days in 60), five times as far as "
           "any supported currency's",
    "TWD": "the ECB publishes no rate to confirm Yahoo's",
    "RON": "Yahoo's rate stops for days: 142 hours without a new one in December 2026",
    "ISK": "Yahoo had 42 five-minute rates in 60 days, 17 of them more than 2% off the median "
           "before them",
})
# currency -> the Yahoo symbol of its rate against the dollar
PAIRS: Mapping[str, str] = MappingProxyType(
    {c: ("CNH=X" if c == "CNY" else f"{c}=X") for c in CURRENCIES if c != DOLLAR})

GUARD_BARS = 30
GUARD_MIN_BARS = 10
GUARD_LIMIT = 0.02
BAR_SECONDS = 300
MAX_OPEN_HOURS = 30
# How far Yahoo's clock may run ahead of this server's.
MAX_CLOCK_SKEW = 300
LIVE_SECONDS = 3600
SHEET_TTL = 60
FETCH_WORKERS = 8
FETCH_DEADLINE = 15.0
# The currency weekend: Friday 21:00 to Monday 00:00 UTC. Epoch second 0 is
# a Thursday, so the first weekend starts on Friday 2 January 1970 at 21:00.
WEEKEND_START = 86_400 + 21 * 3600
WEEKEND_SECONDS = 51 * 3600
WEEK_SECONDS = 7 * 86_400


@dataclass(frozen=True)
class Unit:
    """What a price is counted in: ``per_major`` of it make one ``currency``
    (100 pence make a pound)."""
    currency: str
    per_major: int = 1

    def to_major(self, amount: Decimal) -> Decimal:
        return amount / self.per_major


# How Yahoo spells what a quote is counted in -> the unit. Pence, South
# African cents, agorot and US cents are units of a currency, not currencies.
UNITS: Mapping[str, Unit] = MappingProxyType({
    **{c: Unit(c) for c in CURRENCIES},
    "GBp": Unit("GBP", 100), "ZAc": Unit("ZAR", 100), "ILA": Unit("ILS", 100), "USX": Unit("USD", 100),
})


class UnsupportedCurrency(ValueError):
    """A price is counted in something the paper account cannot hold."""

    def __init__(self, spelled):
        self.spelled = spelled
        if spelled is None:
            message = "the quote names no currency, and a price is never assumed to be in dollars"
        else:
            message = f"{spelled} is not a currency the paper account holds"
            if isinstance(spelled, str) and spelled in EXCLUDED:
                message += f": {EXCLUDED[spelled]}"
        super().__init__(message)


class RateUnavailable(Exception):
    """This sheet has no usable rate for ``currency``. Callers refuse the
    amount; they never guess a rate."""

    def __init__(self, currency: str, reason: str):
        self.currency = currency
        self.reason = reason
        super().__init__(f"no usable exchange rate for {currency}: {reason}")


def unit(spelled: str | None) -> Unit:
    """The unit a quote's ``currency`` field names, such as "JPY" or "GBp"
    for pence. Raises UnsupportedCurrency for anything else, None included."""
    found = UNITS.get(spelled) if isinstance(spelled, str) else None
    if found is None:
        raise UnsupportedCurrency(spelled)
    return found


def currency(code: str) -> str:
    """``code`` itself, if the paper account can hold it. Raises
    UnsupportedCurrency for anything else, units such as "ILA" included."""
    if code not in CURRENCIES:
        raise UnsupportedCurrency(code)
    return code


def booked_unit(spelled: str | None) -> Unit:
    """The unit an order's or a position's prices are counted in. None is one
    from before units were recorded: booked in dollars at face value,
    whatever its price was counted in."""
    return Unit(DOLLAR) if spelled is None else unit(spelled)


def open_seconds(start: float, end: float) -> float:
    """Seconds from ``start`` to ``end`` (epoch seconds) that the currency
    market is open: weekends, Friday 21:00 to Monday 00:00 UTC, do not count."""
    if end <= start:
        return 0.0
    total = end - start
    week = math.floor((start - WEEKEND_START) / WEEK_SECONDS)
    while (closed := WEEKEND_START + week * WEEK_SECONDS) < end:
        total -= max(0.0, min(end, closed + WEEKEND_SECONDS) - max(start, closed))
        week += 1
    return total


@dataclass(frozen=True)
class Rate:
    """``per_dollar`` units of ``currency`` buy one US dollar, as quoted at
    ``at`` (epoch seconds) by ``source``."""
    currency: str
    per_dollar: Decimal
    at: float
    source: str

    def is_live(self, now: float) -> bool:
        """At most an hour old. An older rate is still used if it passed the
        checks, but is shown with its time."""
        return now - self.at <= LIVE_SECONDS


@dataclass(frozen=True)
class Sheet:
    """Every supported currency's rate as of ``taken_at``: the usable ones
    in ``rates``, and why each other one has none in ``problems``."""
    taken_at: float
    rates: Mapping[str, Rate]
    problems: Mapping[str, str]

    def rate(self, currency: str) -> Rate:
        if currency not in CURRENCIES:
            raise UnsupportedCurrency(currency)
        found = self.rates.get(currency)
        if found is None:
            raise RateUnavailable(currency, self.problems.get(currency, "the sheet has no rate for it"))
        return found

    def convert(self, amount: Decimal, source: str, target: str) -> Decimal:
        """``amount`` of ``source`` in ``target`` at this sheet's rates, with
        no spread, to Decimal's 28 significant digits: rounding to the
        ledger's units is the caller's. An amount that stays in its own
        currency needs no rate."""
        if source == target:
            if source not in CURRENCIES:
                raise UnsupportedCurrency(source)
            return amount
        return amount * self.rate(target).per_dollar / self.rate(source).per_dollar


def _fetch_pair(symbol: str) -> tuple[list[tuple[float, object]], dict]:
    """The network call for one pair: five days of Yahoo's five-minute
    closes as (bar start in epoch seconds, close), and the chart's metadata.
    Tests replace it."""
    ticker = yf.Ticker(symbol)
    bars = ticker.history(period="5d", interval="5m", timeout=10)
    if "Close" not in getattr(bars, "columns", ()) or bars.empty:
        # Not asked for its metadata: yfinance would send more requests for it.
        return [], {}
    meta = getattr(ticker, "history_metadata", None) or {}
    return [(float(stamp.timestamp()), close) for stamp, close in bars["Close"].items()], meta


def _rate(currency: str, symbol: str, bars, meta: dict, now: float) -> Rate | str:
    """``currency``'s rate from one chart response, or why it has none."""
    closes = sorted((float(t), p) for t, p in ((t, valid_price(v)) for t, v in bars)
                    if p is not None and isinstance(t, (int, float)) and math.isfinite(t))
    quoted_in = meta.get("currency")
    expected = "CNH" if currency == "CNY" else currency
    if quoted_in not in (None, expected):
        return f"Yahoo's {symbol} is quoted in {quoted_in}, not {expected}"
    price, at = valid_price(meta.get("regularMarketPrice")), meta.get("regularMarketTime")
    if (price is None or not isinstance(at, (int, float)) or not math.isfinite(at) or at <= 0
            or (closes and at < closes[-1][0])):
        # No usable quote time: the last bar's close, timed at the bar's start.
        if not closes:
            return f"Yahoo returned no rate for {symbol}"
        at, price = closes[-1]
    at = float(at)
    # The bars before the one the quote is in.
    before = closes[:-1] if closes and at - closes[-1][0] < BAR_SECONDS else closes
    window = [p for _, p in before[-GUARD_BARS:]]
    if len(window) < GUARD_MIN_BARS:
        return (f"too little history to check {symbol}: {len(window)} five-minute rates before it, "
                f"{GUARD_MIN_BARS} needed")
    middle = median(window)
    off = abs(price - middle)
    if off > GUARD_LIMIT * middle:
        return (f"{symbol} at {price} is {off / middle:.2%} off the median of the {len(window)} five-minute rates "
                f"before it ({middle}); a rate more than {GUARD_LIMIT:.0%} off is not used")
    if at - now > MAX_CLOCK_SKEW:
        return (f"{symbol}'s rate is timed {at - now:.0f} seconds in the future; "
                f"at most {MAX_CLOCK_SKEW} are allowed for clocks that differ")
    age = open_seconds(at, now)
    if age > MAX_OPEN_HOURS * 3600:
        return (f"{symbol}'s last rate is {age / 3600:.0f} hours of currency trading old; "
                f"at most {MAX_OPEN_HOURS} are used")
    return Rate(currency, Decimal(str(price)), at, f"yahoo {symbol}")


def _take_sheet(clock: Callable[[], float]) -> Sheet:
    pool = concurrent.futures.ThreadPoolExecutor(FETCH_WORKERS, thread_name_prefix="fx-rates")
    try:
        asked = {c: pool.submit(_fetch_pair, s) for c, s in PAIRS.items()}
        done, _ = concurrent.futures.wait(asked.values(), timeout=FETCH_DEADLINE)
    finally:
        # A pair still waiting on Yahoo is left to finish on its own.
        pool.shutdown(wait=False, cancel_futures=True)
    now = clock()
    rates = {DOLLAR: Rate(DOLLAR, Decimal(1), now, "the dollar itself")}
    problems = {}
    for currency, answer in asked.items():
        symbol = PAIRS[currency]
        if answer not in done:
            problems[currency] = f"Yahoo did not answer for {symbol} within {FETCH_DEADLINE:.0f} seconds"
            continue
        try:
            bars, meta = answer.result()
        except Exception as exc:
            problems[currency] = f"Yahoo's answer for {symbol} failed ({type(exc).__name__})"
            continue
        got = _rate(currency, symbol, bars, meta, now)
        if isinstance(got, Rate):
            rates[currency] = got
        else:
            problems[currency] = got
    return Sheet(now, MappingProxyType(rates), MappingProxyType(problems))


_sheet: Sheet | None = None
# One sheet is taken at a time: callers that find it expired wait for the one
# being taken instead of each asking Yahoo again.
_sheet_lock = threading.Lock()


def current_sheet(clock: Callable[[], float] = time.time) -> Sheet:
    """A sheet at most SHEET_TTL seconds old. One whose fetches failed is
    kept as long, so a Yahoo outage costs one round of requests a minute."""
    global _sheet
    with _sheet_lock:
        if _sheet is None or not 0 <= clock() - _sheet.taken_at < SHEET_TTL:
            _sheet = _take_sheet(clock)
        return _sheet
