# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — market-data providers that produce frozen datasets.

A provider turns a request (symbols and a date range) into datasets
(dataset_format.Dataset) whose identity states who supplied the data, under
which licence, with which adjustment policy and session boundary. Symbols of
different families (equities, crypto, ...) become separate datasets: their
sessions are defined differently, and the plan's rule is one family per
dataset.

``YahooProvider`` (yfinance) is the provider research reads. It is a
personal-use prototype source: the yfinance README says Yahoo's API "is
intended for personal use only", and Yahoo's terms prohibit automated
collection and commercial reuse. Its datasets carry licence
``yahoo-personal-use`` so they can be found and quarantined when a licensed
vendor replaces it.

``CoinbaseProvider`` (Coinbase Exchange's public REST API) is a second
source for crypto pairs only: the strategy runtime checks each shadow
session's closes against it (shadow_runs), and research never reads it: its
datasets hold the prints as they traded (adjustment "raw"), which
market_data refuses. Its terms (https://www.coinbase.com/legal/market_data)
could not be read when it was added (the page refused automated requests),
so its licence ``coinbase-market-data`` is marked personal use only, with no
redistribution, until someone reviews them.

``KrakenProvider`` (Kraken's public REST API) is a third source for crypto
pairs, used exactly as Coinbase is. Its terms could not be read either (its
legal pages refused automated requests), so ``kraken-market-data`` is marked
the same way.

``YahooQuoteCloses`` serves the closes the strategy runtime took from
Yahoo's quote API when its history API had not published a session's close
yet (shadow_runs), as datasets of provider ``yahoo_quote``, so a session
cites them as it cites every bar it ran on.

What Yahoo serves, measured with yfinance 1.5.2 (2026-10-11):

* No raw prices. "Open"/"High"/"Low"/"Close"/"Volume" are split-adjusted as
  of the fetch (AAPL's 2020-08-28 close is 124.8075, the $499.23 print / 4),
  and so are its dividends. The identity says ``adjustment="split"``; a split
  announced later changes the data and therefore the dataset id.
* "Adj Close" also adjusts for dividends. It is not stored: it is
  reproducible from the closes and dividends here (the backward factor
  prod(1 - dividend / previous close) matched it within 7e-7 relative over
  ten years of AAPL, MSFT, SPY, KO and T).
* Daily bars are dated at local midnight of the exchange's timezone; crypto
  bars cover UTC days (each close equals the next open, and they match
  UTC-day aggregates of hourly bars). Crypto prices are CoinMarketCap's
  cross-venue composite (Yahoo's exchange code CCC), not one venue's.
* Continuous futures (GC=F) roll between contracts by Yahoo's own,
  unpublished rule, so their family says CONTINUOUS.

Each symbol's bars are checked against its market's calendar when the
snapshot is taken (bar_checks): a phantom bar on a closed day is dropped,
and the dataset records what was dropped, the bars on closed days that were
kept, the bars no calendar could check and the sessions with no bar.
Corporate actions are read from every row of a completed session Yahoo
served, dropped bars and rows with no close included.
"""
from __future__ import annotations

import datetime as dt
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from . import bar_checks
from .dataset_format import (BAR_CHECKS_V1, BAR_FINDINGS_V1, BARS_V1, CORPORATE_ACTIONS_V1, INSTRUMENTS_V1,
                             Dataset, DatasetError, DatasetIdentity, Table)

log = logging.getLogger(__name__)

SYMBOL = re.compile(r"[A-Z0-9^][A-Z0-9.=^-]{0,19}")
MAX_SYMBOLS = 50


class ProviderError(Exception):
    """The provider could not produce any dataset for a request."""


@dataclass(frozen=True)
class Licence:
    licence_id: str
    personal_use_only: bool
    redistribution_allowed: bool
    terms_url: str


LICENCES: dict[str, Licence] = {
    "yahoo-personal-use": Licence(
        "yahoo-personal-use", personal_use_only=True, redistribution_allowed=False,
        terms_url="https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html"),
    # Not reviewed: the terms page refused automated requests (module docstring).
    "coinbase-market-data": Licence(
        "coinbase-market-data", personal_use_only=True, redistribution_allowed=False,
        terms_url="https://www.coinbase.com/legal/market_data"),
    # Not reviewed: every www.kraken.com legal page refused automated requests (2026-12-18).
    "kraken-market-data": Licence(
        "kraken-market-data", personal_use_only=True, redistribution_allowed=False,
        terms_url="https://www.kraken.com/legal"),
}


@dataclass(frozen=True)
class SnapshotRequest:
    """Daily bars for ``symbols`` from ``start`` (inclusive) to ``end``
    (exclusive). Sessions on or after the retrieval date are never included:
    the provider may still be revising them."""
    symbols: tuple[str, ...]
    start: dt.date
    end: dt.date

    def __post_init__(self):
        symbols = tuple(self.symbols)
        if not symbols or len(symbols) > MAX_SYMBOLS:
            raise ValueError(f"a snapshot needs 1 to {MAX_SYMBOLS} symbols")
        if len(set(symbols)) != len(symbols):
            raise ValueError("symbols must be distinct")
        bad = [s for s in symbols if not isinstance(s, str) or not SYMBOL.fullmatch(s)]
        if bad:
            raise ValueError(f"not a symbol: {bad[0]!r}")
        if not (isinstance(self.start, dt.date) and isinstance(self.end, dt.date)) \
                or isinstance(self.start, dt.datetime) or isinstance(self.end, dt.datetime):
            raise ValueError("start and end must be dates")
        if self.start >= self.end:
            raise ValueError("start must be before end")
        object.__setattr__(self, "symbols", tuple(sorted(symbols)))

    def as_dict(self) -> dict:
        return {"symbols": list(self.symbols), "start": self.start.isoformat(),
                "end": self.end.isoformat()}


@dataclass(frozen=True)
class Snapshot:
    request: SnapshotRequest
    provider: str
    client: str                      # the library and version that fetched it
    retrieved_at: dt.datetime        # UTC
    datasets: tuple[Dataset, ...]
    unavailable: Mapping[str, str] = field(default_factory=dict)  # symbol -> reason


class Provider(Protocol):
    name: str
    licence: Licence

    def snapshot(self, request: SnapshotRequest) -> Snapshot: ...


# --------------------------------------------------------------------------
# Yahoo (yfinance)
# --------------------------------------------------------------------------

# Yahoo instrumentType -> (instruments.instrument_type, dataset family)
_YAHOO_TYPES = {
    "EQUITY": ("equity", "EQUITY_EOD"),
    "ETF": ("etf", "EQUITY_EOD"),
    "MUTUALFUND": ("fund", "FUND_NAV_EOD"),
    "INDEX": ("index", "INDEX_EOD"),
    "CRYPTOCURRENCY": ("crypto", "CRYPTO_SPOT_EOD"),
    "CURRENCY": ("fx", "FX_SPOT_EOD"),
    "FUTURE": ("future", "FUTURES_CONTINUOUS_EOD"),
}
# Every dataset family a provider here produces (dataset_holdouts checks
# operator input against it).
FAMILIES = frozenset(family for _, family in _YAHOO_TYPES.values())
_ACTIONS = (("Dividends", "dividend"), ("Stock Splits", "split"), ("Capital Gains", "capital_gain"))

Fetch = Callable[[str, dt.date, dt.date], tuple[object, Mapping]]


def _yahoo_fetch(symbol: str, start: dt.date, end: dt.date):
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    try:
        frame = ticker.history(start=start.isoformat(), end=end.isoformat(), interval="1d",
                               auto_adjust=False, actions=True)
        if frame is None or frame.empty:
            # Asking for metadata now refetches and, for an unknown symbol,
            # raises KeyError inside yfinance 1.5.2.
            return frame, {}
        return frame, ticker.get_history_metadata()
    except Exception as exc:
        # One symbol's failure (network, rate limit, a yfinance bug) leaves
        # the others usable; the reason stays in the worker log.
        log.warning("yahoo fetch of %s failed: %r", symbol, exc)
        raise ProviderError(f"the provider failed ({type(exc).__name__})") from exc


def _yahoo_client() -> str:
    import yfinance as yf

    return f"yfinance {yf.__version__}"


@dataclass(frozen=True)
class _Symbol:
    symbol: str
    family: str
    session_boundary: str
    instrument: dict
    bars: dict
    actions: dict
    checks: dict
    findings: dict


class YahooProvider:
    name = "yahoo"
    licence = LICENCES["yahoo-personal-use"]

    def __init__(self, fetch: Fetch | None = None, client: str | None = None,
                 clock: Callable[[], dt.datetime] | None = None):
        self._fetch = fetch or _yahoo_fetch
        self._client = client
        self._clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))

    def snapshot(self, request: SnapshotRequest) -> Snapshot:
        retrieved_at = self._clock().astimezone(dt.timezone.utc)
        parsed, unavailable = [], {}
        for symbol in request.symbols:
            try:
                frame, metadata = self._fetch(symbol, request.start, request.end)
                parsed.append(_parse_yahoo(symbol, frame, metadata, retrieved_at))
            except ProviderError as exc:
                unavailable[symbol] = str(exc)
        if not parsed:
            raise ProviderError("no data for any requested symbol: "
                                + "; ".join(f"{s}: {r}" for s, r in unavailable.items()))
        groups: dict[tuple[str, str], list[_Symbol]] = {}
        for item in parsed:
            groups.setdefault((item.family, item.session_boundary), []).append(item)
        datasets = tuple(_dataset(DatasetIdentity(family=family, provider=self.name,
                                                  licence_id=self.licence.licence_id, frequency="1d",
                                                  session_boundary=boundary, adjustment="split",
                                                  survivorship="current_listings"), items)
                         for (family, boundary), items in sorted(groups.items()))
        return Snapshot(request, self.name, self._client or _yahoo_client(), retrieved_at,
                        datasets, unavailable)


def _dataset(identity: DatasetIdentity, items: list[_Symbol]) -> Dataset:
    """One dataset of ``identity`` holding every symbol of ``items``."""
    def merged(part: str, schema) -> Table:
        data = {c.name: [] for c in schema.columns}
        for item in items:
            for name, values in getattr(item, part).items():
                data[name].extend(values)
        return Table.build(schema, data)

    return Dataset(identity, (merged("bars", BARS_V1), merged("actions", CORPORATE_ACTIONS_V1),
                              merged("instrument", INSTRUMENTS_V1), merged("checks", BAR_CHECKS_V1),
                              merged("findings", BAR_FINDINGS_V1)))


def _parse_yahoo(symbol: str, frame, metadata: Mapping, retrieved_at: dt.datetime) -> _Symbol:
    """One symbol's bars, corporate actions and instrument row."""
    if frame is None or len(frame) == 0:
        raise ProviderError("no data returned")
    metadata = metadata or {}
    yahoo_type = metadata.get("instrumentType")
    if yahoo_type not in _YAHOO_TYPES:
        raise ProviderError(f"unsupported instrument type {yahoo_type!r}")
    instrument_type, family = _YAHOO_TYPES[yahoo_type]
    timezone, exchange, currency = (metadata.get("exchangeTimezoneName"), metadata.get("exchangeName"),
                                    metadata.get("currency"))
    if not all(isinstance(v, str) and v for v in (timezone, exchange, currency)):
        raise ProviderError("the provider did not say where the symbol trades")
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ProviderError(f"unknown timezone {timezone!r}") from exc
    if instrument_type == "crypto":
        if timezone != "UTC":
            raise ProviderError(f"crypto bars in {timezone}, expected UTC days")
        boundary = "utc-00:00"
    else:
        boundary = "exchange-local"

    index = getattr(frame, "index", None)
    if getattr(index, "tz", None) is None:
        raise ProviderError("bar timestamps carry no timezone")
    local = index.tz_convert(zone)
    if (local.hour != 0).any() or (local.minute != 0).any() or (local.second != 0).any() \
            or (local.nanosecond != 0).any() or (local.microsecond != 0).any():
        raise ProviderError("bar timestamps are not local midnights")
    sessions = local.tz_localize(None).to_numpy().astype("datetime64[D]")
    today = np.datetime64(retrieved_at.astimezone(zone).date(), "D")
    close = _column(frame, "Close")
    # A session still trading (or not yet settled) on the retrieval date is
    # left out, and so is the bar of a row without a close. That row's
    # corporate actions are kept: Yahoo serves a completed session with no
    # close until it publishes one (LSE and XETRA stocks, the morning after,
    # measured 2026-12-18), and a dividend going ex on it still adjusts every
    # earlier close, which matters once a close for it comes from elsewhere
    # (shadow_runs' quote fallback).
    completed = sessions < today
    keep = completed & np.isfinite(close)
    if not keep.any():
        raise ProviderError("no completed sessions in the requested range")
    action_sessions = sessions[completed]
    sessions = sessions[keep]

    def prices(name: str) -> list:
        return [None if not math.isfinite(v) else float(v) for v in _column(frame, name)[keep]]

    volume = [None] * int(keep.sum()) if instrument_type == "fx" else prices("Volume")  # Yahoo has no FX volume
    bars = {"symbol": [symbol] * len(sessions), "session_date": sessions, "open": prices("Open"),
            "high": prices("High"), "low": prices("Low"), "close": close[keep].tolist(), "volume": volume}
    actions = {c.name: [] for c in CORPORATE_ACTIONS_V1.columns}
    for column, action in _ACTIONS:
        if column not in frame.columns:
            continue
        values = _column(frame, column)[completed]
        for session, value in zip(action_sessions, values):
            if math.isfinite(value) and value != 0.0:
                actions["symbol"].append(symbol)
                actions["ex_date"].append(session)
                actions["action"].append(action)
                actions["value"].append(float(value))
                actions["announced_at"].append(None)  # Yahoo does not say
                actions["source"].append("yahoo")
    actions["ex_date"] = np.array(actions["ex_date"], dtype="datetime64[D]")
    instrument = {"symbol": [symbol], "instrument_type": [instrument_type], "exchange": [exchange],
                  "timezone": [timezone], "currency": [currency]}
    try:  # validate this symbol alone, so one bad symbol fails only itself
        Table.build(BARS_V1, bars)  # first: the checks need each session once
        checked = bar_checks.check(symbol, instrument_type, exchange, sessions, bars, retrieved_at.date())
        bars = _kept(bars, checked.keep)
        Table.build(CORPORATE_ACTIONS_V1, actions)
        Table.build(INSTRUMENTS_V1, instrument)
        Table.build(BAR_CHECKS_V1, checked.checks)
        Table.build(BAR_FINDINGS_V1, checked.findings)
    except DatasetError as exc:
        raise ProviderError(f"unusable data: {exc}") from exc
    return _Symbol(symbol, family, boundary, instrument, bars, actions, checked.checks, checked.findings)


def _kept(bars: dict, keep: np.ndarray) -> dict:
    """The rows of ``bars`` (columns) that ``keep`` marks."""
    if keep.all():
        return bars
    return {name: values[keep] if isinstance(values, np.ndarray)
            else [value for value, kept in zip(values, keep) if kept]
            for name, values in bars.items()}


def _column(frame, name: str) -> np.ndarray:
    if name not in frame.columns:
        raise ProviderError(f"no {name} column")
    try:
        return frame[name].to_numpy(dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ProviderError(f"{name} is not numeric") from exc


# --------------------------------------------------------------------------
# Yahoo's quote API: a session's close before its history API has one
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class QuoteClose:
    """A symbol's close of ``session`` as Yahoo's quote API gave it, with
    where the symbol trades as its history dataset says: the dataset's
    ``family`` and ``session_boundary``, and the symbol's instruments row
    ``instrument`` (instrument_type, exchange, timezone, currency)."""
    symbol: str
    session: dt.date
    close: float
    family: str
    session_boundary: str
    instrument: Mapping[str, str]


class YahooQuoteCloses:
    """Closes the strategy runtime took from Yahoo's quote API, for a session
    whose close the history API had not published yet (shadow_runs), served
    as a snapshot: one bar per symbol, with a close and nothing else, and no
    corporate actions, checked against the market's calendar as every bar
    is. The quote API is Yahoo's, so the licence is its history's."""
    name = "yahoo_quote"
    licence = LICENCES["yahoo-personal-use"]

    def __init__(self, closes: list[QuoteClose], retrieved_at: dt.datetime, client: str | None = None):
        self._closes = {close.symbol: close for close in closes}
        self._retrieved_at = retrieved_at
        self._client = client

    def snapshot(self, request: SnapshotRequest) -> Snapshot:
        retrieved_at = self._retrieved_at.astimezone(dt.timezone.utc)
        parsed, unavailable = [], {}
        for symbol in request.symbols:
            close = self._closes.get(symbol)
            if close is None or not request.start <= close.session < request.end:
                unavailable[symbol] = "no quote close in the requested range"
                continue
            parsed.append(_quote_symbol(close, retrieved_at))
        if not parsed:
            raise ProviderError("no quote close for any requested symbol")
        groups: dict[tuple[str, str], list[_Symbol]] = {}
        for item in parsed:
            groups.setdefault((item.family, item.session_boundary), []).append(item)
        datasets = tuple(_dataset(DatasetIdentity(family=family, provider=self.name,
                                                  licence_id=self.licence.licence_id, frequency="1d",
                                                  session_boundary=boundary, adjustment="split",
                                                  survivorship="current_listings"), items)
                         for (family, boundary), items in sorted(groups.items()))
        return Snapshot(request, self.name, self._client or _yahoo_client(), retrieved_at, datasets, unavailable)


def _quote_symbol(close: QuoteClose, retrieved_at: dt.datetime) -> _Symbol:
    """One QuoteClose as a symbol's one bar, checked against its calendar."""
    instrument = {"symbol": [close.symbol], **{name: [close.instrument.get(name)] for name in
                                               ("instrument_type", "exchange", "timezone", "currency")}}
    sessions = np.array([close.session], dtype="datetime64[D]")
    bars = {"symbol": [close.symbol], "session_date": sessions, "open": [None], "high": [None], "low": [None],
            "close": [float(close.close)], "volume": [None]}
    actions = {c.name: [] for c in CORPORATE_ACTIONS_V1.columns}
    actions["ex_date"] = np.array([], dtype="datetime64[D]")
    try:
        Table.build(BARS_V1, bars)
        checked = bar_checks.check(close.symbol, close.instrument.get("instrument_type"),
                                   close.instrument.get("exchange"), sessions, bars, retrieved_at.date())
        Table.build(CORPORATE_ACTIONS_V1, actions)
        Table.build(INSTRUMENTS_V1, instrument)
        Table.build(BAR_CHECKS_V1, checked.checks)
        Table.build(BAR_FINDINGS_V1, checked.findings)
    except DatasetError as exc:
        raise ProviderError(f"unusable data: {exc}") from exc
    return _Symbol(close.symbol, close.family, close.session_boundary, instrument, bars, actions,
                   checked.checks, checked.findings)


# --------------------------------------------------------------------------
# Coinbase Exchange (public market data): a second source for crypto
# --------------------------------------------------------------------------
#
# What Coinbase serves, measured 2026-12-16 with no key (GET
# /products/{BASE-QUOTE}/candles?granularity=86400&start=...&end=...): rows
# [time, low, high, open, close, volume], newest first, one per UTC day
# starting at its midnight, both ends of the range included, at most 300
# rows a request (a longer range is refused with 400), the day still trading
# included; an unlisted product is a 404. Volume is in the base asset, where
# Yahoo's crypto volume is in the quote currency. Its closes agreed with
# Yahoo's within 54 bp on each of 289 days for six pairs (BTC-USD, ETH-USD,
# SOL-USD, BTC-EUR, DOGE-USD, XRP-USD; medians 1.5 to 5.5 bp over the last
# 39 days).

COINBASE_CANDLES = "https://api.exchange.coinbase.com/products/{product}/candles"
# A pair as Yahoo spells it: BASE-QUOTE (BTC-USD). Coinbase spells it the
# same, Kraken without the dash (BTCUSD).
CRYPTO_PAIR = re.compile(r"([A-Z0-9]{2,10})-([A-Z]{3,5})")
COINBASE_EXCHANGE = "Coinbase Exchange"
_COINBASE_PAGE_DAYS = 300        # the most candles one request returns
_VENUE_TIMEOUT = (5.0, 10.0)     # connect and read, seconds, per request
_VENUE_BUDGET_SECONDS = 30.0     # a whole snapshot; symbols not reached by then are unavailable
_DAY_SECONDS = 86400
_EPOCH = dt.date(1970, 1, 1)

CoinbaseFetch = Callable[[str, dt.date, dt.date], list]


def _coinbase_fetch(product: str, start: dt.date, end: dt.date) -> list:
    """The daily candles Coinbase serves for ``product`` (a CRYPTO_PAIR,
    checked by the caller: it is part of the URL's path) over the UTC days
    from ``start`` to ``end`` (exclusive), as it serves them."""
    import requests

    rows: list = []
    day = start
    while day < end:
        last = min(end - dt.timedelta(days=1), day + dt.timedelta(days=_COINBASE_PAGE_DAYS - 1))
        try:
            response = requests.get(
                COINBASE_CANDLES.format(product=product), timeout=_VENUE_TIMEOUT,
                headers={"User-Agent": "quantumsentinel", "Accept": "application/json"},
                params={"granularity": _DAY_SECONDS, "start": f"{day.isoformat()}T00:00:00Z",
                        "end": f"{last.isoformat()}T00:00:00Z"})
        except requests.RequestException as exc:
            log.warning("coinbase fetch of %s failed: %r", product, exc)
            raise ProviderError(f"the provider failed ({type(exc).__name__})") from exc
        if response.status_code == 404:
            raise ProviderError("the provider lists no such pair")
        if response.status_code != 200:
            raise ProviderError(f"the provider answered HTTP {response.status_code}")
        try:
            page = response.json()
        except ValueError as exc:
            raise ProviderError("the provider's answer is not JSON") from exc
        if not isinstance(page, list):
            raise ProviderError("the provider's answer is not a list of candles")
        rows.extend(page)
        day = last + dt.timedelta(days=1)
    return rows


def _coinbase_client() -> str:
    import requests

    return f"coinbase-exchange-rest requests {requests.__version__}"


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _utc_day(time) -> dt.date:
    """The UTC day a daily candle starting at ``time`` (seconds since the epoch) covers."""
    if time != int(time) or int(time) % _DAY_SECONDS:
        raise ProviderError("a candle does not start at a UTC midnight")
    return _EPOCH + dt.timedelta(days=int(time) // _DAY_SECONDS)


def _put(found: dict[dt.date, tuple], day: dt.date, candle: tuple):
    """Add one day's (open, high, low, close, volume) to ``found``."""
    if day in found:
        raise ProviderError(f"the provider served {day.isoformat()} twice")
    if candle[3] <= 0:
        raise ProviderError(f"the close of {day.isoformat()} is not positive")
    found[day] = candle


def _parse_coinbase(rows) -> dict[dt.date, tuple]:
    """The candles Coinbase served: {UTC day: (open, high, low, close, volume)}."""
    if not isinstance(rows, list):
        raise ProviderError("the provider's answer is not a list of candles")
    found: dict[dt.date, tuple] = {}
    for row in rows:
        if not (isinstance(row, list) and len(row) == 6 and all(_number(v) for v in row)):
            raise ProviderError("a candle is not six numbers")
        time, low, high, open_, close, volume = row
        _put(found, _utc_day(time), (float(open_), float(high), float(low), float(close), float(volume)))
    return found


def _venue_symbol(symbol: str, found: dict[dt.date, tuple], exchange: str, request: SnapshotRequest,
                  today: dt.date) -> _Symbol:
    """One pair's bars and instrument row from the daily candles a venue
    served (``found``): the UTC days of the request completed before
    ``today``, the retrieval date."""
    # A day still trading (or not yet settled) on the retrieval date is left out.
    days = sorted(d for d in found if request.start <= d < min(request.end, today))
    if not days:
        raise ProviderError("no completed sessions in the requested range")
    sessions = np.array(days, dtype="datetime64[D]")
    open_, high, low, close, volume = (list(column) for column in zip(*(found[d] for d in days)))
    bars = {"symbol": [symbol] * len(days), "session_date": sessions, "open": open_, "high": high,
            "low": low, "close": close, "volume": volume}
    actions = {c.name: [] for c in CORPORATE_ACTIONS_V1.columns}
    actions["ex_date"] = np.array([], dtype="datetime64[D]")
    instrument = {"symbol": [symbol], "instrument_type": ["crypto"], "exchange": [exchange],
                  "timezone": ["UTC"], "currency": [CRYPTO_PAIR.fullmatch(symbol).group(2)]}
    try:  # validate this symbol alone, so one bad symbol fails only itself
        Table.build(BARS_V1, bars)
        checked = bar_checks.check(symbol, "crypto", exchange, sessions, bars, today)
        bars = _kept(bars, checked.keep)
        Table.build(INSTRUMENTS_V1, instrument)
        Table.build(BAR_CHECKS_V1, checked.checks)
        Table.build(BAR_FINDINGS_V1, checked.findings)
    except DatasetError as exc:
        raise ProviderError(f"unusable data: {exc}") from exc
    return _Symbol(symbol, "CRYPTO_SPOT_EOD", "utc-00:00", instrument, bars, actions, checked.checks,
                   checked.findings)


class _CryptoVenue:
    """A venue's daily candles for the crypto pairs it lists under the
    symbol Yahoo uses (BTC-USD): one CRYPTO_SPOT_EOD dataset of UTC days,
    unadjusted. Every request has a timeout and a snapshot a time budget, so
    a slow venue costs a shadow session seconds, not its deadline."""
    name: str
    licence: Licence

    def __init__(self, fetch: Callable | None = None, client: str | None = None,
                 clock: Callable[[], dt.datetime] | None = None,
                 monotonic: Callable[[], float] | None = None, budget_seconds: float = _VENUE_BUDGET_SECONDS):
        import time

        self._fetch = fetch or self._default_fetch()
        self._client = client
        self._clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))
        self._monotonic = monotonic or time.monotonic
        self._budget = budget_seconds

    def _default_fetch(self) -> Callable:
        raise NotImplementedError

    def _default_client(self) -> str:
        raise NotImplementedError

    def _symbol(self, symbol: str, request: SnapshotRequest, today: dt.date) -> _Symbol:
        raise NotImplementedError

    def snapshot(self, request: SnapshotRequest) -> Snapshot:
        retrieved_at = self._clock().astimezone(dt.timezone.utc)
        started = self._monotonic()
        parsed, unavailable = [], {}
        for symbol in request.symbols:
            if not CRYPTO_PAIR.fullmatch(symbol):
                unavailable[symbol] = "not a pair the provider could list (BASE-QUOTE)"
            elif self._monotonic() - started > self._budget:
                unavailable[symbol] = "the provider's time budget ran out"
            else:
                try:
                    parsed.append(self._symbol(symbol, request, retrieved_at.date()))
                except ProviderError as exc:
                    unavailable[symbol] = str(exc)
        if not parsed:
            raise ProviderError("no data for any requested symbol: "
                                + "; ".join(f"{s}: {r}" for s, r in unavailable.items()))
        identity = DatasetIdentity(family="CRYPTO_SPOT_EOD", provider=self.name, licence_id=self.licence.licence_id,
                                   frequency="1d", session_boundary="utc-00:00", adjustment="raw",
                                   survivorship="current_listings")
        return Snapshot(request, self.name, self._client or self._default_client(), retrieved_at,
                        (_dataset(identity, parsed),), unavailable)


class CoinbaseProvider(_CryptoVenue):
    """Coinbase Exchange's daily candles (_CryptoVenue)."""
    name = "coinbase"
    licence = LICENCES["coinbase-market-data"]

    def _default_fetch(self) -> CoinbaseFetch:
        return _coinbase_fetch

    def _default_client(self) -> str:
        return _coinbase_client()

    def _symbol(self, symbol: str, request: SnapshotRequest, today: dt.date) -> _Symbol:
        rows = self._fetch(symbol, request.start, request.end)
        return _venue_symbol(symbol, _parse_coinbase(rows), COINBASE_EXCHANGE, request, today)


# --------------------------------------------------------------------------
# Kraken (public market data): a third source for crypto
# --------------------------------------------------------------------------
#
# What Kraken serves, measured 2026-12-18 with no key (GET
# /0/public/OHLC?pair=BTCUSD&interval=1440): {"error": [], "result":
# {name: rows, "last": time}}, ``name`` Kraken's own for the pair (XXBTZUSD
# for BTCUSD, XDGUSD for DOGEUSD) and ``last`` the start of the newest
# completed day; rows [time, open, high, low, close, vwap, volume, count],
# the prices and volume as decimal strings, oldest first, one per UTC day
# starting at its midnight: the 720 days before the current one, then the
# current one, still trading, whatever ``since`` asks for, so an older day is
# never served. An unlisted pair is HTTP 200 with error
# ["EQuery:Unknown asset pair"]. Volume is in the base asset, as Coinbase's
# is. Its closes agreed with Yahoo's within 53 bp, and with Coinbase's within
# 19 bp, on each of 289 days for six pairs (BTC-USD, ETH-USD, SOL-USD,
# BTC-EUR, DOGE-USD, XRP-USD; medians 1.4 to 3.8 bp against Yahoo).

KRAKEN_OHLC = "https://api.kraken.com/0/public/OHLC"
KRAKEN_EXCHANGE = "Kraken"
_KRAKEN_UNKNOWN_PAIR = "EQuery:Unknown asset pair"
_KRAKEN_DECIMAL = re.compile(r"[0-9]{1,20}(?:\.[0-9]{1,20})?")  # a price or volume as Kraken writes it

KrakenFetch = Callable[[str], object]


def _kraken_fetch(symbol: str):
    """Kraken's answer (parsed JSON) for the daily candles of ``symbol``, a
    CRYPTO_PAIR checked by the caller."""
    import requests

    base, quote = CRYPTO_PAIR.fullmatch(symbol).groups()
    try:
        response = requests.get(KRAKEN_OHLC, timeout=_VENUE_TIMEOUT,
                                headers={"User-Agent": "quantumsentinel", "Accept": "application/json"},
                                params={"pair": base + quote, "interval": _DAY_SECONDS // 60})
    except requests.RequestException as exc:
        log.warning("kraken fetch of %s failed: %r", symbol, exc)
        raise ProviderError(f"the provider failed ({type(exc).__name__})") from exc
    if response.status_code != 200:
        raise ProviderError(f"the provider answered HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError as exc:
        raise ProviderError("the provider's answer is not JSON") from exc


def _kraken_client() -> str:
    import requests

    return f"kraken-rest requests {requests.__version__}"


def _decimal(value) -> float:
    if not (isinstance(value, str) and _KRAKEN_DECIMAL.fullmatch(value)):
        raise ProviderError("a candle's prices are not decimal strings")
    return float(value)


def _parse_kraken(answer) -> dict[dt.date, tuple]:
    """The completed candles Kraken served (up to ``last``): {UTC day:
    (open, high, low, close, volume)}."""
    if not (isinstance(answer, dict) and isinstance(answer.get("error"), list)):
        raise ProviderError("the provider's answer is not an OHLC result")
    if answer["error"]:
        # Kraken's own words are not passed on: the reason is recorded with a session.
        if _KRAKEN_UNKNOWN_PAIR in answer["error"]:
            raise ProviderError("the provider lists no such pair")
        raise ProviderError("the provider answered an error")
    result = answer.get("result")
    names = [name for name in result if name != "last"] if isinstance(result, dict) else []
    if len(names) != 1 or not isinstance(result[names[0]], list) or not _number(result.get("last")):
        raise ProviderError("the provider's answer is not an OHLC result")
    last = _utc_day(result["last"])
    found: dict[dt.date, tuple] = {}
    for row in result[names[0]]:
        if not (isinstance(row, list) and len(row) == 8 and _number(row[0]) and _number(row[7])):
            raise ProviderError("a candle is not eight fields")
        open_, high, low, close, _vwap, volume = (_decimal(v) for v in row[1:7])
        day = _utc_day(row[0])
        if day <= last:  # a later day is still trading
            _put(found, day, (open_, high, low, close, volume))
    return found


class KrakenProvider(_CryptoVenue):
    """Kraken's daily candles (_CryptoVenue), of the last 720 completed days only."""
    name = "kraken"
    licence = LICENCES["kraken-market-data"]

    def _default_fetch(self) -> KrakenFetch:
        return _kraken_fetch

    def _default_client(self) -> str:
        return _kraken_client()

    def _symbol(self, symbol: str, request: SnapshotRequest, today: dt.date) -> _Symbol:
        return _venue_symbol(symbol, _parse_kraken(self._fetch(symbol)), KRAKEN_EXCHANGE, request, today)
