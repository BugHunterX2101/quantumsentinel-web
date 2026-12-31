# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Market calendars: which days each market trades, and when a session closes.

The strategy runtime (R7) uses this to know which sessions to expect, when a
session's bar can first be fetched and by when a decision must be made. The
provider's bar checks (R7-0b) use it to tell a phantom bar or a gap from a
holiday.

A day has one of three statuses:

* ``SESSION``: the market trades and a daily bar is expected.
* ``CLOSED``: the market does not trade and no bar is expected.
* ``UNKNOWN``: no calendar here can answer. This covers dates beyond a
  calendar's coverage (XBOM records holidays only up to 2027) and days whose
  bar is known to be unreliable (below). Callers fail loudly on it: an
  UNKNOWN day with no bar by the deadline counts as missed, and is never
  taken to be a holiday.

Markets and the evidence for each mapping. Each Yahoo exchange code below
was checked against ``exchange_calendars`` 4.13.4 on Yahoo's daily bars from
2025-01-02 to 2026-12-11, and the FX, futures, Indian and ^VIX notes on bars
from 2015-01-02. A bar on a closed day or a session with no bar is a data
fault for the provider's bar checks (R7-0b), not a calendar error:

* ``US``, XNYS: NMS, NYQ, PCX, NGM, NCM, ASE, BTS and PNK equities and ETFs,
  NAS mutual funds, and the SNP, DJI, NIM and CXI indices. NASDAQ follows the
  NYSE calendar, and the library has no XNAS. ^VIX (CXI) is dated in Chicago
  time, so its bar can arrive an hour after the run window opens, and it has
  bars on three US holidays in 2026 (none from 2015 to 2025).
* ``INDIA``, XBOM: NSE (NSI) and BSE. XBOM matched NSE's own 2026 holiday
  list exactly, and its 2027 holidays, which 4.13.5 added from BSE's notice of
  2026-12-22, are the ten weekday ones of NSE's circular CMTR78111 of the same
  day. They end at 2027-12-31, and later dates are UNKNOWN until the library
  or a reviewed year (``REVIEWED_YEARS``) covers them.
  XBOM counts each Diwali Muhurat session (about an hour of trading on a day
  NSE lists as a holiday) as closed. Yahoo has bars with volume for every
  weekday one from 2017 to 2025, and for RELIANCE.NS on the 2019 and 2020
  weekend ones.
* ``LSE``, XLON: LSE equities and FGI (FTSE) indices.
* ``XETRA``, XETR: GER (Xetra), plus the FRA (Frankfurt) and MUN (Munich)
  floors, whose bars fell on the same sessions. Those floors trade later
  than Xetra's 17:30 close, so Xetra's close is the earlier of the two.
* ``TSE``, XTKS: JPX equities and the OSA Nikkei 225 index.
* ``HKEX``, XHKG: HKG.
* ``ASX``, XASX: ASX.
* ``TSX``, XTSE: TOR equities, TSI indices and VAN (TSX Venture).
* ``CRYPTO``: every UTC day, which matched each day from 2025-01-02 to
  2026-12-12.
* ``FX``: weekdays, on London days, the time zone Yahoo dates FX bars in.
  25 December and 1 January are UNKNOWN: EURUSD, GBPUSD, USDJPY and USDINR
  had bars on them up to 2024 and have none from 2025.
* ``US_FUTURES``: CME, CBT, NYM, CMX and NYB (ICE Futures U.S.) futures.
  Yahoo's continuous-futures bars fall on XNYS sessions, not on CMES ones:
  CMES lists most US holidays as 13:00 sessions, and from 2015 to 2026 Yahoo
  has bars on two of them only, 2023-11-23 (ES, GC and ZN) and 2025-07-04
  (zero volume). The XNYS ad hoc closures are UNKNOWN: on the 2025-01-09 day
  of mourning, futures traded and Yahoo has bars.

Any other exchange code has no market (``market_for`` returns None).

Close times (``close_utc``) are the market's nominal close of a session. The
runtime's deadline is the close of the fill session (``run_window``):

* exchange markets use the library's scheduled close, including early closes;
* CRYPTO and FX use the end of the day in their time zone;
* US_FUTURES use 11:30 New York on every session, early closes included.
  Futures settle at product-specific times. The earliest found is ICE Futures
  U.S. cocoa, at 11:48 to 11:50 New York (ICE "Daily Settlement Windows by
  Contract", February 2026), and ICE's holiday notices keep the softs'
  settlement windows on early-close days. CME products were not checked
  product by product.

Calendars are built lazily: each library calendar once per process and year,
and each market's view of it once per day. Every function takes an optional
``today`` so that tests are deterministic. An exchange calendar
answers from ``CALENDAR_START`` (or the library's first session, if later)
to its last session within a year past ``today``, or within the library's
last recorded year, if that comes first. The CRYPTO and FX rules have no
end.
"""
from __future__ import annotations

import datetime as dt
import functools
from dataclasses import dataclass
from enum import Enum
from typing import Mapping
from zoneinfo import ZoneInfo

import numpy as np

UTC = dt.timezone.utc
CALENDAR_START = dt.date(1990, 1, 2)
# How far past today an exchange calendar is trusted. The library's own
# default end is also a year ahead: exchanges announce holidays about a year
# in advance.
HORIZON_DAYS = 366
# The longest run of closed days next_session and previous_session look
# through before giving up.
MAX_GAP_DAYS = 31


class Status(str, Enum):
    SESSION = "session"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class CalendarUnknown(LookupError):
    """A range contains a day no calendar here can answer."""


@dataclass(frozen=True)
class ReviewedYear:
    """One year of sessions added by a reviewed change, for a market whose
    library calendar has not yet recorded the year. Sessions are the weekdays
    not listed in ``holidays``, and each closes at ``close`` local time.
    ``source`` cites the exchange's own announcement, such as an NSE
    circular."""
    holidays: frozenset[dt.date]
    close: dt.time
    source: str


# market -> year -> reviewed sessions. Empty until an exchange publishes a
# year the library lacks. Each entry is a reviewed change that cites the
# exchange's announcement. A year the library covers is answered by the
# library, so an entry is removed once a library release records its year.
REVIEWED_YEARS: dict[str, dict[int, ReviewedYear]] = {}


@dataclass(frozen=True)
class _Exchange:
    code: str                      # the exchange_calendars calendar name
    adhoc_unknown: bool = False
    close: dt.time | None = None   # replaces the library's close, local time


@dataclass(frozen=True)
class _Daily:
    weekdays_only: bool
    unknown_dates: tuple[tuple[int, int], ...] = ()   # (month, day) every year


@dataclass(frozen=True)
class _Spec:
    name: str
    timezone: str
    rule: _Exchange | _Daily


MARKETS: Mapping[str, _Spec] = {
    "US": _Spec("US (NYSE, NASDAQ)", "America/New_York", _Exchange("XNYS")),
    "INDIA": _Spec("NSE and BSE", "Asia/Kolkata", _Exchange("XBOM")),
    "LSE": _Spec("London Stock Exchange", "Europe/London", _Exchange("XLON")),
    "XETRA": _Spec("XETRA", "Europe/Berlin", _Exchange("XETR")),
    "TSE": _Spec("Tokyo Stock Exchange", "Asia/Tokyo", _Exchange("XTKS")),
    "HKEX": _Spec("Hong Kong Exchanges", "Asia/Hong_Kong", _Exchange("XHKG")),
    "ASX": _Spec("Australian Securities Exchange", "Australia/Sydney", _Exchange("XASX")),
    "TSX": _Spec("Toronto Stock Exchange", "America/Toronto", _Exchange("XTSE")),
    "CRYPTO": _Spec("Crypto (UTC days)", "UTC", _Daily(weekdays_only=False)),
    "FX": _Spec("FX (London days)", "Europe/London",
                _Daily(weekdays_only=True, unknown_dates=((12, 25), (1, 1)))),
    "US_FUTURES": _Spec("US futures", "America/New_York",
                        _Exchange("XNYS", adhoc_unknown=True, close=dt.time(11, 30))),
}

# Yahoo exchangeName -> market, for equities, ETFs, funds and indices. Only
# codes checked against the calendar are listed (module docstring).
_EXCHANGES = {
    **dict.fromkeys(("NMS", "NYQ", "PCX", "NGM", "NCM", "ASE", "BTS", "PNK", "NAS",
                     "SNP", "DJI", "NIM", "CXI"), "US"),
    **dict.fromkeys(("NSI", "BSE"), "INDIA"),
    **dict.fromkeys(("LSE", "FGI"), "LSE"),
    **dict.fromkeys(("GER", "FRA", "MUN"), "XETRA"),
    **dict.fromkeys(("JPX", "OSA"), "TSE"),
    "HKG": "HKEX",
    "ASX": "ASX",
    **dict.fromkeys(("TOR", "TSI", "VAN"), "TSX"),
}
_FUTURES_EXCHANGES = frozenset(("CME", "CBT", "NYM", "CMX", "NYB"))
_LISTED_TYPES = frozenset(("equity", "etf", "fund", "index"))


def market_for(instrument_type: str, exchange: str | None) -> str | None:
    """The market of an instrument, from the ``instruments`` row's type and
    Yahoo exchange code, or None if no calendar here covers it."""
    if instrument_type == "crypto":
        return "CRYPTO"
    if instrument_type == "fx":
        return "FX"
    if instrument_type == "future":
        return "US_FUTURES" if exchange in _FUTURES_EXCHANGES else None
    if instrument_type in _LISTED_TYPES:
        return _EXCHANGES.get(exchange or "")
    return None


def library_version() -> str:
    import exchange_calendars

    return f"exchange_calendars {exchange_calendars.__version__}"


def calendar(market: str, today: dt.date | None = None) -> "MarketCalendar":
    """The calendar of ``market`` (a key of MARKETS), trusted up to a year
    past ``today`` (default: today's UTC date)."""
    if market not in MARKETS:
        raise KeyError(f"unknown market {market!r}")
    return _calendar(market, today or dt.datetime.now(UTC).date())


@functools.lru_cache(maxsize=64)
def _calendar(market: str, today: dt.date) -> "MarketCalendar":
    return MarketCalendar(market, today)


@dataclass(frozen=True)
class _Library:
    """One library calendar, with its sessions as a sorted day array."""
    calendar: object                # an exchange_calendars ExchangeCalendar
    days: np.ndarray                # session dates, datetime64[D], ascending
    adhoc: frozenset[dt.date]       # the library's ad hoc closures


@functools.lru_cache(maxsize=None)
def _bounds(code: str) -> tuple[dt.date | None, dt.date | None]:
    """The first and last dates the library can build ``code`` for (None:
    no bound). Reading them builds the library's default calendar once."""
    import exchange_calendars as xcals
    import pandas as pd

    kind = type(xcals.get_calendar(code))

    def bound(value) -> dt.date | None:
        return None if value is None or pd.isna(value) else pd.Timestamp(value).date()

    return bound(kind.bound_min()), bound(kind.bound_max())


# Libraries are built for whole years (``_build``), so one per code and year
# is alive: 16 covers every code across a year end.
@functools.lru_cache(maxsize=16)
def _library(code: str, start: dt.date, end: dt.date) -> _Library:
    import exchange_calendars as xcals

    cal = xcals.get_calendar(code, start=start.isoformat(), end=end.isoformat())
    days = cal.sessions.values.astype("datetime64[D]")
    return _Library(cal, days, frozenset(_dates(cal.adhoc_holidays)))


class MarketCalendar:
    def __init__(self, market: str, today: dt.date):
        spec = MARKETS[market]
        self.market = market
        self.name = spec.name
        self.timezone = spec.timezone
        self._zone = ZoneInfo(spec.timezone)
        self._rule = spec.rule
        self._reviewed = REVIEWED_YEARS.get(market, {})
        if isinstance(self._rule, _Exchange):
            self._library, self._first, self._last = _build(self._rule.code, today)
            self._cal = self._library.calendar
            self._adhoc = self._library.adhoc if self._rule.adhoc_unknown else frozenset()
            self.source = f"{library_version()} {self._rule.code}"
        else:
            self._library, self._cal, self._first, self._last = None, None, CALENDAR_START, None
            self._adhoc = frozenset()
            self.source = "rule: weekdays" if self._rule.weekdays_only else "rule: every day"

    # -- statuses -----------------------------------------------------------

    def coverage(self) -> tuple[dt.date, dt.date | None]:
        """The first and last dates the library or rule answers (None: no
        end). Reviewed years extend the end (``status``)."""
        return self._first, self._last

    def status(self, day: dt.date) -> Status:
        if not isinstance(day, dt.date) or isinstance(day, dt.datetime):
            raise TypeError("day must be a date")
        if day < self._first:
            return Status.UNKNOWN
        if isinstance(self._rule, _Daily):
            if self._rule.weekdays_only and day.weekday() >= 5:
                return Status.CLOSED
            if (day.month, day.day) in self._rule.unknown_dates:
                return Status.UNKNOWN
            return Status.SESSION
        if day > self._last:
            reviewed = self._reviewed.get(day.year)
            if reviewed is None:
                return Status.UNKNOWN
            closed = day.weekday() >= 5 or day in reviewed.holidays
            return Status.CLOSED if closed else Status.SESSION
        if day in self._adhoc:
            return Status.UNKNOWN
        days, wanted = self._library.days, np.datetime64(day, "D")
        i = int(np.searchsorted(days, wanted))
        return Status.SESSION if i < len(days) and days[i] == wanted else Status.CLOSED

    def next_session(self, day: dt.date) -> dt.date | None:
        """The first session after ``day``, or None if an UNKNOWN day comes
        first (or no session falls within MAX_GAP_DAYS)."""
        return self._step(day, 1)

    def previous_session(self, day: dt.date) -> dt.date | None:
        """The last session before ``day``, on the same terms."""
        return self._step(day, -1)

    def _step(self, day: dt.date, direction: int) -> dt.date | None:
        for offset in range(1, MAX_GAP_DAYS + 1):
            candidate = day + dt.timedelta(days=direction * offset)
            status = self.status(candidate)
            if status is Status.SESSION:
                return candidate
            if status is Status.UNKNOWN:
                return None
        return None

    def statuses(self, start: dt.date, end: dt.date) -> dict[dt.date, Status]:
        """The status of every day from ``start`` to ``end``, both
        inclusive, in date order. Unlike ``sessions`` it never raises for an
        UNKNOWN day, so a check over a long history can treat each day on its
        own."""
        if start > end:
            raise ValueError("start must not be after end")
        days = (start + dt.timedelta(days=n) for n in range((end - start).days + 1))
        return {day: self.status(day) for day in days}

    def sessions(self, start: dt.date, end: dt.date) -> tuple[dt.date, ...]:
        """The sessions from ``start`` to ``end``, both inclusive. Raises
        CalendarUnknown if any day in the range is UNKNOWN."""
        out = []
        for day, status in self.statuses(start, end).items():
            if status is Status.UNKNOWN:
                raise CalendarUnknown(f"{self.market} cannot answer for {day.isoformat()}")
            if status is Status.SESSION:
                out.append(day)
        return tuple(out)

    # -- times --------------------------------------------------------------

    def close_utc(self, session: dt.date) -> dt.datetime:
        """The nominal close of ``session`` (module docstring), in UTC."""
        if self.status(session) is not Status.SESSION:
            raise ValueError(f"{session.isoformat()} is not a {self.market} session")
        if isinstance(self._rule, _Daily):
            return self._local_midnight_after(session)
        if self._rule.close is not None:
            return self._local(session, self._rule.close)
        if session > self._last:
            return self._local(session, self._reviewed[session.year].close)
        return self._cal.session_close(session.isoformat()).to_pydatetime().astimezone(UTC)

    def run_window(self, as_of: dt.date) -> tuple[dt.datetime, dt.datetime] | None:
        """When the runtime may act on the bar of session ``as_of``, in UTC:
        from local midnight after it (the provider keeps no bar dated on or
        after its retrieval day in the exchange's time zone) to the close of
        the next session, the fill session. None if ``as_of`` is not a
        session or the next session is not known.

        FX: provisional. How Yahoo dates an FX bar is not settled. Measured
        on 2026-12-14, a bar dated D opens near its close and both are near
        00:00 London on D, while its high and low span the whole of D. That
        does not decide whether the close is D's or the day before's. The bar
        checks (bar_checks) do not depend on it; this window does, and is
        settled before the runtime trades FX (an R7 follow-up)."""
        if self.status(as_of) is not Status.SESSION:
            return None
        fill = self.next_session(as_of)
        if fill is None:
            return None
        return self._local_midnight_after(as_of), self.close_utc(fill)

    def _local(self, day: dt.date, at: dt.time) -> dt.datetime:
        return dt.datetime.combine(day, at, tzinfo=self._zone).astimezone(UTC)

    def _local_midnight_after(self, day: dt.date) -> dt.datetime:
        return self._local(day + dt.timedelta(days=1), dt.time(0, 0))


def _build(code: str, today: dt.date) -> tuple[_Library, dt.date, dt.date]:
    """The library calendar of ``code``, with the first and last sessions it
    answers for: from CALENDAR_START to a year past ``today``, inside the
    dates the library can build. The library calendar itself runs to the end
    of that year, so a long-running process builds a new one once a year,
    not every day."""
    low, high = _bounds(code)
    start = CALENDAR_START if low is None else max(CALENDAR_START, low)
    horizon = today + dt.timedelta(days=HORIZON_DAYS)
    end = dt.date(horizon.year, 12, 31)
    if high is not None:
        horizon, end = min(horizon, high), min(end, high)
    library = _library(code, start, end)
    last = int(np.searchsorted(library.days, np.datetime64(horizon, "D"), side="right")) - 1
    return library, library.days[0].item(), library.days[last].item()


def _dates(timestamps) -> list[dt.date]:
    import pandas as pd

    return [pd.Timestamp(t).date() for t in timestamps]
