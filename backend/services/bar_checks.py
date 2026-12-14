# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — a provider's daily bars checked against the market calendar.

The calendars (market_calendars) say which days each market trades. Checked
against them, Yahoo's daily bars have three kinds of fault. Measured through
YahooProvider.snapshot with yfinance 1.5.1 on 2026-12-14, on bars from
2015-01-01:

* Phantom bars. On a day the market was closed, Yahoo sometimes serves a bar
  whose open, high, low and close all equal the previous close, with zero
  volume: RELIANCE.NS, TCS.NS and HDFCBANK.NS on NSE's 2026-01-15 holiday,
  and 0700.HK on the typhoon closures of 2016-08-02, 2016-10-21 and
  2017-08-23. Nothing traded; the bar repeats the last price.
* Real bars on closed days, whose prices moved: NSE's Diwali Muhurat
  sessions (about an hour of trading on a day the exchange lists as a
  holiday; bars with volume every year from 2017 to 2025), ES=F, GC=F and
  ZN=F on 2023-11-23 (with volume) and 2025-07-04 (zero volume), and ^VIX
  on three US holidays in 2026 (zero volume).
* Missing sessions. VOD.L has no bar for 2026-07-30. NSE stocks have none
  for 2019-02-13, 2019-03-29 and the Saturday special session of
  2024-01-20, and ^NSEI misses five more days. EURUSD=X misses five days and
  ES=F two.

The rules, version ``RULES``, which every checked symbol records:

* A bar on a CLOSED day is dropped if it is a phantom: zero volume, and open,
  high, low and close all equal to the close of the bar served before it.
  Its finding, ``phantom_bar_dropped``, keeps the values as served. Any other
  bar on a CLOSED day is kept and found as ``closed_day_bar``. The first bar
  has no bar before it and is never dropped, and a missing value never
  matches, so FX bars (Yahoo has no FX volume) are never dropped.
* A SESSION day between a symbol's first and last bar with no bar is a
  ``missing_session``. Days before the first bar or after the last are not:
  most .BO listings start at 2026-11-13 although BSE traded before, and on
  2026-12-14 BTC-USD's daily bars lacked 2026-12-13 although its hourly bars
  had it. Neither is a hole inside the data a result reads.
* A bar on an UNKNOWN day, one the calendar cannot answer (India after 2026,
  a US futures ad hoc closure, 25 December or 1 January in FX), is kept and
  found as ``unknown_day_bar``: nothing here can say whether it is real.
* Zero volume on a session is not a fault. Mutual funds publish a NAV with
  no volume (VFIAX on every session), and 0700.HK's half-day bars of
  2025-12-24, 2025-12-31 and 2026-02-16 have zero volume and prices that
  moved.
* A symbol whose exchange has no market here (market_calendars.market_for)
  is not checked: its ``bar_checks`` row has no market.

The checks run when a snapshot is taken, and the dataset stores what they
found (dataset_format.BAR_CHECKS_V1 and BAR_FINDINGS_V1), so a dataset reads
the same forever, whatever later calendars say. A dataset stored before the
checks existed has neither table, and market_data reports the symbols it
supplied as unchecked.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from . import market_calendars
from .market_calendars import Status

RULES = "qs-bar-checks-v1"

MISSING_SESSION = "missing_session"
CLOSED_DAY_BAR = "closed_day_bar"
PHANTOM_BAR_DROPPED = "phantom_bar_dropped"
UNKNOWN_DAY_BAR = "unknown_day_bar"
FINDINGS = (MISSING_SESSION, CLOSED_DAY_BAR, PHANTOM_BAR_DROPPED, UNKNOWN_DAY_BAR)

_VALUES = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class Checked:
    """One symbol's checked bars. ``keep`` marks, in the order the bars were
    given, those to store; ``checks`` and ``findings`` are the symbol's rows
    of BAR_CHECKS_V1 and BAR_FINDINGS_V1, as columns."""
    keep: np.ndarray
    checks: dict
    findings: dict


def check(symbol: str, instrument_type: str, exchange: str, sessions: np.ndarray,
          bars: Mapping[str, Sequence], today: dt.date) -> Checked:
    """Check ``symbol``'s daily bars against its market's calendar as known
    on ``today``. ``sessions`` (datetime64[D]) are the bars' days, each once,
    and ``bars`` holds their open, high, low, close and volume, None or NaN
    where missing."""
    n = len(sessions)
    keep = np.ones(n, dtype=bool)
    findings = {"symbol": [], "session_date": [], "finding": [], **{name: [] for name in _VALUES}}
    market = market_calendars.market_for(instrument_type, exchange)
    if market is None or n == 0:
        return Checked(keep, _checks_row(symbol, None, None), findings)
    cal = market_calendars.calendar(market, today)

    def found(day: dt.date, finding: str, values: tuple = (None,) * len(_VALUES)) -> None:
        findings["symbol"].append(symbol)
        findings["session_date"].append(day)
        findings["finding"].append(finding)
        for name, value in zip(_VALUES, values):
            findings[name].append(value)

    order = np.argsort(sessions, kind="stable")
    days = np.asarray(sessions).astype("datetime64[D]")[order].tolist()
    values = {name: np.array([np.nan if v is None else float(v) for v in bars[name]], dtype=float)[order]
              for name in _VALUES}
    statuses = cal.statuses(days[0], days[-1])
    present = set()
    for i, day in enumerate(days):
        status = statuses[day]
        o, h, l, c, v = (float(values[name][i]) for name in _VALUES)
        if status is Status.CLOSED:
            # The bar served before, kept or not: two phantoms in a row
            # (a closure of two days) repeat the same close.
            if i > 0 and v == 0.0 and o == h == l == c == float(values["close"][i - 1]):
                keep[order[i]] = False
                found(day, PHANTOM_BAR_DROPPED, (o, h, l, c, v))
                continue
            found(day, CLOSED_DAY_BAR)
        elif status is Status.UNKNOWN:
            found(day, UNKNOWN_DAY_BAR)
        present.add(day)
    # statuses spans the first bar to the last, so a session missing here
    # lies between two bars the provider served.
    for day, status in statuses.items():
        if status is Status.SESSION and day not in present:
            found(day, MISSING_SESSION)
    return Checked(keep, _checks_row(symbol, market, cal.source), findings)


def _checks_row(symbol: str, market: str | None, source: str | None) -> dict:
    return {"symbol": [symbol], "market": [market], "calendar": [source], "rules": [RULES]}
