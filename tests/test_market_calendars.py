# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Market calendars (backend/services/market_calendars.py).

Every call pins ``today`` so the horizon and the coverage are deterministic.
"""
from __future__ import annotations

import datetime as dt

import pytest

from backend.services import market_calendars as mc
from backend.services.market_calendars import CalendarUnknown, Status

TODAY = dt.date(2026, 12, 14)
UTC = dt.timezone.utc
D = dt.date


def cal(market: str, today: dt.date = TODAY) -> mc.MarketCalendar:
    return mc.calendar(market, today=today)


def utc(*args) -> dt.datetime:
    return dt.datetime(*args, tzinfo=UTC)


# -- markets and their mapping ----------------------------------------------

@pytest.mark.parametrize("market", sorted(mc.MARKETS))
def test_every_market_builds_and_answers_a_recent_weekday(market):
    c = cal(market)
    assert c.market == market
    assert c.status(D(2026, 12, 9)) is Status.SESSION  # an ordinary Wednesday
    first, last = c.coverage()
    assert first <= D(2026, 1, 2)
    assert last is None or last >= D(2026, 12, 31)


def test_unknown_market_is_refused():
    with pytest.raises(KeyError):
        mc.calendar("NOWHERE", today=TODAY)


@pytest.mark.parametrize("exchange,market", [
    ("NMS", "US"), ("NYQ", "US"), ("PCX", "US"), ("NGM", "US"), ("NCM", "US"),
    ("ASE", "US"), ("BTS", "US"), ("PNK", "US"), ("NAS", "US"), ("SNP", "US"),
    ("DJI", "US"), ("NIM", "US"), ("CXI", "US"),
    ("NSI", "INDIA"), ("BSE", "INDIA"),
    ("LSE", "LSE"), ("FGI", "LSE"),
    ("GER", "XETRA"), ("FRA", "XETRA"), ("MUN", "XETRA"),
    ("JPX", "TSE"), ("OSA", "TSE"),
    ("HKG", "HKEX"), ("ASX", "ASX"),
    ("TOR", "TSX"), ("TSI", "TSX"), ("VAN", "TSX"),
])
@pytest.mark.parametrize("instrument_type", ["equity", "etf", "fund", "index"])
def test_listed_exchange_codes_map_to_their_market(instrument_type, exchange, market):
    assert mc.market_for(instrument_type, exchange) == market


@pytest.mark.parametrize("instrument_type,exchange,market", [
    ("crypto", None, "CRYPTO"),
    ("crypto", "CCC", "CRYPTO"),
    ("fx", "CCY", "FX"),
    ("future", "CME", "US_FUTURES"),
    ("future", "CBT", "US_FUTURES"),
    ("future", "NYM", "US_FUTURES"),
    ("future", "CMX", "US_FUTURES"),
    ("future", "NYB", "US_FUTURES"),
    # no calendar here covers these
    ("future", "EUX", None),
    ("future", None, None),
    ("equity", "XYZ", None),
    ("equity", None, None),
    ("equity", "CME", None),
    ("option", "NMS", None),
    ("bond", "NYQ", None),
])
def test_market_for_other_types_and_unknown_codes(instrument_type, exchange, market):
    assert mc.market_for(instrument_type, exchange) == market


def test_source_names_the_library_and_its_version():
    import exchange_calendars

    assert cal("US").source == f"exchange_calendars {exchange_calendars.__version__} XNYS"
    assert cal("INDIA").source.endswith(" XBOM")
    assert cal("CRYPTO").source == "rule: every day"
    assert cal("FX").source == "rule: weekdays"


# -- statuses -----------------------------------------------------------------

def test_status_refuses_datetimes_and_other_types():
    for market in ("US", "CRYPTO"):
        c = cal(market)
        with pytest.raises(TypeError, match="day must be a date"):
            c.status(dt.datetime(2026, 12, 9, 12, 0))
        with pytest.raises(TypeError, match="day must be a date"):
            c.status("2026-12-09")


def test_weekends_and_holidays_are_closed_on_exchanges():
    us = cal("US")
    assert us.status(D(2026, 12, 12)) is Status.CLOSED     # Saturday
    assert us.status(D(2026, 12, 25)) is Status.CLOSED     # Christmas
    assert us.status(D(2026, 11, 26)) is Status.CLOSED     # Thanksgiving
    assert us.status(D(2026, 11, 27)) is Status.SESSION    # early close, still a session


def test_india_2026_holiday_list_including_the_one_off_closure():
    india = cal("INDIA")
    # 2026-01-15: the one-off closure that Yahoo shows as a flat
    # zero-volume bar on NSE.
    assert india.status(D(2026, 1, 15)) is Status.CLOSED
    assert india.status(D(2026, 1, 26)) is Status.CLOSED  # Republic Day
    assert india.status(D(2026, 12, 31)) is Status.SESSION


def test_india_2027_holiday_list():
    """The ten weekday holidays of NSE's circular CMTR78111 (2026-12-22), and
    no other weekday, up to the horizon of 2027-12-15."""
    india = cal("INDIA")
    weekdays = [day for day in (D(2027, 1, 1) + dt.timedelta(days=n) for n in range(349)) if day.weekday() < 5]
    assert weekdays[-1] == D(2027, 12, 15)
    assert [day for day in weekdays if india.status(day) is not Status.SESSION] == [
        D(2027, 1, 26), D(2027, 3, 10), D(2027, 3, 22), D(2027, 3, 26), D(2027, 4, 14), D(2027, 4, 15), D(2027, 4, 19),
        D(2027, 5, 17), D(2027, 6, 16), D(2027, 10, 29)]
    assert {india.status(D(2027, 1, 26)), india.status(D(2027, 10, 29))} == {Status.CLOSED}
    # A session of 2026 whose fill falls in 2027 has its window.
    assert india.run_window(D(2026, 12, 31)) == (utc(2026, 12, 31, 18, 30), utc(2027, 1, 1, 10, 0))


def xbom_end() -> dt.date:
    """The last date XBOM records holidays for. exchange_calendars 4.13.5
    ends it at 2027-12-31; a later release that records NSE's next list
    moves it, so the India tests are relative to it."""
    high = mc._bounds("XBOM")[1]
    assert high is not None and high.month == 12 and high.day == 31
    return high


def india_cal(today: dt.date | None = None) -> mc.MarketCalendar:
    # "today" just before XBOM's end, so the horizon never cuts first.
    return cal("INDIA", today or xbom_end() - dt.timedelta(days=17))


def test_india_is_unknown_past_the_libraries_last_recorded_year():
    end = xbom_end()
    c = india_cal()
    assert c.coverage()[1] == end
    after = end + dt.timedelta(days=1)
    assert c.status(after) is Status.UNKNOWN
    saturday = after + dt.timedelta(days=(5 - after.weekday()) % 7)
    assert c.status(saturday) is Status.UNKNOWN            # even a Saturday
    last = c.previous_session(after)
    assert last is not None and end - last < dt.timedelta(days=7)
    assert c.next_session(last) is None
    assert c.run_window(last) is None
    with pytest.raises(CalendarUnknown):
        c.sessions(end - dt.timedelta(days=3), end + dt.timedelta(days=5))


def test_exchange_dates_past_the_horizon_are_unknown_even_if_the_library_has_them():
    us = cal("US")
    last = us.coverage()[1]
    assert last <= TODAY + dt.timedelta(days=mc.HORIZON_DAYS)
    assert last == D(2027, 12, 15)
    assert us.status(D(2027, 12, 15)) is Status.SESSION
    assert us.status(D(2027, 12, 16)) is Status.UNKNOWN   # a Thursday the library knows
    # A later "today" moves the horizon: the same day is then answered.
    assert cal("US", today=D(2027, 1, 4)).status(D(2027, 12, 16)) is Status.SESSION


def test_dates_before_coverage_are_unknown():
    assert cal("US").status(D(1989, 12, 29)) is Status.UNKNOWN
    assert cal("CRYPTO").status(D(1989, 12, 31)) is Status.UNKNOWN
    tse_first = cal("TSE").coverage()[0]
    assert tse_first > mc.CALENDAR_START       # the library starts later
    assert cal("TSE").status(tse_first - dt.timedelta(days=1)) is Status.UNKNOWN


def test_ad_hoc_closures_are_closed_for_stocks_but_unknown_for_futures():
    # 2025-01-09: national day of mourning. NYSE closed; futures traded.
    assert cal("US").status(D(2025, 1, 9)) is Status.CLOSED
    assert cal("US_FUTURES").status(D(2025, 1, 9)) is Status.UNKNOWN
    assert cal("US_FUTURES").status(D(2025, 12, 25)) is Status.CLOSED


def test_crypto_trades_every_utc_day():
    crypto = cal("CRYPTO")
    for day in (D(2026, 12, 12), D(2026, 12, 13), D(2026, 12, 25), D(2026, 1, 1), D(2040, 6, 1)):
        assert crypto.status(day) is Status.SESSION
    assert crypto.coverage()[1] is None


def test_fx_weekdays_with_christmas_and_new_year_unknown():
    fx = cal("FX")
    assert fx.status(D(2026, 12, 12)) is Status.CLOSED     # Saturday
    assert fx.status(D(2026, 12, 24)) is Status.SESSION
    assert fx.status(D(2026, 12, 25)) is Status.UNKNOWN
    assert fx.status(D(2027, 1, 1)) is Status.UNKNOWN
    assert fx.status(D(2027, 12, 25)) is Status.CLOSED     # a Saturday stays closed
    assert fx.status(D(2026, 12, 28)) is Status.SESSION


# -- navigation ---------------------------------------------------------------

def test_next_and_previous_session_skip_weekends_and_holidays():
    us = cal("US")
    assert us.next_session(D(2026, 12, 11)) == D(2026, 12, 14)
    assert us.previous_session(D(2026, 12, 14)) == D(2026, 12, 11)
    assert us.next_session(D(2026, 12, 24)) == D(2026, 12, 28)
    assert us.previous_session(D(2026, 11, 27)) == D(2026, 11, 25)


def test_navigation_stops_at_an_unknown_day():
    fx = cal("FX")
    assert fx.next_session(D(2026, 12, 24)) is None       # 25 Dec is UNKNOWN
    assert fx.previous_session(D(2027, 1, 4)) is None     # 1 Jan is UNKNOWN
    fut = cal("US_FUTURES")
    assert fut.next_session(D(2025, 1, 8)) is None


def test_navigation_gives_up_after_max_gap_days(monkeypatch):
    us = cal("US")
    monkeypatch.setattr(mc, "MAX_GAP_DAYS", 2)
    assert us.next_session(D(2026, 12, 11)) is None        # Monday is 3 days on
    assert us.previous_session(D(2026, 12, 14)) is None
    assert us.next_session(D(2026, 12, 10)) == D(2026, 12, 11)
    monkeypatch.setattr(mc, "MAX_GAP_DAYS", 3)
    assert us.next_session(D(2026, 12, 11)) == D(2026, 12, 14)
    assert us.previous_session(D(2026, 12, 14)) == D(2026, 12, 11)


def test_statuses_and_sessions():
    us = cal("US")
    got = us.statuses(D(2026, 12, 24), D(2026, 12, 28))
    assert list(got) == [D(2026, 12, 24), D(2026, 12, 25), D(2026, 12, 26),
                         D(2026, 12, 27), D(2026, 12, 28)]
    assert [s.value for s in got.values()] == ["session", "closed", "closed", "closed", "session"]
    assert us.sessions(D(2026, 12, 24), D(2026, 12, 28)) == (D(2026, 12, 24), D(2026, 12, 28))
    assert us.sessions(D(2026, 12, 25), D(2026, 12, 25)) == ()
    with pytest.raises(ValueError):
        us.statuses(D(2026, 12, 2), D(2026, 12, 1))
    # statuses never raises on UNKNOWN; sessions does.
    end = xbom_end()
    after = end + dt.timedelta(days=1)
    assert india_cal().statuses(end, after)[after] is Status.UNKNOWN


def test_sessions_match_the_library_over_a_full_year():
    import exchange_calendars as xcals

    lib = xcals.get_calendar("XLON", start="2025-01-01", end="2025-12-31")
    expected = tuple(ts.date() for ts in lib.sessions)
    assert cal("LSE").sessions(D(2025, 1, 1), D(2025, 12, 31)) == expected


# -- times ----------------------------------------------------------------------

@pytest.mark.parametrize("market,session,close", [
    ("US", D(2026, 12, 14), utc(2026, 12, 14, 21, 0)),     # 16:00 New York, EST
    ("US", D(2026, 7, 14), utc(2026, 7, 14, 20, 0)),       # EDT
    ("US", D(2026, 11, 27), utc(2026, 11, 27, 18, 0)),     # early close 13:00
    ("INDIA", D(2026, 12, 14), utc(2026, 12, 14, 10, 0)),  # 15:30 Kolkata
    ("LSE", D(2026, 12, 14), utc(2026, 12, 14, 16, 30)),
    ("LSE", D(2026, 12, 24), utc(2026, 12, 24, 12, 30)),   # early close
    ("XETRA", D(2026, 12, 14), utc(2026, 12, 14, 16, 30)), # 17:30 Berlin
    ("TSE", D(2026, 12, 14), utc(2026, 12, 14, 6, 30)),    # 15:30 Tokyo
    ("HKEX", D(2026, 12, 14), utc(2026, 12, 14, 8, 0)),
    ("ASX", D(2026, 12, 14), utc(2026, 12, 14, 5, 0)),     # 16:00 Sydney, AEDT
    ("TSX", D(2026, 12, 14), utc(2026, 12, 14, 21, 0)),
    ("CRYPTO", D(2026, 12, 13), utc(2026, 12, 14, 0, 0)),
    ("FX", D(2026, 7, 14), utc(2026, 7, 14, 23, 0)),       # midnight London, BST
    ("FX", D(2026, 12, 14), utc(2026, 12, 15, 0, 0)),
])
def test_close_utc(market, session, close):
    assert cal(market).close_utc(session) == close


@pytest.mark.parametrize("session,close", [
    (D(2026, 3, 6), utc(2026, 3, 6, 16, 30)),    # before the March DST change
    (D(2026, 3, 9), utc(2026, 3, 9, 15, 30)),    # after it
    (D(2026, 10, 30), utc(2026, 10, 30, 15, 30)),
    (D(2026, 11, 2), utc(2026, 11, 2, 16, 30)),  # after the November change
    (D(2026, 11, 27), utc(2026, 11, 27, 16, 30)),  # stock early close: futures keep 11:30
])
def test_futures_close_at_11_30_new_york_on_every_session(session, close):
    assert cal("US_FUTURES").close_utc(session) == close


def test_close_utc_refuses_a_non_session():
    with pytest.raises(ValueError):
        cal("US").close_utc(D(2026, 12, 25))
    with pytest.raises(ValueError):
        india_cal().close_utc(xbom_end() + dt.timedelta(days=15))


def test_run_window_opens_at_local_midnight_and_ends_at_the_fill_close():
    # Friday's bar: from midnight New York into Saturday, to Monday's close.
    assert cal("US").run_window(D(2026, 12, 11)) == (utc(2026, 12, 12, 5, 0), utc(2026, 12, 14, 21, 0))
    assert cal("INDIA").run_window(D(2026, 12, 11)) == (utc(2026, 12, 11, 18, 30), utc(2026, 12, 14, 10, 0))
    assert cal("CRYPTO").run_window(D(2026, 12, 12)) == (utc(2026, 12, 13, 0, 0), utc(2026, 12, 14, 0, 0))
    # Wednesday before Thanksgiving: the fill session is the early-close Friday.
    assert cal("US").run_window(D(2026, 11, 25)) == (utc(2026, 11, 26, 5, 0), utc(2026, 11, 27, 18, 0))


def test_run_window_is_none_for_a_non_session_or_an_unknown_fill():
    assert cal("US").run_window(D(2026, 12, 12)) is None
    assert cal("FX").run_window(D(2026, 12, 24)) is None


# -- reviewed years -----------------------------------------------------------

def test_no_reviewed_year_overlaps_its_library_coverage():
    for market, years in mc.REVIEWED_YEARS.items():
        rule = mc.MARKETS[market].rule
        assert isinstance(rule, mc._Exchange), market
        _, high = mc._bounds(rule.code)
        for year in years:
            assert high is None or year > high.year, (market, year)


def test_a_reviewed_year_answers_past_the_library(monkeypatch):
    year = xbom_end().year + 1
    january = [D(year, 1, n) for n in range(1, 32)]
    weekdays = [d for d in january if d.weekday() < 5]
    holiday = weekdays[1]
    first_session = weekdays[0]
    saturday = next(d for d in january if d.weekday() == 5)
    reviewed = mc.ReviewedYear(
        holidays=frozenset({holiday}),
        close=dt.time(15, 30),
        source="synthetic test entry",
    )
    monkeypatch.setattr(mc, "REVIEWED_YEARS", {"INDIA": {year: reviewed}})
    mc._calendar.cache_clear()
    try:
        c = india_cal()
        last = c.previous_session(D(year, 1, 1))
        assert last is not None and last.year == year - 1
        assert c.status(first_session) is Status.SESSION
        assert c.status(holiday) is Status.CLOSED
        assert c.status(saturday) is Status.CLOSED
        assert c.status(D(year + 1, 1, 4)) is Status.UNKNOWN     # not reviewed
        assert c.next_session(last) == first_session
        assert c.next_session(first_session) == weekdays[2]      # skips the holiday
        close = dt.datetime.combine(first_session, dt.time(10, 0), tzinfo=UTC)
        assert c.close_utc(first_session) == close               # 15:30 Kolkata
        opens = dt.datetime.combine(last, dt.time(18, 30), tzinfo=UTC)
        assert c.run_window(last) == (opens, close)
    finally:
        mc._calendar.cache_clear()


def test_calendars_are_cached_per_market_and_day():
    assert mc.calendar("US", today=TODAY) is mc.calendar("US", today=D(2026, 12, 14))
    assert mc.calendar("US", today=TODAY) is not mc.calendar("US", today=D(2026, 12, 15))
