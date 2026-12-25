# Additional terms under AGPL-3.0 section 7: see NOTICE
"""services/fx_rates (R7-B2-2): the units quotes are priced in, the checks a
Yahoo rate must pass, and the sheet that holds every supported rate.

Yahoo is faked at fx_rates._fetch_pair, or at yf.Ticker for that function
itself. NOW is a Wednesday noon, far from the currency weekend.
"""
import datetime as dt
import threading
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd
import pytest

from backend.services import fx_rates

current_sheet = fx_rates.current_sheet      # the real one: in a test, conftest.py refuses it


def utc(*parts) -> float:
    return dt.datetime(*parts, tzinfo=dt.timezone.utc).timestamp()


NOW = utc(2026, 12, 16, 12)
HOUR = 3600


def bars(price=100.0, count=40, end=NOW):
    """``count`` five-minute closes at ``price``; the last bar starts at ``end``."""
    return [(end - 300 * i, price) for i in reversed(range(count))]


def quote(price, at=NOW, currency="JPY"):
    return {"regularMarketPrice": price, "regularMarketTime": at, "currency": currency}


def rate(history, meta, now=NOW, currency="JPY"):
    return fx_rates._rate(currency, fx_rates.PAIRS[currency], history, meta, now)


def answer_all(price=2.0, at=NOW, **special):
    """A _fetch_pair that prices every pair at ``price``. ``special`` maps a
    currency to its own price, or to an exception to raise."""
    by_symbol = {fx_rates.PAIRS[c]: v for c, v in special.items()}

    def fetch(symbol):
        p = by_symbol.get(symbol, price)
        if isinstance(p, Exception):
            raise p
        return bars(p, end=at), quote(p, at, symbol.removesuffix("=X"))
    return fetch


@pytest.fixture(autouse=True)
def _real_sheets(monkeypatch):
    monkeypatch.setattr(fx_rates, "current_sheet", current_sheet)


@pytest.fixture
def yahoo(monkeypatch):
    """Install a fake _fetch_pair; returns the list of symbols asked for."""
    asked = []

    def install(fetch):
        def counted(symbol):
            asked.append(symbol)
            return fetch(symbol)
        monkeypatch.setattr(fx_rates, "_fetch_pair", counted)
        return asked
    return install


class TestLists:
    def test_every_currency_but_the_dollar_has_a_pair(self):
        assert len(set(fx_rates.CURRENCIES)) == len(fx_rates.CURRENCIES) == 26
        assert set(fx_rates.PAIRS) == set(fx_rates.CURRENCIES) - {"USD"}
        assert fx_rates.PAIRS["JPY"] == "JPY=X"

    def test_the_yuan_uses_the_offshore_rate(self):
        assert fx_rates.PAIRS["CNY"] == "CNH=X"

    def test_no_currency_is_both_supported_and_excluded(self):
        assert not set(fx_rates.CURRENCIES) & set(fx_rates.EXCLUDED)


class TestUnits:
    @pytest.mark.parametrize("spelled, currency, amount, major", [
        ("JPY", "JPY", "3314", "3314"),
        ("GBP", "GBP", "1.24", "1.24"),
        ("GBp", "GBP", "124.45", "1.2445"),
        ("ZAc", "ZAR", "250", "2.5"),
        ("ILA", "ILS", "1234", "12.34"),
        ("USX", "USD", "450.25", "4.5025"),
    ])
    def test_minor_units_become_their_currency(self, spelled, currency, amount, major):
        found = fx_rates.unit(spelled)
        assert found.currency == currency
        assert found.to_major(Decimal(amount)) == Decimal(major)

    @pytest.mark.parametrize("spelled", ["GBX", "gbp", "", "KWF", 5, ["USD"]])
    def test_an_unknown_unit_is_refused(self, spelled):
        with pytest.raises(fx_rates.UnsupportedCurrency, match="is not a currency the paper account holds"):
            fx_rates.unit(spelled)

    def test_a_missing_currency_is_never_taken_for_dollars(self):
        with pytest.raises(fx_rates.UnsupportedCurrency, match="names no currency"):
            fx_rates.unit(None)

    @pytest.mark.parametrize("spelled", sorted(fx_rates.EXCLUDED))
    def test_an_excluded_currency_is_refused_with_its_reason(self, spelled):
        with pytest.raises(fx_rates.UnsupportedCurrency) as refused:
            fx_rates.unit(spelled)
        assert fx_rates.EXCLUDED[spelled] in str(refused.value)


class TestOpenSeconds:
    # Friday 18 December 2026, 21:00 UTC, to Monday 21 December, 00:00 UTC.
    CLOSE, OPEN = utc(2026, 12, 18, 21), utc(2026, 12, 21)

    @pytest.mark.parametrize("start, end, hours", [
        (NOW, NOW + 5 * HOUR, 5),                       # inside one week
        (CLOSE - HOUR, OPEN + HOUR, 2),                 # across a weekend
        (CLOSE, OPEN, 0),                               # exactly the weekend
        (CLOSE - HOUR, CLOSE, 1),                       # up to its first second
        (OPEN, OPEN + HOUR, 1),                         # from its last one
        (CLOSE + 10 * HOUR, OPEN + 3 * HOUR, 3),        # from inside it
        (CLOSE + 10 * HOUR, CLOSE + 20 * HOUR, 0),      # all inside it
        (CLOSE - HOUR, OPEN + (7 * 24 + 1) * HOUR, 2 + 7 * 24 - 51),  # two weekends
        (NOW, NOW, 0),
        (NOW + HOUR, NOW, 0),
    ])
    def test_weekends_do_not_count(self, start, end, hours):
        assert fx_rates.open_seconds(start, end) == hours * HOUR


class TestOneRate:
    def test_a_live_quote_is_used_as_quoted(self):
        got = rate(bars(150.0), quote(150.25, NOW + 60), now=NOW + 90)
        assert got == fx_rates.Rate("JPY", Decimal("150.25"), NOW + 60, "yahoo JPY=X")

    @pytest.mark.parametrize("price, used", [(102.0, True), (98.0, True), (102.01, False), (97.99, False)])
    def test_two_percent_off_the_median_is_the_limit(self, price, used):
        got = rate(bars(100.0), quote(price))
        assert isinstance(got, fx_rates.Rate) is used
        if not used:
            assert "off the median" in got

    def test_the_median_is_of_the_thirty_bars_before(self):
        # 31 bars at 100 precede 29 at 110: of the last 30 before the quote's
        # own bar 29 are at 110, so 110 is the middle and older bars are not.
        old, new = bars(100.0, 31, NOW - 300 * 30), bars(110.0, 30)
        assert isinstance(rate(old + new, quote(110.0)), fx_rates.Rate)
        assert "off the median of the 30" in rate(old + new, quote(100.0))

    def test_the_quotes_own_bar_is_not_checked_against_itself(self):
        # Ten bars, the last holding the quote: nine come before it.
        assert "9 five-minute rates before it, 10 needed" in rate(bars(count=10), quote(100.0))
        assert isinstance(rate(bars(count=11), quote(100.0)), fx_rates.Rate)
        # A quote after the last bar's five minutes has all ten before it.
        assert isinstance(rate(bars(count=10), quote(100.0, NOW + 300), now=NOW + 300), fx_rates.Rate)

    def test_a_weekend_jump_is_refused_until_half_the_median_is_new(self):
        friday, monday = TestOpenSeconds.CLOSE - 300, TestOpenSeconds.OPEN

        def after(new_bars):
            at = monday + 300 * (new_bars - 1)
            return rate(bars(100.0, 40, friday) + bars(103.0, new_bars, at), quote(103.0, at), now=at)
        assert "off the median" in after(15)              # 14 new bars before the quote's
        assert isinstance(after(16), fx_rates.Rate)       # 15: the median is halfway

    @pytest.mark.parametrize("meta", [
        {"currency": "JPY"},
        quote(None),
        quote(float("nan")),
        quote(101.0, None),
        quote(101.0, "2026-12-16"),
        quote(101.0, float("nan")),
        quote(101.0, 0),
        quote(101.0, NOW - 1),                            # older than the last bar
    ])
    def test_without_a_usable_quote_the_last_bar_is_the_rate(self, meta):
        got = rate(bars(100.0), meta)
        assert (got.per_dollar, got.at) == (Decimal("100.0"), NOW)

    @pytest.mark.parametrize("history", [[], [(NOW, None)], [(NOW, float("nan"))], [(NOW, 0.0)], [(NOW, -1.0)]])
    def test_no_quote_and_no_usable_bar_is_no_rate(self, history):
        assert rate(history, {}) == "Yahoo returned no rate for JPY=X"

    def test_unusable_bars_do_not_count_as_history(self):
        history = bars(count=10) + [(NOW - 60, float("nan")), (float("nan"), 100.0), (None, 100.0)]
        assert "9 five-minute rates" in rate(history, quote(100.0))

    def test_bars_may_come_in_any_order(self):
        history = bars(100.0, 39, NOW - 300) + [(NOW, 101.0)]
        assert rate(history[::-1], {}).per_dollar == Decimal("101.0")

    def test_a_rate_in_another_currency_is_refused(self):
        assert "is quoted in EUR, not JPY" in rate(bars(), quote(100.0, currency="EUR"))
        assert isinstance(rate(bars(), quote(100.0, currency=None)), fx_rates.Rate)

    def test_the_yuans_rate_is_quoted_in_cnh(self):
        got = rate(bars(7.0), quote(7.0, currency="CNH"), currency="CNY")
        assert (got.currency, got.source) == ("CNY", "yahoo CNH=X")
        assert "is quoted in CNY, not CNH" in rate(bars(7.0), quote(7.0, currency="CNY"), currency="CNY")

    @pytest.mark.parametrize("late, used", [(0, True), (1, False)])
    def test_thirty_open_hours_is_the_oldest(self, late, used):
        got = rate(bars(), quote(100.0), now=NOW + 30 * HOUR + late)
        assert isinstance(got, fx_rates.Rate) is used
        if not used:
            assert "30 hours of currency trading old" in got

    def test_the_weekend_does_not_age_a_rate(self):
        at = TestOpenSeconds.CLOSE - 300
        got = rate(bars(end=at), quote(100.0, at), now=TestOpenSeconds.OPEN + 29 * HOUR)
        assert isinstance(got, fx_rates.Rate)
        assert "old" in rate(bars(end=at), quote(100.0, at), now=TestOpenSeconds.OPEN + 30 * HOUR)

    @pytest.mark.parametrize("ahead, used", [(300, True), (301, False)])
    def test_a_rate_from_the_future_is_refused(self, ahead, used):
        got = rate(bars(), quote(100.0, NOW + ahead))
        assert isinstance(got, fx_rates.Rate) is used
        if not used:
            assert "301 seconds in the future" in got

    def test_a_rate_is_live_for_an_hour(self):
        got = rate(bars(), quote(100.0))
        assert got.is_live(NOW + HOUR) and not got.is_live(NOW + HOUR + 1)


class TestSheet:
    def test_it_asks_once_per_pair_and_holds_every_currency(self, yahoo):
        asked = yahoo(answer_all())
        sheet = fx_rates.current_sheet(lambda: NOW)
        assert sorted(asked) == sorted(fx_rates.PAIRS.values())
        assert set(sheet.rates) == set(fx_rates.CURRENCIES) and not sheet.problems
        assert (sheet.taken_at, sheet.rate("USD").per_dollar) == (NOW, 1)

    def test_one_failed_pair_leaves_the_others_usable(self, yahoo):
        yahoo(answer_all(SEK=OSError("secret detail")))
        sheet = fx_rates.current_sheet(lambda: NOW)
        assert set(sheet.problems) == {"SEK"} and len(sheet.rates) == 25
        assert sheet.convert(Decimal(10), "EUR", "USD") == 5
        with pytest.raises(fx_rates.RateUnavailable, match="no usable exchange rate for SEK") as refused:
            sheet.convert(Decimal(10), "SEK", "USD")
        assert "OSError" in refused.value.reason and "secret detail" not in refused.value.reason

    def test_a_rate_that_fails_a_check_is_a_problem(self, yahoo):
        fetch = answer_all()
        yahoo(lambda s: ([], {}) if s == "THB=X" else fetch(s))
        sheet = fx_rates.current_sheet(lambda: NOW)
        assert dict(sheet.problems) == {"THB": "Yahoo returned no rate for THB=X"}

    def test_a_pair_that_does_not_answer_is_given_up(self, yahoo, monkeypatch):
        release, fetch, answered = threading.Event(), answer_all(), []

        def slow(symbol):
            if symbol == "KRW=X":
                release.wait(10)
                answered.append(symbol)
            return fetch(symbol)
        yahoo(slow)
        monkeypatch.setattr(fx_rates, "FETCH_DEADLINE", 1.0)
        try:
            sheet = fx_rates.current_sheet(lambda: NOW)
            assert not answered                           # nor waited for
        finally:
            release.set()
        assert dict(sheet.problems) == {"KRW": "Yahoo did not answer for KRW=X within 1 seconds"}

    def test_it_is_kept_for_a_minute(self, yahoo):
        asked = yahoo(answer_all())
        first = fx_rates.current_sheet(lambda: NOW)
        assert fx_rates.current_sheet(lambda: NOW + 59.9) is first
        assert len(asked) == 25
        assert fx_rates.current_sheet(lambda: NOW + 60) is not first
        assert len(asked) == 50

    def test_a_clock_set_back_does_not_keep_it(self, yahoo):
        yahoo(answer_all())
        first = fx_rates.current_sheet(lambda: NOW)
        assert fx_rates.current_sheet(lambda: NOW - 1) is not first

    def test_an_outage_is_asked_about_once_a_minute(self, yahoo):
        def down(symbol):
            raise OSError("down")
        asked = yahoo(down)
        sheet = fx_rates.current_sheet(lambda: NOW)
        assert set(sheet.rates) == {"USD"} and len(sheet.problems) == 25
        assert fx_rates.current_sheet(lambda: NOW + 30) is sheet and len(asked) == 25

    def test_callers_at_the_same_time_share_one_sheet(self, yahoo):
        asked = yahoo(answer_all())
        together = threading.Barrier(6)

        def call(_):
            together.wait(30)
            return fx_rates.current_sheet(lambda: NOW)
        with ThreadPoolExecutor(6) as pool:
            sheets = list(pool.map(call, range(6)))
        assert all(s is sheets[0] for s in sheets) and len(asked) == 25


class TestConvert:
    @pytest.fixture
    def sheet(self):
        rates = {c: fx_rates.Rate(c, Decimal(p), NOW, "test")
                 for c, p in {"USD": "1", "JPY": "150", "EUR": "0.8"}.items()}
        return fx_rates.Sheet(NOW, rates, {"SEK": "none today"})

    @pytest.mark.parametrize("amount, source, target, result", [
        ("3000", "JPY", "USD", "20"),
        ("20", "USD", "JPY", "3000"),
        ("3000", "JPY", "EUR", "16"),
        ("16", "EUR", "JPY", "3000"),
    ])
    def test_amounts_cross_through_the_dollar(self, sheet, amount, source, target, result):
        assert sheet.convert(Decimal(amount), source, target) == Decimal(result)

    def test_staying_in_a_currency_needs_no_rate(self, sheet):
        assert sheet.convert(Decimal("7.77"), "SEK", "SEK") == Decimal("7.77")

    @pytest.mark.parametrize("source, target", [("BRL", "BRL"), ("BRL", "USD"), ("USD", "BRL"), ("GBp", "GBP")])
    def test_only_supported_currencies_convert(self, sheet, source, target):
        with pytest.raises((fx_rates.UnsupportedCurrency, fx_rates.RateUnavailable)) as refused:
            sheet.convert(Decimal(1), source, target)
        if "BRL" in (source, target):
            assert refused.type is fx_rates.UnsupportedCurrency

    def test_a_missing_rate_says_why(self, sheet):
        with pytest.raises(fx_rates.RateUnavailable, match="SEK: none today"):
            sheet.rate("SEK")
        with pytest.raises(fx_rates.RateUnavailable, match="the sheet has no rate for it"):
            sheet.rate("GBP")


class TestFetchPair:
    """The real function, with yf.Ticker faked."""

    @pytest.fixture
    def fetch(self, monkeypatch):
        # conftest's fixture put a refusal in _fetch_pair's place; the code is
        # still reachable from a fresh copy of the module.
        import importlib.util
        spec = importlib.util.spec_from_file_location("backend.services._fx_rates_copy", fx_rates.__file__)
        copy = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(__import__("sys").modules, spec.name, copy)
        spec.loader.exec_module(copy)

        def run(frame, meta):
            calls = []

            def history(**kwargs):
                calls.append(kwargs)
                return frame

            class Ticker:
                def __init__(self, symbol):
                    self.history = history

                @property
                def history_metadata(self):
                    calls.append("metadata")
                    return meta
            monkeypatch.setattr(copy, "yf", SimpleNamespace(Ticker=Ticker))
            return copy._fetch_pair("JPY=X"), calls
        return run

    def test_bars_are_epoch_seconds_and_closes(self, fetch):
        index = pd.DatetimeIndex(["2026-12-16 12:00", "2026-12-16 12:05"], tz="Europe/London")
        (got, meta), calls = fetch(pd.DataFrame({"Close": [150.0, 151.0]}, index=index), {"currency": "JPY"})
        assert got == [(NOW, 150.0), (NOW + 300, 151.0)] and meta == {"currency": "JPY"}
        assert calls == [{"period": "5d", "interval": "5m", "timeout": 10}, "metadata"]

    @pytest.mark.parametrize("frame", [None, pd.DataFrame(), pd.DataFrame({"Close": []})])
    def test_an_empty_answer_costs_no_further_request(self, fetch, frame):
        # yfinance fetches again when asked for the metadata of an empty answer.
        got, calls = fetch(frame, {"currency": "JPY"})
        assert got == ([], {}) and "metadata" not in calls


def test_no_test_reaches_yahoo_for_a_rate():
    sheet = fx_rates.current_sheet(lambda: NOW)
    assert set(sheet.rates) == {"USD"}
    assert "RuntimeError" in sheet.problems["JPY"]
