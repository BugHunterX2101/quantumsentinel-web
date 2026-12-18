# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Coinbase Exchange as a second source for crypto pairs (R7-3c-1):
dataset_providers.CoinbaseProvider and the fetch behind it, fed candles
shaped as Coinbase serves them (measured 2026-12-16, see the module).

The network is never reached: the provider is given a fake fetch, and the
real fetch a fake ``requests.get``.
"""
import datetime as dt
import math

import pytest
import requests

from backend.services import dataset_providers, market_data
from backend.services.dataset_providers import LICENCES, CoinbaseProvider, ProviderError, SnapshotRequest

# conftest replaces the module's fetch in every test; this is the real one.
REAL_FETCH = dataset_providers._coinbase_fetch
NOW = dt.datetime(2026, 12, 16, 4, 13, tzinfo=dt.timezone.utc)
REQUEST = SnapshotRequest(("BTC-USD",), dt.date(2026, 12, 12), dt.date(2026, 12, 17))


def midnight(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp())


def candle(day: str, close: float, *, low=None, high=None, open_=None, volume=12.5) -> list:
    """A candle as Coinbase serves it: [time, low, high, open, close, volume]."""
    return [midnight(day), close * 0.99 if low is None else low, close * 1.01 if high is None else high,
            close if open_ is None else open_, close, volume]


def provider(answers: dict, **kwargs):
    """A provider whose fetch answers each product from ``answers`` (rows,
    or an exception to raise), and the calls it got."""
    calls = []

    def fetch(product, start, end):
        calls.append((product, start, end))
        answer = answers[product]
        if isinstance(answer, Exception):
            raise answer
        return answer
    return CoinbaseProvider(fetch=fetch, client="coinbase test", clock=lambda: NOW, **kwargs), calls


def columns(dataset, table) -> dict:
    return {name: values.tolist() for name, values in dataset.table(table).columns.items()}


def test_coinbase_datasets_are_unadjusted_utc_days_under_an_unreviewed_licence():
    snap = provider({"BTC-USD": [candle("2026-12-15", 44237.8)]})[0].snapshot(REQUEST)
    [dataset] = snap.datasets
    identity = dataset.identity
    assert (identity.family, identity.provider, identity.licence_id, identity.frequency, identity.session_boundary,
            identity.adjustment, identity.survivorship) == (
        "CRYPTO_SPOT_EOD", "coinbase", "coinbase-market-data", "1d", "utc-00:00", "raw", "current_listings")
    licence = LICENCES["coinbase-market-data"]
    assert (licence.personal_use_only, licence.redistribution_allowed) == (True, False)
    assert (snap.provider, snap.client, snap.retrieved_at, snap.unavailable) == ("coinbase", "coinbase test", NOW, {})


def test_research_never_reads_coinbase_prices():
    """Its datasets hold the prints as they traded, which research refuses:
    Coinbase only checks a shadow session's closes (shadow_runs)."""
    assert "raw" not in market_data._ADJUSTMENTS


def test_candles_become_bars_oldest_first_without_the_day_still_trading():
    served = [candle("2026-12-16", 44500.0),  # newest first, as served; still trading at NOW
              candle("2026-12-15", 44237.8, low=43000.0, high=45000.0, open_=44100.0, volume=321.5),
              candle("2026-12-14", 44000.0),
              candle("2026-12-11", 43000.0)]  # before the request
    [dataset] = provider({"BTC-USD": served})[0].snapshot(REQUEST).datasets
    bars = columns(dataset, "bars")
    assert bars["session_date"] == [dt.date(2026, 12, 14), dt.date(2026, 12, 15)]
    assert [bars[c][1] for c in ("open", "high", "low", "close", "volume")] == [44100.0, 45000.0, 43000.0, 44237.8,
                                                                               321.5]
    assert bars["symbol"] == ["BTC-USD", "BTC-USD"]


def test_the_instruments_table_says_where_the_pair_trades_and_its_quote_currency():
    request = SnapshotRequest(("BTC-EUR",), dt.date(2026, 12, 12), dt.date(2026, 12, 17))
    [dataset] = provider({"BTC-EUR": [candle("2026-12-15", 41000.0)]})[0].snapshot(request).datasets
    assert columns(dataset, "instruments") == {
        "symbol": ["BTC-EUR"], "instrument_type": ["crypto"], "exchange": ["Coinbase Exchange"],
        "timezone": ["UTC"], "currency": ["EUR"]}


def test_a_symbol_that_is_no_pair_is_reported_without_a_request():
    source, calls = provider({"BTC-USD": [candle("2026-12-15", 44237.8)]})
    snap = source.snapshot(SnapshotRequest(("AAPL", "BTC-USD", "EURUSD=X"), dt.date(2026, 12, 12),
                                           dt.date(2026, 12, 17)))
    reason = "not a pair the provider could list (BASE-QUOTE)"
    assert snap.unavailable == {"AAPL": reason, "EURUSD=X": reason}
    assert calls == [("BTC-USD", dt.date(2026, 12, 12), dt.date(2026, 12, 17))]


@pytest.mark.parametrize("rows, reason", [
    ({"message": "NotFound"}, "the provider's answer is not a list of candles"),
    ([[midnight("2026-12-15"), 1.0, 2.0, 1.5]], "a candle is not six numbers"),
    ([candle("2026-12-15", 44237.8, volume=True)], "a candle is not six numbers"),
    ([candle("2026-12-15", 44237.8, volume=math.nan)], "a candle is not six numbers"),
    ([candle("2026-12-15", 44237.8, volume="12.5")], "a candle is not six numbers"),
    ([[midnight("2026-12-15") + 3600, *candle("2026-12-15", 44237.8)[1:]]], "a candle does not start at a UTC midnight"),
    ([candle("2026-12-15", 44237.8), candle("2026-12-15", 44237.9)], "the provider served 2026-12-15 twice"),
    ([candle("2026-12-15", 0.0)], "the close of 2026-12-15 is not positive"),
    ([], "no completed sessions in the requested range"),
    ([candle("2026-12-16", 44500.0)], "no completed sessions in the requested range"),
], ids=["not-a-list", "five-fields", "bool", "nan", "string", "not-midnight", "twice", "zero-close", "empty",
        "only-today"])
def test_bad_candles_fail_only_their_pair(rows, reason):
    request = SnapshotRequest(("BTC-USD", "ETH-USD"), dt.date(2026, 12, 12), dt.date(2026, 12, 17))
    snap = provider({"BTC-USD": rows, "ETH-USD": [candle("2026-12-15", 3100.0)]})[0].snapshot(request)
    assert snap.unavailable == {"BTC-USD": reason}
    assert columns(snap.datasets[0], "bars")["symbol"] == ["ETH-USD"]


def test_no_usable_pair_at_all_is_an_error():
    source, _ = provider({"BTC-USD": ProviderError("the provider lists no such pair")})
    with pytest.raises(ProviderError) as error:
        source.snapshot(SnapshotRequest(("BTC-USD", "AAPL"), dt.date(2026, 12, 12), dt.date(2026, 12, 17)))
    assert str(error.value) == ("no data for any requested symbol: AAPL: not a pair the provider could list "
                                "(BASE-QUOTE); BTC-USD: the provider lists no such pair")


def test_pairs_not_reached_within_the_time_budget_are_unavailable():
    """Each fetch here takes 20 s of a 30 s budget: the third pair is not asked for."""
    clock = [0.0]
    rows = [candle("2026-12-15", 100.0)]
    calls = []

    def fetch(product, start, end):
        calls.append(product)
        clock[0] += 20.0
        return rows
    source = CoinbaseProvider(fetch=fetch, client="coinbase test", clock=lambda: NOW, monotonic=lambda: clock[0],
                              budget_seconds=30.0)
    snap = source.snapshot(SnapshotRequest(("BTC-USD", "ETH-USD", "SOL-USD"), dt.date(2026, 12, 12),
                                           dt.date(2026, 12, 17)))
    assert calls == ["BTC-USD", "ETH-USD"]
    assert snap.unavailable == {"SOL-USD": "the provider's time budget ran out"}


class Response:
    def __init__(self, status=200, body=None, json_error=False):
        self.status_code, self._body, self._json_error = status, body, json_error

    def json(self):
        if self._json_error:
            raise ValueError("Expecting value")
        return self._body


def test_the_fetch_asks_for_at_most_300_days_a_request_with_both_ends_included(monkeypatch):
    asked = []

    def get(url, timeout, headers, params):
        asked.append((url, timeout, headers["User-Agent"], params))
        return Response(body=[[len(asked), 1, 1, 1, 1, 1]])
    monkeypatch.setattr(requests, "get", get)
    rows = REAL_FETCH("BTC-USD", dt.date(2026, 1, 1), dt.date(2026, 12, 16))
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    assert asked == [
        (url, (5.0, 10.0), "quantumsentinel",
         {"granularity": 86400, "start": "2026-01-01T00:00:00Z", "end": "2026-10-27T00:00:00Z"}),
        (url, (5.0, 10.0), "quantumsentinel",
         {"granularity": 86400, "start": "2026-10-28T00:00:00Z", "end": "2026-12-15T00:00:00Z"})]
    assert rows == [[1, 1, 1, 1, 1, 1], [2, 1, 1, 1, 1, 1]]
    asked.clear()
    assert REAL_FETCH("BTC-USD", dt.date(2026, 12, 15), dt.date(2026, 12, 16)) == [[1, 1, 1, 1, 1, 1]]
    assert [params["start"] for *_, params in asked] == ["2026-12-15T00:00:00Z"]
    assert [params["end"] for *_, params in asked] == ["2026-12-15T00:00:00Z"]


@pytest.mark.parametrize("answer, reason", [
    (Response(404), "the provider lists no such pair"),
    (Response(429), "the provider answered HTTP 429"),
    (Response(500), "the provider answered HTTP 500"),
    (Response(json_error=True), "the provider's answer is not JSON"),
    (Response(body={"message": "Invalid granularity"}), "the provider's answer is not a list of candles"),
    (requests.ConnectionError("refused"), "the provider failed (ConnectionError)"),
    (requests.Timeout("slow"), "the provider failed (Timeout)"),
], ids=["404", "429", "500", "not-json", "not-a-list", "connection", "timeout"])
def test_a_failed_fetch_is_a_provider_error(monkeypatch, answer, reason):
    def get(url, timeout, headers, params):
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(ProviderError) as error:
        REAL_FETCH("BTC-USD", dt.date(2026, 12, 14), dt.date(2026, 12, 16))
    assert str(error.value) == reason


def test_a_test_never_reaches_coinbase():
    """conftest makes the default fetch fail, so a session in a test checks
    its closes against Coinbase only through a fake."""
    with pytest.raises(RuntimeError, match="second source from the network"):
        CoinbaseProvider(clock=lambda: NOW).snapshot(REQUEST)
