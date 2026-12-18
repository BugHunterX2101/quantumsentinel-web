# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Kraken as a third source for crypto pairs (R7-3c-2):
dataset_providers.KrakenProvider and the fetch behind it, fed answers shaped
as Kraken serves them (measured 2026-12-18, see the module).

The network is never reached: the provider is given a fake fetch, and the
real fetch a fake ``requests.get``.
"""
import datetime as dt

import pytest
import requests

from backend.services import dataset_providers
from backend.services.dataset_providers import LICENCES, KrakenProvider, ProviderError, SnapshotRequest

# conftest replaces the module's fetch in every test; this is the real one.
REAL_FETCH = dataset_providers._kraken_fetch
NOW = dt.datetime(2026, 12, 16, 4, 13, tzinfo=dt.timezone.utc)
REQUEST = SnapshotRequest(("BTC-USD",), dt.date(2026, 12, 12), dt.date(2026, 12, 17))


def midnight(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp())


def kcandle(day: str, close: float, *, low=None, high=None, open_=None, volume=12.5) -> list:
    """A candle as Kraken serves it: [time, open, high, low, close, vwap,
    volume, count], the prices and volume decimal strings."""
    def text(value):
        return f"{value:.8f}"
    return [midnight(day), text(close if open_ is None else open_), text(close * 1.01 if high is None else high),
            text(close * 0.99 if low is None else low), text(close), text(close), text(volume), 4321]


def answer(rows: list, last: str = "2026-12-15", name: str = "XXBTZUSD") -> dict:
    """Kraken's whole answer: its own name for the pair, and ``last`` the newest completed day."""
    return {"error": [], "result": {name: rows, "last": midnight(last)}}


def provider(answers: dict, **kwargs):
    """A provider whose fetch answers each pair from ``answers`` (an answer,
    or an exception to raise), and the pairs it was asked for."""
    calls = []

    def fetch(symbol):
        calls.append(symbol)
        served = answers[symbol]
        if isinstance(served, Exception):
            raise served
        return served
    return KrakenProvider(fetch=fetch, client="kraken test", clock=lambda: NOW, **kwargs), calls


def columns(dataset, table) -> dict:
    return {name: values.tolist() for name, values in dataset.table(table).columns.items()}


def test_kraken_datasets_are_unadjusted_utc_days_under_an_unreviewed_licence():
    snap = provider({"BTC-USD": answer([kcandle("2026-12-15", 44237.8)])})[0].snapshot(REQUEST)
    [dataset] = snap.datasets
    identity = dataset.identity
    assert (identity.family, identity.provider, identity.licence_id, identity.frequency, identity.session_boundary,
            identity.adjustment, identity.survivorship) == (
        "CRYPTO_SPOT_EOD", "kraken", "kraken-market-data", "1d", "utc-00:00", "raw", "current_listings")
    licence = LICENCES["kraken-market-data"]
    assert (licence.personal_use_only, licence.redistribution_allowed) == (True, False)
    assert (snap.provider, snap.client, snap.retrieved_at, snap.unavailable) == ("kraken", "kraken test", NOW, {})


def test_candles_become_bars_without_the_days_still_trading():
    served = [kcandle("2026-12-11", 43000.0),  # before the request
              kcandle("2026-12-14", 44000.0),
              kcandle("2026-12-15", 44237.8, low=43000.0, high=45000.0, open_=44100.0, volume=321.5),
              kcandle("2026-12-16", 44500.0)]  # oldest first, as served; still trading at NOW
    [dataset] = provider({"BTC-USD": answer(served)})[0].snapshot(REQUEST).datasets
    bars = columns(dataset, "bars")
    assert bars["session_date"] == [dt.date(2026, 12, 14), dt.date(2026, 12, 15)]
    assert [bars[c][1] for c in ("open", "high", "low", "close", "volume")] == [44100.0, 45000.0, 43000.0, 44237.8,
                                                                               321.5]
    assert bars["symbol"] == ["BTC-USD", "BTC-USD"]


def test_a_day_after_last_is_left_out_even_before_the_retrieval_date():
    """``last`` is Kraken's newest completed day: one it serves after that is still trading."""
    served = [kcandle("2026-12-14", 44000.0), kcandle("2026-12-15", 44237.8)]
    [dataset] = provider({"BTC-USD": answer(served, last="2026-12-14")})[0].snapshot(REQUEST).datasets
    assert columns(dataset, "bars")["session_date"] == [dt.date(2026, 12, 14)]


def test_the_instruments_table_says_where_the_pair_trades_and_its_quote_currency():
    request = SnapshotRequest(("BTC-EUR",), dt.date(2026, 12, 12), dt.date(2026, 12, 17))
    served = answer([kcandle("2026-12-15", 41000.0)], name="XXBTZEUR")
    [dataset] = provider({"BTC-EUR": served})[0].snapshot(request).datasets
    assert columns(dataset, "instruments") == {
        "symbol": ["BTC-EUR"], "instrument_type": ["crypto"], "exchange": ["Kraken"],
        "timezone": ["UTC"], "currency": ["EUR"]}


def test_a_symbol_that_is_no_pair_is_reported_without_a_request():
    source, calls = provider({"BTC-USD": answer([kcandle("2026-12-15", 44237.8)])})
    snap = source.snapshot(SnapshotRequest(("AAPL", "BTC-USD", "EURUSD=X"), dt.date(2026, 12, 12),
                                           dt.date(2026, 12, 17)))
    reason = "not a pair the provider could list (BASE-QUOTE)"
    assert snap.unavailable == {"AAPL": reason, "EURUSD=X": reason}
    assert calls == ["BTC-USD"]


def test_a_day_older_than_the_720_kraken_serves_is_not_there():
    request = SnapshotRequest(("BTC-USD",), dt.date(2024, 12, 1), dt.date(2024, 12, 2))
    source, _ = provider({"BTC-USD": answer([kcandle("2024-12-28", 94000.0), kcandle("2026-12-15", 44237.8)])})
    with pytest.raises(ProviderError, match="BTC-USD: no completed sessions in the requested range"):
        source.snapshot(request)


GOOD = kcandle("2026-12-15", 44237.8)


@pytest.mark.parametrize("served, reason", [
    ([GOOD], "the provider's answer is not an OHLC result"),
    ({"result": {"XXBTZUSD": [GOOD], "last": midnight("2026-12-15")}}, "the provider's answer is not an OHLC result"),
    ({"error": ["EQuery:Unknown asset pair"]}, "the provider lists no such pair"),
    ({"error": ["EGeneral:Too many requests"]}, "the provider answered an error"),
    ({"error": []}, "the provider's answer is not an OHLC result"),
    ({"error": [], "result": {"XXBTZUSD": [GOOD], "XETHZUSD": [GOOD], "last": midnight("2026-12-15")}},
     "the provider's answer is not an OHLC result"),
    ({"error": [], "result": {"XXBTZUSD": [GOOD]}}, "the provider's answer is not an OHLC result"),
    ({"error": [], "result": {"XXBTZUSD": [GOOD], "last": "1797292800"}}, "the provider's answer is not an OHLC result"),
    ({"error": [], "result": {"XXBTZUSD": {"0": GOOD}, "last": midnight("2026-12-15")}},
     "the provider's answer is not an OHLC result"),
    (answer([GOOD[:7]]), "a candle is not eight fields"),
    (answer([[str(GOOD[0]), *GOOD[1:]]]), "a candle is not eight fields"),
    (answer([[*GOOD[:7], "4321"]]), "a candle is not eight fields"),
    (answer([[GOOD[0], 44237.8, *GOOD[2:]]]), "a candle's prices are not decimal strings"),
    (answer([[*GOOD[:4], "4.42378e4", *GOOD[5:]]]), "a candle's prices are not decimal strings"),
    (answer([[*GOOD[:4], "nan", *GOOD[5:]]]), "a candle's prices are not decimal strings"),
    (answer([[*GOOD[:4], "-44237.8", *GOOD[5:]]]), "a candle's prices are not decimal strings"),
    (answer([[GOOD[0] + 3600, *GOOD[1:]]]), "a candle does not start at a UTC midnight"),
    (answer([GOOD, kcandle("2026-12-15", 44237.9)]), "the provider served 2026-12-15 twice"),
    (answer([kcandle("2026-12-15", 0.0)]), "the close of 2026-12-15 is not positive"),
    (answer([]), "no completed sessions in the requested range"),
    (answer([kcandle("2026-12-16", 44500.0)], last="2026-12-16"), "no completed sessions in the requested range"),
], ids=["not-a-dict", "no-error-list", "unknown-pair", "other-error", "no-result", "two-pairs", "no-last",
        "last-a-string", "rows-not-a-list", "seven-fields", "time-a-string", "count-a-string", "price-a-number",
        "exponent", "nan", "negative", "not-midnight", "twice", "zero-close", "empty", "only-today"])
def test_bad_answers_fail_only_their_pair(served, reason):
    request = SnapshotRequest(("BTC-USD", "ETH-USD"), dt.date(2026, 12, 12), dt.date(2026, 12, 17))
    eth = answer([kcandle("2026-12-15", 3100.0)], name="XETHZUSD")
    snap = provider({"BTC-USD": served, "ETH-USD": eth})[0].snapshot(request)
    assert snap.unavailable == {"BTC-USD": reason}
    assert columns(snap.datasets[0], "bars")["symbol"] == ["ETH-USD"]


def test_no_usable_pair_at_all_is_an_error():
    source, _ = provider({"BTC-USD": ProviderError("the provider answered HTTP 520")})
    with pytest.raises(ProviderError) as error:
        source.snapshot(SnapshotRequest(("BTC-USD", "AAPL"), dt.date(2026, 12, 12), dt.date(2026, 12, 17)))
    assert str(error.value) == ("no data for any requested symbol: AAPL: not a pair the provider could list "
                                "(BASE-QUOTE); BTC-USD: the provider answered HTTP 520")


class Response:
    def __init__(self, status=200, body=None, json_error=False):
        self.status_code, self._body, self._json_error = status, body, json_error

    def json(self):
        if self._json_error:
            raise ValueError("Expecting value")
        return self._body


def test_the_fetch_asks_for_daily_candles_of_the_pair_spelled_without_its_dash(monkeypatch):
    asked = []
    body = answer([GOOD])

    def get(url, timeout, headers, params):
        asked.append((url, timeout, headers["User-Agent"], params))
        return Response(body=body)
    monkeypatch.setattr(requests, "get", get)
    assert REAL_FETCH("DOGE-USD") == body
    assert asked == [("https://api.kraken.com/0/public/OHLC", (5.0, 10.0), "quantumsentinel",
                      {"pair": "DOGEUSD", "interval": 1440})]


@pytest.mark.parametrize("served, reason", [
    (Response(404), "the provider answered HTTP 404"),
    (Response(429), "the provider answered HTTP 429"),
    (Response(json_error=True), "the provider's answer is not JSON"),
    (requests.ConnectionError("refused"), "the provider failed (ConnectionError)"),
    (requests.Timeout("slow"), "the provider failed (Timeout)"),
], ids=["404", "429", "not-json", "connection", "timeout"])
def test_a_failed_fetch_is_a_provider_error(monkeypatch, served, reason):
    def get(url, timeout, headers, params):
        if isinstance(served, Exception):
            raise served
        return served
    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(ProviderError) as error:
        REAL_FETCH("BTC-USD")
    assert str(error.value) == reason


def test_a_test_never_reaches_kraken():
    """conftest makes the default fetch fail, so a session in a test checks
    its closes against Kraken only through a fake."""
    with pytest.raises(RuntimeError, match="second source from the network"):
        KrakenProvider(clock=lambda: NOW).snapshot(REQUEST)
