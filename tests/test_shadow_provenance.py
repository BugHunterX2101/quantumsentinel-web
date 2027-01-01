# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Where a shadow session's closes came from (R7-3c-1, R7-3c-2): the
provenance shadow_runs._cross_check records and finalize_job checks.

The sessions run end to end as in test_shadow_runs, on its synthetic
equities. Coinbase and Kraken cover crypto pairs only, so for those sessions
second sources for equities stand in for them (``second_source``,
``two_sources``): Yahoo's provider under other names, serving the same
market, scaled where a test wants the sources to disagree. Coinbase and
Kraken themselves are checked against crypto instruments at _cross_check,
with their fetches faked (conftest blocks the network).
"""
import datetime as dt
import math

import pytest
from sqlalchemy import select

from backend import models
from backend.services import dataset_providers, market_data, shadow_runs
from backend.services.dataset_providers import ProviderError
from test_coinbase_provider import candle
from test_kraken_provider import answer as kraken_answer, kcandle
from test_shadow_runs import deployed, orders, quotes, refused, run, sessions  # noqa: F401
from test_strategy_approvals import client  # noqa: F401
from test_trial_evaluations import Session, db, make_user, market  # noqa: F401

AS_OF = "2024-02-21"  # BBB's averages cross up, so the session stages an order (test_shadow_runs)
SECOND, THIRD = "second", "third"


def stand_in(name, market, factors=None, error=None):
    """A provider named ``name`` for equities: it serves ``market`` with each
    symbol's prices times its factor in ``factors``, or raises ``error`` for
    every symbol. Returns the class and the calls it gets."""
    calls = []

    def fetch(symbol, start, end):
        calls.append((symbol, start, end))
        if error is not None:
            raise error
        frame, meta = market(symbol, start, end)
        frame = frame.copy()
        for column in ("Open", "High", "Low", "Close", "Adj Close"):
            frame[column] = frame[column] * (factors or {}).get(symbol, 1.0)
        return frame, meta

    class StandIn(dataset_providers.YahooProvider):
        def __init__(self):
            super().__init__(fetch=fetch, client=f"{name} test", clock=lambda: market_data.utcnow())

    StandIn.name = name
    return StandIn, calls


def second_source(monkeypatch, market, factors=None, error=None):
    """Make a provider named SECOND the one second source for equities
    (stand_in). Returns the calls it got."""
    provider, calls = stand_in(SECOND, market, factors, error)
    monkeypatch.setattr(shadow_runs, "SECOND_SOURCES", {"equity": (provider,)})
    return calls


def two_sources(monkeypatch, market, second=None, third=None, third_error=None):
    """Make providers named SECOND and THIRD the second sources for
    equities, in that order: SECOND's prices times ``second``'s factors,
    THIRD's times ``third``'s, or THIRD raising ``third_error``."""
    first, _ = stand_in(SECOND, market, second)
    other, _ = stand_in(THIRD, market, third, third_error)
    monkeypatch.setattr(shadow_runs, "SECOND_SOURCES", {"equity": (first, other)})


def provenance_of(view) -> dict:
    assert view["status"] == "succeeded", view
    return view["result"]["provenance"]


def held(db, user) -> dict[str, str]:
    """The datasets ``user`` holds: {dataset id: provider}."""
    db.rollback()
    return dict(db.execute(
        select(models.DatasetVersion.dataset_id, models.DatasetVersion.provider)
        .join(models.UserDataset, models.UserDataset.dataset_id == models.DatasetVersion.dataset_id)
        .where(models.UserDataset.user_id == user.id)).all())


# --------------------------------------------------------------------------
# Sessions with a second source
# --------------------------------------------------------------------------

def test_closes_two_sources_agree_on_are_verified_and_the_session_is_not_single_source(
        client, db, market, monkeypatch):
    calls = second_source(monkeypatch, market)
    user, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF)
    provenance = provenance_of(view)
    result = view["result"]

    # The second source is asked for the session's day alone, for every symbol of the universe.
    assert sorted(calls) == [(t, dt.date(2024, 2, 21), dt.date(2024, 2, 22)) for t in ("AAA", "BBB", "CCC")]
    assert (provenance["scheme"], provenance["primary"], provenance["tolerance_bp"], provenance["replaced"],
            provenance["carried"]) == ("qs-shadow-provenance-v4", "yahoo", 100.0, [], [])
    assert [e["symbol"] for e in provenance["symbols"]] == ["AAA", "BBB", "CCC"]
    owned = held(db, user)
    for entry in provenance["symbols"]:
        assert entry["status"] == "verified", entry
        [check] = entry["checks"]
        assert (check["source"], check["close"], check["diff_bp"], check["agrees"]) == (
            SECOND, entry["close"], 0.0, True)
        # Stored and registered for the owner as the second source's, not read into the prices.
        assert owned[check["dataset_id"]] == SECOND
        assert check["dataset_id"] not in result["market_data"]["datasets"]
    # Each order is sized at the close the provenance names.
    closes = {e["symbol"]: e["close"] for e in provenance["symbols"]}
    assert result["orders"] and all(o["reference_close"] == closes[o["symbol"]] for o in result["orders"])

    assert result["labels"] == []  # every close confirmed: not single_source
    [row] = sessions(db)
    assert (row.labels, row.provenance) == ([], provenance)
    assert sorted((o.symbol, o.reference_close) for o in orders(db)) == sorted(
        (o["symbol"], o["reference_close"]) for o in result["orders"])


def test_a_close_the_second_source_puts_past_the_tolerance_is_recorded_as_a_disagreement(
        client, db, market, monkeypatch):
    """A disagreement labels the session; it neither fails it nor changes
    the prices it ran on (a single source never demotes on its own)."""
    second_source(monkeypatch, market, factors={"BBB": 1.03, "CCC": 1.005})
    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF)
    entries = {e["symbol"]: e for e in provenance_of(view)["symbols"]}

    assert {t: e["status"] for t, e in entries.items()} == {"AAA": "verified", "BBB": "disagree", "CCC": "verified"}
    bbb, = entries["BBB"]["checks"]
    assert bbb["close"] == pytest.approx(entries["BBB"]["close"] * 1.03, rel=1e-12)
    assert (bbb["diff_bp"], bbb["agrees"]) == (pytest.approx(300.0, rel=1e-9), False)
    ccc, = entries["CCC"]["checks"]
    assert (ccc["diff_bp"], ccc["agrees"]) == (pytest.approx(50.0, rel=1e-9), True)
    assert view["result"]["labels"] == ["single_source", "sources_disagree"]
    [row] = sessions(db)
    assert row.labels == ["single_source", "sources_disagree"]
    # The session ran on the primary's close, not the second source's.
    assert [o.reference_close for o in orders(db) if o.symbol == "BBB"] == [entries["BBB"]["close"]]


def test_a_second_source_that_fails_leaves_the_session_single_source_and_says_why(
        client, db, market, monkeypatch):
    second_source(monkeypatch, market, error=ProviderError("the provider answered HTTP 503"))
    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF)
    provenance = provenance_of(view)

    reason = ("no data for any requested symbol: AAA: the provider answered HTTP 503; "
              "BBB: the provider answered HTTP 503; CCC: the provider answered HTTP 503")
    assert [(e["symbol"], e["status"], e["checks"]) for e in provenance["symbols"]] == [
        (t, "single_source", [{"source": SECOND, "reason": reason}]) for t in ("AAA", "BBB", "CCC")]
    assert view["result"]["labels"] == ["single_source"]
    assert [row.labels for row in sessions(db)] == [["single_source"]]


def test_symbols_no_second_source_covers_stay_single_source_with_no_check(client, db, market, monkeypatch):
    """Coinbase and Kraken cover crypto pairs only: an equity session is checked against nothing."""
    assert set(shadow_runs.SECOND_SOURCES) == {"crypto"}
    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF)
    assert [(e["symbol"], e["status"], e["checks"]) for e in provenance_of(view)["symbols"]] == [
        (t, "single_source", []) for t in ("AAA", "BBB", "CCC")]
    assert view["result"]["labels"] == ["single_source"]


# --------------------------------------------------------------------------
# Sessions with two second sources
# --------------------------------------------------------------------------

UNAVAILABLE = ProviderError("the provider answered HTTP 503")
UNAVAILABLE_REASON = ("no data for any requested symbol: AAA: the provider answered HTTP 503; "
                      "BBB: the provider answered HTTP 503; CCC: the provider answered HTTP 503")


def test_closes_every_second_source_confirms_are_verified(client, db, market, monkeypatch):
    two_sources(monkeypatch, market)
    user, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF)
    provenance = provenance_of(view)

    owned = held(db, user)
    for entry in provenance["symbols"]:
        assert entry["status"] == "verified", entry
        # One check per second source, in SECOND_SOURCES' order, each on a dataset of its own.
        assert [(c["source"], c["close"], c["diff_bp"], c["agrees"]) for c in entry["checks"]] == [
            (SECOND, entry["close"], 0.0, True), (THIRD, entry["close"], 0.0, True)]
        assert [owned[c["dataset_id"]] for c in entry["checks"]] == [SECOND, THIRD]
    assert view["result"]["labels"] == []
    assert [row.labels for row in sessions(db)] == [[]]


def test_a_close_one_second_source_confirms_and_another_could_not_check_is_single_source(
        client, db, market, monkeypatch):
    """Verified means every second source was compared and agrees: SECOND
    agreeing is not enough while THIRD could not be compared."""
    two_sources(monkeypatch, market, third_error=UNAVAILABLE)
    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF)
    provenance = provenance_of(view)

    for entry in provenance["symbols"]:
        second, third = entry["checks"]
        assert (second["source"], second["close"], second["agrees"]) == (SECOND, entry["close"], True)
        assert third == {"source": THIRD, "reason": UNAVAILABLE_REASON}
        assert entry["status"] == "single_source", entry
    assert view["result"]["labels"] == ["single_source"]
    assert [row.labels for row in sessions(db)] == [["single_source"]]


def test_a_close_one_second_source_disputes_is_a_disagreement_though_another_confirms_it(
        client, db, market, monkeypatch):
    two_sources(monkeypatch, market, third={"BBB": 1.03})
    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF)
    entries = {e["symbol"]: e for e in provenance_of(view)["symbols"]}

    assert {t: e["status"] for t, e in entries.items()} == {"AAA": "verified", "BBB": "disagree", "CCC": "verified"}
    second, third = entries["BBB"]["checks"]
    assert (second["source"], second["agrees"]) == (SECOND, True)
    assert (third["source"], third["diff_bp"], third["agrees"]) == (THIRD, pytest.approx(300.0, rel=1e-9), False)
    assert view["result"]["labels"] == ["single_source", "sources_disagree"]
    assert [row.labels for row in sessions(db)] == [["single_source", "sources_disagree"]]


def test_a_symbol_is_verified_only_when_every_check_was_compared_and_agrees():
    agrees = {"source": SECOND, "dataset_id": "ds-a", "close": 1.0, "diff_bp": 0.0, "agrees": True}
    differs = {"source": THIRD, "dataset_id": "ds-b", "close": 1.03, "diff_bp": 300.0, "agrees": False}
    failed = {"source": THIRD, "reason": "the provider answered HTTP 503"}
    assert shadow_runs._status([agrees, {**agrees, "source": THIRD}]) == "verified"
    assert shadow_runs._status([agrees]) == "verified"
    assert shadow_runs._status([agrees, failed]) == "single_source"
    assert shadow_runs._status([failed]) == "single_source"
    assert shadow_runs._status([]) == "single_source"
    # A disagreement is reported whatever else the other sources found.
    assert shadow_runs._status([agrees, differs]) == "disagree"
    assert shadow_runs._status([{**failed, "source": SECOND}, differs]) == "disagree"


# --------------------------------------------------------------------------
# What the worker checks before it records a session
# --------------------------------------------------------------------------

def _entry(result, symbol):
    return next(e for e in result["provenance"]["symbols"] if e["symbol"] == symbol)


def _check(result, symbol):
    return _entry(result, symbol)["checks"][0]


def _primary_dataset(result):
    return result["market_data"]["datasets"][0]


def _second_close_made_up(result, symbol, close):
    """Report ``close`` as the second source's for ``symbol``, with the
    difference, agreement, status and labels it would give: a misreport
    every rule but the read-back holds together."""
    entry, check = _entry(result, symbol), _check(result, symbol)
    diff = shadow_runs._diff_bp(close, entry["close"])
    check.update(close=close, diff_bp=diff, agrees=diff <= shadow_runs.CROSS_CHECK_TOLERANCE_BP)
    entry["status"] = shadow_runs._status(entry["checks"])
    result["labels"] = sorted({*result["labels"]} - {"single_source", "sources_disagree"}
                              | shadow_runs._provenance_labels(result["provenance"]))


MISREPORTS = {
    "no-provenance": lambda r: r.pop("provenance"),
    "not-an-object": lambda r: r.update(provenance=[]),
    "an-older-scheme": lambda r: r["provenance"].update(scheme="qs-shadow-provenance-v1"),
    "the-last-scheme": lambda r: r["provenance"].update(scheme="qs-shadow-provenance-v3"),
    "instrument-missing": lambda r: _entry(r, "AAA").pop("instrument"),
    "instrument-unknown": lambda r: _entry(r, "AAA").update(instrument=None),
    "another-instrument-type": lambda r: _entry(r, "AAA")["instrument"].update(instrument_type="etf"),
    "another-currency": lambda r: _entry(r, "CCC")["instrument"].update(currency="EUR"),
    "another-exchange": lambda r: _entry(r, "BBB")["instrument"].update(exchange="LSE"),
    "datasets-unnamed": lambda r: r["market_data"].update(datasets=[]),
    "another-primary": lambda r: r["provenance"].update(primary="coinbase"),
    "looser-tolerance": lambda r: r["provenance"].update(tolerance_bp=1000.0),
    "extra-field": lambda r: r["provenance"].update(note="trust me"),
    "symbol-missing": lambda r: r["provenance"]["symbols"].pop(),
    "symbols-reordered": lambda r: r["provenance"]["symbols"].reverse(),
    "symbol-renamed": lambda r: _entry(r, "AAA").update(symbol="ZZZ"),
    "close-moved": lambda r: _entry(r, "AAA").update(close=_entry(r, "AAA")["close"] * 1.01),
    "status-unconfirmed": lambda r: _entry(r, "AAA").update(status="single_source"),
    "status-made-up": lambda r: _entry(r, "AAA").update(status="trusted"),
    "checks-dropped": lambda r: _entry(r, "AAA").update(checks=[]),
    "unknown-source": lambda r: _check(r, "AAA").update(source="nowhere"),
    "source-not-a-name": lambda r: _check(r, "AAA").update(source=["stand-in"]),
    "diff-understated": lambda r: _check(r, "BBB").update(diff_bp=50.0, agrees=True),
    "agreement-flipped": lambda r: _check(r, "BBB").update(agrees=True),
    "diff-not-a-float": lambda r: _check(r, "AAA").update(diff_bp=0),
    "second-close-moved": lambda r: _check(r, "AAA").update(close=_check(r, "AAA")["close"] * 1.02),
    "disagreement-hidden-by-a-made-up-close": lambda r: _second_close_made_up(r, "BBB", _entry(r, "BBB")["close"]),
    "agreeing-close-moved-and-recomputed": lambda r: _second_close_made_up(
        r, "AAA", _check(r, "AAA")["close"] * 1.001),
    "dataset-not-held": lambda r: _check(r, "AAA").update(dataset_id="ds-" + "0" * 60),
    "dataset-of-the-primary": lambda r: _check(r, "AAA").update(dataset_id=_primary_dataset(r)),
    "check-explained-away": lambda r: _entry(r, "BBB").update(checks=[{"source": SECOND, "reason": ""}]),
    "disagreement-unlabelled": lambda r: r.update(labels=[x for x in r["labels"] if x != "sources_disagree"]),
    "single-source-unlabelled": lambda r: r.update(labels=[x for x in r["labels"] if x != "single_source"]),
    "order-at-another-close": lambda r: r["orders"][0].update(reference_close=r["orders"][0]["reference_close"] + 1),
}


@pytest.mark.parametrize("change", MISREPORTS.values(), ids=MISREPORTS.keys())
def test_the_runtime_records_no_session_whose_provenance_a_job_process_misreports(
        client, db, market, monkeypatch, change):
    """BBB disagrees with the second source, AAA and CCC agree: each
    change makes the reported provenance one _cross_check could not give
    from the datasets it cites."""
    from test_trial_matrix import MisreportsItsResult

    second_source(monkeypatch, market, factors={"BBB": 1.03})
    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF, MisreportsItsResult(change))
    refused(view, 500, "The shadow session could not be recorded")
    assert sessions(db) == [] and orders(db) == []


def test_the_same_session_reported_as_it_ran_is_recorded(client, db, market, monkeypatch):
    """The control for the misreports above: no change, recorded."""
    from test_trial_matrix import MisreportsItsResult

    second_source(monkeypatch, market, factors={"BBB": 1.03})
    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF, MisreportsItsResult(lambda result: None))
    assert view["status"] == "succeeded", view
    assert [row.labels for row in sessions(db)] == [["single_source", "sources_disagree"]]


def _restated(result):
    """Give each symbol the status its checks give, and the session the
    labels those give: so only the checks themselves are misreported."""
    for entry in result["provenance"]["symbols"]:
        entry["status"] = shadow_runs._status(entry["checks"])
    result["labels"] = sorted({*result["labels"]} - {"single_source", "sources_disagree"}
                              | shadow_runs._provenance_labels(result["provenance"]))


def _rechecked(result, checks_of):
    for entry in result["provenance"]["symbols"]:
        entry["checks"] = checks_of(entry["checks"])
    _restated(result)


# THIRD could not be compared, SECOND agrees: every symbol is single_source.
TWO_SOURCE_MISREPORTS = {
    "a-source-left-out": lambda r: _rechecked(r, lambda checks: [c for c in checks if c["source"] == SECOND]),
    "a-source-stood-in-for-by-another": lambda r: _rechecked(r, lambda checks: [checks[0], dict(checks[0])]),
    "sources-out-of-order": lambda r: _rechecked(r, lambda checks: checks[::-1]),
    "a-source-added": lambda r: _rechecked(r, lambda checks: [*checks, {"source": THIRD, "reason": "again"}]),
}


@pytest.mark.parametrize("change", TWO_SOURCE_MISREPORTS.values(), ids=TWO_SOURCE_MISREPORTS.keys())
def test_a_job_process_cannot_choose_which_second_sources_a_symbol_is_checked_against(
        client, db, market, monkeypatch, change):
    """Each symbol carries one check per second source of its instrument
    type, in SECOND_SOURCES' order: leaving out the one that could not be
    compared, or citing the one that agreed twice, would make a symbol
    verified that every source has not confirmed."""
    from test_trial_matrix import MisreportsItsResult

    two_sources(monkeypatch, market, third_error=UNAVAILABLE)
    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF, MisreportsItsResult(change))
    refused(view, 500, "The shadow session could not be recorded")
    assert sessions(db) == [] and orders(db) == []


def test_the_same_two_source_session_reported_as_it_ran_is_recorded(client, db, market, monkeypatch):
    """The control for the misreports above: restated as it ran, recorded."""
    from test_trial_matrix import MisreportsItsResult

    two_sources(monkeypatch, market, third_error=UNAVAILABLE)
    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], AS_OF, MisreportsItsResult(_restated))
    assert view["status"] == "succeeded", view
    assert [row.labels for row in sessions(db)] == [["single_source"]]


# --------------------------------------------------------------------------
# Coinbase and Kraken for crypto pairs
# --------------------------------------------------------------------------

CRYPTO_DAY = dt.date(2026, 12, 15)
USD = {"instrument_type": "crypto", "exchange": "CCC", "currency": "USD"}
NO_SUCH_PAIR = {"error": ["EQuery:Unknown asset pair"]}  # as Kraken answers a pair it does not list


def coinbase(monkeypatch, answers):
    """Coinbase's fetch answering each pair from ``answers`` (candles, or an
    exception to raise); returns the calls it got."""
    calls = []

    def fetch(product, start, end):
        calls.append((product, start, end))
        answer = answers[product]
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(dataset_providers, "_coinbase_fetch", fetch)
    return calls


def kraken(monkeypatch, answers):
    """Kraken's fetch answering each pair from ``answers`` (its whole
    answer, or an exception to raise); returns the pairs it was asked for."""
    calls = []

    def fetch(symbol):
        calls.append(symbol)
        answer = answers[symbol]
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(dataset_providers, "_kraken_fetch", fetch)
    return calls


@pytest.fixture
def data(monkeypatch, tmp_path):
    from backend import config

    monkeypatch.setattr(config, "DATASET_ROOT", tmp_path / "datasets")
    return market_data.MarketData()


def test_crypto_closes_are_checked_against_coinbase_and_kraken_and_equities_against_nothing(monkeypatch, data):
    calls = coinbase(monkeypatch, {
        "BTC-USD": [candle("2026-12-16", 44500.0), candle("2026-12-15", 44238.6), candle("2026-12-14", 44000.0)],
        "ETH-USD": [candle("2026-12-15", 3162.0)],
        "SOL-USD": ProviderError("the provider lists no such pair"),
        "XRP-EUR": [candle("2026-12-15", 0.52)],
        "DOGE-USD": [candle("2026-12-14", 0.1)]})
    kraken_calls = kraken(monkeypatch, {
        # Kraken's answer runs past ``last`` into the day still trading, which it leaves out.
        "BTC-USD": kraken_answer([kcandle("2026-12-14", 44000.0), kcandle("2026-12-15", 44250.0),
                                  kcandle("2026-12-16", 44500.0)]),
        "ETH-USD": kraken_answer([kcandle("2026-12-15", 3101.0)], name="XETHZUSD"),
        "SOL-USD": kraken_answer([kcandle("2026-12-15", 120.3)], name="SOLUSD"),
        "XRP-EUR": kraken_answer([kcandle("2026-12-15", 0.52)], name="XXRPZEUR"),
        "DOGE-USD": NO_SUCH_PAIR})
    tickers = ["AAPL", "BTC-USD", "ETH-USD", "SOL-USD", "XRP-EUR", "DOGE-USD"]
    instruments = {"AAPL": {"instrument_type": "equity", "exchange": "NMS", "currency": "USD"},
                   **{t: USD for t in tickers[1:]}}  # XRP-EUR listed in USD: no comparison across currencies
    closes = {"AAPL": 190.0, "BTC-USD": 44237.8, "ETH-USD": 3100.0, "SOL-USD": 120.0, "XRP-EUR": 0.5,
              "DOGE-USD": 0.1}
    provenance = shadow_runs._cross_check(data, tickers, instruments, CRYPTO_DAY, closes)

    # One request each for the session's day, for the pairs only (a snapshot request sorts its symbols).
    assert calls == [(t, CRYPTO_DAY, dt.date(2026, 12, 16)) for t in sorted(tickers[1:])]
    assert kraken_calls == sorted(tickers[1:])
    entries = {e["symbol"]: e for e in provenance["symbols"]}
    assert [e["symbol"] for e in provenance["symbols"]] == tickers
    assert {t: e["status"] for t, e in entries.items()} == {
        "AAPL": "single_source", "BTC-USD": "verified", "ETH-USD": "disagree", "SOL-USD": "single_source",
        "XRP-EUR": "single_source", "DOGE-USD": "single_source"}
    assert entries["AAPL"]["checks"] == []
    # Both confirm BTC-USD: verified.
    btc, btc_kraken = entries["BTC-USD"]["checks"]
    assert (btc["source"], btc["close"], btc["agrees"]) == ("coinbase", 44238.6, True)
    assert math.isclose(btc["diff_bp"], (44238.6 / 44237.8 - 1) * 1e4, rel_tol=1e-12)
    assert (btc_kraken["source"], btc_kraken["close"], btc_kraken["agrees"]) == ("kraken", 44250.0, True)
    assert math.isclose(btc_kraken["diff_bp"], (44250.0 / 44237.8 - 1) * 1e4, rel_tol=1e-12)
    # Kraken confirms ETH-USD, Coinbase disputes it: a disagreement.
    eth, eth_kraken = entries["ETH-USD"]["checks"]
    assert (eth["close"], eth["agrees"]) == (3162.0, False) and eth["diff_bp"] == pytest.approx(200.0)
    assert (eth_kraken["source"], eth_kraken["close"], eth_kraken["agrees"]) == ("kraken", 3101.0, True)
    # Kraken confirms SOL-USD but Coinbase could not be compared: not verified.
    sol, sol_kraken = entries["SOL-USD"]["checks"]
    assert sol == {"source": "coinbase", "reason": "the provider lists no such pair"}
    assert (sol_kraken["source"], sol_kraken["close"], sol_kraken["agrees"]) == ("kraken", 120.3, True)
    assert entries["XRP-EUR"]["checks"] == [{"source": "coinbase", "reason": "quoted in EUR, not USD"},
                                            {"source": "kraken", "reason": "quoted in EUR, not USD"}]
    # Coinbase served it the day before only: each provider's own reason is passed on.
    assert entries["DOGE-USD"]["checks"] == [
        {"source": "coinbase", "reason": "no completed sessions in the requested range"},
        {"source": "kraken", "reason": "the provider lists no such pair"}]
    for entry in entries.values():
        assert entry["close"] == closes[entry["symbol"]]
    assert shadow_runs._provenance_labels(provenance) == {"single_source", "sources_disagree"}

    # Each provider's snapshot is stored and recorded for the worker to register, but never read.
    snapshot, kraken_snapshot = data.snapshots
    assert (snapshot["provider"], [s["dataset_id"] for s in snapshot["stored"]]) == ("coinbase", [btc["dataset_id"]])
    assert eth["dataset_id"] == btc["dataset_id"]  # one dataset of every pair Coinbase answered
    assert (kraken_snapshot["provider"], [s["dataset_id"] for s in kraken_snapshot["stored"]]) == (
        "kraken", [btc_kraken["dataset_id"]])
    assert eth_kraken["dataset_id"] == sol_kraken["dataset_id"] == btc_kraken["dataset_id"] != btc["dataset_id"]
    assert data.used == set() and data.record()["datasets"] == []
    assert snapshot["unavailable"] == {"DOGE-USD": "no completed sessions in the requested range",
                                       "SOL-USD": "the provider lists no such pair"}
    assert kraken_snapshot["unavailable"] == {"DOGE-USD": "the provider lists no such pair"}
    assert "SOL-USD" not in data.unavailable  # a second source's gap is not the session's


def test_a_session_whose_pairs_are_all_verified_is_not_single_source():
    agrees = [{"source": s, "dataset_id": f"ds-{s}", "close": 1.0, "diff_bp": 0.0, "agrees": True}
              for s in ("coinbase", "kraken")]
    provenance = {"symbols": [{"symbol": t, "status": "verified", "checks": agrees, "fallback": None}
                              for t in ("BTC-USD", "ETH-USD")], "replaced": [], "carried": []}
    assert shadow_runs._provenance_labels(provenance) == set()
    provenance["symbols"].append({"symbol": "SOL-USD", "status": "single_source",
                                  "checks": [agrees[0], {"source": "kraken", "reason": "no bar"}], "fallback": None})
    assert shadow_runs._provenance_labels(provenance) == {"single_source"}


def test_coinbase_failing_outright_leaves_every_pair_single_source_though_kraken_confirms_it(monkeypatch, data):
    coinbase(monkeypatch, {"BTC-USD": ProviderError("the provider answered HTTP 429"),
                           "ETH-USD": ProviderError("the provider failed (Timeout)")})
    kraken(monkeypatch, {"BTC-USD": kraken_answer([kcandle("2026-12-15", 44250.0)]),
                         "ETH-USD": kraken_answer([kcandle("2026-12-15", 3101.0)], name="XETHZUSD")})
    provenance = shadow_runs._cross_check(data, ["BTC-USD", "ETH-USD"], {"BTC-USD": USD, "ETH-USD": USD},
                                          CRYPTO_DAY, {"BTC-USD": 44237.8, "ETH-USD": 3100.0})
    reason = ("no data for any requested symbol: BTC-USD: the provider answered HTTP 429; "
              "ETH-USD: the provider failed (Timeout)")
    for entry in provenance["symbols"]:
        coinbase_check, kraken_check = entry["checks"]
        assert coinbase_check == {"source": "coinbase", "reason": reason}
        assert (kraken_check["source"], kraken_check["agrees"]) == ("kraken", True)
        assert entry["status"] == "single_source", entry
    [snapshot] = data.snapshots
    assert snapshot["provider"] == "kraken"


def test_both_venues_failing_outright_leave_every_pair_single_source_and_store_nothing(monkeypatch, data):
    coinbase(monkeypatch, {"BTC-USD": ProviderError("the provider answered HTTP 429")})
    kraken(monkeypatch, {"BTC-USD": ProviderError("the provider answered HTTP 520")})
    provenance = shadow_runs._cross_check(data, ["BTC-USD"], {"BTC-USD": USD}, CRYPTO_DAY, {"BTC-USD": 44237.8})
    [entry] = provenance["symbols"]
    assert (entry["status"], entry["checks"]) == ("single_source", [
        {"source": "coinbase", "reason": "no data for any requested symbol: BTC-USD: the provider answered HTTP 429"},
        {"source": "kraken", "reason": "no data for any requested symbol: BTC-USD: the provider answered HTTP 520"}])
    assert data.snapshots == []


def test_a_close_that_cannot_be_compared_is_not_compared(monkeypatch, data):
    coinbase(monkeypatch, {"BTC-USD": [candle("2026-12-15", 44238.6)]})
    kraken(monkeypatch, {"BTC-USD": kraken_answer([kcandle("2026-12-15", 44250.0)])})
    provenance = shadow_runs._cross_check(data, ["BTC-USD"], {"BTC-USD": USD}, CRYPTO_DAY, {"BTC-USD": math.nan})
    [entry] = provenance["symbols"]
    assert (entry["status"], entry["checks"]) == ("single_source", [
        {"source": "coinbase", "reason": "no positive close to compare with"},
        {"source": "kraken", "reason": "no positive close to compare with"}])
