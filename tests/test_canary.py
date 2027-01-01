# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Whether a shadow deployment has earned a canary (R7-B7):
services/canary.py and GET /api/research/strategy-deployments/{id}/canary.

The deployments are real starts. Their sessions are written straight to the
tables, as in test_shadow_tables, except where a test runs one; "now" is set
so that the last one's successor is not due yet.
"""
import datetime as dt
import json

import pytest

from backend.services import canary, market_data, strategy_deployments
from test_shadow_runs import deployed, run, sessions  # noqa: F401
from test_shadow_tables import hours_from_now, insert, session_row
from test_strategy_approvals import bearer, client, session  # noqa: F401
from test_strategy_deployments import URL, stop
from test_trial_evaluations import Session, db, make_user, market  # noqa: F401

LAST = dt.date(2026, 12, 30)  # the Wednesday; Thursday's session is due by Monday 2027-01-04's close, 21:00 UTC
AAPL = {"instrument_type": "equity", "exchange": "NMS", "currency": "USD"}


def at(monkeypatch, *when):
    monkeypatch.setattr(market_data, "utcnow", lambda: dt.datetime(*when, tzinfo=dt.timezone.utc))


def provenance(*instruments):
    return json.dumps({"scheme": "qs-shadow-provenance-v4", "symbols": [
        {"symbol": f"S{i}", "instrument": instrument} for i, instrument in enumerate(instruments)]})


@pytest.fixture
def started(client, db, market, monkeypatch):
    """A running deployment whose version itself allows a canary."""
    monkeypatch.setattr(strategy_deployments, "canary_reasons", lambda db, approval: ["instruments_not_determined"])
    at(monkeypatch, 2026, 12, 31, 12)
    return deployed(client, db, monkeypatch)


def record(db, started, count, late=(), odd=None, listed=(AAPL,)):
    """``count`` sessions up to LAST, those numbered in ``late`` late, and
    the ones in ``odd`` ({number: provenance}) with another provenance."""
    user, deployment = started
    days = [LAST - dt.timedelta(days=count - n) for n in range(1, count + 1)]
    for n, day in enumerate(days, 1):
        insert(db, "shadow_sessions", session_row(
            user, deployment["strategy_version_id"], deployment["id"], id=f"s{n}", seq=n, as_of=day.isoformat(),
            follows=n - 1 or None, previous_as_of=days[n - 2].isoformat() if n > 1 else None, job_id=f"job-{n}",
            deadline_at=hours_from_now(-1 if n in late else 1),
            provenance=(odd or {}).get(n, provenance(*listed))))
    db.commit()


def read(client, started):
    user, deployment = started
    response = client.get(f"{URL}/{deployment['id']}/canary", headers=session(client, user))
    assert response.status_code == 200, response.text
    return response.json()


def test_twenty_sessions_in_a_row_on_time_are_enough(client, db, started):
    record(db, started, 20)
    assert read(client, started) == {"deployment_id": started[1]["id"], "ready": True, "reasons": [],
                                     "sessions_on_time": 20, "sessions_needed": 20, "price_unit": "USD",
                                     "currency": "USD"}


@pytest.mark.parametrize("count, late, on_time", [(19, (), 19), (25, (6,), 19), (25, (25,), 0), (25, (3, 9), 16)])
def test_a_late_session_starts_the_count_again(client, db, started, count, late, on_time):
    record(db, started, count, late)
    found = read(client, started)
    assert (found["ready"], found["sessions_on_time"]) == (False, on_time)
    assert found["reasons"] == (["too_few_sessions"] if on_time else ["instruments_not_determined",
                                                                       "too_few_sessions"])


def test_sessions_before_the_ones_that_count_do_not_matter(client, db, started):
    record(db, started, 25, late=(5,), odd={1: provenance({**AAPL, "currency": "EUR"}), 4: json.dumps({"symbols": []})})
    assert read(client, started)["ready"] is True


def test_an_overdue_session_leaves_no_record(client, db, started, monkeypatch):
    record(db, started, 20)
    at(monkeypatch, 2027, 1, 4, 21)
    assert read(client, started)["ready"] is True                  # due by then, so not late yet
    at(monkeypatch, 2027, 1, 4, 21, 1)
    found = read(client, started)
    assert (found["sessions_on_time"], found["reasons"]) == (
        0, ["instruments_not_determined", "session_overdue", "too_few_sessions"])


def test_a_deployment_that_was_stopped_is_not_ready(client, db, started, monkeypatch):
    record(db, started, 20)
    user, deployment = started
    stopped = stop(client, user, deployment["id"]).json()
    at(monkeypatch, 2027, 3, 1)                                     # it owes no more sessions
    found = read(client, started)
    assert (found["sessions_on_time"], found["reasons"]) == (20, ["not_running"])
    assert client.get(f"{URL}/{stopped['id']}/canary", headers=session(client, user)).status_code == 404


def instrument(**changes):
    return {**AAPL, **changes}


@pytest.mark.parametrize("listed, reasons, currency", [
    ((AAPL, instrument(instrument_type="etf"), instrument(instrument_type="crypto", exchange="CCC")), [], "USD"),
    ((instrument(currency="GBp"),), [], "GBP"),
    ((instrument(currency="JPY"),), [], "JPY"),
    *[((AAPL, instrument(instrument_type=kind)), ["instrument_not_tradeable"], "USD")
      for kind in ("index", "fund", "future", "fx", "warrant")],
    ((AAPL, instrument(currency="EUR")), ["mixed_currency"], None),
    ((instrument(currency="GBP"), instrument(currency="GBp")), ["mixed_currency"], None),  # pounds added to pence
    ((instrument(currency="XAU"),), ["currency_not_supported"], None),
    ((instrument(instrument_type="index", currency="XAU"),), ["currency_not_supported", "instrument_not_tradeable"],
     None)])
def test_what_it_trades_must_be_something_the_paper_account_can_hold(client, db, started, listed, reasons, currency):
    record(db, started, 20, listed=listed)
    found = read(client, started)
    assert (found["reasons"], found["currency"], found["ready"]) == (reasons, currency, not reasons)
    assert found["price_unit"] == (currency and listed[0]["currency"])       # pence, where the currency is pounds


@pytest.mark.parametrize("odd, reason", [
    (provenance({**AAPL, "currency": "CAD"}), "mixed_currency"),                       # it changed since
    (json.dumps({"scheme": "qs-shadow-provenance-v3", "symbols": [{"symbol": "S0"}]}), "instruments_not_determined"),
    (json.dumps({"scheme": "qs-shadow-provenance-v4", "symbols": [{"symbol": "S0", "instrument": None}]}),
     "instruments_not_determined")])
def test_every_session_that_counts_must_say_the_same(client, db, started, odd, reason):
    record(db, started, 20, odd={1: odd})
    assert read(client, started)["reasons"] == [reason]


def test_the_version_s_own_reasons_are_read_again(client, db, started, monkeypatch):
    record(db, started, 20)
    monkeypatch.setattr(strategy_deployments, "canary_reasons",
                        lambda db, approval: ["instruments_not_determined", "shorting", "validated_before_bar_checks"])
    assert read(client, started)["reasons"] == ["shorting", "validated_before_bar_checks"]


def test_a_session_records_what_its_symbols_are(client, db, market, monkeypatch):
    user, deployment = deployed(client, db, monkeypatch)
    assert read(client, (user, deployment))["sessions_on_time"] == 0
    assert run(db, deployment["id"], "2024-02-21")["status"] == "succeeded"
    [row] = sessions(db)
    listed = [entry["instrument"] for entry in row.provenance["symbols"]]
    assert [(i["instrument_type"], i["currency"]) for i in listed] == [("equity", "USD")] * 3
    assert all(set(i) == {"instrument_type", "exchange", "currency"} for i in listed)
    assert canary._instruments([row.provenance]) == (set(), "USD")


def test_only_the_owner_reads_it(client, db, started):
    user, deployment = started
    url = f"{URL}/{deployment['id']}/canary"
    assert client.get(url, headers=session(client, make_user(db, "stranger@example.com"))).status_code == 404
    assert client.get(f"{URL}/no-such/canary", headers=session(client, user)).status_code == 404
    client.cookies.clear()
    assert client.get(url).status_code == 401
    assert client.get(url, headers=bearer(user)).json()["reasons"] == ["instruments_not_determined",
                                                                       "too_few_sessions"]
