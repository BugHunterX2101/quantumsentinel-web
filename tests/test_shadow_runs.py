# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Shadow sessions (R7-3b): services/shadow_runs.py, run as a
``shadow_session`` job by the strategy runtime's worker.

The versions are validated, graded, approved and started as in
test_strategy_deployments, on the synthetic market of test_trial_evaluations:
business days 2023-01-02 to 2024-03-29, so Good Friday 2024-03-29 has a bar,
and "now" is 2024-03-31. The validation set the EQUITY_EOD holdout at
2023-12-01, so every session here reads past it. Live quotes are faked
(conftest blocks the network).
"""
import datetime as dt

import numpy as np
import pandas as pd
import pytest
import requests
import yfinance
from sqlalchemy import select, text
from sqlalchemy.orm import sessionmaker

from backend import models, worker
from backend.services import (dataset_holdouts, dataset_providers, dataset_registry, live_quotes, market_data,
                              research_jobs, shadow_runs, shadow_scheduler)
from backend.services.research_tasks import TaskError
from market_helpers import fake_market
from research_job_helpers import InlineJobProcess
from test_holdout_evaluation import evaluator
from test_strategy_approvals import client  # noqa: F401
from test_strategy_deployments import CAPITAL, _insert, approved, start, stop
from test_trial_evaluations import SYMBOLS, Session, db, make_user, market  # noqa: F401

YAHOO_FETCH = dataset_providers._yahoo_fetch  # the production fetch, before a fixture replaces it
QUOTED_AT = 1_708_549_200  # 2024-02-21T21:00:00Z
QUOTE = {"price": 123.45, "source": "yahoo_quote", "at": "2024-02-21T21:00:00+00:00"}


@pytest.fixture(autouse=True)
def quotes(monkeypatch):
    """Every symbol is quoted at 123.45 as of QUOTED_AT, but those a test
    adds to the returned set. The quote API gives no previous close (a test
    of the fallback fakes live_quotes.session_quote itself)."""
    missing = set()
    monkeypatch.setattr(live_quotes, "live_quote", lambda asset: None if asset in missing else (123.45, QUOTED_AT))
    monkeypatch.setattr(live_quotes, "session_quote", lambda asset: None)
    return missing


def deployed(client, db, monkeypatch, user=None):
    """A started deployment of an approved version: (user, deployment view)."""
    user, _, approval = approved(client, db, monkeypatch, user=user)
    response = start(client, user, approval["id"])
    assert response.status_code == 201, response.text
    db.rollback()
    return user, response.json()


def windowed(market):
    """The fake fetch ``market``, cut to the days asked for (``end``
    exclusive) as Yahoo cuts them, so reads of two windows store two
    datasets."""
    def fetch(symbol, start, end):
        frame, meta = market(symbol, start, end)
        days = frame.index.date
        return frame[(days >= start) & (days < end)], meta
    return fetch


def runtime(db, job_process=None):
    return evaluator(db, job_process, role=research_jobs.RUNTIME_ROLE)


def finish(db, job_id, job_process=None):
    assert runtime(db, job_process).run_once() is True
    db.expire_all()
    return research_jobs.view(db, db.get(models.ResearchJob, job_id))


def run(db, deployment_id, as_of, job_process=None):
    """Queue the session ``as_of`` (None: the deployment's first, on a date
    the runtime picks) and run it on the runtime; its final view."""
    day = None if as_of is None else dt.date.fromisoformat(as_of)
    return finish(db, shadow_runs.queue(db, deployment_id, day).id, job_process)


def refused(view, status, detail):
    assert (view["status"], view["error"]["status_code"]) == ("failed", status), view
    assert detail in view["error"]["detail"], view


def sessions(db):
    db.rollback()
    return db.execute(select(models.ShadowSession)
                      .order_by(models.ShadowSession.deployment_id, models.ShadowSession.seq)).scalars().all()


def orders(db):
    db.rollback()
    return db.execute(select(models.ShadowOrder)
                      .order_by(models.ShadowOrder.as_of, models.ShadowOrder.symbol)).scalars().all()


def audits(db, user):
    db.rollback()
    return db.execute(select(models.AuditLog.resource_id, models.AuditLog.metadata_json)
                      .where(models.AuditLog.user_id == user.id, models.AuditLog.action == "SHADOW_SESSION")
                      .order_by(models.AuditLog.created_at)).all()


class Meanwhile(InlineJobProcess):
    """Does ``action`` as the job process starts, as another process could."""

    def __init__(self, action):
        self.action = action

    def run(self, target, params, timeout, on_tick, tick_seconds=1.0, *, holdouts=None, prepared=None):
        self.action()
        return super().run(target, params, timeout, on_tick, tick_seconds, holdouts=holdouts, prepared=prepared)


# --------------------------------------------------------------------------
# Running sessions
# --------------------------------------------------------------------------

def test_the_runtime_continues_a_deployments_book_one_session_after_another(client, db, market, monkeypatch):
    user, deployment = deployed(client, db, monkeypatch)

    # BBB's averages cross up on 2024-02-21, so the strategy buys it.
    market.calls.clear()
    first = run(db, deployment["id"], "2024-02-21")
    assert first["status"] == "succeeded", first
    # The deployment's period (a year) before the session, cut at the session.
    assert {(start, end) for _, start, end in market.calls} == {(dt.date(2023, 2, 15), dt.date(2024, 4, 1))}
    one = first["result"]
    assert {k: one[k] for k in ("deployment_id", "strategy_version_id", "seq", "as_of", "previous_as_of",
                                "deadline_at", "markets", "late", "cash", "equity")} == {
        "deployment_id": deployment["id"], "strategy_version_id": deployment["strategy_version_id"], "seq": 1,
        "as_of": "2024-02-21", "previous_as_of": None,
        "deadline_at": "2024-02-22T21:00:00+00:00",  # the next NYSE close
        "markets": ["US"],
        "late": True,  # the database's clock is long past it
        "cash": CAPITAL, "equity": CAPITAL}  # the first session starts flat
    assert one["labels"] == ["single_source"]
    assert [(o["symbol"], o["quantity"] > 0) for o in one["orders"]] == [("BBB", True)]
    for order in one["orders"]:
        assert order["quote"] == QUOTE
    # The holdout covers the session but does not cut it: the runtime applies none.
    assert dataset_holdouts.current(db)["EQUITY_EOD"] == dt.date(2023, 12, 1)
    report = one["market_data"]
    assert (report["until"], report["holdouts"]) == ("2024-02-21", {})
    held = set(db.execute(select(models.UserDataset.dataset_id)
                          .where(models.UserDataset.user_id == user.id)).scalars())
    assert report["datasets"] and set(report["datasets"]) <= held

    [row] = sessions(db)
    assert (row.id, row.seq, row.follows, row.as_of, row.previous_as_of, row.deployment_action, row.job_id,
            row.late, row.execution_environment, row.fill_model, row.labels, row.dataset_ids, row.markets) == (
        one["shadow_session"], 1, None, dt.date(2024, 2, 21), None, "started", first["job_id"], True,
        "SIMULATION", "next_bar_close", ["single_source"], report["datasets"], ["US"])
    assert row.deadline_at == dt.datetime(2024, 2, 22, 21, tzinfo=dt.timezone.utc)
    assert len(row.bars_sha256) == 64 and row.end_state["version"] == 1
    staged = {t: q for t, q in row.end_state["orders"]}
    assert [(o.symbol, o.quantity, o.reference_close, o.quote_price, o.quote_source) for o in orders(db)] == [
        (o["symbol"], o["quantity"], o["reference_close"], 123.45, "yahoo_quote") for o in one["orders"]]
    assert {o["symbol"]: o["quantity"] for o in one["orders"]} == {t: q for t, q in staged.items() if q}

    # The next session fills what the last one staged, at its own close.
    second = run(db, deployment["id"], "2024-02-22")
    assert second["status"] == "succeeded", second
    two = second["result"]
    assert (two["seq"], two["previous_as_of"], two["deadline_at"]) == (2, "2024-02-21", "2024-02-23T21:00:00+00:00")
    first_row, second_row = sessions(db)
    assert (second_row.seq, second_row.follows, second_row.previous_as_of) == (2, 1, dt.date(2024, 2, 21))
    held = {t: q for t, q in second_row.end_state["positions"] if q}
    assert held.keys() == staged.keys()
    for ticker, quantity in staged.items():
        assert held[ticker] == pytest.approx(quantity, rel=1e-12)
    assert two["cash"] < CAPITAL and two["orders"] == []
    assert [(resource, details["seq"], details["as_of"], details["late"]) for resource, details in audits(db, user)] \
        == [(first_row.id, 1, "2024-02-21", True), (second_row.id, 2, "2024-02-22", True)]


def test_a_long_only_strategy_intends_no_sell_past_what_it_holds(client, db, market, monkeypatch):
    """AAA's averages cross down on 2024-03-21. From a flat book the engine
    stages a sell that its fill will cut to nothing (no new short), so the
    session records no order, and keeps the engine's own in its book."""
    _, deployment = deployed(client, db, monkeypatch)
    done = run(db, deployment["id"], "2024-03-21")
    assert (done["status"], done["result"]["orders"]) == ("succeeded", []), done
    [row] = sessions(db)
    [(ticker, quantity)] = row.end_state["orders"]
    assert ticker == "AAA" and quantity < 0
    assert orders(db) == []


def test_an_order_with_no_live_quote_is_still_recorded_and_labelled(client, db, market, monkeypatch, quotes):
    _, deployment = deployed(client, db, monkeypatch)
    quotes.update(SYMBOLS)
    done = run(db, deployment["id"], "2024-02-21")
    assert done["status"] == "succeeded", done
    assert done["result"]["labels"] == ["no_quote", "single_source"]
    assert done["result"]["orders"] and all(o["quote"] is None for o in done["result"]["orders"])
    assert all((o.quote_price, o.quote_at, o.quote_source) == (None, None, None) for o in orders(db))


# --------------------------------------------------------------------------
# A deployment's first session, on a date the runtime picks
# --------------------------------------------------------------------------

def test_a_deployments_first_session_takes_the_newest_session_it_can_still_act_on(client, db, market, monkeypatch):
    """"Now" is Sunday 2024-03-31 12:00 UTC: the newest session whose bar is
    final is Maundy Thursday's (Good Friday's bar is no NYSE session), and it
    fills at Easter Monday's close, which has not passed."""
    user, deployment = deployed(client, db, monkeypatch)
    job = shadow_runs.queue(db, deployment["id"], None)
    assert shadow_runs.queue(db, deployment["id"], None).id == job.id
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", windowed(market))
    market.calls.clear()
    done = finish(db, job.id)
    assert done["status"] == "succeeded", done
    one = done["result"]
    assert {k: one[k] for k in ("seq", "as_of", "previous_as_of", "deadline_at", "markets", "cash")} == {
        "seq": 1, "as_of": "2024-03-28", "previous_as_of": None, "deadline_at": "2024-04-01T20:00:00+00:00",
        "markets": ["US"], "cash": CAPITAL}
    # A month read only to learn where the universe trades, then the session's own year, cut at its date.
    probe = [(t, dt.date(2024, 2, 23), dt.date(2024, 4, 1)) for t in SYMBOLS]
    own = [(t, dt.date(2023, 3, 22), dt.date(2024, 4, 1)) for t in SYMBOLS]
    assert sorted(market.calls) == sorted(probe + own)
    # Both reads are registered with the job, so the session accounts for every read; it ran on its own.
    db.rollback()
    registered = dict(db.execute(select(models.DatasetVersion.dataset_id, models.DatasetVersion.coverage_start)
                                 .join(models.UserDataset,
                                       models.UserDataset.dataset_id == models.DatasetVersion.dataset_id)
                                 .where(models.UserDataset.user_id == user.id,
                                        models.UserDataset.job_id == job.id)).all())
    assert sorted(registered.values()) == [dt.date(2023, 3, 22), dt.date(2024, 2, 23)]
    assert [registered[d] for d in one["market_data"]["datasets"]] == [dt.date(2023, 3, 22)]
    [row] = sessions(db)
    assert (row.seq, row.as_of, row.previous_as_of, row.markets) == (1, dt.date(2024, 3, 28), None, ["US"])
    assert [(resource, details["as_of"]) for resource, details in audits(db, user)] == [(row.id, "2024-03-28")]

    # Only the first session is dated by the runtime.
    refused(run(db, deployment["id"], None), 422, "Only a deployment's first session can be queued without its "
                                                  "date; this one has run the session of 2024-03-28")
    assert [s.as_of.isoformat() for s in sessions(db)] == ["2024-03-28"]


@pytest.mark.parametrize("markets, now, expected", [
    # NYSE's bar of Easter Monday is final at midnight in New York, and fills at Tuesday's close.
    (["US"], dt.datetime(2024, 4, 2, 4, tzinfo=dt.timezone.utc), dt.date(2024, 4, 1)),
    (["US"], dt.datetime(2024, 3, 31, 12, tzinfo=dt.timezone.utc), dt.date(2024, 3, 28)),
    (["US"], dt.datetime(2024, 4, 2, 3, 59, tzinfo=dt.timezone.utc),
     "The newest session every market shares, 2024-03-28, fills at a close that has passed"),
    # XETRA is closed on Easter Monday, so the two markets share no session between Thursday and Tuesday.
    (["US", "XETRA"], dt.datetime(2024, 4, 2, 5, tzinfo=dt.timezone.utc),
     "The newest session every market shares, 2024-03-28, fills at a close that has passed"),
    (["US", "XETRA"], dt.datetime(2024, 4, 3, 5, tzinfo=dt.timezone.utc), dt.date(2024, 4, 2)),
    # Tuesday's bar is final in Frankfurt at 22:00 UTC but not in New York until 04:00: it waits for both.
    (["US", "XETRA"], dt.datetime(2024, 4, 2, 23, tzinfo=dt.timezone.utc),
     "The newest session every market shares, 2024-03-28, fills at a close that has passed"),
    # India's calendar ends with 2026 here.
    (["INDIA", "US"], dt.datetime(2027, 1, 20, 12, tzinfo=dt.timezone.utc),
     "No session that every market (INDIA, US) shares is known in the 14 days before 2027-01-20"),
])
def test_a_first_session_acts_on_the_newest_shared_session_whose_fill_is_ahead(india_ends_in_2026, markets, now,
                                                                                expected):
    if isinstance(expected, dt.date):
        assert shadow_runs.first_session(markets, now) == expected
        return
    with pytest.raises(TaskError) as waits:
        shadow_runs.first_session(markets, now)
    assert waits.value.status_code == 409 and expected in waits.value.detail


def test_a_first_session_whose_markets_change_between_its_two_reads_runs_again(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    learned = shadow_runs._markets
    reads = []

    def markets(tickers, instruments):
        reads.append(tickers)
        found = learned(tickers, instruments)
        return found if len(reads) == 1 else sorted({*found, "XETRA"})

    monkeypatch.setattr(shadow_runs, "_markets", markets)
    refused(run(db, deployment["id"], None), 409,
            "The universe's markets changed between two reads of its prices; run it again")
    assert len(reads) == 2 and sessions(db) == [] and orders(db) == []


@pytest.mark.parametrize("field, value", [
    ("previous_as_of", "2024-03-27"), ("as_of", "2024-03-27"), ("markets", ["XETRA"])])
def test_the_runtime_records_no_first_session_a_job_process_misreports(client, db, market, monkeypatch,
                                                                      field, value):
    """A dated session is checked against its date; a first session, which
    picks its own, against the calendars of the markets it reports, and it
    continues no book."""
    from test_trial_matrix import MisreportsItsResult

    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], None, MisreportsItsResult(lambda result: result.update({field: value})))
    refused(view, 500, "The shadow session could not be recorded")
    assert sessions(db) == [] and orders(db) == []


def test_a_first_session_is_never_given_a_book_to_continue(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    job = shadow_runs.queue(db, deployment["id"], None)
    prepared = shadow_runs.inputs(db, job)
    db.rollback()
    assert prepared["previous"] is None
    book = {"seq": 1, "as_of": "2024-03-27", "end_state": {}}
    with pytest.raises(TaskError) as given:
        shadow_runs.shadow_session(job.params_json, {**prepared, "previous": book})
    assert (given.value.status_code, given.value.detail) == (
        500, "The shadow session was given a book to continue without its date")


# --------------------------------------------------------------------------
# Sessions that cannot run, yet or ever
# --------------------------------------------------------------------------

def test_a_session_that_cannot_run_yet_is_refused_and_can_be_queued_again(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    refused(run(db, deployment["id"], "2024-04-01"), 409, "The prices of 2024-04-01 are not all published yet")
    assert run(db, deployment["id"], "2024-03-25")["status"] == "succeeded"
    refused(run(db, deployment["id"], "2024-03-27"), 409,
            "The session of 2024-03-26 comes before 2024-03-27 and has not run")
    assert run(db, deployment["id"], "2024-03-26")["result"]["seq"] == 2
    assert run(db, deployment["id"], "2024-03-27")["result"]["seq"] == 3
    assert [(s.seq, s.as_of.isoformat()) for s in sessions(db)] == [
        (1, "2024-03-25"), (2, "2024-03-26"), (3, "2024-03-27")]


def test_a_session_already_run_or_before_the_last_is_refused_for_good(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], "2024-03-25")["status"] == "succeeded"
    for again in ("2024-03-25", "2024-03-22"):
        refused(run(db, deployment["id"], again), 422,
                f"The deployment has already run the session of 2024-03-25, which is not before {again}")
    assert [s.as_of.isoformat() for s in sessions(db)] == ["2024-03-25"]


def test_a_bar_on_a_day_the_market_was_closed_is_never_a_session(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    refused(run(db, deployment["id"], "2024-03-29"), 422, "AAA has a bar on 2024-03-29, a day its market was closed")
    assert sessions(db) == []
    done = run(db, deployment["id"], "2024-03-28")
    assert done["result"]["deadline_at"] == "2024-04-01T20:00:00+00:00"  # past Good Friday and the weekend


@pytest.fixture
def longer_market(monkeypatch, tmp_path):
    """The synthetic market a week longer, to 2024-04-05: Good Friday's bar
    now lies between two sessions."""
    days = pd.bdate_range("2023-01-02", "2024-04-05")
    rng = np.random.default_rng(23)
    data = {}
    for i, t in enumerate(SYMBOLS):
        data[("Close", t)] = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(days))))
        data[("Volume", t)] = 1e6 + i
    return fake_market(monkeypatch, tmp_path, pd.DataFrame(data, index=days))


def test_a_closed_day_bar_after_the_last_session_is_refused_for_good_not_waited_for(
        client, db, longer_market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], "2024-03-28")["status"] == "succeeded"
    refused(run(db, deployment["id"], "2024-04-01"), 422,
            "The prices hold a bar on 2024-03-29, which is not known to be a session of their market")
    assert [s.as_of.isoformat() for s in sessions(db)] == ["2024-03-28"]


@pytest.fixture
def lagging_market(monkeypatch, tmp_path):
    """The synthetic market to 2024-03-28, on which BBB's bar of that day is
    not published yet while AAA's and CCC's are."""
    days = pd.bdate_range("2023-01-02", "2024-03-28")
    rng = np.random.default_rng(23)
    data = {}
    for i, t in enumerate(SYMBOLS):
        data[("Close", t)] = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(days))))
        data[("Volume", t)] = 1e6 + i
    frame = pd.DataFrame(data, index=days)
    frame.loc[days[-1], ("Close", "BBB")] = np.nan
    return fake_market(monkeypatch, tmp_path, frame)


def test_a_session_waits_for_every_symbols_bar_and_never_carries_one_forward(
        client, db, lagging_market, monkeypatch):
    """A symbol whose bar is late holds the session back (it may be queued
    again), rather than running it on that symbol's previous close."""
    _, deployment = deployed(client, db, monkeypatch)
    refused(run(db, deployment["id"], "2024-03-28"), 409, "The prices of 2024-03-28 are not all published yet")
    assert sessions(db) == [] and orders(db) == []
    assert run(db, deployment["id"], "2024-03-27")["status"] == "succeeded"


@pytest.fixture
def outage(monkeypatch):
    """Make Yahoo unreachable for the symbols passed (every symbol if none):
    their reads go through the production fetch, whose yfinance call raises
    a connection error, as it does when the network or Yahoo is down.
    Returns the fetch it replaced, to end the outage with."""
    def down(*symbols):
        fake = dataset_providers._yahoo_fetch

        def fetch(symbol, start, end):
            return (YAHOO_FETCH if not symbols or symbol in symbols else fake)(symbol, start, end)

        def history(self, *args, **kwargs):
            raise requests.exceptions.ConnectionError("network down")

        monkeypatch.setattr(dataset_providers, "_yahoo_fetch", fetch)
        monkeypatch.setattr(yfinance.Ticker, "history", history)
        return fake
    return down


def test_a_provider_outage_holds_a_session_back_until_the_provider_answers(
        client, db, market, monkeypatch, outage):
    """Decision 7 retries a provider's errors until the deadline: an outage
    refuses the session with 409, the scheduler queues it again after its
    pause, and it runs once Yahoo answers. It was refused for good (422)."""
    user, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], "2024-03-25")["status"] == "succeeded"
    working = outage()
    refused(run(db, deployment["id"], "2024-03-26"), 409,
            "The prices could not be read now: no data for any requested symbol: "
            "AAA: the provider failed (ConnectionError)")
    assert [s.as_of.isoformat() for s in sessions(db)] == ["2024-03-25"]
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", working)
    later = research_jobs.utcnow() + shadow_scheduler.RETRY_PAUSE
    monkeypatch.setattr(research_jobs, "utcnow", lambda: later)
    db.rollback()
    assert shadow_scheduler.due(db, deployment["id"], user.id) == (True, dt.date(2024, 3, 26))
    db.rollback()
    assert run(db, deployment["id"], "2024-03-26")["status"] == "succeeded"
    assert [s.as_of.isoformat() for s in sessions(db)] == ["2024-03-25", "2024-03-26"]


def test_one_symbols_outage_holds_a_session_back_not_read_as_a_market_no_calendar_covers(
        client, db, market, monkeypatch, outage):
    """Yahoo failing for one symbol leaves it out of the frame. That read as
    a symbol no market calendar covers, and refused the session for good."""
    _, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], "2024-03-25")["status"] == "succeeded"
    working = outage("BBB")
    view = run(db, deployment["id"], "2024-03-26")
    refused(view, 409, "The prices could not be read now: BBB: the provider failed (ConnectionError)")
    assert "AAA" not in view["error"]["detail"] and "calendar" not in view["error"]["detail"]
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", working)
    assert run(db, deployment["id"], "2024-03-26")["status"] == "succeeded"


def test_a_first_session_waits_out_an_outage(client, db, market, monkeypatch, outage):
    _, deployment = deployed(client, db, monkeypatch)
    working = outage("CCC")
    refused(run(db, deployment["id"], None), 409, "The prices could not be read now: CCC: the provider failed")
    assert sessions(db) == []
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", working)
    assert run(db, deployment["id"], None)["status"] == "succeeded"


def test_a_day_that_is_not_a_session_is_refused_for_good_not_waited_for(client, db, market, monkeypatch):
    """No bar will ever come for a Saturday, so it is never queued again."""
    _, deployment = deployed(client, db, monkeypatch)
    refused(run(db, deployment["id"], "2024-03-23"), 422, "2024-03-23 is not a known")
    assert sessions(db) == []


def test_a_session_whose_previous_bar_is_gone_from_the_new_snapshot_is_not_run(
        client, db, market, monkeypatch, tmp_path):
    """The stored book is restated by the ratio of the closes of the last
    session in the two snapshots; without that session's bar the ratio would
    be another day's, so the session waits rather than mis-scale the book."""
    _, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], "2024-03-26")["status"] == "succeeded"
    days = pd.bdate_range("2023-01-02", "2024-03-29")
    rng = np.random.default_rng(23)
    data = {}
    for i, t in enumerate(SYMBOLS):
        data[("Close", t)] = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(days))))
        data[("Volume", t)] = 1e6 + i
    frame = pd.DataFrame(data, index=days)
    frame.loc[pd.Timestamp("2024-03-26"), ("Close", "BBB")] = np.nan
    fake_market(monkeypatch, tmp_path, frame)
    refused(run(db, deployment["id"], "2024-03-27"), 409,
            "The prices of 2024-03-26, the deployment's last session, are not all in today's data")
    assert [s.as_of.isoformat() for s in sessions(db)] == ["2024-03-26"]


def test_the_deadline_is_the_earliest_next_close_over_the_universes_markets():
    us = {"instrument_type": "equity", "exchange": "NMS", "currency": "USD"}
    de = {"instrument_type": "equity", "exchange": "GER", "currency": "EUR"}
    # After Maundy Thursday, NYSE reopens on Easter Monday and XETRA a day later.
    assert shadow_runs._deadline(["AAA", "SAP.DE"], {"AAA": us, "SAP.DE": de}, dt.date(2024, 3, 28)) == (
        dt.datetime(2024, 4, 1, 20, tzinfo=dt.timezone.utc), ["US", "XETRA"])
    assert shadow_runs._deadline(["SAP.DE", "AAA"], {"AAA": us, "SAP.DE": de}, dt.date(2024, 4, 2))[0] == (
        dt.datetime(2024, 4, 3, 15, 30, tzinfo=dt.timezone.utc))
    # Easter Monday is no session of the universe: XETRA is closed.
    with pytest.raises(TaskError) as holiday:
        shadow_runs._deadline(["AAA", "SAP.DE"], {"AAA": us, "SAP.DE": de}, dt.date(2024, 4, 1))
    assert (holiday.value.status_code, holiday.value.detail) == (
        422, "2024-04-01 is not a known XETRA session followed by a known one")
    with pytest.raises(TaskError) as uncovered:
        shadow_runs._deadline(["AAA", "X"], {"AAA": us, "X": {**us, "exchange": "XYZ"}}, dt.date(2024, 3, 28))
    assert (uncovered.value.status_code, uncovered.value.detail) == (
        422, "No market calendar covers X, so its sessions cannot be known")
    # A result's deadline is checked against the one the markets it reports give (finalize_job).
    for day in (dt.date(2024, 3, 28), dt.date(2024, 4, 2)):
        assert shadow_runs._deadline_of(["US", "XETRA"], day) == shadow_runs._deadline(
            ["AAA", "SAP.DE"], {"AAA": us, "SAP.DE": de}, day)[0]
    assert shadow_runs._deadline_of(["XETRA"], dt.date(2024, 3, 28)) == dt.datetime(2024, 4, 2, 15, 30,
                                                                                    tzinfo=dt.timezone.utc)
    for markets in (["XETRA", "US"], ["US", "US"], [], None, "US", [1], ["MARS"]):
        assert shadow_runs._deadline_of(markets, dt.date(2024, 3, 28)) is None, markets
    assert shadow_runs._deadline_of(["US", "XETRA"], dt.date(2024, 4, 1)) is None


def test_a_session_records_the_risk_the_engine_measured_on_its_bar(client, db, market, monkeypatch):
    """A holding the session sells at its close is measured before it is sold,
    as validation measures it, though the book it ends with holds nothing."""
    _, deployment = deployed(client, db, monkeypatch)
    day, held, sold = dt.date(2024, 2, 21), None, None
    while sold is None:
        done = run(db, deployment["id"], day.isoformat())
        assert done["status"] == "succeeded", done
        row = sessions(db)[-1]
        assert done["result"]["risk"] == row.risk and row.risk["equity_exhausted"] is False
        closes, equity = dict(row.end_state["closes"]), row.end_state["equity"]
        shares = {t: abs(q) * closes[t] / equity for t, q in row.end_state["positions"]}
        largest, measured = max(shares.values(), default=0.0), row.risk["max_position_share"]
        if any(shares.values()):
            held = measured
            assert measured >= largest > 0
        elif held is not None:
            sold = measured
            assert measured > 0.0 == largest
        else:
            assert measured == 0.0  # the first session starts flat
        day += dt.timedelta(days=3 if day.weekday() == 4 else 1)
        assert day < dt.date(2024, 3, 29), "BBB was never sold"
    assert sold == pytest.approx(held, rel=0.2)



@pytest.mark.parametrize("risk", [
    None, [], {}, {"max_position_share": 0.02}, {"equity_exhausted": False},
    {"max_position_share": 0.02, "equity_exhausted": None}, {"max_position_share": 0.02, "equity_exhausted": 0},
    {"max_position_share": None, "equity_exhausted": False}, {"max_position_share": 1, "equity_exhausted": False},
    {"max_position_share": -0.1, "equity_exhausted": False},
    {"max_position_share": float("nan"), "equity_exhausted": False},
    {"max_position_share": float("inf"), "equity_exhausted": False},
    {"max_position_share": 0.02, "equity_exhausted": False, "max_drawdown": 0.0}], ids=str)
def test_a_risk_that_is_not_one_is_not_recorded(risk):
    flat = {"equity": 100.0, "positions": [], "closes": [["AAA", 10.0]]}
    assert shadow_runs._risk_ok({"max_position_share": 0.02, "equity_exhausted": False}, flat)
    assert not shadow_runs._risk_ok(risk, flat)


def test_a_risk_must_cover_the_book_the_session_ended_with():
    def ok(equity, share, exhausted=False):
        book = {"equity": equity, "positions": [["AAA", -3.0], ["BBB", 1.0]], "closes": [["AAA", 10.0], ["BBB", 20.0]]}
        return shadow_runs._risk_ok({"max_position_share": share, "equity_exhausted": exhausted}, book)

    assert ok(100.0, 0.3) and ok(100.0, 0.31)  # the largest is the short 30 of 100
    assert not ok(100.0, 0.29)
    assert ok(100.0, 0.3, True)  # used up before its fills: the job process's word
    for equity in (0.0, -5.0):  # no share of it means anything, and it is used up
        assert ok(equity, 0.0, True) and not ok(equity, 0.0, False)
        assert not ok(equity, -0.1, True)
    assert not ok(float("nan"), 0.3) and not ok(None, 0.3) and not ok(100, 0.3)


@pytest.mark.parametrize("changes", [
    {"risk": None}, {"risk": {"max_position_share": 0.0, "equity_exhausted": 0}},
    {"deployment_id": "another"}, {"strategy_version_id": "qs-sv-sha256-v1:" + "0" * 64},
    # Another session than the one asked for, with that session's own deadline:
    {"as_of": "2024-02-20", "deadline_at": "2024-02-21T21:00:00+00:00"},
    {"engine_version": "another"}, {"end_state": []}, {"labels": ["made_up"]},
    {"deadline_at": "2024-02-22T21:00:00"}, {"orders": ["BBB"]}, {"bars_sha256": None},
    # The deadline is checked against the markets it reports, and they against the calendars:
    {"deadline_at": "2024-02-23T21:00:00+00:00"}, {"markets": []}, {"markets": None}, {"markets": ["MARS"]},
    {"markets": ["XETRA", "US"]}, {"markets": ["US", "US"]}, {"markets": ["XETRA"]}], ids="-".join)
def test_the_runtime_records_nothing_a_job_process_misreports(client, db, market, monkeypatch, changes):
    """The worker checks the job process's result before it records it."""
    from test_trial_matrix import MisreportsItsResult

    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], "2024-02-21", MisreportsItsResult(lambda result: result.update(changes)))
    refused(view, 500, "The shadow session could not be recorded")
    assert sessions(db) == [] and orders(db) == []


def test_an_fx_strategy_is_not_run(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(shadow_runs, "REFUSED_FAMILIES", frozenset({"EQUITY_EOD"}))
    refused(run(db, deployment["id"], "2024-03-26"), 422, "Shadow sessions of EQUITY_EOD strategies are not supported")
    assert sessions(db) == []


# --------------------------------------------------------------------------
# Only a running deployment's sessions, one book
# --------------------------------------------------------------------------

def test_only_a_running_deployment_has_sessions_and_a_stop_while_one_runs_records_nothing(
        client, db, market, monkeypatch):
    user, deployment = deployed(client, db, monkeypatch)
    with pytest.raises(shadow_runs.ShadowRunError, match="Deployment not found"):
        shadow_runs.queue(db, "no-such-deployment", dt.date(2024, 3, 26))

    # Stopped before the runtime reaches the job,
    job = shadow_runs.queue(db, deployment["id"], dt.date(2024, 3, 26))
    assert stop(client, user, deployment["id"]).status_code == 201
    refused(finish(db, job.id), 422, "has been stopped")
    # and none is queued once it is.
    with pytest.raises(shadow_runs.ShadowRunError, match="has been stopped"):
        shadow_runs.queue(db, deployment["id"], dt.date(2024, 3, 26))

    # Stopped while the job process runs: the result is not recorded.
    again = start(client, user, deployment["approval_id"]).json()
    db.rollback()
    view = run(db, again["id"], "2024-03-26", Meanwhile(lambda: stop(client, user, again["id"])))
    refused(view, 422, "has been stopped")
    assert sessions(db) == [] and orders(db) == []


def test_a_job_for_another_persons_deployment_is_not_run(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    other = make_user(db, "other@example.com")
    job = research_jobs.enqueue(db, other.id, shadow_runs.KIND,
                                {"deployment_id": deployment["id"], "as_of": "2024-03-26"})
    refused(finish(db, job.id), 404, "Deployment not found")
    assert sessions(db) == []


def test_a_session_recorded_while_another_ran_refuses_the_other(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    other = {}

    def another_runtime():
        other["view"] = run(db, deployment["id"], "2024-03-27")

    refused(run(db, deployment["id"], "2024-03-26", Meanwhile(another_runtime)), 409,
            "Another session of the deployment was recorded while this one ran")
    assert other["view"]["status"] == "succeeded", other["view"]
    assert [(s.seq, s.as_of.isoformat()) for s in sessions(db)] == [(1, "2024-03-27")]


def test_the_database_refuses_a_second_session_of_the_same_number(client, db, market, monkeypatch):
    """Two runtimes that both saw no session cannot both record the first."""
    _, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], "2024-03-26")["status"] == "succeeded"
    monkeypatch.setattr(shadow_runs, "_latest", lambda db, deployment_id: None)
    refused(run(db, deployment["id"], "2024-03-27"), 409, "The shadow session could not be recorded; run it again")
    assert [(s.seq, s.as_of.isoformat()) for s in sessions(db)] == [(1, "2024-03-26")]
    assert [o.as_of.isoformat() for o in orders(db)] == ["2024-03-26"] * len(orders(db))


def test_a_start_made_before_migration_0027_runs_no_session(client, db, market, monkeypatch):
    """Its period and capital are unknown, so its book cannot be started."""
    user, version_id, approval = approved(client, db, monkeypatch)
    db.rollback()
    db.execute(text("ALTER TABLE strategy_deployments DROP CONSTRAINT ck_strategy_deployments_run"))
    _insert(db, id="old", user_id=user.id, strategy_version_id=version_id, seq=1, follows=None, action="started",
            mode="shadow", approval_id=approval["id"], approval_action="approved", canary_eligible=False,
            canary_reasons='["instruments_not_determined"]')
    db.commit()
    refused(run(db, "old", "2024-03-26"), 422, "was started before a start recorded the period and initial capital")
    assert sessions(db) == []


# --------------------------------------------------------------------------
# The runtime reads past the holdouts, and never applies one
# --------------------------------------------------------------------------

def test_a_holdout_set_on_the_sessions_does_not_cut_them(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    dataset_holdouts.set_start(db, "EQUITY_EOD", dt.date(2024, 3, 1), set_by="ops", reason="test")
    db.commit()
    done = run(db, deployment["id"], "2024-03-26")
    assert done["status"] == "succeeded", done
    assert (done["result"]["market_data"]["holdouts"], sessions(db)[0].as_of) == ({}, dt.date(2024, 3, 26))


def test_a_session_given_holdouts_or_reporting_one_is_refused(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    job = shadow_runs.queue(db, deployment["id"], dt.date(2024, 3, 26))
    prepared = shadow_runs.inputs(db, job)
    db.rollback()
    with market_data.holdouts({"EQUITY_EOD": dt.date(2023, 12, 1)}):
        with pytest.raises(TaskError) as given:
            shadow_runs.shadow_session(job.params_json, prepared)
    assert (given.value.status_code, given.value.detail) == (500, "The shadow session was given holdouts to apply")
    with pytest.raises(TaskError) as reported:
        dataset_registry.record_market_data(
            db, job, {"market_data": {"datasets": [], "holdouts": {"EQUITY_EOD": "2023-12-01"}}}, {}, sealed=False)
    assert (reported.value.status_code, reported.value.detail) == (
        500, "The job applied holdouts its kind does not take")
    db.rollback()


def test_only_the_runtime_claims_a_shadow_session(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    job = shadow_runs.queue(db, deployment["id"], dt.date(2024, 3, 26))
    research = worker.Worker(job_process=InlineJobProcess(), session_factory=sessionmaker(bind=db.get_bind()),
                             lease_seconds=60, timeout_seconds=300, poll_seconds=0.1)
    assert research.run_once() is False
    assert evaluator(db).run_once() is False
    assert finish(db, job.id)["status"] == "succeeded"
