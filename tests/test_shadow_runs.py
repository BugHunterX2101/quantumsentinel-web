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
from sqlalchemy import select, text
from sqlalchemy.orm import sessionmaker

from backend import models, worker
from backend.services import (dataset_holdouts, dataset_registry, live_quotes, market_data, research_jobs,
                              shadow_runs)
from backend.services.research_tasks import TaskError
from market_helpers import fake_market
from research_job_helpers import InlineJobProcess
from test_holdout_evaluation import evaluator
from test_strategy_approvals import client  # noqa: F401
from test_strategy_deployments import CAPITAL, _insert, approved, start, stop
from test_trial_evaluations import SYMBOLS, Session, db, make_user, market  # noqa: F401

QUOTED_AT = 1_708_549_200  # 2024-02-21T21:00:00Z
QUOTE = {"price": 123.45, "source": "yahoo_quote", "at": "2024-02-21T21:00:00+00:00"}


@pytest.fixture(autouse=True)
def quotes(monkeypatch):
    """Every symbol is quoted at 123.45 as of QUOTED_AT, but those a test
    adds to the returned set."""
    missing = set()
    monkeypatch.setattr(live_quotes, "live_quote", lambda asset: None if asset in missing else (123.45, QUOTED_AT))
    return missing


def deployed(client, db, monkeypatch, user=None):
    """A started deployment of an approved version: (user, deployment view)."""
    user, _, approval = approved(client, db, monkeypatch, user=user)
    response = start(client, user, approval["id"])
    assert response.status_code == 201, response.text
    db.rollback()
    return user, response.json()


def runtime(db, job_process=None):
    return evaluator(db, job_process, role=research_jobs.RUNTIME_ROLE)


def finish(db, job_id, job_process=None):
    assert runtime(db, job_process).run_once() is True
    db.expire_all()
    return research_jobs.view(db, db.get(models.ResearchJob, job_id))


def run(db, deployment_id, as_of, job_process=None):
    """Queue the session ``as_of`` and run it on the runtime; its final view."""
    return finish(db, shadow_runs.queue(db, deployment_id, dt.date.fromisoformat(as_of)).id, job_process)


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
    first = run(db, deployment["id"], "2024-02-21")
    assert first["status"] == "succeeded", first
    one = first["result"]
    assert {k: one[k] for k in ("deployment_id", "strategy_version_id", "seq", "as_of", "previous_as_of",
                                "deadline_at", "late", "cash", "equity")} == {
        "deployment_id": deployment["id"], "strategy_version_id": deployment["strategy_version_id"], "seq": 1,
        "as_of": "2024-02-21", "previous_as_of": None,
        "deadline_at": "2024-02-22T21:00:00+00:00",  # the next NYSE close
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
            row.late, row.execution_environment, row.fill_model, row.labels, row.dataset_ids) == (
        one["shadow_session"], 1, None, dt.date(2024, 2, 21), None, "started", first["job_id"], True,
        "SIMULATION", "next_bar_close", ["single_source"], report["datasets"])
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
# Sessions that cannot run, yet or ever
# --------------------------------------------------------------------------

def test_a_session_that_cannot_run_yet_is_refused_and_can_be_queued_again(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    refused(run(db, deployment["id"], "2024-04-01"), 409, "The prices of 2024-04-01 are not all published yet")
    assert run(db, deployment["id"], "2024-03-25")["status"] == "succeeded"
    refused(run(db, deployment["id"], "2024-03-27"), 409,
            "The session of 2024-03-26 comes before 2024-03-27 and has not run")
    for again in ("2024-03-25", "2024-03-22"):
        refused(run(db, deployment["id"], again), 409, "already run the session of 2024-03-25")
    assert run(db, deployment["id"], "2024-03-26")["result"]["seq"] == 2
    assert run(db, deployment["id"], "2024-03-27")["result"]["seq"] == 3
    assert [(s.seq, s.as_of.isoformat()) for s in sessions(db)] == [
        (1, "2024-03-25"), (2, "2024-03-26"), (3, "2024-03-27")]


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


@pytest.mark.parametrize("field, value", [
    ("deployment_id", "another"), ("strategy_version_id", "qs-sv-sha256-v1:" + "0" * 64),
    ("as_of", "2024-02-20"), ("engine_version", "another"), ("end_state", []), ("labels", ["made_up"]),
    ("deadline_at", "2024-02-22T21:00:00"), ("orders", ["BBB"]), ("bars_sha256", None)])
def test_the_runtime_records_nothing_a_job_process_misreports(client, db, market, monkeypatch, field, value):
    """The worker checks the job process's result before it records it."""
    from test_trial_matrix import MisreportsItsResult

    _, deployment = deployed(client, db, monkeypatch)
    view = run(db, deployment["id"], "2024-02-21", MisreportsItsResult(lambda result: result.update({field: value})))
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
    refused(finish(db, job.id), 409, "has been stopped")
    # and none is queued once it is.
    with pytest.raises(shadow_runs.ShadowRunError, match="has been stopped"):
        shadow_runs.queue(db, deployment["id"], dt.date(2024, 3, 26))

    # Stopped while the job process runs: the result is not recorded.
    again = start(client, user, deployment["approval_id"]).json()
    db.rollback()
    view = run(db, again["id"], "2024-03-26", Meanwhile(lambda: stop(client, user, again["id"])))
    refused(view, 409, "has been stopped")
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
    refused(run(db, "old", "2024-03-26"), 409, "was started before a start recorded the period and initial capital")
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
