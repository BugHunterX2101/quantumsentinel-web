# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A shadow session run again from what it recorded, before the next one
continues its book (R7-4b-1): services/shadow_runs.py, ``_replay``.

Every test that runs two sessions of a deployment one after the other runs
the first again, so test_shadow_fallback covers the sessions that took a
close from the quote API or carried one. These cover what does not come out
the same, and what follows.
"""
import datetime as dt
import json
import stat

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from backend import config, models
from backend.services import (dataset_store, event_simulator, research_jobs, research_tasks, shadow_runs,
                              strategy_spec)
from backend.services.research_tasks import NOT_REPRODUCIBLE, TaskError
from test_shadow_runs import deployed, orders, quotes, refused, run, sessions  # noqa: F401
from test_shadow_scheduler import active, at, audits, restamp, rows, tick
from test_strategy_approvals import client  # noqa: F401
from test_trial_evaluations import Session, db, market  # noqa: F401
from test_trial_matrix import MisreportsItsResult

BOUGHT, FILLED, AFTER = "2024-02-21", "2024-02-22", "2024-02-23"  # BBB is bought, then held
REFUSED = ("The deployment's last session, of {}, is not reproduced by what it recorded ({}), so its book is not "
           "continued")


def not_reproduced(done, as_of, why):
    refused(done, 422, REFUSED.format(as_of, why))
    assert done["error"]["code"] == NOT_REPRODUCIBLE


def replay(db, deployment_id, next_day, **recorded):
    """Run the deployment's last session again as the job of ``next_day``
    would, with the fields ``recorded`` of what it recorded replaced."""
    job = shadow_runs.queue(db, deployment_id, dt.date.fromisoformat(next_day))
    prepared = json.loads(json.dumps(shadow_runs.inputs(db, job)))  # as the job process is given it
    db.rollback()
    spec = strategy_spec.parse(prepared["spec"])
    prepared["previous"]["recorded"].update(recorded)
    shadow_runs._replay(strategy_spec.compile_spec(spec), spec.allow_short, prepared["period"],
                        prepared["initial_capital"], prepared["previous"])


def test_each_session_runs_the_one_before_it_again_from_the_book_that_one_continued(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    bars, run_bar = [], shadow_runs._run_bar

    def spy(compiled, panel, initial_capital, start_state):
        bars.append((panel.date_strings()[-1], start_state is not None))
        return run_bar(compiled, panel, initial_capital, start_state)

    monkeypatch.setattr(shadow_runs, "_run_bar", spy)
    market.calls.clear()
    fetched = []
    for as_of in (BOUGHT, FILLED, AFTER):
        assert run(db, deployment["id"], as_of)["status"] == "succeeded"
        fetched.append(len(market.calls))
    assert bars == [(BOUGHT, False),
                    (BOUGHT, False), (FILLED, True),
                    (FILLED, True), (AFTER, True)]
    assert fetched == [fetched[0] * n for n in (1, 2, 3)]  # running one again asks the provider nothing
    assert any(quantity for _, quantity in sessions(db)[1].end_state["positions"])


@pytest.mark.parametrize("change, why", [
    (lambda result: result.update(bars_sha256="0" * 64), "its prices differ"),
    (lambda result: result["end_state"].update(cash=result["end_state"]["cash"] + 0.01), "its book differs"),
    (lambda result: result["end_state"]["orders"][0].__setitem__(1, 1.0), "its book differs"),
    (lambda result: result["orders"][0].update(quantity=result["orders"][0]["quantity"] * 1.001), "its orders differ"),
    (lambda result: result["orders"].clear(), "its orders differ"),
], ids=["bars", "cash", "staged", "quantity", "no-orders"])
def test_a_session_a_job_process_misreported_is_not_continued(client, db, market, monkeypatch, change, why):
    """The worker takes a book and its orders on the job process's word; the
    next session finds out, and the scheduler demotes the deployment."""
    user, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], BOUGHT, MisreportsItsResult(change))["status"] == "succeeded"
    recorded = len(orders(db))
    done = run(db, deployment["id"], FILLED)
    not_reproduced(done, BOUGHT, why)
    assert len(sessions(db)) == 1 and len(orders(db)) == recorded

    at(monkeypatch, 2024, 2, 22, 12)  # before its deadline, so nothing is missed
    assert tick(db) == 0 and active(db) == []
    [begun, stopped] = rows(db)
    assert (begun.id, stopped.action, stopped.stop_reason) == (deployment["id"], "stopped", NOT_REPRODUCIBLE)
    assert {k: v for k, v in stopped.demotion.items() if k != "failed_at"} == {
        "job_id": done["job_id"], "as_of": FILLED, "error_status": 422, "error_detail": done["error"]["detail"]}
    assert [action for action, _, _ in audits(db, user)] == [
        "STRATEGY_DEPLOYMENT_STARTED", "STRATEGY_DEPLOYMENT_DEMOTED"]


def test_a_release_that_reads_the_prices_another_way_continues_no_book(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], BOUGHT)["status"] == "succeeded"
    frame_from = shadow_runs.market_data.frame_from

    def one_session_fewer(*args, **kwargs):
        frame, used, missing = frame_from(*args, **kwargs)
        return frame.iloc[1:], used, missing

    monkeypatch.setattr(shadow_runs.market_data, "frame_from", one_session_fewer)
    not_reproduced(run(db, deployment["id"], FILLED), BOUGHT, "its prices differ")


def test_a_release_that_runs_the_spec_another_way_continues_no_book(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], BOUGHT)["status"] == "succeeded"
    run_bar = shadow_runs._run_bar
    monkeypatch.setattr(shadow_runs, "_run_bar", lambda compiled, panel, capital, start_state: run_bar(
        compiled, panel, capital * 1.01, start_state))
    not_reproduced(run(db, deployment["id"], FILLED), BOUGHT, "its book differs")


def test_a_row_changed_under_a_session_is_found(client, db, market, monkeypatch):
    """The book the last session continued is part of its record too."""
    _, deployment = deployed(client, db, monkeypatch)
    for as_of in (BOUGHT, FILLED):
        assert run(db, deployment["id"], as_of)["status"] == "succeeded"
    changed = json.loads(json.dumps(sessions(db)[0].end_state))
    changed["orders"][0][1] *= 2.0
    restamp(db, BOUGHT, dt.datetime(2024, 2, 22, 5, tzinfo=dt.timezone.utc), end_state=json.dumps(changed))
    not_reproduced(run(db, deployment["id"], AFTER), FILLED, "its book differs")


def test_a_book_the_engine_refuses_cannot_be_run_again(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    for as_of in (BOUGHT, FILLED):
        assert run(db, deployment["id"], as_of)["status"] == "succeeded"
    changed = {**sessions(db)[0].end_state, "version": 0}
    restamp(db, BOUGHT, dt.datetime(2024, 2, 22, 5, tzinfo=dt.timezone.utc), end_state=json.dumps(changed))
    not_reproduced(run(db, deployment["id"], AFTER), FILLED, "it cannot be run again")


def test_prices_that_cannot_be_read_back_now_demote_nothing(client, db, market, monkeypatch):
    """A damaged or missing file says nothing of the strategy: the session is
    queued again, and runs once the file is back."""
    user, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], BOUGHT)["status"] == "succeeded"
    [dataset_id] = sessions(db)[0].dataset_ids
    path = dataset_store.DatasetStore(config.DATASET_ROOT).path_for(dataset_id)
    content = path.read_bytes()
    path.chmod(stat.S_IWRITE | stat.S_IREAD)
    path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    done = run(db, deployment["id"], FILLED)
    refused(done, 500, f"The prices of {BOUGHT}, the deployment's last session, could not be read back")
    assert "code" not in done["error"], done
    assert shadow_runs_trigger(db, deployment, user) is None
    path.write_bytes(content)
    assert run(db, deployment["id"], FILLED)["status"] == "succeeded"


def shadow_runs_trigger(db, deployment, user):
    from backend.services import shadow_scheduler

    found = shadow_scheduler._trigger(db, deployment["id"], user.id)
    db.rollback()
    # Its sessions are long past their deadlines on the database's clock; only a job's refusal is asked about.
    return None if found is None or found[0] == shadow_scheduler.MISSED_SESSIONS else found


def test_a_session_another_engine_recorded_is_left_to_its_own_trigger(client, db, market, monkeypatch):
    """The runtime was upgraded between two sessions: the stop names the
    engine, not a book that engine alone could reproduce."""
    user, deployment = deployed(client, db, monkeypatch)
    change = MisreportsItsResult(lambda result: result["end_state"].update(cash=result["end_state"]["cash"] + 1.0))
    with monkeypatch.context() as before:
        before.setattr(event_simulator, "ENGINE_VERSION", "qs-event-engine-before")
        assert run(db, deployment["id"], BOUGHT, change)["status"] == "succeeded"
    assert run(db, deployment["id"], FILLED)["status"] == "succeeded"
    reason, demotion = shadow_runs_trigger(db, deployment, user)
    assert reason == "engine_mismatch" and "qs-event-engine-before" in demotion["sessions"]


def test_a_session_recorded_before_provenance_said_more_runs_again(client, db, market, monkeypatch):
    """One from before migration 0028 has no provenance, and one of its first
    scheme names no fallback and nothing carried."""
    _, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], BOUGHT)["status"] == "succeeded"
    provenance = sessions(db)[0].provenance
    first = {"scheme": "qs-shadow-provenance-v1", "symbols": [
        {k: v for k, v in entry.items() if k != "fallback"} for entry in provenance["symbols"]]}
    for recorded in (provenance, first, None):
        replay(db, deployment["id"], FILLED, provenance=recorded)
    with pytest.raises(TaskError) as other:  # the check these pass is the one that refuses
        replay(db, deployment["id"], FILLED, provenance=None, bars_sha256="0" * 64)
    assert other.value.error_code == NOT_REPRODUCIBLE


def test_the_recorded_orders_are_compared_in_pythons_order(client, db, market, monkeypatch):
    """A database sorts text by its collation, which need not be Python's."""
    _, deployment = deployed(client, db, monkeypatch)
    assert run(db, deployment["id"], BOUGHT)["status"] == "succeeded"
    [session] = sessions(db)
    symbols = ["BRK-B", "BRK.A", "BRKX", "^GSPC", "0700.HK"]
    db.execute(text("SET LOCAL session_replication_role = replica"))  # past the triggers that refuse a late order
    for symbol in symbols:
        db.add(models.ShadowOrder(deployment_id=deployment["id"], as_of=session.as_of, symbol=symbol, quantity=1.0,
                                  reference_close=10.0, write_txid=session.write_txid))
    db.flush()
    found = [symbol for symbol, _, _ in shadow_runs._recorded(db, session)["orders"]]
    db.rollback()
    assert found == sorted([*symbols, "BBB"])


@pytest.mark.parametrize("recorded, replayed, same", [
    (100.0, 100.0 + 5e-8, True), (100.0, 100.0 + 5e-7, False), (0.0, 5e-10, True), (0.0, 5e-9, False),
    (1, 1.0, True), (1, True, False), (0.0, False, False), (None, 0.0, False), (None, None, True),
    ("up", "up", True), ("up", "down", False), (float("nan"), float("nan"), False),
    ([["A", 1.0], ["B", 2.0]], (("A", 1.0), ("B", 2.0)), True),
    ([["A", 1.0], ["B", 2.0]], [["B", 2.0], ["A", 1.0]], False),
    ([1.0], [1.0, 2.0], False), ({"a": 1.0}, {"a": 1.0, "b": None}, False), ({"a": 1.0}, {"a": 2.0}, False),
    ({"a": [1.0]}, {"a": [1.0]}, True), ([], {}, False)])
def test_two_pieces_of_a_session_are_the_same(recorded, replayed, same):
    assert shadow_runs._same(recorded, replayed) is same
    assert shadow_runs._same(replayed, recorded) is same


def test_a_downgrade_clears_the_code_its_check_would_refuse(make_engine):
    from alembic import command

    from backend import database

    engine = make_engine(migrated=True)
    job = ("INSERT INTO research_jobs (id, user_id, kind, params_json, status, attempts, max_attempts,"
           " cancel_requested, created_at, finished_at, error_status, error_detail, error_code)"
           " VALUES (:id, 'u', 'shadow_session', '{}', 'failed', 1, 2, false, now(), now(), 422, 'refused', :code)")

    def insert(conn, **values):
        conn.execute(text("SET LOCAL session_replication_role = replica"))  # no user row
        conn.execute(text(job), values)

    def codes(conn):
        return dict(conn.execute(text("SELECT id, error_code FROM research_jobs")).tuples().all())

    with engine.begin() as conn:
        insert(conn, id="j1", code="run_error")
        insert(conn, id="j2", code="not_reproducible")
    with pytest.raises(IntegrityError, match="ck_research_jobs_error_code"), engine.begin() as conn:
        insert(conn, id="j3", code="made_up")
    with engine.begin() as conn:
        command.downgrade(database._alembic_config(conn), "0030")
    with engine.begin() as conn:
        assert codes(conn) == {"j1": "run_error", "j2": None}
    with pytest.raises(IntegrityError, match="ck_research_jobs_error_code"), engine.begin() as conn:
        insert(conn, id="j3", code="not_reproducible")
    database.migrate(engine)
    with engine.begin() as conn:
        assert database.current_revision(conn) == database.head_revision()
        insert(conn, id="j3", code="not_reproducible")
        assert codes(conn) == {"j1": "run_error", "j2": None, "j3": "not_reproducible"}
