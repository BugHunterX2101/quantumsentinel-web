# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A shadow session whose snapshot restates a final close that the session
before it ran on (R7-4b-2): services/shadow_runs.py, ``_restated``.

The sessions run end to end as in test_shadow_fallback, whose tests cover the
moves that are no restatement: a dividend going ex between two sessions, and
a provisional close replaced by one 2% away.
"""
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from backend.services import shadow_runs
from backend.services.research_tasks import BAR_RESTATED
from test_shadow_fallback import FILL, NEXT, T, at, close_of, serve
from test_shadow_replay import shadow_runs_trigger
from test_shadow_runs import deployed, quotes, refused, run, sessions  # noqa: F401
from test_shadow_scheduler import active, audits, rows, tick
from test_strategy_approvals import client  # noqa: F401
from test_trial_evaluations import Session, db, market  # noqa: F401

DAYS = ["2024-03-18", "2024-03-19", "2024-03-20", "2024-03-21", "2024-03-22"]
EARLIER = [100.0, 101.0, 102.0, 103.0, 104.0]


def restated(closes, days=DAYS, **more):
    """What ``_restated`` makes of BBB's ``closes``, after a session that ran on EARLIER."""
    final = {"BBB": dict(zip(DAYS, EARLIER)), **{t: dict(zip(DAYS, values[0])) for t, values in more.items()}}
    return shadow_runs._restated(final, list(days), {"BBB": closes, **{t: values[1] for t, values in more.items()}})


def times(*factors):
    return [close * factor for close, factor in zip(EARLIER, factors)]


@pytest.mark.parametrize("factors", [
    (1, 1, 1, 1, 1),
    (0.5, 0.5, 0.5, 0.5, 0.5),  # a 2:1 split since
    (0.97, 0.97, 0.97, 0.97, 0.97),  # a dividend gone ex since
    (1, 1, 1.0099, 1, 1),
    (0.5, 0.5, 0.5, 0.5, 0.5 * 0.9901),
], ids=["unchanged", "a-split", "a-dividend", "under-the-tolerance", "a-split-and-under-it"])
def test_a_change_of_units_or_a_small_move_is_no_restatement(factors):
    assert restated(times(*factors)) is None


@pytest.mark.parametrize("factors, day, units", [
    ((1, 1, 1.0101, 1, 1), 2, 1),
    ((1, 1, 1, 1, 0.9899), 4, 1),
    ((0.5, 0.5, 0.5, 0.505 * 1.0001, 0.5), 3, 0.5),
    ((1, 1.02, 1, 0.97, 1), 3, 1),  # the one that moved the most
    ((0.985, 0.985, 0.985, 1, 1), 3, 0.985),  # a dividend the first snapshot lacked, ex on the 21st
], ids=["up", "down", "after-a-split", "the-worst-of-two", "a-late-dividend"])
def test_a_close_that_moved_beyond_its_symbols_units_is_restated(factors, day, units):
    ticker, on, expected, found = restated(times(*factors))
    assert (ticker, on) == ("BBB", DAYS[day])
    assert (expected, found) == pytest.approx((EARLIER[day] * units, EARLIER[day] * factors[day]), rel=1e-12)


def test_half_the_days_moving_is_not_split_between_the_two_halves():
    """By 150 bp, which a mean of the two middle ratios would halve."""
    assert restated(times(0.985, 0.985, 1, 1), DAYS[:4]) is not None


def test_the_worst_restatement_of_any_symbol_is_named():
    moved = (EARLIER, times(1, 1.05, 1, 1, 1))
    assert restated(times(1, 1, 1.03, 1, 1), CCC=moved)[:2] == ("CCC", DAYS[1])
    assert restated(times(1, 1, 1.07, 1, 1), CCC=moved)[:2] == ("BBB", DAYS[2])


def test_only_the_days_of_both_sessions_are_compared():
    """The window moves on by a day, and the history may gain or lose a bar."""
    days = [DAYS[1], DAYS[3], DAYS[4], "2024-03-25"]
    assert restated([101.0, 103.0, 104.0, 250.0], days) is None
    assert restated([101.0, 103.0, 108.0, 250.0], days)[1] == DAYS[4]
    assert restated([1.0], ["2024-03-25"]) is None


def moved(fake, day, factor):
    """Serve BBB's whole bar of ``day`` scaled by ``factor``."""
    frame = fake.frames["BBB"].copy()
    on = frame.index.date == at(day, 0).date()
    assert on.sum() == 1
    for column in ("Open", "High", "Low", "Close", "Adj Close"):
        frame.loc[on, column] = frame.loc[on, column] * factor
    fake.frames["BBB"] = frame


@pytest.mark.parametrize("day", ["2024-03-01", T], ids=["a-close-of-its-history", "the-close-it-acted-on"])
def test_a_deployment_whose_final_close_is_restated_is_demoted(client, db, market, monkeypatch, tmp_path, day):
    """The history API has until two hours before the deadline to give the
    close again; then the session is refused and the next tick demotes."""
    user, deployment = deployed(client, db, monkeypatch)
    serve(monkeypatch, tmp_path, T, at(FILL, 12))
    assert run(db, deployment["id"], T)["status"] == "succeeded"
    why = (f"The history API has restated the close of BBB on {day}, which the deployment's last session ran on, by "
           f"300.0 bp, more than 100 (from {close_of('BBB', day):.6g} to {close_of('BBB', day) * 1.03:.6g} in today's "
           "units)")

    moved(serve(monkeypatch, tmp_path, FILL, at(NEXT, 17, 59)), day, 1.03)
    waiting = run(db, deployment["id"], FILL)
    refused(waiting, 409, f"{why}; if it still does at {at(NEXT, 18).isoformat()}, the deployment is demoted")
    assert "code" not in waiting["error"] and shadow_runs_trigger(db, deployment, user) is None

    moved(serve(monkeypatch, tmp_path, FILL, at(NEXT, 18)), day, 1.03)
    done = run(db, deployment["id"], FILL)
    refused(done, 422, why)
    assert (done["error"]["code"], done["error"]["detail"]) == (BAR_RESTATED, why)
    assert [s.as_of.isoformat() for s in sessions(db)] == [T]
    assert tick(db) == 0 and active(db) == []
    [begun, stopped] = rows(db)
    assert (begun.id, stopped.action, stopped.stop_reason) == (deployment["id"], "stopped", BAR_RESTATED)
    assert {k: v for k, v in stopped.demotion.items() if k != "failed_at"} == {
        "job_id": done["job_id"], "as_of": FILL, "error_status": 422, "error_detail": why}
    assert [action for action, _, _ in audits(db, user)] == [
        "STRATEGY_DEPLOYMENT_STARTED", "STRATEGY_DEPLOYMENT_DEMOTED"]


def test_a_restatement_the_history_api_takes_back_demotes_nothing(client, db, market, monkeypatch, tmp_path):
    _, deployment = deployed(client, db, monkeypatch)
    serve(monkeypatch, tmp_path, T, at(FILL, 12))
    assert run(db, deployment["id"], T)["status"] == "succeeded"
    moved(serve(monkeypatch, tmp_path, FILL, at(NEXT, 12)), "2024-03-01", 1.03)
    assert run(db, deployment["id"], FILL)["error"]["status_code"] == 409
    serve(monkeypatch, tmp_path, FILL, at(NEXT, 13))
    assert run(db, deployment["id"], FILL)["status"] == "succeeded"
    assert [s.as_of.isoformat() for s in sessions(db)] == [T, FILL]


@pytest.mark.parametrize("gone_from", [T, FILL], ids=["a-bar-that-came-back", "a-bar-that-went"])
def test_a_bar_only_one_of_two_sessions_has_is_a_gap_and_no_restatement(
        client, db, market, monkeypatch, tmp_path, gone_from):
    """Its day leaves every symbol's prices (historical_data.aligned_panel).
    Were the close before it carried over the day instead, the day's move,
    more than the tolerance, would read as a restatement."""
    day, before = "2024-03-18", "2024-03-15"
    assert shadow_runs._diff_bp(close_of("BBB", day), close_of("BBB", before)) > shadow_runs.RESTATED_TOLERANCE_BP
    _, deployment = deployed(client, db, monkeypatch)
    for as_of, now in ((T, at(FILL, 12)), (FILL, at(NEXT, 19))):
        serve(monkeypatch, tmp_path, as_of, now, rowless={day: "BBB"} if as_of == gone_from else None)
        view = run(db, deployment["id"], as_of)
        assert view["status"] == "succeeded", view
        assert ("bar_gaps" in view["result"]["labels"]) == (as_of == gone_from)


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
        for number, code in enumerate(("run_error", "not_reproducible", "bar_restated"), 1):
            insert(conn, id=f"j{number}", code=code)
    with engine.begin() as conn:
        command.downgrade(database._alembic_config(conn), "0031")
    with engine.begin() as conn:
        assert codes(conn) == {"j1": "run_error", "j2": "not_reproducible", "j3": None}
        insert(conn, id="j4", code="not_reproducible")
    with pytest.raises(IntegrityError, match="ck_research_jobs_error_code"), engine.begin() as conn:
        insert(conn, id="j5", code="bar_restated")
    database.migrate(engine)
    with engine.begin() as conn:
        assert database.current_revision(conn) == database.head_revision()
        insert(conn, id="j5", code="bar_restated")
