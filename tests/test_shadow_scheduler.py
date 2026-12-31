# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The shadow-session scheduler (R7-3b-4): services/shadow_scheduler.py,
ticked by the API (main.schedule_shadow_sessions_once).

Deployments, markets and the runtime are those of test_shadow_runs: the
synthetic market of business days, Good Friday 2024-03-29 included, and
"now" set by each test.
"""
import datetime as dt
import json
import logging
import types

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from backend import main, models
from backend.services import (dataset_holdouts, dataset_providers, event_simulator, market_calendars, market_data,
                              research_jobs, security_service, shadow_runs, shadow_scheduler, strategy_deployments,
                              strategy_registry)
from backend.services.research_tasks import RUN_ERROR, TaskError
from test_shadow_runs import deployed, finish, longer_market, refused, run, sessions, windowed  # noqa: F401
from test_strategy_approvals import bearer, client  # noqa: F401
from test_strategy_deployments import CAPITAL, URL, _insert, approved, audits, rows, start, stop
from test_trial_evaluations import Session, db, make_user, market  # noqa: F401

UTC = dt.timezone.utc


def at(monkeypatch, *when):
    monkeypatch.setattr(market_data, "utcnow", lambda: dt.datetime(*when, tzinfo=UTC))


def tick(db):
    db.rollback()
    return shadow_scheduler.schedule_once(db)


def active(db):
    db.rollback()
    return db.execute(select(models.ResearchJob).where(models.ResearchJob.kind == shadow_runs.KIND,
                                                       models.ResearchJob.status.in_(research_jobs.ACTIVE))
                      .order_by(models.ResearchJob.created_at)).scalars().all()


def cancel(db, job_id):
    db.execute(text("UPDATE research_jobs SET status = 'cancelled', finished_at = now() WHERE id = :id"),
               {"id": job_id})
    db.commit()


def another(monkeypatch, approve, email):
    """``approve`` (approved or deployed) for another person, under the
    holdout the first one set (it can only move later)."""
    with monkeypatch.context() as m:
        m.setattr(dataset_holdouts, "set_start", lambda *args, **kwargs: None)
        return approve(email)


def run_queued(db):
    """Run the one shadow job queued on the runtime: (its as_of, its final view)."""
    [job] = active(db)
    return job.params_json["as_of"], finish(db, job.id)


def restamp(db, as_of, written, /, **columns):
    """The session ``as_of`` as if written at ``written``: the database stamps
    its own clock, years past every deadline here. ``columns`` change too."""
    db.rollback()
    db.execute(text("SET LOCAL session_replication_role = replica"))  # past the append-only triggers
    changes = "".join(f", {name} = :{name}" for name in columns)
    deadline = ":deadline_at" if "deadline_at" in columns else "deadline_at"
    changed = db.execute(text(f"UPDATE shadow_sessions SET created_at = :written, late = :written > {deadline}"
                              f"{changes} WHERE as_of = :session"), {"written": written, "session": as_of, **columns})
    assert changed.rowcount == 1
    db.commit()


def test_the_scheduler_runs_a_deployments_sessions_in_date_order_catching_up_missed_ones(
        client, db, longer_market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", windowed(longer_market))

    # Monday 2024-03-25, 06:00 UTC: the first session, on a date the runtime
    # picks (Friday's bar is final, and it fills at Monday's close).
    at(monkeypatch, 2024, 3, 25, 6)
    assert tick(db) == 1
    assert tick(db) == 0  # one job at a time
    as_of, done = run_queued(db)
    assert (as_of, done["status"], done["result"]["as_of"]) == (None, "succeeded", "2024-03-22"), done
    restamp(db, "2024-03-22", market_data.utcnow())
    # Monday's bar is final at midnight in New York, not before.
    assert tick(db) == 0 and active(db) == []

    # Wednesday 05:00 UTC: Monday's session was missed (it was due at Tuesday's close); it runs
    # first, late, then Tuesday's. On Thursday, Wednesday's.
    ran = []
    for day in (27, 28):
        at(monkeypatch, 2024, 3, day, 5)
        while tick(db):
            as_of, done = run_queued(db)
            assert done["status"] == "succeeded", done
            restamp(db, as_of, market_data.utcnow())
            ran.append((day, as_of, sessions(db)[-1].late))
    assert ran == [(27, "2024-03-25", True), (27, "2024-03-26", False), (28, "2024-03-27", False)]

    # Tuesday 2024-04-02 05:00 UTC: Thursday's, then Easter Monday's (Good Friday is no NYSE session),
    at(monkeypatch, 2024, 4, 2, 5)
    assert tick(db) == 1
    assert run_queued(db)[1]["result"]["as_of"] == "2024-03-28"
    restamp(db, "2024-03-28", market_data.utcnow())
    assert tick(db) == 1
    as_of, done = run_queued(db)
    # whose prices hold a bar on Good Friday: refused for good, and never queued again.
    assert as_of == "2024-04-01"
    refused(done, 422, "The prices hold a bar on 2024-03-29")
    job_id, detail = done["job_id"], done["error"]["detail"]
    later = research_jobs.utcnow() + 2 * shadow_scheduler.RETRY_PAUSE
    monkeypatch.setattr(research_jobs, "utcnow", lambda: later)
    assert tick(db) == 0 and active(db) == []
    assert [(s.seq, s.as_of.isoformat(), s.previous_as_of and s.previous_as_of.isoformat())
            for s in sessions(db)] == [
        (1, "2024-03-22", None), (2, "2024-03-25", "2024-03-22"), (3, "2024-03-26", "2024-03-25"),
        (4, "2024-03-27", "2024-03-26"), (5, "2024-03-28", "2024-03-27")]

    # Thursday's was late (due at Easter Monday's close). Once Easter Monday's is past its own
    # deadline, Tuesday's close, two in a row are missed: demoted, with why each was.
    at(monkeypatch, 2024, 4, 2, 20)
    assert tick(db) == 0 and len(rows(db)) == 1
    at(monkeypatch, 2024, 4, 2, 20, 0, 1)
    assert tick(db) == 0
    [_, stopped] = rows(db)
    assert stopped.stop_reason == "missed_sessions"
    [thursday, monday] = stopped.demotion["missed"]
    assert (thursday["as_of"], thursday["deadline_at"], thursday["recorded_at"], thursday["job"]["status"]) == (
        "2024-03-28", "2024-04-01T20:00:00+00:00", "2024-04-02T05:00:00+00:00", "succeeded")
    assert monday == {"as_of": "2024-04-01", "deadline_at": "2024-04-02T20:00:00+00:00", "recorded_at": None,
                      "unanswered": [], "job": {"job_id": job_id, "status": "failed", "error_status": 422,
                                                "error_detail": detail}}


def test_a_session_refused_for_now_is_queued_again_after_a_pause(client, db, market, monkeypatch):
    """Tuesday 2024-04-02 05:00 UTC: the first session would act on Easter
    Monday, whose prices the market does not hold yet."""
    _, deployment = deployed(client, db, monkeypatch)
    at(monkeypatch, 2024, 4, 2, 5)
    assert tick(db) == 1
    as_of, done = run_queued(db)
    assert as_of is None
    refused(done, 409, "The prices of 2024-04-01 are not all published yet")
    assert tick(db) == 0
    refused_at = db.get(models.ResearchJob, done["job_id"]).finished_at
    for pause, queued in ((shadow_scheduler.RETRY_PAUSE - dt.timedelta(seconds=1), 0),
                          (shadow_scheduler.RETRY_PAUSE, 1)):
        monkeypatch.setattr(research_jobs, "utcnow", lambda pause=pause: refused_at + pause)
        assert tick(db) == queued
    [again] = active(db)
    assert again.id != done["job_id"] and again.params_json == {"deployment_id": deployment["id"], "as_of": None}


def test_the_next_session_is_the_first_day_every_market_holds_one(india_ends_in_2026):
    day = dt.date
    assert shadow_scheduler.next_session(["US"], day(2024, 3, 28)) == day(2024, 4, 1)
    # XETRA is closed on Easter Monday as well.
    assert shadow_scheduler.next_session(["US", "XETRA"], day(2024, 3, 28)) == day(2024, 4, 2)
    assert shadow_scheduler.next_session(["XETRA"], day(2024, 3, 28)) == day(2024, 4, 2)
    # It is the session the job accepts: the days between are no session of the universe.
    for markets in (["US"], ["US", "XETRA"], ["XETRA"]):
        after = shadow_scheduler.next_session(markets, day(2024, 3, 28))
        assert shadow_runs._deadline_of(markets, after) is not None
        between = day(2024, 3, 29)
        while between < after:
            assert shadow_runs._deadline_of(markets, between) is None, (markets, between)
            between += dt.timedelta(days=1)
    # Its bar is final once it is final in every market: midnight in New York.
    assert shadow_scheduler._opens(["US", "XETRA"], day(2024, 4, 2)) == dt.datetime(2024, 4, 3, 4, tzinfo=UTC)
    assert shadow_scheduler._opens(["XETRA"], day(2024, 4, 2)) == dt.datetime(2024, 4, 2, 22, tzinfo=UTC)
    # India's calendar ends with 2026 here: the chain stops at the year's end.
    assert shadow_scheduler.next_session(["INDIA"], day(2026, 12, 31)) is None
    assert shadow_scheduler.next_session(["INDIA", "US"], day(2026, 12, 31)) is None


@pytest.mark.parametrize("last_session", [
    dt.date(2026, 12, 30),  # the next session is known, but not the one it fills at
    dt.date(2026, 12, 31),  # no next session is known
])
def test_a_day_no_calendar_can_answer_stops_the_chain(client, db, market, india_ends_in_2026, monkeypatch, caplog,
                                                      last_session):
    """India's calendar ends with 2026 here: a deployment trading there
    stops at the end of that year, and says so on every tick."""
    _, deployment = deployed(client, db, monkeypatch)
    last = types.SimpleNamespace(as_of=last_session, markets=["INDIA"])
    monkeypatch.setattr(shadow_runs, "_latest", lambda db, deployment_id: last)
    at(monkeypatch, 2027, 1, 20, 12)
    with caplog.at_level(logging.WARNING, logger=shadow_scheduler.__name__):
        assert tick(db) == 0
        assert tick(db) == 0
    stopped = [r.getMessage() for r in caplog.records if "cannot answer" in r.getMessage()]
    assert stopped == [f"shadow scheduler: deployment {deployment['id']} stops after {last_session.isoformat()}: "
                       "a calendar of INDIA cannot answer for the session after it"] * 2
    assert active(db) == []


def test_a_day_a_calendar_cannot_answer_ends_the_search_though_a_session_follows(monkeypatch):
    status = market_calendars.Status
    days = {dt.date(2024, 1, 2): status.UNKNOWN, dt.date(2024, 1, 3): status.SESSION}
    calendar = types.SimpleNamespace(status=lambda day: days.get(day, status.CLOSED))
    monkeypatch.setattr(market_calendars, "calendar", lambda market: calendar)
    assert shadow_scheduler.next_session(["US"], dt.date(2024, 1, 1)) is None
    assert shadow_scheduler.next_session(["US"], dt.date(2024, 1, 2)) == dt.date(2024, 1, 3)


def test_only_a_running_deployment_with_a_recorded_period_is_scheduled_one_job_at_a_time(
        client, db, market, monkeypatch):
    user, deployment = deployed(client, db, monkeypatch)
    at(monkeypatch, 2024, 3, 31, 12)
    db.rollback()
    assert shadow_scheduler._running(db) == [(deployment["id"], user.id)]
    # A session queued by hand holds the scheduler back, whatever its date.
    job = shadow_runs.queue(db, deployment["id"], dt.date(2024, 3, 26))
    assert tick(db) == 0 and [j.id for j in active(db)] == [job.id]
    cancel(db, job.id)
    # The scheduler's own job, cancelled, is queued again after the pause, as a refused one is.
    assert tick(db) == 1
    [first] = active(db)
    cancel(db, first.id)
    assert tick(db) == 0
    cancelled_at = db.get(models.ResearchJob, first.id).finished_at
    monkeypatch.setattr(research_jobs, "utcnow", lambda: cancelled_at + shadow_scheduler.RETRY_PAUSE)
    assert tick(db) == 1
    [again] = active(db)
    assert again.id != first.id and again.params_json["as_of"] is None
    cancel(db, again.id)
    # A stopped deployment is not scheduled.
    assert stop(client, user, deployment["id"]).status_code == 201
    db.rollback()
    assert shadow_scheduler._running(db) == []
    assert tick(db) == 0 and active(db) == []
    # Nor is a start made before migration 0027, which recorded no period.
    old, version_id, approval = another(
        monkeypatch, lambda email: approved(client, db, monkeypatch, user=make_user(db, email)), "old@example.com")
    db.rollback()
    db.execute(text("ALTER TABLE strategy_deployments DROP CONSTRAINT ck_strategy_deployments_run"))
    _insert(db, id="old", user_id=old.id, strategy_version_id=version_id, seq=1, follows=None, action="started",
            mode="shadow", approval_id=approval["id"], approval_action="approved", canary_eligible=False,
            canary_reasons='["instruments_not_determined"]')
    db.commit()
    assert shadow_scheduler._running(db) == []
    assert tick(db) == 0 and active(db) == []


def test_a_stopped_deployments_job_holds_back_no_later_start_of_its_version(client, db, market, monkeypatch):
    user, first = deployed(client, db, monkeypatch)
    at(monkeypatch, 2024, 3, 31, 12)
    shadow_runs.queue(db, first["id"], dt.date(2024, 3, 26))
    # Stopped with that job still queued (the runtime will refuse it), then started again.
    assert stop(client, user, first["id"]).status_code == 201
    response = start(client, user, first["approval_id"])
    assert response.status_code == 201, response.text
    second = response.json()
    assert tick(db) == 1
    assert [(j.params_json["deployment_id"], j.params_json["as_of"]) for j in active(db)] == [
        (first["id"], "2024-03-26"), (second["id"], None)]


def test_a_person_at_the_research_job_limit_still_gets_their_sessions(client, db, market, monkeypatch, caplog):
    """The runtime's jobs are outside the active-job limit (research_jobs._outside_limit): research at the
    limit holds back no session, and a session queued takes none of the research's slots."""
    first_user, first = deployed(client, db, monkeypatch)
    _, second = another(
        monkeypatch, lambda email: deployed(client, db, monkeypatch, user=make_user(db, email)), "second@example.com")
    monkeypatch.setattr(research_jobs, "RESEARCH_MAX_ACTIVE_JOBS_PER_USER", 1)
    monkeypatch.setitem(research_jobs.KINDS, "test_echo", research_jobs.JobKind(
        dict, "research_job_helpers:echo_task", "TEST_JOB"))
    research_jobs.enqueue(db, first_user.id, "test_echo", {"n": 1})
    at(monkeypatch, 2024, 3, 31, 12)
    with caplog.at_level(logging.INFO, logger=shadow_scheduler.__name__):
        assert tick(db) == 2
    assert [j.params_json["deployment_id"] for j in active(db)] == [first["id"], second["id"]]
    assert [r.getMessage() for r in caplog.records if r.name == shadow_scheduler.__name__] == []
    # The limit still holds the owner's research, at the one job it had.
    assert research_jobs.active_jobs(db, first_user.id) == 1
    with pytest.raises(research_jobs.QueueFull):
        research_jobs.enqueue(db, first_user.id, "test_echo", {"n": 2})


def test_a_deployment_that_cannot_be_scheduled_holds_back_no_other(client, db, market, monkeypatch, caplog):
    _, first = deployed(client, db, monkeypatch)
    _, second = another(
        monkeypatch, lambda email: deployed(client, db, monkeypatch, user=make_user(db, email)), "second@example.com")
    latest = shadow_runs._latest

    def broken(db, deployment_id):
        if deployment_id == first["id"]:
            raise RuntimeError("unreadable")
        return latest(db, deployment_id)

    monkeypatch.setattr(shadow_runs, "_latest", broken)
    at(monkeypatch, 2024, 3, 31, 12)
    with caplog.at_level(logging.ERROR, logger=shadow_scheduler.__name__):
        assert tick(db) == 1
    assert [j.params_json["deployment_id"] for j in active(db)] == [second["id"]]
    assert [r.getMessage() for r in caplog.records] == [
        f"shadow scheduler: deployment {first['id']} could not be scheduled"]


def test_one_api_process_schedules_at_a_time(client, db, Session, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(main, "engine", Session.kw["bind"])
    monkeypatch.setattr(main, "SessionLocal", Session)
    at(monkeypatch, 2024, 3, 31, 12)
    with main.engine.connect() as other:
        assert other.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": main._SHADOW_SCHEDULE_LOCK_KEY}).scalar()
        assert main.schedule_shadow_sessions_once() == 0
        other.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": main._SHADOW_SCHEDULE_LOCK_KEY})
        other.commit()
    assert active(db) == []
    assert main.schedule_shadow_sessions_once() == 1
    assert [j.params_json for j in active(db)] == [{"deployment_id": deployment["id"], "as_of": None}]


# --------------------------------------------------------------------------
# Demotion (R7-4a): two missed sessions in a row
# --------------------------------------------------------------------------

def test_two_sessions_with_no_row_by_their_deadlines_demote_the_deployment(client, db, longer_market, monkeypatch):
    """Nothing ran them (the runtime was down). One miss is caught up; the
    second in a row stops the deployment, whatever waits in the queue."""
    user, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", windowed(longer_market))
    at(monkeypatch, 2024, 3, 25, 6)
    assert tick(db) == 1
    assert run_queued(db)[1]["status"] == "succeeded"
    restamp(db, "2024-03-22", market_data.utcnow())
    # Tuesday's close, the deadline of Monday's session, has passed: one miss, queued all the same.
    at(monkeypatch, 2024, 3, 27, 19, 59)
    assert tick(db) == 1
    [waiting] = active(db)
    assert waiting.params_json["as_of"] == "2024-03-25"
    at(monkeypatch, 2024, 3, 27, 20, 0, 1)
    assert tick(db) == 0
    [begun, stopped] = rows(db)
    assert (begun.id, stopped.action, stopped.stop_reason) == (deployment["id"], "stopped", "missed_sessions")
    assert stopped.demotion == {"checked_at": "2024-03-27T20:00:01+00:00", "missed": [
        {"as_of": "2024-03-25", "deadline_at": "2024-03-26T20:00:00+00:00", "recorded_at": None, "unanswered": [],
         "job": {"job_id": waiting.id, "status": "queued", "error_status": None, "error_detail": None}},
        {"as_of": "2024-03-26", "deadline_at": "2024-03-27T20:00:00+00:00", "recorded_at": None, "unanswered": [],
         "job": None}]}
    [_, (action, resource, details)] = audits(db, user)
    assert (action, resource) == (strategy_deployments.AUDIT_DEMOTED, deployment["strategy_version_id"])
    assert details == {"deployment_id": deployment["id"], "stop_id": stopped.id, "seq": 2,
                       "stop_reason": "missed_sessions", "demotion": stopped.demotion}
    assert security_service.verify_audit_chain(db)
    # The session still queued records nothing: its deployment has stopped.
    refused(run_queued(db)[1], 422, "has been stopped")
    assert [s.as_of.isoformat() for s in sessions(db)] == ["2024-03-22"]
    # A person starts the version again: the new deployment has missed nothing.
    again = start(client, user, deployment["approval_id"])
    assert again.status_code == 201, again.text
    assert tick(db) == 1
    assert [j.params_json for j in active(db)] == [{"deployment_id": again.json()["id"], "as_of": None}]


@pytest.mark.parametrize("late,missed,missed_after_the_next_deadline", [
    ((False, True), [], ["2024-03-26", "2024-03-27"]), ((True, False), [], []),
    ((True, True), ["2024-03-25", "2024-03-26"], ["2024-03-25", "2024-03-26"]),
], ids=["the-last-one", "the-one-before", "both"])
def test_two_sessions_recorded_late_in_a_row_are_missed(
        client, db, longer_market, monkeypatch, late, missed, missed_after_the_next_deadline):
    """Wednesday's session has no row: it is missed too once Thursday has closed."""
    _, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", windowed(longer_market))
    due = {"2024-03-25": dt.datetime(2024, 3, 26, 20, tzinfo=UTC),
           "2024-03-26": dt.datetime(2024, 3, 27, 20, tzinfo=UTC)}
    for (as_of, deadline), was_late in zip(due.items(), late):
        assert run(db, deployment["id"], as_of)["status"] == "succeeded"
        restamp(db, as_of, deadline + dt.timedelta(seconds=1 if was_late else 0))
    for now, expected in ((dt.datetime(2024, 3, 28, 20, tzinfo=UTC), missed),
                          (dt.datetime(2024, 3, 28, 20, 0, 1, tzinfo=UTC), missed_after_the_next_deadline)):
        assert [m["as_of"] for m in shadow_scheduler._missed(db, deployment["id"], now)] == expected


def test_a_session_recorded_on_time_as_the_scheduler_takes_the_lock_is_not_missed(
        client, db, Session, longer_market, monkeypatch):
    """The runtime records a session under the version's lock. One it
    commits on time, while the scheduler waits for that lock, counts."""
    _, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", windowed(longer_market))
    for as_of in ("2024-03-25", "2024-03-26"):
        assert run(db, deployment["id"], as_of)["status"] == "succeeded"
    at(monkeypatch, 2024, 3, 28, 5)
    assert len(shadow_scheduler._missed(db, deployment["id"], market_data.utcnow())) == 2
    lock = shadow_scheduler.strategy_approvals.lock

    def recorded_meanwhile(session, user_id, version_id):
        with Session() as runtime:
            restamp(runtime, "2024-03-26", dt.datetime(2024, 3, 27, 19, tzinfo=UTC))
        lock(session, user_id, version_id)

    with monkeypatch.context() as m:
        m.setattr(shadow_scheduler.strategy_approvals, "lock", recorded_meanwhile)
        assert shadow_scheduler._trigger(db, deployment["id"], rows(db)[0].user_id) is None
    assert len(rows(db)) == 1


def test_a_deployment_past_the_end_of_its_calendar_is_demoted(client, db, longer_market, india_ends_in_2026,
                                                              monkeypatch):
    """India's calendar ends with 2026 here. The last session of that year
    fills on a day no calendar knows, so it cannot run, nor can any after
    it: each is missed at the end of the next weekday in Mumbai."""
    _, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", windowed(longer_market))
    assert run(db, deployment["id"], "2024-03-25")["status"] == "succeeded"
    restamp(db, "2024-03-25", dt.datetime(2026, 12, 31, 1, tzinfo=UTC), as_of=dt.date(2026, 12, 30),
            deadline_at=dt.datetime(2026, 12, 31, 10, tzinfo=UTC), markets='["INDIA"]')
    at(monkeypatch, 2027, 1, 4, 18, 30)
    assert tick(db) == 0 and len(rows(db)) == 1
    at(monkeypatch, 2027, 1, 4, 18, 30, 1)
    assert tick(db) == 0
    [_, stopped] = rows(db)
    assert [(m["as_of"], m["deadline_at"], m["unanswered"]) for m in stopped.demotion["missed"]] == [
        ("2026-12-31", "2027-01-01T18:30:00+00:00", ["INDIA"]), ("2027-01-01", "2027-01-04T18:30:00+00:00", ["INDIA"])]


def test_when_a_session_is_due(india_ends_in_2026):
    day, when = dt.date, lambda *args: dt.datetime(*args, tzinfo=UTC)
    # The earliest close of the session that fills it: New York's on Easter Monday, XETRA being closed.
    assert shadow_scheduler._due_by(["US", "XETRA"], day(2024, 3, 28)) == (when(2024, 4, 1, 20), [])
    for markets, as_of in ((["US"], day(2024, 3, 28)), (["US", "XETRA"], day(2024, 4, 2)),
                           (["CRYPTO"], day(2024, 3, 30))):
        assert shadow_scheduler._due_by(markets, as_of) == (shadow_runs._deadline_of(markets, as_of), [])
    # A day one of the markets is closed is no session, whatever the others say.
    assert shadow_scheduler._due_by(["US", "XETRA"], day(2024, 4, 1)) is None
    assert shadow_scheduler._due_by(["INDIA", "US"], day(2027, 1, 1)) is None
    # No calendar covers Mumbai in 2027 here: a weekday counts, due by the end of the next one; a weekend day does not.
    assert shadow_scheduler._due_by(["INDIA"], day(2027, 1, 1)) == (when(2027, 1, 4, 18, 30), ["INDIA"])
    assert shadow_scheduler._due_by(["INDIA"], day(2027, 1, 2)) is None
    assert shadow_scheduler._due_by(["INDIA", "US"], day(2027, 1, 4)) == (when(2027, 1, 5, 18, 30), ["INDIA"])


# --------------------------------------------------------------------------
# Demotion (R7-4a): a run error stops the deployment at once
# --------------------------------------------------------------------------

def _utc(when):
    return when if when.tzinfo is not None else when.replace(tzinfo=UTC)


def test_a_session_the_version_cannot_run_demotes_its_deployment_at_once(client, db, market, monkeypatch):
    """Decision 7: a run error demotes at once. The stop names the trigger
    and keeps what showed it; only a new start runs the version again."""
    user, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(shadow_runs, "REFUSED_FAMILIES", frozenset({"EQUITY_EOD"}))
    done = run(db, deployment["id"], "2024-03-26")
    refused(done, 422, "Shadow sessions of EQUITY_EOD strategies are not supported")
    assert done["error"]["code"] == RUN_ERROR

    at(monkeypatch, 2024, 3, 31, 12)
    assert tick(db) == 0 and active(db) == []
    job = db.get(models.ResearchJob, done["job_id"])
    expected = {"job_id": done["job_id"], "as_of": "2024-03-26", "error_status": 422,
                "error_detail": done["error"]["detail"]}
    [begun, stopped] = rows(db)
    assert (begun.id, stopped.seq, stopped.follows, stopped.action, stopped.stop_reason) == (
        deployment["id"], 2, 1, "stopped", RUN_ERROR)
    demotion = dict(stopped.demotion)
    failed_at = demotion.pop("failed_at")
    assert demotion == expected
    assert dt.datetime.fromisoformat(failed_at) == _utc(job.finished_at) and failed_at.endswith("+00:00")

    [(started, _, _), (action, resource, details)] = audits(db, user)
    assert (started, action, resource) == (
        "STRATEGY_DEPLOYMENT_STARTED", strategy_deployments.AUDIT_DEMOTED, deployment["strategy_version_id"])
    assert details == {"deployment_id": deployment["id"], "stop_id": stopped.id, "seq": 2,
                       "stop_reason": RUN_ERROR, "demotion": stopped.demotion}
    assert security_service.verify_audit_chain(db)

    # The person sees the deployment stopped, and why.
    shown = client.get(f"{URL}/{deployment['id']}", headers=bearer(user)).json()
    assert (shown["running"], shown["stopped_by"]) == (False, stopped.id)
    [stop_view] = [r for r in client.get(URL, headers=bearer(user)).json() if r["id"] == stopped.id]
    assert (stop_view["stop_reason"], stop_view["demotion"]) == (RUN_ERROR, stopped.demotion)

    # Nothing more happens on later ticks,
    assert tick(db) == 0 and active(db) == [] and len(rows(db)) == 2
    assert len(audits(db, user)) == 2
    # until a person starts the version again: a new deployment, scheduled as any.
    again = start(client, user, deployment["approval_id"])
    assert again.status_code == 201, again.text
    assert tick(db) == 1
    assert [j.params_json for j in active(db)] == [{"deployment_id": again.json()["id"], "as_of": None}]


def test_the_stop_names_a_run_error_over_the_misses_it_caused(client, db, longer_market, monkeypatch):
    """No API process ticked for days after the version stopped running, so
    both triggers hold at the first tick. The run error is the cause."""
    _, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", windowed(longer_market))
    assert run(db, deployment["id"], "2024-03-25")["status"] == "succeeded"
    restamp(db, "2024-03-25", dt.datetime(2024, 3, 26, 5, tzinfo=UTC))
    monkeypatch.setattr(shadow_runs, "REFUSED_FAMILIES", frozenset({"EQUITY_EOD"}))
    assert run(db, deployment["id"], "2024-03-26")["error"]["code"] == RUN_ERROR
    at(monkeypatch, 2024, 3, 29, 5)
    assert [m["as_of"] for m in shadow_scheduler._missed(db, deployment["id"], market_data.utcnow())] == [
        "2024-03-26", "2024-03-27"]
    assert tick(db) == 0
    assert [r.stop_reason for r in rows(db)] == [None, RUN_ERROR]


def test_a_symbol_trading_where_no_calendar_covers_demotes_its_deployment(client, db, market, monkeypatch):
    """A run error raised in the job process reaches the job's row (the
    worker's error tuple carries its code), and the scheduler demotes on it."""
    user, deployment = deployed(client, db, monkeypatch)
    instruments = market_data.MarketData.instruments

    def elsewhere(self):
        found = instruments(self)
        return {**found, "BBB": {**found["BBB"], "exchange": "XYZ"}} if "BBB" in found else found

    monkeypatch.setattr(market_data.MarketData, "instruments", elsewhere)
    done = run(db, deployment["id"], "2024-03-26")
    refused(done, 422, "No market calendar covers BBB, so its sessions cannot be known")
    assert done["error"]["code"] == RUN_ERROR
    at(monkeypatch, 2024, 3, 31, 12)
    assert tick(db) == 0 and active(db) == []
    [_, stopped] = rows(db)
    assert (stopped.stop_reason, stopped.demotion["job_id"], stopped.demotion["error_status"]) == (
        RUN_ERROR, done["job_id"], 422)
    assert [action for action, _, _ in audits(db, user)] == [
        "STRATEGY_DEPLOYMENT_STARTED", strategy_deployments.AUDIT_DEMOTED]


def test_a_symbol_the_provider_did_not_answer_for_demotes_nothing(client, db, market, monkeypatch):
    """A symbol missing from the prices because its fetch failed is data,
    not the version: the session waits (409) with no run error, and the
    deployment keeps running."""
    user, deployment = deployed(client, db, monkeypatch)
    fake = dataset_providers._yahoo_fetch

    def fetch(symbol, start, end):
        if symbol == "BBB":
            raise dataset_providers.ProviderError("the provider failed (ConnectionError)")
        return fake(symbol, start, end)

    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", fetch)
    done = run(db, deployment["id"], "2024-03-26")
    assert (done["status"], done["error"]["status_code"]) == ("failed", 409), done
    assert "code" not in done["error"], done
    at(monkeypatch, 2024, 3, 31, 12)
    tick(db)
    assert [(r.seq, r.action) for r in rows(db)] == [(1, "started")]
    assert [action for action, _, _ in audits(db, user)] == ["STRATEGY_DEPLOYMENT_STARTED"]


def test_only_a_symbol_known_to_trade_where_no_calendar_covers_is_a_run_error():
    us = {"instrument_type": "equity", "exchange": "NMS", "currency": "USD"}
    with pytest.raises(TaskError) as unknown:  # the prices do not describe X
        shadow_runs._markets(["AAA", "X"], {"AAA": us})
    with pytest.raises(TaskError) as elsewhere:  # they do, on an exchange no calendar covers
        shadow_runs._markets(["AAA", "X"], {"AAA": us, "X": {**us, "exchange": "XYZ"}})
    assert (unknown.value.status_code, unknown.value.error_code) == (422, None)
    assert (elsewhere.value.status_code, elsewhere.value.error_code) == (422, RUN_ERROR)
    assert shadow_runs._markets(["AAA"], {"AAA": us}) == ["US"]


def test_a_deployment_stopped_before_its_run_error_is_read_is_not_demoted(client, db, market, monkeypatch):
    user, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(shadow_runs, "REFUSED_FAMILIES", frozenset({"EQUITY_EOD"}))
    assert run(db, deployment["id"], "2024-03-26")["error"]["code"] == RUN_ERROR
    assert stop(client, user, deployment["id"]).status_code == 201
    db.rollback()
    assert shadow_scheduler.demote_if_due(db, deployment["id"], user.id) is None
    assert [(r.seq, r.stop_reason, r.demotion) for r in rows(db)] == [(1, None, None), (2, "owner_stopped", None)]
    assert [action for action, _, _ in audits(db, user)] == [
        "STRATEGY_DEPLOYMENT_STARTED", "STRATEGY_DEPLOYMENT_STOPPED"]
    # The service demotes only on decision 7's triggers, with what showed them.
    for reason, demotion in (("owner_stopped", {}), ("approval_withdrawn", {}), (RUN_ERROR, None),
                             (RUN_ERROR, ["j"])):
        with pytest.raises(ValueError):
            strategy_deployments.demote(db, deployment["id"], reason, demotion)


def test_the_database_keeps_an_error_code_to_a_failed_job_and_a_known_code(client, db, market, monkeypatch):
    _, deployment = deployed(client, db, monkeypatch)
    job = shadow_runs.queue(db, deployment["id"], dt.date(2024, 3, 26))
    failed = "status = 'failed', finished_at = now(), error_status = 422, error_detail = 'refused'"
    for changes in ("error_code = 'run_error'",  # a queued job
                    f"{failed}, error_code = 'made_up'",
                    "status = 'succeeded', finished_at = now(), result_json = '{}', error_code = 'run_error'"):
        db.rollback()
        with pytest.raises(IntegrityError, match="ck_research_jobs_error_code"):
            db.execute(text(f"UPDATE research_jobs SET {changes} WHERE id = :id"), {"id": job.id})
    db.rollback()
    db.execute(text(f"UPDATE research_jobs SET {failed}, error_code = 'run_error' WHERE id = :id"), {"id": job.id})
    db.commit()
    db.expire_all()
    assert research_jobs.view(db, db.get(models.ResearchJob, job.id))["error"] == {
        "status_code": 422, "detail": "refused", "code": RUN_ERROR}


# --------------------------------------------------------------------------
# Demotion (R7-4a-4): risk past what the version declares, another engine
# --------------------------------------------------------------------------

def ended_with(db, as_of, *, equity=None, share=None, exhausted=False, written=None, **columns):
    """The session ``as_of`` as if it had ended with ``equity`` and measured
    ``share`` and ``exhausted`` on its bar, written on time unless ``written``."""
    [row] = [s for s in sessions(db) if s.as_of.isoformat() == as_of]
    if equity is not None:
        columns["end_state"] = json.dumps({**row.end_state, "equity": equity})
    risk = {"max_position_share": row.risk["max_position_share"] if share is None else share,
            "equity_exhausted": exhausted}
    restamp(db, as_of, written or row.deadline_at - dt.timedelta(hours=1), **{"risk": json.dumps(risk), **columns})


@pytest.fixture
def three_sessions(client, db, longer_market, monkeypatch):
    """A deployment with the sessions of 2024-03-25 to 27 recorded on time,
    now 2024-03-28 05:00 UTC, when Wednesday's fill is still ahead. Its
    version declares at most a 20% drawdown and a 50% position."""
    user, deployment = deployed(client, db, monkeypatch)
    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", windowed(longer_market))
    for as_of in ("2024-03-25", "2024-03-26", "2024-03-27"):
        assert run(db, deployment["id"], as_of)["status"] == "succeeded"
        ended_with(db, as_of)
    at(monkeypatch, 2024, 3, 28, 5)
    db.rollback()
    version = db.get(models.StrategyVersion, deployment["strategy_version_id"])
    limits = strategy_registry.spec_of(version).risk_limits
    assert (limits.max_drawdown_bps, limits.max_position_bps) == (2_000, 5_000)
    assert shadow_scheduler._trigger(db, deployment["id"], user.id) is None
    return user, deployment


def triggered(db, three_sessions):
    user, deployment = three_sessions
    db.rollback()
    return shadow_scheduler._trigger(db, deployment["id"], user.id)


def test_a_deployment_is_held_to_the_drawdown_its_version_declares_from_its_highest_equity(db, three_sessions):
    # From the initial capital, 100,000: a fall of exactly 20% is within the limit, as in validation.
    ended_with(db, "2024-03-25", equity=80_000.0)
    assert triggered(db, three_sessions) is None
    ended_with(db, "2024-03-25", equity=79_999.0)
    reason, shown = triggered(db, three_sessions)
    assert reason == "risk_breach"
    assert shown == {"breaches": {"max_drawdown_bps": {
        "as_of": "2024-03-25", "labels": ["single_source"], "limit_bps": 2_000,
        "value_bps": pytest.approx(2_000.1), "equity": 79_999.0, "peak": CAPITAL, "peak_as_of": None}}}
    # From the highest of its sessions, over several: no one of them fell 20%.
    ended_with(db, "2024-03-25", equity=120_000.0)
    ended_with(db, "2024-03-26", equity=100_000.0)
    ended_with(db, "2024-03-27", equity=96_000.0)
    assert triggered(db, three_sessions) is None
    ended_with(db, "2024-03-27", equity=95_000.0)
    reason, shown = triggered(db, three_sessions)
    drawdown = shown["breaches"]["max_drawdown_bps"]
    assert reason == "risk_breach" and list(shown["breaches"]) == ["max_drawdown_bps"]
    assert (drawdown["as_of"], drawdown["peak"], drawdown["peak_as_of"]) == ("2024-03-27", 120_000.0, "2024-03-25")
    # It stays breached once the equity is back, and names the first session past the limit.
    ended_with(db, "2024-03-26", equity=90_000.0)
    ended_with(db, "2024-03-27", equity=130_000.0)
    reason, shown = triggered(db, three_sessions)
    assert (reason, shown["breaches"]["max_drawdown_bps"]["as_of"]) == ("risk_breach", "2024-03-26")
    assert shown["breaches"]["max_drawdown_bps"]["value_bps"] == pytest.approx(2_500)
    # A deeper fall after it does not take its place.
    ended_with(db, "2024-03-27", equity=80_000.0)
    assert triggered(db, three_sessions) == (reason, shown)


def test_a_deployment_is_held_to_the_position_its_version_declares(db, three_sessions):
    ended_with(db, "2024-03-26", share=0.5)
    assert triggered(db, three_sessions) is None
    ended_with(db, "2024-03-26", share=0.5001)
    ended_with(db, "2024-03-27", share=0.9, labels='["provisional_close", "single_source"]')
    reason, shown = triggered(db, three_sessions)
    assert (reason, shown) == ("risk_breach", {"breaches": {"max_position_bps": {
        "as_of": "2024-03-26", "labels": ["single_source"], "limit_bps": 5_000, "value_bps": pytest.approx(5_001)}}})
    # Each limit names its own first session, with the labels that qualify its closes.
    ended_with(db, "2024-03-26", share=0.1, equity=70_000.0)
    reason, shown = triggered(db, three_sessions)
    assert reason == "risk_breach"
    assert {limit: (b["as_of"], b["labels"]) for limit, b in shown["breaches"].items()} == {
        "max_drawdown_bps": ("2024-03-26", ["single_source"]),
        "max_position_bps": ("2024-03-27", ["provisional_close", "single_source"])}


@pytest.mark.parametrize("ended", [{"equity": 0.0}, {"equity": -5.0}, {"exhausted": True}], ids=str)
def test_a_deployment_whose_equity_is_used_up_is_demoted_for_that(db, three_sessions, ended):
    """Even where the last mark is above zero, when it was not before the
    session's fills. The drawdown it implies is not what the stop names."""
    ended_with(db, "2024-03-25", equity=70_000.0)
    assert triggered(db, three_sessions)[0] == "risk_breach"
    ended_with(db, "2024-03-26", **ended)
    [row] = [s for s in sessions(db) if s.as_of.isoformat() == "2024-03-26"]
    assert triggered(db, three_sessions) == ("equity_exhausted", {
        "as_of": "2024-03-26", "equity": row.end_state["equity"], "initial_capital": CAPITAL,
        "labels": ["single_source"]})


def test_a_session_from_before_migration_0030_is_held_to_the_drawdown_only(db, three_sessions):
    db.execute(text("ALTER TABLE shadow_sessions DROP CONSTRAINT ck_shadow_sessions_risk"))
    db.commit()
    ended_with(db, "2024-03-26", risk=None)
    db.rollback()
    assert [s.risk is None for s in sessions(db)] == [False, True, False]
    assert triggered(db, three_sessions) is None
    ended_with(db, "2024-03-27", equity=60_000.0)
    assert triggered(db, three_sessions)[0] == "risk_breach"


def test_a_deployment_on_another_engine_than_it_was_validated_on_is_demoted(client, db, three_sessions, monkeypatch):
    user, deployment = three_sessions
    validated = event_simulator.ENGINE_VERSION
    # The runtime was upgraded first, and ran a session on it.
    ended_with(db, "2024-03-27", engine_version="qs-event-engine-next")
    assert triggered(db, three_sessions) == ("engine_mismatch", {
        "validated": validated, "scheduler": validated, "sessions": [validated, "qs-event-engine-next"]})
    # The API was.
    ended_with(db, "2024-03-27", engine_version=validated)
    assert triggered(db, three_sessions) is None
    monkeypatch.setattr(event_simulator, "ENGINE_VERSION", "qs-event-engine-next")
    assert tick(db) == 0 and active(db) == []
    [_, stopped] = rows(db)
    assert (stopped.stop_reason, stopped.demotion) == ("engine_mismatch", {
        "validated": validated, "scheduler": "qs-event-engine-next", "sessions": [validated]})
    # The version runs again only once validated on this engine.
    assert start(client, user, deployment["approval_id"]).status_code == 409


def test_a_deployment_on_another_engine_is_demoted_before_its_first_session(client, db, market, monkeypatch):
    deployed(client, db, monkeypatch)
    at(monkeypatch, 2024, 3, 31, 12)
    monkeypatch.setattr(event_simulator, "ENGINE_VERSION", "qs-event-engine-next")
    assert tick(db) == 0 and active(db) == []
    [_, stopped] = rows(db)
    assert (stopped.stop_reason, stopped.demotion["sessions"]) == ("engine_mismatch", [])


def test_a_version_started_again_is_not_held_to_its_last_deployments_sessions(client, db, three_sessions):
    """A person's new start has a book and a peak of its own."""
    user, deployment = three_sessions
    ended_with(db, "2024-03-26", equity=0.0, share=0.9)
    ended_with(db, "2024-03-27", equity=60_000.0, share=0.9, engine_version="qs-event-engine-next")
    assert tick(db) == 0
    assert [r.stop_reason for r in rows(db)] == [None, "equity_exhausted"]
    again = start(client, user, deployment["approval_id"])
    assert again.status_code == 201, again.text
    assert tick(db) == 1
    assert [j.params_json for j in active(db)] == [{"deployment_id": again.json()["id"], "as_of": None}]
    assert [r.action for r in rows(db)] == ["started", "stopped", "started"]


def test_the_stop_names_the_first_trigger_that_holds(db, three_sessions, monkeypatch):
    """All five hold; each is put right in turn, and the next one is named."""
    user, deployment = three_sessions
    past = dt.datetime(2024, 4, 5, tzinfo=UTC)  # past every deadline: late, so missed
    ended_with(db, "2024-03-25", equity=70_000.0)
    ended_with(db, "2024-03-26", equity=0.0, written=past)
    ended_with(db, "2024-03-27", written=past)
    engine = event_simulator.ENGINE_VERSION
    with monkeypatch.context() as m:
        m.setattr(event_simulator, "ENGINE_VERSION", "qs-event-engine-next")
        job = shadow_runs.queue(db, deployment["id"], dt.date(2024, 3, 28))
        db.execute(text("UPDATE research_jobs SET status = 'failed', finished_at = now(), error_status = 422,"
                        " error_detail = 'refused', error_code = 'run_error' WHERE id = :id"), {"id": job.id})
        db.commit()
        assert triggered(db, three_sessions)[0] == "run_error"
        db.execute(text("UPDATE research_jobs SET error_code = NULL WHERE id = :id"), {"id": job.id})
        db.commit()
        assert triggered(db, three_sessions)[0] == "equity_exhausted"
        ended_with(db, "2024-03-26", equity=CAPITAL, written=past)
        assert triggered(db, three_sessions)[0] == "risk_breach"
        ended_with(db, "2024-03-25", equity=CAPITAL)
        assert triggered(db, three_sessions)[0] == "engine_mismatch"
    assert event_simulator.ENGINE_VERSION == engine
    assert triggered(db, three_sessions)[0] == "missed_sessions"
    ended_with(db, "2024-03-27")
    assert triggered(db, three_sessions) is None


def test_a_version_that_no_longer_loads_is_demoted_by_its_next_sessions_run_error(
        db, three_sessions, longer_market, monkeypatch):
    """Its limits cannot be read, so the scheduler lets its next session run,
    which the runtime refuses for good; held back, it would never stop."""
    def unreadable(version):
        raise strategy_registry.StrategyRegistryError("the stored spec no longer validates")

    monkeypatch.setattr(strategy_registry, "spec_of", unreadable)
    at(monkeypatch, 2024, 3, 29, 5)
    assert tick(db) == 1
    as_of, done = run_queued(db)
    assert (as_of, done["error"]["code"]) == ("2024-03-28", RUN_ERROR)
    assert tick(db) == 0 and [r.stop_reason for r in rows(db)] == [None, RUN_ERROR]


def test_a_holding_that_outgrows_its_limit_demotes_the_deployment(client, db, market, monkeypatch, caplog):
    """End to end: the strategy buys BBB with 2% of its equity, which then
    rises sixtyfold. The engine measures it past half of the equity, the
    session is recorded, and the next tick stops the deployment."""
    user, deployment = deployed(client, db, monkeypatch)

    def soared(symbol, start, end):
        frame, meta = market(symbol, start, end)
        if symbol == "BBB":
            frame = frame.copy()
            late = frame.index.date >= dt.date(2024, 2, 23)
            prices = [c for c in frame.columns if c in ("Open", "High", "Low", "Close", "Adj Close")]
            frame.loc[late, prices] = frame.loc[late, prices] * 60
        return frame, meta

    monkeypatch.setattr(dataset_providers, "_yahoo_fetch", windowed(soared))
    for as_of in ("2024-02-21", "2024-02-22"):
        assert run(db, deployment["id"], as_of)["status"] == "succeeded"
        restamp(db, as_of, dt.datetime.fromisoformat(as_of).replace(tzinfo=UTC) + dt.timedelta(days=1))
    at(monkeypatch, 2024, 2, 24, 12)
    assert tick(db) == 1
    as_of, done = run_queued(db)
    assert (as_of, done["status"]) == ("2024-02-23", "succeeded"), done
    share = done["result"]["risk"]["max_position_share"]
    assert 0.5 < share < 0.6
    restamp(db, as_of, market_data.utcnow())
    with caplog.at_level(logging.WARNING, logger=shadow_scheduler.__name__):
        assert tick(db) == 0 and active(db) == []
    [_, stopped] = rows(db)
    assert (stopped.stop_reason, stopped.demotion) == ("risk_breach", {"breaches": {"max_position_bps": {
        "as_of": "2024-02-23", "labels": ["single_source"], "limit_bps": 5_000, "value_bps": share * 10_000}}})
    assert [r.getMessage() for r in caplog.records if r.name == shadow_scheduler.__name__] == [
        f"shadow scheduler: deployment {deployment['id']} demoted (risk_breach): "
        f"max_position_bps 5000 passed at {share * 10_000:.1f} on 2024-02-23"]
    [_, (action, resource, details)] = audits(db, user)
    assert (action, resource) == (strategy_deployments.AUDIT_DEMOTED, deployment["strategy_version_id"])
    assert details == {"deployment_id": deployment["id"], "stop_id": stopped.id, "seq": 2,
                       "stop_reason": "risk_breach", "demotion": stopped.demotion}
    assert security_service.verify_audit_chain(db)
    [view] = [r for r in client.get(URL, headers=bearer(user)).json() if r["id"] == stopped.id]
    assert (view["stop_reason"], view["demotion"]) == ("risk_breach", stopped.demotion)
