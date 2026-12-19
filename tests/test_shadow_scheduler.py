# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The shadow-session scheduler (R7-3b-4): services/shadow_scheduler.py,
ticked by the API (main.schedule_shadow_sessions_once).

Deployments, markets and the runtime are those of test_shadow_runs: the
synthetic market of business days, Good Friday 2024-03-29 included, and
"now" set by each test.
"""
import datetime as dt
import logging
import types

import pytest
from sqlalchemy import select, text

from backend import main, models
from backend.services import (dataset_holdouts, dataset_providers, market_calendars, market_data, research_jobs,
                              shadow_runs, shadow_scheduler)
from test_shadow_runs import deployed, finish, longer_market, refused, sessions, windowed  # noqa: F401
from test_strategy_approvals import client  # noqa: F401
from test_strategy_deployments import _insert, approved, start, stop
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
    # Monday's bar is final at midnight in New York, not before.
    assert tick(db) == 0 and active(db) == []

    # Thursday 05:00 UTC: Monday's to Wednesday's sessions were missed; they run in order.
    at(monkeypatch, 2024, 3, 28, 5)
    ran = []
    while tick(db):
        as_of, done = run_queued(db)
        assert done["status"] == "succeeded", done
        ran.append(as_of)
    assert ran == ["2024-03-25", "2024-03-26", "2024-03-27"]

    # Tuesday 2024-04-02 05:00 UTC: Thursday's, then Easter Monday's (Good Friday is no NYSE session),
    at(monkeypatch, 2024, 4, 2, 5)
    assert tick(db) == 1
    assert run_queued(db)[1]["result"]["as_of"] == "2024-03-28"
    assert tick(db) == 1
    as_of, done = run_queued(db)
    # whose prices hold a bar on Good Friday: refused for good, and never queued again.
    assert as_of == "2024-04-01"
    refused(done, 422, "The prices hold a bar on 2024-03-29")
    later = research_jobs.utcnow() + 2 * shadow_scheduler.RETRY_PAUSE
    monkeypatch.setattr(research_jobs, "utcnow", lambda: later)
    assert tick(db) == 0 and active(db) == []
    assert [(s.seq, s.as_of.isoformat(), s.previous_as_of and s.previous_as_of.isoformat())
            for s in sessions(db)] == [
        (1, "2024-03-22", None), (2, "2024-03-25", "2024-03-22"), (3, "2024-03-26", "2024-03-25"),
        (4, "2024-03-27", "2024-03-26"), (5, "2024-03-28", "2024-03-27")]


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


def test_the_next_session_is_the_first_day_every_market_holds_one():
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
    # No reviewed NSE calendar covers 2027 yet: the chain stops at the year's end.
    assert shadow_scheduler.next_session(["INDIA"], day(2026, 12, 31)) is None
    assert shadow_scheduler.next_session(["INDIA", "US"], day(2026, 12, 31)) is None


@pytest.mark.parametrize("last_session", [
    dt.date(2026, 12, 30),  # the next session is known, but not the one it fills at
    dt.date(2026, 12, 31),  # no next session is known
])
def test_a_day_no_calendar_can_answer_stops_the_chain(client, db, market, monkeypatch, caplog, last_session):
    """No reviewed NSE calendar covers 2027 yet: a deployment trading in
    India stops at the end of 2026, and says so on every tick."""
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
