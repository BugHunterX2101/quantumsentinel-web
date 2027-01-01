# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — the shadow-session scheduler (R7-3b-4).

A loop in the API (main._shadow_scheduler) that keeps each running
deployment's shadow sessions (shadow_runs.py) coming in date order. It runs
as the app role and reads only the database: the datasets that say where a
universe trades live in a volume the API does not mount, so it takes the
markets from the last session recorded (``shadow_sessions.markets``).

It works from state, not from a timetable. On each tick, for each running
deployment that recorded the period and capital its sessions run with
(migration 0027), with no shadow job of its own queued or running:

* with no session recorded, it queues the first one without a date, and
  the runtime picks it (shadow_runs.first_session);
* otherwise it queues the session after the last one recorded: the first
  day after it that is a session of every market the last one recorded,
  which is the only session the job accepts (its prices keep only the days
  every symbol has one), once that session's bar is final in every market
  (market_calendars.run_window). A session whose deadline has passed is
  still queued: it is recorded late, and the chain goes on.

A day some calendar cannot answer (a year not yet reviewed) stops the chain
there: nothing past it is queued, and each tick logs it. A session refused
with 422 can never run as asked and is not queued again; one refused
otherwise is queued again RETRY_PAUSE after the refusal. Only a failed
job's row says why it failed, so once research_jobs.purge_finished deletes
it, the session is queued once more (and refused again, at worst once per
retention period).

A session is queued whatever its owner's research jobs: the runtime's
jobs are outside RESEARCH_MAX_ACTIVE_JOBS_PER_USER and do not count toward
it (research_jobs._outside_limit), so research can neither hold a session
back past its deadline nor lose a slot to one. What bounds them is this
loop: at most one queued or running per running deployment.

Before it queues anything, it demotes a running deployment that a trigger of
design review decision 7 holds for: stopped, with the trigger as its stop
reason and what showed it (strategy_deployments.demote), and audited. For
now (R7-4a) the triggers are, in the order the stop names one when several
hold:

* a run error: a shadow job refused because the version cannot run as asked
  (research_tasks.RUN_ERROR), at once;
* a session not reproduced by what it recorded: a shadow job refused because
  running the session before it again gave other prices, another book or
  other orders (research_tasks.NOT_REPRODUCIBLE), at once;
* a final close restated: a shadow job refused because its snapshot moved one
  that the session before it ran on (research_tasks.BAR_RESTATED), at once;
* its risk past what the version declares (``_breach``): the equity used up,
  or ``max_drawdown_bps`` or ``max_position_bps`` breached;
* another engine version than the one it was validated on
  (``_engine_mismatch``);
* MISSES_TO_DEMOTE missed sessions in a row (``_missed``).

The breaches are read from every session recorded, late ones included, so
one recorded before its limits were checked here counts as well. A breach
holds whatever its closes' sources (a provisional close, or one a second
source disagrees with): the stop keeps the session's labels, which say so.

A miss is not stored: it is read from the rows and the calendars on each
tick. A session is missed when its row is late, or when no row came by its
deadline, whatever the reason: the provider had no close, the API or the
runtime was down, or the session was refused. A day some calendar cannot
answer counts too, once its deadline has passed: the chain has stopped
there, and a feed outage is never taken for a holiday. A deployment with no
session recorded has none counted, since nothing here says where it trades.
"""
from __future__ import annotations

import datetime as dt
import logging
from zoneinfo import ZoneInfo

from sqlalchemy import exists, select
from sqlalchemy.orm import Session, aliased

from .. import models
from ..config import SHADOW_RETRY_PAUSE_SECONDS
from . import (event_simulator, market_calendars, market_data, research_jobs, security_service, shadow_runs,
               strategy_approvals, strategy_deployments, strategy_registry, validation_policy)
from .research_tasks import BAR_RESTATED, NOT_REPRODUCIBLE, RUN_ERROR

log = logging.getLogger(__name__)

RETRY_PAUSE = dt.timedelta(seconds=SHADOW_RETRY_PAUSE_SECONDS)
# Stop reasons, with those a failed job names (strategy_deployments.DEMOTIONS).
EQUITY_EXHAUSTED = "equity_exhausted"
RISK_BREACH = "risk_breach"
ENGINE_MISMATCH = "engine_mismatch"
MISSED_SESSIONS = "missed_sessions"
MISSES_TO_DEMOTE = 2
# Those that a failed job names itself (its error_code), in the order a stop names one.
NAMED_BY_A_JOB = (RUN_ERROR, NOT_REPRODUCIBLE, BAR_RESTATED)


def next_session(markets: list[str], after: dt.date) -> dt.date | None:
    """The first day after ``after`` that is a session of every one of
    ``markets``, or None if a day some calendar cannot answer comes first
    (or none falls within market_calendars.MAX_GAP_DAYS)."""
    calendars = [market_calendars.calendar(market) for market in markets]
    day = after
    for _ in range(market_calendars.MAX_GAP_DAYS):
        day += dt.timedelta(days=1)
        statuses = [c.status(day) for c in calendars]
        if any(s is market_calendars.Status.UNKNOWN for s in statuses):
            return None
        if all(s is market_calendars.Status.SESSION for s in statuses):
            return day
    return None


def _opens(markets: list[str], day: dt.date) -> dt.datetime | None:
    """When the bar of ``day`` is final in every one of ``markets``, or None
    if a calendar does not know the session after it (the fill session)."""
    windows = [market_calendars.calendar(market).run_window(day) for market in markets]
    return None if any(w is None for w in windows) else max(w[0] for w in windows)


def _running(db: Session) -> list[tuple[str, str]]:
    """(id, user id) of every running deployment with a recorded period,
    oldest first."""
    start, stop = models.StrategyDeployment, aliased(models.StrategyDeployment)
    stopped = exists().where(stop.user_id == start.user_id,
                             stop.strategy_version_id == start.strategy_version_id,
                             stop.seq == start.seq + 1)
    return [tuple(row) for row in db.execute(
        select(start.id, start.user_id).where(start.action == strategy_deployments.STARTED, ~stopped,
                                              start.period.is_not(None), start.initial_capital.is_not(None))
        .order_by(start.created_at, start.id)).all()]


def _jobs(db: Session, user_id: str, deployment_id: str) -> list[models.ResearchJob]:
    """The deployment's shadow jobs that are kept, newest first."""
    jobs = db.execute(select(models.ResearchJob).where(
        models.ResearchJob.user_id == user_id, models.ResearchJob.kind == shadow_runs.KIND)
        .order_by(models.ResearchJob.created_at.desc())).scalars().all()
    return [j for j in jobs if (j.params_json or {}).get("deployment_id") == deployment_id]


def _held(jobs: list[models.ResearchJob], as_of: dt.date | None, now: dt.datetime) -> str | None:
    """Why the session ``as_of`` is not queued now, given the deployment's
    jobs: its last job was refused for good (422), or ended otherwise
    without it (refused, cancelled, lost) less than RETRY_PAUSE ago."""
    wanted = None if as_of is None else as_of.isoformat()
    last = next((j for j in jobs if j.status in research_jobs.TERMINAL
                 and (j.params_json or {}).get("as_of") == wanted), None)
    if last is None or last.status == research_jobs.SUCCEEDED:
        return None
    if last.status == research_jobs.FAILED and last.error_status == 422:
        return "refused for good"
    finished = last.finished_at
    if finished is not None and finished.tzinfo is None:
        finished = finished.replace(tzinfo=dt.timezone.utc)
    if finished is not None and now - finished < RETRY_PAUSE:
        return "waiting to queue it again"
    return None


def _utc_iso(when: dt.datetime | None) -> str | None:
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    return when.astimezone(dt.timezone.utc).isoformat()


def _due_by(markets: list[str], day: dt.date) -> tuple[dt.datetime, list[str]] | None:
    """When the session ``day`` was due in ``markets``, and those whose
    calendar cannot answer for it or for the session that fills it; None if
    the markets share no session that day. The deadline is the earliest
    close of the fill session, as the runtime's is (shadow_runs._deadline_of).
    A market that cannot answer has the end of the next weekday, in its time
    zone, in place of that close. Such a market trades on weekdays only, so
    a weekend day it cannot answer is no session."""
    calendars = [market_calendars.calendar(market) for market in markets]
    statuses = {c.status(day) for c in calendars}
    if market_calendars.Status.CLOSED in statuses or (
            market_calendars.Status.UNKNOWN in statuses and day.weekday() >= 5):
        return None
    after = day + dt.timedelta(days=1)
    while after.weekday() >= 5:
        after += dt.timedelta(days=1)
    closes, unanswered = [], []
    for calendar in calendars:
        window = calendar.run_window(day)
        if window is None:
            unanswered.append(calendar.market)
            closes.append(dt.datetime.combine(after + dt.timedelta(days=1), dt.time(0), ZoneInfo(calendar.timezone)))
        else:
            closes.append(window[1])
    return min(closes), unanswered


def _missed(db: Session, deployment_id: str, now: dt.datetime) -> list[dict]:
    """The deployment's latest misses in a row, in date order, if there are
    MISSES_TO_DEMOTE of them (else none): its last sessions recorded late,
    then each session since with no row by its deadline. Each is {as_of,
    deadline_at, recorded_at (None: no row), unanswered (the markets whose
    calendar could not answer for it)}. Columns are read, not rows, so a
    second call sees what another transaction has committed since."""
    s = models.ShadowSession
    rows = db.execute(select(s.as_of, s.late, s.deadline_at, s.created_at, s.markets)
                      .where(s.deployment_id == deployment_id)
                      .order_by(s.seq.desc()).limit(MISSES_TO_DEMOTE)).all()
    if not rows:
        return []
    missed = []
    for row in rows:
        if not row.late:
            break
        missed.insert(0, {"as_of": row.as_of.isoformat(), "deadline_at": _utc_iso(row.deadline_at),
                          "recorded_at": _utc_iso(row.created_at), "unanswered": []})
    missed += unrecorded(list(rows[0].markets), rows[0].as_of, now, MISSES_TO_DEMOTE - len(missed))
    return missed if len(missed) >= MISSES_TO_DEMOTE else []


def unrecorded(markets: list[str], last: dt.date, now: dt.datetime, most: int) -> list[dict]:
    """The sessions of ``markets`` after ``last``, the last one recorded,
    whose deadlines have passed, the first ``most`` of them (``_missed``)."""
    missed, day = [], last
    while len(missed) < most and day < now.date():
        day += dt.timedelta(days=1)
        due_by = _due_by(markets, day)
        if due_by is None:
            continue
        deadline, unanswered = due_by
        if now <= deadline:
            break
        missed.append({"as_of": day.isoformat(), "deadline_at": _utc_iso(deadline), "recorded_at": None,
                       "unanswered": unanswered})
    return missed


def _breach(db: Session, deployment: models.StrategyDeployment) -> tuple[str, dict] | None:
    """Whether the deployment's sessions used up its equity or passed a limit
    its version declares, measured as validation measured the backtest
    (validation_policy.risk_gate): (stop reason, demotion), or None.

    The drawdown is each session's fall from the highest equity so far, the
    initial capital included. The position share is the one the session
    recorded (shadow_runs, ``risk``), which a session from before migration
    0030 has none of. Each limit names the first session that passed it."""
    s = models.ShadowSession
    rows = db.execute(select(s.as_of, s.end_state["equity"].as_float().label("equity"), s.risk, s.labels)
                      .where(s.deployment_id == deployment.id).order_by(s.seq)).all()
    for row in rows:
        if row.equity <= 0 or (row.risk is not None and row.risk["equity_exhausted"]):
            return EQUITY_EXHAUSTED, {"as_of": row.as_of.isoformat(), "equity": row.equity,
                                      "initial_capital": deployment.initial_capital, "labels": row.labels}
    if not rows:
        return None
    try:
        limits = strategy_registry.spec_of(db.get(models.StrategyVersion, deployment.strategy_version_id)).risk_limits
    except strategy_registry.StrategyRegistryError:
        return None  # its next session is a run error (shadow_runs.inputs), which demotes
    peak, peak_as_of = deployment.initial_capital, None
    breaches = {}
    for row in rows:
        if row.equity > peak:
            peak, peak_as_of = row.equity, row.as_of
        found = {"as_of": row.as_of.isoformat(), "labels": row.labels}
        drawdown = 1.0 - row.equity / peak
        if not validation_policy.within_limit(drawdown, limits.max_drawdown_bps):
            breaches.setdefault("max_drawdown_bps", {
                **found, "limit_bps": limits.max_drawdown_bps, "value_bps": drawdown * 10_000, "equity": row.equity,
                "peak": peak, "peak_as_of": None if peak_as_of is None else peak_as_of.isoformat()})
        share = 0.0 if row.risk is None else row.risk["max_position_share"]
        if not validation_policy.within_limit(share, limits.max_position_bps):
            breaches.setdefault("max_position_bps", {
                **found, "limit_bps": limits.max_position_bps, "value_bps": share * 10_000})
    return (RISK_BREACH, {"breaches": breaches}) if breaches else None


def _engine_mismatch(db: Session, deployment: models.StrategyDeployment) -> tuple[str, dict] | None:
    """Whether the deployment runs on another engine version than the one its
    version was validated on: this process's, or one a session recorded (the
    runtime's, when the two are not upgraded together)."""
    validated = strategy_deployments.validated_engine(
        db, db.get(models.StrategyApproval, deployment.approval_id))
    recorded = db.execute(select(models.ShadowSession.engine_version).distinct().where(
        models.ShadowSession.deployment_id == deployment.id)).scalars().all()
    if {event_simulator.ENGINE_VERSION, *recorded} == {validated}:
        return None
    return ENGINE_MISMATCH, {"validated": validated, "scheduler": event_simulator.ENGINE_VERSION,
                             "sessions": sorted(recorded)}


def _trigger(db: Session, deployment_id: str, user_id: str) -> tuple[str, dict] | None:
    """The trigger of decision 7 that holds for the deployment, and what
    shows it: (stop reason, demotion); None if none does. The misses are
    read again under the version's lock, which the runtime holds while it
    records a session, so one recorded on time meanwhile is not missed. The
    others rest on rows that never change, so they need no lock."""
    jobs = _jobs(db, user_id, deployment_id)
    for code in NAMED_BY_A_JOB:
        failed = next((j for j in jobs if j.status == research_jobs.FAILED and j.error_code == code), None)
        if failed is not None:
            return code, {"job_id": failed.id, "as_of": (failed.params_json or {}).get("as_of"),
                          "error_status": failed.error_status, "error_detail": failed.error_detail,
                          "failed_at": _utc_iso(failed.finished_at)}
    deployment = db.get(models.StrategyDeployment, deployment_id)
    found = _breach(db, deployment) or _engine_mismatch(db, deployment)
    if found is not None:
        return found
    now = market_data.utcnow()
    if not _missed(db, deployment_id, now):
        return None
    strategy_approvals.lock(db, user_id, deployment.strategy_version_id)
    missed = _missed(db, deployment_id, now)
    if not missed:
        return None
    for miss in missed:  # why, while a job that says so is kept (research_jobs.purge_finished)
        last = next((j for j in jobs if (j.params_json or {}).get("as_of") == miss["as_of"]), None)
        miss["job"] = None if last is None else {"job_id": last.id, "status": last.status,
                                                 "error_status": last.error_status, "error_detail": last.error_detail}
    return MISSED_SESSIONS, {"missed": missed, "checked_at": _utc_iso(now)}


def _shown(reason: str, demotion: dict) -> str:
    """What showed a trigger, for the log."""
    if reason in NAMED_BY_A_JOB:
        return demotion["error_detail"]
    if reason == EQUITY_EXHAUSTED:
        return f"equity {demotion['equity']:g} on {demotion['as_of']}"
    if reason == RISK_BREACH:
        return ", ".join(f"{limit} {b['limit_bps']} passed at {b['value_bps']:.1f} on {b['as_of']}"
                         for limit, b in demotion["breaches"].items())
    if reason == ENGINE_MISMATCH:
        return f"validated on {demotion['validated']}, runs on {demotion['scheduler']}"
    return "missed " + ", ".join(m["as_of"] for m in demotion["missed"])


def demote_if_due(db: Session, deployment_id: str, user_id: str) -> models.StrategyDeployment | None:
    """Demote the deployment, and audit it, if a trigger of decision 7 holds
    for it (``_trigger``). The stop row, or None if none does or the
    deployment no longer runs."""
    trigger = _trigger(db, deployment_id, user_id)
    if trigger is None:
        db.rollback()  # releases the version's lock, if it was taken
        return None
    reason, demotion = trigger
    row = strategy_deployments.demote(db, deployment_id, reason, demotion)
    if row is None:
        db.rollback()
        return None
    # Commits the stop first (security_service.write_audit_log).
    security_service.write_audit_log(
        db, user_id, strategy_deployments.AUDIT_DEMOTED, "strategy_version", row.strategy_version_id,
        {"deployment_id": deployment_id, "stop_id": row.id, "seq": row.seq, "stop_reason": row.stop_reason,
         "demotion": demotion})
    log.warning("shadow scheduler: deployment %s demoted (%s): %s", deployment_id, reason,
                _shown(reason, demotion))
    return row


def due(db: Session, deployment_id: str, user_id: str) -> tuple[bool, dt.date | None]:
    """Whether the deployment's next session should be queued now, and its
    date (None: the first session, on a date the runtime picks)."""
    jobs = _jobs(db, user_id, deployment_id)
    if any(j.status in research_jobs.ACTIVE for j in jobs):
        return False, None
    last = shadow_runs._latest(db, deployment_id)
    if last is None:
        target = None
    else:
        target = next_session(list(last.markets), last.as_of)
        opens = None if target is None else _opens(list(last.markets), target)
        if opens is None:
            log.warning("shadow scheduler: deployment %s stops after %s: a calendar of %s cannot answer for "
                        "the session after it", deployment_id, last.as_of.isoformat(), ", ".join(last.markets))
            return False, None
        if opens > market_data.utcnow():
            return False, target
    held = _held(jobs, target, research_jobs.utcnow())
    if held is not None:
        log.info("shadow scheduler: deployment %s session %s not queued: %s", deployment_id,
                 "first" if target is None else target.isoformat(), held)
        return False, target
    return True, target


def schedule_once(db: Session) -> int:
    """One tick: demote every running deployment a trigger holds for
    (``demote_if_due``), queue every other one's due session, and return how
    many were queued."""
    queued = 0
    deployments = _running(db)
    db.rollback()
    for deployment_id, user_id in deployments:
        try:
            if demote_if_due(db, deployment_id, user_id) is not None:
                continue
            ok, as_of = due(db, deployment_id, user_id)
            db.rollback()
            if not ok:
                continue
            # Outside the owner's active-job limit (research_jobs._outside_limit).
            shadow_runs.queue(db, deployment_id, as_of)
            queued += 1
        except shadow_runs.ShadowRunError as exc:
            db.rollback()
            log.info("shadow scheduler: deployment %s not queued: %s", deployment_id, exc)
        except Exception:
            # One deployment's failure must not hold back the others.
            db.rollback()
            log.exception("shadow scheduler: deployment %s could not be scheduled", deployment_id)
    return queued
