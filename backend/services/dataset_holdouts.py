# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — sealed holdouts of dataset families.

A family's holdout start (``dataset_holdouts``, migration 0005) splits its
data in two. Research tasks see only the bars and corporate actions dated
before it; the data from it on is held back for a final evaluation, so that a
strategy chosen after many research runs can be judged on data none of those
runs saw. The research worker reads the starts when it runs a job, hands them
to the job process, and market_data applies them to every dataset the task
reads; the worker then checks that the result names the starts it was given
(dataset_registry.record_market_data). A family with no row has no holdout.

An operator sets a start with ``python -m backend.manage set-holdout``, and it
can only move later (the migration's trigger enforces this for every writer).
Moving it later releases the old holdout to research, which is how a holdout
is rolled forward once it has been used.

Shadow deployments read past the starts (shadow_runs.py), and their owners see
the results, so the sessions they have run are no longer unseen. Their rows
(``shadow_sessions``) are the record of those sessions (``seen_in_shadow``),
and ``set-holdout`` warns when a new holdout contains some.

The data from the start on is still inside the dataset blobs, and research
tasks are kept from it by this code path, not by storage permissions. Only
the holdout evaluation reads it (holdout_evaluation.py). That is a job only
the research evaluator runs, as its own database role, once per strategy
version and holdout start.
"""
from __future__ import annotations

import datetime as dt
from typing import NamedTuple

from sqlalchemy import func, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from .. import models
from .dataset_providers import FAMILIES

AUDIT_ACTION = "DATASET_HOLDOUT_SET"


class HoldoutError(ValueError):
    """A holdout start the registry refuses; the message is safe to show."""


def current(db: Session) -> dict[str, dt.date]:
    """Each family's holdout start: its latest row."""
    return dict(db.execute(select(models.DatasetHoldout.family, func.max(models.DatasetHoldout.holdout_start))
                           .group_by(models.DatasetHoldout.family)).all())


class Seen(NamedTuple):
    """How many sessions, and the first and last of them."""
    sessions: int
    first: dt.date
    last: dt.date


def seen_in_shadow(db: Session, family: str, since: dt.date | None = None) -> Seen | None:
    """The sessions of ``family`` that shadow deployments have run, from
    ``since`` on if it is given; None if there are none.

    Every user's deployments count, stopped ones too. A session that several
    of them ran counts once."""
    session, version = models.ShadowSession, models.StrategyVersion
    query = (select(func.count(session.as_of.distinct()), func.min(session.as_of), func.max(session.as_of))
             .join(version, version.version_id == session.strategy_version_id)
             .where(version.family == family))
    if since is not None:
        query = query.where(session.as_of >= since)
    seen = Seen(*db.execute(query).one())
    return seen if seen.sessions else None


def set_start(db: Session, family: str, start: dt.date, *, set_by: str, reason: str) -> models.DatasetHoldout:
    """Record that ``family``'s holdout starts on ``start``, and audit it.

    Refused unless ``family`` is one a provider produces and ``start`` is
    later than the family's current start. The trigger re-checks under a lock,
    so a concurrent writer cannot slip an earlier start in."""
    from . import security_service

    if family not in FAMILIES:
        raise HoldoutError(f"unknown dataset family {family!r}; families: {', '.join(sorted(FAMILIES))}")
    if not isinstance(start, dt.date) or isinstance(start, dt.datetime):
        raise HoldoutError("the holdout start must be a date")
    set_by, reason = (set_by or "").strip(), (reason or "").strip()
    if not set_by or not reason:
        raise HoldoutError("say who sets the holdout and why")
    latest = current(db).get(family)
    if latest is not None and start <= latest:
        db.rollback()
        raise HoldoutError(f"the holdout of {family} starts on {latest.isoformat()}; it can only move later")
    row = models.DatasetHoldout(family=family, holdout_start=start, set_by=set_by[:320], reason=reason,
                                created_at=dt.datetime.now(dt.timezone.utc))
    db.add(row)
    try:
        db.flush()
    except DBAPIError as exc:
        db.rollback()
        if getattr(exc.orig, "sqlstate", None) == "23001":  # restrict_violation: the trigger refused it
            raise HoldoutError(f"the holdout of {family} can only move later") from exc
        raise
    db.commit()
    security_service.write_audit_log(db, None, AUDIT_ACTION, "dataset_family", family, {
        "holdout_start": start.isoformat(), "previous_start": latest.isoformat() if latest else None,
        "set_by": row.set_by, "reason": reason})
    return row
