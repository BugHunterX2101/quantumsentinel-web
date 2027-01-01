# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — a person deploys an approved strategy version in shadow
(gate G3), and later as a canary (G4, started in canary_start.py).

Shadow runs an approved version's frozen spec on each new session and
records the orders it would have placed, without placing any (R7-3). This
module records only the person's decision to start or stop it, from a
browser session (the endpoints refuse bearer tokens and API keys). Nothing
here runs a strategy.

A deployment starts under the approval in force for the version
(strategy_approvals.py), and only under it:

* starting it again under the same approval returns the running deployment;
* withdrawing the approval stops the version's deployment in the same
  transaction (``stop_under``), so nothing runs on a withdrawn approval;
* stopping it twice returns the first stop.

The runtime stops a deployment too, on a trigger of design review decision 7
(``demote``, from shadow_scheduler): the stop names the trigger and keeps
what showed it, and only a new start, a person's action, runs the version
again.

The rows of ``strategy_deployments`` (migration 0025) are append-only and
alternate per user and version: started, stopped, started... The last row is
the version's stop flag: a deployment runs while it is the last row. Changes
for one user and version take the approvals' advisory lock
(strategy_approvals.lock), so a start, a stop, an approval and a withdrawal
of the same version never interleave; the unique row number settles any
race the lock does not see. The runtime (R7-3) checks ``is_running`` under
the same lock in the transaction of each write.

Each start records the period and initial capital the version was
validated with, which its sessions run with: the first starts flat with that
capital (design review section 3.2). The evaluation the verdict judged keeps
only their hash, so the request states them and the start checks them
against it (``validated_with``).

A version runs only on the engine version its validation manifest names
(event_simulator.ENGINE_VERSION): a start on another is refused, and a
deployment running when the engine changes is demoted (``engine_mismatch``).

Each start records whether a canary (phase B) could run the version as
validated, and if not, why (design review decision 4). A canary places every
order at one scale (strategy_mandates.py), so what the spec allows in one
asset, or its leverage, is no reason. What the database holds decides each:

* ``shorting``, from the spec: the paper account holds no short positions;
* ``validated_before_bar_checks``, when a dataset the validation manifest
  names (the holdout grade read the same ones) was stored without R7-0b's
  bar checks;
* ``instruments_not_determined``, always for now: currency and instrument
  type (index, fund, continuous future) live in the dataset blobs, which the
  API cannot read in production, so the non-USD, mixed-currency and
  instrument reasons cannot be decided here. They fail closed, so a shadow
  start is never canary-eligible. Its sessions say what it trades, canary.py
  reads them, and ``promote`` starts the canary once nothing is left.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass

from sqlalchemy import and_, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased

from .. import models
from . import strategy_approvals, strategy_registry

STARTED = "started"
STOPPED = "stopped"
SHADOW = "shadow"
OWNER_STOPPED = "owner_stopped"
APPROVAL_WITHDRAWN = "approval_withdrawn"
CANARY = "canary"
CANARY_STARTED = "canary_started"           # the canary that takes over from this deployment was
# A canary that can place no more orders is stopped (canary_orders.py).
MANDATE_EXPIRED, KEY_REVOKED = "mandate_expired", "key_revoked"
AUDIT_STARTED = "STRATEGY_DEPLOYMENT_STARTED"
AUDIT_STOPPED = "STRATEGY_DEPLOYMENT_STOPPED"
AUDIT_DEMOTED = "STRATEGY_DEPLOYMENT_DEMOTED"
# Design review decision 7's triggers, each a stop_reason (migration 0029).
DEMOTIONS = frozenset({"run_error", "missed_sessions", "risk_breach", "equity_exhausted", "engine_mismatch",
                       "not_reproducible", "bar_restated"})

BAR_CHECKS_TABLE = "bar_checks"


class DeploymentError(ValueError):
    """A deployment request that cannot be honoured; the message is safe to show."""


class NotFound(DeploymentError):
    """No approval or deployment of the caller's by that id."""


class NotDeployable(DeploymentError):
    """The request conflicts with the version's approval or deployment state."""


class NotValidatedWith(DeploymentError):
    """The period and initial capital are not the ones the approved version
    was validated with."""


@dataclass(frozen=True)
class Change:
    row: models.StrategyDeployment
    created: bool


def latest(db: Session, user_id: str, version_id: str) -> models.StrategyDeployment | None:
    """The version's last row for the user: its stop flag (None: never started)."""
    return db.execute(select(models.StrategyDeployment)
                      .where(models.StrategyDeployment.user_id == user_id,
                             models.StrategyDeployment.strategy_version_id == version_id)
                      .order_by(models.StrategyDeployment.seq.desc()).limit(1)).scalar_one_or_none()


def running(db: Session, user_id: str, version_id: str) -> models.StrategyDeployment | None:
    """The deployment running for the user's version, if any."""
    row = latest(db, user_id, version_id)
    return row if row is not None and row.action == STARTED else None


def is_running(db: Session, deployment: models.StrategyDeployment) -> bool:
    """Whether ``deployment`` still runs, read under the version's lock so that
    a stop cannot land between this check and the caller's write in the
    same transaction."""
    strategy_approvals.lock(db, deployment.user_id, deployment.strategy_version_id)
    row = running(db, deployment.user_id, deployment.strategy_version_id)
    return row is not None and row.id == deployment.id


def _dataset_ids(manifest_canonical: bytes) -> set[str]:
    return set(json.loads(bytes(manifest_canonical))["evaluation"]["dataset_ids"])


def canary_reasons(db: Session, approval: models.StrategyApproval) -> list[str]:
    """Why a canary could not run the approved version as validated
    (sorted; empty: it could)."""
    spec = strategy_registry.spec_of(db.get(models.StrategyVersion, approval.strategy_version_id))
    reasons = {"instruments_not_determined"}
    if spec.allow_short:
        reasons.add("shorting")
    # The holdout grade is of the validation's own trial evaluation and
    # checks that it read exactly that evaluation's datasets, so the verdict
    # manifest names every dataset either step used.
    verdict_manifest = db.get(models.ValidationManifest, approval.validation_manifest_id)
    dataset_ids = _dataset_ids(verdict_manifest.canonical)
    tables = dict(db.execute(select(models.DatasetVersion.dataset_id, models.DatasetVersion.tables_json)
                             .where(models.DatasetVersion.dataset_id.in_(sorted(dataset_ids)))).all())
    if any(BAR_CHECKS_TABLE not in (tables.get(d) or {}) for d in dataset_ids):
        reasons.add("validated_before_bar_checks")
    return sorted(reasons)


def _insert(db: Session, row: models.StrategyDeployment) -> bool:
    """Add the row in a savepoint; False if another took its number first."""
    savepoint = db.begin_nested()
    try:
        db.add(row)
        db.flush()
        savepoint.commit()
    except IntegrityError:
        savepoint.rollback()
        if db.execute(select(func.count()).select_from(models.StrategyDeployment).where(
                models.StrategyDeployment.user_id == row.user_id,
                models.StrategyDeployment.strategy_version_id == row.strategy_version_id,
                models.StrategyDeployment.seq == row.seq)).scalar_one() == 0:
            raise
        return False
    return True


def validated_with(db: Session, approval: models.StrategyApproval, period: str, initial_capital: float) -> bool:
    """Whether the approved version's validation ran on ``period`` and
    ``initial_capital``: the evaluation its verdict judged keeps their hash
    (trial_matrix.ran_with). The approval's foreign keys guarantee the
    verdict and the evaluation exist."""
    from . import trial_matrix

    validation = db.get(models.StrategyValidation, approval.validation_job_id)
    evaluation = db.get(models.ResearchTrialEvaluation, validation.evaluation_job_id)
    return trial_matrix.ran_with(evaluation, period, initial_capital)


def validated_engine(db: Session, approval: models.StrategyApproval) -> str:
    """The engine version the approved version was validated on."""
    verdict_manifest = db.get(models.ValidationManifest, approval.validation_manifest_id)
    return json.loads(bytes(verdict_manifest.canonical))["engine_version"]


def start(db: Session, user_id: str, approval_id: str, period: str, initial_capital: float) -> Change:
    """Start, for ``user_id``, the approved version in shadow under the
    approval in force, with the period and initial capital it was validated
    with, in the caller's transaction. Raises NotFound, NotValidatedWith or
    NotDeployable."""
    from . import event_simulator

    approval = strategy_approvals.get_for_user(db, user_id, approval_id)
    if approval is None or approval.action != strategy_approvals.APPROVED:
        raise NotFound("Approval not found")
    version_id = approval.strategy_version_id
    if not validated_with(db, approval, period, initial_capital):
        raise NotValidatedWith(f"{version_id} was not validated with the period {period} and the initial capital "
                               f"{initial_capital:g}; start it with the ones its validation ran with")
    strategy_approvals.lock(db, user_id, version_id)
    in_force = strategy_approvals.current(db, user_id, version_id)
    if in_force is None or in_force.id != approval.id:
        raise NotDeployable(f"This approval of {version_id} is no longer in force")
    last = latest(db, user_id, version_id)
    if last is not None and last.action == STARTED:
        if last.mode != SHADOW:
            raise NotDeployable(f"{version_id} is running as a canary; stop it first")
        if last.approval_id == approval.id:
            return Change(last, created=False)
        raise NotDeployable(f"{version_id} is running under another approval; stop it first")
    engine = validated_engine(db, approval)
    if engine != event_simulator.ENGINE_VERSION:
        raise NotDeployable(f"{version_id} was validated on the engine {engine}, and this release runs "
                            f"{event_simulator.ENGINE_VERSION}; it needs a new validation, grade and approval")
    reasons = canary_reasons(db, approval)
    row = models.StrategyDeployment(user_id=user_id, strategy_version_id=version_id,
                                    seq=last.seq + 1 if last else 1, follows=last.seq if last else None,
                                    action=STARTED, mode=SHADOW, approval_id=approval.id,
                                    approval_action=strategy_approvals.APPROVED,
                                    canary_eligible=not reasons, canary_reasons=reasons,
                                    period=period, initial_capital=float(initial_capital),
                                    created_at=dt.datetime.now(dt.timezone.utc))
    if _insert(db, row):
        return Change(row, created=True)
    won = latest(db, user_id, version_id)
    if won is not None and won.action == STARTED and won.approval_id == approval.id:
        return Change(won, created=False)
    raise NotDeployable(f"The deployment of {version_id} changed while this one was made; reload and try again")


def promote(db: Session, deployment: models.StrategyDeployment, canary_id: str) -> tuple[
        models.StrategyDeployment, models.StrategyDeployment]:
    """Stop ``deployment``, a running start, and start its version as a canary
    with the id ``canary_id``, in the caller's transaction and under the
    version's lock, held by the caller, who has checked that nothing stands
    in the way (canary.readiness, canary_start). Returns the new start and
    the stop before it. Raises NotDeployable."""
    from . import event_simulator

    engine = validated_engine(db, db.get(models.StrategyApproval, deployment.approval_id))
    if engine != event_simulator.ENGINE_VERSION:
        raise NotDeployable(f"this version was validated on the engine {engine}, and this release runs "
                            f"{event_simulator.ENGINE_VERSION}")
    stopped = _stop(db, deployment, CANARY_STARTED)
    row = models.StrategyDeployment(
        id=canary_id, user_id=deployment.user_id, strategy_version_id=deployment.strategy_version_id,
        seq=stopped.row.seq + 1, follows=stopped.row.seq, action=STARTED, mode=CANARY,
        approval_id=deployment.approval_id, approval_action=deployment.approval_action, canary_eligible=True,
        canary_reasons=[], period=deployment.period, initial_capital=deployment.initial_capital,
        created_at=dt.datetime.now(dt.timezone.utc))
    if not stopped.created or not _insert(db, row):
        raise NotDeployable("the deployment changed while its canary was started; reload and try again")
    return row, stopped.row


def end_canary(db: Session, deployment_id: str, reason: str) -> models.StrategyDeployment | None:
    """Stop a canary that can place no more orders, in the caller's
    transaction; None if it no longer runs."""
    deployment = db.get(models.StrategyDeployment, deployment_id)
    if not is_running(db, deployment):
        return None
    return _stop(db, deployment, reason).row


def get_for_user(db: Session, user_id: str, deployment_id: str) -> models.StrategyDeployment | None:
    row = db.get(models.StrategyDeployment, deployment_id) if isinstance(deployment_id, str) else None
    return row if row is not None and row.user_id == user_id else None


def _stop_of(db: Session, deployment: models.StrategyDeployment) -> models.StrategyDeployment | None:
    return db.execute(select(models.StrategyDeployment).where(
        models.StrategyDeployment.user_id == deployment.user_id,
        models.StrategyDeployment.strategy_version_id == deployment.strategy_version_id,
        models.StrategyDeployment.seq == deployment.seq + 1)).scalar_one_or_none()


def _stop(db: Session, deployment: models.StrategyDeployment, reason: str, demotion: dict | None = None) -> Change:
    """Stop ``deployment`` under its version's lock, held by the caller."""
    found = _stop_of(db, deployment)
    if found is not None:
        return Change(found, created=False)
    row = models.StrategyDeployment(user_id=deployment.user_id, strategy_version_id=deployment.strategy_version_id,
                                    seq=deployment.seq + 1, follows=deployment.seq, action=STOPPED,
                                    stop_reason=reason, demotion=demotion,
                                    created_at=dt.datetime.now(dt.timezone.utc))
    if _insert(db, row):
        return Change(row, created=True)
    return Change(_stop_of(db, deployment), created=False)


def stop(db: Session, user_id: str, deployment_id: str) -> Change:
    """Stop one of ``user_id``'s deployments, in the caller's transaction.
    The row after a start can only be its stop, so stopping it again
    returns that row. Raises NotFound."""
    deployment = get_for_user(db, user_id, deployment_id)
    if deployment is None or deployment.action != STARTED:
        raise NotFound("Deployment not found")
    strategy_approvals.lock(db, user_id, deployment.strategy_version_id)
    return _stop(db, deployment, OWNER_STOPPED)


def stop_under(db: Session, approval: models.StrategyApproval) -> models.StrategyDeployment | None:
    """Stop the version's running deployment as ``approval``, the one in
    force, is withdrawn under the version's lock; the new stop row, or None
    if nothing ran. With no approval in force nothing of the version may
    run, so this stops even a deployment left running under an older
    approval (which only a write past this service could leave)."""
    row = running(db, approval.user_id, approval.strategy_version_id)
    if row is None:
        return None
    change = _stop(db, row, APPROVAL_WITHDRAWN)
    return change.row if change.created else None


def demote(db: Session, deployment_id: str, reason: str, demotion: dict) -> models.StrategyDeployment | None:
    """Stop the deployment ``deployment_id`` on decision 7's trigger
    ``reason`` (one of DEMOTIONS), with what showed it (``demotion``, a
    JSON object), in the caller's transaction and under its version's lock:
    the new stop row, or None if it no longer runs (its owner stopped it, or
    its approval was withdrawn, first). Only a new start, a person's action,
    runs the version again."""
    if reason not in DEMOTIONS or not isinstance(demotion, dict):
        raise ValueError(f"not a demotion: {reason!r}")
    deployment = db.get(models.StrategyDeployment, deployment_id)
    if deployment is None or deployment.action != STARTED or not is_running(db, deployment):
        return None
    change = _stop(db, deployment, reason, demotion)
    return change.row if change.created else None


def _query(user_id: str):
    after = aliased(models.StrategyDeployment)
    before = aliased(models.StrategyDeployment)
    d = models.StrategyDeployment
    return (select(d, after.id, before.id)
            .outerjoin(after, and_(after.user_id == d.user_id, after.strategy_version_id == d.strategy_version_id,
                                   after.seq == d.seq + 1))
            .outerjoin(before, and_(before.user_id == d.user_id,
                                    before.strategy_version_id == d.strategy_version_id, before.seq == d.follows))
            .where(d.user_id == user_id))


def _view(row: models.StrategyDeployment, next_id: str | None, previous_id: str | None) -> dict:
    started = row.action == STARTED
    return {
        "id": row.id,
        "strategy_version_id": row.strategy_version_id,
        "seq": row.seq,
        "action": row.action,
        "mode": row.mode,
        # A start runs until the row after it, its stop.
        "running": started and next_id is None,
        "stopped_by": next_id if started else None,
        "stops": previous_id if not started else None,
        "approval_id": row.approval_id,
        "canary_eligible": row.canary_eligible,
        "canary_reasons": row.canary_reasons,
        "period": row.period,
        "initial_capital": row.initial_capital,
        "stop_reason": row.stop_reason,
        # What showed the trigger a demotion stopped it on (None otherwise).
        "demotion": row.demotion,
        "created_at": row.created_at.astimezone(dt.timezone.utc).isoformat(),
    }


def view(db: Session, row: models.StrategyDeployment) -> dict:
    found = db.execute(_query(row.user_id).where(models.StrategyDeployment.id == row.id)).one()
    return _view(*found)


def list_for_user(db: Session, user_id: str, limit: int = 50) -> list[dict]:
    """The user's starts and stops, newest first."""
    rows = db.execute(_query(user_id).order_by(models.StrategyDeployment.created_at.desc(),
                                               models.StrategyDeployment.seq.desc()).limit(limit)).all()
    return [_view(*found) for found in rows]
