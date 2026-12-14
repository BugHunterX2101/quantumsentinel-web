# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — a person approves a validated strategy version (gate G2).

A strategy version reaches G2 when its validation verdict passed
(strategy_validation.py) and a grade on its dataset family's sealed holdout
passed (holdout_evaluation.py). Approving it is a person's decision, taken
from a browser session only (the endpoint refuses bearer tokens and API
keys), and is the only way a version becomes eligible to run in shadow
(R7-2 onwards). Nothing here runs a strategy.

An approval names one holdout attempt of the caller's, and through it the
verdict that attempt graded. It is refused unless:

* the attempt was graded, and the grade passed;
* the verdict passed (a grade exists only for a passing verdict, and the
  database checks both again);
* the attempt is the latest of its version on its dataset family, so the pass
  of an older window cannot be chosen over a later failure;
* the caller still holds the version;
* both signed manifests verify and name these rows: the verdict's
  (validation_manifest.matches) and the grade's, which names the verdict's
  manifest (holdout_evaluation.matches).

The rows of ``strategy_approvals`` (migration 0024) are append-only and
alternate per user and version: approved, withdrawn, approved... A version
is approved while its last row approves. Approving it again on the same
attempt returns that row; approving it on other evidence while it is
approved is refused (withdraw first). Withdrawing an approval twice returns
the first withdrawal, and withdrawing it stops the shadow deployment running
under it (strategy_deployments.py). Changes for one user and version are
serialised by a
transaction-scoped advisory lock, and the unique row number settles any race
the lock does not see.

The bar rules the validation's datasets were checked under (R7-0b) live in
the dataset blobs, which the API cannot read in production. The approval
binds the two signed manifests instead, which name the datasets by id; the
runtime tier compares data paths when it runs (R7-3).
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass

from sqlalchemy import and_, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased

from .. import models
from . import holdout_evaluation, strategy_registry, validation_manifest

APPROVED = "approved"
WITHDRAWN = "withdrawn"
AUDIT_APPROVED = "STRATEGY_APPROVED"
AUDIT_WITHDRAWN = "STRATEGY_APPROVAL_WITHDRAWN"


class ApprovalError(ValueError):
    """An approval request that cannot be honoured; the message is safe to show."""


class NotFound(ApprovalError):
    """No holdout attempt or approval of the caller's by that id."""


class NotApprovable(ApprovalError):
    """The request conflicts with the evidence or with the version's state."""


@dataclass(frozen=True)
class Change:
    row: models.StrategyApproval
    created: bool
    # A withdrawal's stop of the deployment that ran under the approval
    # (strategy_deployments.stop_under), if it made one.
    stopped: models.StrategyDeployment | None = None


def lock(db: Session, user_id: str, version_id: str) -> None:
    """Serialise, until the transaction ends, every change to the user's
    version: approvals, withdrawals, and its deployments' starts and stops."""
    db.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
               {"key": f"qs_strategy_approvals:{user_id}:{version_id}"})


def latest(db: Session, user_id: str, version_id: str) -> models.StrategyApproval | None:
    """The version's last row for the user: its state now (None: never approved)."""
    return db.execute(select(models.StrategyApproval)
                      .where(models.StrategyApproval.user_id == user_id,
                             models.StrategyApproval.strategy_version_id == version_id)
                      .order_by(models.StrategyApproval.seq.desc()).limit(1)).scalar_one_or_none()


def current(db: Session, user_id: str, version_id: str) -> models.StrategyApproval | None:
    """The approval in force for the user's version, if any."""
    row = latest(db, user_id, version_id)
    return row if row is not None and row.action == APPROVED else None


def latest_attempt(db: Session, user_id: str, version_id: str, dataset_family: str) -> models.HoldoutAttempt | None:
    return db.execute(select(models.HoldoutAttempt)
                      .where(models.HoldoutAttempt.user_id == user_id,
                             models.HoldoutAttempt.strategy_version_id == version_id,
                             models.HoldoutAttempt.dataset_family == dataset_family)
                      .order_by(models.HoldoutAttempt.created_at.desc(), models.HoldoutAttempt.job_id.desc())
                      .limit(1)).scalar_one_or_none()


def _evidence(db: Session, user_id: str, attempt: models.HoldoutAttempt) -> dict:
    """The columns an approval on ``attempt`` names, after every check."""
    # holdout_attempts names a version, not a held one; the approval's own
    # foreign key refuses an unheld version too, but with a clear reason here.
    if strategy_registry.get_for_user(db, user_id, attempt.strategy_version_id) is None:
        raise NotApprovable(f"The strategy version {attempt.strategy_version_id} is not held")
    grade = db.get(models.HoldoutEvaluation, attempt.job_id)
    if grade is None:
        raise NotApprovable("The holdout attempt has not been graded; only a passing grade is approved")
    if not grade.passed:
        raise NotApprovable("The strategy did not pass its holdout grade; only a passing grade is approved")
    validation = db.get(models.StrategyValidation, attempt.validation_job_id)
    if validation is None or validation.user_id != user_id or not validation.passed:
        raise NotApprovable("The validation this holdout attempt graded did not pass")
    newest = latest_attempt(db, user_id, attempt.strategy_version_id, attempt.dataset_family)
    if newest is None or newest.job_id != attempt.job_id:
        raise NotApprovable(f"A later holdout attempt of {attempt.strategy_version_id} on {attempt.dataset_family} "
                            f"exists; only the latest attempt can be approved")
    verdict_manifest = validation_manifest.get(db, validation.job_id)
    if verdict_manifest is None:
        raise NotApprovable("The validation has no signed manifest")
    if (not validation_manifest.signature_valid(db, verdict_manifest)
            or not validation_manifest.matches(verdict_manifest, validation,
                                               json.loads(bytes(verdict_manifest.canonical)))):
        raise NotApprovable("The validation's manifest does not verify")
    if (not holdout_evaluation.signature_valid(db, grade)
            or not holdout_evaluation.matches(grade, attempt, verdict_manifest.manifest_id,
                                              json.loads(bytes(grade.canonical)))):
        raise NotApprovable("The holdout grade's manifest does not verify")
    return {"validation_job_id": validation.job_id, "validation_manifest_id": verdict_manifest.manifest_id,
            "validation_passed": True, "holdout_job_id": attempt.job_id,
            "holdout_manifest_id": grade.manifest_id, "holdout_passed": True}


def _insert(db: Session, row: models.StrategyApproval) -> bool:
    """Add the row in a savepoint; False if another took its number first."""
    savepoint = db.begin_nested()
    try:
        db.add(row)
        db.flush()
        savepoint.commit()
    except IntegrityError:
        savepoint.rollback()
        if db.execute(select(func.count()).select_from(models.StrategyApproval).where(
                models.StrategyApproval.user_id == row.user_id,
                models.StrategyApproval.strategy_version_id == row.strategy_version_id,
                models.StrategyApproval.seq == row.seq)).scalar_one() == 0:
            raise
        return False
    return True


def approve(db: Session, user_id: str, holdout_job_id: str) -> Change:
    """Approve, for ``user_id``, the version their holdout attempt graded,
    in the caller's transaction. Raises NotFound or NotApprovable."""
    attempt = db.get(models.HoldoutAttempt, holdout_job_id) if isinstance(holdout_job_id, str) else None
    if attempt is None or attempt.user_id != user_id:
        raise NotFound("Holdout evaluation not found")
    version_id = attempt.strategy_version_id
    lock(db, user_id, version_id)
    evidence = _evidence(db, user_id, attempt)
    last = latest(db, user_id, version_id)
    if last is not None and last.action == APPROVED:
        if last.holdout_job_id == attempt.job_id:
            return Change(last, created=False)
        raise NotApprovable(f"{version_id} is already approved on another holdout grade; withdraw that "
                            f"approval first")
    row = models.StrategyApproval(user_id=user_id, strategy_version_id=version_id,
                                  seq=last.seq + 1 if last else 1, follows=last.seq if last else None,
                                  action=APPROVED, created_at=dt.datetime.now(dt.timezone.utc), **evidence)
    if _insert(db, row):
        return Change(row, created=True)
    won = latest(db, user_id, version_id)
    if won is not None and won.action == APPROVED and won.holdout_job_id == attempt.job_id:
        return Change(won, created=False)
    raise NotApprovable(f"The approval of {version_id} changed while this one was made; reload and try again")


def get_for_user(db: Session, user_id: str, approval_id: str) -> models.StrategyApproval | None:
    row = db.get(models.StrategyApproval, approval_id) if isinstance(approval_id, str) else None
    return row if row is not None and row.user_id == user_id else None


def _withdrawal_of(db: Session, approval: models.StrategyApproval) -> models.StrategyApproval | None:
    return db.execute(select(models.StrategyApproval).where(
        models.StrategyApproval.user_id == approval.user_id,
        models.StrategyApproval.strategy_version_id == approval.strategy_version_id,
        models.StrategyApproval.seq == approval.seq + 1)).scalar_one_or_none()


def withdraw(db: Session, user_id: str, approval_id: str) -> Change:
    """Withdraw one of ``user_id``'s approvals, in the caller's transaction,
    and stop the version's running deployment, if any. The row after an
    approval can only be its withdrawal, so withdrawing it again returns
    that row. Raises NotFound."""
    from . import strategy_deployments  # it imports this module

    approval = get_for_user(db, user_id, approval_id)
    if approval is None or approval.action != APPROVED:
        raise NotFound("Approval not found")
    lock(db, user_id, approval.strategy_version_id)
    found = _withdrawal_of(db, approval)
    if found is not None:
        return Change(found, created=False)
    row = models.StrategyApproval(user_id=user_id, strategy_version_id=approval.strategy_version_id,
                                  seq=approval.seq + 1, follows=approval.seq, action=WITHDRAWN,
                                  created_at=dt.datetime.now(dt.timezone.utc))
    if _insert(db, row):
        return Change(row, created=True, stopped=strategy_deployments.stop_under(db, approval))
    return Change(_withdrawal_of(db, approval), created=False)


def _query(user_id: str):
    after = aliased(models.StrategyApproval)
    before = aliased(models.StrategyApproval)
    a = models.StrategyApproval
    return (select(a, after.id, before.id)
            .outerjoin(after, and_(after.user_id == a.user_id, after.strategy_version_id == a.strategy_version_id,
                                   after.seq == a.seq + 1))
            .outerjoin(before, and_(before.user_id == a.user_id,
                                    before.strategy_version_id == a.strategy_version_id, before.seq == a.follows))
            .where(a.user_id == user_id))


def _view(row: models.StrategyApproval, next_id: str | None, previous_id: str | None) -> dict:
    approved = row.action == APPROVED
    return {
        "id": row.id,
        "strategy_version_id": row.strategy_version_id,
        "seq": row.seq,
        "action": row.action,
        # An approval is in force until the row after it, its withdrawal.
        "in_force": approved and next_id is None,
        "withdrawn_by": next_id if approved else None,
        "withdraws": previous_id if not approved else None,
        "validation": row.validation_job_id,
        "validation_manifest_id": row.validation_manifest_id,
        "holdout_evaluation": row.holdout_job_id,
        "holdout_manifest_id": row.holdout_manifest_id,
        "created_at": row.created_at.astimezone(dt.timezone.utc).isoformat(),
    }


def view(db: Session, row: models.StrategyApproval) -> dict:
    found = db.execute(_query(row.user_id).where(models.StrategyApproval.id == row.id)).one()
    return _view(*found)


def list_for_user(db: Session, user_id: str, limit: int = 50) -> list[dict]:
    """The user's approvals and withdrawals, newest first."""
    rows = db.execute(_query(user_id).order_by(models.StrategyApproval.created_at.desc(),
                                               models.StrategyApproval.seq.desc()).limit(limit)).all()
    return [_view(*found) for found in rows]
