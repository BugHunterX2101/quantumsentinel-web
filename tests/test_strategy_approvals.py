# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Approving a validated strategy version (R7-1, gate G2):
services/strategy_approvals.py, /api/research/strategy-approvals and
migration 0024's table.

The candidates are graded end to end on test_trial_evaluations' synthetic
market, as in test_holdout_evaluation. The real policies cannot pass on that
market, so the verdict is forced to pass (``force_pass``) and so is the
grade's outcome (``force_grade``); every row, manifest and signature is still
the real one.
"""
import datetime as dt
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from backend import main, models
from backend.services import (auth_service, dataset_holdouts, holdout_evaluation, security_service,
                              strategy_approvals, validation_manifest, validation_policy)
from test_holdout_evaluation import candidate, grade_it
from test_strategy_validation import validate
from test_trial_evaluations import Session, db, make_user, market, register, strategy  # noqa: F401
from test_trial_matrix import evaluated

URL = "/api/research/strategy-approvals"


def force_grade(monkeypatch, passed=True):
    real = holdout_evaluation.grade

    def forced(*args, **kwargs):
        return {**real(*args, **kwargs), "passed": passed, "reason": None if passed else "forced to fail"}
    monkeypatch.setattr(holdout_evaluation, "grade", forced)


def graded(db, monkeypatch, user=None, passed=True):
    """A version validated and graded on its holdout: (user, version id,
    evaluation view, validation job, holdout job)."""
    force_grade(monkeypatch, passed)
    user, version_id, view, validation = candidate(db, monkeypatch, user=user)
    done = grade_it(db, validation)
    assert done["status"] == "succeeded" and done["result"]["passed"] is passed, done
    return user, version_id, view, validation, done["job_id"]


@pytest.fixture
def client(db):
    def get_db():
        yield db
    main.app.dependency_overrides[main.get_db] = get_db
    try:
        yield TestClient(main.app)
    finally:
        main.app.dependency_overrides.pop(main.get_db, None)


def session(client, user, csrf_for=None):
    client.cookies.clear()
    client.cookies.set("qs_access", auth_service.create_access_token(user.id, "free"))
    if csrf_for is False:
        return {}
    return {"X-CSRF-Token": auth_service.generate_csrf_token(session_id=(csrf_for or user).id)}


def bearer(user):
    return {"Authorization": f"Bearer {auth_service.create_access_token(user.id, 'free')}"}


def approve(client, user, holdout_job):
    return client.post(URL, json={"holdout_evaluation": holdout_job}, headers=session(client, user))


def withdraw(client, user, approval_id):
    return client.post(f"{URL}/{approval_id}/withdraw", headers=session(client, user))


def rows(db):
    db.rollback()
    return db.execute(select(models.StrategyApproval).order_by(models.StrategyApproval.seq)).scalars().all()


def audits(db, user):
    db.rollback()
    return db.execute(select(models.AuditLog.action, models.AuditLog.resource_id, models.AuditLog.metadata_json)
                      .where(models.AuditLog.user_id == user.id,
                             models.AuditLog.action.like("STRATEGY_APPROV%"))
                      .order_by(models.AuditLog.created_at)).all()


# --------------------------------------------------------------------------
# Approving and withdrawing
# --------------------------------------------------------------------------

def test_a_person_approves_a_version_on_its_passing_grade_and_withdraws_it(client, db, market, monkeypatch):
    user, version_id, _, validation, holdout = graded(db, monkeypatch)

    first = approve(client, user, holdout)
    assert first.status_code == 201, first.text
    approval = first.json()
    verdict_manifest = validation_manifest.get(db, validation)
    grade = db.get(models.HoldoutEvaluation, holdout)
    assert {k: approval[k] for k in ("strategy_version_id", "seq", "action", "in_force", "withdrawn_by",
                                     "withdraws", "validation", "validation_manifest_id",
                                     "holdout_evaluation", "holdout_manifest_id")} == {
        "strategy_version_id": version_id, "seq": 1, "action": "approved", "in_force": True,
        "withdrawn_by": None, "withdraws": None, "validation": validation,
        "validation_manifest_id": verdict_manifest.manifest_id, "holdout_evaluation": holdout,
        "holdout_manifest_id": grade.manifest_id}
    assert strategy_approvals.current(db, user.id, version_id).id == approval["id"]

    # The same click again is the same approval, audited once.
    again = approve(client, user, holdout)
    assert (again.status_code, again.json()) == (200, approval)
    [(action, resource, details)] = audits(db, user)
    assert (action, resource) == ("STRATEGY_APPROVED", version_id)
    assert details["approval_id"] == approval["id"] and details["holdout_evaluation"] == holdout

    # Withdrawing is a new row; the approval stays, no longer in force.
    gone = withdraw(client, user, approval["id"])
    assert gone.status_code == 201, gone.text
    withdrawal = gone.json()
    assert (withdrawal["seq"], withdrawal["action"], withdrawal["withdraws"], withdrawal["in_force"],
            withdrawal["holdout_evaluation"]) == (2, "withdrawn", approval["id"], False, None)
    assert strategy_approvals.current(db, user.id, version_id) is None
    assert withdraw(client, user, approval["id"]).json() == withdrawal
    assert withdraw(client, user, withdrawal["id"]).status_code == 404  # only an approval is withdrawn

    # And it can be approved again on the same evidence.
    back = approve(client, user, holdout)
    assert (back.status_code, back.json()["seq"], back.json()["in_force"]) == (201, 3, True)

    listed = client.get(URL, headers=bearer(user)).json()
    assert [(r["seq"], r["action"], r["in_force"]) for r in listed] == \
        [(3, "approved", True), (2, "withdrawn", False), (1, "approved", False)]
    assert listed[2]["withdrawn_by"] == withdrawal["id"]
    assert client.get(f"{URL}/{approval['id']}", headers=bearer(user)).json() == listed[2]
    assert [a for a, _, _ in audits(db, user)] == ["STRATEGY_APPROVED", "STRATEGY_APPROVAL_WITHDRAWN",
                                                   "STRATEGY_APPROVED"]
    assert security_service.verify_audit_chain(db)


def test_only_the_latest_attempt_is_approved_and_other_evidence_waits_for_a_withdrawal(
        client, db, market, monkeypatch):
    user, version_id, _, _, old = graded(db, monkeypatch)
    first = approve(client, user, old)
    assert first.status_code == 201, first.text
    # The holdout rolls forward and the version is evaluated, validated and
    # graded again: a second passing grade of the same version.
    dataset_holdouts.set_start(db, "EQUITY_EOD", dt.date(2024, 1, 2), set_by="ops", reason="roll forward")
    again_version, view = evaluated(db, user)
    assert again_version == version_id
    validation = validate(db, user, view["job_id"])
    assert validation["status"] == "succeeded", validation
    new = grade_it(db, validation["job_id"])
    assert new["status"] == "succeeded", new
    new = new["job_id"]

    refused = approve(client, user, new)
    assert (refused.status_code, refused.json()["detail"]) == \
        (409, f"{version_id} is already approved on another holdout grade; withdraw that approval first")
    stale = approve(client, user, old)
    assert stale.status_code == 409 and "later holdout attempt" in stale.json()["detail"]
    assert withdraw(client, user, first.json()["id"]).status_code == 201
    stale = approve(client, user, old)
    assert stale.status_code == 409 and "later holdout attempt" in stale.json()["detail"]
    moved = approve(client, user, new)
    assert (moved.status_code, moved.json()["seq"], moved.json()["holdout_evaluation"]) == (201, 3, new)


def test_a_failed_or_missing_grade_is_never_approved(client, db, market, monkeypatch):
    user, version_id, _, validation, holdout = graded(db, monkeypatch, passed=False)
    refused = approve(client, user, holdout)
    assert (refused.status_code, refused.json()["detail"]) == \
        (409, "The strategy did not pass its holdout grade; only a passing grade is approved")
    # An attempt with no grade yet (its run failed or is still going), and
    # the newest of its version.
    db.add(models.HoldoutAttempt(job_id="ungraded", user_id=user.id, validation_job_id=validation,
                                 strategy_version_id=version_id,
                                 family_hash=db.get(models.StrategyValidation, validation).family_hash,
                                 dataset_family="EQUITY_EOD", holdout_start=dt.date(2024, 2, 1)))
    db.commit()
    refused = approve(client, user, "ungraded")
    assert (refused.status_code, refused.json()["detail"]) == \
        (409, "The holdout attempt has not been graded; only a passing grade is approved")
    assert approve(client, user, "no-such-job").status_code == 404
    assert rows(db) == [] and audits(db, user) == []


def test_a_version_the_person_does_not_hold_is_never_approved(client, db, market, monkeypatch):
    """holdout_attempts names any version; the approval needs one the person holds."""
    user, _, _, validation, _ = graded(db, monkeypatch)
    mallory = make_user(db, "mallory@example.com")
    theirs = register(db, mallory, strategy(**{"signal.fast": 7}))
    db.add(models.HoldoutAttempt(job_id="not-held", user_id=user.id, validation_job_id=validation,
                                 strategy_version_id=theirs,
                                 family_hash=db.get(models.StrategyValidation, validation).family_hash,
                                 dataset_family="EQUITY_EOD", holdout_start=dt.date(2024, 2, 1)))
    db.commit()
    refused = approve(client, user, "not-held")
    assert (refused.status_code, refused.json()["detail"]) == (409, f"The strategy version {theirs} is not held")
    assert rows(db) == [] and audits(db, user) == []


def test_only_the_owner_approves_or_withdraws(client, db, market, monkeypatch):
    user, _, _, _, holdout = graded(db, monkeypatch)
    mallory = make_user(db, "mallory@example.com")
    refused = approve(client, mallory, holdout)
    assert (refused.status_code, refused.json()) == (404, {"detail": "Holdout evaluation not found"})
    approval = approve(client, user, holdout).json()
    assert withdraw(client, mallory, approval["id"]).status_code == 404
    assert client.get(f"{URL}/{approval['id']}", headers=bearer(mallory)).status_code == 404
    assert client.get(URL, headers=bearer(mallory)).json() == []
    assert [r.action for r in rows(db)] == ["approved"]


@pytest.mark.parametrize("target,message", [
    ("validation_manifest.signature_valid", "The validation's manifest does not verify"),
    ("validation_manifest.matches", "The validation's manifest does not verify"),
    ("holdout_evaluation.signature_valid", "The holdout grade's manifest does not verify"),
    ("holdout_evaluation.matches", "The holdout grade's manifest does not verify"),
])
def test_evidence_whose_manifest_does_not_verify_is_refused(client, db, market, monkeypatch, target, message):
    user, _, _, _, holdout = graded(db, monkeypatch)
    module, name = target.split(".")
    monkeypatch.setattr({"validation_manifest": validation_manifest,
                         "holdout_evaluation": holdout_evaluation}[module], name, lambda *a, **k: False)
    refused = approve(client, user, holdout)
    assert (refused.status_code, refused.json()["detail"]) == (409, message)
    assert rows(db) == []


def test_the_holdout_manifest_names_the_grade_its_verdict_and_its_attempt(db, market, monkeypatch):
    _, _, _, validation, holdout = graded(db, monkeypatch)
    grade = db.get(models.HoldoutEvaluation, holdout)
    attempt = db.get(models.HoldoutAttempt, holdout)
    verdict_manifest = validation_manifest.get(db, validation).manifest_id
    manifest = json.loads(bytes(grade.canonical))
    assert holdout_evaluation.matches(grade, attempt, verdict_manifest, manifest)
    for key, value in (("validation_manifest_id", "qs-vm-sha256-v1:" + "0" * 64), ("passed", False),
                       ("holdout_start", "2023-12-04"), ("strategy_version_id", "other"),
                       ("grade", {"scheme": holdout_evaluation.GRADE_SCHEME, "sha256": "0" * 64}),
                       ("holdout_job_id", "other"), ("signing_key_id", "other"), ("kind", "other"),
                       ("dataset_family", "OTHER"), ("policy_id", "other"), ("validation_job_id", "other")):
        assert not holdout_evaluation.matches(grade, attempt, verdict_manifest, {**manifest, key: value}), key
    assert not holdout_evaluation.matches(grade, attempt, "qs-vm-sha256-v1:" + "0" * 64, manifest)


# --------------------------------------------------------------------------
# Browser sessions only
# --------------------------------------------------------------------------

def test_a_bearer_token_or_an_api_key_cannot_approve_or_withdraw(client, db, market, monkeypatch):
    user, _, _, _, holdout = graded(db, monkeypatch)
    client.cookies.clear()
    created = client.post("/api/integrations/api-keys", json={"name": "sdk key", "scopes": ["read", "trade"]},
                          headers=bearer(user))
    assert created.status_code == 201, created.text
    key = created.json()["api_key"]
    approval = approve(client, user, holdout).json()
    for headers in (bearer(user), {"X-QS-API-Key": key}, {"Authorization": f"Bearer {key}"},
                    {**bearer(user), "X-CSRF-Token": auth_service.generate_csrf_token(session_id=user.id)}):
        for url, body in ((URL, {"holdout_evaluation": holdout}), (f"{URL}/{approval['id']}/withdraw", None)):
            client.cookies.clear()
            response = client.post(url, json=body, headers=headers)
            assert (response.status_code, response.json()["detail"]) == \
                (401, "This action needs a browser session"), (url, headers)
    assert [r.action for r in rows(db)] == ["approved"]


def test_a_session_needs_its_own_csrf_token(client, db, market, monkeypatch):
    user, _, _, _, holdout = graded(db, monkeypatch)
    mallory = make_user(db, "mallory@example.com")
    body = {"holdout_evaluation": holdout}
    assert client.post(URL, json=body, headers=session(client, user, csrf_for=False)).status_code == 403
    assert client.post(URL, json=body, headers=session(client, user, csrf_for=mallory)).status_code == 403
    assert rows(db) == []
    approval = approve(client, user, holdout).json()
    withdraw_url = f"{URL}/{approval['id']}/withdraw"
    assert client.post(withdraw_url, headers=session(client, user, csrf_for=False)).status_code == 403
    assert client.post(withdraw_url, headers=session(client, user, csrf_for=mallory)).status_code == 403
    assert [r.action for r in rows(db)] == ["approved"]
    assert client.post(URL, json={**body, "extra": 1}, headers=session(client, user)).status_code == 422


# --------------------------------------------------------------------------
# Concurrency
# --------------------------------------------------------------------------

def test_concurrent_approvals_are_serialised_into_one_row(db, market, monkeypatch, Session):
    user, _, _, _, holdout = graded(db, monkeypatch)
    first, second = Session(), Session()
    result = {}

    def other():
        change = strategy_approvals.approve(second, user.id, holdout)
        result.update(created=change.created, id=change.row.id)
        second.commit()
    try:
        made = strategy_approvals.approve(first, user.id, holdout)
        made_id = made.row.id
        assert made.created
        thread = threading.Thread(target=other)
        thread.start()
        time.sleep(0.5)
        assert thread.is_alive()  # waiting on the first one's lock
        first.commit()
        thread.join(10)
        assert result == {"created": False, "id": made_id}
    finally:
        first.close()
        second.close()
    assert len(rows(db)) == 1


def test_a_click_behind_an_unfinished_withdrawal_waits_for_it_and_approves_again(db, market, monkeypatch, Session):
    """The lock orders an approval after a withdrawal still being made: it
    approves again, rather than return the approval being withdrawn as in force."""
    user, _, _, _, holdout = graded(db, monkeypatch)
    approval_id = strategy_approvals.approve(db, user.id, holdout).row.id
    db.commit()
    first, second = Session(), Session()
    result = {}

    def other():
        change = strategy_approvals.approve(second, user.id, holdout)
        result.update(created=change.created, seq=change.row.seq)
        second.commit()
    try:
        assert strategy_approvals.withdraw(first, user.id, approval_id).created
        thread = threading.Thread(target=other)
        thread.start()
        time.sleep(0.5)
        assert thread.is_alive()  # waiting on the withdrawal's lock
        first.commit()
        thread.join(10)
        assert result == {"created": True, "seq": 3}
    finally:
        first.close()
        second.close()
    assert [(r.seq, r.action) for r in rows(db)] == [(1, "approved"), (2, "withdrawn"), (3, "approved")]


def test_an_approval_that_loses_the_race_for_its_number_returns_the_winner(db, market, monkeypatch, Session):
    """Past the lock (as if it had not been taken), the unique row number
    keeps one approval and the later one returns it."""
    user, _, _, _, holdout = graded(db, monkeypatch)
    winner = strategy_approvals.approve(db, user.id, holdout)
    winner_id = winner.row.id
    db.commit()
    real, calls = strategy_approvals.latest, []

    def miss_once(*args):
        calls.append(args)
        return None if len(calls) == 1 else real(*args)
    monkeypatch.setattr(strategy_approvals, "latest", miss_once)
    other = Session()
    try:
        lost = strategy_approvals.approve(other, user.id, holdout)
        assert (lost.created, lost.row.id) == (False, winner_id)
    finally:
        other.close()
    assert len(rows(db)) == 1


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------

@pytest.mark.parametrize("statement", [
    "UPDATE strategy_approvals SET action = 'withdrawn'",
    "DELETE FROM strategy_approvals",
    # CASCADE: strategy_deployments' foreign key (migration 0025) would
    # refuse a plain TRUNCATE before the trigger sees it.
    "TRUNCATE strategy_approvals CASCADE",
])
def test_approvals_cannot_be_changed_even_by_the_owner(client, db, market, monkeypatch, statement):
    user, _, _, _, holdout = graded(db, monkeypatch)
    assert approve(client, user, holdout).status_code == 201
    db.rollback()
    with pytest.raises(DBAPIError, match="its rows are immutable"):
        db.execute(text(statement))
    db.rollback()
    assert len(rows(db)) == 1


def _insert(db, **values):
    db.execute(text(f"INSERT INTO strategy_approvals ({', '.join(values)}, created_at) "
                    f"VALUES ({', '.join(':' + c for c in values)}, now())"), values)


def test_the_database_refuses_an_approval_its_evidence_does_not_support(db, market, monkeypatch):
    user, version_id, _, validation, holdout = graded(db, monkeypatch)
    grade_manifest = db.get(models.HoldoutEvaluation, holdout).manifest_id
    evidence = {"validation_job_id": validation,
                "validation_manifest_id": validation_manifest.get(db, validation).manifest_id,
                "validation_passed": True, "holdout_job_id": holdout,
                "holdout_manifest_id": grade_manifest, "holdout_passed": True}
    # A verdict of the same version that failed.
    forced_pass = validation_policy.evaluate
    monkeypatch.setattr(validation_policy, "evaluate", lambda *a, **k: {**forced_pass(*a, **k), "passed": False})
    _, again, _, failing = candidate(db, monkeypatch, user=user, start=None, passing=False)
    assert again == version_id
    other_version = register(db, user, strategy(**{"signal.fast": 10, "signal.slow": 40}))
    mallory = make_user(db, "mallory@example.com")
    base = {"id": "a1", "user_id": user.id, "strategy_version_id": version_id, "seq": 1, "follows": None,
            "action": "approved", **evidence}
    nulls = {key: None for key in evidence}
    db.commit()

    def refused(**changes):
        with pytest.raises(IntegrityError):
            _insert(db, **{**base, **changes})
        db.rollback()

    refused(validation_job_id=failing)  # a verdict that failed
    refused(validation_job_id=failing, validation_passed=False)
    refused(validation_passed=False)
    refused(holdout_passed=False)
    refused(validation_manifest_id="qs-vm-sha256-v1:" + "0" * 64)
    refused(holdout_manifest_id="qs-hm-sha256-v1:" + "0" * 64)
    refused(strategy_version_id=other_version)  # evidence of another version
    refused(user_id=mallory.id)  # not hers
    refused(holdout_job_id=None)  # an approval names all its evidence
    refused(action="withdrawn")  # an odd row approves
    refused(action="withdrawn", **nulls)
    refused(seq=2, follows=1, action="withdrawn", **nulls)  # nothing to follow
    refused(seq=3, follows=2)
    refused(seq=0)
    refused(action="paused")

    _insert(db, **base)  # the evidence as recorded is accepted
    db.commit()
    refused(id="a2")  # the number is taken
    refused(id="a2", seq=2, follows=1)  # an even row withdraws
    refused(id="a2", seq=2, follows=1, action="withdrawn", **{**nulls, "holdout_job_id": holdout})
    refused(id="a2", seq=2, follows=None, action="withdrawn", **nulls)  # a gap in the chain
    _insert(db, **{**base, "id": "a2", "seq": 2, "follows": 1, "action": "withdrawn", **nulls})
    db.commit()
    assert [(r.seq, r.action) for r in rows(db)] == [(1, "approved"), (2, "withdrawn")]
