# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Starting and stopping an approved strategy version in shadow (R7-2, gate
G3): services/strategy_deployments.py, /api/research/strategy-deployments
and migration 0025's table.

The versions are validated, graded and approved end to end as in
test_strategy_approvals (verdict and grade forced to pass on the synthetic
market; every row, manifest and signature is the real one).
"""
import importlib.util
import math
import pathlib
import re
import threading
import time

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from backend import models
from backend.services import (auth_service, event_simulator, security_service, strategy_approvals,
                              strategy_deployments, strategy_spec)
from test_strategy_approvals import approve, bearer, client, graded, session, withdraw  # noqa: F401
from test_strategy_spec import spec
from test_trial_evaluations import Session, db, make_user, market, register, strategy  # noqa: F401

URL = "/api/research/strategy-deployments"


def approved(client, db, monkeypatch, user=None):
    """A version approved on its passing grade: (user, version id, approval view)."""
    user, version_id, _, _, holdout = graded(db, monkeypatch, user=user)
    response = approve(client, user, holdout)
    assert response.status_code == 201, response.text
    return user, version_id, response.json()


PERIOD, CAPITAL = "1y", 100_000.0  # what test_holdout_evaluation validates with


def start(client, user, approval_id, **extra):
    """Start under ``approval_id`` with the validation's period and capital,
    unless ``extra`` changes them (None leaves a field out)."""
    body = {"approval_id": approval_id, "period": PERIOD, "initial_capital": CAPITAL, **extra}
    return client.post(URL, json={k: v for k, v in body.items() if v is not None}, headers=session(client, user))


def stop(client, user, deployment_id):
    return client.post(f"{URL}/{deployment_id}/stop", headers=session(client, user))


def rows(db):
    db.rollback()
    return db.execute(select(models.StrategyDeployment).order_by(models.StrategyDeployment.seq)).scalars().all()


def audits(db, user):
    db.rollback()
    return db.execute(select(models.AuditLog.action, models.AuditLog.resource_id, models.AuditLog.metadata_json)
                      .where(models.AuditLog.user_id == user.id,
                             models.AuditLog.action.like("STRATEGY_DEPLOYMENT%"))
                      .order_by(models.AuditLog.created_at)).all()


def withdraw_past_the_service(db, user, version_id):
    """A withdrawal row written straight to the table, which stops nothing."""
    db.rollback()
    db.execute(text("INSERT INTO strategy_approvals (id, user_id, strategy_version_id, seq, follows, action, "
                    "created_at) VALUES ('w', :user, :version, 2, 1, 'withdrawn', now())"),
               {"user": user.id, "version": version_id})
    db.commit()


# --------------------------------------------------------------------------
# Starting and stopping
# --------------------------------------------------------------------------

def test_a_person_starts_an_approved_version_in_shadow_and_stops_it(client, db, market, monkeypatch):
    user, version_id, approval = approved(client, db, monkeypatch)

    first = start(client, user, approval["id"])
    assert first.status_code == 201, first.text
    deployment = first.json()
    reasons = strategy_deployments.canary_reasons(db, db.get(models.StrategyApproval, approval["id"]))
    assert {k: deployment[k] for k in ("strategy_version_id", "seq", "action", "mode", "running", "stopped_by",
                                       "stops", "approval_id", "canary_eligible", "canary_reasons",
                                       "period", "initial_capital", "stop_reason")} == {
        "strategy_version_id": version_id, "seq": 1, "action": "started", "mode": "shadow", "running": True,
        "stopped_by": None, "stops": None, "approval_id": approval["id"], "canary_eligible": False,
        "canary_reasons": reasons, "period": PERIOD, "initial_capital": CAPITAL, "stop_reason": None}
    assert "instruments_not_determined" in reasons
    assert strategy_deployments.is_running(db, db.get(models.StrategyDeployment, deployment["id"]))
    db.rollback()

    # The same click again is the same deployment, audited once.
    again = start(client, user, approval["id"])
    assert (again.status_code, again.json()) == (200, deployment)
    [(action, resource, details)] = audits(db, user)
    assert (action, resource) == ("STRATEGY_DEPLOYMENT_STARTED", version_id)
    assert details == {"deployment_id": deployment["id"], "seq": 1, "mode": "shadow",
                       "approval_id": approval["id"], "validation_manifest_id": approval["validation_manifest_id"],
                       "holdout_manifest_id": approval["holdout_manifest_id"], "period": PERIOD,
                       "initial_capital": CAPITAL, "canary_eligible": False, "canary_reasons": reasons}

    # Stopping is a new row; the start stays, no longer running.
    gone = stop(client, user, deployment["id"])
    assert gone.status_code == 201, gone.text
    stopped = gone.json()
    assert (stopped["seq"], stopped["action"], stopped["stops"], stopped["running"], stopped["stop_reason"],
            stopped["approval_id"], stopped["canary_reasons"], stopped["period"], stopped["initial_capital"]) == \
        (2, "stopped", deployment["id"], False, "owner_stopped", None, None, None, None)
    assert not strategy_deployments.is_running(db, db.get(models.StrategyDeployment, deployment["id"]))
    db.rollback()
    assert stop(client, user, deployment["id"]).json() == stopped
    assert stop(client, user, stopped["id"]).status_code == 404  # only a start is stopped

    # And it can be started again under the same approval.
    back = start(client, user, approval["id"])
    assert (back.status_code, back.json()["seq"], back.json()["running"]) == (201, 3, True)

    listed = client.get(URL, headers=bearer(user)).json()
    assert [(r["seq"], r["action"], r["running"]) for r in listed] == \
        [(3, "started", True), (2, "stopped", False), (1, "started", False)]
    assert listed[2]["stopped_by"] == stopped["id"]
    assert client.get(f"{URL}/{deployment['id']}", headers=bearer(user)).json() == listed[2]
    assert [(a, d.get("stop_reason")) for a, _, d in audits(db, user)] == [
        ("STRATEGY_DEPLOYMENT_STARTED", None), ("STRATEGY_DEPLOYMENT_STOPPED", "owner_stopped"),
        ("STRATEGY_DEPLOYMENT_STARTED", None)]
    assert security_service.verify_audit_chain(db)


def test_a_start_runs_with_the_period_and_capital_its_version_was_validated_with(client, db, market,
                                                                                monkeypatch):
    """The evaluation keeps only their hash, so a start states them and is
    refused unless they hash to the evaluation's trial; nothing is written."""
    user, version_id, approval = approved(client, db, monkeypatch)
    for wrong in ({"period": "2y"}, {"period": "12mo"},  # the same span, another trial
                  {"initial_capital": CAPITAL + 1}, {"period": "2y", "initial_capital": 50_000.0}):
        response = start(client, user, approval["id"], **wrong)
        assert response.status_code == 422, (wrong, response.text)
        assert "was not validated with" in response.json()["detail"]
    for invalid in ({"period": None}, {"initial_capital": None}, {"period": "1Y"}, {"period": "100y"},
                    {"initial_capital": 999.0}, {"initial_capital": 100_000_001.0}, {"initial_capital": "1e5x"}):
        assert start(client, user, approval["id"], **invalid).status_code == 422, invalid
    assert rows(db) == [] and audits(db, user) == []

    response = start(client, user, approval["id"])
    assert response.status_code == 201, response.text
    row = db.get(models.StrategyDeployment, response.json()["id"])
    assert (row.period, row.initial_capital) == (PERIOD, CAPITAL)
    # Running, it is the same start again only with the same figures.
    assert start(client, user, approval["id"]).status_code == 200
    assert start(client, user, approval["id"], period="2y").status_code == 422
    assert len(rows(db)) == 1


def test_withdrawing_the_approval_stops_its_deployment(client, db, market, monkeypatch):
    user, version_id, approval = approved(client, db, monkeypatch)
    deployment = start(client, user, approval["id"]).json()

    withdrawal = withdraw(client, user, approval["id"])
    assert withdrawal.status_code == 201, withdrawal.text
    [_, halted] = rows(db)
    assert (halted.seq, halted.action, halted.stop_reason) == (2, "stopped", "approval_withdrawn")
    assert strategy_deployments.running(db, user.id, version_id) is None
    assert [(a, d.get("stop_reason")) for a, _, d in audits(db, user)] == [
        ("STRATEGY_DEPLOYMENT_STARTED", None), ("STRATEGY_DEPLOYMENT_STOPPED", "approval_withdrawn")]
    # Withdrawing again changes nothing.
    assert withdraw(client, user, approval["id"]).status_code == 200
    assert len(rows(db)) == 2
    assert stop(client, user, deployment["id"]).json()["stop_reason"] == "approval_withdrawn"

    # A withdrawn approval cannot start it again; a new approval can.
    refused = start(client, user, approval["id"])
    assert (refused.status_code, refused.json()["detail"]) == \
        (409, f"This approval of {version_id} is no longer in force")
    # Nor can the withdrawal row, which is not an approval.
    not_one = start(client, user, withdrawal.json()["id"])
    assert (not_one.status_code, not_one.json()["detail"]) == (404, "Approval not found")
    renewed = approve(client, user, approval["holdout_evaluation"]).json()
    assert start(client, user, approval["id"]).status_code == 409
    assert start(client, user, renewed["id"]).status_code == 201

    # Withdrawing an approval nothing runs under stops nothing.
    assert stop(client, user, rows(db)[-1].id).status_code == 201
    count = len(rows(db))
    assert withdraw(client, user, renewed["id"]).status_code == 201
    assert len(rows(db)) == count
    assert security_service.verify_audit_chain(db)


def test_a_version_runs_under_one_approval_only(client, db, market, monkeypatch):
    """If a deployment still ran under an approval withdrawn without stopping
    it (a withdrawal row written past the service), a start under the new
    approval is refused until that deployment is stopped."""
    user, version_id, approval = approved(client, db, monkeypatch)
    deployment = start(client, user, approval["id"]).json()
    withdraw_past_the_service(db, user, version_id)
    renewed = approve(client, user, approval["holdout_evaluation"]).json()
    refused = start(client, user, renewed["id"])
    assert (refused.status_code, refused.json()["detail"]) == \
        (409, f"{version_id} is running under another approval; stop it first")
    assert stop(client, user, deployment["id"]).status_code == 201
    assert start(client, user, renewed["id"]).status_code == 201


def test_withdrawing_the_approval_in_force_stops_whatever_runs_for_the_version(client, db, market,
                                                                               monkeypatch):
    """With no approval in force nothing of the version may run: withdrawing
    stops even a deployment left running under an older approval."""
    user, version_id, approval = approved(client, db, monkeypatch)
    deployment = start(client, user, approval["id"]).json()
    withdraw_past_the_service(db, user, version_id)
    renewed = approve(client, user, approval["holdout_evaluation"]).json()
    assert withdraw(client, user, renewed["id"]).status_code == 201
    halted = rows(db)[-1]
    assert (halted.follows, halted.action, halted.stop_reason) == \
        (deployment["seq"], "stopped", "approval_withdrawn")
    assert strategy_deployments.running(db, user.id, version_id) is None


def test_only_the_owner_starts_or_stops(client, db, market, monkeypatch):
    user, _, approval = approved(client, db, monkeypatch)
    mallory = make_user(db, "mallory@example.com")
    assert start(client, mallory, approval["id"]).status_code == 404
    deployment = start(client, user, approval["id"]).json()
    assert stop(client, mallory, deployment["id"]).status_code == 404
    assert client.get(f"{URL}/{deployment['id']}", headers=bearer(mallory)).status_code == 404
    assert client.get(URL, headers=bearer(mallory)).json() == []
    assert start(client, user, "no-such-approval").status_code == 404
    assert [r.action for r in rows(db)] == ["started"]


# --------------------------------------------------------------------------
# Whether a canary could run it unchanged
# --------------------------------------------------------------------------

@pytest.mark.parametrize("changes, expected", [
    ({"risk_limits.max_position_bps": 500}, []),
    ({"risk_limits.max_position_bps": 501}, ["position_over_5pct"]),
    ({"allow_short": True, "risk_limits.max_position_bps": 500}, ["shorting"]),
    ({"leverage_limit_bps": 10_001, "risk_limits.max_position_bps": 500}, ["gross_over_1x"]),
    ({"allow_short": True, "leverage_limit_bps": 20_000}, ["gross_over_1x", "position_over_5pct", "shorting"]),
])
def test_canary_reasons_come_from_the_spec_and_the_data_path(client, db, market, monkeypatch, changes, expected):
    _, _, approval = approved(client, db, monkeypatch)
    row = db.get(models.StrategyApproval, approval["id"])
    declared = strategy_spec.parse(spec(**changes))
    monkeypatch.setattr(strategy_deployments.strategy_registry, "spec_of", lambda version: declared)
    # Every dataset these manifests name has a bars table...
    monkeypatch.setattr(strategy_deployments, "BAR_CHECKS_TABLE", "bars")
    assert strategy_deployments.canary_reasons(db, row) == sorted(expected + ["instruments_not_determined"])
    # ...and none has a table by this name: validated before the bar checks.
    monkeypatch.setattr(strategy_deployments, "BAR_CHECKS_TABLE", "no_such_table")
    assert strategy_deployments.canary_reasons(db, row) == \
        sorted(expected + ["instruments_not_determined", "validated_before_bar_checks"])


# --------------------------------------------------------------------------
# Browser session only
# --------------------------------------------------------------------------

def test_a_bearer_token_or_an_api_key_cannot_start_or_stop(client, db, market, monkeypatch):
    user, _, approval = approved(client, db, monkeypatch)
    client.cookies.clear()
    created = client.post("/api/integrations/api-keys", json={"name": "sdk key", "scopes": ["read", "trade"]},
                          headers=bearer(user))
    assert created.status_code == 201, created.text
    key = created.json()["api_key"]
    deployment = start(client, user, approval["id"]).json()
    for headers in (bearer(user), {"X-QS-API-Key": key}, {"Authorization": f"Bearer {key}"},
                    {**bearer(user), "X-CSRF-Token": auth_service.generate_csrf_token(session_id=user.id)}):
        for url, body in ((URL, {"approval_id": approval["id"]}), (f"{URL}/{deployment['id']}/stop", None)):
            client.cookies.clear()
            response = client.post(url, json=body, headers=headers)
            assert (response.status_code, response.json()["detail"]) == \
                (401, "This action needs a browser session"), (url, headers)
    assert [r.action for r in rows(db)] == ["started"]


def test_a_session_needs_its_own_csrf_token_and_a_known_mode(client, db, market, monkeypatch):
    user, _, approval = approved(client, db, monkeypatch)
    mallory = make_user(db, "mallory@example.com")
    body = {"approval_id": approval["id"]}
    assert client.post(URL, json=body, headers=session(client, user, csrf_for=False)).status_code == 403
    assert client.post(URL, json=body, headers=session(client, user, csrf_for=mallory)).status_code == 403
    assert rows(db) == []
    assert start(client, user, approval["id"], mode="canary").status_code == 422
    assert start(client, user, approval["id"], extra=1).status_code == 422
    deployment = start(client, user, approval["id"], mode="shadow").json()
    stop_url = f"{URL}/{deployment['id']}/stop"
    assert client.post(stop_url, headers=session(client, user, csrf_for=False)).status_code == 403
    assert client.post(stop_url, headers=session(client, user, csrf_for=mallory)).status_code == 403
    assert [r.action for r in rows(db)] == ["started"]


# --------------------------------------------------------------------------
# Concurrency
# --------------------------------------------------------------------------

def test_concurrent_starts_are_serialised_into_one_row(client, db, market, monkeypatch, Session):
    user, _, approval = approved(client, db, monkeypatch)
    first, second = Session(), Session()
    result = {}

    def other():
        change = strategy_deployments.start(second, user.id, approval["id"], PERIOD, CAPITAL)
        result.update(created=change.created, id=change.row.id)
        second.commit()
    try:
        made = strategy_deployments.start(first, user.id, approval["id"], PERIOD, CAPITAL)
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


def test_a_start_behind_an_unfinished_withdrawal_waits_for_it_and_is_refused(client, db, market, monkeypatch,
                                                                             Session):
    """The approvals' lock orders a start after a withdrawal still being
    made: the start sees the approval withdrawn, rather than start under it."""
    user, version_id, approval = approved(client, db, monkeypatch)
    first, second = Session(), Session()
    result = {}

    def other():
        try:
            strategy_deployments.start(second, user.id, approval["id"], PERIOD, CAPITAL)
        except strategy_deployments.NotDeployable as exc:
            result["refused"] = str(exc)
        second.rollback()
    try:
        assert strategy_approvals.withdraw(first, user.id, approval["id"]).created
        thread = threading.Thread(target=other)
        thread.start()
        time.sleep(0.5)
        assert thread.is_alive()  # waiting on the withdrawal's lock
        first.commit()
        thread.join(10)
        assert result == {"refused": f"This approval of {version_id} is no longer in force"}
    finally:
        first.close()
        second.close()
    assert rows(db) == []


def test_the_running_check_waits_for_a_stop_being_made(client, db, market, monkeypatch, Session):
    """The runtime's check before a write takes the same lock, so a stop in
    progress lands first and the check sees it."""
    user, _, approval = approved(client, db, monkeypatch)
    deployment_id = start(client, user, approval["id"]).json()["id"]
    first, second = Session(), Session()
    result = {}

    def other():
        row = second.get(models.StrategyDeployment, deployment_id)
        result["running"] = strategy_deployments.is_running(second, row)
        second.rollback()
    try:
        assert strategy_deployments.stop(first, user.id, deployment_id).created
        thread = threading.Thread(target=other)
        thread.start()
        time.sleep(0.5)
        assert thread.is_alive()  # waiting on the stop's lock
        first.commit()
        thread.join(10)
        assert result == {"running": False}
    finally:
        first.close()
        second.close()


def test_the_running_check_is_for_one_deployment_not_its_version(client, db, market, monkeypatch):
    """A stopped deployment stays stopped when its version starts again."""
    user, _, approval = approved(client, db, monkeypatch)
    first = start(client, user, approval["id"]).json()["id"]
    assert stop(client, user, first).status_code == 201
    second = start(client, user, approval["id"]).json()["id"]
    db.rollback()
    assert strategy_deployments.is_running(db, db.get(models.StrategyDeployment, second))
    assert not strategy_deployments.is_running(db, db.get(models.StrategyDeployment, first))
    db.rollback()


def test_a_start_that_loses_the_race_for_its_number_returns_the_winner(client, db, market, monkeypatch, Session):
    """Past the lock (as if it had not been taken), the unique row number
    keeps one start and the later one returns it."""
    user, _, approval = approved(client, db, monkeypatch)
    winner_id = strategy_deployments.start(db, user.id, approval["id"], PERIOD, CAPITAL).row.id
    db.commit()
    real, calls = strategy_deployments.latest, []

    def miss_once(*args):
        calls.append(args)
        return None if len(calls) == 1 else real(*args)
    monkeypatch.setattr(strategy_deployments, "latest", miss_once)
    other = Session()
    try:
        lost = strategy_deployments.start(other, user.id, approval["id"], PERIOD, CAPITAL)
        assert (lost.created, lost.row.id) == (False, winner_id)
    finally:
        other.close()
    assert len(rows(db)) == 1


def test_a_start_that_loses_its_number_to_another_approval_is_refused(client, db, market, monkeypatch,
                                                                      Session):
    """Past the lock, a start whose row number went to a deployment under
    another approval does not take that deployment for its own."""
    user, version_id, approval = approved(client, db, monkeypatch)
    winner = start(client, user, approval["id"]).json()
    withdraw_past_the_service(db, user, version_id)
    renewed = approve(client, user, approval["holdout_evaluation"]).json()
    real, calls = strategy_deployments.latest, []

    def miss_once(*args):
        calls.append(args)
        return None if len(calls) == 1 else real(*args)
    monkeypatch.setattr(strategy_deployments, "latest", miss_once)
    other = Session()
    try:
        with pytest.raises(strategy_deployments.NotDeployable, match="changed while this one was made"):
            strategy_deployments.start(other, user.id, renewed["id"], PERIOD, CAPITAL)
    finally:
        other.close()
    assert [row.id for row in rows(db)] == [winner["id"]]


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------

@pytest.mark.parametrize("statement", [
    "UPDATE strategy_deployments SET action = 'stopped'",
    "DELETE FROM strategy_deployments",
    # CASCADE: the shadow sessions reference it, so a plain TRUNCATE is refused
    # before the trigger would see it.
    "TRUNCATE strategy_deployments CASCADE",
])
def test_deployments_cannot_be_changed_even_by_the_owner(client, db, market, monkeypatch, statement):
    user, _, approval = approved(client, db, monkeypatch)
    assert start(client, user, approval["id"]).status_code == 201
    db.rollback()
    with pytest.raises(DBAPIError, match="its rows are immutable"):
        db.execute(text(statement))
    db.rollback()
    assert len(rows(db)) == 1


def _insert(db, **values):
    columns = ", ".join(values)
    params = ", ".join(f"CAST(:{c} AS json)" if c in ("canary_reasons", "demotion") else f":{c}" for c in values)
    db.execute(text(f"INSERT INTO strategy_deployments ({columns}, created_at) VALUES ({params}, now())"), values)


def test_the_database_refuses_a_deployment_its_approval_does_not_support(client, db, market, monkeypatch):
    user, version_id, approval = approved(client, db, monkeypatch)
    other_version = register(db, user, strategy(**{"signal.fast": 10, "signal.slow": 40}))
    mallory = make_user(db, "mallory@example.com")
    withdraw_past_the_service(db, user, version_id)
    base = {"id": "d1", "user_id": user.id, "strategy_version_id": version_id, "seq": 1, "follows": None,
            "action": "started", "mode": "shadow", "approval_id": approval["id"], "approval_action": "approved",
            "canary_eligible": False, "canary_reasons": '["instruments_not_determined"]', "stop_reason": None,
            "period": PERIOD, "initial_capital": CAPITAL}
    stop_nulls = {"mode": None, "approval_id": None, "approval_action": None, "canary_eligible": None,
                  "canary_reasons": None, "period": None, "initial_capital": None}

    def refused(**changes):
        with pytest.raises(DBAPIError):  # IntegrityError, or a JSON function's error on a non-array
            _insert(db, **{**base, **changes})
        db.rollback()

    refused(approval_id="w")  # a withdrawal is not an approval
    refused(approval_id="w", approval_action="withdrawn")
    refused(approval_action="withdrawn")
    refused(strategy_version_id=other_version)  # another version's approval
    refused(user_id=mallory.id)  # not hers
    refused(approval_id=None)  # a start names its approval
    refused(mode="canary")
    refused(mode=None)
    refused(canary_eligible=True)  # eligible exactly when there is no reason
    refused(canary_eligible=False, canary_reasons="[]")
    refused(canary_eligible=None)
    refused(canary_reasons='{"a": 1}')  # an array
    refused(stop_reason="owner_stopped")  # a start has no stop reason
    refused(period=None)  # a start since migration 0027 says what it runs with
    refused(initial_capital=None)
    refused(period=None, initial_capital=None)
    for period in ("", "1Y", "0y", "100y", "1d", " 1y", "1y "):
        refused(period=period)
    for capital in (999.0, 100_000_000.5, math.nan, math.inf, -math.inf):
        refused(initial_capital=capital)
    refused(action="stopped")  # an odd row starts
    refused(action="stopped", stop_reason="owner_stopped", **stop_nulls)
    refused(seq=2, follows=1, action="stopped", stop_reason="owner_stopped", **stop_nulls)  # nothing to follow
    refused(seq=3, follows=2)
    refused(seq=0)
    refused(action="paused")
    with pytest.raises(IntegrityError):  # a plain constraint error, not a function's
        _insert(db, **{**base, "mode": "canary"})
    db.rollback()

    _insert(db, **{**base, "canary_eligible": True, "canary_reasons": "[]"})  # an eligible start is accepted
    db.commit()
    stopped = {**base, "id": "d2", "seq": 2, "follows": 1, "action": "stopped", **stop_nulls,
               "stop_reason": "owner_stopped"}
    refused(**{**stopped, "id": "d1"})  # the id is taken
    refused(**{**base, "id": "d3"})  # the number is taken
    refused(**{**stopped, "stop_reason": None})  # a stop says why
    refused(**{**stopped, "stop_reason": "demoted"})
    refused(**{**stopped, "approval_id": approval["id"], "approval_action": "approved"})  # a stop has no start fields
    refused(**{**stopped, "period": PERIOD, "initial_capital": CAPITAL})
    refused(**{**stopped, "period": PERIOD})
    refused(**{**stopped, "follows": None})  # a gap in the chain
    _insert(db, **stopped)
    db.commit()
    assert [(r.seq, r.action) for r in rows(db)] == [(1, "started"), (2, "stopped")]


def test_starts_made_before_migration_0027_stay_as_they_are(client, db, market, monkeypatch):
    """The table is append-only, so a start made before the deployments
    recorded their period and capital can never be given them: the CHECK
    that requires them binds new rows only. Proved by adding it again, as
    the migration does, over such a start."""
    path = pathlib.Path(__file__).parents[1] / "backend/migrations/versions/0027_deployment_run.py"
    loaded = importlib.util.spec_from_file_location("migration_0027", path)
    migration = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(migration)
    user, version_id, approval = approved(client, db, monkeypatch)
    db.rollback()
    db.execute(text("ALTER TABLE strategy_deployments DROP CONSTRAINT ck_strategy_deployments_run"))
    _insert(db, id="old", user_id=user.id, strategy_version_id=version_id, seq=1, follows=None, action="started",
            mode="shadow", approval_id=approval["id"], approval_action="approved", canary_eligible=False,
            canary_reasons='["instruments_not_determined"]')
    db.execute(text("ALTER TABLE strategy_deployments ADD CONSTRAINT ck_strategy_deployments_run "
                    f"CHECK ({migration.RUN}) NOT VALID"))
    db.commit()
    [old] = rows(db)
    assert (old.id, old.period, old.initial_capital) == ("old", None, None)
    # Its stop, and every start after it, are held to the rule.
    assert stop(client, user, "old").status_code == 201
    response = start(client, user, approval["id"])
    assert response.status_code == 201, response.text
    assert [(r.seq, r.period, r.initial_capital) for r in rows(db)] == [
        (1, None, None), (2, None, None), (3, PERIOD, CAPITAL)]
    assert stop(client, user, response.json()["id"]).status_code == 201
    db.rollback()
    with pytest.raises(IntegrityError, match="ck_strategy_deployments_run"):
        _insert(db, id="new", user_id=user.id, strategy_version_id=version_id, seq=5, follows=4, action="started",
                mode="shadow", approval_id=approval["id"], approval_action="approved", canary_eligible=False,
                canary_reasons='["instruments_not_determined"]')


def test_a_version_starts_only_on_the_engine_it_was_validated_on(client, db, market, monkeypatch):
    """Decision 7: another engine version demotes, so none starts on one."""
    user, version_id, approval = approved(client, db, monkeypatch)
    validated = event_simulator.ENGINE_VERSION
    with monkeypatch.context() as m:
        m.setattr(event_simulator, "ENGINE_VERSION", "qs-event-engine-next")
        response = start(client, user, approval["id"])
        assert (response.status_code, response.json()["detail"]) == (
            409, f"{version_id} was validated on the engine {validated}, and this release runs "
                 "qs-event-engine-next; it needs a new validation, grade and approval")
        assert rows(db) == [] and audits(db, user) == []
    first = start(client, user, approval["id"])
    assert first.status_code == 201, first.text
    # A deployment already running is returned as ever; the scheduler demotes it.
    monkeypatch.setattr(event_simulator, "ENGINE_VERSION", "qs-event-engine-next")
    again = start(client, user, approval["id"])
    assert (again.status_code, again.json()["id"]) == (200, first.json()["id"])


# --------------------------------------------------------------------------
# Demotion (R7-4a-1, migration 0029)
# --------------------------------------------------------------------------

def _migration_0029():
    path = pathlib.Path(__file__).parents[1] / "backend/migrations/versions/0029_deployment_demotion.py"
    loaded = importlib.util.spec_from_file_location("migration_0029", path)
    migration = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(migration)
    return migration


def test_the_database_holds_a_demotion_to_its_trigger_and_what_showed_it(client, db, market, monkeypatch):
    """A stop on a trigger of decision 7 keeps what showed it, a JSON object;
    no other row keeps one."""
    user, version_id, approval = approved(client, db, monkeypatch)
    started = {"id": "d1", "user_id": user.id, "strategy_version_id": version_id, "seq": 1, "follows": None,
               "action": "started", "mode": "shadow", "approval_id": approval["id"], "approval_action": "approved",
               "canary_eligible": False, "canary_reasons": '["instruments_not_determined"]', "period": PERIOD,
               "initial_capital": CAPITAL}
    demoted = {"id": "d2", "user_id": user.id, "strategy_version_id": version_id, "seq": 2, "follows": 1,
               "action": "stopped", "stop_reason": "run_error", "demotion": '{"job_id": "j"}'}

    def refused(**values):
        with pytest.raises(IntegrityError, match="ck_strategy_deployments_fields"):
            _insert(db, **values)
        db.rollback()

    refused(**started, demotion='{"job_id": "j"}')  # a start is no demotion
    _insert(db, **started)
    db.commit()
    for reason in ("owner_stopped", "approval_withdrawn"):
        refused(**{**demoted, "stop_reason": reason})  # a person's stop shows no trigger
    for demotion in (None, "null", "[]", '"j"', "1"):
        refused(**{**demoted, "demotion": demotion})  # a demotion shows its trigger, as an object
    refused(**{**demoted, "stop_reason": "demoted"})  # not a trigger of decision 7
    _insert(db, **demoted)
    db.commit()
    assert [(r.seq, r.action, r.stop_reason, r.demotion) for r in rows(db)] == [
        (1, "started", None, None), (2, "stopped", "run_error", {"job_id": "j"})]


def test_the_service_demotes_on_the_triggers_the_database_accepts():
    named = set(re.findall(r"'([a-z_]+)'", _migration_0029().DEMOTIONS))
    assert named == set(strategy_deployments.DEMOTIONS) and len(named) == 7
    assert not named & {strategy_deployments.OWNER_STOPPED, strategy_deployments.APPROVAL_WITHDRAWN}


def test_a_demotion_outlives_a_downgrade_past_migration_0029_and_the_upgrade_after_it(make_engine):
    """The table is append-only, so a demotion's stop stays when a downgrade
    drops ``demotion``: migration 0025's CHECK comes back NOT VALID over it,
    and so does 0029's when it is upgraded again; each binds the rows written
    after it."""
    from alembic import command

    from backend import database

    engine = make_engine(migrated=True)

    def insert(conn, **values):
        # No user, version or approval rows: their foreign keys are not what is tested.
        conn.execute(text("SET LOCAL session_replication_role = replica"))
        _insert(conn, **{"user_id": "u", "strategy_version_id": "v", **values})

    started = dict(action="started", mode="shadow", approval_id="a", approval_action="approved",
                   canary_eligible=False, canary_reasons='["instruments_not_determined"]', period=PERIOD,
                   initial_capital=CAPITAL)
    with engine.begin() as conn:
        insert(conn, id="d1", seq=1, follows=None, **started)
        insert(conn, id="d2", seq=2, follows=1, action="stopped", stop_reason="run_error", demotion='{"job_id": "j"}')
    with engine.begin() as conn:
        command.downgrade(database._alembic_config(conn), "0028")
    with engine.begin() as conn:
        assert conn.execute(text("SELECT seq, stop_reason FROM strategy_deployments ORDER BY seq")).all() == [
            (1, None), (2, "run_error")]
    with pytest.raises(IntegrityError, match="ck_strategy_deployments_fields"), engine.begin() as conn:
        insert(conn, id="d3", seq=3, follows=2, **started)
        insert(conn, id="d4", seq=4, follows=3, action="stopped", stop_reason="run_error")
    database.migrate(engine)
    with engine.begin() as conn:
        assert database.current_revision(conn) == database.head_revision()
        assert conn.execute(text("SELECT seq, stop_reason, demotion FROM strategy_deployments ORDER BY seq")).all() == [
            (1, None, None), (2, "run_error", None)]
    with pytest.raises(IntegrityError, match="ck_strategy_deployments_fields"), engine.begin() as conn:
        insert(conn, id="d3", seq=3, follows=2, **started)
        insert(conn, id="d4", seq=4, follows=3, action="stopped", stop_reason="run_error")
