# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Starting a canary (services/canary_start.py, migration 0040): the request,
an operator's answer and the signed start, through the API.

Whether a deployment has earned one is in test_canary.py, and what a mandate
has to say in test_strategy_mandates.py."""
import datetime as dt
import json
from decimal import Decimal

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import DBAPIError, IntegrityError

from backend import config, models
from backend.crypto import pqc
from backend.services import (canary_orders, canary_start, close_orders, signing_keys, strategy_deployments,
                              strategy_mandates)
from test_canary import LAST, record, started  # noqa: F401
from test_shadow_runs import orders, quotes, run, sessions  # noqa: F401
from test_strategy_approvals import bearer, client, session  # noqa: F401
from test_strategy_deployments import URL, start, stop
from test_trial_evaluations import Session, db, make_user, market  # noqa: F401

REQUESTS = "/api/research/canary-requests"
ASKED = {"max_buy_value": 4000, "max_orders_per_session": 5, "days": 30}


@pytest.fixture
def ready(client, db, started):
    record(db, started, 20)
    return started


@pytest.fixture
def operator(db):
    user = make_user(db, "operator")
    user.role = "risk_admin"
    db.commit()
    return user


def enrol(db, user):
    public, private, _ = pqc.dsa_keygen()
    row = models.KeyPair(user_id=user.id, algorithm="ML-DSA-65", public_key=pqc.b64(public), label="Laptop",
                         fingerprint=signing_keys.fingerprint(public))
    db.add(row)
    db.commit()
    return row.id, private


def ask(client, ready, **changes):
    user, deployment = ready
    return client.post(f"{URL}/{deployment['id']}/canary-requests", json={**ASKED, **changes},
                       headers=session(client, user))


def decide(client, user, request_id, approved=True):
    return client.post(f"{REQUESTS}/{request_id}/decision", json={"approved": approved}, headers=session(client, user))


def terms(client, user, request_id):
    return client.get(f"{REQUESTS}/{request_id}/terms", headers=session(client, user))


def begin(client, user, request_id, statement, key):
    key_id, private = key
    return client.post(f"{REQUESTS}/{request_id}/start", headers=session(client, user), json={
        "statement": statement, "key_id": key_id, "signature": pqc.b64(pqc.dsa_sign(private, statement.encode())[0])})


def status(client, user, request_id):
    (found,) = [r for r in client.get(REQUESTS, headers=session(client, user)).json()["mine"] if r["id"] == request_id]
    return found["status"]


@pytest.fixture
def approved(client, db, ready, operator):
    """(user, the shadow deployment, the request's id, the user's key)"""
    request_id = ask(client, ready).json()["id"]
    assert decide(client, operator, request_id).status_code == 201
    return *ready, request_id, enrol(db, ready[0])


def audits(db, *actions):
    return [(a.action, a.user_id) for a in db.execute(sa.select(models.AuditLog).where(
        models.AuditLog.action.in_(actions)).order_by(models.AuditLog.created_at)).scalars()]


# --------------------------------------------------------------------------
# The three steps
# --------------------------------------------------------------------------

def test_a_canary_takes_over_from_its_shadow_deployment(client, db, approved):
    user, shadow, request_id, key = approved
    offered = terms(client, user, request_id).json()
    # 4.5% of $100,000, less the headroom, for a strategy validated with this capital and no leverage.
    assert offered["invested"] == pytest.approx(4455, rel=1e-3) and offered["currency"] == "USD"
    made = begin(client, user, request_id, offered["statement"], key)
    assert made.status_code == 201, made.text
    canary = made.json()
    assert (canary["id"], canary["mode"], canary["running"], canary["canary_eligible"], canary["canary_reasons"]) == (
        request_id, "canary", True, True, [])
    assert [canary[k] for k in ("approval_id", "period", "initial_capital", "strategy_version_id")] == [
        shadow[k] for k in ("approval_id", "period", "initial_capital", "strategy_version_id")]
    rows = client.get(URL, headers=session(client, user)).json()
    assert [(r["seq"], r["action"], r["mode"], r["stop_reason"], r["running"]) for r in rows] == [
        (3, "started", "canary", None, True), (2, "stopped", None, "canary_started", False),
        (1, "started", "shadow", None, False)]
    mandate = db.execute(sa.select(models.StrategyMandate)).scalar_one()
    assert (mandate.deployment_id, mandate.statement, mandate.signer_key_id) == (
        request_id, offered["statement"], key[0])
    limits = strategy_mandates.read_limits(mandate.statement)
    assert (limits.max_buy_value, limits.max_orders_per_session, limits.price_unit) == (Decimal(4000), 5, "USD")
    assert mandate.expires_at - mandate.created_at == pytest.approx(dt.timedelta(days=30), abs=dt.timedelta(minutes=1))
    assert status(client, user, request_id) == "started"
    assert [a for a, _ in audits(db, "CANARY_REQUESTED", "CANARY_APPROVED", "STRATEGY_DEPLOYMENT_STOPPED")] == [
        "CANARY_REQUESTED", "CANARY_APPROVED", "STRATEGY_DEPLOYMENT_STOPPED"]
    # The same start again is the same canary, and a shadow start is refused while it runs.
    again = begin(client, user, request_id, offered["statement"], key)
    assert (again.status_code, again.json()["id"]) == (200, request_id)
    refused = start(client, user, shadow["approval_id"])
    assert refused.status_code == 409 and "running as a canary" in refused.json()["detail"]


def test_its_owner_stops_a_canary_as_any_deployment(client, db, approved):
    user, shadow, request_id, key = approved
    begin(client, user, request_id, terms(client, user, request_id).json()["statement"], key)
    assert stop(client, user, request_id).json()["stop_reason"] == "owner_stopped"
    assert start(client, user, shadow["approval_id"]).status_code == 201       # in shadow again


def test_the_size_is_known_before_asking(client, ready):
    user, deployment = ready
    found = client.get(f"{URL}/{deployment['id']}/canary/size", headers=session(client, user)).json()
    assert found["invested"] == pytest.approx(4455, rel=1e-3) and found["equity"] == 100_000
    assert ask(client, ready).status_code == 201


def test_nothing_starts_before_an_operator_approves(client, db, ready, operator):
    user, _ = ready
    request_id = ask(client, ready).json()["id"]
    for answer in (terms(client, user, request_id), begin(client, user, request_id, "{}", enrol(db, user))):
        assert answer.status_code == 409
    assert terms(client, user, request_id).json()["detail"] == "this request waits for an operator's approval"
    assert decide(client, operator, request_id, False).json() == {"request_id": request_id, "approved": False}
    assert terms(client, user, request_id).json()["detail"] == "this request is refused"
    answer = decide(client, operator, request_id)
    assert (answer.status_code, answer.json()["detail"]) == (
        409, "this request is not waiting for an answer: it is refused")


# --------------------------------------------------------------------------
# Who approves
# --------------------------------------------------------------------------

def test_only_an_operator_other_than_the_user_decides(client, db, ready, operator):
    user, _ = ready
    request_id = ask(client, ready).json()["id"]
    assert decide(client, make_user(db, "stranger"), request_id).status_code == 403
    assert decide(client, user, request_id).status_code == 403
    user.role = "admin"
    db.commit()
    answer = decide(client, user, request_id)
    assert (answer.status_code, answer.json()["detail"]) == (
        409, "a canary cannot be approved by the user who asked for it")
    with pytest.raises(IntegrityError, match="ck_canary_decisions_not_the_owner"):
        db.execute(sa.insert(models.CanaryDecision).values(
            request_id=request_id, user_id=user.id, decided_by=user.id, approved=True,
            created_at=dt.datetime.now(dt.timezone.utc)))
    db.rollback()


def test_an_operator_sees_what_waits_and_nobody_else_does(client, db, ready, operator):
    user, deployment = ready
    request_id = ask(client, ready).json()["id"]
    (found,) = client.get(REQUESTS, headers=session(client, operator)).json()["to_decide"]
    assert (found["id"], found["user_email"], found["max_buy_value"], found["days"]) == (
        request_id, user.email, 4000, 30)
    assert found["readiness"]["ready"] is True and found["spec"]["dsl"]
    assert client.get(REQUESTS, headers=session(client, user)).json()["to_decide"] == []
    assert client.get(REQUESTS, headers=session(client, make_user(db, "stranger"))).json() == {
        "mine": [], "to_decide": []}
    user.role = "admin"         # an operator does not see their own there
    db.commit()
    assert client.get(REQUESTS, headers=session(client, user)).json()["to_decide"] == []
    decide(client, operator, request_id)
    assert client.get(REQUESTS, headers=session(client, operator)).json()["to_decide"] == []


def _later(monkeypatch, **delta):
    monkeypatch.setattr(canary_start, "_now", lambda: dt.datetime.now(dt.timezone.utc) + dt.timedelta(**delta))


def test_a_user_alone_waits_a_day_if_the_server_allows_it(client, db, ready, monkeypatch):
    user, _ = ready
    request_id = ask(client, ready).json()["id"]
    _later(monkeypatch, hours=25)
    assert status(client, user, request_id) == "waiting"           # it does not
    monkeypatch.setattr(config, "CANARY_SELF_APPROVAL", True)
    assert status(client, user, request_id) == "approved"
    _later(monkeypatch, hours=23, minutes=59)
    (found,) = client.get(REQUESTS, headers=session(client, user)).json()["mine"]
    assert found["status"] == "waiting" and dt.datetime.fromisoformat(found["startable_alone_at"]) - \
        dt.datetime.fromisoformat(found["created_at"]) == dt.timedelta(hours=24)
    _later(monkeypatch, hours=25)
    user.role = "admin"             # being an operator oneself changes nothing
    db.commit()
    assert status(client, user, request_id) == "approved"
    other = make_user(db, "operator")
    other.role = "risk_admin"
    db.commit()
    assert status(client, user, request_id) == "waiting"           # there is somebody to ask
    decide(client, other, request_id, False)
    other.role = "user"
    db.commit()
    assert status(client, user, request_id) == "refused"           # and the answer stands


# --------------------------------------------------------------------------
# What is checked again at the start
# --------------------------------------------------------------------------

def test_a_request_needs_a_running_deployment_that_is_ready(client, db, started):
    user, deployment = started
    record(db, started, 19)
    answer = ask(client, started)
    assert (answer.status_code, answer.json()["detail"]) == (
        409, "this deployment has not earned a canary: too_few_sessions")
    stranger = make_user(db, "stranger")
    assert ask(client, (stranger, deployment)).status_code == 404
    stopped = stop(client, user, deployment["id"]).json()
    assert ask(client, (user, stopped)).status_code == 404


@pytest.mark.parametrize("change, why", [
    ("stopped", "this deployment has not earned a canary: not_running"),
    ("withdrawn", "this deployment has not earned a canary: not_running"),
    ("late", "this deployment has not earned a canary: instruments_not_determined, session_overdue, too_few_sessions"),
    ("replaced", "this request is replaced"),
    ("expired", "this request is expired"),
    ("engine", "this version was validated on the engine"),
])
def test_what_changed_since_the_approval_stops_it(client, db, approved, monkeypatch, change, why):
    from backend.services import event_simulator, market_data
    user, shadow, request_id, key = approved
    statement = terms(client, user, request_id).json()["statement"]
    if change == "stopped":
        stop(client, user, shadow["id"])
    elif change == "withdrawn":
        client.post(f"/api/research/strategy-approvals/{shadow['approval_id']}/withdraw", headers=session(client, user))
    elif change == "late":
        monkeypatch.setattr(market_data, "utcnow", lambda: dt.datetime(2027, 2, 1, tzinfo=dt.timezone.utc))
    elif change == "replaced":
        assert ask(client, (user, shadow)).status_code == 201
    elif change == "expired":
        _later(monkeypatch, days=30, minutes=1)
    elif change == "engine":
        monkeypatch.setattr(event_simulator, "ENGINE_VERSION", "99")
    before = db.query(models.StrategyDeployment).count()
    answer = begin(client, user, request_id, statement, key)
    assert answer.status_code == 409 and answer.json()["detail"].startswith(why), answer.text
    db.expire_all()
    assert db.query(models.StrategyDeployment).count() == before and db.query(models.StrategyMandate).count() == 0


def _said(statement, **changes):
    return strategy_mandates.order_security.canonical_json({**json.loads(statement), **changes})


def test_what_changes_while_it_starts_stops_it(client, db, approved, monkeypatch):
    """The account is measured first, and the record asked again under the lock."""
    user, shadow, request_id, key = approved
    statement = terms(client, user, request_id).json()["statement"]
    measured = strategy_mandates.allowance

    def meanwhile(*args):
        found = measured(*args)
        monkeypatch.setattr(canary_start.canary, "readiness", lambda db, deployment: {
            "ready": False, "reasons": ["session_overdue"], "price_unit": "USD"})
        return found

    monkeypatch.setattr(strategy_mandates, "allowance", meanwhile)
    refused = begin(client, user, request_id, statement, key)
    assert (refused.status_code, refused.json()["detail"]) == (
        409, "this deployment has not earned a canary: session_overdue")
    assert client.get(f"{URL}/{shadow['id']}", headers=session(client, user)).json()["running"] is True


@pytest.mark.parametrize("says, why", [
    (lambda s: "no mandate", "the signed text is not a mandate"),
    (lambda s: "[]", "the signed text is not a mandate"),
    (lambda s: _said(s, deployment_id="another"), "the signed text is not the mandate of this request"),
    (lambda s: _said(s, user_id="another"), "the signed text is not the mandate of this request"),
    (lambda s: _said(s, more=1), "the signed text is not the mandate of this request"),
    (lambda s: _said(s, max_buy_value="4000.01"), "the mandate's limits are not the ones that were asked for"),
    (lambda s: _said(s, max_orders_per_session=6), "the mandate's limits are not the ones that were asked for"),
    (lambda s: _said(s, expires_at=json.loads(s)["expires_at"] + 1),
     "the mandate's limits are not the ones that were asked for"),
    (lambda s: _said(s, scale="0.5"), "scale is above"),
])
def test_only_what_was_asked_for_can_be_signed(client, db, approved, says, why):
    user, _, request_id, key = approved
    statement = says(terms(client, user, request_id).json()["statement"])
    answer = begin(client, user, request_id, statement, key)
    assert answer.status_code == 409 and answer.json()["detail"].startswith(why), answer.text
    assert client.get(URL, headers=session(client, user)).json()[0]["mode"] == "shadow"        # and it runs on


def test_only_its_user_starts_it_with_a_key_of_their_own(client, db, approved, operator):
    user, shadow, request_id, key = approved
    statement = terms(client, user, request_id).json()["statement"]
    assert terms(client, operator, request_id).status_code == 404
    assert begin(client, operator, request_id, statement, key).status_code == 404
    answer = begin(client, user, request_id, statement, (key[0], enrol(db, operator)[1]))
    assert answer.status_code == 409 and "signature is not that of an active signing key" in answer.json()["detail"]
    assert client.get(f"{URL}/{shadow['id']}", headers=session(client, user)).json()["running"] is True
    assert begin(client, user, request_id, statement, key).status_code == 201


def test_a_person_does_it_in_a_browser(client, ready):
    user, deployment = ready
    for path, body in ((f"{URL}/{deployment['id']}/canary-requests", ASKED),
                       (f"{REQUESTS}/r/decision", {"approved": True}),
                       (f"{REQUESTS}/r/start", {"statement": "{}", "key_id": "k" * 8, "signature": "s" * 16})):
        client.cookies.clear()
        assert client.post(path, json=body, headers=bearer(user)).status_code == 401


# --------------------------------------------------------------------------
# From the signature to shares in the account
# --------------------------------------------------------------------------

def test_what_its_first_session_orders_is_bought_at_the_next_close(client, db, approved, market, monkeypatch):
    """Nothing here is written past the app but the clock: the session runs
    on the runtime, and its order is due long ago."""
    user, _, request_id, key = approved
    statement = terms(client, user, request_id).json()["statement"]
    begin(client, user, request_id, statement, key)
    assert run(db, request_id, "2024-02-21")["status"] == "succeeded"       # as in test_shadow_runs: it buys BBB
    (intended,) = orders(db)
    due = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
    monkeypatch.setattr(close_orders, "_schedule", lambda _markets, _market, as_of: (
        as_of + dt.timedelta(days=1), due, due + dt.timedelta(days=1)))

    assert canary_orders.place(db) == 1
    trade = db.execute(sa.select(models.Trade)).scalar_one()
    scaled = float(strategy_mandates.scaled(intended.quantity, strategy_mandates.read_limits(statement).scale))
    assert (trade.user_id, trade.asset, trade.status, trade.fill_session) == (
        user.id, "BBB", "ACCEPTED", dt.date(2024, 2, 22))
    assert float(trade.quantity) == pytest.approx(scaled) and 0 < scaled < intended.quantity / 20

    db.execute(sa.update(models.Trade).values(due_at=dt.datetime.now(dt.timezone.utc)))
    db.commit()
    assert [outcome.status for _, outcome in close_orders.execute(db)] == []        # executed, not booked yet
    assert close_orders.book(db) == []
    assert run(db, request_id, "2024-02-22")["status"] == "succeeded"
    (booked, _), = close_orders.book(db)
    db.expire_all()
    closes = {(s.as_of, e["symbol"]): e["close"] for s in sessions(db)
              if s.deployment_id == request_id for e in s.provenance["symbols"]}
    assert (booked.status, float(booked.filled_price)) == ("FILLED", pytest.approx(closes[dt.date(2024, 2, 22), "BBB"]))

    said = client.get(f"{URL}/{request_id}/orders", headers=session(client, user)).json()
    (held,) = said["holdings"]
    assert held["symbol"] == "BBB" and held["quantity"] == pytest.approx(held["in_book"]) == pytest.approx(scaled)
    first = said["sessions"][-1]
    assert (first["as_of"], first["orders"][0]["order"]["status"], first["orders"][0]["reason"]) == (
        "2024-02-21", "FILLED", None)


# --------------------------------------------------------------------------
# The end of a canary
# --------------------------------------------------------------------------

@pytest.mark.parametrize("over, reason", [("expired", "mandate_expired"), ("revoked", "key_revoked")])
def test_a_canary_that_can_order_nothing_more_is_stopped(client, db, approved, over, reason):
    user, _, request_id, key = approved
    begin(client, user, request_id, terms(client, user, request_id).json()["statement"], key)
    canary_orders.place(db)
    assert strategy_deployments.view(db, db.get(models.StrategyDeployment, request_id))["running"] is True
    if over == "revoked":
        db.execute(sa.update(models.KeyPair).values(is_active=False))
    else:
        db.execute(sa.text("SET LOCAL session_replication_role = replica"))        # past the trigger
        db.execute(sa.text("UPDATE strategy_mandates SET expires_at = now() - interval '61 minutes'"))
    db.commit()
    canary_orders.place(db)
    canary_orders.place(db)
    rows = client.get(URL, headers=session(client, user)).json()
    assert (rows[0]["action"], rows[0]["stop_reason"], rows[0]["stops"], len(rows)) == ("stopped", reason, request_id, 4)
    assert len(audits(db, "STRATEGY_DEPLOYMENT_STOPPED")) == 2


# --------------------------------------------------------------------------
# Migration 0040
# --------------------------------------------------------------------------

def test_requests_and_answers_are_kept_as_they_were(client, db, approved):
    for statement in ("UPDATE canary_requests SET days = 90", "DELETE FROM canary_requests",
                      "TRUNCATE canary_requests CASCADE", "UPDATE canary_decisions SET approved = true",
                      "DELETE FROM canary_decisions", "TRUNCATE canary_decisions"):
        with pytest.raises(DBAPIError, match="immutable"):
            db.execute(sa.text(statement))
        db.rollback()


def test_the_downgrade_refuses_once_a_canary_was_started(client, db, approved):
    from tests.test_paper_settings import step
    user, _, request_id, key = approved
    statement = terms(client, user, request_id).json()["statement"]
    begin(client, user, request_id, statement, key)
    engine = db.get_bind()
    db.commit()
    with pytest.raises(RuntimeError, match="1 canaries were started"):
        step(engine, "downgrade", "0039")
