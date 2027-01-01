# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The mandate a user signs for a deployment to place orders
(services/strategy_mandates.py, migration 0037), and the orders placed under
it (order_entry.submit with an ``intent``).

Nothing in the app can start a deployment that places orders yet: the
database takes only the mode 'shadow'. These tests lift that in their own
schema, and write the deployment without the validation and approval behind
it, which test_strategy_deployments.py covers."""
import asyncio
import dataclasses
import datetime as dt
import json
import threading
import time
from decimal import Decimal
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import sessionmaker

from backend import main, models, schemas
from backend.crypto import pqc
from backend.services import (auth_service, fx_rates, order_entry, order_security, redis_store, security_service,
                              signing_keys, strategy_deployments, strategy_mandates, trading_service)
from currency_helpers import sheet

VERSION, VERSION_2, VERSION_3 = ("qs-sv-sha256-v1:" + c * 64 for c in "abc")
AS_OF = dt.date(2026, 12, 31)
LIMITS = strategy_mandates.Limits("USD", Decimal(2000), 3)
DAY = 86400


def now():
    return int(time.time())


class Desk:
    """A user with a key of their own, and a deployment of theirs."""

    def __init__(self, engine):
        self.make = sessionmaker(bind=engine)
        with self.make() as db:
            db.add_all([models.User(id="u", email="u@example.com", password_hash="x"),
                        models.User(id="other", email="other@example.com", password_hash="x")])
            db.commit()
        self.key_id, self.private = self.key()
        self.deployment_id = self.start()
        self.intent = strategy_mandates.Intent(self.deployment_id, AS_OF)
        self.close = 100.0                      # what a session sizes its orders at

    def key(self, user_id="u"):
        public, private, _ = pqc.dsa_keygen()
        with self.make() as db:
            row = models.KeyPair(user_id=user_id, algorithm="ML-DSA-65", public_key=pqc.b64(public), label="Laptop",
                                 fingerprint=signing_keys.fingerprint(public))
            db.add(row)
            db.commit()
            return row.id, private

    def start(self, name="dep", version=VERSION, mode="canary"):
        with self.make() as db:
            db.execute(sa.text("SET LOCAL session_replication_role = replica"))     # past the rows behind it
            db.execute(sa.text("INSERT INTO user_strategy_versions (user_id, version_id, created_at)"
                               " VALUES ('u', :v, now())"), {"v": version})
            db.execute(sa.text("INSERT INTO strategy_deployments (id, user_id, strategy_version_id, seq, action, mode,"
                               " approval_id, approval_action, canary_eligible, canary_reasons, created_at, period,"
                               " initial_capital) VALUES (:id, 'u', :v, 1, 'started', :mode, 'a', 'approved', true,"
                               " '[]', now(), '1y', 100000)"), {"id": name, "v": version, "mode": mode})
            db.commit()
        return name

    def sign(self, text, private=None):
        return pqc.b64(pqc.dsa_sign(private or self.private, text.encode())[0])

    def grant(self, limits=LIMITS, *, timestamp=None, expires_at=None, says=None, key_id=None, private=None,
              deployment_id=None):
        """``says`` is what is signed in place of the mandate."""
        timestamp = now() if timestamp is None else timestamp
        expires_at = timestamp + 30 * DAY if expires_at is None else expires_at
        with self.make() as db:
            deployment = db.get(models.StrategyDeployment, deployment_id or self.deployment_id)
            text = says or strategy_mandates.statement("u", deployment.id, deployment.strategy_version_id, limits,
                                                       timestamp, expires_at)
            row = strategy_mandates.grant(db, deployment, limits, timestamp, expires_at, key_id or self.key_id,
                                          self.sign(text, private))
            db.commit()
            return row.id

    def record(self, text, **changes):
        """A mandate row with ``text`` signed by the user, past ``grant``."""
        with self.make() as db:
            row = {"deployment_id": self.deployment_id, "user_id": "u", "strategy_version_id": VERSION,
                   "deployment_action": "started", "statement": text, "signer_key_id": self.key_id,
                   "signature": self.sign(text),
                   "expires_at": dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=30), **changes}
            db.add(models.StrategyMandate(**row))
            db.commit()

    def intends(self, asset="AAPL", side="buy", quantity=10, intent=None, ends_in=DAY):
        """``intent``'s session, with an order of this kind, unless it has one for ``asset``."""
        intent = intent or self.intent
        with self.make() as db:
            db.execute(sa.text("SET LOCAL session_replication_role = replica"))     # past the rows behind it
            sessions = db.query(models.ShadowSession).filter_by(deployment_id=intent.deployment_id)
            if not sessions.filter_by(as_of=intent.as_of).count():
                before = sessions.order_by(models.ShadowSession.seq.desc()).first()
                db.add(models.ShadowSession(
                    deployment_id=intent.deployment_id, user_id="u", strategy_version_id=VERSION,
                    seq=before.seq + 1 if before else 1, follows=before and before.seq,
                    previous_as_of=before and before.as_of, as_of=intent.as_of, engine_version="2", end_state={},
                    dataset_ids=["d"], bars_sha256="0" * 64, job_id="j", markets=["US"], labels=[], provenance={},
                    risk={}, late=False, write_txid=1,
                    deadline_at=dt.datetime.fromtimestamp(now() + ends_in, dt.timezone.utc)))
            if not db.query(models.ShadowOrder).filter_by(deployment_id=intent.deployment_id, as_of=intent.as_of,
                                                          symbol=asset).count():
                db.add(models.ShadowOrder(deployment_id=intent.deployment_id, as_of=intent.as_of, symbol=asset,
                                          quantity=quantity if side == "buy" else -quantity,
                                          reference_close=self.close, write_txid=1))
            db.commit()

    def place(self, asset="AAPL", side="buy", quantity=10, user_id="u", intent=None, intended=True, **more):
        """Place an order, one its session intended unless ``intended`` says otherwise."""
        if intended:
            self.intends(asset, side, quantity, intent)
        with self.make() as db:
            return order_entry.submit(db, user_id, schemas.OrderRequest(asset=asset, side=side, quantity=quantity,
                                                                        **more), intent=intent or self.intent)

    def stop(self):
        with self.make() as db:
            change = strategy_deployments.stop(db, "u", self.deployment_id)
            db.commit()
            return change.created

    def revoke(self):
        with self.make() as db:
            return signing_keys.revoke(db, "u", self.key_id).is_active

    def refused(self, status, text, **order):
        """The order is refused and leaves nothing behind."""
        before = self.state()
        with pytest.raises(HTTPException) as refusal:
            self.place(**order)
        assert refusal.value.status_code == status and text in refusal.value.detail, refusal.value.detail
        assert self.state() == before

    def state(self):
        """Orders, their records, retry keys and the cash reserved."""
        with self.make() as db:
            reserved = sa.func.coalesce(sa.func.sum(models.PaperBalance.reserved_micros), 0)
            return (db.query(models.Trade).count(), db.query(models.OrderSecurityRecord).count(),
                    db.query(models.IdempotencyRecord).count(), int(db.execute(sa.select(reserved)).scalar_one()))

    def orders(self):
        with self.make() as db:
            return sorted((t.asset, float(t.quantity), t.status) for t in db.query(models.Trade))


@pytest.fixture
def desk(make_engine, monkeypatch):
    monkeypatch.setattr(trading_service, "get_last_price", lambda _: 100.0)
    # This test's schema is new; the server's key may be registered in an earlier one only.
    monkeypatch.setattr(security_service.server_identity, "_registered", False)
    engine = make_engine(migrated=True)
    with engine.begin() as conn:
        conn.execute(sa.text("ALTER TABLE strategy_deployments DROP CONSTRAINT ck_strategy_deployments_fields"))
    return Desk(engine)


def _statement(**changes):
    return order_security.canonical_json({**json.loads(strategy_mandates.statement(
        "u", "dep", VERSION, LIMITS, now(), now() + 30 * DAY)), **changes})


# --------------------------------------------------------------------------
# An order under a mandate
# --------------------------------------------------------------------------

def test_an_order_under_a_mandate_is_signed_by_the_server_and_names_it(desk, monkeypatch):
    monkeypatch.setattr(order_security, "ENVIRONMENT", "production")
    mandate_id = desk.grant()
    placed = desk.place()
    assert (placed["status"], placed["filled_price"], placed["quantity"]) == ("FILLED", 100.0, 10)
    with desk.make() as db:
        record = db.query(models.OrderSecurityRecord).one()
        assert (record.trade_id, record.signature_mode) == (placed["order_id"], "server_mandate")
        assert (record.mandate_id, record.mandate_as_of) == (mandate_id, AS_OF)
        # Its signature is the server's, by the key it names.
        key = db.execute(sa.select(models.ServerSigningKey).where(
            models.ServerSigningKey.key_id == record.signer_key_id)).scalar_one()
        assert pqc.dsa_verify(pqc.unb64(key.public_key), record.canonical_order.encode(), pqc.unb64(record.signature))
        said = json.loads(record.canonical_order)
        assert {k: said[k] for k in ("protocol", "order_id", "user_id", "asset", "side", "quantity", "order_type",
                                     "deployment_id", "as_of", "mandate_id")} == {
            "protocol": "QS-RUNTIME-ORDER-V1", "order_id": placed["order_id"], "user_id": "u", "asset": "AAPL",
            "side": "BUY", "quantity": "10", "order_type": "MARKET", "deployment_id": "dep", "as_of": "2026-12-31",
            "mandate_id": mandate_id}
        assert db.query(models.AuditLog).filter_by(user_id="u", action="ORDER_FILLED").count() == 1


def test_the_same_intent_again_is_the_order_already_placed(desk, monkeypatch):
    """Later as well, when its first answer was lost, and whatever happened since."""
    desk.grant(dataclasses.replace(LIMITS, max_orders_per_session=1))
    placed = desk.place()
    monkeypatch.setattr(strategy_mandates, "_now", lambda: now() + 3600)
    assert desk.place() == placed
    desk.stop()
    monkeypatch.setattr(trading_service, "get_last_price", lambda _: pytest.fail("it asked for a price"))
    assert desk.place() == placed
    desk.refused(409, "another order was placed for AAPL in the session of 2026-12-31", quantity=11)
    desk.refused(409, "another order was placed for AAPL", side="sell")
    assert desk.orders() == [("AAPL", 10, "FILLED")]


def test_an_order_whose_call_ended_after_it_was_stored_is_not_placed_again(desk, monkeypatch):
    desk.grant()

    def ended(*_):
        raise RuntimeError("the process ended")

    with monkeypatch.context() as patch:
        patch.setattr(order_entry, "_carry_out", ended)
        with pytest.raises(RuntimeError, match="the process ended"):
            desk.place()
    assert desk.place()["status"] == "PENDING"
    assert desk.orders() == [("AAPL", 10, "PENDING")]


def test_another_session_symbol_or_deployment_is_another_order(desk):
    desk.grant()
    desk.grant(deployment_id=desk.start("dep2", VERSION_2))
    intents = [desk.intent, strategy_mandates.Intent("dep", AS_OF + dt.timedelta(days=1)),
               strategy_mandates.Intent("dep2", AS_OF)]
    placed = {desk.place(intent=intent)["order_id"] for intent in intents}
    assert len(placed | {desk.place("BTC-USD", quantity=1)["order_id"]}) == 4


def test_a_person_s_order_with_that_id_does_not_pass_for_it(desk):
    """The id can be worked out by the user, who may send it with an order of their own."""
    desk.grant()
    with desk.make() as db:
        order_entry.submit(db, "u", schemas.OrderRequest(
            asset="AAPL", side="buy", quantity=10, order_id=strategy_mandates.order_id(desk.intent, "AAPL"),
            timestamp=now(), expires_at=now() + 60, nonce="n" * 32))
    desk.refused(409, "another order was placed for AAPL")


# --------------------------------------------------------------------------
# What a mandate does not allow
# --------------------------------------------------------------------------

def test_an_order_past_the_signed_limits_is_refused(desk):
    desk.grant()
    desk.refused(403, "the order is worth $2,000.10, above the 2000 USD the mandate allows", quantity=20.001)
    assert desk.place(quantity=20)["status"] == "FILLED"                     # exactly at it
    assert desk.place("MSFT", quantity=1)["status"] == "FILLED"
    assert desk.place("NVDA", quantity=1)["status"] == "FILLED"
    desk.refused(403, "the mandate allows 3 orders in a session", asset="TSLA", quantity=1)
    tomorrow = strategy_mandates.Intent("dep", AS_OF + dt.timedelta(days=1))
    assert desk.place("TSLA", quantity=1, intent=tomorrow)["status"] == "FILLED"


def test_a_position_that_outgrew_the_limit_can_be_sold(desk, monkeypatch):
    desk.grant()
    desk.place(quantity=20)
    monkeypatch.setattr(trading_service, "get_last_price", lambda _: 150.0)
    desk.close = 150.0
    tomorrow = strategy_mandates.Intent("dep", AS_OF + dt.timedelta(days=1))
    assert desk.place(side="sell", quantity=20, intent=tomorrow)["status"] == "FILLED"


def test_an_order_in_another_currency_is_refused(desk):
    desk.grant(dataclasses.replace(LIMITS, currency="EUR"))
    desk.refused(403, "the mandate is for orders in EUR, not in USD")


@pytest.mark.parametrize("ends, text", [
    (Desk.stop, "the deployment was stopped"),
    (Desk.revoke, "the mandate is not signed by an active signing key")])
def test_a_stop_or_a_revoked_key_ends_the_mandate(desk, ends, text):
    desk.grant()
    assert desk.place()["status"] == "FILLED"
    ends(desk)
    desk.refused(403, text, asset="MSFT")


def test_a_mandate_ends_when_it_says(desk, monkeypatch):
    ends = now() + 60
    desk.grant(expires_at=ends)
    monkeypatch.setattr(strategy_mandates, "_now", lambda: ends)
    desk.refused(403, "the deployment's mandate has expired")
    monkeypatch.setattr(strategy_mandates, "_now", lambda: ends - 1)
    assert desk.place()["status"] == "FILLED"


def test_only_a_canary_deployment_of_the_user_s_with_a_mandate_places_orders(desk):
    desk.refused(403, "the deployment has no mandate")
    desk.grant()
    desk.refused(403, "this deployment places no orders", user_id="other")
    desk.refused(403, "this deployment places no orders", intent=strategy_mandates.Intent("none", AS_OF))
    desk.start("shadow", VERSION_3, mode="shadow")
    desk.record(_statement(deployment_id="shadow", strategy_version_id=VERSION_3), deployment_id="shadow",
                strategy_version_id=VERSION_3)
    desk.refused(403, "this deployment places no orders", intent=strategy_mandates.Intent("shadow", AS_OF))


@pytest.mark.parametrize("changes, said", [
    ({"deployment_id": "dep2"}, "something else"),
    ({"user_id": "other"}, "something else"),
    ({"strategy_version_id": VERSION_2}, "something else"),
    ({"protocol": "QS-KEY-ENROLL-V1"}, "something else"),
    ({"max_sell_value": "1"}, "something else"),                    # a limit this release would not hold to
    ({"max_buy_value": "a lot"}, "cannot be read")])
def test_what_the_user_signed_has_to_be_this_mandate(desk, changes, said):
    desk.record(_statement(**changes))
    desk.refused(403, said)


def test_the_limits_are_the_signed_ones_or_none(desk):
    """Whoever can write the table still cannot widen a mandate."""
    desk.record(_statement(max_buy_value="1000000"), signature=desk.sign(_statement()))
    desk.refused(403, "not signed by an active signing key")


def test_neither_another_user_s_key_nor_the_server_s_signs_a_mandate(desk):
    theirs, private = desk.key("other")
    desk.record(_statement(), signer_key_id=theirs, signature=desk.sign(_statement(), private))
    desk.refused(403, "not signed by an active signing key")
    desk.start("dep2", VERSION_2)
    public, held, _ = pqc.dsa_keygen()
    with desk.make() as db:                                         # the pair the server made for the user
        row = models.KeyPair(user_id="u", algorithm="ML-DSA-65", public_key=pqc.b64(public), private_key="enc:x")
        db.add(row)
        db.commit()
        servers = row.id
    for key_id, private_key in ((theirs, private), (servers, held)):
        with pytest.raises(strategy_mandates.MandateRefused, match="not that of an active signing key"):
            desk.grant(deployment_id="dep2", key_id=key_id, private=private_key)


def test_the_account_s_own_limits_still_hold(desk, monkeypatch):
    desk.grant(strategy_mandates.Limits("USD", Decimal(1_000_000), 10))
    desk.place("MSFT", quantity=1)                                  # the account is there
    desk.refused(400, "per-asset limit", quantity=500)
    desk.refused(400, "sell quantity exceeds", side="sell")
    monkeypatch.setattr(order_security, "_KILL_SWITCHES", {("user", "u")})
    desk.refused(423, "kill switch")


# --------------------------------------------------------------------------
# Kill switches
# --------------------------------------------------------------------------

def test_a_deployment_s_switch_stops_its_orders_and_no_others(desk, monkeypatch):
    desk.grant()
    desk.grant(deployment_id=desk.start("dep2", VERSION_2))
    placed = desk.place("MSFT")
    monkeypatch.setattr(order_security, "_KILL_SWITCHES", {("deployment", "dep")})
    desk.refused(423, "a kill switch covers this deployment's orders")
    desk.refused(423, "a kill switch covers this deployment's orders", asset="MSFT", side="sell", intent=TOMORROW)
    assert desk.place("MSFT") == placed                             # placed before: the same answer, no new order
    assert desk.place(intent=strategy_mandates.Intent("dep2", AS_OF))["status"] == "FILLED"
    with desk.make() as db:
        order_entry.submit(db, "u", schemas.OrderRequest(asset="AAPL", side="buy", quantity=1))
    monkeypatch.setattr(order_security, "_KILL_SWITCHES", set())
    assert desk.place()["status"] == "FILLED"                       # what was refused can be placed later


@pytest.mark.parametrize("switch", [("global", None), ("user", "u"), ("asset", "AAPL"), ("deployment", "dep"),
                                    ("operator_user", "u"), ("operator_deployment", "dep")])
def test_a_switch_set_while_an_order_is_checked_stops_it(desk, monkeypatch, switch):
    """Its price and its rates are fetched in between."""
    desk.grant()
    desk.place("MSFT")
    switches, check = set(), order_entry._check
    monkeypatch.setattr(order_security, "_KILL_SWITCHES", switches)

    def checked(*args):
        found = check(*args)
        switches.add(switch)
        return found
    monkeypatch.setattr(order_entry, "_check", checked)
    desk.refused(423, "a kill switch covers this deployment's orders")


def test_every_switch_is_read_from_the_app_s_redis(desk, monkeypatch):
    desk.grant()
    desk.intends()
    redis, asked = object(), []
    monkeypatch.setattr(order_security, "kill_switch_set", lambda _, client=None: asked.append(client))
    with desk.make() as db:
        order_entry.submit(db, "u", schemas.OrderRequest(asset="AAPL", side="buy", quantity=10), intent=desk.intent,
                           redis_client=redis)
    assert asked == [redis, redis]


class _Redis:
    """As much of Redis as the switches use."""

    def __init__(self):
        self.keys = set()

    async def exists(self, key):
        return int(key in self.keys)

    async def set(self, key, _value):
        self.keys.add(key)

    async def delete(self, key):
        self.keys.discard(key)

    async def scan_iter(self, pattern):
        for key in sorted(self.keys):
            assert key.startswith(pattern.rstrip("*"))
            yield key


@pytest.mark.parametrize("redis", [None, _Redis], ids=["no-redis", "redis"])
def test_a_deployment_s_user_and_an_operator_switch_it_and_nobody_else_learns_of_it(desk, monkeypatch, redis):
    monkeypatch.setattr(order_security, "_KILL_SWITCHES", set())
    monkeypatch.setattr(redis_store, "_mem_kill_switches", set())
    monkeypatch.setattr(main, "_redis_client", redis and redis())

    def switch(user_id, identifier="dep", enabled=True):
        with desk.make() as db:
            try:
                return asyncio.run(main.manage_kill_switch(
                    schemas.KillSwitchRequest(scope="deployment", identifier=identifier, enabled=enabled),
                    user=db.get(models.User, user_id), db=db))
            finally:
                if redis:                                           # as if another process had done it
                    order_security._KILL_SWITCHES.clear()
                    redis_store._mem_kill_switches.clear()

    def listed(user_id):
        with desk.make() as db:
            found = asyncio.run(main.list_kill_switches_endpoint(user=db.get(models.User, user_id), db=db))
            return sorted((s["scope"], s["identifier"], s["set_by"]) for s in found["kill_switches"])

    with desk.make() as db:
        db.add(models.User(id="ops", email="ops@example.com", password_hash="x", role="risk_admin"))
        db.commit()
    for user_id, identifier in (("other", "dep"), ("u", "nothing"), ("ops", "nothing")):
        for enabled in (True, False):
            with pytest.raises(HTTPException) as refusal:
                switch(user_id, identifier, enabled)
            assert (refusal.value.status_code, refusal.value.detail) == (404, "no such deployment")
    assert switch("u") == {"scope": "deployment", "identifier": "dep", "enabled": True}
    assert listed("u") == listed("ops") == [("deployment", "dep", "user")]
    assert listed("other") == []
    switch("ops", enabled=False)
    assert listed("u") == []
    switch("u")
    switch("ops")
    assert listed("u") == [("deployment", "dep", "operator"), ("deployment", "dep", "user")]
    assert listed("other") == []
    with pytest.raises(HTTPException, match="only an operator can clear it") as refusal:
        switch("u", enabled=False)
    assert refusal.value.status_code == 403
    assert len(listed("u")) == 2
    switch("ops", enabled=False)                                    # clears both
    assert listed("ops") == []
    switch("u")
    desk.stop()
    with desk.make() as db:                                         # the row of a stop runs nothing
        stop = db.query(models.StrategyDeployment).filter_by(action="stopped").one().id
    with pytest.raises(HTTPException, match="no such deployment"):
        switch("u", stop)
    switch("u", enabled=False)
    assert listed("ops") == []


# --------------------------------------------------------------------------
# What its session did not intend
# --------------------------------------------------------------------------

TOMORROW = strategy_mandates.Intent("dep", AS_OF + dt.timedelta(days=1))


def test_only_what_the_session_recorded_is_placed(desk):
    desk.grant()
    desk.refused(403, "the session of 2026-12-31 intends no order for AAPL", intended=False)
    desk.intends(quantity=10)
    desk.refused(403, "the session of 2026-12-31 intends no order for MSFT", asset="MSFT", intended=False)
    desk.refused(403, "the session of 2027-01-01 intends no order for AAPL", intent=TOMORROW, intended=False)
    desk.refused(403, "intends to buy 10 AAPL, not to buy 10.001", quantity=10.001)
    desk.place("MSFT")
    desk.intends("MSFT", "sell", 10, TOMORROW)
    desk.refused(403, "intends to sell 10 MSFT, not to buy 10", asset="MSFT", intent=TOMORROW)
    assert desk.place(quantity=4)["status"] == "FILLED"              # less of it may be


def test_another_deployment_s_session_intends_nothing_for_this_one(desk):
    desk.grant()
    desk.intends(intent=strategy_mandates.Intent(desk.start("dep2", VERSION_2), AS_OF))
    desk.refused(403, "intends no order for AAPL", intended=False)


def test_an_order_is_placed_before_its_session_s_deadline_or_not_at_all(desk, monkeypatch):
    desk.grant()
    desk.intends(ends_in=100)
    desk.intends("MSFT")
    ends = now() + 100
    monkeypatch.setattr(strategy_mandates, "_now", lambda: ends)
    desk.refused(403, "the orders of the session of 2026-12-31 were due by")
    monkeypatch.setattr(strategy_mandates, "_now", lambda: ends - 5)
    assert desk.place()["status"] == "FILLED"


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_an_order_waits_for_no_price_far_from_the_one_it_was_sized_at(desk, monkeypatch, side):
    """The second and the last are what a split two for one and one in two leave."""
    desk.grant()
    if side == "sell":
        desk.place(quantity=10)
    for price in (110.01, 50.0, 89.99, 200.0):
        monkeypatch.setattr(trading_service, "get_last_price", lambda _, price=price: price)
        desk.refused(403, f"AAPL is at {price:.10g}, more than 10% from the 100 the order was sized at", side=side,
                     quantity=5, intent=TOMORROW)
    for asset, price in (("AAPL", 110.0), ("MSFT", 90.0)):
        if side == "sell" and asset == "MSFT":
            monkeypatch.setattr(trading_service, "get_last_price", lambda _: 100.0)
            desk.place(asset, quantity=10)
        monkeypatch.setattr(trading_service, "get_last_price", lambda _, price=price: price)
        assert desk.place(asset, side, 5, intent=TOMORROW)["status"] == "FILLED"


def test_a_deployment_sells_only_what_it_bought(desk):
    """Its session takes every earlier order for filled. One that was not
    leaves it owning less than the session sells, and it has to be able to
    sell that."""
    desk.grant()
    with desk.make() as db:                                         # the user's own shares, of the same asset
        order_entry.submit(db, "u", schemas.OrderRequest(asset="AAPL", side="buy", quantity=30))
    desk.start("dep2", VERSION_2)
    desk.grant(deployment_id="dep2")
    desk.place(quantity=5, intent=strategy_mandates.Intent("dep2", AS_OF))
    desk.intends(quantity=10)
    desk.refused(403, "the deployment holds 0 AAPL of its own", side="sell", intent=TOMORROW)
    desk.place(quantity=4)                                          # 6 were missed
    desk.refused(403, "the deployment holds 4 AAPL of its own", side="sell", quantity=10, intent=TOMORROW)
    assert desk.place(side="sell", quantity=3, intent=TOMORROW)["status"] == "FILLED"
    after = strategy_mandates.Intent("dep", AS_OF + dt.timedelta(days=2))
    desk.refused(403, "the deployment holds 1 AAPL of its own", side="sell", quantity=2, intent=after)
    assert desk.place(side="sell", quantity=1, intent=after)["status"] == "FILLED"


@pytest.mark.parametrize("side, status, left", [
    ("buy", "PENDING", 0), ("buy", "REJECTED", 0), ("buy", "FILLED", 10),
    ("sell", "PENDING", 4), ("sell", "ACCEPTED", 4), ("sell", "REJECTED", 10), ("sell", "FILLED", 4)])
def test_what_a_deployment_holds_counts_open_sales_as_gone_and_open_buys_as_not_there(desk, side, status, left):
    mandate_id = desk.grant()
    placed = desk.place()
    if side == "sell":
        placed = desk.place(side="sell", quantity=6, intent=TOMORROW)
    with desk.make() as db:
        db.execute(sa.update(models.Trade).where(models.Trade.id == placed["order_id"]).values(
            status=status, holds={} if (side, status) == ("buy", "PENDING") else sa.null()))
        assert strategy_mandates.holding(db, mandate_id, "AAPL") == left
        assert strategy_mandates.holding(db, mandate_id, "MSFT") == 0


def test_a_user_s_deployments_share_one_limit_a_minute(desk, monkeypatch):
    monkeypatch.setattr(strategy_mandates, "MAX_ORDERS_PER_MINUTE", 2)
    desk.grant()
    desk.grant(deployment_id=desk.start("dep2", VERSION_2))
    with desk.make() as db:                                         # a person's own orders are not counted
        order_entry.submit(db, "u", schemas.OrderRequest(asset="AAPL", side="buy", quantity=1))
    desk.place()
    other = strategy_mandates.Intent("dep2", AS_OF)
    desk.place(intent=other)
    desk.refused(429, "placed 2 orders in the last minute", asset="MSFT")
    desk.refused(429, "placed 2 orders in the last minute", asset="MSFT", intent=other)
    later = now() + 61
    monkeypatch.setattr(strategy_mandates, "_now", lambda: later)
    assert desk.place("MSFT")["status"] == "FILLED"


def test_another_user_s_orders_do_not_count_towards_it(desk, monkeypatch):
    monkeypatch.setattr(strategy_mandates, "MAX_ORDERS_PER_MINUTE", 1)
    desk.grant()
    desk.grant(deployment_id=desk.start("dep2", VERSION_2))
    desk.place(intent=strategy_mandates.Intent("dep2", AS_OF))
    desk.refused(429, "placed 1 orders in the last minute")
    with desk.make() as db:
        db.execute(sa.text("SET LOCAL session_replication_role = replica"))         # past the append-only trigger
        db.execute(sa.text("UPDATE strategy_mandates SET user_id = 'other' WHERE deployment_id = 'dep2'"))
        db.commit()
    assert desk.place()["status"] == "FILLED"


def test_a_deployment_s_order_is_a_market_order_with_nothing_of_a_client_s(desk):
    desk.grant()
    desk.refused(400, "market orders only", order_type="limit", limit_price=100)
    with desk.make() as db:
        for more, key in (({"key_id": "k" * 8, "signature": "s" * 16}, None), ({"order_id": "o" * 8}, None),
                          ({}, "a_retry_key")):
            with pytest.raises(ValueError, match="no key, envelope or signature of its own"):
                order_entry.submit(db, "u", schemas.OrderRequest(asset="AAPL", side="buy", quantity=1, **more), key,
                                   intent=desk.intent)
    assert desk.orders() == []


def test_no_request_reaches_a_mandate(desk, monkeypatch):
    monkeypatch.setattr(order_security, "ENVIRONMENT", "production")
    mandate_id = desk.grant()

    def get_db():
        with desk.make() as db:
            yield db

    monkeypatch.setitem(main.app.dependency_overrides, main.get_db, get_db)
    http = TestClient(main.app, cookies={"qs_access": auth_service.create_access_token("u", "free")})
    sent = {"asset": "AAPL", "side": "buy", "quantity": 1, "mandate_id": mandate_id, "deployment_id": "dep",
            "as_of": "2026-12-31", "signature_mode": "server_mandate",
            "intent": {"deployment_id": "dep", "as_of": "2026-12-31"}}
    answer = http.post("/api/trading/orders", json=sent, headers={
        "X-CSRF-Token": auth_service.generate_csrf_token(session_id="u"), "Idempotency-Key": "a_retry_key"})
    assert (answer.status_code, answer.json()["detail"]) == (
        403, "production order submission requires a client ML-DSA signature")
    assert desk.orders() == []


# --------------------------------------------------------------------------
# What happens at the same moment
# --------------------------------------------------------------------------

def _waits_for_a_lock(desk, done):
    """Whether a connection of this test waits for a lock before ``done()``."""
    waiting = sa.text("SELECT count(*) FROM pg_stat_activity WHERE application_name = current_setting("
                      "'application_name') AND wait_event_type = 'Lock'")
    with desk.make() as db:
        for _ in range(200):
            if db.execute(waiting).scalar_one():
                return True
            if done():
                return False
            db.rollback()
            time.sleep(0.05)
    return False


def _during(desk, monkeypatch, other):
    """Run ``other`` while an order is between its permission and its commit:
    (whether it had to wait, what it returned, the order)."""
    real, answers, waited = strategy_mandates.security_record, [], []
    thread = threading.Thread(target=lambda: answers.append(other()))

    def paused(*args):
        if not waited:
            waited.append(None)
            thread.start()
            waited[0] = _waits_for_a_lock(desk, lambda: answers)
        return real(*args)

    monkeypatch.setattr(strategy_mandates, "security_record", paused)
    placed = desk.place()
    thread.join(30)
    return waited[0], answers, placed


def _answer(call):
    try:
        return call()
    except HTTPException as refused:
        return refused.status_code, refused.detail


@pytest.mark.parametrize("ends, text", [(Desk.stop, "the deployment was stopped"),
                                        (Desk.revoke, "not signed by an active signing key")])
def test_a_stop_or_a_revocation_waits_for_an_order_being_stored(desk, monkeypatch, ends, text):
    """So once either has been answered, no more orders are placed."""
    desk.grant()
    waited, answers, placed = _during(desk, monkeypatch, lambda: ends(desk))
    assert waited and len(answers) == 1 and placed["status"] == "FILLED"
    desk.refused(403, text, asset="MSFT")


def test_two_orders_do_not_share_the_last_place_of_a_session(desk, monkeypatch):
    desk.grant(dataclasses.replace(LIMITS, max_orders_per_session=1))
    waited, answers, _ = _during(desk, monkeypatch, lambda: _answer(lambda: desk.place("MSFT")))
    assert waited and answers == [(403, "the mandate allows 1 orders in a session")]
    assert desk.orders() == [("AAPL", 10, "FILLED")]


def test_the_same_order_twice_at_once_is_placed_once(desk, monkeypatch):
    desk.grant()
    waited, answers, placed = _during(desk, monkeypatch, lambda: _answer(desk.place))
    assert waited and answers[0]["order_id"] == placed["order_id"]
    assert desk.orders() == [("AAPL", 10, "FILLED")]


def test_a_stop_while_exchange_rates_are_fetched_is_seen(desk, monkeypatch):
    """Taking the rates lets go of every lock, so the permission is asked again."""
    desk.grant(strategy_mandates.Limits("EUR", Decimal(2000), 3))
    monkeypatch.setattr(trading_service, "get_quote", lambda _: (100.0, "EUR"))
    monkeypatch.setattr(fx_rates, "current_sheet", sheet)
    checked = order_entry._check

    def stopped_meanwhile():
        desk.stop()
        return sheet()

    def without_a_sheet(*args):
        found = checked(*args)
        found.rates.sheet = None
        monkeypatch.setattr(fx_rates, "current_sheet", stopped_meanwhile)
        return found

    monkeypatch.setattr(order_entry, "_check", without_a_sheet)
    with pytest.raises(HTTPException) as refused:
        desk.place("SAP.DE", quantity=1)
    assert refused.value.detail == "the deployment was stopped"
    assert desk.orders() == [] and desk.state()[3] == 0


# --------------------------------------------------------------------------
# Granting
# --------------------------------------------------------------------------

@pytest.mark.parametrize("changes, text", [
    ({"currency": "XXX"}, "not a currency an account can hold"),
    ({"max_buy_value": Decimal(0)}, "max_buy_value must be above zero"),
    ({"max_buy_value": Decimal("NaN")}, "max_buy_value must be above zero"),
    ({"max_buy_value": Decimal("Infinity")}, "max_buy_value must be above zero"),
    ({"max_orders_per_session": 0}, "between 1 and 1000"),
    ({"max_orders_per_session": 1001}, "between 1 and 1000")])
def test_a_mandate_without_sensible_limits_is_refused(desk, changes, text):
    with pytest.raises(strategy_mandates.MandateRefused, match=text):
        desk.grant(dataclasses.replace(LIMITS, **changes))


def test_a_mandate_is_signed_now_and_for_at_most_ninety_days(desk):
    for times, text in (({"timestamp": now() - 310}, "clock window"), ({"timestamp": now() + 60}, "clock window"),
                        ({"expires_at": now() - 1}, "in the future"),
                        ({"expires_at": now() + 91 * DAY}, "at most 90 days away")):
        with pytest.raises(strategy_mandates.MandateRefused, match=text):
            desk.grant(**times)
    at = now()
    desk.grant(timestamp=at, expires_at=at + 90 * DAY)


def test_a_mandate_is_for_one_running_canary_deployment(desk):
    desk.start("shadow", VERSION_3, mode="shadow")
    with pytest.raises(strategy_mandates.MandateRefused, match="only a canary deployment that runs"):
        desk.grant(deployment_id="shadow")
    with pytest.raises(strategy_mandates.MandateRefused, match="not that of an active signing key"):
        desk.grant(says=_statement(max_buy_value="1"))
    desk.grant()
    with pytest.raises(strategy_mandates.MandateRefused, match="other limits need a new start"):
        desk.grant(dataclasses.replace(LIMITS, max_buy_value=Decimal(5000)))
    desk.start("dep2", VERSION_2)
    desk.revoke()
    with pytest.raises(strategy_mandates.MandateRefused, match="not that of an active signing key"):
        desk.grant(deployment_id="dep2")
    with desk.make() as db:
        strategy_deployments.stop(db, "u", "dep2")
        db.commit()
    with pytest.raises(strategy_mandates.MandateRefused, match="only a canary deployment that runs"):
        desk.grant(deployment_id="dep2")


# --------------------------------------------------------------------------
# Migration 0037
# --------------------------------------------------------------------------

def test_the_database_keeps_mandates_as_they_were_granted(desk):
    mandate_id = desk.grant()
    desk.place()
    with desk.make() as db:
        for statement in ("UPDATE strategy_mandates SET statement = 'x'", "DELETE FROM strategy_mandates",
                          "TRUNCATE strategy_mandates CASCADE"):
            with pytest.raises(DBAPIError, match="strategy_mandates"):
                db.execute(sa.text(statement))
            db.rollback()
        for changed in ("signature_mode = 'client_mldsa'", "mandate_id = NULL", "mandate_as_of = NULL"):
            with pytest.raises(IntegrityError, match="ck_order_security_records_mandate"):
                db.execute(sa.text(f"UPDATE order_security_records SET {changed}"))
            db.rollback()
    desk.start("dep2", VERSION_2)
    for changes, constraint in (
            ({}, "uq_strategy_mandates_deployment"),
            ({"deployment_id": "none"}, "fk_strategy_mandates_deployment"),
            ({"deployment_id": "dep2"}, "fk_strategy_mandates_deployment"),         # of another version
            ({"deployment_action": "stopped"}, "ck_strategy_mandates_deployment_action"),
            ({"deployment_id": "dep2", "strategy_version_id": VERSION_2, "signer_key_id": "none"},
             "fk_strategy_mandates_signer_key")):
        with pytest.raises(IntegrityError, match=constraint):
            desk.record(_statement(), **changes)
    with desk.make() as db:
        assert [m.id for m in db.query(models.StrategyMandate)] == [mandate_id]


def test_the_database_still_takes_no_deployment_that_places_orders(make_engine):
    desk = SimpleNamespace(make=sessionmaker(bind=make_engine(migrated=True)))
    with pytest.raises(IntegrityError, match="ck_strategy_deployments_fields"):
        Desk.start(desk)


def test_the_downgrade_refuses_once_a_mandate_was_granted(desk):
    from tests.test_paper_settings import step
    engine = desk.make.kw["bind"]
    step(engine, "downgrade", "0036")
    inspector = sa.inspect(engine)
    assert "strategy_mandates" not in inspector.get_table_names()
    assert "mandate_id" not in {c["name"] for c in inspector.get_columns("order_security_records")}
    step(engine, "upgrade", "0037")
    desk.grant()
    with pytest.raises(RuntimeError, match="1 mandates were granted"):
        step(engine, "downgrade", "0036")
