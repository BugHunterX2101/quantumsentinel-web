# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A user with a deployment that places orders, for the tests of its mandate
(test_strategy_mandates.py) and of its orders (test_close_orders.py).

``desk`` writes the deployment without the validation, the approval and the
shadow sessions behind it, which test_canary_start.py covers.

Its closes are the desk's (``Desk.closes``), for the sessions and for what
the API reads itself, and every day is a session whose orders fill the day
after, an hour from now."""
import datetime as dt
import time
from decimal import Decimal

import pytest
import sqlalchemy as sa
from fastapi import HTTPException
from sqlalchemy.orm import sessionmaker

from backend import models, schemas
from backend.crypto import pqc
from backend.services import (close_orders, order_entry, security_service, signing_keys, strategy_deployments,
                              strategy_mandates, trading_service)

VERSION, VERSION_2, VERSION_3 = ("qs-sv-sha256-v1:" + c * 64 for c in "abc")
AS_OF = dt.date(2026, 12, 31)
# Twenty shares at the top of the collar around 100. Every order here is a quarter of what its session recorded.
SCALE = Decimal("0.25")
LIMITS = strategy_mandates.Limits("USD", Decimal(2200), 3, SCALE, "USD", Decimal(1))
CAPITAL = 100_000.0
DAY = 86400
SYMBOLS = ("AAPL", "MSFT", "NVDA", "TSLA", "BTC-USD", "SAP.DE")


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
        self.closes = {}                        # by day, of every symbol; 100 on any other
        self.unit = "USD"
        self.due = dt.datetime.fromtimestamp(now() + 3600, dt.timezone.utc)     # of any order placed now

    def close(self, day):
        return self.closes.get(day, 100.0)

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
              deployment_id=None, allowed=None):
        """``says`` is what is signed in place of the mandate. ``allowed`` is
        by default an account that allows SCALE and no more."""
        timestamp = now() if timestamp is None else timestamp
        expires_at = timestamp + 30 * DAY if expires_at is None else expires_at
        with self.make() as db:
            deployment = db.get(models.StrategyDeployment, deployment_id or self.deployment_id)
            text = says or strategy_mandates.statement("u", deployment.id, deployment.strategy_version_id, limits,
                                                       timestamp, expires_at)
            allowed = allowed or strategy_mandates.Allowance(
                deployment.strategy_version_id, limits.price_unit, CAPITAL, "USD", Decimal(1), Decimal(100_000), SCALE)
            row = strategy_mandates.grant(db, deployment, limits, allowed, timestamp, expires_at,
                                          key_id or self.key_id, self.sign(text, private))
            db.commit()
            return row.id

    def before_canaries(self):
        """The desk's database back at migration 0039, when no release could
        start a canary, with the deployment kept. Returns its engine."""
        from tests.test_paper_settings import step
        engine, mode = self.make.kw["bind"], "UPDATE strategy_deployments SET mode = '{}'"
        past = "SET LOCAL session_replication_role = replica"       # the rows cannot change
        with engine.begin() as conn:
            conn.execute(sa.text(past))
            conn.execute(sa.text(mode.format("shadow")))
        step(engine, "downgrade", "0039")
        with engine.begin() as conn:
            conn.execute(sa.text("ALTER TABLE strategy_deployments DROP CONSTRAINT ck_strategy_deployments_fields"))
            conn.execute(sa.text(past))
            conn.execute(sa.text(mode.format("canary")))
        return engine

    def record(self, text, **changes):
        """A mandate row with ``text`` signed by the user, past ``grant``."""
        with self.make() as db:
            row = {"deployment_id": self.deployment_id, "user_id": "u", "strategy_version_id": VERSION,
                   "deployment_action": "started", "statement": text, "signer_key_id": self.key_id,
                   "signature": self.sign(text),
                   "expires_at": dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=30), **changes}
            db.add(models.StrategyMandate(**row))
            db.commit()

    def session(self, intent):
        """``intent``'s session, unless it is there, on the closes of its day."""
        with self.make() as db:
            db.execute(sa.text("SET LOCAL session_replication_role = replica"))     # past the rows behind it
            sessions = db.query(models.ShadowSession).filter_by(deployment_id=intent.deployment_id)
            if not sessions.filter_by(as_of=intent.as_of).count():
                before = sessions.order_by(models.ShadowSession.seq.desc()).first()
                db.add(models.ShadowSession(
                    deployment_id=intent.deployment_id, user_id="u", strategy_version_id=VERSION,
                    seq=before.seq + 1 if before else 1, follows=before and before.seq,
                    previous_as_of=before and before.as_of, as_of=intent.as_of, engine_version="2", end_state={"positions": []},
                    dataset_ids=["d"], bars_sha256="0" * 64, job_id="j", markets=["US"], labels=[],
                    provenance={"symbols": [{"symbol": s, "close": self.close(intent.as_of)} for s in SYMBOLS]},
                    risk={}, late=False, write_txid=1,
                    deadline_at=dt.datetime.fromtimestamp(now() + DAY, dt.timezone.utc)))
            db.commit()

    def intends(self, asset="AAPL", side="buy", quantity=10, intent=None):
        """``intent``'s session, with an order that is this one at SCALE, unless it has one for ``asset``."""
        quantity /= float(SCALE)
        intent = intent or self.intent
        self.session(intent)
        with self.make() as db:
            db.execute(sa.text("SET LOCAL session_replication_role = replica"))
            if not db.query(models.ShadowOrder).filter_by(deployment_id=intent.deployment_id, as_of=intent.as_of,
                                                          symbol=asset).count():
                db.add(models.ShadowOrder(deployment_id=intent.deployment_id, as_of=intent.as_of, symbol=asset,
                                          quantity=quantity if side == "buy" else -quantity,
                                          reference_close=self.close(intent.as_of), write_txid=1))
            db.commit()

    def place(self, asset="AAPL", side="buy", quantity=10, user_id="u", intent=None, intended=True, **more):
        """Place an order, one its session intended unless ``intended`` says otherwise."""
        if intended:
            self.intends(asset, side, quantity, intent)
        with self.make() as db:
            return order_entry.submit(db, user_id, schemas.OrderRequest(asset=asset, side=side, quantity=quantity,
                                                                        **more), intent=intent or self.intent)

    def falls_due(self, ago=1):
        """The close every open order is for was ``ago`` seconds ago."""
        with self.make() as db:
            db.execute(sa.update(models.Trade).where(models.Trade.status == "ACCEPTED").values(
                due_at=sa.func.clock_timestamp() - dt.timedelta(seconds=ago)))
            db.commit()

    def sweep(self, redis_client=None):
        """What one sweep did: (asset, status, reason) of each order it ended or booked."""
        with self.make() as db:
            return [(t.asset, outcome.status, outcome.reason)
                    for t, outcome in close_orders.execute(db, redis_client) + close_orders.book(db)]

    def fills(self):
        """The close of every open order comes, and the next session of its deployment."""
        self.falls_due()
        ended = self.sweep()
        with self.make() as db:
            open_orders = db.execute(sa.select(models.StrategyMandate.deployment_id, models.Trade.fill_session).join(
                models.OrderSecurityRecord, models.OrderSecurityRecord.mandate_id == models.StrategyMandate.id).join(
                models.Trade, models.Trade.id == models.OrderSecurityRecord.trade_id).where(
                models.Trade.status == "ACCEPTED").distinct()).all()
        for deployment_id, day in open_orders:
            self.session(strategy_mandates.Intent(deployment_id, day))
        return ended + self.sweep()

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
    monkeypatch.setattr(close_orders, "_retry_at", {})
    engine = make_engine(migrated=True)
    desk = Desk(engine)

    def read(_symbol, first, last):
        days = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
        return close_orders._Bars("US", desk.unit, {day: desk.close(day) for day in days})

    monkeypatch.setattr(close_orders, "_read", read)
    monkeypatch.setattr(close_orders, "_schedule", lambda _markets, _market, as_of: (
        as_of + dt.timedelta(days=1), desk.due, desk.due + dt.timedelta(days=1)))
    return desk
