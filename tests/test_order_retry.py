# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The same order sent again under the same Idempotency-Key, above all after
the process that placed it first ended somewhere on the way."""
import datetime as dt
import threading
import time
import uuid

import pytest
from fastapi import HTTPException
from sqlalchemy.orm import sessionmaker

from backend import main, models, schemas
from backend.services import order_entry, order_security, paper_broker, trading_service

KEY = "the_same_key_again"


class Ended(BaseException):
    """The process ends here. Not an ``Exception``: nothing gets to clean up."""


@pytest.fixture
def db(make_engine):
    session = sessionmaker(bind=make_engine())()
    yield session
    session.rollback()
    assert paper_broker.ledger_mismatches(session) == []
    session.close()


@pytest.fixture
def user(db, monkeypatch):
    monkeypatch.setattr(trading_service, "get_last_price", lambda _asset: 100.0)
    u = models.User(email="again@example.com", password_hash="x")
    db.add(u)
    db.commit()
    return u


def send(db, user, key=KEY, **fields):
    request = schemas.OrderRequest(**{"asset": "AAPL", "side": "buy", "quantity": 10, "order_type": "market", **fields})
    return main.place_order(request, user, db, key)


def ends_in(monkeypatch, db, user, module, name, **fields):
    def ended(*_args, **_kwargs):
        raise Ended
    with monkeypatch.context() as patch:
        patch.setattr(module, name, ended)
        with pytest.raises(Ended):
            send(db, user, **fields)
    db.rollback()       # what PostgreSQL does when the connection is gone


def no_market(monkeypatch):
    monkeypatch.setattr(trading_service, "get_last_price", lambda _asset: pytest.fail("it was checked as a new order"))


def envelope(order_id=None):
    now = int(time.time())
    return {"order_id": order_id or str(uuid.uuid4()), "timestamp": now, "expires_at": now + 120, "nonce": uuid.uuid4().hex}


def refusal(*args, **fields):
    with pytest.raises(HTTPException) as refused:
        send(*args, **fields)
    return refused.value.status_code, refused.value.detail


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("module, name", [(paper_broker, "try_reserve"), (models, "OrderSecurityRecord")])
def test_ended_before_the_order_was_stored_it_is_placed_now(db, user, monkeypatch, module, name, signed):
    fields = envelope() if signed else {}
    ends_in(monkeypatch, db, user, module, name, **fields)
    assert db.query(models.Trade).count() == 0
    placed = send(db, user, **fields)
    assert placed["status"] == "FILLED"
    assert send(db, user, **fields) == placed
    assert [t.id for t in db.query(models.Trade)] == [placed["order_id"]]


@pytest.mark.parametrize("fields, status", [
    ({}, "FILLED"), ({"order_type": "limit", "limit_price": 90.0}, "ACCEPTED"),
    ({"order_type": "limit", "limit_price": 90.0, "time_in_force": "ioc"}, "EXPIRED"),
])
def test_ended_before_it_answered_the_order_is_the_answer(db, user, monkeypatch, fields, status):
    ends_in(monkeypatch, db, user, order_security, "complete_idempotency", **fields)
    trade = db.query(models.Trade).one()
    no_market(monkeypatch)
    again = send(db, user, **fields)
    assert (again["order_id"], again["status"]) == (trade.id, status)
    assert send(db, user, **fields) == again
    assert refusal(db, user, **{**fields, "quantity": 11}) == (409, "Idempotency-Key was already used with different payload")
    assert db.query(models.Trade).count() == 1


def test_ended_while_it_was_filled_it_is_in_progress_until_the_sweep_rejects_it(db, user, monkeypatch):
    ends_in(monkeypatch, db, user, paper_broker, "fill_order")
    no_market(monkeypatch)
    assert refusal(db, user) == (409, "an order with this Idempotency-Key is in progress")
    trade = db.query(models.Trade).one()
    assert trade.status == "PENDING"
    trade.submitted_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=6)
    db.commit()
    monkeypatch.setattr(main, "SessionLocal", lambda: db)
    monkeypatch.setattr(db, "close", lambda: None)
    assert main.sweep_open_orders_once() == 1
    again = send(db, user)
    assert (again["order_id"], again["status"], again["filled_price"]) == (trade.id, "REJECTED", None)


@pytest.mark.parametrize("side, held", [("buy", 0), ("sell", 40)])
@pytest.mark.parametrize("signed", [False, True])
def test_the_same_request_many_times_at_once_is_one_order(make_engine, monkeypatch, signed, side, held):
    Session = sessionmaker(bind=make_engine())
    monkeypatch.setattr(trading_service, "get_last_price", lambda _asset: 100.0)
    with Session() as db:
        user = models.User(email="at-once@example.com", password_hash="x")
        db.add(user)
        db.commit()
        if held:
            send(db, user, key=None, quantity=held)
        user_id = user.id
    fields = {"side": side, **(envelope() if signed else {})}
    answers, together = [], threading.Barrier(8)
    store = order_entry.order_security.verify_or_attest

    def signed_together(*args):
        """Every one of them has found the key unused by now."""
        done = store(*args)
        together.wait(30)
        return done

    monkeypatch.setattr(order_security, "verify_or_attest", signed_together)

    def one():
        with Session() as session:
            try:
                answers.append(send(session, session.get(models.User, user_id), **fields)["order_id"])
            except HTTPException as exc:
                answers.append((exc.status_code, exc.detail))
            except Exception as exc:
                answers.append(repr(exc))

    threads = [threading.Thread(target=one, daemon=True) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    with Session() as db:
        placed = db.query(models.Trade).filter_by(side=side).one()
        assert placed.status == "FILLED"
        assert len(answers) == 8 and placed.id in answers
        assert set(answers) <= {placed.id, (409, "an order with this Idempotency-Key is in progress")}
        assert paper_broker.ledger_mismatches(db) == []


def test_the_first_answer_is_repeated_whatever_became_of_the_order(db, user, monkeypatch):
    resting = {"order_type": "limit", "limit_price": 90.0}
    placed = send(db, user, **resting)
    assert placed["status"] == "ACCEPTED"
    paper_broker.close_order(db, db.get(models.Trade, placed["order_id"]), "CANCELED")
    # The release before gave a key's record an id of its own.
    db.query(models.IdempotencyRecord).filter_by(user_id=user.id, idempotency_key=KEY).update({"id": str(uuid.uuid4())})
    db.commit()
    no_market(monkeypatch)
    assert send(db, user, **resting) == placed


@pytest.mark.parametrize("signed", [False, True])
def test_placed_by_another_request_while_this_one_was_checked(db, user, monkeypatch, signed):
    fields, first = envelope() if signed else {}, []
    attest = order_security.verify_or_attest

    def overtaken(*args):
        if not first:
            first.append(None)
            with sessionmaker(bind=db.get_bind())() as other:
                first[0] = send(other, other.get(models.User, user.id), **fields)
        return attest(*args)

    monkeypatch.setattr(order_security, "verify_or_attest", overtaken)
    answer = send(db, user, **fields)
    assert answer["status"] == "FILLED" and answer == first[0]
    assert db.query(models.Trade).count() == 1


def test_an_order_id_used_under_another_key_places_nothing_and_uses_up_no_key(db, user):
    fields = envelope()
    placed = send(db, user, **fields)
    assert refusal(db, user, key="another_key_1", **fields) == (409, "order_id was already used")
    plain = envelope()
    send(db, user, key=None, **plain)
    assert refusal(db, user, key="another_key_1", **plain) == (409, "order_id was already used")
    assert db.query(models.Trade).count() == 2
    assert [r.idempotency_key for r in db.query(models.IdempotencyRecord)] == [KEY]
    assert send(db, user, key="another_key_1")["order_id"] != placed["order_id"]


def test_a_key_the_release_before_left_behind_still_says_in_progress(db, user):
    """Nothing says which order it was for, or whether that was filled."""
    request = schemas.OrderRequest(asset="AAPL", side="buy", quantity=10)
    db.add(models.IdempotencyRecord(user_id=user.id, idempotency_key=KEY, request_hash=order_security.request_hash(
        request.model_dump(exclude={"signature"}))))
    db.commit()
    assert refusal(db, user) == (409, "an order with this Idempotency-Key is in progress")
    assert db.query(models.Trade).count() == 0
