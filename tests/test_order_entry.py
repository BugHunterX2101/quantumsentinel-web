# Additional terms under AGPL-3.0 section 7: see NOTICE
"""services/order_entry.submit: the one way an order is placed, for the routes
and for a server-side caller. What it checks and how it fills is tested
through the routes (test_paper_account.py, test_order_security.py); here, that
it needs no request, and that both routes hand it what they hold."""
import pytest
from fastapi import HTTPException
from sqlalchemy.orm import sessionmaker

from backend import main, models, schemas
from backend.services import order_entry, order_security, trading_service


@pytest.fixture
def db(make_engine, monkeypatch):
    monkeypatch.setattr(trading_service, "get_last_price", lambda _: 100.0)
    session = sessionmaker(bind=make_engine())()
    yield session
    session.close()


@pytest.fixture
def user(db):
    row = models.User(email="entry@example.com", password_hash="x")
    db.add(row)
    db.commit()
    return row


def _order(**fields):
    return schemas.OrderRequest(**{"asset": "AAPL", "side": "buy", "quantity": 10, "order_type": "market", **fields})


def _sdk_key(db, user):
    key = models.ApiKey(user_id=user.id, name="trade", key_prefix="qs_test", key_hash="hash", scopes=["trade"])
    db.add(key)
    db.commit()
    return key


def test_a_server_side_caller_places_an_order_with_a_user_id(db, user):
    placed = order_entry.submit(db, user.id, _order(), "server_side_12345")
    assert (placed["status"], placed["filled_price"]) == ("FILLED", 100.0)
    trade = db.get(models.Trade, placed["order_id"])
    assert trade.user_id == user.id
    assert db.query(models.OrderSecurityRecord).one().trade_id == trade.id
    assert db.query(models.AuditLog).filter_by(user_id=user.id, action="ORDER_FILLED").count() == 1
    assert order_entry.submit(db, user.id, _order(), "server_side_12345") == placed     # a retry is the same order
    assert main.place_order(_order(), user, db, "server_side_12345") == placed          # through the route too


def test_both_routes_hand_over_the_apps_redis_client(db, user, monkeypatch):
    """Without it a kill switch that another process set would not stop the order."""
    app_redis, seen = object(), []

    def gate(**order):
        seen.append(order["redis_client"])
        raise HTTPException(423, "trading kill switch is active")

    monkeypatch.setattr(main, "_redis_client", app_redis)
    monkeypatch.setattr(order_security, "assert_risk_gate", gate)
    for place in (lambda: main.place_order(_order(), user, db, None),
                  lambda: main.sdk_order(_order(), _sdk_key(db, user), db, None)):
        with pytest.raises(HTTPException) as refused:
            place()
        assert refused.value.status_code == 423
    assert seen == [app_redis, app_redis]
    assert db.query(models.Trade).count() == 0
