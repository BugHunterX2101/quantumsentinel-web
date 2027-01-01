# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Placing the orders a canary's sessions intend (services/canary_orders.py,
migration 0039), and what the API says became of them.

What an order has to satisfy is in test_strategy_mandates.py, and when and at
what it fills in test_close_orders.py."""
import dataclasses
import datetime as dt
import logging

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from backend import main, models
from backend.services import auth_service, canary_orders, order_entry, shadow_scheduler, strategy_mandates
from mandate_helpers import AS_OF, LIMITS, VERSION_2, VERSION_3, desk, now  # noqa: F401

NEXT = AS_OF + dt.timedelta(days=1)


def _intent(day, deployment_id="dep"):
    return strategy_mandates.Intent(deployment_id, day)


def _place(desk, redis_client=None):
    with desk.make() as db:
        return canary_orders.place(db, redis_client)


def _report(desk, deployment_id="dep", **more):
    with desk.make() as db:
        return canary_orders.report(db, db.get(models.StrategyDeployment, deployment_id), **more)["sessions"]


def _said(desk, **more):
    """{day: {symbol: (status of its order, reason)}}"""
    return {day["as_of"]: {o["symbol"]: (o["order"] and o["order"]["status"], o["reason"]) for o in day["orders"]}
            for day in _report(desk, **more)}


def _later(desk):
    """The pause after a refusal is over."""
    with desk.make() as db:
        db.execute(sa.update(models.CanaryRefusal).values(
            tried_at=models.CanaryRefusal.tried_at - canary_orders.RETRY))
        db.commit()


def _refusals(desk):
    with desk.make() as db:
        return sorted((r.symbol, r.reason, r.final) for r in db.query(models.CanaryRefusal))


# --------------------------------------------------------------------------
# What is placed
# --------------------------------------------------------------------------

def test_a_session_s_orders_are_placed_once_at_the_mandate_s_scale(desk):
    mandate_id = desk.grant()
    desk.intends("AAPL", quantity=10)
    desk.intends("MSFT", quantity=5)
    assert _place(desk) == 2
    assert desk.orders() == [("AAPL", 10, "ACCEPTED"), ("MSFT", 5, "ACCEPTED")]      # the session's 40 and 20
    with desk.make() as db:
        assert {(r.mandate_id, r.mandate_as_of) for r in db.query(models.OrderSecurityRecord)} == {(mandate_id, AS_OF)}
    assert _place(desk) == 0
    assert len(desk.orders()) == 2 and _refusals(desk) == []


@pytest.mark.parametrize("case", ["shadow", "stopped", "no mandate", "no session", "no orders"])
def test_a_deployment_that_is_to_place_nothing_places_nothing(desk, case):
    if case == "shadow":        # although it has a mandate
        desk.grant()
        with desk.make() as db:
            db.execute(sa.text("SET LOCAL session_replication_role = replica"))
            db.execute(sa.text("UPDATE strategy_deployments SET mode = 'shadow'"))
            db.commit()
    elif case != "no mandate":
        desk.grant()
    if case == "no orders":
        desk.session(desk.intent)
    elif case != "no session":
        desk.intends()
    if case == "stopped":
        desk.stop()
    assert _place(desk) == 0
    assert desk.orders() == []


def test_only_the_latest_session_s_orders_are_placed(desk):
    desk.grant()
    desk.intends("AAPL")
    desk.intends("MSFT", intent=_intent(NEXT))
    assert _place(desk) == 1
    assert desk.orders() == [("MSFT", 10, "ACCEPTED")]
    assert _said(desk) == {NEXT.isoformat(): {"MSFT": ("ACCEPTED", None)},
                           AS_OF.isoformat(): {"AAPL": (None, canary_orders.NO_ATTEMPT)}}


def test_sales_go_first(desk):
    desk.grant(dataclasses.replace(LIMITS, max_orders_per_session=1))
    desk.place("TSLA", quantity=10)
    desk.fills()
    desk.intends("AAPL", intent=_intent(NEXT))
    desk.intends("TSLA", "sell", 10, _intent(NEXT))
    assert _place(desk) == 1
    assert _said(desk)[NEXT.isoformat()] == {"TSLA": ("ACCEPTED", None),
                                             "AAPL": (None, "the mandate allows 1 orders in a session")}


def test_a_sale_waits_for_the_order_before_it_in_its_symbol_and_nothing_else_does(desk):
    """What there is to sell is known only then. An order whose close nobody
    can confirm stays open for a whole session."""
    desk.grant()
    desk.place("TSLA", quantity=2, intent=_intent(AS_OF - dt.timedelta(days=1)))
    desk.fills()
    desk.intends("AAPL", quantity=10)
    desk.intends("NVDA", quantity=1)
    assert _place(desk) == 2
    desk.intends("AAPL", "sell", 10, _intent(NEXT))
    desk.intends("TSLA", "sell", 2, _intent(NEXT))
    desk.intends("NVDA", quantity=1, intent=_intent(NEXT))
    assert _place(desk) == 2
    assert _said(desk, limit=1) == {NEXT.isoformat(): {
        "AAPL": (None, None), "NVDA": ("ACCEPTED", None), "TSLA": ("ACCEPTED", None)}}
    assert _refusals(desk) == []        # AAPL's sale was not even tried
    with desk.make() as db:             # only its own earlier order falls due
        db.execute(sa.update(models.Trade).where(models.Trade.asset == "AAPL").values(
            due_at=sa.func.clock_timestamp() - dt.timedelta(seconds=1)))
        db.commit()
    assert [(asset, status) for asset, status, _ in desk.sweep()] == [("AAPL", "FILLED")]
    assert _place(desk) == 1
    assert [o for o in desk.orders() if o[0] == "AAPL"] == [("AAPL", 10, "ACCEPTED"), ("AAPL", 10, "FILLED")]


def test_a_person_s_open_order_holds_up_nothing(desk):
    desk.grant()
    with desk.make() as db:
        order_entry.submit(db, "u", main.schemas.OrderRequest(asset="AAPL", side="buy", quantity=1,
                                                              order_type="limit", limit_price=50))
    desk.intends("MSFT", intent=_intent(NEXT))
    assert _place(desk) == 1


# --------------------------------------------------------------------------
# What is not
# --------------------------------------------------------------------------

def test_a_sale_is_of_no_more_than_the_deployment_holds(desk, monkeypatch):
    """Its session sells a holding that it built in part with a buy refused here."""
    desk.grant()
    desk.place("AAPL", quantity=10)
    desk.fills()
    desk.intends("AAPL", "sell", 15, _intent(NEXT))
    desk.intends("MSFT", "sell", 5, _intent(NEXT))
    assert _place(desk) == 1
    assert ("AAPL", 10, "ACCEPTED") in desk.orders()
    assert _refusals(desk) == [("MSFT", "the deployment holds none to sell", True)]
    _later(desk)
    monkeypatch.setattr(canary_orders, "_request", lambda *_: pytest.fail("it was tried again"))
    assert _place(desk) == 0
    (day, *_) = _report(desk)
    assert [(o["symbol"], o["side"], o["quantity"], o["order"] and o["order"]["quantity"]) for o in day["orders"]] == [
        ("AAPL", "sell", 15, 10), ("MSFT", "sell", 5, None)]


@pytest.mark.parametrize("quantity,reason", [
    (1e-10, "it is too small at the mandate's scale"),
    (1_500_000, "1500000 is more than one order may be for"),
])
def test_an_order_no_one_can_place_is_not_tried_again(desk, quantity, reason):
    desk.grant()
    desk.intends("BTC-USD", quantity=quantity)
    desk.intends("MSFT")
    assert _place(desk) == 1
    assert _refusals(desk) == [("BTC-USD", reason, True)]


def test_a_refused_order_is_tried_again_after_a_pause(desk, monkeypatch):
    desk.grant()
    desk.intends("AAPL")
    with monkeypatch.context() as patch:
        patch.setattr(strategy_mandates, "_halted", lambda *_: True)
        assert _place(desk) == 0
    assert _said(desk) == {AS_OF.isoformat(): {"AAPL": (None, strategy_mandates.HALTED)}}
    assert _place(desk) == 0        # the switch is cleared, and the pause is not over
    _later(desk)
    assert _place(desk) == 1
    assert _said(desk) == {AS_OF.isoformat(): {"AAPL": ("ACCEPTED", None)}}


def test_the_last_reason_is_kept(desk, monkeypatch):
    desk.grant()
    desk.intends("AAPL")
    for reason in ("first", "second"):
        def refuse(*_, reason=reason):
            raise main.HTTPException(403, reason)
        monkeypatch.setattr(strategy_mandates, "permit", refuse)
        _place(desk)
        assert _refusals(desk) == [("AAPL", reason, False)]
        _place(desk)        # too early: no attempt
        _later(desk)


def test_once_its_close_has_passed_an_order_is_left_and_why_it_was_refused_stays(desk, monkeypatch):
    desk.grant()
    desk.intends("AAPL")
    monkeypatch.setattr(strategy_mandates, "_halted", lambda *_: True)
    _place(desk)
    desk.due = dt.datetime.fromtimestamp(now() - 1, dt.timezone.utc)
    desk.intends("MSFT")
    _later(desk)
    assert _place(desk) == 0
    assert _refusals(desk) == [
        ("AAPL", strategy_mandates.HALTED, True),
        ("MSFT", f"the close this order is for has passed ({desk.due.isoformat()})", True)]


def test_an_error_in_one_order_holds_up_no_other(desk, monkeypatch, caplog):
    desk.grant()
    desk.intends("AAPL")
    desk.intends("MSFT")
    submit = order_entry.submit

    def fails(db, user_id, req, **more):
        if req.asset == "AAPL":
            db.execute(sa.text("SELECT 1/0"))
        return submit(db, user_id, req, **more)

    with monkeypatch.context() as patch, caplog.at_level(logging.ERROR, logger=canary_orders.__name__):
        patch.setattr(order_entry, "submit", fails)
        assert _place(desk) == 1
    assert [r.getMessage() for r in caplog.records] == [
        "placing the order of deployment dep for 2026-12-31 in AAPL failed"]
    assert _refusals(desk) == [("AAPL", "the server could not place it", False)]
    _later(desk)
    assert _place(desk) == 1


def test_an_error_in_one_deployment_holds_up_no_other(desk, monkeypatch, caplog):
    desk.grant()
    desk.grant(deployment_id=desk.start("dep2", VERSION_2))
    desk.intends("AAPL")
    desk.intends("MSFT", intent=_intent(AS_OF, "dep2"))
    latest = canary_orders.shadow_runs._latest

    def fails(db, deployment_id):
        if deployment_id == "dep":
            db.execute(sa.text("SELECT 1/0"))
        return latest(db, deployment_id)

    monkeypatch.setattr(canary_orders.shadow_runs, "_latest", fails)
    with caplog.at_level(logging.ERROR, logger=canary_orders.__name__):
        assert _place(desk) == 1
    assert [r.getMessage() for r in caplog.records] == ["placing the orders of deployment dep failed"]
    assert desk.orders() == [("MSFT", 10, "ACCEPTED")]


def test_what_the_limit_a_minute_refuses_goes_out_later_and_is_no_refusal(desk, monkeypatch):
    desk.grant()
    desk.intends("AAPL", quantity=1)
    desk.intends("MSFT", quantity=1)
    desk.intends("NVDA", quantity=1)
    monkeypatch.setattr(strategy_mandates, "MAX_ORDERS_PER_MINUTE", 1)
    assert _place(desk) == 1
    assert _refusals(desk) == []
    monkeypatch.setattr(strategy_mandates, "MAX_ORDERS_PER_MINUTE", 30)
    assert _place(desk) == 2


def test_orders_that_are_refused_again_and_again_keep_no_other_waiting(desk, monkeypatch):
    """However little time there is, in their own deployment or in the next."""
    desk.grant()
    desk.grant(deployment_id=desk.start("dep2", VERSION_2))
    for symbol in ("AAPL", "MSFT"):
        desk.intends(symbol)
    desk.intends("NVDA", intent=_intent(AS_OF, "dep2"))
    submit, tried, clock = order_entry.submit, [], [0.0]

    def slow(db, user_id, req, **more):
        tried.append(req.asset)
        clock[0] += canary_orders.SEND_SECONDS / 2 + 1      # more than a deployment's half
        if req.asset == "AAPL":
            raise main.HTTPException(403, "no")
        return submit(db, user_id, req, **more)

    monkeypatch.setattr(order_entry, "submit", slow)
    monkeypatch.setattr(canary_orders.time, "monotonic", lambda: clock[0])
    assert _place(desk) == 1
    assert tried == ["AAPL", "NVDA"]
    _later(desk)
    assert _place(desk) == 1
    assert tried == ["AAPL", "NVDA", "MSFT"]


def test_one_round_starts_no_order_once_its_time_is_up(desk, monkeypatch):
    desk.grant()
    desk.intends("AAPL", quantity=1)
    desk.intends("MSFT", quantity=1)
    clock = iter([0, 0, 1, canary_orders.SEND_SECONDS + 1])
    with monkeypatch.context() as patch:
        patch.setattr(canary_orders.time, "monotonic", lambda: next(clock))
        assert _place(desk) == 1
    assert _place(desk) == 1


def test_a_revoked_key_s_mandate_places_nothing_and_says_so(desk):
    desk.grant()
    desk.intends("AAPL")
    desk.revoke()
    assert _place(desk) == 0
    ((symbol, reason, final),) = _refusals(desk)
    assert symbol == "AAPL" and "key" in reason and not final


# --------------------------------------------------------------------------
# What became of them
# --------------------------------------------------------------------------

def test_the_report_says_why_an_order_ended_unfilled(desk, monkeypatch):
    desk.grant()
    desk.intends("AAPL")
    desk.intends("MSFT")
    _place(desk)
    with desk.make() as db:
        db.execute(sa.update(models.Trade).where(models.Trade.asset == "AAPL").values(
            due_at=sa.func.clock_timestamp() - dt.timedelta(hours=1)))
        db.commit()
    monkeypatch.setattr(main, "engine", desk.make.kw["bind"])
    monkeypatch.setattr(main, "SessionLocal", desk.make)
    monkeypatch.setattr(main, "_redis_client", None)
    assert main.sweep_open_orders_once() == 1
    reason = "the server did not run at the close this order was for"
    assert _said(desk) == {AS_OF.isoformat(): {"AAPL": ("EXPIRED", reason), "MSFT": ("ACCEPTED", None)}}


def test_the_report_is_of_the_last_sessions_newest_first(desk):
    desk.grant()
    for days in range(3):
        desk.intends("AAPL", intent=_intent(AS_OF + dt.timedelta(days=days)))
    assert [day["as_of"] for day in _report(desk, limit=2)] == ["2027-01-02", "2027-01-01"]
    assert all(len(day["orders"]) == 1 for day in _report(desk, limit=2))


def test_what_it_holds_is_shown_next_to_its_book(desk):
    """A sale that missed its close is not made good, and has to be seen."""
    desk.grant()
    desk.place("AAPL", quantity=10)
    desk.place("TSLA", quantity=2)
    desk.fills()
    desk.place("TSLA", quantity=1, intent=_intent(NEXT))        # open: not held yet
    with desk.make() as db:
        db.execute(sa.text("SET LOCAL session_replication_role = replica"))
        session = canary_orders.shadow_runs._latest(db, "dep")
        session.end_state = {"positions": [["AAPL", 0.0], ["MSFT", 20.0], ["TSLA", 8.0]]}
        db.commit()
        said = canary_orders.report(db, db.get(models.StrategyDeployment, "dep"))
    assert said["holdings"] == [{"symbol": "AAPL", "quantity": 10, "in_book": 0},
                                {"symbol": "MSFT", "quantity": 0, "in_book": 5},
                                {"symbol": "TSLA", "quantity": 2, "in_book": 2}]


def test_the_report_of_another_deployment_s_mandate_is_its_own(desk):
    desk.grant()
    desk.grant(deployment_id=desk.start("dep2", VERSION_2))
    desk.intends("AAPL", quantity=10)
    desk.intends("AAPL", quantity=4, intent=_intent(AS_OF, "dep2"))
    assert _place(desk) == 2
    for deployment_id, quantity in (("dep", 10), ("dep2", 4)):
        ((order,),) = [day["orders"] for day in _report(desk, deployment_id)]
        assert order["order"]["quantity"] == order["quantity"] == quantity
    assert _report(desk, desk.start("dep3", VERSION_3)) == []       # it has no mandate


def test_only_its_owner_reads_what_became_of_a_deployment_s_orders(desk, monkeypatch):
    desk.grant()
    desk.intends("AAPL")
    _place(desk)

    def get_db():
        with desk.make() as db:
            yield db

    monkeypatch.setitem(main.app.dependency_overrides, main.get_db, get_db)
    url = "/api/research/strategy-deployments/dep/orders"
    mine, other = (TestClient(main.app, cookies={"qs_access": auth_service.create_access_token(user_id, "free")})
                   for user_id in ("u", "other"))
    (day,) = mine.get(url).json()["sessions"]
    assert day["as_of"] == "2026-12-31" and day["orders"][0]["order"]["status"] == "ACCEPTED"
    assert other.get(url).status_code == 404
    assert TestClient(main.app).get(url).status_code == 401
    assert mine.get(url + "?limit=101").status_code == 422


def test_the_scheduler_places_them(desk, monkeypatch):
    """With the app's own Redis, so that it sees every kill switch."""
    desk.grant()
    desk.intends("AAPL")
    seen, redis = [], object()
    monkeypatch.setattr(main, "engine", desk.make.kw["bind"])
    monkeypatch.setattr(main, "SessionLocal", desk.make)
    monkeypatch.setattr(main, "_redis_client", redis)
    monkeypatch.setattr(strategy_mandates, "_halted", lambda *args: seen.append(args[-1]))
    monkeypatch.setattr(shadow_scheduler, "schedule_once", lambda _: 7)
    assert main.schedule_shadow_sessions_once() == 7
    assert desk.orders() == [("AAPL", 10, "ACCEPTED")]
    assert seen and all(client is redis for client in seen)


def test_the_release_before_runs_without_the_reasons(desk):
    from tests.test_paper_settings import step
    desk.grant()
    desk.intends("AAPL")
    desk.revoke()
    _place(desk)
    assert len(_refusals(desk)) == 1
    engine = desk.before_canaries()
    step(engine, "downgrade", "0038")
    assert "canary_refusals" not in sa.inspect(engine).get_table_names()
    step(engine, "upgrade", "0039")
    assert _refusals(desk) == []
