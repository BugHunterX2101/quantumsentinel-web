# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Orders that fill at a later close (services/close_orders.py, migration
0038): what deployments place. What a mandate allows is in
test_strategy_mandates.py."""
import dataclasses
import datetime as dt
import threading
from decimal import Decimal
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError

from backend import main, models, schemas
from backend.services import (close_orders, dataset_providers, fx_rates, market_data, order_entry, order_security,
                              paper_broker, strategy_mandates, trading_service)
from currency_helpers import sheet
from mandate_helpers import AS_OF, LIMITS, VERSION_2, Desk, desk  # noqa: F401

READ, SCHEDULE = close_orders._read, close_orders._schedule        # the real ones: ``desk`` replaces them
NEXT = AS_OF + dt.timedelta(days=1)
TOMORROW = strategy_mandates.Intent("dep", NEXT)
DOLLAR = 1_000_000


def _cash(desk):
    """(cash, reserved), in dollars."""
    with desk.make() as db:
        row = db.query(models.PaperBalance).filter_by(user_id="u", currency="USD").one()
        return row.cash_micros / DOLLAR, row.reserved_micros / DOLLAR


def _executed(desk):
    with desk.make() as db:
        return [t.executed_at is not None for t in db.query(models.Trade).order_by(models.Trade.asset)]


def _book_by(desk, hours):
    with desk.make() as db:
        db.execute(sa.update(models.Trade).values(
            book_by=sa.func.clock_timestamp() + dt.timedelta(hours=hours)))
        db.commit()


def _due_ago(desk, asset, seconds):
    with desk.make() as db:
        db.execute(sa.update(models.Trade).where(models.Trade.asset == asset).values(
            due_at=sa.func.clock_timestamp() - dt.timedelta(seconds=seconds)))
        db.commit()


def _sweeps(desk, patch):
    """The app's own sweeper works on the desk."""
    patch.setattr(main, "engine", desk.make.kw["bind"])
    patch.setattr(main, "SessionLocal", desk.make)
    patch.setattr(main, "_redis_client", None)


# --------------------------------------------------------------------------
# From its session to its close
# --------------------------------------------------------------------------

def test_an_order_fills_at_the_close_after_the_one_it_was_sized_at(desk):
    desk.grant()
    desk.closes[NEXT] = 104.0
    desk.place()
    assert _cash(desk) == (100_000, 1_100)                          # the most it can cost: 10 at 110
    desk.session(TOMORROW)
    assert desk.sweep() == [] and _executed(desk) == [False]        # the close has not come
    desk.falls_due()
    with desk.make() as db:                                         # the sweep of other orders leaves it alone
        assert paper_broker.process_open_orders(db) == []
    assert desk.sweep() == [("AAPL", "FILLED", None)]
    assert _cash(desk) == (100_000 - 1_040, 0)
    with desk.make() as db:
        trade = db.query(models.Trade).one()
        assert (float(trade.filled_price), trade.fill_session) == (104.0, NEXT)
    assert desk.sweep() == []
    desk.closes[NEXT + dt.timedelta(days=1)] = 108.0
    desk.place(side="sell", quantity=4, intent=TOMORROW)
    assert desk.fills() == [("AAPL", "FILLED", None)]
    assert _cash(desk) == (100_000 - 1_040 + 432, 0)


def test_an_executed_order_waits_for_the_session_of_its_close(desk):
    desk.grant()
    desk.place()
    desk.falls_due()
    assert desk.sweep() == [] and _executed(desk) == [True]
    assert desk.orders() == [("AAPL", 10, "ACCEPTED")]
    desk.session(strategy_mandates.Intent(desk.start("dep2", VERSION_2), NEXT))         # another's does not count
    assert desk.sweep() == []
    desk.session(TOMORROW)
    assert desk.sweep() == [("AAPL", "FILLED", None)]


@pytest.mark.parametrize("close, status", [(110.0, "FILLED"), (90.0, "FILLED"), (110.01, "EXPIRED"),
                                           (89.99, "EXPIRED"), (50.0, "EXPIRED"), (200.0, "EXPIRED")])
def test_an_order_does_not_fill_far_from_the_close_it_was_sized_at(desk, close, status):
    """The last two are what a split two for one and one in two leave."""
    desk.grant()
    desk.closes[NEXT] = close
    desk.place()
    [(_, ended, reason)] = desk.fills()
    assert ended == status
    assert reason == (None if status == "FILLED" else
                      f"AAPL closed at {close:.10g}, more than 10% from the 100 the order was sized at")
    assert _cash(desk) == (100_000 - (10 * close if status == "FILLED" else 0), 0)


def test_an_order_is_placed_while_its_market_is_closed(desk, monkeypatch):
    """Its session runs after the close. A person's market order cannot be."""
    def closed(asset):
        raise trading_service.StaleMarketData(asset, 100.0, 1.0, 900, "USD")
    monkeypatch.setattr(trading_service, "get_quote", closed)
    desk.grant()
    assert desk.place()["status"] == "ACCEPTED"
    with desk.make() as db, pytest.raises(HTTPException, match="need a live market"):
        order_entry.submit(db, "u", schemas.OrderRequest(asset="AAPL", side="buy", quantity=1))


def test_an_order_is_held_to_the_account_s_limits_at_the_top_of_the_collar(desk):
    desk.grant(dataclasses.replace(LIMITS, max_buy_value=Decimal(1_000_000), max_orders_per_session=10))
    desk.refused(400, "per-asset limit", quantity=46)               # 4,600 now, 5,060 at the most
    assert desk.place(quantity=45)["status"] == "ACCEPTED"


# --------------------------------------------------------------------------
# What is not known or not the same
# --------------------------------------------------------------------------

def _bars(unit="USD", market="US", **closes):
    days = {"sized": AS_OF, "filled": NEXT}
    return lambda *_: close_orders._Bars(market, unit, {days[k]: v for k, v in closes.items()})


def _unread(*_):
    raise close_orders._Unread("the provider is down")


def _a_minute_later(patch):
    later = close_orders.time.monotonic() + close_orders.RETRY_SECONDS
    patch.setattr(close_orders, "time", SimpleNamespace(monotonic=lambda: later))


@pytest.mark.parametrize("read, said", [
    (_unread, "the provider is down"),
    (_bars(sized=100.0), f"no close of {NEXT} for AAPL"),
    (_bars(sized=100.0, filled=101.01), f"AAPL closed at 101.01 on {NEXT}, not at the 100 the deployment recorded"),
    (_bars(sized=100.0, filled=float("nan")), f"no close of {NEXT} for AAPL"),
    # A split the collar does not see, and the reason the sizing day is read again.
    (_bars(sized=95.0, filled=100.0), f"AAPL closed at 95 on {AS_OF}, not at the 100 the deployment recorded"),
    (_bars(unit="EUR", sized=100.0, filled=100.0), "AAPL is priced in EUR, and the order in USD")])
def test_an_order_is_booked_only_at_a_close_this_process_finds_too(desk, monkeypatch, read, said):
    desk.grant()
    desk.place()
    with monkeypatch.context() as patch:
        patch.setattr(close_orders, "_read", read)
        assert desk.fills() == []
        assert desk.orders() == [("AAPL", 10, "ACCEPTED")]
        _a_minute_later(patch)
        assert desk.sweep() == []                                   # its deadline has not passed
        _book_by(desk, -1)
        _a_minute_later(patch)
        [(_, status, reason)] = desk.sweep()
        assert status == "EXPIRED" and said in reason
    assert _cash(desk) == (100_000, 0) and close_orders._retry_at == {}


def test_an_order_is_booked_at_the_close_its_deployment_recorded(desk, monkeypatch):
    """Not at the slightly different one this process finds, so the order and the session agree."""
    desk.grant()
    desk.place()
    with monkeypatch.context() as patch:
        patch.setattr(close_orders, "_read", _bars(sized=100.0, filled=100.5))
        assert desk.fills() == [("AAPL", "FILLED", None)]
    assert _cash(desk) == (100_000 - 1_000, 0)


def test_a_close_that_could_not_be_confirmed_is_asked_for_again_a_minute_later(desk, monkeypatch):
    desk.grant()
    desk.place()
    asked = []
    with monkeypatch.context() as patch:
        patch.setattr(close_orders, "_read", lambda *args: (asked.append(args), _unread())[1])
        desk.fills()
        desk.sweep()
    assert asked == [("AAPL", AS_OF, NEXT)]
    assert desk.sweep() == []
    _a_minute_later(monkeypatch)
    assert desk.sweep() == [("AAPL", "FILLED", None)]
    assert close_orders._retry_at == {}


def test_an_order_past_its_deadline_gets_a_second_attempt(desk, monkeypatch):
    """The server was down since its close, and the provider fails once."""
    desk.grant()
    desk.place()
    desk.falls_due()
    desk.sweep()
    desk.session(TOMORROW)
    _book_by(desk, -48)
    with monkeypatch.context() as patch:
        patch.setattr(close_orders, "_read", _unread)
        assert desk.sweep() == [] and desk.sweep() == []
    _a_minute_later(monkeypatch)
    assert desk.sweep() == [("AAPL", "FILLED", None)]


def test_a_session_without_a_close_of_the_order_s_symbol_counts_as_none(desk):
    desk.grant()
    desk.place()
    desk.falls_due()
    desk.session(TOMORROW)
    with desk.make() as db:
        db.execute(sa.text("SET LOCAL session_replication_role = replica"))         # past the append-only trigger
        db.execute(sa.update(models.ShadowSession).where(models.ShadowSession.as_of == NEXT).values(provenance={}))
        db.commit()
    assert desk.sweep() == []
    _book_by(desk, -1)
    assert desk.sweep() == [("AAPL", "FILLED", None)]


@pytest.mark.parametrize("close, outcome, cash", [
    (104.0, ("FILLED", None), 100_000 - 1_040),
    (110.01, ("EXPIRED", "AAPL closed at 110.01, more than 10% from the 100 the order was sized at"), 100_000)])
def test_stopping_a_deployment_after_the_close_does_not_take_its_order_back(desk, close, outcome, cash):
    """It runs no more sessions, so the close is the one this process reads."""
    desk.grant()
    desk.place()
    desk.closes[NEXT] = close
    desk.falls_due()
    desk.sweep()
    desk.stop()
    _book_by(desk, 1)
    assert desk.sweep() == []
    _book_by(desk, -1)
    assert desk.sweep() == [("AAPL", *outcome)]
    assert _cash(desk) == (cash, 0)


def test_an_order_whose_close_nobody_knows_expires(desk, monkeypatch):
    desk.grant()
    desk.place()
    desk.falls_due()
    desk.sweep()
    _book_by(desk, -1)
    monkeypatch.setattr(close_orders, "_read", _bars(sized=100.0))
    assert desk.sweep() == []
    _a_minute_later(monkeypatch)
    assert desk.sweep() == [("AAPL", "EXPIRED", f"no close of {NEXT} for AAPL")]
    assert _cash(desk) == (100_000, 0)


def test_an_executed_order_is_booked_however_late_if_its_close_is_known(desk):
    """The server was down since; what was executed at the close was bought then."""
    desk.grant()
    desk.place()
    desk.falls_due()
    desk.sweep()
    desk.session(TOMORROW)
    _book_by(desk, -48)
    assert desk.sweep() == [("AAPL", "FILLED", None)]


def test_an_order_waits_for_an_exchange_rate(desk, monkeypatch):
    desk.unit = "EUR"
    monkeypatch.setattr(trading_service, "get_quote", lambda _: trading_service.Quote(100.0, "EUR"))
    monkeypatch.setattr(fx_rates, "current_sheet", sheet)
    desk.grant(dataclasses.replace(LIMITS, price_unit="EUR"))
    desk.place("SAP.DE")
    with monkeypatch.context() as patch:
        patch.setattr(fx_rates, "current_sheet", lambda: sheet(EUR=None))
        assert desk.fills() == []
    close_orders._retry_at.clear()
    assert desk.sweep() == [("SAP.DE", "FILLED", None)]


@pytest.mark.parametrize("read, status, said", [
    (_unread, 503, "the provider is down; order not accepted"),
    (_bars(), 503, "no close of 2026-12-31 for AAPL"),
    (_bars(sized=98.9), 403, "AAPL closed at 98.9 on 2026-12-31, and the order was sized at 100"),
    (_bars(sized=100.0, market="LSE"), 403, "AAPL trades in none of the markets of the session of 2026-12-31"),
    (_bars(sized=100.0, market=None), 403, "AAPL trades in none of the markets"),
    (_bars(sized=100.0, unit="EUR"), 409, "AAPL is quoted in USD, and its closes are in EUR")])
def test_no_order_is_placed_at_a_close_this_process_does_not_find(desk, monkeypatch, read, status, said):
    desk.grant()
    desk.place("MSFT")
    monkeypatch.setattr(close_orders, "_read", read)
    desk.refused(status, said)


def test_no_order_is_placed_when_no_session_is_known_to_fill_it(desk, monkeypatch):
    desk.grant()
    monkeypatch.setattr(close_orders, "_schedule", lambda *_: None)
    desk.refused(403, "no known session fills the orders of 2026-12-31")


# --------------------------------------------------------------------------
# What ends an order
# --------------------------------------------------------------------------

def _cancel(desk, order_id, user_id="u"):
    with desk.make() as db:
        try:
            return main.cancel_order(order_id, user=db.get(models.User, user_id), db=db)["status"]
        except HTTPException as refused:
            return refused.status_code, refused.detail


def test_an_order_can_be_cancelled_until_its_close(desk):
    desk.grant()
    first, second = desk.place()["order_id"], desk.place("MSFT")["order_id"]
    assert _cancel(desk, first) == "CANCELLED"
    assert _cash(desk) == (100_000, 1_100)
    desk.falls_due(ago=0)
    passed = 409, "the close this order is for has passed; it can no longer be cancelled"
    assert _cancel(desk, second) == passed
    desk.sweep()
    assert _cancel(desk, second) == passed
    desk.session(TOMORROW)
    assert desk.sweep() == [("MSFT", "FILLED", None)]
    assert _cancel(desk, second) == (400, "Cannot cancel order in status FILLED")


@pytest.mark.parametrize("ends, said", [(Desk.stop, "the deployment was stopped"),
                                        (Desk.revoke, "the key that signed the deployment's mandate was revoked")])
def test_an_order_whose_deployment_was_stopped_is_cancelled_at_its_close(desk, ends, said):
    desk.grant()
    desk.place()
    ends(desk)
    assert desk.sweep() == []
    desk.falls_due()
    assert desk.sweep() == [("AAPL", "CANCELLED", said)]
    assert _cash(desk) == (100_000, 0)


@pytest.mark.parametrize("switch", [("global", None), ("user", "u"), ("asset", "AAPL"), ("deployment", "dep"),
                                    ("operator_user", "u"), ("operator_deployment", "dep")])
def test_an_order_a_kill_switch_covers_at_its_close_is_cancelled(desk, monkeypatch, switch):
    desk.grant()
    desk.place()
    monkeypatch.setattr(order_security, "_KILL_SWITCHES", {("asset", "MSFT"), ("deployment", "dep2"), switch})
    desk.falls_due()
    assert desk.sweep() == [("AAPL", "CANCELLED", "a kill switch covers this deployment's orders")]


def test_switches_that_do_not_cover_an_order_do_not_cancel_it(desk, monkeypatch):
    desk.grant()
    desk.place()
    monkeypatch.setattr(order_security, "_KILL_SWITCHES", {("asset", "MSFT"), ("deployment", "dep2"),
                                                           ("user", "other"), ("operator_user", "other")})
    assert desk.fills() == [("AAPL", "FILLED", None)]


def test_what_was_executed_is_booked_whatever_ended_since(desk, monkeypatch):
    desk.grant()
    desk.place()
    desk.falls_due()
    desk.sweep()
    desk.stop()
    desk.revoke()
    monkeypatch.setattr(order_security, "_KILL_SWITCHES", {("global", None)})
    desk.session(TOMORROW)
    assert desk.sweep() == [("AAPL", "FILLED", None)]


def test_switches_that_cannot_be_read_neither_execute_an_order_nor_end_it(desk, monkeypatch):
    def unreadable(_, client=None):
        assert client is redis
        raise HTTPException(503, "kill switches cannot be read")
    redis = object()
    desk.grant()
    desk.place()
    desk.falls_due()
    with monkeypatch.context() as patch:
        patch.setattr(order_security, "kill_switch_set", unreadable)
        assert desk.sweep(redis) == []
    assert _executed(desk) == [False] and desk.orders() == [("AAPL", 10, "ACCEPTED")]
    desk.sweep()
    assert _executed(desk) == [True]


def test_an_order_no_sweep_found_in_time_expires(desk):
    """Who acts that late can have seen the close."""
    desk.grant()
    desk.place()
    desk.falls_due(ago=14 * 60)
    desk.sweep()
    assert _executed(desk) == [True]
    desk.place("MSFT")
    _due_ago(desk, "MSFT", 15 * 60 + 1)
    assert desk.sweep() == [("MSFT", "EXPIRED", "the server did not run at the close this order was for")]
    assert desk.orders() == [("AAPL", 10, "ACCEPTED"), ("MSFT", 10, "EXPIRED")]


def test_an_order_is_not_executed_if_the_time_runs_out_during_the_sweep(desk, monkeypatch):
    desk.grant()
    desk.place()
    desk.falls_due()
    with monkeypatch.context() as patch:
        patch.setattr(strategy_mandates, "ended", lambda *_: _due_ago(desk, "AAPL", 15 * 60 + 1))
        assert desk.sweep() == [] and _executed(desk) == [False]
    assert desk.sweep() == [("AAPL", "EXPIRED", "the server did not run at the close this order was for")]


def test_an_order_that_cannot_be_settled_holds_up_no_other(desk, monkeypatch):
    """Neither another deployment order nor a person's resting one, in the same sweep."""
    def fails_for(asset, real):
        def call(*args):
            if asset in args or any(getattr(a, "asset", None) == asset for a in args):
                raise ValueError("a mistake of ours")
            return real(*args)
        return call
    _sweeps(desk, monkeypatch)
    desk.grant()
    for asset in ("AAPL", "MSFT", "NVDA"):
        desk.place(asset)
    desk.falls_due()
    desk.session(TOMORROW)
    with desk.make() as db:
        order_entry.submit(db, "other", schemas.OrderRequest(asset="TSLA", side="buy", quantity=1, order_type="limit",
                                                             limit_price=90.0))
    monkeypatch.setattr(trading_service, "get_last_price", lambda _: 89.0)
    halted, read = strategy_mandates._halted, close_orders._read
    with monkeypatch.context() as patch:
        patch.setattr(strategy_mandates, "_halted", fails_for("AAPL", halted))
        patch.setattr(close_orders, "_read", fails_for("MSFT", read))
        assert main.sweep_open_orders_once() == 2
    assert desk.orders() == [("AAPL", 10, "ACCEPTED"), ("MSFT", 10, "ACCEPTED"), ("NVDA", 10, "FILLED"),
                             ("TSLA", 1, "FILLED")]
    assert _executed(desk) == [False, True, True, False]
    _a_minute_later(monkeypatch)
    assert main.sweep_open_orders_once() == 2


def test_the_sweeper_books_last_and_asks_the_shared_kill_switches(desk, monkeypatch):
    """Booking waits for a provider, and the other orders do not wait for it.
    Without the app's Redis, a switch set in another process is not seen."""
    _sweeps(desk, monkeypatch)
    redis, done = object(), []
    monkeypatch.setattr(main, "_redis_client", redis)
    for module, name in ((close_orders, "execute"), (close_orders, "book"), (paper_broker, "process_open_orders"),
                         (paper_broker, "reject_abandoned_orders")):
        monkeypatch.setattr(module, name, lambda _, *more, name=name: (done.append((name, *more)), [])[1])
    assert main.sweep_open_orders_once() == 0
    assert done == [("execute", redis), ("process_open_orders", redis), ("reject_abandoned_orders",), ("book",)]


def test_a_stop_waits_for_an_order_being_executed(desk, monkeypatch):
    """Once it has been answered, no order is executed."""
    from test_strategy_mandates import _waits_for_a_lock
    desk.grant()
    desk.place()
    desk.falls_due()
    real, answers, waited = strategy_mandates.ended, [], []
    thread = threading.Thread(target=lambda: answers.append(desk.stop()))

    def paused(*args):
        found = real(*args)
        thread.start()
        waited.append(_waits_for_a_lock(desk, lambda: answers))
        return found

    monkeypatch.setattr(strategy_mandates, "ended", paused)
    assert desk.sweep() == []
    thread.join(30)
    assert waited == [True] and answers == [True] and _executed(desk) == [True]


def test_booking_does_not_hold_up_the_orders_that_fall_due(desk, monkeypatch):
    desk.grant()
    desk.place()
    desk.falls_due()
    desk.sweep()
    desk.session(TOMORROW)
    desk.place("MSFT")
    desk.falls_due()
    with monkeypatch.context() as patch:
        patch.setattr(close_orders, "BOOK_SECONDS", -1)
        assert desk.sweep() == [] and _executed(desk) == [True, True]
    assert desk.sweep() == [("AAPL", "FILLED", None), ("MSFT", "FILLED", None)]


def test_the_sweeper_settles_them_and_writes_down_why(desk, monkeypatch):
    desk.grant()
    desk.place()
    desk.place("MSFT")
    desk.closes[NEXT] = 120.0
    desk.falls_due()
    desk.session(TOMORROW)
    _sweeps(desk, monkeypatch)
    assert main.sweep_open_orders_once() == 2
    with desk.make() as db:
        logged = db.query(models.AuditLog).filter_by(action="ORDER_EXPIRED").all()
        assert sorted(row.metadata_json["asset"] for row in logged) == ["AAPL", "MSFT"]
        assert all("closed at 120, more than 10%" in row.metadata_json["reason"] for row in logged)


# --------------------------------------------------------------------------
# When a close is, and what it was
# --------------------------------------------------------------------------

UTC = dt.timezone.utc


@pytest.mark.parametrize("markets, market, as_of, fill, due", [
    (["US"], "US", "2026-12-31", "2027-01-04", "2027-01-04 21:00"),            # a holiday and a weekend
    (["US"], "US", "2026-12-23", "2026-12-24", "2026-12-24 18:00"),            # a half day
    (["US"], "US", "2026-07-01", "2026-07-02", "2026-07-02 20:00"),            # in summer time
    (["CRYPTO", "US"], "US", "2026-12-11", "2026-12-14", "2026-12-14 21:00"),  # both wait for Monday
    (["CRYPTO", "US"], "CRYPTO", "2026-12-11", "2026-12-14", "2026-12-15 00:00"),
    (["CRYPTO"], "CRYPTO", "2026-12-11", "2026-12-12", "2026-12-13 00:00")])
def test_orders_fill_at_their_market_s_close_on_the_next_day_all_markets_trade(markets, market, as_of, fill, due):
    session, due_at, book_by = SCHEDULE(markets, market, dt.date.fromisoformat(as_of))
    assert session == dt.date.fromisoformat(fill)
    assert due_at == dt.datetime.fromisoformat(due).replace(tzinfo=UTC)
    assert due_at < book_by < due_at + dt.timedelta(days=5)


def test_a_day_no_calendar_knows_fills_nothing():
    assert SCHEDULE(["US"], "US", dt.date(2040, 1, 3)) is None


def _table(**columns):
    return SimpleNamespace(columns={k: v for k, v in columns.items()})


def test_a_symbol_s_market_unit_and_closes_are_the_provider_s(monkeypatch):
    import numpy as np
    tables = {"instruments": _table(instrument_type=["equity"], exchange=["LSE"], currency=["GBp"]),
              "bars": _table(session_date=np.array([AS_OF, NEXT]), close=np.array([100.0, 101.5]))}
    asked, answer = [], SimpleNamespace(datasets=[SimpleNamespace(table=tables.__getitem__)], unavailable={})
    provider = SimpleNamespace(snapshot=lambda request: (asked.append(request), answer)[1])
    monkeypatch.setattr(market_data, "default_provider", lambda: provider)
    bars = READ("VOD.L", AS_OF, NEXT)
    assert (bars.market, bars.unit, bars.closes) == ("LSE", "GBp", {AS_OF: 100.0, NEXT: 101.5})
    [request] = asked
    assert (request.symbols, request.start, request.end) == (("VOD.L",), AS_OF, NEXT + dt.timedelta(days=1))
    answer.datasets, answer.unavailable = [], {"VOD.L": "no such symbol"}
    with pytest.raises(close_orders._Unread, match="no such symbol"):
        READ("VOD.L", AS_OF, NEXT)

    def down(_):
        raise dataset_providers.ProviderError("timed out")
    provider.snapshot = down
    with pytest.raises(close_orders._Unread, match="timed out"):
        READ("VOD.L", AS_OF, NEXT)


# --------------------------------------------------------------------------
# Migration 0038
# --------------------------------------------------------------------------

def test_the_database_keeps_an_order_and_its_close_together(desk):
    desk.grant()
    desk.place()
    with desk.make() as db:
        order_entry.submit(db, "u", schemas.OrderRequest(asset="MSFT", side="buy", quantity=1))
        for asset, changed in (("AAPL", "order_type = 'market'"), ("AAPL", "due_at = NULL"),
                               ("AAPL", "book_by = NULL"), ("AAPL", "fill_session = NULL"),
                               ("AAPL", "executed_at = now()"),             # before its close
                               ("MSFT", "order_type = 'on_close'"), ("MSFT", "due_at = now()"),
                               ("MSFT", "executed_at = now()")):
            with pytest.raises(IntegrityError, match="ck_trades_on_close"):
                db.execute(sa.text(f"UPDATE trades SET {changed} WHERE asset = '{asset}'"))
            db.rollback()


def test_no_request_can_ask_for_one():
    with pytest.raises(ValueError, match="order_type"):
        schemas.OrderRequest(asset="AAPL", side="buy", quantity=1, order_type="on_close")


def test_the_downgrade_refuses_once_an_order_was_for_a_close(desk):
    from tests.test_paper_settings import step
    engine = desk.before_canaries()
    step(engine, "downgrade", "0037")
    assert "due_at" not in {c["name"] for c in sa.inspect(engine).get_columns("trades")}
    step(engine, "upgrade", "0038")
    desk.grant()
    desk.place()
    with pytest.raises(RuntimeError, match="1 orders are for a close"):
        step(engine, "downgrade", "0037")
