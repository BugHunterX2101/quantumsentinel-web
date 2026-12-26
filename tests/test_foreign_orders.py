# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Paper orders in every supported currency (R7-B2-4), through the order
route and the sweeper: what a buy converts, what a sale brings in, what an
open order holds, and what became of shares booked before, when every price
was taken for dollars.

The rates are currency_helpers.PER_DOLLAR's: 150 yen, 0.8 pounds and 0.9
euros to the dollar. A conversion costs 0.03% on top (PAPER_FX_SPREAD).
"""
import csv
import io
import json
import random
import threading
import time

import pandas as pd
import pytest
from currency_helpers import FakeRates
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend import main, models, schemas
from backend.config import MAX_QUOTE_AGE_SECONDS
from backend.services import (fx_rates, live_quotes, order_entry, order_security, paper_broker, paper_funding,
                              portfolio_service, trading_service)

get_quote = trading_service.get_quote      # the real one: in a test, conftest.py's takes a price for dollars

MILLION = 1_000_000
START = 100_000 * MILLION


@pytest.fixture
def engine(make_engine):
    return make_engine(migrated=True)


@pytest.fixture
def db(engine):
    session = sessionmaker(bind=engine)()
    yield session
    session.rollback()
    assert paper_broker.ledger_mismatches(session) == []
    session.close()


@pytest.fixture
def user(db):
    row = models.User(email="currencies@example.com", password_hash="x")
    db.add(row)
    db.commit()
    return row


@pytest.fixture
def quote(monkeypatch):
    """quote(asset, price, currency, age): what Yahoo's chart says from now on.
    ``quote.fetches`` counts the requests."""
    charts = {}

    class Ticker:
        def __init__(self, asset):
            serve.fetches += 1
            self.asset, self.history_metadata, self.fast_info = asset, {}, None

        def history(self, **_kw):
            if self.asset in charts:
                price, currency, at = charts[self.asset]
                self.history_metadata = {"regularMarketPrice": price, "regularMarketTime": at, "currency": currency}
            return pd.DataFrame()

    def serve(asset, price, currency="USD", age=0):
        charts[asset] = (price, currency, time.time() - age)
        trading_service._price_cache.pop(asset, None)
        trading_service._quote_failures.pop(asset, None)

    serve.fetches = 0
    monkeypatch.setattr(live_quotes.yf, "Ticker", Ticker)
    monkeypatch.setattr(trading_service, "get_quote", get_quote)
    trading_service._price_cache.clear()
    yield serve
    trading_service._price_cache.clear()


@pytest.fixture
def rates(monkeypatch):
    fake = FakeRates()
    monkeypatch.setattr(fx_rates, "current_sheet", fake)
    return fake


@pytest.fixture
def uncapped(monkeypatch):
    monkeypatch.setattr(order_entry, "PAPER_MAX_POSITION_FRACTION", 1.0)
    monkeypatch.setattr(order_security, "PAPER_MAX_POSITION_FRACTION", 1.0)


def order(db, user, key=None, **fields):
    req = schemas.OrderRequest(**{"asset": "7203.T", "side": "buy", "quantity": 1, "order_type": "market", **fields})
    return main.place_order(req, user, db, key)


def refused(db, user, **fields):
    with pytest.raises(HTTPException) as answer:
        order(db, user, **fields)
    return answer.value.status_code, answer.value.detail


def trade(db, placed):
    db.expire_all()
    return db.get(models.Trade, placed["order_id"])


def held(db, user):
    """currency -> (cash, reserved), in millionths."""
    db.rollback()
    return paper_broker.balances(db, user.id)


def entries(db, user):
    db.rollback()
    return [(e.reason, e.currency, e.amount_micros) for e in db.execute(
        select(models.PaperEntry).where(models.PaperEntry.user_id == user.id).order_by(models.PaperEntry.id)).scalars()]


def booked_as_dollars(db, user, quantity=1, price=3_000, asset="7203.T"):
    """A share bought before units were recorded, its price taken for dollars."""
    db.add(models.Trade(user_id=user.id, asset=asset, side="buy", quantity=quantity, status="FILLED",
                        filled_price=price, filled_at=models.utcnow(), currency="USD"))
    db.commit()
    portfolio_service.recompute_positions(db, user.id)
    paper_broker.get_or_create_balance(db, user.id)


def resting_as_dollars(db, user, side="buy", quantity=1, limit_price=90, asset="7203.T"):
    """An order accepted then, still open; what it held is what migration 0034 gives it."""
    paper_broker.get_or_create_balance(db, user.id)
    row = models.Trade(user_id=user.id, asset=asset, side=side, quantity=quantity, order_type="limit",
                       limit_price=limit_price, status="ACCEPTED", currency="USD", submitted_at=models.utcnow())
    if side == "buy":
        row.holds = paper_broker.try_reserve(db, user.id, quantity * limit_price * MILLION, "USD")
    db.add(row)
    db.commit()
    return row


OPENING = ("opening", "USD", START)
YEN_3300_IN_DOLLARS = 22_006_600              # 3300 / 150 * 1.0003


class TestBuyingAndSelling:
    def test_a_buy_is_paid_in_its_own_currency_and_converts_what_is_missing(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        bought = order(db, user)
        assert (bought["status"], bought["currency"], bought["price_unit"], bought["filled_price"]) == (
            "FILLED", "JPY", "JPY", 3_300.0)
        assert held(db, user) == {"USD": (START - YEN_3300_IN_DOLLARS, 0), "JPY": (0, 0)}
        assert entries(db, user) == [OPENING, ("convert", "USD", -YEN_3300_IN_DOLLARS),
                                     ("convert", "JPY", 3_300 * MILLION), ("buy", "JPY", -3_300 * MILLION)]
        assert trade(db, bought).holds is None

    def test_a_sale_stays_in_its_currency_and_pays_for_the_next_buy(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        order(db, user)
        quote("7203.T", 3_400.0, "JPY")
        assert order(db, user, side="sell")["status"] == "FILLED"
        assert held(db, user) == {"USD": (START - YEN_3300_IN_DOLLARS, 0), "JPY": (3_400 * MILLION, 0)}
        order(db, user, quantity=2)            # 6,800 yen: 3,400 are there, 3,400 cost 22.67346... dollars
        assert held(db, user) == {"USD": (START - YEN_3300_IN_DOLLARS - 22_673_467, 0), "JPY": (0, 0)}

    def test_every_entry_of_a_fill_names_the_rates_it_was_made_at(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        order(db, user)
        named = set(db.execute(select(models.PaperEntry.sheet_id).where(models.PaperEntry.reason != "opening")).scalars())
        assert len(named) == 1
        saved = db.get(models.FxSheet, named.pop())
        assert saved.rates["JPY"]["per_dollar"] == "150" and saved.taken_at.timestamp() == pytest.approx(rates.now.taken_at)
        order(db, user)                        # at the same sheet
        assert db.query(models.FxSheet).count() == 1

    def test_a_dollar_order_names_none_and_asks_for_none(self, db, user, quote):
        """Without ``rates``, conftest.py makes asking an error."""
        quote("AAPL", 100.0)
        order(db, user, asset="AAPL")
        order(db, user, asset="AAPL", side="sell")
        main.portfolio_account(user, db)
        main.risk_metrics(user, db)
        main.export_portfolio(user, db)
        assert db.query(models.FxSheet).count() == 0

    def test_pence_are_paid_in_pounds(self, db, user, quote, rates):
        quote("VOD.L", 124.45, "GBp")
        bought = order(db, user, asset="VOD.L", quantity=100)
        assert (bought["currency"], bought["price_unit"], bought["filled_price"]) == ("GBP", "GBp", 124.45)
        assert entries(db, user)[-1] == ("buy", "GBP", -124_450_000)
        (position,) = main.positions(user, db)
        assert (position["price_unit"], position["avg_entry_price"], position["current_price"]) == ("GBp", 124.45, 124.45)
        assert position["market_value"] == pytest.approx(124.45 / 0.8, abs=0.005)

    def test_an_exchange_that_turns_from_pence_to_pounds_changes_no_value(self, db, user, quote, rates):
        quote("VOD.L", 124.0, "GBp")
        order(db, user, asset="VOD.L", quantity=100)
        quote("VOD.L", 1.24, "GBP")
        (position,) = main.positions(user, db)
        assert (position["current_price"], position["unrealized_pnl"]) == (pytest.approx(124.0), 0.0)
        order(db, user, asset="VOD.L", quantity=100)
        (position,) = main.positions(user, db)
        assert (position["price_unit"], position["quantity"], position["avg_entry_price"]) == ("GBP", 200.0, 1.24)
        assert order(db, user, asset="VOD.L", side="sell", quantity=200)["status"] == "FILLED"
        assert held(db, user)["GBP"] == (248 * MILLION, 0)

    def test_an_order_may_be_retried_with_its_key(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        first = order(db, user, key="same-order-1")
        assert order(db, user, key="same-order-1") == first
        assert held(db, user)["USD"] == (START - YEN_3300_IN_DOLLARS, 0)


class TestRefusals:
    @pytest.mark.parametrize("terms", [{}, {"order_type": "limit", "limit_price": 90.0}])
    @pytest.mark.parametrize("age", [0, MAX_QUOTE_AGE_SECONDS + 60])
    def test_a_currency_the_account_cannot_hold(self, db, user, quote, rates, terms, age):
        """Also while its market is closed: not "a limit order can rest"."""
        quote("BBCA.JK", 100.0, "IDR", age)
        code, why = refused(db, user, asset="BBCA.JK", **terms)
        assert (code, "BBCA.JK is priced in IDR" in why) == (400, True)
        assert db.query(models.Trade).count() == 0 and rates.taken == 0

    @pytest.mark.parametrize("currency", [None, "", 840])
    def test_a_quote_that_names_no_currency(self, db, user, quote, rates, currency):
        quote("AAPL", 100.0, currency)
        code, why = refused(db, user, asset="AAPL")
        assert (code, "currency" in why) == (503, True)
        assert db.query(models.Trade).count() == 0

    def test_no_price_at_all(self, db, user, quote):
        code, why = refused(db, user, asset="NODATA")
        assert (code, "no current market price" in why) == (503, True)

    @pytest.mark.parametrize("terms", [{}, {"order_type": "limit", "limit_price": 3_000.0}])
    def test_no_usable_rate(self, db, user, quote, rates, terms):
        rates.set(JPY=None)
        quote("7203.T", 3_300.0, "JPY")
        code, why = refused(db, user, key="no-rate-now", **terms)
        assert (code, "no usable exchange rate for JPY" in why) == (503, True)
        assert db.query(models.Trade).count() == 0 and held(db, user) == {}      # not even an account was opened
        rates.set()
        assert order(db, user, key="no-rate-now", **terms)["status"] in ("FILLED", "ACCEPTED")

    @pytest.mark.parametrize("gone, code", [(paper_funding.InsufficientCash(5), 400),
                                            (fx_rates.RateUnavailable("JPY", "it failed a check"), 503)])
    def test_an_order_refused_at_the_reservation_leaves_its_key_usable(self, db, user, quote, rates, monkeypatch,
                                                                       gone, code):
        """Another order took the cash, or the rate went, after the checks."""
        quote("7203.T", 3_300.0, "JPY")
        reserve = paper_broker.try_reserve

        def too_late(*args):
            reserve(*args)
            raise gone
        with monkeypatch.context() as patch:
            patch.setattr(paper_broker, "try_reserve", too_late)
            assert refused(db, user, key="too-late-1")[0] == code
        assert held(db, user) == {"USD": (START, 0)} and db.query(models.Trade).count() == 0
        assert order(db, user, key="too-late-1")["status"] == "FILLED"

    def test_a_market_order_while_its_market_is_closed(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY", MAX_QUOTE_AGE_SECONDS + 60)
        assert refused(db, user)[0] == 409
        assert order(db, user, order_type="limit", limit_price=3_300.0)["status"] == "ACCEPTED"

    def test_more_than_the_account_can_pay_says_so_in_the_order_s_currency(self, db, user, quote, rates, uncapped):
        quote("7203.T", 3_300.0, "JPY")
        code, why = refused(db, user, quantity=4_545)        # 14,998,500 yen; 100,000 dollars buy 14,995,501.35
        assert code == 400
        assert "order needs 14,998,500.00 JPY, 14,995,501.35 JPY available" in why

    def test_the_position_limit_is_counted_in_dollars(self, db, user, quote, rates):
        """5% of 100,000 dollars: 750,000 yen, or 4,000 pounds."""
        quote("7203.T", 3_300.0, "JPY")
        assert "position to $5,016.00" in refused(db, user, quantity=228)[1]
        assert order(db, user, quantity=227)["status"] == "FILLED"
        quote("VOD.L", 100.0, "GBp")
        assert "position to $5,125.00" in refused(db, user, asset="VOD.L", quantity=4_100)[1]
        assert order(db, user, asset="VOD.L", quantity=3_900)["status"] == "FILLED"

    def test_the_position_limit_counts_what_open_orders_hold(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        order(db, user, quantity=200, order_type="limit", limit_price=3_000.0)         # 4,001.20 dollars held
        assert refused(db, user, quantity=50, order_type="limit", limit_price=3_000.0)[0] == 400
        assert order(db, user, quantity=49, order_type="limit", limit_price=3_000.0)["status"] == "ACCEPTED"


class TestRestingOrders:
    LIMIT = {"order_type": "limit", "limit_price": 3_000.0}
    HOLD = 20_006_000                          # 3000 / 150 * 1.0003

    def test_one_holds_what_would_pay_for_it_and_gives_exactly_that_back(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        placed = order(db, user, **self.LIMIT)
        assert trade(db, placed).holds == {"USD": self.HOLD}
        assert held(db, user) == {"USD": (START, self.HOLD)}
        assert main.portfolio_account(user, db)["reserved_cash"] == 20.006
        rates.set(JPY="75")                    # it would hold twice as much now
        assert main.cancel_order(placed["order_id"], user, db)["status"] == "CANCELLED"
        assert held(db, user) == {"USD": (START, 0)}
        assert entries(db, user) == [OPENING]

    def test_one_that_fills_converts_at_the_rates_of_that_moment(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        placed = order(db, user, **self.LIMIT)
        rates.set(JPY="100")
        quote("7203.T", 2_900.0, "JPY")
        assert [o.status for _t, o in paper_broker.process_open_orders(db)] == ["FILLED"]
        assert trade(db, placed).filled_price == 2_900
        assert held(db, user) == {"USD": (START - 29_008_700, 0), "JPY": (0, 0)}

    def test_one_the_account_can_no_longer_pay_is_turned_down(self, db, user, quote, rates, uncapped):
        quote("7203.T", 3_300.0, "JPY")
        placed = order(db, user, **{**self.LIMIT, "quantity": 4_500})        # 90,027 dollars
        rates.set(JPY="130")                                                 # 13,500,000 yen are 103,877 now
        quote("7203.T", 3_000.0, "JPY")
        ((_, outcome),) = paper_broker.process_open_orders(db)
        assert (outcome.status, "insufficient" in outcome.reason) == ("REJECTED", True)
        assert trade(db, placed).holds is None and held(db, user) == {"USD": (START, 0)}

    def test_a_buy_waits_while_there_is_no_usable_rate(self, db, user, quote, rates, monkeypatch):
        monkeypatch.setattr(main, "SessionLocal", lambda: db)
        monkeypatch.setattr(db, "close", lambda: None)
        quote("7203.T", 3_300.0, "JPY")
        placed = order(db, user, **self.LIMIT)
        rates.set(JPY=None)
        quote("7203.T", 2_900.0, "JPY")
        assert main.sweep_open_orders_once() == 0
        assert trade(db, placed).status == "ACCEPTED" and held(db, user) == {"USD": (START, self.HOLD)}
        rates.set()
        assert main.sweep_open_orders_once() == 1
        assert trade(db, placed).status == "FILLED"

    def test_a_buy_its_own_balance_pays_for_needs_no_rate(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        order(db, user)
        order(db, user, side="sell")
        placed = order(db, user, **self.LIMIT)
        assert trade(db, placed).holds == {"JPY": 3_000 * MILLION}
        rates.set(JPY=None)
        quote("7203.T", 2_900.0, "JPY")
        assert [o.status for _t, o in paper_broker.process_open_orders(db)] == ["FILLED"]
        assert held(db, user)["JPY"] == (400 * MILLION, 0)

    def test_a_sale_needs_no_rate(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        order(db, user)
        placed = order(db, user, side="sell", order_type="limit", limit_price=3_400.0)
        assert trade(db, placed).holds is None
        rates.set(JPY=None)
        quote("7203.T", 3_500.0, "JPY")
        assert [o.status for _t, o in paper_broker.process_open_orders(db)] == ["FILLED"]
        assert held(db, user)["JPY"] == (3_500 * MILLION, 0)
        last = db.execute(select(models.PaperEntry).order_by(models.PaperEntry.id.desc()).limit(1)).scalar_one()
        assert (last.reason, last.sheet_id) == ("sell", None)

    def test_a_price_is_never_compared_with_one_in_another_unit(self, db, user, quote, rates):
        """1.30 pounds is above a limit of 120 pence, although 1.30 < 120."""
        quote("VOD.L", 124.0, "GBp")
        placed = order(db, user, asset="VOD.L", order_type="limit", limit_price=120.0)
        for unit in ("GBP", None, "EUR"):
            quote("VOD.L", 1.30, unit)
            assert paper_broker.process_open_orders(db) == []
        quote("VOD.L", 119.0, "GBp")
        assert [o.status for _t, o in paper_broker.process_open_orders(db)] == ["FILLED"]
        assert trade(db, placed).filled_price == 119

    @pytest.mark.parametrize("terms, ends", [
        ({}, "REJECTED"), ({"order_type": "limit", "limit_price": 3_300.0, "time_in_force": "ioc"}, "REJECTED"),
        ({"order_type": "limit", "limit_price": 3_300.0}, "ACCEPTED")])
    def test_an_order_whose_rate_goes_at_the_fill_rests_only_if_it_may(self, db, user, quote, rates, monkeypatch,
                                                                       terms, ends):
        quote("7203.T", 3_300.0, "JPY")
        monkeypatch.setattr(paper_broker, "_fill", lambda *_: (_ for _ in ()).throw(
            fx_rates.RateUnavailable("JPY", "it failed a check")))
        placed = order(db, user, **terms)
        assert placed["status"] == ends
        assert held(db, user)["USD"] == (START, YEN_3300_IN_DOLLARS if ends == "ACCEPTED" else 0)


class TestSharesBookedAsDollars:
    """What was bought when every price was taken for dollars is still held,
    valued and sold at that number. No exchange rate is involved."""

    @pytest.mark.parametrize("currency", ["JPY", None, "IDR"])
    def test_they_are_valued_and_sold_at_face_value(self, db, user, quote, currency):
        booked_as_dollars(db, user)
        quote("7203.T", 3_314.0, currency)
        (position,) = main.positions(user, db)
        assert (position["currency"], position["price_unit"]) == ("USD", None)
        assert (position["market_value"], position["unrealized_pnl"]) == (3_314.0, 314.0)
        sold = order(db, user, side="sell")
        assert (sold["status"], sold["currency"], sold["price_unit"]) == ("FILLED", "USD", None)
        assert main.portfolio_account(user, db)["cash"] == 100_314.0

    def test_yen_are_not_added_to_them(self, db, user, quote, rates):
        booked_as_dollars(db, user)
        quote("7203.T", 3_314.0, "JPY")
        code, why = refused(db, user)
        assert (code, "sell them before buying more in JPY" in why) == (409, True)
        order(db, user, side="sell")
        assert order(db, user)["currency"] == "JPY"
        (position,) = main.positions(user, db)
        assert (position["currency"], position["price_unit"], position["avg_entry_price"]) == ("JPY", "JPY", 3_314.0)

    def test_dollars_are(self, db, user, quote):
        booked_as_dollars(db, user, asset="AAPL", price=100)
        quote("AAPL", 110.0)
        order(db, user, asset="AAPL")
        (position,) = main.positions(user, db)
        assert (position["price_unit"], position["quantity"], position["avg_entry_price"]) == ("USD", 2.0, 105.0)
        assert order(db, user, asset="AAPL", side="sell", quantity=2)["price_unit"] == "USD"

    def test_shares_whose_quote_changes_currency_are_not_mixed_either(self, db, user, quote, rates):
        quote("SPLIT.X", 100.0, "EUR")
        order(db, user, asset="SPLIT.X")
        quote("SPLIT.X", 100.0, "GBP")
        assert refused(db, user, asset="SPLIT.X")[0] == 409
        assert refused(db, user, asset="SPLIT.X", side="sell")[0] == 409
        (position,) = main.positions(user, db)                   # a pound price is none for shares in euros
        assert (position["current_price"], position["price_stale"]) == (100.0, True)

    @pytest.mark.parametrize("price, age", [(100.0, 0), (80.0, 0), (100.0, MAX_QUOTE_AGE_SECONDS + 60)],
                             ids=["waiting", "would fill", "market closed"])
    def test_the_sweeper_turns_down_a_buy_that_took_yen_for_dollars(self, db, user, quote, monkeypatch, price, age):
        monkeypatch.setattr(main, "SessionLocal", lambda: db)
        monkeypatch.setattr(db, "close", lambda: None)
        foreign, dollars = (resting_as_dollars(db, user, asset=asset).id for asset in ("7203.T", "AAPL"))
        quote("AAPL", 100.0)
        quote("7203.T", price, "JPY", age)
        assert main.sweep_open_orders_once() == 1
        db.expire_all()
        assert [db.get(models.Trade, i).status for i in (foreign, dollars)] == ["REJECTED", "ACCEPTED"]
        assert held(db, user) == {"USD": (START, 90 * MILLION)}                      # the dollar order's only
        entry = db.query(models.AuditLog).filter_by(resource_id=foreign, action="ORDER_REJECTED").one()
        assert "7203.T is priced in JPY" in json.dumps(entry.metadata_json)
        assert main.sweep_open_orders_once() == 0

    def test_one_its_owner_cancels_first_stays_cancelled(self, db, user, quote, monkeypatch):
        placed = resting_as_dollars(db, user)
        close = paper_broker.close_order

        def cancelled_first(session, row, status):
            assert close(session, row, "CANCELLED")
            return close(session, row, status)

        monkeypatch.setattr(paper_broker, "close_order", cancelled_first)
        quote("7203.T", 100.0, "JPY")
        assert paper_broker.process_open_orders(db) == []
        assert placed.status == "CANCELLED" and held(db, user) == {"USD": (START, 0)}

    @pytest.mark.parametrize("currency", ["JPY", None])
    def test_a_resting_sale_of_them_still_fills(self, db, user, quote, currency):
        booked_as_dollars(db, user, price=100)
        resting_as_dollars(db, user, side="sell", limit_price=110)
        quote("7203.T", 120.0, currency)
        assert [o.status for _t, o in paper_broker.process_open_orders(db)] == ["FILLED"]
        assert held(db, user) == {"USD": (START + 20 * MILLION, 0)}

    def test_a_resting_sale_of_them_never_sells_shares_bought_in_yen(self, db, user, quote, rates):
        """Two sales at once can both be accepted for one share. When the other
        one filled first and a share was then bought in yen, this one has none
        left to sell; it must not pay out that share's yen price in dollars."""
        late = resting_as_dollars(db, user, side="sell", limit_price=110)
        quote("7203.T", 3_300.0, "JPY")
        order(db, user)
        before = held(db, user)
        assert paper_broker.fill_order(db, late, 3_300.0).status == "REJECTED"
        assert held(db, user) == before
        (position,) = main.positions(user, db)
        assert (position["currency"], position["quantity"]) == ("JPY", 1.0)

    def test_a_buy_waits_while_its_currency_is_not_named(self, db, user, quote):
        placed = resting_as_dollars(db, user, asset="AAPL")
        quote("AAPL", 80.0, None)                                # low enough to fill
        assert paper_broker.process_open_orders(db) == []
        assert placed.status == "ACCEPTED"
        quote("AAPL", 80.0)
        assert [o.status for _t, o in paper_broker.process_open_orders(db)] == ["FILLED"]


class TestValuation:
    def test_the_account_adds_up_in_dollars(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        quote("VOD.L", 124.0, "GBp")
        order(db, user, quantity=2)
        order(db, user, side="sell")                             # 3,300 yen of cash and a share
        order(db, user, asset="VOD.L", quantity=100)             # 124 pounds, some of them out of the yen's dollars
        rates.taken = 0
        account = main.portfolio_account(user, db)
        assert rates.taken == 1
        spread = 0.0003 * (6_600 / 150 + 124 / 0.8)
        assert account["equity"] == pytest.approx(100_000 - spread, abs=1e-5)
        assert account["positions_value"] == pytest.approx(22 + 155)
        assert account["currency"] == "USD" and account["rates_stale"] is False
        assert [(b["currency"], b["cash"]) for b in account["balances"]] == [
            ("USD", account["balances"][0]["cash"]), ("GBP", 0.0), ("JPY", 3_300.0)]
        assert sum(b["value"] for b in account["balances"]) == pytest.approx(account["cash"], abs=2e-6)

    def test_profit_is_in_dollars_at_today_s_rate(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=3)
        quote("7203.T", 3_300.0, "JPY")
        order(db, user, side="sell")
        rates.set(JPY="100")
        (position,) = main.positions(user, db)
        assert (position["realized_pnl"], position["unrealized_pnl"], position["market_value"]) == (3.0, 6.0, 66.0)
        assert position["home_per_price"] == pytest.approx(0.01)
        metrics = main.risk_metrics(user, db)
        assert metrics["total_trades"] == 2 and metrics["win_rate"] == 1.0
        assert metrics["equity_curve"][-1] == pytest.approx(100_009.0)

    def test_without_a_rate_now_the_last_one_saved_values_it(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user)
        rates.set(JPY=None)
        account = main.portfolio_account(user, db)
        assert (account["rates_stale"], account["positions_value"]) == (True, 20.0)
        assert order(db, user, side="sell")["status"] == "FILLED"
        rates.set()
        assert main.portfolio_account(user, db)["rates_stale"] is False

    def test_the_export_says_what_its_numbers_count(self, db, user, quote, rates):
        quote("VOD.L", 124.0, "GBp")
        order(db, user, asset="VOD.L", quantity=100)
        body = main.export_portfolio(user, db).body.decode()
        header, row = list(csv.reader(io.StringIO(body)))[:2]
        shown = dict(zip(header, row))
        assert (shown["avg_entry_price"], shown["price_unit"]) == ("124.0", "GBp")
        assert (shown["market_value"], shown["value_currency"]) == ("155.0", "USD")

    def test_an_order_s_audit_entry_names_its_currency(self, db, user, quote, rates):
        quote("VOD.L", 124.0, "GBp")
        placed = order(db, user, asset="VOD.L")
        entry = db.query(models.AuditLog).filter_by(resource_id=placed["order_id"], action="ORDER_FILLED").one()
        assert (entry.metadata_json["currency"], entry.metadata_json["price_unit"]) == ("GBP", "GBp")


class TestAtTheSameTime:
    def test_orders_in_different_currencies_never_hold_the_same_dollars(self, engine, db, user, rates):
        """Ten at once, each worth 15,000 dollars, against 100,000."""
        paper_broker.get_or_create_balance(db, user.id)
        user_id, sessions, together, won = user.id, sessionmaker(bind=engine), threading.Barrier(10), []
        db.rollback()

        def attempt(currency, cost):
            with sessions() as s:
                together.wait(30)
                try:
                    won.append(paper_broker.try_reserve(s, user_id, cost, currency, rates.now))
                    s.commit()
                except paper_funding.InsufficientCash:
                    s.rollback()
        threads = [threading.Thread(target=attempt, args=a)
                   for a in [("JPY", 2_250_000 * MILLION), ("GBP", 12_000 * MILLION)] * 5]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert won == [{"USD": 15_004_500_000}] * 6
        assert held(db, user) == {"USD": (START, 6 * 15_004_500_000)}

    def test_an_order_cancelled_while_its_fill_fetches_rates_stays_cancelled(self, engine, db, user, quote, rates,
                                                                             monkeypatch):
        quote("7203.T", 3_300.0, "JPY")
        placed = order(db, user, order_type="limit", limit_price=3_000.0)

        def cancelled_meanwhile():
            with sessionmaker(bind=engine)() as other:
                assert paper_broker.close_order(other, other.get(models.Trade, placed["order_id"]), "CANCELLED")
            return rates.now
        monkeypatch.setattr(fx_rates, "current_sheet", cancelled_meanwhile)
        assert paper_broker.fill_order(db, db.get(models.Trade, placed["order_id"]), 2_900.0).status == "NOT_OPEN"
        assert trade(db, placed).status == "CANCELLED"
        assert held(db, user) == {"USD": (START, 0)} and entries(db, user) == [OPENING]

    def test_rates_are_fetched_with_nothing_locked(self, engine, db, user, quote, rates, monkeypatch):
        """Yahoo can take 15 seconds. Another order's fill must not wait for it."""
        quote("7203.T", 3_300.0, "JPY")
        placed = order(db, user, order_type="limit", limit_price=3_000.0)
        free = []

        def fetch():
            assert not db.in_transaction()     # nor a connection kept from the other requests
            with engine.connect() as other:
                for table in ("trades", "paper_accounts", "paper_balances"):
                    free.append(len(other.execute(select(models.Base.metadata.tables[table])
                                                  .with_for_update(nowait=True)).all()))
            return rates.now
        monkeypatch.setattr(fx_rates, "current_sheet", fetch)
        assert paper_broker.fill_order(db, db.get(models.Trade, placed["order_id"]), 2_900.0).status == "FILLED"
        order(db, user)
        main.portfolio_account(user, db)
        assert len(free) >= 9 and all(free)

    def test_a_dollar_order_that_needs_a_conversion_fetches_them_with_nothing_locked_too(
            self, engine, db, user, quote, rates, uncapped, monkeypatch):
        """It learns that only once it has locked everything, so it lets go and starts again."""
        quote("7203.T", 3_300.0, "JPY")
        order(db, user, quantity=4_500)
        order(db, user, side="sell", quantity=4_500)                                 # 14,850,000 yen, 970.30 dollars
        quote("AAPL", 100.0)
        placed = order(db, user, asset="AAPL", quantity=20, order_type="limit", limit_price=90.0)
        assert set(trade(db, placed).holds) == {"USD", "JPY"}
        free = []

        def fetch():
            assert not db.in_transaction()
            with engine.connect() as other:
                for table in ("trades", "paper_accounts", "paper_balances"):
                    free.append(len(other.execute(select(models.Base.metadata.tables[table])
                                                  .with_for_update(nowait=True)).all()))
            return rates.now
        monkeypatch.setattr(fx_rates, "current_sheet", fetch)
        assert paper_broker.fill_order(db, db.get(models.Trade, placed["order_id"]), 90.0).status == "FILLED"
        assert len(free) == 3 and all(free)
        assert [e[:2] for e in entries(db, user)[-3:]] == [("convert", "JPY"), ("convert", "USD"), ("buy", "USD")]
        assert held(db, user)["USD"] == (0, 0)

    def test_fills_cancels_and_new_orders_in_three_currencies_add_up(self, engine, db, user, rates):
        """Whatever order they come in: no deadlock, no lost or doubled cash
        (``db`` checks the ledger), and nothing held once nothing is open."""
        paper_broker.get_or_create_balance(db, user.id)
        user_id, sessions, failed = user.id, sessionmaker(bind=engine), []
        db.rollback()
        assets = {"7203.T": ("JPY", 3_000), "VOD.L": ("GBP", 2), "AAPL": ("USD", 100)}

        def trade_for_a_while(seed):
            rng = random.Random(seed)
            try:
                with sessions() as s:
                    for _ in range(12):
                        asset, (currency, price) = rng.choice(list(assets.items()))
                        side = rng.choice(["buy", "buy", "sell"])
                        quantity = rng.randint(1, 5)
                        row = models.Trade(user_id=user_id, asset=asset, side=side, quantity=quantity, status="ACCEPTED",
                                           order_type="limit", limit_price=price, currency=currency, price_unit=currency)
                        if side == "buy":
                            row.holds = paper_broker.try_reserve(s, user_id, quantity * price * MILLION, currency,
                                                                 rates.now)
                        s.add(row)
                        s.commit()
                        if rng.random() < 0.3:
                            assert paper_broker.close_order(s, row, "CANCELLED")
                        else:
                            assert paper_broker.fill_order(s, row, price * rng.uniform(0.9, 1)).status in (
                                "FILLED", "REJECTED")
            except Exception as exc:
                failed.append(repr(exc))
        threads = [threading.Thread(target=trade_for_a_while, args=(seed,)) for seed in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert failed == []
        assert set(held(db, user)) == set(currency for currency, _ in assets.values())
        assert all(reserved == 0 <= cash for cash, reserved in held(db, user).values())
        shown = {(p.asset, p.currency): p.quantity for p in db.query(models.Position).filter_by(user_id=user_id)}
        assert shown == {(asset, currency): quantity for asset, (currency, _) in assets.items()
                         if (quantity := paper_broker.held_quantity(db, user_id, asset, currency))}


class TestQuotes:
    def test_the_unit_comes_with_the_price_in_one_request(self, quote):
        quote("VOD.L", 124.45, "GBp")
        assert trading_service.get_quote("VOD.L") == (124.45, "GBp")
        assert trading_service.get_last_price("VOD.L") == 124.45
        assert quote.fetches == 1

    def test_the_last_one_seen_outlives_a_failed_request(self, quote):
        assert trading_service.get_mark("7203.T") == (None, True, None)            # never seen
        quote("7203.T", 3_314.0, "JPY")
        assert trading_service.get_mark("7203.T") == (3_314.0, False, "JPY")
        price, fetched_at, *rest = trading_service._price_cache["7203.T"]
        trading_service._price_cache["7203.T"] = (price, fetched_at - trading_service.PRICE_CACHE_TTL, *rest)
        trading_service._quote_failures["7203.T"] = time.time()
        with pytest.raises(trading_service.MarketDataUnavailable):
            trading_service.get_quote("7203.T")
        assert trading_service.get_mark("7203.T") == (3_314.0, True, "JPY")

    def test_a_closed_market_s_price_names_its_unit_too(self, quote):
        quote("VOD.L", 124.45, "GBp", MAX_QUOTE_AGE_SECONDS + 60)
        with pytest.raises(trading_service.StaleMarketData) as stale:
            trading_service.get_quote("VOD.L")
        assert (stale.value.price, stale.value.currency) == (124.45, "GBp")
        assert trading_service.get_mark("VOD.L") == (124.45, True, "GBp")

    def test_it_is_read_when_only_the_bars_have_a_price(self, monkeypatch):
        class Ticker:
            history_metadata = {"currency": "JPY"}

            def __init__(self, _asset):
                pass

            def history(self, **_kw):
                return pd.DataFrame({"Close": [3_310.0, 3_314.0]},
                                    index=pd.to_datetime(["2026-12-18 05:59", "2026-12-18 06:00"], utc=True))

        monkeypatch.setattr(live_quotes.yf, "Ticker", Ticker)
        seen = live_quotes.live_quote("7203.T")
        assert (seen.price, seen.market_time, seen.currency) == (3_314.0, 1_797_573_600.0, "JPY")
