# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The paper account holds dollars, so it buys only what is priced in dollars:
one 7203.T at 3,314 yen would otherwise take $3,314 from it. Until prices are
converted, a new buy in another currency is refused and a resting one turned
down. Shares bought before can still be sold."""
import json
import time

import pandas as pd
import pytest
from fastapi import HTTPException
from sqlalchemy.orm import sessionmaker

from backend import main, models, schemas
from backend.config import MAX_QUOTE_AGE_SECONDS
from backend.services import live_quotes, paper_broker, trading_service

quote_currency = trading_service.quote_currency      # the real one: in a test, conftest.py puts dollars in its place


@pytest.fixture
def db(make_engine):
    session = sessionmaker(bind=make_engine())()
    yield session
    session.close()


@pytest.fixture
def user(db):
    row = models.User(email="dollars@example.com", password_hash="x")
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

    serve.fetches = 0
    monkeypatch.setattr(live_quotes.yf, "Ticker", Ticker)
    monkeypatch.setattr(trading_service, "quote_currency", quote_currency)
    trading_service._price_cache.clear()
    yield serve
    trading_service._price_cache.clear()


def order(db, user, **fields):
    req = schemas.OrderRequest(**{"asset": "7203.T", "side": "buy", "quantity": 1, "order_type": "market", **fields})
    return main.place_order(req, user, db, None)


def status(db, placed):
    db.expire_all()
    return db.get(models.Trade, placed["order_id"]).status


def hold(db, user, quote, asset, price):
    """A share bought before this check existed, its price taken for dollars."""
    quote(asset, price)
    assert order(db, user, asset=asset)["status"] == "FILLED"


class TestNewOrders:
    @pytest.mark.parametrize("asset, currency", [("7203.T", "JPY"), ("VOD.L", "GBp"), ("BTC-EUR", "EUR")])
    @pytest.mark.parametrize("terms", [{"order_type": "market"}, {"order_type": "limit", "limit_price": 90.0},
                                       {"order_type": "stop", "stop_price": 110.0}])
    def test_a_buy_in_another_currency_is_refused_and_leaves_nothing(self, db, user, quote, asset, currency, terms):
        quote(asset, 100.0, currency)
        with pytest.raises(HTTPException) as refused:
            order(db, user, asset=asset, **terms)
        assert refused.value.status_code == 400
        assert f"{asset} is priced in {currency}" in refused.value.detail
        assert db.query(models.Trade).count() == 0
        account = main.portfolio_account(user, db)
        assert (account["cash"], account["reserved_cash"]) == (100_000.0, 0.0)

    @pytest.mark.parametrize("terms", [{"order_type": "market"}, {"order_type": "limit", "limit_price": 90.0}])
    def test_a_closed_market_gives_the_same_reason(self, db, user, quote, terms):
        """Not "a limit or stop order can rest until it opens": this one cannot."""
        quote("7203.T", 100.0, "JPY", age=MAX_QUOTE_AGE_SECONDS + 60)
        with pytest.raises(HTTPException) as refused:
            order(db, user, **terms)
        assert (refused.value.status_code, "is priced in JPY" in refused.value.detail) == (400, True)

    @pytest.mark.parametrize("currency", [None, "", 840])
    def test_a_buy_whose_currency_is_not_named_is_refused(self, db, user, quote, currency):
        quote("AAPL", 100.0, currency)
        with pytest.raises(HTTPException) as refused:
            order(db, user, asset="AAPL")
        assert (refused.value.status_code, "currency" in refused.value.detail) == (503, True)
        assert db.query(models.Trade).count() == 0

    def test_an_asset_without_a_price_is_still_refused_for_that(self, db, user, quote):
        with pytest.raises(HTTPException) as refused:
            order(db, user, asset="NODATA")
        assert (refused.value.status_code, "no current market price" in refused.value.detail) == (503, True)

    def test_a_buy_in_dollars_fills(self, db, user, quote):
        quote("AAPL", 100.0)
        assert order(db, user, asset="AAPL")["status"] == "FILLED"

    @pytest.mark.parametrize("currency", ["JPY", None])
    def test_a_share_already_held_can_be_sold(self, db, user, quote, currency):
        hold(db, user, quote, "7203.T", 3_000.0)
        quote("7203.T", 3_314.0, currency)
        assert order(db, user, side="sell")["status"] == "FILLED"
        assert main.portfolio_account(user, db)["cash"] == pytest.approx(100_314.0)


class TestRestingOrders:
    """Orders accepted before the check existed: they are placed while the
    asset is quoted in dollars, then its quote names the real currency."""

    LIMIT_BUY = {"order_type": "limit", "limit_price": 90.0}

    @pytest.mark.parametrize("price, age", [(100.0, 0), (80.0, 0), (100.0, MAX_QUOTE_AGE_SECONDS + 60)],
                             ids=["waiting", "would fill", "market closed"])
    def test_the_sweeper_turns_a_foreign_buy_down(self, db, user, quote, monkeypatch, price, age):
        monkeypatch.setattr(main, "SessionLocal", lambda: db)
        monkeypatch.setattr(db, "close", lambda: None)
        for asset in ("7203.T", "AAPL"):
            quote(asset, 100.0)
        foreign, dollars = order(db, user, **self.LIMIT_BUY), order(db, user, asset="AAPL", **self.LIMIT_BUY)
        assert main.portfolio_account(user, db)["reserved_cash"] == 180.0
        quote("7203.T", price, "JPY", age)
        assert main.sweep_open_orders_once() == 1
        assert (status(db, foreign), status(db, dollars)) == ("REJECTED", "ACCEPTED")
        account = main.portfolio_account(user, db)
        assert (account["cash"], account["reserved_cash"]) == (100_000.0, 90.0)      # the dollar order's only
        entry = db.query(models.AuditLog).filter_by(resource_id=foreign["order_id"], action="ORDER_REJECTED").one()
        assert "7203.T is priced in JPY" in json.dumps(entry.metadata_json)
        assert main.sweep_open_orders_once() == 0

    def test_one_its_owner_cancels_first_stays_cancelled(self, db, user, quote, monkeypatch):
        quote("7203.T", 100.0)
        placed = order(db, user, **self.LIMIT_BUY)
        close = paper_broker.close_order

        def cancelled_first(session, trade, *args):
            assert close(session, trade, "CANCELLED")
            return close(session, trade, *args)

        monkeypatch.setattr(paper_broker, "close_order", cancelled_first)
        quote("7203.T", 100.0, "JPY")
        assert paper_broker.process_open_orders(db) == []
        assert status(db, placed) == "CANCELLED"
        assert main.portfolio_account(user, db)["reserved_cash"] == 0.0

    @pytest.mark.parametrize("currency", ["JPY", None])
    def test_a_resting_foreign_sell_still_fills(self, db, user, quote, currency):
        hold(db, user, quote, "7203.T", 100.0)
        placed = order(db, user, side="sell", order_type="limit", limit_price=110.0)
        quote("7203.T", 120.0, currency)
        assert [o.status for _t, o in paper_broker.process_open_orders(db)] == ["FILLED"]
        assert status(db, placed) == "FILLED"

    def test_a_buy_waits_while_its_currency_is_not_named(self, db, user, quote):
        quote("AAPL", 100.0)
        placed = order(db, user, asset="AAPL", **self.LIMIT_BUY)
        quote("AAPL", 80.0, None)                                   # low enough to fill
        assert paper_broker.process_open_orders(db) == []
        assert status(db, placed) == "ACCEPTED"
        quote("AAPL", 80.0)
        assert [o.status for _t, o in paper_broker.process_open_orders(db)] == ["FILLED"]


class TestQuoteCurrency:
    def test_it_comes_with_the_price_in_one_request(self, quote):
        quote("VOD.L", 124.45, "GBp")
        assert (trading_service.get_last_price("VOD.L"), quote_currency("VOD.L")) == (124.45, "GBp")
        assert quote.fetches == 1

    def test_the_last_one_seen_outlives_a_failed_request(self, quote):
        assert quote_currency("7203.T") is None                     # never seen
        quote("7203.T", 3_314.0, "JPY")
        trading_service._quote_failures.clear()
        assert quote_currency("7203.T") == "JPY"
        price, fetched_at, *rest = trading_service._price_cache["7203.T"]
        trading_service._price_cache["7203.T"] = (price, fetched_at - trading_service.PRICE_CACHE_TTL, *rest)
        trading_service._quote_failures["7203.T"] = time.time()
        with pytest.raises(trading_service.MarketDataUnavailable):
            trading_service.get_last_price("7203.T")
        assert quote_currency("7203.T") == "JPY"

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
