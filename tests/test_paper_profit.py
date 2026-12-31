# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Where the paper account's profit came from, what it holds by currency, and
the preview of an order (R7-B2-6).

The rates are currency_helpers.PER_DOLLAR's: 150 yen, 0.8 pounds and 0.9
euros to the dollar. A conversion costs 0.03% on top unless a test says so.
"""
import csv
import io
import random
from dataclasses import replace
from decimal import Decimal

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from backend import main, models, schemas
from backend.services import order_security, paper_broker, paper_profit
from test_foreign_orders import (booked_as_dollars, db, engine, held, order, quote, rates, refused,  # noqa: F401
                                 resting_as_dollars, uncapped, user)
from test_paper_settings import account, change, convert
from test_proposal_acceptance import bearer, client, make_user, session  # noqa: F401

PARTS = ("price", "currency_move", "conversion_cost")


def profit(db, user):
    """The answer, checked to add up every way it should."""
    seen = main.paper_profit_parts(user, db)
    lines = [*seen["holdings"], seen["cash"]]
    for line in lines:
        assert sum(line[part] for part in PARTS) == pytest.approx(line["total"], abs=1e-6)
        assert line["conversion_cost"] <= 0
    for part in PARTS:
        assert sum(line[part] for line in lines) == pytest.approx(seen[part], abs=1e-6)
    assert sum(seen[part] for part in PARTS) + seen["opening_difference"] == pytest.approx(seen["total"], abs=1e-6)
    snapshot = account(db, user)
    assert seen["home_currency"] == snapshot["currency"]
    # A position keeps its average price to four decimals, and the ledger all of them.
    assert seen["total"] == pytest.approx(snapshot["total_pnl"], abs=2e-4 * max(1, snapshot["equity"] / 100_000))
    return seen


def parts(line):
    return tuple(round(line[part], 6) for part in PARTS)


class TestTheParts:
    def test_an_account_that_did_nothing(self, db, user, rates):
        seen = profit(db, user)
        assert (parts(seen), seen["total"], seen["holdings"], rates.taken) == ((0, 0, 0), 0, [], 0)
        assert (seen["prices_stale"], seen["rates_stale"]) == (False, False)

    def test_dollars_alone_have_only_a_price_and_ask_for_no_rates(self, db, user, quote, rates):
        quote("AAPL", 100.0)
        order(db, user, asset="AAPL", quantity=10)
        quote("AAPL", 110.0)
        order(db, user, asset="AAPL", side="sell", quantity=4)
        quote("AAPL", 90.0)
        (line,) = profit(db, user)["holdings"]
        assert (parts(line), line["quantity"], line["currency"]) == ((-20, 0, 0), 6, "USD")     # 4 * 10 - 6 * 10
        assert rates.taken == 0

    def test_a_foreign_share_and_its_currency_both_gain(self, db, user, quote, rates):
        """30,000 yen for 200 dollars and 6 cents; now 33,000 yen at 120."""
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        rates.set(JPY=120)
        quote("7203.T", 3_300.0, "JPY")
        seen = profit(db, user)
        assert parts(seen["holdings"][0]) == (25, 50, -0.06)
        assert parts(seen["cash"]) == (0, 0, 0)
        assert seen["total"] == 74.94

    def test_they_can_have_opposite_signs(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        rates.set(JPY=200)
        quote("7203.T", 3_300.0, "JPY")
        assert parts(profit(db, user)) == (15, -50, -0.06)

    def test_a_partial_sale_leaves_its_yen_to_the_cash(self, db, user, quote, rates):
        """Four sold for 13,200 yen at 120, then the yen goes to 100 and the
        share to 3,600. The shares: 1,200 yen of gain at 120 and 3,600 at 100;
        the 12,000 yen paid for those sold went from 80 to 100 dollars, the
        18,000 of those held from 120 to 180. The cash: 13,200 yen, from 110
        to 132."""
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        rates.set(JPY=120)
        quote("7203.T", 3_300.0, "JPY")
        order(db, user, side="sell", quantity=4)
        rates.set(JPY=100)
        quote("7203.T", 3_600.0, "JPY")
        seen = profit(db, user)
        assert parts(seen["holdings"][0]) == (46, 80, -0.06)
        assert parts(seen["cash"]) == (0, 22, 0)

    def test_a_closed_one_stays_and_no_longer_needs_a_price(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        order(db, user, side="sell", quantity=10)
        rates.set(JPY=100)
        quote("7203.T", 9_000.0, "JPY", age=90_000)             # nothing kept: whoever wants it has to ask
        fetched = quote.fetches
        seen = profit(db, user)
        (line,) = seen["holdings"]
        assert (line["asset"], line["quantity"], parts(line)) == ("7203.T", 0, (0, 0, -0.06))
        assert parts(seen["cash"]) == (0, 100, 0)               # 30,000 yen from 200 to 300 dollars
        assert (quote.fetches, seen["prices_stale"]) == (fetched, False)

    def test_a_sale_converted_home_costs_the_share_twice(self, db, user, quote, rates):
        """And after it nothing is left that a yen could move, the gain of
        3,000 yen included: it was 25 dollars and stays that."""
        change(db, user, after_sale="convert")
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        rates.set(JPY=120)
        quote("7203.T", 3_300.0, "JPY")
        order(db, user, side="sell", quantity=10)
        for yen in (120, 60):
            rates.set(JPY=yen)
            seen = profit(db, user)
            assert parts(seen["holdings"][0]) == (25, 50, pytest.approx(-0.06 - (275 - 275 / 1.0003), abs=1e-5))
            assert parts(seen["cash"]) == (0, 0, 0)

    def test_a_conversion_by_hand_is_the_cash_s(self, db, user, rates):
        change(db, user, fx_spread=Decimal("0.01"))
        convert(db, user, 1_010)                                  # 900 euros
        assert parts(profit(db, user)["cash"]) == (0, 0, -10)
        rates.set(EUR="0.75")
        seen = profit(db, user)
        assert (seen["holdings"], parts(seen["cash"])) == ([], (0, 200, -10))

    def test_a_buy_paid_from_three_balances(self, db, user, quote, rates, uncapped):
        change(db, user, fx_spread=0, home_currency="EUR")
        convert(db, user, 100, target="EUR")                      # 90 euros
        convert(db, user, 100, target="GBP")                      # 80 pounds
        change(db, user, fx_spread=Decimal("0.01"))
        quote("7203.T", 303_000.0, "JPY")
        # 2,020 dollars of yen: 90 euros are 99.0099 of them with the spread,
        # and the dollars (the larger balance) pay the rest.
        order(db, user)
        assert {c for c, (cash, _) in held(db, user).items() if not cash} == {"EUR", "JPY"}
        change(db, user, home_currency="USD")
        seen = profit(db, user)
        assert parts(seen["holdings"][0]) == (0, 0, pytest.approx(-20.2, abs=1e-5))
        assert parts(seen["cash"]) == (0, 0, 0)

    def test_pence(self, db, user, quote, rates):
        """100 at 250 pence are 250 pounds: 312.50 dollars. A pound for a dollar, they are 260."""
        change(db, user, fx_spread=0)
        quote("VOD.L", 250.0, "GBp")
        order(db, user, asset="VOD.L", quantity=100)
        quote("VOD.L", 260.0, "GBp")
        rates.set(GBP=1)
        (line,) = profit(db, user)["holdings"]
        assert (line["currency"], parts(line)) == ("GBP", (10, -62.5, 0))

    def test_the_home_currency_only_scales_it(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        convert(db, user, 1_000, target="GBP")
        rates.set(JPY=120, GBP=1, EUR="0.5")
        quote("7203.T", 3_300.0, "JPY")
        in_dollars = profit(db, user)
        assert parts(in_dollars) == (25, pytest.approx(50 - 200 / 1.0003, abs=1e-5),
                                     pytest.approx(-0.06 - (1_000 - 1_000 / 1.0003), abs=1e-5))
        for home, per_dollar in (("EUR", 0.5), ("JPY", 120)):
            change(db, user, home_currency=home)
            seen = profit(db, user)
            assert parts(seen) == pytest.approx([p * per_dollar for p in parts(in_dollars)], abs=1e-3)

    def test_one_bought_with_money_that_was_there_costs_no_conversion(self, db, user, quote, rates):
        convert(db, user, 1_000, target="JPY")
        rates.set(JPY=100)
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        rates.set(JPY=75)
        seen = profit(db, user)
        # Bought when 30,000 yen were 300 dollars; now they are 400.
        assert parts(seen["holdings"][0]) == (0, 100, 0)

    def test_a_trade_without_a_rate_counts_at_the_last_one_the_account_had(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        rates.set(JPY=None)
        order(db, user, side="sell", quantity=10)
        seen = profit(db, user)
        assert (seen["rates_stale"], parts(seen)) == (True, (0, 0, -0.06))
        rates.set(JPY=100)
        seen = profit(db, user)
        assert (parts(seen["holdings"][0]), parts(seen["cash"])) == ((0, 0, -0.06), (0, 100, 0))

    def test_one_with_no_price_is_carried_at_cost_and_an_old_price_is_said(self, db, user, quote, rates, monkeypatch):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        quote("7203.T", 3_300.0, "JPY", age=90_000)
        seen = profit(db, user)
        assert (parts(seen)[0], seen["prices_stale"]) == (20, True)
        monkeypatch.setattr("backend.services.portfolio_service.mark", lambda asset, unit: (None, True))
        assert parts(profit(db, user)) == (0, 0, -0.06)

    def test_of_someone_else_s_trades_nothing(self, db, user, quote, rates):
        other = models.User(email="other@example.com", password_hash="x")
        db.add(other)
        db.commit()
        quote("7203.T", 3_000.0, "JPY")
        order(db, other)
        booked_as_dollars(db, other, price=50, asset="AAPL")
        seen = profit(db, user)
        assert (seen["total"], seen["holdings"]) == (0, [])


class TestFromBeforeTheLedger:
    def test_shares_booked_in_dollars(self, db, user, quote, rates):
        booked_as_dollars(db, user, quantity=2, price=100, asset="AAPL")
        quote("AAPL", 130.0)
        seen = profit(db, user)
        (line,) = seen["holdings"]
        assert (line["currency"], parts(line), seen["opening_difference"]) == ("USD", (60, 0, 0), 0)
        order(db, user, asset="AAPL", side="sell", quantity=2)
        assert parts(profit(db, user)["holdings"][0]) == (60, 0, 0)

    def test_an_opening_that_was_cut_off_at_nothing_is_told_apart(self, db, user, quote, rates):
        """150,000 dollars of shares from an account that had 100,000."""
        booked_as_dollars(db, user, quantity=1_500, price=100, asset="AAPL")
        quote("AAPL", 110.0)
        seen = profit(db, user)
        assert (parts(seen), seen["opening_difference"], seen["total"]) == ((15_000, 0, 0), 50_000, 65_000)

    def test_a_starting_cash_changed_since(self, db, user, rates, monkeypatch):
        account(db, user)
        monkeypatch.setattr(paper_broker, "PAPER_INITIAL_CASH", 90_000)
        monkeypatch.setattr(paper_profit, "PAPER_INITIAL_CASH", 90_000)
        change(db, user, home_currency="EUR")
        seen = profit(db, user)
        assert (parts(seen), seen["opening_difference"], seen["total"]) == ((0, 0, 0), 9_000, 9_000)


def test_anything_that_can_happen_adds_up(db, user, quote, rates, uncapped):
    """A hundred random steps. profit() compares with what the account is worth."""
    pick = random.Random(26)
    price = {("7203.T", "JPY"): 3_000.0, ("VOD.L", "GBp"): 250.0, ("AAPL", "USD"): 100.0, ("SAP.DE", "EUR"): 180.0}
    rate = {"JPY": 150.0, "GBP": 0.8, "EUR": 0.9}
    done = 0
    for step in range(100):
        for listed in price:
            price[listed] = round(price[listed] * pick.uniform(0.95, 1.05), 2)
            quote(listed[0], price[listed], listed[1])
        for c in rate:
            rate[c] = round(rate[c] * pick.uniform(0.97, 1.03), 4)
        rates.set(**rate)
        try:
            what = pick.random()
            if what < 0.75:
                order(db, user, asset=pick.choice(list(price))[0], side=pick.choice(["buy", "buy", "sell"]),
                      quantity=pick.randint(1, 30))
            elif what < 0.9:
                source, target = pick.sample(["USD", *rate], 2)
                convert(db, user, pick.randint(1, 2_000), source, target)
            else:
                change(db, user, home_currency=pick.choice(["USD", *rate]), after_sale=pick.choice(["keep", "convert"]))
            done += 1
        except HTTPException as answer:
            assert answer.status_code == 400
        if step % 5 == 4:
            seen = profit(db, user)
    assert done > 60 and len(seen["holdings"]) == 4 and all(seen[part] for part in PARTS)


class TestByCurrency:
    def test_it_adds_up_to_the_equity(self, db, user, quote, rates):
        """30,000 yen of shares and 15,000 of cash: 200 and 100 dollars."""
        change(db, user, fx_spread=0)
        convert(db, user, 300, target="JPY")
        convert(db, user, 100, target="GBP")
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        quote("AAPL", 100.0)
        order(db, user, asset="AAPL", quantity=5)
        seen = account(db, user)
        assert seen["by_currency"] == [
            {"currency": "USD", "cash": 99_100, "positions": 500, "value": 99_600, "share_of_equity": 0.996},
            {"currency": "GBP", "cash": 100, "positions": 0, "value": 100, "share_of_equity": 0.001},
            {"currency": "JPY", "cash": 100, "positions": 200, "value": 300, "share_of_equity": 0.003}]
        assert sum(row["value"] for row in seen["by_currency"]) == seen["equity"]

    def test_the_home_currency_is_first_and_an_empty_balance_is_left_out(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)                     # leaves a yen balance with nothing in it
        change(db, user, after_sale="convert", home_currency="JPY")
        assert [row["currency"] for row in account(db, user)["by_currency"]] == ["JPY", "USD"]
        change(db, user, home_currency="USD")
        order(db, user, side="sell", quantity=10)
        assert [row["currency"] for row in account(db, user)["by_currency"]] == ["USD"]


def preview(db, user, **fields):
    req = schemas.OrderRequest(**{"asset": "7203.T", "side": "buy", "quantity": 1, "order_type": "market", **fields})
    return main.preview_order(req, user, db)


def everything(db):
    db.rollback()
    return {table.name: db.execute(select(table)).all() for table in models.Base.metadata.sorted_tables}


class TestThePreview:
    def test_a_buy_that_converts(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        assert preview(db, user, quantity=10) == {
            "asset": "7203.T", "side": "buy", "quantity": 10, "order_type": "market", "currency": "JPY",
            "price_unit": "JPY", "price": 3_000, "market_open": True, "amount": 30_000, "home_currency": "USD",
            "home_amount": 200, "cash": [{"currency": "USD", "amount": -200.06}], "fx_spread": 0.0003,
            "conversions": [{"from_currency": "USD", "amount": 200.06, "to_currency": "JPY", "received": 30_000,
                             "rate": 150, "rate_at": paper_broker.epoch(rates.now.taken_at)}],
            "note": None}

    def test_a_rate_is_as_old_as_the_older_of_its_two(self, db, user, quote, rates):
        convert(db, user, 1_000, target="EUR")
        change(db, user, home_currency="EUR")
        now = rates.now.taken_at
        for euro, yen in ((60, 0), (0, 60)):
            aged = {"EUR": replace(rates.now.rate("EUR"), at=now - euro), "JPY": replace(rates.now.rate("JPY"), at=now - yen)}
            rates.now = replace(rates.now, rates={**rates.now.rates, **aged})
            quote("7203.T", 3_000.0, "JPY")
            (conversion,) = preview(db, user)["conversions"]
            assert (conversion["from_currency"], conversion["rate_at"]) == ("EUR", paper_broker.epoch(now - 60))

    def test_the_order_then_moves_what_it_said(self, db, user, quote, rates, uncapped):
        """From three balances, for a price in pence, and back with a sale converted home."""
        convert(db, user, 100, target="EUR")
        convert(db, user, 100, target="GBP")
        change(db, user, home_currency="EUR", after_sale="convert")
        quote("VOD.L", 250.0, "GBp")
        for side, moved in (("buy", {"GBP", "EUR", "USD"}), ("sell", {"EUR"})):
            before = held(db, user)
            said = preview(db, user, asset="VOD.L", side=side, quantity=200)
            assert order(db, user, asset="VOD.L", side=side, quantity=200)["status"] == "FILLED"
            now = held(db, user)
            assert {row["currency"]: round(row["amount"] * 1_000_000) for row in said["cash"]} == {
                c: now[c][0] - before[c][0] for c in now if now[c] != before[c]}
            assert {row["currency"] for row in said["cash"]} == moved
            assert (said["price"], said["price_unit"], said["amount"], said["home_amount"]) == (250, "GBp", 500, 562.5)
        assert [(c["from_currency"], c["to_currency"], c["amount"], c["rate"]) for c in said["conversions"]] == [
            ("GBP", "EUR", 500, 1.125)]

    def test_a_limit_order_is_priced_at_its_limit_also_when_the_market_is_closed(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY", age=90_000)
        said = preview(db, user, order_type="limit", limit_price=2_700.0)
        assert (said["price"], said["amount"], said["market_open"], said["home_amount"]) == (2_700, 2_700, False, 18)
        order(db, user, order_type="limit", limit_price=2_700.0)
        assert -said["cash"][0]["amount"] == held(db, user)["USD"][1] / 1_000_000

    def test_a_sale_that_would_keep_its_yen_says_why(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        assert preview(db, user, side="sell")["cash"] == [{"currency": "JPY", "amount": 3_000}]
        change(db, user, after_sale="convert")
        rates.set(JPY=None)
        said = preview(db, user, side="sell")
        assert (said["cash"], said["conversions"]) == ([{"currency": "JPY", "amount": 3_000}], [])
        assert "the JPY from this sale would not be converted" in said["note"]
        assert order(db, user, side="sell")["status"] == "FILLED"
        assert held(db, user)["JPY"][0] == 3_000_000_000

    def test_it_changes_nothing_at_all(self, db, user, quote, rates):
        """Whether the order would be taken or refused."""
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        change(db, user, after_sale="convert")
        before = everything(db)
        preview(db, user, quantity=10)
        preview(db, user, side="sell", quantity=10)
        for wrong in ({"quantity": 1_000_000}, {"side": "sell", "quantity": 11}):
            with pytest.raises(HTTPException):
                preview(db, user, **wrong)
        assert everything(db) == before

    def test_it_refuses_what_the_order_would_be_refused(self, db, user, quote, rates, monkeypatch):
        quote("7203.T", 3_000.0, "JPY")
        quote("AAPL", 100.0)
        quote("BRL.SA", 100.0, "BRL")
        quote("OLD", 100.0, age=90_000)
        order(db, user, quantity=10)
        resting_as_dollars(db, user, side="sell", quantity=1, asset="AAPL")

        def agree(code, **fields):
            answer = refused(db, user, **fields)
            assert answer[0] == code
            with pytest.raises(HTTPException) as said:
                preview(db, user, **fields)
            assert (said.value.status_code, said.value.detail) == answer

        agree(400, order_type="limit")
        agree(400, order_type="stop")
        agree(400, side="sell", quantity=11)
        agree(400, quantity=300)                                    # above 5% of the equity
        agree(400, asset="BRL.SA")
        agree(503, asset="NOPE")
        agree(409, asset="OLD")
        rates.set(JPY=None)
        agree(503)
        rates.set()
        with monkeypatch.context() as patch:
            patch.setattr("backend.services.order_entry.PAPER_MAX_POSITION_FRACTION", 2.0)
            agree(400, quantity=6_000)                              # more than all the cash
        order_security.set_kill_switch("asset", "AAPL", True)
        try:
            agree(423, asset="AAPL")
        finally:
            order_security.set_kill_switch("asset", "AAPL", False)

    def test_through_http(self, client, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        asked = {"asset": "7203.T", "side": "buy", "quantity": 10, "order_type": "market"}
        assert client.post("/api/trading/orders/preview", json=asked).status_code == 401
        headers = session(client, user)
        said = client.post("/api/trading/orders/preview", json=asked, headers=headers)
        assert (said.status_code, said.json()["home_amount"]) == (200, 200)
        assert client.post("/api/trading/orders/preview", json={**asked, "quantity": 0}, headers=headers).status_code == 422
        order(db, user, quantity=10)
        quote("7203.T", 3_300.0, "JPY")
        assert client.get("/api/portfolio/profit", headers=bearer(user)).json()["price"] == 20
        client.cookies.clear()
        assert client.get("/api/portfolio/profit").status_code == 401


def test_the_export_has_the_parts(db, user, quote, rates):
    quote("7203.T", 3_000.0, "JPY")
    order(db, user, quantity=10)
    rates.set(JPY=120)
    quote("7203.T", 3_300.0, "JPY")
    export = csv.DictReader(io.StringIO(main.export_portfolio(user, db).body.decode()))
    assert {row["asset"]: float(row["quantity"]) for row in export if row["section"] == "profit"} == {
        "price": 25, "currency_move": 50, "conversion_cost": -0.06, "opening_difference": 0, "total": 74.94}
