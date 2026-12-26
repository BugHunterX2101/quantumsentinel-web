# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The paper account's settings, conversions made by hand and the statement
(R7-B2-5), and migration 0035.

The rates are currency_helpers.PER_DOLLAR's: 150 yen, 0.8 pounds and 0.9
euros to the dollar. A conversion costs 0.03% on top unless a test says so.
"""
import csv
import io
import threading
import time

import pytest
from alembic import command
from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import sessionmaker

from backend import database, main, models, schemas
from backend.services import fx_rates, fx_sheets, order_entry, paper_broker
from test_foreign_orders import (MILLION, OPENING, START, db, engine, entries, held, order, quote,  # noqa: F401
                                 rates, refused, trade, uncapped, user)
from test_proposal_acceptance import bearer, client, make_user, session  # noqa: F401

EUR_FOR_1000 = 899_730_080          # 1,000 dollars: 1000 / 1.0003 * 0.9, rounded down


def change(db, user, **settings):
    return main.change_portfolio_account(schemas.PaperAccountSettings(**settings), user, db)


def account(db, user):
    return main.portfolio_account(user, db)


def convert(db, user, amount, source="USD", target="EUR", key=None):
    return main.convert_paper_cash(schemas.ConversionRequest(from_currency=source, to_currency=target, amount=amount),
                                   user, db, key)


def audited(db, user, action):
    db.rollback()
    return [row.metadata_json for row in db.execute(select(models.AuditLog).where(
        models.AuditLog.user_id == user.id, models.AuditLog.action == action)).scalars()]


class TestTheHomeCurrency:
    def test_there_and_back_moves_no_money_and_no_hold(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        placed = order(db, user, order_type="limit", limit_price=3_000.0, quantity=100)
        convert(db, user, 1_000)
        before = held(db, user), entries(db, user), trade(db, placed).holds
        in_dollars = account(db, user)
        for home in ("EUR", "JPY", "USD"):
            assert change(db, user, home_currency=home)["home_currency"] == home
            assert (held(db, user), entries(db, user), trade(db, placed).holds) == before
            assert account(db, user)["currency"] == home
        assert account(db, user) == in_dollars
        main.cancel_order(placed["order_id"], user, db)
        assert {c: reserved for c, (_, reserved) in held(db, user).items()} == {"USD": 0, "EUR": 0}

    def test_everything_is_counted_in_it(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)                                     # 200 dollars and 6 cents
        change(db, user, home_currency="EUR")
        quote("7203.T", 3_300.0, "JPY")
        seen = account(db, user)
        assert (seen["currency"], seen["initial_cash"]) == ("EUR", 90_000)
        assert seen["cash"] == pytest.approx(99_799.94 * 0.9)
        assert seen["positions_value"] == pytest.approx(33_000 / 150 * 0.9)
        assert seen["total_pnl"] == pytest.approx((20 - 0.06) * 0.9)
        assert [(b["currency"], b["value"]) for b in seen["balances"]] == [
            ("JPY", 0), ("USD", pytest.approx(99_799.94 * 0.9))]
        (row,) = main.positions(user, db)
        assert (row["home_currency"], row["currency"]) == ("EUR", "JPY")
        assert (row["market_value"], row["unrealized_pnl"]) == (198.0, 18.0)
        metrics = main.risk_metrics(user, db)
        assert (metrics["home_currency"], metrics["equity_curve"][0]) == ("EUR", 90_000)
        export = list(csv.DictReader(io.StringIO(main.export_portfolio(user, db).body.decode())))
        assert (export[0]["market_value"], export[0]["value_currency"]) == ("198.0", "EUR")
        assert "home_currency" not in {r["asset"] for r in export}

    def test_the_position_limit_is_counted_in_it(self, db, user, quote, rates):
        """5% of 90,000 euros."""
        change(db, user, home_currency="EUR")
        quote("AAPL", 100.0)
        assert "position to 4,590.00 EUR, above the 5% per-asset limit (4,500.00 EUR" in refused(
            db, user, asset="AAPL", quantity=51)[1]
        assert order(db, user, asset="AAPL", quantity=50)["status"] == "FILLED"

    def test_it_is_the_first_that_a_buy_converts(self, db, user, quote, rates):
        convert(db, user, 1_000)
        change(db, user, home_currency="EUR")
        quote("7203.T", 3_000.0, "JPY")
        placed = order(db, user, order_type="limit", limit_price=2_000.0, quantity=1)
        assert set(trade(db, placed).holds) == {"EUR"}
        change(db, user, home_currency="USD")
        assert set(trade(db, order(db, user, order_type="limit", limit_price=2_000.0)).holds) == {"USD"}

    def test_one_without_a_usable_rate_is_refused_and_nothing_changes(self, db, user, rates):
        rates.set(EUR=None)
        with pytest.raises(HTTPException) as answer:
            change(db, user, home_currency="EUR", after_sale="convert")
        assert answer.value.status_code == 503 and "the home currency was not changed" in answer.value.detail
        assert fx_sheets.terms(db, user.id) == fx_sheets.Terms()
        assert audited(db, user, "PAPER_SETTINGS_CHANGED") == []

    def test_it_is_valued_at_the_last_saved_rate_while_there_is_none(self, db, user, quote, rates):
        """No euro was ever converted: the change of home saved the rate."""
        change(db, user, home_currency="EUR")
        rates.set(EUR=None)
        seen = account(db, user)
        assert (seen["cash"], seen["rates_stale"]) == (90_000, True)
        quote("AAPL", 100.0)
        # The limit on a position cannot be checked in euros, even for a buy in dollars.
        assert refused(db, user, asset="AAPL")[0] == 503
        rates.set()
        assert order(db, user, asset="AAPL")["status"] == "FILLED"
        rates.set(EUR=None)
        assert order(db, user, asset="AAPL", side="sell")["status"] == "FILLED"

    def test_a_fill_saves_the_rate_of_a_home_that_is_not_the_dollar(self, db, user, quote, rates):
        change(db, user, home_currency="EUR")
        quote("AAPL", 100.0)
        order(db, user, asset="AAPL")
        entry = db.execute(select(models.PaperEntry).where(models.PaperEntry.reason == "buy")).scalar_one()
        assert "EUR" in db.get(models.FxSheet, entry.sheet_id).rates

    def test_a_resting_dollar_order_saves_it_too(self, db, user, quote, rates):
        """The sweeper fills it, with no sheet from a request."""
        change(db, user, home_currency="EUR")
        quote("AAPL", 100.0)
        order(db, user, asset="AAPL", order_type="limit", limit_price=90.0)
        quote("AAPL", 89.0)
        assert [outcome.status for _, outcome in paper_broker.process_open_orders(db)] == ["FILLED"]
        entry = db.execute(select(models.PaperEntry).where(models.PaperEntry.reason == "buy")).scalar_one()
        assert "EUR" in db.get(models.FxSheet, entry.sheet_id).rates


class TestSettings:
    def test_only_what_is_given_changes(self, db, user, rates):
        assert change(db, user, after_sale="convert") == {
            "home_currency": "USD", "after_sale": "convert", "fx_spread": 0.0003}
        change(db, user, home_currency="GBP")
        assert change(db, user, fx_spread="0.001") == {
            "home_currency": "GBP", "after_sale": "convert", "fx_spread": 0.001}
        assert change(db, user, fx_spread=None)["fx_spread"] == 0.0003
        seen = account(db, user)
        assert (seen["currency"], seen["after_sale"], seen["fx_spread"]) == ("GBP", "convert", 0.0003)
        assert len(audited(db, user, "PAPER_SETTINGS_CHANGED")) == 4

    def test_nothing_given_changes_nothing(self, db, user, rates):
        assert change(db, user) == {"home_currency": "USD", "after_sale": "keep", "fx_spread": 0.0003}
        assert audited(db, user, "PAPER_SETTINGS_CHANGED") == [] and rates.taken == 0

    def test_the_same_home_again_needs_no_rate(self, db, user, rates):
        """A form that sends every setting must not fail while its rate is out."""
        change(db, user, home_currency="EUR")
        rates.set(EUR=None)
        assert change(db, user, home_currency="EUR", after_sale="convert")["after_sale"] == "convert"

    def test_the_spread_is_what_a_conversion_costs(self, db, user, quote, rates):
        change(db, user, fx_spread=0)
        assert convert(db, user, 100)["received"] == 90
        change(db, user, fx_spread="0.05")
        assert convert(db, user, 105)["received"] == 90
        quote("7203.T", 3_000.0, "JPY")
        order(db, user)
        assert ("convert", "USD", -21 * MILLION) in entries(db, user)

    def test_a_spread_changed_while_a_buy_rests_leaves_its_hold(self, db, user, quote, rates):
        quote("7203.T", 3_300.0, "JPY")
        placed = order(db, user, order_type="limit", limit_price=3_000.0)
        assert trade(db, placed).holds == {"USD": 20_006_000}
        change(db, user, fx_spread="0.05", home_currency="EUR", after_sale="convert")
        assert paper_broker.fill_order(db, trade(db, placed), 3_000.0).status == "FILLED"
        assert held(db, user) == {"JPY": (0, 0), "USD": (START - 21 * MILLION, 0)}

    def test_a_dollar_account_never_waits_for_a_rate(self, db, user, quote, rates):
        """Nor does choosing what happens after a sale, or a spread."""
        change(db, user, home_currency="USD", after_sale="convert", fx_spread="0.01")
        quote("AAPL", 100.0)
        order(db, user, asset="AAPL", quantity=2)
        order(db, user, asset="AAPL", side="sell")
        order(db, user, asset="AAPL", order_type="limit", limit_price=90.0)
        account(db, user), main.positions(user, db), main.risk_metrics(user, db)
        main.paper_statement_page(None, None, 50, user, db)
        assert rates.taken == 0
        assert held(db, user) == {"USD": (START - 100 * MILLION, 90 * MILLION)}
        assert entries(db, user) == [OPENING, ("buy", "USD", -200 * MILLION), ("sell", "USD", 100 * MILLION)]


class TestAfterASale:
    @pytest.fixture
    def shares(self, db, user, quote, rates):
        """Ten bought at 3,000 yen, and sales to be converted from now on."""
        quote("7203.T", 3_000.0, "JPY")
        order(db, user, quantity=10)
        change(db, user, after_sale="convert")
        return held(db, user)["USD"][0]

    def test_what_it_brings_in_goes_home(self, db, user, rates, shares):
        placed = order(db, user, side="sell", quantity=10)
        got = 199_940_017           # 30,000 yen / 150 / 1.0003, rounded down
        assert entries(db, user)[-3:] == [("sell", "JPY", 30_000 * MILLION), ("convert", "JPY", -30_000 * MILLION),
                                          ("convert", "USD", got)]
        assert held(db, user) == {"JPY": (0, 0), "USD": (shares + got, 0)}
        last = db.execute(select(models.PaperEntry).order_by(models.PaperEntry.id.desc()).limit(3)).scalars().all()
        assert {(e.trade_id, e.conversion_id) for e in last} == {(placed["order_id"], None)}
        assert len({e.sheet_id for e in last}) == 1 and last[0].sheet_id

    def test_home_is_the_account_s_not_the_dollar(self, db, user, rates, shares):
        change(db, user, home_currency="GBP")
        order(db, user, side="sell", quantity=10)
        assert held(db, user) == {"JPY": (0, 0), "USD": (shares, 0), "GBP": (159_952_014, 0)}

    def test_a_sale_in_the_home_currency_converts_nothing(self, db, user, rates, shares):
        change(db, user, home_currency="JPY")
        order(db, user, side="sell", quantity=10)
        assert held(db, user) == {"JPY": (30_000 * MILLION, 0), "USD": (shares, 0)}

    def test_without_a_rate_it_still_fills_and_says_the_money_was_kept(self, db, user, rates, shares):
        rates.set(JPY=None)
        placed = order(db, user, side="sell", quantity=10)
        assert placed["status"] == "FILLED"
        assert held(db, user) == {"JPY": (30_000 * MILLION, 0), "USD": (shares, 0)}
        entry = db.query(models.AuditLog).filter_by(resource_id=placed["order_id"], action="ORDER_FILLED").one()
        assert "the JPY from this sale was not converted" in entry.metadata_json["reason"]

    def test_a_resting_one_converts_when_the_sweeper_fills_it(self, db, user, quote, rates, shares):
        order(db, user, side="sell", quantity=10, order_type="limit", limit_price=3_300.0)
        quote("7203.T", 3_300.0, "JPY")
        assert [outcome.status for _, outcome in paper_broker.process_open_orders(db)] == ["FILLED"]
        assert held(db, user) == {"JPY": (0, 0), "USD": (shares + 219_934_019, 0)}

    def test_only_what_it_brought_in_is_converted(self, db, user, quote, rates, shares):
        """Not the yen there were, nor the part another order holds."""
        convert(db, user, "20.006", target="JPY")
        placed = order(db, user, order_type="limit", limit_price=1_000.0)
        assert held(db, user)["JPY"] == (3_000 * MILLION, 1_000 * MILLION)
        order(db, user, side="sell", quantity=10)
        assert held(db, user)["JPY"] == (3_000 * MILLION, 1_000 * MILLION)
        assert trade(db, placed).holds == {"JPY": 1_000 * MILLION}

    def test_one_too_small_to_convert_is_kept(self, db, user, rates, shares):
        """A hundred millionths of a yen come to no millionth of a dollar."""
        row = models.Trade(user_id=user.id, asset="7203.T", side="sell", quantity="0.0001", status="ACCEPTED",
                           order_type="limit", limit_price=1, currency="JPY", price_unit="JPY")
        db.add(row)
        db.commit()
        assert paper_broker.fill_order(db, row, 1.0).status == "FILLED"
        assert held(db, user) == {"JPY": (100, 0), "USD": (shares, 0)}


class TestConversions:
    def test_one_moves_both_balances_and_says_at_what_rate(self, db, user, rates):
        made = convert(db, user, 1_000)
        assert (made["from_currency"], made["amount"], made["to_currency"], made["received"], made["rate"]) == (
            "USD", 1_000, "EUR", 899.73008, 0.9)
        assert held(db, user) == {"USD": (START - 1_000 * MILLION, 0), "EUR": (EUR_FOR_1000, 0)}
        assert entries(db, user)[1:] == [("convert", "USD", -1_000 * MILLION), ("convert", "EUR", EUR_FOR_1000)]
        assert audited(db, user, "PAPER_CONVERSION") == [made]

    def test_a_repeated_request_gets_the_one_that_was_made(self, db, user, rates):
        made = convert(db, user, 1_000, key="convert-0001")
        rates.set(EUR=None)
        assert convert(db, user, 1_000, key="convert-0001") == made
        assert held(db, user)["EUR"] == (EUR_FOR_1000, 0) and len(audited(db, user, "PAPER_CONVERSION")) == 1

    def test_its_key_is_no_good_for_another(self, db, user, rates):
        convert(db, user, 1_000, key="convert-0001")
        before = held(db, user)
        for other in ({"amount": 999}, {"amount": 1_000, "target": "GBP"},
                      {"amount": 1_000, "source": "EUR", "target": "USD"}):
            with pytest.raises(HTTPException) as answer:
                convert(db, user, key="convert-0001", **other)
            assert answer.value.status_code == 409 and held(db, user) == before, other

    def test_another_user_may_use_the_same_key(self, db, user, rates):
        other = make_user(db)
        convert(db, user, 1_000, key="convert-0001")
        convert(db, other, 500, key="convert-0001")
        assert held(db, user)["USD"][0] == START - 1_000 * MILLION
        assert held(db, other)["USD"][0] == START - 500 * MILLION

    def test_without_a_key_each_request_is_one(self, db, user, rates):
        assert convert(db, user, 1_000)["conversion_id"] != convert(db, user, 1_000)["conversion_id"]
        assert held(db, user)["EUR"] == (2 * EUR_FOR_1000, 0)

    def test_what_an_open_order_holds_cannot_be_converted(self, db, user, quote, rates):
        quote("AAPL", 100.0)
        order(db, user, asset="AAPL", order_type="limit", limit_price=90.0, quantity=10)
        with pytest.raises(HTTPException) as answer:
            convert(db, user, "99100.000001")
        assert answer.value.status_code == 400 and "$99,100.00 available" in answer.value.detail
        convert(db, user, 99_100)
        assert held(db, user)["USD"] == (900 * MILLION, 900 * MILLION)

    def test_what_cannot_be_converted_moves_nothing(self, db, user, rates):
        rates.set(INR=None)
        for asked, code, why in (({"amount": 1, "source": "THB"}, 400, "0.00 THB available"),
                                 ({"amount": 1, "target": "INR"}, 503, "nothing was converted"),
                                 ({"amount": "0.000001"}, 400, "too little to convert into EUR")):
            with pytest.raises(HTTPException) as answer:
                convert(db, user, **asked)
            assert not db.in_transaction()
            assert answer.value.status_code == code and why in answer.value.detail
            assert held(db, user) == {"USD": (START, 0)} and entries(db, user) == [OPENING]

    def test_the_same_request_twice_at_once_converts_once(self, engine, db, user, rates, monkeypatch):
        """All six find that it was not made yet, and then wait for the rates."""
        paper_broker.get_or_create_balance(db, user.id)
        user_id, sessions, together, answers = user.id, sessionmaker(bind=engine), threading.Barrier(6), []
        db.rollback()

        def fetch():
            together.wait(30)
            return rates.now
        monkeypatch.setattr(fx_rates, "current_sheet", fetch)

        def ask():
            with sessions() as s:
                answers.append(paper_broker.convert(s, user_id, "convert-0001", "USD", "EUR", 1_000 * MILLION))
        threads = [threading.Thread(target=ask) for _ in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert sorted(new for _, new in answers) == [False] * 5 + [True]
        assert len({made["converted_at"] for made, _ in answers}) == 1
        assert held(db, user) == {"USD": (START - 1_000 * MILLION, 0), "EUR": (EUR_FOR_1000, 0)}

    def test_conversions_fills_and_changes_of_settings_at_once_add_up(self, engine, db, user, rates):
        """Whatever order they come in: no deadlock and no lost cash (``db``
        checks the ledger), and nothing held once nothing is open."""
        paper_broker.get_or_create_balance(db, user.id)
        user_id, sessions, failed = user.id, sessionmaker(bind=engine), []
        db.rollback()

        def work(kind):
            try:
                with sessions() as s:
                    for i in range(10):
                        if kind == "settings":
                            paper_broker.change_terms(s, user_id, {
                                "home_currency": ("EUR", "JPY", "USD")[i % 3], "after_sale": ("convert", "keep")[i % 2]})
                        elif kind == "convert":
                            key = f"convert-{threading.get_ident()}-{i}"
                            if i % 2 == 0:
                                paper_broker.convert(s, user_id, key, "USD", "JPY", 10 * MILLION)
                                continue
                            try:
                                paper_broker.convert(s, user_id, key, "JPY", "USD", 10 * MILLION)
                            except paper_broker.ConversionRefused as exc:     # a buy may have spent them first
                                assert "insufficient available cash" in str(exc)
                        else:
                            for side in ("buy", "sell"):
                                row = models.Trade(user_id=user_id, asset="7203.T", side=side, quantity=1,
                                                   status="ACCEPTED", order_type="limit", limit_price=3_000,
                                                   currency="JPY", price_unit="JPY")
                                if side == "buy":
                                    row.holds = paper_broker.try_reserve(s, user_id, 3_000 * MILLION, "JPY", rates.now)
                                s.add(row)
                                s.commit()
                                assert paper_broker.fill_order(s, row, 3_000.0).status == "FILLED"
            except Exception as exc:
                failed.append(repr(exc))
        threads = [threading.Thread(target=work, args=(k,)) for k in ("settings", "convert", "convert", "fill", "fill")]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert failed == []
        assert all(reserved == 0 <= cash for cash, reserved in held(db, user).values())

    def test_a_new_home_and_a_fill_at_the_same_new_rates_do_not_deadlock(self, engine, db, user, rates):
        """Both save the sheet, and one that is being saved elsewhere is
        waited for: so whoever does it holds the account first, as a fill
        does."""
        paper_broker.get_or_create_balance(db, user.id)
        user_id, sessions, failed = user.id, sessionmaker(bind=engine), []
        db.rollback()

        def move_home():
            try:
                with sessions() as s:
                    paper_broker.change_terms(s, user_id, {"home_currency": "EUR"})
            except Exception as exc:
                failed.append(repr(exc))
        thread = threading.Thread(target=move_home)
        with sessions() as fill, engine.connect() as watch:
            fx_sheets.terms(fill, user_id, lock=True)
            thread.start()
            deadline = time.monotonic() + 20
            while not watch.execute(text("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
                                         " AND application_name = current_setting('application_name')"
                                         " AND wait_event_type = 'Lock'")).scalar():
                watch.rollback()
                assert time.monotonic() < deadline and thread.is_alive()
                time.sleep(0.02)
            fx_sheets.record(fill, rates.now)
            fill.commit()
        thread.join(30)
        assert not thread.is_alive() and failed == []
        assert fx_sheets.terms(db, user_id).home == "EUR"

    def test_rates_are_fetched_with_nothing_locked(self, engine, db, user, rates, monkeypatch):
        free = []

        def fetch():
            assert not db.in_transaction()
            with engine.connect() as other:
                for table in ("paper_accounts", "paper_balances"):
                    free.append(len(other.execute(select(models.Base.metadata.tables[table])
                                                  .with_for_update(nowait=True)).all()))
            return rates.now
        monkeypatch.setattr(fx_rates, "current_sheet", fetch)
        convert(db, user, 10)
        change(db, user, home_currency="EUR")
        assert len(free) == 4 and all(free)


class TestTheRoutes:
    """Through HTTP: who may ask, and what is not even looked at."""

    def test_the_whole_way(self, client, db, user, rates):
        headers = session(client, user)
        changed = client.patch("/api/portfolio/account", json={"home_currency": "EUR", "fx_spread": 0}, headers=headers)
        assert (changed.status_code, changed.json()) == (
            200, {"home_currency": "EUR", "after_sale": "keep", "fx_spread": 0.0})
        made = client.post("/api/portfolio/conversions", headers={**headers, "Idempotency-Key": "convert-0001"},
                           json={"from_currency": "USD", "to_currency": "EUR", "amount": 100.1})
        assert made.status_code == 201 and made.json()["received"] == 90.09
        page = client.get("/api/portfolio/statement?limit=1&currency=EUR").json()
        assert page["next_before"] is None and page["entries"][0]["conversion_id"] == "convert-0001"

    def test_a_browser_needs_its_csrf_token_and_anyone_else_a_token(self, client, db, user, rates):
        asked = {"from_currency": "USD", "to_currency": "EUR", "amount": 1}
        for headers, code in ((session(client, user, csrf_for=False), 403), (None, 401)):
            if headers is None:
                client.cookies.clear()
            assert client.patch("/api/portfolio/account", json={"after_sale": "convert"}, headers=headers).status_code == code
            assert client.post("/api/portfolio/conversions", json=asked, headers=headers).status_code == code
        assert client.get("/api/portfolio/statement").status_code == 401
        assert client.get("/api/portfolio/statement", headers=bearer(user)).status_code == 200
        assert fx_sheets.terms(db, user.id) == fx_sheets.Terms() and entries(db, user) == [OPENING]

    def test_settings_that_cannot_be(self, client, db, user, rates):
        for settings in (
                {"home_currency": "BRL"}, {"home_currency": "ILA"}, {"home_currency": "GBp"}, {"home_currency": "eur"},
                {"home_currency": None}, {"home_currency": "EURO"}, {"after_sale": "sell"}, {"fx_spread": -0.0001},
                {"fx_spread": 0.0501}, {"fx_spread": 0.0000001}, {"fx_spread": "NaN"}, {"cash_micros": 1}):
            answer = client.patch("/api/portfolio/account", json=settings, headers=session(client, user))
            assert (answer.status_code, rates.taken) == (422, 0), settings
        assert fx_sheets.terms(db, user.id) is None

    def test_conversions_and_statements_that_cannot_be(self, client, db, user, rates):
        for wrong in (
                {"to_currency": "USD"}, {"to_currency": "BRL"}, {"from_currency": "ILA"}, {"amount": 0}, {"amount": -1},
                {"amount": 0.0000001}, {"amount": 1e13}, {"amount": "Infinity"}, {"amount": None}, {"rate": 2}):
            answer = client.post("/api/portfolio/conversions", headers=session(client, user),
                                 json={"from_currency": "USD", "to_currency": "EUR", "amount": 1, **wrong})
            assert (answer.status_code, rates.taken) == (422, 0), wrong
        for query in ("currency=BRL", "currency=usd", "before=0", f"before={2**63}", "limit=0", "limit=201"):
            answer = client.get(f"/api/portfolio/statement?{query}", headers=bearer(user))
            assert answer.status_code == 422, query

    def test_a_key_that_is_none(self, client, db, user, rates, monkeypatch):
        headers = session(client, user)
        asked = {"from_currency": "USD", "to_currency": "EUR", "amount": 1}
        assert client.post("/api/portfolio/conversions", json=asked,
                           headers={**headers, "Idempotency-Key": "short"}).status_code == 400
        monkeypatch.setattr("backend.services.order_security.ENVIRONMENT", "production")
        answer = client.post("/api/portfolio/conversions", json=asked, headers=headers)
        assert (answer.status_code, answer.json()["detail"]) == (400, "Idempotency-Key is required for a conversion")


class TestTheStatement:
    @staticmethod
    def pages(db, user, limit, currency=None):
        seen, before = [], None
        while True:
            page = main.paper_statement_page(currency, before, limit, user, db)
            seen.append(page["entries"])
            if page["next_before"] is None:
                return seen
            # Each page starts further back, or this would never end.
            assert before is None or page["next_before"] < before
            before = page["next_before"]

    def test_every_movement_with_what_it_left(self, db, user, quote, rates):
        quote("7203.T", 3_000.0, "JPY")
        placed = order(db, user)
        convert(db, user, 1_000, key="convert-0001")
        everything = self.pages(db, user, 50)[0]
        assert [(e["reason"], e["currency"], e["amount"], e["balance"]) for e in everything] == [
            ("convert", "EUR", 899.73008, 899.73008), ("convert", "USD", -1_000, 98_979.994),
            ("buy", "JPY", -3_000, 0), ("convert", "JPY", 3_000, 3_000), ("convert", "USD", -20.006, 99_979.994),
            ("opening", "USD", 100_000, 100_000)]
        assert [e["conversion_id"] for e in everything] == ["convert-0001"] * 2 + [None] * 4
        assert [e["trade"] and e["trade"]["order_id"] for e in everything] == [
            None, None, *[placed["order_id"]] * 3, None]
        assert everything[2]["trade"] == {"order_id": placed["order_id"], "asset": "7203.T", "side": "buy",
                                          "quantity": 1, "filled_price": 3_000, "price_unit": "JPY"}
        assert (everything[2]["rate"]["per_dollar"], everything[2]["rate"]["source"]) == (150, "test")
        assert everything[5]["rate"] is None

    @pytest.mark.parametrize("currency", [None, "USD"])
    def test_pages_of_any_size_say_the_same(self, db, user, rates, currency):
        for _ in range(4):
            convert(db, user, 10)
        whole = self.pages(db, user, 200, currency)[0]
        assert len(whole) == (9 if currency is None else 5)
        for limit in (1, 2, 3, len(whole)):
            pages = self.pages(db, user, limit, currency)
            assert [e for page in pages for e in page] == whole
            assert all(len(page) == limit for page in pages[:-1]) and pages[-1]

    def test_it_is_the_user_s_own(self, db, user, rates):
        other = make_user(db)
        convert(db, other, 10)
        (page,) = self.pages(db, user, 50)
        assert [(e["reason"], e["balance"]) for e in page] == [("opening", 100_000)]


# ---------------------------------------------------------------------------
# Migration 0035
# ---------------------------------------------------------------------------

def step(engine, direction, revision):
    with engine.begin() as conn:
        getattr(command, direction)(database._alembic_config(conn), revision)


def write(engine, *statements):
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


ACCOUNT = "INSERT INTO paper_accounts (user_id, created_at, updated_at) VALUES ('{0}', now(), now())"
ENTRY = ("INSERT INTO paper_entries (user_id, currency, amount_micros, reason, trade_id, sheet_id, created_at)"
         " VALUES ('u', '{currency}', {amount}, '{reason}', {trade}, {sheet}, now())")


class TestMigration:
    @pytest.fixture
    def old(self, engine):
        """A database of the release before, in use."""
        step(engine, "downgrade", "0034")
        write(engine, "INSERT INTO users (id, email, password_hash) VALUES ('u', 'u@example.com', 'h'),"
                      " ('v', 'v@example.com', 'h')",
              ACCOUNT.format("u"),
              "INSERT INTO paper_balances (user_id, currency, cash_micros, reserved_micros, updated_at)"
              " VALUES ('u', 'USD', 0, 0, now())",
              "INSERT INTO trades (id, user_id, asset, side, quantity, status, currency, price_unit, filled_price)"
              " VALUES ('t', 'u', 'X', 'buy', 1, 'FILLED', 'JPY', 'JPY', 1)",
              "INSERT INTO fx_sheets (id, taken_at, rates) VALUES ('s', now(), '{}')")
        return engine

    BY_TRADE = ENTRY.format(currency="USD", amount=-1, reason="convert", trade="'t'", sheet="'s'")

    def test_every_account_keeps_what_applied_to_all(self, old):
        write(old, self.BY_TRADE)
        step(old, "upgrade", "0035")
        with sessionmaker(bind=old)() as s:
            assert fx_sheets.terms(s, "u") == fx_sheets.Terms()
        step(old, "downgrade", "0034")
        step(old, "upgrade", "0035")

    def test_the_release_before_goes_on_working(self, old):
        """Its statements, as it sends them."""
        step(old, "upgrade", "0035")
        write(old, ACCOUNT.format("v"), self.BY_TRADE)
        with sessionmaker(bind=old)() as s:
            assert fx_sheets.terms(s, "v") == fx_sheets.Terms()

    @pytest.mark.parametrize("use, undo, counts", [
        *((f"UPDATE paper_accounts SET {c} = {v}", f"UPDATE paper_accounts SET {c} = {d}",
           "1 paper accounts have settings of their own, and 0")
          for c, v, d in (("home_currency", "'EUR'", "'USD'"), ("after_sale", "'convert'", "'keep'"),
                          ("fx_spread", "0", "NULL"))),
        ("INSERT INTO paper_entries (user_id, currency, amount_micros, reason, conversion_id, sheet_id, created_at)"
         " VALUES ('u', 'USD', -1, 'convert', 'c', 's', now())", None, "0 paper accounts .* and 1 ledger entries"),
    ])
    def test_the_downgrade_refuses_what_it_cannot_represent(self, old, use, undo, counts):
        step(old, "upgrade", "0035")
        write(old, use)
        with pytest.raises(RuntimeError, match=counts):
            step(old, "downgrade", "0034")
        if undo:
            write(old, undo)
            step(old, "downgrade", "0034")

    def test_what_the_database_refuses(self, old):
        step(old, "upgrade", "0035")
        for wrong, constraint in (("home_currency = 'eur'", "ck_paper_accounts_home"),
                                  ("after_sale = 'both'", "ck_paper_accounts_after_sale"),
                                  ("fx_spread = -0.000001", "ck_paper_accounts_spread"),
                                  ("fx_spread = 0.050001", "ck_paper_accounts_spread")):
            with pytest.raises(IntegrityError, match=constraint):
                write(old, f"UPDATE paper_accounts SET {wrong}")
        entry = ("INSERT INTO paper_entries (user_id, currency, amount_micros, reason, trade_id, conversion_id, sheet_id,"
                 " created_at) VALUES ('u', '{}', {}, '{}', {}, {}, {}, now())")
        for values, constraint in ((("USD", -1, "convert", "NULL", "NULL", "'s'"), "ck_paper_entries_reason"),
                                   (("USD", -1, "convert", "'t'", "'c'", "'s'"), "ck_paper_entries_reason"),
                                   (("USD", -1, "convert", "NULL", "'c'", "NULL"), "ck_paper_entries_reason"),
                                   (("JPY", -1, "buy", "'t'", "'c'", "NULL"), "ck_paper_entries_conversion")):
            with pytest.raises(IntegrityError, match=constraint):
                write(old, entry.format(*values))
        by_hand = entry.format("USD", -1, "convert", "NULL", "'c'", "'s'")
        write(old, by_hand)
        with pytest.raises(IntegrityError, match="uq_paper_entries_conversion"):
            write(old, by_hand)

    @pytest.mark.parametrize("direction, start, end", [("upgrade", "0034", "0035"), ("downgrade", "0035", "0034")])
    def test_a_fill_under_way_does_not_deadlock_with_it(self, old, direction, start, end):
        if start == "0035":
            step(old, "upgrade", "0035")
        failed = []

        def migrate():
            try:
                step(old, direction, end)
            except DBAPIError as exc:
                failed.append(exc)
        thread = threading.Thread(target=migrate)
        with old.connect() as request:
            request.execute(text("SELECT 1 FROM paper_accounts WHERE user_id = 'u' FOR UPDATE"))
            thread.start()
            thread.join(1)
            assert thread.is_alive()
            request.execute(text(self.BY_TRADE))
            request.commit()
        thread.join(60)
        assert not thread.is_alive() and failed == []
        with old.connect() as conn:
            assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == end
            assert conn.execute(text("SELECT count(*) FROM paper_entries")).scalar() == 1
