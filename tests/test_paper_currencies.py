# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Migration 0034 (R7-B2-4): what it makes of the trades there were, what the
database refuses from then on, and what an API process of the release before,
still running while it is applied, can and cannot do.

That release's statements are written out here as it sends them."""
import json
import threading
import time

import pytest
from alembic import command
from currency_helpers import sheet
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import sessionmaker

from backend import database, models
from backend.services import fx_rates, fx_sheets, paper_broker

MILLION = 1_000_000


def step(engine, direction, revision):
    with engine.begin() as conn:
        getattr(command, direction)(database._alembic_config(conn), revision)


def rows(engine, query, **values):
    with engine.connect() as conn:
        return [tuple(r) for r in conn.execute(text(query), values)]


def write(engine, *statements):
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


# id, side, quantity, type, limit, stop, status: what each held in 0033.
ORDERS = {
    "limit": ("buy", 2, "limit", 100, None, "ACCEPTED", 200 * MILLION),
    "stop": ("buy", 3, "stop", None, 50.5, "ACCEPTED", 151_500_000),
    "stop-limit": ("buy", 1, "stop_limit", 70, 60, "PENDING", 70 * MILLION),
    "rounded": ("buy", "0.333333", "limit", "0.0000025", None, "ACCEPTED", 1),
    "too-small": ("buy", "0.0001", "limit", "0.0001", None, "ACCEPTED", 0),
    "market": ("buy", 1, "market", None, None, "PENDING", 0),
    "sale": ("sell", 5, "limit", 200, None, "ACCEPTED", None),
    "cancelled": ("buy", 5, "limit", 200, None, "CANCELLED", None),
    "bought": ("buy", 5, "market", None, None, "FILLED", None),
}
RESERVED = sum(o[-1] or 0 for o in ORDERS.values())


@pytest.fixture
def old(make_engine):
    """A database of the release before, in use."""
    engine = make_engine(migrated=True)
    step(engine, "downgrade", "0033")
    write(engine, "INSERT INTO users (id, email, password_hash) VALUES ('u', 'u@example.com', 'h')",
          "INSERT INTO paper_accounts (user_id, created_at, updated_at) VALUES ('u', now(), now())",
          "INSERT INTO paper_balances (user_id, currency, cash_micros, reserved_micros, updated_at)"
          f" VALUES ('u', 'USD', 99000000000, {RESERVED}, now())",
          "INSERT INTO paper_entries (user_id, currency, amount_micros, reason, created_at)"
          " VALUES ('u', 'USD', 99000000000, 'opening', now())",
          "INSERT INTO positions (id, user_id, asset, quantity, avg_entry_price, realized_pnl)"
          " VALUES ('p', 'u', '7203.T', 5, 3000, 0)")
    with engine.begin() as conn:
        for name, (side, quantity, kind, limit, stop, status, _held) in ORDERS.items():
            conn.execute(text("INSERT INTO trades (id, user_id, asset, side, quantity, order_type, limit_price,"
                              " stop_price, status, filled_price, filled_at) VALUES (:id, 'u', '7203.T', :side, :q,"
                              " :kind, :limit, :stop, :status, :price, now())"),
                         {"id": name, "side": side, "q": quantity, "kind": kind, "limit": limit, "stop": stop,
                          "status": status, "price": 3000 if status == "FILLED" else None})
    return engine


@pytest.fixture
def new(old):
    step(old, "upgrade", "0034")
    return old


class TestThereAndBack:
    def test_every_trade_was_in_dollars_and_an_open_buy_holds_what_it_held(self, new):
        assert set(rows(new, "SELECT currency, price_unit FROM trades")) == {("USD", None)}
        assert rows(new, "SELECT currency, price_unit, quantity FROM positions") == [("USD", None, 5)]
        holds = dict(rows(new, "SELECT id, holds FROM trades"))
        assert holds == {name: None if held is None else {"USD": held} if held else {}
                         for name, (*_, held) in ORDERS.items()}

    def test_the_holds_are_what_the_release_before_would_release(self, new):
        """Closing every open buy leaves nothing reserved, and no less."""
        step(new, "upgrade", "head")        # the release that closes them reads columns later migrations add
        with sessionmaker(bind=new)() as s:
            for name, (side, *_, held) in ORDERS.items():
                if side == "buy" and held is not None:
                    assert paper_broker.close_order(s, s.get(models.Trade, name), "CANCELLED")
        assert rows(new, "SELECT cash_micros, reserved_micros FROM paper_balances") == [(99_000 * MILLION, 0)]

    def test_back_and_there_again_loses_nothing(self, new):
        before = rows(new, "SELECT id, asset, quantity, status, filled_price, holds::text FROM trades ORDER BY id")
        step(new, "downgrade", "0033")
        columns = {c for (c,) in rows(new, "SELECT column_name FROM information_schema.columns"
                                           " WHERE table_schema = current_schema()")}
        assert not columns & {"holds", "price_unit", "sheet_id", "rates"}
        step(new, "upgrade", "0034")
        assert rows(new, "SELECT id, asset, quantity, status, filled_price, holds::text FROM trades ORDER BY id") == before

    def test_the_downgrade_refuses_what_it_cannot_represent(self, new):
        trade = ("INSERT INTO trades (id, user_id, asset, side, quantity, status, currency, price_unit)"
                 " VALUES ('x', 'u', 'X', 'sell', 1, 'ACCEPTED', '{}', '{}')")
        for used, undo, counts in (
                ("INSERT INTO paper_balances (user_id, currency, cash_micros, reserved_micros, updated_at)"
                 " VALUES ('u', 'JPY', 0, 0, now())", "DELETE FROM paper_balances WHERE currency = 'JPY'",
                 "1 paper balances and 0 trades"),
                (trade.format("JPY", "JPY"), "DELETE FROM trades WHERE id = 'x'", "0 paper balances and 1 trades"),
                (trade.format("USD", "USX"), "DELETE FROM trades WHERE id = 'x'", "0 paper balances and 1 trades")):
            write(new, used)
            with pytest.raises(RuntimeError, match=counts):
                step(new, "downgrade", "0033")
            assert rows(new, "SELECT version_num FROM alembic_version") == [("0034",)]
            write(new, undo)
        step(new, "downgrade", "0033")

    def test_nor_an_entry_made_at_an_exchange_rate(self, new):
        with sessionmaker(bind=new)() as s:
            sheet_id = fx_sheets.record(s, sheet())
            s.commit()
        write(new, "INSERT INTO paper_entries (user_id, currency, amount_micros, reason, trade_id, sheet_id, created_at)"
                   f" VALUES ('u', 'USD', -1, 'convert', 'bought', '{sheet_id}', now())")
        with pytest.raises(RuntimeError, match="1 ledger entries used an exchange rate"):
            step(new, "downgrade", "0033")

    def test_dollar_trades_of_this_release_can_go_back(self, new):
        write(new, "INSERT INTO trades (id, user_id, asset, side, quantity, status, currency, price_unit)"
                   " VALUES ('dollars', 'u', 'AAPL', 'sell', 1, 'ACCEPTED', 'USD', 'USD')")
        step(new, "downgrade", "0033")


class TestTheReleaseBeforeStillRunning:
    """It fails, and no cash moves."""

    @staticmethod
    def attempt(engine, *statements):
        """The release's transaction: all of it, or none."""
        with engine.connect() as conn:
            for statement in statements:
                conn.execute(text(statement))
            conn.commit()

    def refused(self, engine, match, *statements):
        query = ("SELECT cash_micros, reserved_micros, (SELECT count(*) FROM paper_entries),"
                 " (SELECT string_agg(id || status, ',' ORDER BY id) FROM trades) FROM paper_balances")
        before = rows(engine, query)
        with pytest.raises(IntegrityError, match=match):
            self.attempt(engine, *statements)
        assert rows(engine, query) == before

    def test_it_places_no_order(self, new):
        self.refused(new, '"currency" of relation "trades"',
                     "UPDATE paper_balances SET reserved_micros = reserved_micros + 1 WHERE user_id = 'u'",
                     "INSERT INTO trades (id, user_id, asset, side, quantity, status)"
                     " VALUES ('n', 'u', '7203.T', 'buy', 1, 'PENDING')")

    def test_it_closes_no_open_buy(self, new):
        for status in ("CANCELLED", "REJECTED", "EXPIRED"):
            self.refused(new, "ck_trades_holds",
                         "UPDATE paper_balances SET reserved_micros = 0 WHERE user_id = 'u'",
                         f"UPDATE trades SET status = '{status}' WHERE id = 'limit' AND status IN ('PENDING', 'ACCEPTED')")

    def test_it_pays_no_yen_sale_in_dollars(self, new):
        write(new, "INSERT INTO trades (id, user_id, asset, side, quantity, status, currency, price_unit)"
                   " VALUES ('yen', 'u', '7203.T', 'sell', 1, 'ACCEPTED', 'JPY', 'JPY')")
        self.refused(new, "trade yen is not paid in USD",
                     "UPDATE trades SET status = 'FILLED', filled_price = 3300 WHERE id = 'yen'",
                     "UPDATE paper_balances SET cash_micros = cash_micros + 3300000000 WHERE user_id = 'u'",
                     "INSERT INTO paper_entries (user_id, currency, amount_micros, reason, trade_id, created_at)"
                     " VALUES ('u', 'USD', 3300000000, 'sell', 'yen', now())")

    def test_it_rebuilds_no_position(self, new):
        """So it fills no sale either, not even one in dollars."""
        self.refused(new, '"currency" of relation "positions"',
                     "UPDATE trades SET status = 'FILLED', filled_price = 200 WHERE id = 'sale'",
                     "UPDATE paper_balances SET cash_micros = cash_micros + 1000000000 WHERE user_id = 'u'",
                     "INSERT INTO paper_entries (user_id, currency, amount_micros, reason, trade_id, created_at)"
                     " VALUES ('u', 'USD', 1000000000, 'sell', 'sale', now())",
                     "DELETE FROM positions WHERE user_id = 'u'",
                     "INSERT INTO positions (id, user_id, asset, quantity, avg_entry_price, realized_pnl)"
                     " VALUES ('p2', 'u', 'AAPL', 1, 1, 0)")

    # A request of that release that began before the migration: its first
    # step, then its second, and whether the migration waits for it. A new
    # order has nothing the migration needs, so it is the one that fails.
    BUSY = {
        "a sale": (("UPDATE trades SET status = 'FILLED', filled_price = 200 WHERE id = 'sale'",
                    "INSERT INTO paper_entries (user_id, currency, amount_micros, reason, trade_id, created_at)"
                    " VALUES ('u', 'USD', 1000000000, 'sell', 'sale', now())"), True),
        "a statement of the ledger": (("SELECT count(*) FROM paper_entries", "SELECT count(*) FROM trades"), True),
        "a new order": (("UPDATE paper_balances SET reserved_micros = reserved_micros + 1 WHERE user_id = 'u'",
                         "INSERT INTO trades (id, user_id, asset, side, quantity, status)"
                         " VALUES ('n', 'u', 'AAPL', 'buy', 1, 'PENDING')"), False),
    }

    @pytest.mark.parametrize("request_", BUSY)
    def test_a_request_under_way_does_not_deadlock_with_the_migration(self, old, request_):
        (first, second), waits = self.BUSY[request_]
        failed = []

        def migrate():
            try:
                step(old, "upgrade", "0034")
            except DBAPIError as exc:
                failed.append(exc)
        thread = threading.Thread(target=migrate)
        with old.connect() as request:
            request.execute(text(first))
            thread.start()
            thread.join(1.5 if waits else 30)     # a busy machine is slow, not blocked
            assert thread.is_alive() is waits
            if waits:
                request.execute(text(second))
                request.commit()
            else:
                with pytest.raises(IntegrityError, match='"currency" of relation "trades"'):
                    request.execute(text(second))
                request.rollback()
        thread.join(60)
        assert not thread.is_alive() and failed == []
        assert rows(old, "SELECT version_num FROM alembic_version") == [("0034",)]
        ((reserved,),) = rows(old, "SELECT reserved_micros FROM paper_balances")
        assert reserved == RESERVED


class TestTheDatabaseRefuses:
    INSERT = ("INSERT INTO trades (id, user_id, asset, side, quantity, status, currency, price_unit, holds)"
              " VALUES ('x', 'u', 'X', '{side}', 1, '{status}', {currency}, {unit}, {holds})")

    def try_all(self, engine, cases, constraint):
        """Each case is one row: (its values, whether it may be stored)."""
        for values, allowed in cases:
            statement = text(self.INSERT.format(**{"side": "sell", "status": "ACCEPTED", "currency": "'USD'",
                                                   "unit": "'USD'", "holds": "NULL", **values}))
            with engine.connect() as conn:               # rolled back at the end
                if allowed:
                    conn.execute(statement)
                else:
                    with pytest.raises(IntegrityError, match=constraint):
                        conn.execute(statement)

    def test_a_currency_and_a_unit_that_do_not_go_together(self, new):
        fitting = [(u.currency, spelled) for spelled, u in fx_rates.UNITS.items()]
        wrong = [("GBp", "GBp"), ("JPY", "USD"), ("USD", "JPY"), ("GBP", "ZAc"), ("ZAR", "ZAC"), ("yen", "yen")]
        self.try_all(new, [({"currency": f"'{c}'", "unit": f"'{u}'"}, (c, u) in fitting) for c, u in fitting + wrong]
                     + [({"currency": "'USD'", "unit": "NULL"}, True), ({"currency": "'JPY'", "unit": "NULL"}, False)],
                     "ck_trades_currency")

    def test_holds_on_anything_but_an_open_buy(self, new):
        self.try_all(new, [({"side": side, "status": status, "holds": holds}, allowed) for side, status, holds, allowed in (
            ("buy", "ACCEPTED", "'{}'", True), ("buy", "PENDING", "NULL", False), ("buy", "ACCEPTED", "NULL", False),
            ("sell", "ACCEPTED", "'{}'", False), ("buy", "FILLED", "'{}'", False), ("buy", "FILLED", "NULL", True))],
                     "ck_trades_holds")

    def test_a_change_to_a_sheet_and_a_conversion_that_cannot_be(self, new):
        with sessionmaker(bind=new)() as s:
            sheet_id = fx_sheets.record(s, sheet())
            s.commit()
        for change in ("UPDATE fx_sheets SET taken_at = now()", "DELETE FROM fx_sheets", "TRUNCATE fx_sheets CASCADE"):
            with pytest.raises(DBAPIError, match="its rows are immutable"):
                write(new, change)
        entry = ("INSERT INTO paper_entries (user_id, currency, amount_micros, reason, trade_id, sheet_id, created_at)"
                 " VALUES ('u', 'USD', {amount}, 'convert', {trade}, {sheet}, now())")
        good = {"amount": -1, "trade": "'bought'", "sheet": f"'{sheet_id}'"}
        for wrong, constraint in (({"amount": 0}, "ck_paper_entries_reason"), ({"trade": "NULL"}, "ck_paper_entries_reason"),
                                  ({"sheet": "NULL"}, "ck_paper_entries_reason"),
                                  ({"sheet": "'none'"}, "fk_paper_entries_sheet")):
            with pytest.raises(IntegrityError, match=constraint):
                write(new, entry.format(**{**good, **wrong}))
        write(new, entry.format(**good))
        with pytest.raises(IntegrityError, match="uq_paper_entries_convert"):
            write(new, entry.format(**good))


class TestSavedSheets:
    def test_the_same_sheet_is_saved_once_and_reads_back_exactly(self, new):
        taken = sheet(1_798_000_000.25, JPY="150.123456789")
        with sessionmaker(bind=new)() as s:
            assert fx_sheets.record(s, taken) == fx_sheets.record(s, taken)
            other = fx_sheets.record(s, sheet(1_798_000_000.25, JPY="150.12345678"))
            s.commit()
            assert s.query(models.FxSheet).count() == 2
            back = fx_sheets._last_with(s, "JPY")
            assert back.taken_at == taken.taken_at and other
            assert fx_sheets._last_with(s, "THB") is None
        stored = dict(rows(new, "SELECT id, rates FROM fx_sheets"))
        assert "150.123456789" in json.dumps(stored)

    def test_the_last_one_with_that_currency_is_used(self, new):
        with sessionmaker(bind=new)() as s:
            for at, price in ((100.0, "150"), (300.0, None), (200.0, "160")):
                fx_sheets.record(s, sheet(at, JPY=price))
            s.commit()
            assert fx_sheets._last_with(s, "JPY").rates["JPY"].per_dollar == 160
            assert s.execute(select(models.FxSheet.id)).all()
