# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The paper account's balances and its append-only ledger (R7-B2-3).

test_paper_account.py drives orders and their cash; here, that every
movement is an entry, that the database itself refuses a wrong one, and that
migration 0033 carries an account over to the cent and back.
"""
import json
import threading
import time

import pytest
from alembic import command
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import sessionmaker

from backend import database, manage, models
from backend.services import fx_rates, paper_broker, trading_service

MILLION = 1_000_000
START = 100_000 * MILLION


@pytest.fixture
def engine(make_engine):
    """Built by the migrations: the CHECKs and triggers are only there."""
    return make_engine(migrated=True)


@pytest.fixture
def db(engine):
    with sessionmaker(bind=engine)() as session:
        yield session
        session.rollback()
        assert paper_broker.ledger_mismatches(session) == []


@pytest.fixture
def user_id(db):
    u = models.User(email="ledger@example.com", password_hash="x")
    db.add(u)
    db.commit()
    return u.id


def resting(db, user_id, side="buy", quantity=1, price=100, **fields):
    """An accepted limit order, its cash reserved as order_entry does."""
    trade = models.Trade(**{"user_id": user_id, "asset": "AAPL", "side": side, "quantity": quantity,
                            "currency": "USD", "price_unit": "USD",
                            "order_type": "limit", "limit_price": price, "status": "ACCEPTED", **fields})
    paper_broker.get_or_create_balance(db, user_id)
    if side == "buy":
        trade.holds = paper_broker.try_reserve(
            db, user_id, paper_broker.cost_micros(quantity, price, fx_rates.unit("USD")), "USD")
    db.add(trade)
    db.commit()
    return trade


def entries(db, user_id):
    db.rollback()
    rows = db.execute(select(models.PaperEntry).where(models.PaperEntry.user_id == user_id)
                      .order_by(models.PaperEntry.id)).scalars()
    return [(e.reason, e.currency, e.amount_micros, e.trade_id) for e in rows]


def money(db, user_id):
    db.rollback()
    b = db.get(models.PaperBalance, (user_id, "USD"))
    return b.cash_micros, b.reserved_micros


OPENING = ("opening", "USD", START, None)


class TestOpening:
    def test_an_account_opens_with_a_balance_and_its_entry(self, db, user_id):
        balance = paper_broker.get_or_create_balance(db, user_id)
        assert (balance.currency, balance.cash_micros, balance.reserved_micros) == ("USD", START, 0)
        assert paper_broker.get_or_create_balance(db, user_id).cash_micros == START
        assert entries(db, user_id) == [OPENING]

    def test_first_views_at_once_open_it_once(self, engine, db, user_id):
        """GET sessions commit every statement (database.get_db)."""
        reads = sessionmaker(bind=engine.execution_options(isolation_level="AUTOCOMMIT"))
        together, seen = threading.Barrier(8), []

        def view():
            with reads() as s:
                together.wait(30)
                seen.append(paper_broker.get_or_create_balance(s, user_id).cash_micros)
        threads = [threading.Thread(target=view) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert seen == [START] * 8
        assert entries(db, user_id) == [OPENING]

    def test_a_failed_opening_leaves_no_account_even_in_a_read(self, engine, db, user_id, monkeypatch):
        monkeypatch.setattr(paper_broker, "OPENING_CURRENCY", "usd")          # the CHECK on balances refuses it
        with sessionmaker(bind=engine.execution_options(isolation_level="AUTOCOMMIT"))() as read:
            with pytest.raises(IntegrityError, match="ck_paper_balances_currency"):
                paper_broker.get_or_create_balance(read, user_id)
        assert db.get(models.PaperAccount, user_id) is None

    @pytest.mark.parametrize("side, held, moved", [("buy", 0, -90 * MILLION), ("sell", 5, 90 * MILLION)])
    def test_an_order_from_before_accounts_opens_one_when_it_fills(self, db, user_id, side, held, moved):
        """Its user has not looked at the account since, so none is stored."""
        if held:
            db.add(models.Trade(user_id=user_id, asset="AAPL", side="buy", quantity=held, status="FILLED", currency="USD",
                                filled_price=10, filled_at=models.utcnow()))
        trade = models.Trade(user_id=user_id, asset="AAPL", side=side, quantity=1, order_type="limit",
                             limit_price=90, status="ACCEPTED", currency="USD",
                             holds={} if side == "buy" else None)
        db.add(trade)
        db.commit()
        assert paper_broker.fill_order(db, trade, 90.0).status == "FILLED"
        opened = START - 10 * held * MILLION
        assert money(db, user_id) == (opened + moved, 0)
        assert entries(db, user_id) == [("opening", "USD", opened, None), (side, "USD", moved, trade.id)]


class TestMovements:
    def test_each_fill_is_one_entry_of_what_it_moved(self, db, user_id):
        buy = resting(db, user_id, quantity=3, price=100)
        assert money(db, user_id) == (START, 300 * MILLION)
        assert paper_broker.fill_order(db, buy, 99.5).status == "FILLED"
        assert money(db, user_id) == (START - 298_500_000, 0)
        sell = resting(db, user_id, side="sell", quantity=2, price=110)
        assert paper_broker.fill_order(db, sell, 110.25).status == "FILLED"
        assert money(db, user_id) == (START - 78 * MILLION, 0)
        assert entries(db, user_id) == [OPENING, ("buy", "USD", -298_500_000, buy.id),
                                        ("sell", "USD", 220_500_000, sell.id)]

    def test_only_the_traders_own_dollars_move(self, db, user_id):
        other = models.User(email="other@example.com", password_hash="x")
        db.add(other)
        db.flush()
        paper_broker.get_or_create_balance(db, user_id)
        db.add(models.PaperBalance(user_id=user_id, currency="JPY", cash_micros=9, reserved_micros=4))
        db.flush()
        db.add(models.PaperEntry(user_id=user_id, currency="JPY", amount_micros=9, reason="opening"))
        paper_broker.get_or_create_balance(db, other.id)
        kept = resting(db, other.id, quantity=2)
        buy, dropped = resting(db, user_id, quantity=3), resting(db, user_id)
        assert paper_broker.fill_order(db, buy, 100.0).status == "FILLED"
        assert paper_broker.close_order(db, dropped, "CANCELLED")
        assert paper_broker.fill_order(db, resting(db, user_id, side="sell"), 100.0).status == "FILLED"
        assert money(db, user_id) == (START - 200 * MILLION, 0)
        assert money(db, other.id) == (START, 200 * MILLION) and kept.status == "ACCEPTED"
        yen = db.get(models.PaperBalance, (user_id, "JPY"))
        assert (yen.cash_micros, yen.reserved_micros) == (9, 4)

    def test_what_moves_no_cash_leaves_no_entry(self, db, user_id):
        cancelled, gapped = resting(db, user_id), resting(db, user_id, quantity=900)
        oversold = resting(db, user_id, side="sell", quantity=1)
        assert paper_broker.close_order(db, cancelled, "CANCELLED")
        assert paper_broker.fill_order(db, gapped, 120.0).status == "REJECTED"        # $108,000
        assert paper_broker.fill_order(db, oversold, 100.0).status == "REJECTED"      # holds none
        assert paper_broker.fill_order(db, cancelled, 100.0).status == "NOT_OPEN"
        assert money(db, user_id) == (START, 0)
        assert entries(db, user_id) == [OPENING]

    def test_a_fill_that_rounds_to_nothing_is_still_recorded(self, db, user_id):
        tiny = resting(db, user_id, quantity=0.0000001, price=1)
        assert paper_broker.fill_order(db, tiny, 1.0).status == "FILLED"
        assert entries(db, user_id) == [OPENING, ("buy", "USD", 0, tiny.id)]

    def test_a_fill_that_fails_records_nothing(self, db, user_id, monkeypatch):
        trade = resting(db, user_id)

        def broken(*_):
            raise RuntimeError("positions rebuild failed")
        monkeypatch.setattr(paper_broker.portfolio_service, "rebuild_positions", broken)
        with pytest.raises(RuntimeError):
            paper_broker.fill_order(db, trade, 100.0)
        assert money(db, user_id) == (START, 100 * MILLION)
        assert entries(db, user_id) == [OPENING]

    @pytest.mark.parametrize("side", ["buy", "sell"])
    def test_a_fill_waits_for_the_account_row(self, engine, db, user_id, side):
        """What repair-positions holds while it rebuilds: a fill that did not
        take it would rebuild the same positions at the same time."""
        if side == "sell":
            paper_broker.fill_order(db, resting(db, user_id), 100.0)
        trade_id = resting(db, user_id, side=side).id
        db.rollback()
        sessions, done = sessionmaker(bind=engine), []

        def fill():
            with sessions() as s:
                done.append(paper_broker.fill_order(s, s.get(models.Trade, trade_id), 100.0).status)
        thread = threading.Thread(target=fill)
        with sessions() as holder:
            holder.execute(select(models.PaperAccount.user_id).with_for_update())
            thread.start()
            thread.join(1.0)
            waited = not done
            holder.rollback()
        thread.join(30)
        assert waited and done == ["FILLED"]

    def test_concurrent_fills_and_cancels_add_up(self, engine, db, user_id):
        ids = [resting(db, user_id, quantity=q, price=100).id for q in range(1, 13)]
        db.rollback()
        sessions, together = sessionmaker(bind=engine, expire_on_commit=False), threading.Barrier(12)

        def act(i, trade_id):
            with sessions() as s:
                trade = s.get(models.Trade, trade_id)
                together.wait(30)
                if i % 3:
                    paper_broker.fill_order(s, trade, 99.0)
                else:
                    paper_broker.close_order(s, trade, "CANCELLED")
        threads = [threading.Thread(target=act, args=pair) for pair in enumerate(ids)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        bought = sum(q for i, q in enumerate(range(1, 13)) if i % 3)
        assert money(db, user_id) == (START - bought * 99 * MILLION, 0)
        assert len(entries(db, user_id)) == 1 + 8

    def test_dollar_orders_ask_for_no_exchange_rate(self, db, user_id, monkeypatch):
        """conftest.py makes asking for a sheet an error."""
        monkeypatch.setattr(trading_service, "get_last_price", lambda asset: 90.0)
        trade = resting(db, user_id)
        assert [(t.id, o.status) for t, o in paper_broker.process_open_orders(db)] == [(trade.id, "FILLED")]
        assert paper_broker.account_snapshot(db, user_id, [])["cash"] == 100_000 - 90


class TestTheDatabaseRefuses:
    @pytest.fixture
    def trade_id(self, db, user_id):
        filled = resting(db, user_id)
        paper_broker.fill_order(db, filled, 100.0)
        return filled.id

    def test_a_change_to_an_entry(self, db, trade_id):
        for change in ("UPDATE paper_entries SET amount_micros = 1", "DELETE FROM paper_entries",
                       "TRUNCATE paper_entries"):
            with pytest.raises(DBAPIError, match="its rows are immutable"):
                db.execute(text(change))
            db.rollback()

    def test_an_entry_that_cannot_be(self, db, user_id, trade_id):
        for currency, amount, reason, trade, constraint in (
                ("USD", -1, "buy", trade_id, "uq_paper_entries_trade"),
                ("USD", 1, "sell", trade_id, "uq_paper_entries_trade"),
                ("USD", 1, "opening", None, "uq_paper_entries_opening"),
                ("EUR", 1, "opening", None, "fk_paper_entries_balance"),
                ("USD", 1, "sell", "no-such-trade", "fk_paper_entries_trade"),
                ("USD", 1, "buy", trade_id, "ck_paper_entries_reason"),
                ("USD", -1, "sell", trade_id, "ck_paper_entries_reason"),
                ("USD", 1, "sell", None, "ck_paper_entries_reason"),
                ("USD", 1, "opening", trade_id, "ck_paper_entries_reason"),
                ("USD", -1, "opening", None, "ck_paper_entries_reason"),
                ("USD", 1, "gift", None, "ck_paper_entries_reason")):
            with pytest.raises(IntegrityError, match=constraint):
                db.execute(models.PaperEntry.__table__.insert().values(
                    user_id=user_id, currency=currency, amount_micros=amount, reason=reason, trade_id=trade))
            db.rollback()

    def test_a_balance_that_is_not_covered(self, db, trade_id):
        for change in ("reserved_micros = cash_micros + 1", "reserved_micros = -1", "cash_micros = -1"):
            with pytest.raises(IntegrityError, match="ck_paper_balances_covered"):
                db.execute(text(f"UPDATE paper_balances SET {change}"))
            db.rollback()


class TestVerifyCommand:
    @pytest.fixture
    def sessions(self, make_engine):
        return sessionmaker(bind=make_engine(migrated=True))

    @pytest.fixture
    def spent(self, sessions):
        """A user who has bought $100 of shares."""
        with sessions() as s:
            u = models.User(email="verify@example.com", password_hash="x")
            s.add(u)
            s.commit()
            paper_broker.fill_order(s, resting(s, u.id), 100.0)
            return u.id

    def test_it_passes_a_ledger_that_adds_up_and_names_a_balance_that_does_not(self, sessions, spent, capsys):
        assert manage._verify_paper_ledger(sessions) == 0
        assert json.loads(capsys.readouterr().out) == {"valid": True, "mismatches": []}
        with sessions() as s:
            s.execute(text("UPDATE paper_balances SET cash_micros = cash_micros + 1"))
            s.commit()
        assert manage._verify_paper_ledger(sessions) == 1
        assert json.loads(capsys.readouterr().out) == {"valid": False, "mismatches": [
            {"user_id": spent, "currency": "USD", "cash_micros": START - 100 * MILLION + 1,
             "entries_micros": START - 100 * MILLION}]}

    def test_a_balance_without_entries_is_a_mismatch(self, sessions, spent):
        with sessions() as s:
            s.add(models.PaperBalance(user_id=spent, currency="EUR", cash_micros=5, reserved_micros=0))
            s.commit()
            assert [(m["currency"], m["entries_micros"]) for m in paper_broker.ledger_mismatches(s)] == [("EUR", 0)]

    def test_the_command_line_reaches_it(self, monkeypatch):
        monkeypatch.setattr(manage, "init_db", lambda: None)
        monkeypatch.setattr(manage, "_verify_paper_ledger", lambda sessions: 7)
        assert manage.main(["verify-paper-ledger"]) == 7


class TestMigration:
    """From a database of the release before, and back."""

    ACCOUNTS = {"rich": (123_456_789_012, 1_000_001), "empty": (0, 0), "all-reserved": (7, 7)}

    @pytest.fixture
    def old(self, make_engine):
        engine = make_engine(migrated=True)
        with engine.begin() as conn:
            command.downgrade(database._alembic_config(conn), "0032")
            for name, (cash, reserved) in self.ACCOUNTS.items():
                conn.execute(text("INSERT INTO users (id, email, password_hash) VALUES (:n, :e, 'h')"),
                             {"n": name, "e": f"{name}@example.com"})
                conn.execute(text("INSERT INTO paper_accounts (user_id, cash_micros, reserved_micros, created_at)"
                                  " VALUES (:n, :c, :r, now())"), {"n": name, "c": cash, "r": reserved})
            # A fill the opening entry does not replay: it is in the cash already.
            conn.execute(text("INSERT INTO trades (id, user_id, asset, side, quantity, status, filled_price)"
                              " VALUES ('t1', 'rich', 'AAPL', 'buy', 2, 'FILLED', 10)"))
        return engine

    @staticmethod
    def _upgrade(engine):
        """To 0033 only: what comes after it changes other tables."""
        with engine.begin() as conn:
            command.upgrade(database._alembic_config(conn), "0033")

    @staticmethod
    def _accounts(engine):
        with engine.connect() as conn:
            return {u: (c, r) for u, c, r in conn.execute(text(
                "SELECT user_id, cash_micros, reserved_micros FROM paper_accounts"))}

    def test_every_account_keeps_its_cash_there_and_back(self, old):
        assert self._accounts(old) == self.ACCOUNTS
        database.migrate(old)
        with sessionmaker(bind=old)() as s:
            for name, held in self.ACCOUNTS.items():
                assert money(s, name) == held
                assert entries(s, name) == [("opening", "USD", held[0], None)]
            sell = resting(s, "rich", side="sell", quantity=1, price=50)
            assert paper_broker.fill_order(s, sell, 50.0).status == "FILLED"
            assert paper_broker.ledger_mismatches(s) == []
        after = {**self.ACCOUNTS, "rich": (123_456_789_012 + 50 * MILLION, 1_000_001)}
        with old.begin() as conn:
            command.downgrade(database._alembic_config(conn), "0032")
        assert self._accounts(old) == after
        database.migrate(old)
        with sessionmaker(bind=old)() as s:
            assert {name: money(s, name) for name in after} == after
            assert entries(s, "rich") == [("opening", "USD", after["rich"][0], None)]

    # What a request does in one transaction while the schema changes: its
    # first step, then its second. {cash} is the table that holds the cash.
    BUSY = {
        "a fill": ("UPDATE trades SET status = 'FILLED', filled_price = 1 WHERE id = 't2'",
                   "UPDATE {cash} SET cash_micros = 42, reserved_micros = 0 WHERE user_id = 'rich'"),
        "a new order": ("UPDATE {cash} SET cash_micros = 42, reserved_micros = 0 WHERE user_id = 'rich'",
                        "INSERT INTO trades (id, user_id, asset, side, quantity, status)"
                        " VALUES ('t3', 'rich', 'AAPL', 'buy', 1, 'PENDING')"),
        "opening an account": ("SELECT count(*) FROM {cash}", "SELECT count(*) FROM trades"),
    }

    @pytest.mark.parametrize("request_", BUSY)
    @pytest.mark.parametrize("change", ["upgrade", "downgrade"])
    def test_a_request_under_way_neither_deadlocks_nor_loses_its_cash(self, old, change, request_):
        """The release before is still serving, or this one while it is undone:
        whichever table the request has first, the migration waits for the
        whole of it, holding nothing it needs."""
        with old.begin() as conn:
            conn.execute(text("INSERT INTO trades (id, user_id, asset, side, quantity, status)"
                              " VALUES ('t2', 'rich', 'AAPL', 'buy', 1, 'ACCEPTED')"))
        if change == "downgrade":
            self._upgrade(old)
        first, second = (step.format(cash="paper_accounts" if change == "upgrade" else "paper_balances")
                         for step in self.BUSY[request_])
        failed = []

        def migrate():
            try:
                if change == "upgrade":
                    self._upgrade(old)
                else:
                    with old.begin() as conn:
                        command.downgrade(database._alembic_config(conn), "0032")
            except DBAPIError as exc:
                failed.append(exc)

        thread = threading.Thread(target=migrate)
        with old.connect() as request, old.connect() as watch:
            request.execute(text(first))
            thread.start()
            deadline = time.monotonic() + 20
            while not watch.execute(text(
                    "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
                    " AND pid <> pg_backend_pid() AND query LIKE '%LOCK TABLE%'"
                    " AND wait_event_type IN ('Lock', 'Timeout')")).scalar():
                watch.rollback()
                assert time.monotonic() < deadline and thread.is_alive()
                time.sleep(0.02)
            watch.rollback()
            request.execute(text(second))
            request.commit()
        thread.join(60)
        assert not thread.is_alive() and failed == []

        rich = self.ACCOUNTS["rich"] if request_ == "opening an account" else (42, 0)
        if change == "downgrade":
            assert self._accounts(old) == {**self.ACCOUNTS, "rich": rich}
        else:
            with sessionmaker(bind=old)() as s:
                assert money(s, "rich") == rich
                assert paper_broker.ledger_mismatches(s) == []
