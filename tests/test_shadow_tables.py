# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A shadow deployment's sessions and intended orders (R7-3b-2): migration
0026's tables, which the database alone holds to their rules.

Each deployment is a real start of an approved version, made through the API
as in test_strategy_deployments; the sessions and orders are written straight
to the tables, as the strategy runtime will write them. A trigger stamps
``created_at`` with the database's clock, so the deadlines here are relative
to now.
"""
import datetime as dt
import importlib.util
import json
import math
import pathlib

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from backend import models
from test_strategy_approvals import client  # noqa: F401
from test_strategy_deployments import approved, start, stop
from test_trial_evaluations import Session, db, make_user, market, register, strategy  # noqa: F401

JSON_COLUMNS = ("end_state", "dataset_ids", "labels", "markets", "provenance", "risk")
# The database holds a session's provenance and risk to being objects; what is
# in them is shadow_runs' to check (test_shadow_provenance, test_shadow_runs).
PROVENANCE = {"scheme": "qs-shadow-provenance-v1", "primary": "yahoo", "tolerance_bp": 100.0, "symbols": []}
RISK = {"equity_exhausted": False, "max_position_share": 1 / 3}


def hours_from_now(hours: float) -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=hours)


def deployed(client, db, monkeypatch):
    """A running shadow deployment: (user, version id, start id)."""
    user, version_id, approval = approved(client, db, monkeypatch)
    response = start(client, user, approval["id"])
    assert response.status_code == 201, response.text
    return user, version_id, response.json()["id"]


def session_row(user, version_id, deployment_id, **changes):
    row = {"id": "s1", "deployment_id": deployment_id, "user_id": user.id, "strategy_version_id": version_id,
           "deployment_action": "started", "seq": 1, "follows": None, "as_of": "2026-12-14",
           "previous_as_of": None, "engine_version": "qs-event-engine-1",
           "end_state": '{"version": 1, "cash": 100000.0}', "dataset_ids": '["ds-1"]', "bars_sha256": "a" * 64,
           "job_id": "job-1", "deadline_at": hours_from_now(1), "late": False, "markets": '["US"]',
           "execution_environment": "SIMULATION", "fill_model": "next_bar_close", "labels": "[]",
           "provenance": json.dumps(PROVENANCE), "risk": json.dumps(RISK)}
    return {**row, **changes}


def order_row(deployment_id, **changes):
    row = {"id": "o1", "deployment_id": deployment_id, "as_of": "2026-12-14", "symbol": "AAPL", "quantity": 10.0,
           "reference_close": 150.25, "quote_price": None, "quote_at": None, "quote_source": None,
           "execution_environment": "SIMULATION", "fill_model": "next_bar_close"}
    return {**row, **changes}


def insert(db, table, values):
    columns = ", ".join(values)
    params = ", ".join(f"CAST(:{c} AS json)" if c in JSON_COLUMNS else f":{c}" for c in values)
    db.execute(text(f"INSERT INTO {table} ({columns}) VALUES ({params})"), values)


def refuser(db, table, base):
    """``refused(**changes)``: the row with those changes is refused, inside a
    savepoint, so the rest of the transaction stands."""
    def refused(error=DBAPIError, **changes):
        savepoint = db.begin_nested()
        with pytest.raises(error):  # IntegrityError, or a JSON function's error on a non-array
            insert(db, table, {**base, **changes})
        savepoint.rollback()
    return refused


def sessions(db):
    db.rollback()
    return db.execute(select(models.ShadowSession.deployment_id, models.ShadowSession.seq,
                             models.ShadowSession.as_of, models.ShadowSession.late)
                      .order_by(models.ShadowSession.created_at, models.ShadowSession.seq)).all()


def test_the_database_refuses_a_session_its_deployment_does_not_run(client, db, market, monkeypatch):
    user, version_id, deployment_id = deployed(client, db, monkeypatch)
    other_version = register(db, user, strategy(**{"signal.fast": 10, "signal.slow": 40}))
    mallory = make_user(db, "mallory@example.com")
    base = session_row(user, version_id, deployment_id)
    refused = refuser(db, "shadow_sessions", base)

    refused(deployment_id="no-such-deployment")
    refused(user_id=mallory.id)  # not hers
    refused(strategy_version_id=other_version)  # another version's start
    refused(deployment_action="stopped")  # a session runs under a start
    refused(engine_version="")
    refused(job_id="")
    refused(bars_sha256="A" * 64)  # lower-case hex
    refused(bars_sha256="a" * 63)
    refused(end_state='[{"version": 1}]')  # the engine's state is an object
    refused(dataset_ids="[]")  # it read at least one dataset
    refused(dataset_ids='{"ds-1": true}')
    refused(labels='{"currency_mixed": true}')
    refused(markets="[]")  # its date was judged by at least one market's calendar
    refused(markets='{"US": true}')
    refused(markets=None)
    refused(execution_environment="LIVE")
    refused(fill_model="next_bar_open")
    refused(deadline_at=None)  # no deadline, so no answer to whether it is late
    refused(IntegrityError, provenance=None)  # migration 0028: every session says where its closes came from
    for provenance in ("null", "[]", '"verified"', "1"):
        refused(IntegrityError, provenance=provenance)
    for risk in (None, "null", "[]", '"none"', "1"):  # migration 0030: and what the engine measured
        refused(IntegrityError, risk=risk)
    refused(IntegrityError, execution_environment="LIVE")  # a plain constraint error, not a function's

    # Where the trigger does not fire (replication), the CHECK still holds a
    # row's late flag to its stamps.
    savepoint = db.begin_nested()
    db.execute(text("SET LOCAL session_replication_role = replica"))
    with pytest.raises(IntegrityError, match="ck_shadow_sessions_late"):
        insert(db, "shadow_sessions", {**base, "deadline_at": hours_from_now(-1), "late": False,
                                       "created_at": hours_from_now(0), "write_txid": 1})
    savepoint.rollback()

    # The database decides lateness by its own clock, whatever the writer
    # says: a row claiming to be late before its deadline is stored on time,
    # and one claiming to be on time after it, backdated, is stored late.
    insert(db, "shadow_sessions", {**base, "late": True})
    db.commit()
    insert(db, "shadow_sessions", session_row(user, version_id, deployment_id, id="s-late", seq=2, follows=1,
                                              as_of="2026-12-15", previous_as_of="2026-12-14",
                                              deadline_at=hours_from_now(-1), late=False,
                                              created_at=hours_from_now(-2)))
    db.commit()
    assert sessions(db) == [(deployment_id, 1, dt.date(2026, 12, 14), False),
                            (deployment_id, 2, dt.date(2026, 12, 15), True)]
    stamped = db.execute(select(models.ShadowSession.created_at).where(models.ShadowSession.id == "s-late")
                         ).scalar_one()
    assert abs(stamped - dt.datetime.now(dt.timezone.utc)) < dt.timedelta(minutes=5)  # not the writer's

    # A stopped deployment's start still names its sessions; its stop row
    # never does.
    assert stop(client, user, deployment_id).status_code == 201
    stop_id = db.execute(select(models.StrategyDeployment.id).where(
        models.StrategyDeployment.action == "stopped")).scalar_one()
    refused(id="s-stop", deployment_id=stop_id)
    refused(id="s-stop", deployment_id=stop_id, deployment_action="stopped")


def test_sessions_continue_one_book_in_date_order(client, db, market, monkeypatch):
    user, version_id, deployment_id = deployed(client, db, monkeypatch)

    def nth(seq, as_of, previous=None, **changes):
        return session_row(user, version_id, deployment_id, id=f"s{seq}-{as_of}", seq=seq,
                           follows=seq - 1 if seq > 1 else None, as_of=as_of, previous_as_of=previous, **changes)

    refused = refuser(db, "shadow_sessions", nth(1, "2026-12-10"))
    refused(seq=0)
    refused(seq=2, follows=1, previous_as_of="2026-12-09")  # nothing to follow yet
    refused(follows=1)  # the first session follows nothing
    refused(previous_as_of="2026-12-09")
    insert(db, "shadow_sessions", nth(1, "2026-12-10"))
    db.commit()

    refused(**nth(1, "2026-12-11"))  # a second first session: two books
    refused(**nth(2, "2026-12-11", "2026-12-09"))  # it follows a session dated 12-10, not 12-09
    refused(**nth(2, "2026-12-10", "2026-12-10"))  # dated after the session it follows
    refused(**nth(2, "2026-12-09", "2026-12-10"))
    refused(**nth(2, "2026-12-11"))  # it names the date it follows (else the foreign key checks nothing)
    refused(**{**nth(2, "2026-12-11", "2026-12-10"), "follows": None})  # a gap in the chain
    refused(**{**nth(3, "2026-12-11", "2026-12-10"), "follows": 1})
    insert(db, "shadow_sessions", nth(2, "2026-12-11", "2026-12-10"))
    db.commit()

    # A restart, retry or second worker writing the same next session, or
    # another session from the same book, is refused: the book continues once.
    refused(**{**nth(2, "2026-12-11", "2026-12-10"), "id": "again"})
    refused(**nth(2, "2026-12-14", "2026-12-10"))
    refused(**nth(3, "2026-12-11", "2026-12-11"))
    insert(db, "shadow_sessions", nth(3, "2026-12-14", "2026-12-11"))  # a weekend later
    db.commit()
    assert [(seq, as_of) for _, seq, as_of, _ in sessions(db)] == [
        (1, dt.date(2026, 12, 10)), (2, dt.date(2026, 12, 11)), (3, dt.date(2026, 12, 14))]

    # A new start is a new deployment, whose book starts again from nothing.
    assert stop(client, user, deployment_id).status_code == 201
    approval_id = db.execute(select(models.StrategyApproval.id)).scalar_one()
    response = start(client, user, approval_id)
    assert response.status_code == 201, response.text
    restart = response.json()["id"]
    insert(db, "shadow_sessions", session_row(user, version_id, restart, id="r1", as_of="2026-12-14"))
    db.commit()
    assert len(sessions(db)) == 4


def test_the_database_refuses_an_order_its_session_does_not_intend(client, db, market, monkeypatch):
    user, version_id, deployment_id = deployed(client, db, monkeypatch)
    db.rollback()
    # This transaction's session, stamped with it whatever transaction the writer names.
    insert(db, "shadow_sessions", session_row(user, version_id, deployment_id, write_txid=1))
    txid = db.execute(text("SELECT txid_current()")).scalar_one()
    base = order_row(deployment_id)
    quote = {"quote_price": 150.5, "quote_at": "2026-12-15 15:00+00", "quote_source": "yahoo_quote"}
    refused = refuser(db, "shadow_orders", base)

    refused(as_of="2026-12-11")  # no session that day
    refused(deployment_id="no-such-deployment")
    refused(symbol="aapl")  # dataset_providers.SYMBOL
    refused(symbol="")
    refused(symbol="A" * 21)
    for quantity in (0.0, math.nan, math.inf, -math.inf):
        refused(quantity=quantity)
    for close in (0.0, -1.0, math.nan, math.inf):
        refused(reference_close=close)
    refused(quote_price=150.5)  # a quote is all three fields or none
    refused(**{**quote, "quote_price": None})
    refused(**{**quote, "quote_at": None})
    refused(**{**quote, "quote_source": None})
    refused(**{**quote, "quote_source": ""})
    for price in (0.0, -150.5, math.nan, math.inf):
        refused(**{**quote, "quote_price": price})
    refused(execution_environment="LIVE")
    refused(fill_model="next_bar_open")
    refused(IntegrityError, quantity=0.0)

    insert(db, "shadow_orders", {**base, "created_at": hours_from_now(-48)})  # no quote could be had; backdated
    insert(db, "shadow_orders", order_row(deployment_id, id="o2", symbol="VOD.L", quantity=-25.5, **quote))
    insert(db, "shadow_orders", order_row(deployment_id, id="o3", symbol="^GSPC", quantity=1e-4))
    refused(id="o4", quantity=-10.0)  # one intent per session and symbol, whatever it says
    db.commit()

    # Once the session's transaction is over, its intents are what they are:
    # another symbol's order added later is refused, even naming the
    # session's transaction.
    written = db.execute(select(models.ShadowSession.write_txid)).scalar_one()
    assert written == txid
    stamped = db.execute(select(models.ShadowOrder.created_at).where(models.ShadowOrder.id == "o1")).scalar_one()
    assert abs(stamped - dt.datetime.now(dt.timezone.utc)) < dt.timedelta(minutes=5)  # not the writer's
    refused(id="o5", symbol="MSFT")
    refused(id="o5", symbol="MSFT", write_txid=written)
    db.rollback()
    # Sorted here, not by ORDER BY: the database's collation decides where
    # "^GSPC" falls, and ICU and most OS locales put it first.
    assert sorted(tuple(row) for row in db.execute(
        select(models.ShadowOrder.symbol, models.ShadowOrder.quantity))) == [
        ("AAPL", 10.0), ("VOD.L", -25.5), ("^GSPC", 1e-4)]


@pytest.mark.parametrize("statement", [
    "UPDATE shadow_sessions SET late = late",
    "DELETE FROM shadow_sessions",
    "TRUNCATE shadow_sessions CASCADE",
    "UPDATE shadow_orders SET quantity = quantity",
    "DELETE FROM shadow_orders",
    "TRUNCATE shadow_orders CASCADE",
])
def test_shadow_rows_cannot_be_changed_even_by_the_owner(client, db, market, monkeypatch, statement):
    user, version_id, deployment_id = deployed(client, db, monkeypatch)
    db.rollback()
    insert(db, "shadow_sessions", session_row(user, version_id, deployment_id))
    insert(db, "shadow_orders", order_row(deployment_id))
    db.commit()
    with pytest.raises(DBAPIError, match="its rows are immutable"):
        db.execute(text(statement))
    db.rollback()
    assert db.execute(text("SELECT (SELECT count(*) FROM shadow_sessions), (SELECT count(*) FROM shadow_orders)")
                      ).one() == (1, 1)


def _floats(value):
    """Every float in a JSON value, by its exact bits, in a stable order."""
    if isinstance(value, float):
        return [value.hex()]
    if isinstance(value, dict):
        return [item for key in sorted(value) for item in [key, *_floats(value[key])]]
    if isinstance(value, list):
        return [item for element in value for item in _floats(element)]
    return [repr(value)]


def test_the_book_comes_back_exactly_as_the_engine_left_it(client, db, market, monkeypatch):
    """The next session continues the stored book bit for bit, so the JSON
    column must give back every float exactly: no rounding, no lost sign of
    zero, no int for a whole float. The model's own write is stamped by the
    database too."""
    user, version_id, deployment_id = deployed(client, db, monkeypatch)
    state = {"version": 1, "cash": 0.1 + 0.2, "equity": 100000.0, "positions": [["AAPL", 1 / 3], ["VOD.L", -0.0]],
             "avg_costs": [["AAPL", 123456789.12345679], ["VOD.L", 5e-324]], "orders": [["AAPL", -1e-4]],
             "strategy": {"bar_count": 7}, "costs": {"commission": 1.7976931348623157e308, "slippage": 2.5e-17,
                                                     "borrow": 0.0}, "closes": [["AAPL", 187.12], ["VOD.L", 71.3]]}
    db.rollback()
    db.add(models.ShadowSession(deployment_id=deployment_id, user_id=user.id, strategy_version_id=version_id, seq=1,
                                as_of=dt.date(2026, 12, 14), engine_version="qs-event-engine-1", end_state=state,
                                dataset_ids=["ds-1"], bars_sha256="b" * 64, job_id="job-1",
                                deadline_at=hours_from_now(1), labels=[], markets=["LSE", "US"],
                                provenance=PROVENANCE, risk=RISK,
                                created_at=hours_from_now(-48)))  # late: the trigger's
    db.commit()
    db.expire_all()
    row = db.execute(select(models.ShadowSession)).scalar_one()
    assert (row.deployment_action, row.execution_environment, row.fill_model, row.late, row.markets) == (
        "started", "SIMULATION", "next_bar_close", False, ["LSE", "US"])
    assert abs(row.created_at - dt.datetime.now(dt.timezone.utc)) < dt.timedelta(minutes=5)
    assert row.write_txid > 0
    assert row.end_state == state
    assert _floats(row.end_state) == _floats(state)
    assert _floats(json.loads(json.dumps(row.end_state))) == _floats(state)
    assert row.provenance == PROVENANCE
    assert row.risk == RISK and _floats(row.risk) == _floats(RISK)


@pytest.mark.parametrize("column, value, module, check", [
    ("provenance", PROVENANCE, "0028_shadow_provenance", "PROVENANCE"),
    ("risk", RISK, "0030_shadow_session_risk", "RISK")], ids=["0028", "0030"])
def test_sessions_recorded_before_a_column_was_added_keep_none(client, db, market, monkeypatch, column, value,
                                                              module, check):
    """The table is append-only, so a session recorded before migration 0028
    can never be given a provenance, nor one before 0030 a risk: the CHECK
    binds new rows only. Proved by adding it again, as the migration does,
    over such a session."""
    path = pathlib.Path(__file__).parents[1] / f"backend/migrations/versions/{module}.py"
    loaded = importlib.util.spec_from_file_location(f"migration_{module}", path)
    migration = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(migration)
    stored = getattr(models.ShadowSession, column)
    user, version_id, deployment_id = deployed(client, db, monkeypatch)
    db.rollback()
    db.execute(text(f"ALTER TABLE shadow_sessions DROP CONSTRAINT ck_shadow_sessions_{column}"))
    insert(db, "shadow_sessions", session_row(user, version_id, deployment_id, **{column: None}))
    db.execute(text(f"ALTER TABLE shadow_sessions ADD CONSTRAINT ck_shadow_sessions_{column} "
                    f"CHECK ({getattr(migration, check)}) NOT VALID"))
    db.commit()
    assert db.execute(select(models.ShadowSession.seq, stored)).all() == [(1, None)]
    # Every session after it is held to the rule.
    following = dict(id="s2", seq=2, follows=1, as_of="2026-12-15", previous_as_of="2026-12-14")
    with pytest.raises(IntegrityError, match=f"ck_shadow_sessions_{column}"):
        insert(db, "shadow_sessions", session_row(user, version_id, deployment_id, **{column: None}, **following))
    db.rollback()
    insert(db, "shadow_sessions", session_row(user, version_id, deployment_id, **following))
    db.commit()
    assert db.execute(select(models.ShadowSession.seq, stored)
                      .order_by(models.ShadowSession.seq)).all() == [(1, None), (2, value)]
