# Additional terms under AGPL-3.0 section 7: see NOTICE
"""GET /api/research/strategy-deployments/{id}/sessions (R7-4c): what one of
the caller's deployments did in shadow (services/shadow_runs.list_sessions).

The sessions are run as in test_shadow_runs: BBB's averages cross up on
2024-02-21, so the first session orders it and the second one holds it.
"""
import datetime as dt
import json

import pytest

from test_shadow_runs import CAPITAL, QUOTE, deployed, orders, quotes, run, sessions  # noqa: F401
from test_shadow_tables import insert, order_row, session_row
from test_strategy_approvals import bearer, client, session  # noqa: F401
from test_strategy_deployments import URL, start, stop
from test_trial_evaluations import Session, db, make_user, market  # noqa: F401


def read(client, user, deployment_id, query=""):
    return client.get(f"{URL}/{deployment_id}/sessions{query}", headers=session(client, user))


def test_an_owner_reads_the_sessions_newest_first_with_their_books_and_orders(client, db, market, monkeypatch):
    user, deployment = deployed(client, db, monkeypatch)
    assert read(client, user, deployment["id"]).json() == []  # nothing run yet
    for day in ("2024-02-21", "2024-02-22"):
        assert run(db, deployment["id"], day)["status"] == "succeeded"

    response = read(client, user, deployment["id"])
    assert response.status_code == 200, response.text
    second, first = response.json()
    first_row, second_row = sessions(db)
    [order] = orders(db)
    assert first == {
        "seq": 1, "as_of": "2024-02-21", "equity": CAPITAL, "cash": CAPITAL, "positions": [],  # it starts flat
        "orders": [{"symbol": "BBB", "quantity": order.quantity, "reference_close": order.reference_close,
                    "quote_price": QUOTE["price"], "quote_at": QUOTE["at"], "quote_source": QUOTE["source"]}],
        "labels": ["single_source"], "markets": ["US"], "engine_version": first_row.engine_version, "late": True,
        "deadline_at": "2024-02-22T21:00:00+00:00", "recorded_at": first_row.created_at.astimezone(dt.timezone.utc).isoformat(),
        "execution_environment": "SIMULATION", "fill_model": "next_bar_close"}
    # The next session filled the order at its own close, and intends nothing new.
    [held] = second["positions"]
    closes = dict(second_row.end_state["closes"])
    assert (held["symbol"], held["close"]) == ("BBB", closes["BBB"])
    assert held["quantity"] == pytest.approx(order.quantity, rel=1e-12)
    assert (second["seq"], second["as_of"], second["orders"]) == (2, "2024-02-22", [])
    assert second["equity"] == second_row.end_state["equity"] and second["cash"] == second_row.end_state["cash"]
    assert second["equity"] == pytest.approx(second["cash"] + held["quantity"] * held["close"])

    # The newest one alone, without the older one's order; and the oldest one's is still there after a stop.
    assert read(client, user, deployment["id"], "?limit=1").json() == [second]
    stopped = stop(client, user, deployment["id"]).json()
    assert read(client, user, deployment["id"], "?limit=500").json() == [second, first]
    assert read(client, user, stopped["id"]).json() == []  # a stop runs nothing


def test_only_the_owner_reads_a_deployments_sessions(client, db, market, monkeypatch):
    user, deployment = deployed(client, db, monkeypatch)
    url = f"{URL}/{deployment['id']}/sessions"
    stranger = make_user(db, "stranger@example.com")
    assert read(client, stranger, deployment["id"]).status_code == 404
    assert read(client, user, "no-such-deployment").status_code == 404
    client.cookies.clear()
    assert client.get(url).status_code == 401
    assert client.get(url, headers=bearer(user)).json() == []  # reading needs no browser session
    for limit in (0, 501):
        assert read(client, user, deployment["id"], f"?limit={limit}").status_code == 422


def test_a_closed_position_is_not_held_and_a_book_without_cash_is_still_listed(client, db, market, monkeypatch):
    """The engine keeps a closed position at 0.0, and a short one is held."""
    user, deployment = deployed(client, db, monkeypatch)
    book = {"equity": 5.0, "positions": [["BBB", -2.0], ["AAA", 0.0]], "closes": [["AAA", 1.5], ["BBB", 2.5]]}
    insert(db, "shadow_sessions", session_row(user, deployment["strategy_version_id"], deployment["id"],
                                              end_state=json.dumps(book)))
    db.commit()
    [one] = read(client, user, deployment["id"]).json()
    assert one["positions"] == [{"symbol": "BBB", "quantity": -2.0, "close": 2.5}]
    assert (one["equity"], one["cash"], one["orders"]) == (5.0, None, [])


def test_two_deployments_that_ran_the_same_day_each_show_their_own_orders(client, db, market, monkeypatch):
    user, first = deployed(client, db, monkeypatch)
    assert stop(client, user, first["id"]).status_code == 201
    again = start(client, user, first["approval_id"])
    assert again.status_code == 201, again.text
    book = json.dumps({"equity": 5.0, "positions": [], "closes": []})
    for deployment, symbol in ((first["id"], "AAA"), (again.json()["id"], "BBB")):
        insert(db, "shadow_sessions", session_row(user, first["strategy_version_id"], deployment, id=deployment,
                                                  end_state=book))
        insert(db, "shadow_orders", order_row(deployment, id=deployment, symbol=symbol))
        db.commit()
    for deployment, symbol in ((first["id"], "AAA"), (again.json()["id"], "BBB")):
        [one] = read(client, user, deployment).json()
        assert [order["symbol"] for order in one["orders"]] == [symbol]
