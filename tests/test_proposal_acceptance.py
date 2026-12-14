# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Accepting a model's proposal (services/proposal_acceptance.py and
/api/research/proposals): reading proposals, the click that turns one into a
strategy version from a browser session only, and the refused click that
counts as a trial of its family."""
import datetime as dt

import pytest
from fastapi.testclient import TestClient
from psycopg import errors
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

from backend import main, models
from backend.services import auth_service, proposal_acceptance, research_sweeps, research_trials, strategy_spec
from backend.services import trial_matrix
from test_proposals import Pdb

CHOICE = {
    "universe": {"family": "EQUITY_EOD", "symbols": ["msft", "AAPL", "GOOGL"]},
    "sizing": {"method": "fixed_fractional", "fraction_bps": 200},
    "cost_model": "retail",
    "leverage_limit_bps": 10_000,
    "risk_limits": {"max_drawdown_bps": 2_000, "max_position_bps": 5_000},
}
SIGNALS = {
    "ma_crossover": ({"fast": 20, "slow": 50}, False),
    "momentum": ({"lookback": 60, "n_long": 1, "n_short": 1}, True),
    "mean_reversion": ({"window": 20, "n_std_centi": 150}, False),
}
REFUSED_MOMENTUM = {"n_long": 2, "n_short": 0, "allow_short": False}  # more than a third of 3 symbols


@pytest.fixture
def engine(make_engine):
    return make_engine(migrated=True)


@pytest.fixture
def pdb(engine):
    database = Pdb(engine)
    yield database
    database.conn.close()


@pytest.fixture
def db(engine):
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture
def extraction(pdb):
    return pdb.extraction()


def make_user(db, email="researcher@example.com"):
    user = models.User(email=email, password_hash="x", role="user")
    db.add(user)
    db.commit()
    return user


@pytest.fixture
def alice(db):
    return make_user(db)


def propose(pdb, extraction, pid, template="ma_crossover", **overrides):
    """A ``proposed`` row for ``template`` with its SIGNALS parameters."""
    params, allow_short = SIGNALS[template]
    pdb.insert(extraction, **{"id": pid, "requested_model": f"model-{pid}", "fast": None, "slow": None,
                              **params, "template": template, "allow_short": allow_short, **overrides})
    return pid


@pytest.fixture
def client(db):
    def get_db():
        yield db
    main.app.dependency_overrides[main.get_db] = get_db
    try:
        yield TestClient(main.app)
    finally:
        main.app.dependency_overrides.pop(main.get_db, None)


def session(client, user, csrf_for=None):
    """``client`` as ``user``'s browser session: the access cookie, and the
    headers carrying the CSRF token of ``csrf_for``'s session (``user``'s
    unless given; no token at all when ``csrf_for`` is False)."""
    client.cookies.clear()
    client.cookies.set("qs_access", auth_service.create_access_token(user.id, "free"))
    if csrf_for is False:
        return {}
    return {"X-CSRF-Token": auth_service.generate_csrf_token(session_id=(csrf_for or user).id)}


def bearer(user):
    return {"Authorization": f"Bearer {auth_service.create_access_token(user.id, 'free')}"}


def accept(client, user, pid, **changes):
    headers = session(client, user)
    return client.post(f"/api/research/proposals/{pid}/accept", json={**CHOICE, **changes}, headers=headers)


def rows(db):
    db.rollback()
    return db.execute(select(models.ProposalAcceptance)
                      .order_by(models.ProposalAcceptance.created_at)).scalars().all()


def actions(db, user):
    db.rollback()
    return db.execute(select(models.AuditLog.action, models.AuditLog.resource_id)
                      .where(models.AuditLog.user_id == user.id, models.AuditLog.action.like("PROPOSAL_%"))
                      .order_by(models.AuditLog.created_at)).all()


def family(template="ma_crossover", symbols=("AAPL", "GOOGL", "MSFT")):
    return research_trials.family_hash(template, list(symbols))


def refused_count(db, user, template="ma_crossover"):
    db.rollback()
    return research_sweeps.family_trials(db, user.id, family(template))["proposal_rejections"]


def count(db, table):
    db.rollback()
    return db.execute(text(f"SELECT count(*) FROM {table}")).scalar()


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------

def test_proposals_are_read_with_their_hypothesis_and_document(client, pdb, extraction, alice):
    propose(pdb, extraction, "p1", "mean_reversion")
    pdb.insert(extraction, id="p2", requested_model="model-p2", status="invalid", error="not_json",
               template=None, fast=None, slow=None, allow_short=None, rationale=None)
    client.cookies.clear()
    listed = client.get("/api/research/proposals", headers=bearer(alice))
    assert listed.status_code == 200, listed.text
    [view] = listed.json()
    assert (view["id"], view["status"], view["allow_short"]) == ("p1", "proposed", False)
    assert view["signal"] == {"template": "mean_reversion", "window": 20, "n_std_centi": 150}
    assert view["hypothesis"]["statement"] and view["hypothesis"]["evidence_quote"]
    assert view["document"]["source"] == "arxiv" and view["document"]["source_id"] == "2611.00001"
    every = client.get("/api/research/proposals?all=true", headers=bearer(alice)).json()
    assert {v["id"]: (v["status"], v["signal"], v["error"]) for v in every} == {
        "p1": ("proposed", view["signal"], None), "p2": ("invalid", None, "not_json")}
    assert client.get("/api/research/proposals/p1", headers=bearer(alice)).json() == view
    assert client.get("/api/research/proposals/nope", headers=bearer(alice)).status_code == 404
    assert client.get("/api/research/proposals").status_code == 401


def test_proposals_page_by_creation_time(client, pdb, extraction, alice):
    for pid in ("p1", "p2", "p3"):
        propose(pdb, extraction, pid)
    client.cookies.clear()
    first = client.get("/api/research/proposals?limit=2", headers=bearer(alice)).json()
    assert len(first) == 2
    after = client.get("/api/research/proposals", params={"limit": 2, "before": first[-1]["created_at"]},
                       headers=bearer(alice)).json()
    every = client.get("/api/research/proposals", headers=bearer(alice)).json()
    assert [v["id"] for v in first + after] == [v["id"] for v in every] and len(every) == 3


# --------------------------------------------------------------------------
# Accepting
# --------------------------------------------------------------------------

def test_accepting_registers_the_proposed_signal_with_the_persons_choice(client, pdb, extraction, alice, db):
    propose(pdb, extraction, "p1")
    response = accept(client, alice, "p1")
    assert response.status_code == 201, response.text
    body = response.json()
    expected = strategy_spec.parse({"dsl": "qs-strategy-v1", "allow_short": False, "execution": "next_bar_close",
                                    "signal": {"template": "ma_crossover", "fast": 20, "slow": 50}, **CHOICE})
    assert body["strategy"]["version_id"] == strategy_spec.version_id(expected)
    assert body["strategy"]["spec"] == expected.model_dump(mode="json")
    acceptance = body["acceptance"]
    assert (acceptance["status"], acceptance["strategy_version_id"], acceptance["rejection"]) == (
        "accepted", body["strategy"]["version_id"], None)
    assert acceptance["family_hash"] == family()
    [row] = rows(db)
    assert (row.user_id, row.proposal_id, row.status) == (alice.id, "p1", "accepted")
    assert actions(db, alice) == [("PROPOSAL_ACCEPTED", "p1")]
    # The version is the caller's like any they registered.
    assert main.get_strategy(acceptance["strategy_version_id"], user=alice, db=db) == body["strategy"]
    assert refused_count(db, alice) == 0


def test_the_same_choice_again_is_the_same_click(client, pdb, extraction, alice, db):
    propose(pdb, extraction, "p1")
    first = accept(client, alice, "p1")
    again = accept(client, alice, "p1", universe={"family": "EQUITY_EOD", "symbols": ["GOOGL", "AAPL", "msft"]})
    assert (first.status_code, again.status_code) == (201, 200)
    assert again.json() == first.json()
    assert len(rows(db)) == 1 and actions(db, alice) == [("PROPOSAL_ACCEPTED", "p1")]


@pytest.mark.parametrize("template", sorted(SIGNALS))
def test_every_template_becomes_the_spec_its_row_holds(client, pdb, extraction, alice, template):
    params, allow_short = SIGNALS[template]
    propose(pdb, extraction, "p1", template)
    response = accept(client, alice, "p1")
    assert response.status_code == 201, response.text
    spec = strategy_spec.parse(response.json()["strategy"]["spec"])
    assert spec.signal.model_dump() == {"template": template, **params}
    assert spec.allow_short is allow_short
    compiled = strategy_spec.compile_spec(spec)
    assert compiled.version_id == response.json()["strategy"]["version_id"]
    if template == "mean_reversion":
        assert compiled.engine_kwargs["strategy_params"]["n_std"] == pytest.approx(1.5)


@pytest.mark.parametrize("extra", [
    {"signal": {"template": "ma_crossover", "fast": 5, "slow": 10}},
    {"allow_short": True},
    {"dsl": "qs-strategy-v1"},
    {"execution": "next_bar_close"},
])
def test_the_signal_and_allow_short_cannot_be_chosen(client, pdb, extraction, alice, db, extra):
    propose(pdb, extraction, "p1")
    response = accept(client, alice, "p1", **extra)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)
    assert rows(db) == [] and count(db, "strategy_versions") == 0


@pytest.mark.parametrize("status", ["not_expressible", "invalid"])
def test_only_a_proposed_signal_can_be_accepted(client, pdb, extraction, alice, db, status):
    pdb.insert(extraction, id="p1", status=status, template=None, fast=None, slow=None, allow_short=None,
               rationale="None fits." if status == "not_expressible" else None,
               error="not_json" if status == "invalid" else None)
    assert accept(client, alice, "p1").status_code == 409
    assert accept(client, alice, "nope").status_code == 404
    assert rows(db) == [] and actions(db, alice) == []


# --------------------------------------------------------------------------
# Only a browser session clicks
# --------------------------------------------------------------------------

def test_a_bearer_token_or_an_api_key_cannot_accept(client, pdb, extraction, alice, db):
    propose(pdb, extraction, "p1")
    client.cookies.clear()
    created = client.post("/api/integrations/api-keys", json={"name": "sdk key", "scopes": ["read", "trade"]},
                          headers=bearer(alice))
    assert created.status_code == 201, created.text
    key = created.json()["api_key"]
    url = "/api/research/proposals/p1/accept"
    for headers in (bearer(alice), {"X-QS-API-Key": key}, {"Authorization": f"Bearer {key}"},
                    {**bearer(alice), "X-CSRF-Token": auth_service.generate_csrf_token(session_id=alice.id)}):
        client.cookies.clear()
        response = client.post(url, json=CHOICE, headers=headers)
        # Refused for having no session, not for a token it failed to read.
        assert (response.status_code, response.json()["detail"]) == \
            (401, "This action needs a browser session"), headers
    assert rows(db) == []


def test_a_session_needs_its_own_csrf_token(client, pdb, extraction, alice, db):
    propose(pdb, extraction, "p1")
    mallory = make_user(db, "mallory@example.com")
    url = "/api/research/proposals/p1/accept"
    assert client.post(url, json=CHOICE, headers=session(client, alice, csrf_for=False)).status_code == 403
    assert client.post(url, json=CHOICE, headers=session(client, alice, csrf_for=mallory)).status_code == 403
    assert rows(db) == []
    assert client.post(url, json=CHOICE, headers=session(client, alice)).status_code == 201


# --------------------------------------------------------------------------
# A refused click is a trial
# --------------------------------------------------------------------------

def test_a_refused_spec_is_recorded_and_counted_once(client, pdb, extraction, alice, db):
    propose(pdb, extraction, "p1", "momentum", **REFUSED_MOMENTUM)
    response = accept(client, alice, "p1")
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert (detail["status"], detail["counted"], detail["strategy_version_id"]) == ("refused", True, None)
    assert "a third of the universe" in detail["rejection"]
    [row] = rows(db)
    assert (row.status, row.family_hash, row.rejection) == ("refused", family("momentum"), detail["rejection"])
    assert count(db, "strategy_versions") == count(db, "user_strategy_versions") == 0
    ledger = research_sweeps.family_trials(db, alice.id, family("momentum"))
    assert (ledger["trials"], ledger["proposal_rejections"]) == (1, 1)
    assert trial_matrix.family_state(db, alice.id, family("momentum"))["proposal_rejections"] == 1
    # The same refused choice again is the same click; another is another trial.
    assert accept(client, alice, "p1").json()["detail"]["id"] == detail["id"]
    assert refused_count(db, alice, "momentum") == 1
    assert accept(client, alice, "p1", cost_model="institutional").status_code == 422
    assert refused_count(db, alice, "momentum") == 2
    assert actions(db, alice) == [("PROPOSAL_REFUSED", "p1")] * 2


@pytest.mark.parametrize("changes", [
    {"sizing": {"method": "fixed_fractional", "fraction_bps": 0}},
    {"sizing": {"method": "kelly"}},
    {"cost_model": "free"},
    {"leverage_limit_bps": 1.5},
    {"leverage_limit_bps": "10000"},
    {"risk_limits": {"max_drawdown_bps": 2_000}},
    {"risk_limits": [1, [2, {"deep": None}]]},
])
def test_any_choice_the_dsl_refuses_is_a_counted_trial(client, pdb, extraction, alice, db, changes):
    propose(pdb, extraction, "p1")
    response = accept(client, alice, "p1", **changes)
    assert response.status_code == 422 and response.json()["detail"]["status"] == "refused", response.text
    assert refused_count(db, alice) == 1


@pytest.mark.parametrize("universe", [
    {"family": "NOT_A_FAMILY", "symbols": ["AAPL"]},
    {"family": "EQUITY_EOD", "symbols": ["not a symbol"]},
    {"family": "EQUITY_EOD", "symbols": []},
    {"family": "EQUITY_EOD", "symbols": ["AAPL", "aapl"]},
    {"family": "EQUITY_EOD"},
    "EQUITY_EOD",
])
def test_a_choice_with_no_family_is_an_invalid_request_not_a_trial(client, pdb, extraction, alice, db, universe):
    propose(pdb, extraction, "p1")
    response = accept(client, alice, "p1", universe=universe)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)
    assert rows(db) == [] and actions(db, alice) == []


def test_a_choice_that_is_not_plain_json_is_refused_without_a_row(client, pdb, extraction, alice, db):
    propose(pdb, extraction, "p1")
    headers = {**session(client, alice), "Content-Type": "application/json"}
    body = ('{"universe": {"family": "EQUITY_EOD", "symbols": ["AAPL"]}, "sizing": NaN, "cost_model": "retail",'
            ' "leverage_limit_bps": 10000, "risk_limits": {}}')
    response = client.post("/api/research/proposals/p1/accept", content=body, headers=headers)
    assert response.status_code == 422
    assert rows(db) == []


def test_refusals_count_only_for_the_clicker_in_the_family(client, pdb, extraction, alice, db):
    propose(pdb, extraction, "p1", "momentum", **REFUSED_MOMENTUM)
    bob = make_user(db, "bob@example.com")
    assert accept(client, bob, "p1").status_code == 422
    assert refused_count(db, alice, "momentum") == 0
    assert refused_count(db, bob, "momentum") == 1
    assert research_sweeps.family_trials(db, bob.id, family("momentum", ["AAPL"]))["proposal_rejections"] == 0


def test_a_concurrent_identical_click_is_the_same_row(pdb, extraction, alice, db, engine, monkeypatch):
    """Two clicks with the same choice that both pass the existence check:
    the unique key keeps one row and the later click returns it."""
    propose(pdb, extraction, "p1")
    choice = {**CHOICE, "universe": strategy_spec.Universe.model_validate(CHOICE["universe"]).model_dump()}
    first = proposal_acceptance.accept(db, alice.id, "p1", choice)
    first_id = first.row.id
    db.commit()
    real, calls = proposal_acceptance._existing, []

    def miss_once(*args):
        calls.append(args)
        return None if len(calls) == 1 else real(*args)
    monkeypatch.setattr(proposal_acceptance, "_existing", miss_once)
    other = sessionmaker(bind=engine)()
    try:
        second = proposal_acceptance.accept(other, alice.id, "p1", choice)
        assert (first.created, second.created, second.row.id) == (True, False, first_id)
    finally:
        other.close()
    assert len(rows(db)) == 1


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------

@pytest.mark.parametrize("statement", [
    "UPDATE proposal_acceptances SET status = 'accepted'",
    "DELETE FROM proposal_acceptances",
    "TRUNCATE proposal_acceptances",
])
def test_clicks_cannot_be_changed_even_by_the_owner(client, pdb, extraction, alice, db, statement):
    propose(pdb, extraction, "p1", "momentum", **REFUSED_MOMENTUM)
    assert accept(client, alice, "p1").status_code == 422
    db.rollback()
    with pytest.raises(DBAPIError, match="its rows are immutable"):
        db.execute(text(statement))
    db.rollback()
    assert len(rows(db)) == 1


@pytest.mark.parametrize("values", [
    {"status": "accepted"},
    {"status": "refused"},
    {"status": "maybe", "rejection": "x"},
    {"status": "refused", "rejection": "x", "family_hash": "F" * 64},
    {"status": "refused", "rejection": "x", "candidate_sha256": "short"},
])
def test_the_database_refuses_a_click_the_code_would_never_write(db, alice, values):
    row = {"id": "a1", "user_id": alice.id, "proposal_id": "p1", "family_hash": "0" * 64,
           "candidate_sha256": "1" * 64, "strategy_version_id": None, "rejection": None,
           "created_at": dt.datetime.now(dt.timezone.utc), **values}
    with pytest.raises(DBAPIError) as caught:
        db.execute(text(f"INSERT INTO proposal_acceptances ({', '.join(row)}) "
                        f"VALUES ({', '.join(':' + k for k in row)})"), row)
    assert isinstance(caught.value.orig, errors.CheckViolation)
    db.rollback()
