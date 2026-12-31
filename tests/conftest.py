# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Test-suite settings applied before any backend module is imported.

Every test runs against PostgreSQL, the only database the application
supports. TEST_DATABASE_URL names a database the suite may use freely
(created if missing); the default matches the docker-compose.yml service:

    docker compose up -d postgres
    python -m pytest -q

Isolation is by schema: the application's own engine gets one schema for the
whole run, and each test that asks for ``make_engine`` gets a fresh schema of
its own, dropped when the test ends.
"""
import datetime as dt
import os
import uuid

import psycopg
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.engine import make_url

# Tests drive research jobs explicitly (tests/test_research_jobs.py); an app
# started by TestClient must not spawn a real worker process.
os.environ.setdefault("RESEARCH_WORKER_MODE", "off")
# Nor queue shadow sessions on its own (tests/test_shadow_scheduler.py ticks it).
os.environ.setdefault("SHADOW_SCHEDULER_ENABLED", "false")

TEST_DATABASE_URL = make_url(os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://quantumsentinel:quantumsentinel@localhost:5432/quantumsentinel_test"))


def _libpq(url) -> str:
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


def _ensure_database() -> None:
    try:
        psycopg.connect(_libpq(TEST_DATABASE_URL), connect_timeout=10).close()
        return
    except psycopg.OperationalError as exc:
        if "does not exist" not in str(exc):
            raise pytest.UsageError(
                f"PostgreSQL is not reachable at {TEST_DATABASE_URL.render_as_string()} "
                f"(set TEST_DATABASE_URL): {exc}") from exc
    with psycopg.connect(_libpq(TEST_DATABASE_URL.set(database="postgres")), autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{TEST_DATABASE_URL.database}"')


def _admin(statement: str) -> None:
    with psycopg.connect(_libpq(TEST_DATABASE_URL), autocommit=True) as conn:
        conn.execute(statement)


def schema_url(schema: str):
    """TEST_DATABASE_URL with every connection confined to ``schema``."""
    return TEST_DATABASE_URL.update_query_dict({"options": f"-csearch_path={schema}"})


def new_schema(prefix: str) -> str:
    schema = f"{prefix}_{uuid.uuid4().hex[:12]}"
    _admin(f'CREATE SCHEMA "{schema}"')
    return schema


def drop_schema(schema: str) -> None:
    """Drop ``schema`` and the AI tier's schema beside it (migration 0012)."""
    _admin(f'DROP SCHEMA IF EXISTS "{schema}", "{schema}_ai" CASCADE')


_ensure_database()
APP_SCHEMA = new_schema("qs_app")
os.environ["DATABASE_URL"] = schema_url(APP_SCHEMA).render_as_string(hide_password=False)


def pytest_sessionfinish(session, exitstatus):
    from backend.database import engine

    engine.dispose()
    drop_schema(APP_SCHEMA)


@pytest.fixture(autouse=True)
def _forget_quote_failures():
    """A ticker one test made fail must not stay unpriced for the next test.
    (Tests reset prices with ``_price_cache.clear()``, which leaves this.)"""
    from backend.services import trading_service

    trading_service._quote_failures.clear()
    yield
    trading_service._quote_failures.clear()


@pytest.fixture(autouse=True)
def _prices_are_in_dollars():
    """Many tests fake only ``get_last_price``, or a Yahoo that names no
    currency. Such a price is in dollars here. tests/test_foreign_orders.py
    puts the real ``get_quote`` back. It patches with a MonkeyPatch of its
    own, for the reason given in ``_research_data_stays_offline``."""
    from backend.services import trading_service

    real_quote, real_price = trading_service.get_quote, trading_service.get_last_price

    def get_quote(asset):
        try:
            if trading_service.get_last_price is not real_price:
                return trading_service.Quote(trading_service.get_last_price(asset), "USD")
            quote = real_quote(asset)
        except trading_service.StaleMarketData as exc:
            exc.currency = exc.currency or "USD"
            raise
        return quote._replace(currency=quote.currency or "USD")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trading_service, "get_quote", get_quote)
        yield


@pytest.fixture(autouse=True)
def _research_data_stays_offline():
    """A research task's snapshot never reaches the network in a test: a test
    serves its data with market_helpers.fake_market, or the snapshot fails.
    Nor do a shadow session's second sources (Coinbase, Kraken): a test
    fakes dataset_providers._coinbase_fetch and _kraken_fetch, or the
    session fails.

    It patches with a MonkeyPatch of its own: requesting the shared
    ``monkeypatch`` from an autouse fixture would set it up before ``db``, so
    a test's patches (such as a fake resolver) would outlive the database
    teardown."""
    from backend.services import dataset_providers, market_data

    def refuse(symbol, start, end):
        raise RuntimeError("a test fetched market data from the network; use market_helpers.fake_market")

    def refuse_second(product, start, end):
        raise RuntimeError("a test fetched a second source from the network; fake dataset_providers._coinbase_fetch")

    def refuse_kraken(symbol):
        raise RuntimeError("a test fetched a second source from the network; fake dataset_providers._kraken_fetch")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(market_data, "default_provider",
                      lambda: dataset_providers.YahooProvider(fetch=refuse, client="offline"))
        patch.setattr(dataset_providers, "_coinbase_fetch", refuse_second)
        patch.setattr(dataset_providers, "_coinbase_client", lambda: "coinbase offline")
        patch.setattr(dataset_providers, "_kraken_fetch", refuse_kraken)
        patch.setattr(dataset_providers, "_kraken_client", lambda: "kraken offline")
        yield


@pytest.fixture(autouse=True)
def _exchange_rates_stay_offline():
    """No test fetches an exchange rate from Yahoo, and one that asks for a
    sheet without having faked it fails: an account that holds only dollars
    never needs one. A test that does fakes fx_rates.current_sheet
    (tests/test_fx_rates.py: _fetch_pair). Every test also starts without a
    cached sheet, so one test's rates never price another's."""
    from backend.services import fx_rates

    def refuse(symbol):
        raise RuntimeError("a test fetched an exchange rate from the network; fake fx_rates._fetch_pair")

    def refuse_sheet():
        raise AssertionError("a test asked for exchange rates; fake fx_rates.current_sheet if it should")

    fx_rates._sheet = None
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fx_rates, "_fetch_pair", refuse)
        patch.setattr(fx_rates, "current_sheet", refuse_sheet)
        yield
    fx_rates._sheet = None


@pytest.fixture
def india_ends_in_2026(monkeypatch):
    """India's calendar as it is before a year's holidays are published: it
    ends with 2026. The library's own end moves with each release that adds a
    year, so a test of what happens past the end must not rely on it."""
    from backend.services import market_calendars

    bounds = market_calendars._bounds

    def ending_in_2026(code):
        low, high = bounds(code)
        return low, dt.date(2026, 12, 31) if code == "XBOM" else high

    monkeypatch.setattr(market_calendars, "_bounds", ending_in_2026)
    market_calendars._calendar.cache_clear()
    yield
    market_calendars._calendar.cache_clear()


@pytest.fixture
def make_engine():
    """Factory for engines on a fresh, fully created schema of their own.

    The engines use the application's own per-connection settings (UTC,
    statement/lock/idle-transaction limits). Everything is disposed and the
    schemas dropped when the test ends.
    """
    from backend import models  # noqa: F401  (registers every table)
    from backend.database import Base, _configure_session, migrate

    created = []

    def factory(migrated=False, **engine_kwargs):
        """``migrated=True`` builds the schema with the Alembic migrations
        (as a deployment does) instead of straight from the models."""
        schema = new_schema("qs_test")
        # Tagged with the schema name so teardown can end exactly this
        # engine's connections, including any a test left open.
        engine = create_engine(schema_url(schema), connect_args={"application_name": schema},
                               **engine_kwargs)
        event.listen(engine, "connect", _configure_session)
        created.append((engine, schema))
        if migrated:
            migrate(engine)
        else:
            Base.metadata.create_all(engine)
        return engine

    yield factory
    for engine, schema in created:
        engine.dispose()
        # A session a test never closed would otherwise hold locks until
        # idle_in_transaction_session_timeout ends it, stalling the drop.
        _admin("SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
               f"WHERE application_name = '{schema}' AND pid <> pg_backend_pid()")
        drop_schema(schema)
