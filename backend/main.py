# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — FastAPI application.

Single-process web port of the multi-service architecture in the design
docs (API Gateway + Trading Engine + PQC Crypto Service + Signal Engine
collapsed into one deployable app for a portable web demo). All PQC
operations are genuine FIPS 203/204 algorithms (see backend/crypto/pqc.py).

Security hardening (v2):
- HttpOnly cookie-based auth with refresh token rotation (Item 1)
- CSRF double-submit cookie pattern
- HMAC-signed API key requests (Item 7)
- Redis-backed kill switches (Item 6)
- Tightened CSP (script-src 'self'; Three.js is self-hosted)
- WebSocket per-user connection limits, idle timeout, sequence numbers
- Server signing key history endpoint (Item 8)
"""
import datetime as dt
try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo
from typing import Optional, List
import logging
import os
import time
import secrets
import subprocess
import sys
import asyncio
from contextlib import asynccontextmanager
import hashlib
import math
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Depends, HTTPException, Header, Request, WebSocket, WebSocketDisconnect, Query, Cookie
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.orm import Session
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import redis.asyncio as redis

from . import models, schemas
from .database import engine, get_db, get_transactional_db, init_db, SessionLocal
from .config import (CORS_ORIGINS, ALLOWED_HOSTS, ENVIRONMENT, REDIS_URL, JWT_EXPIRE_SECONDS,
                     COOKIE_DOMAIN, COOKIE_SECURE, COOKIE_SAMESITE,
                     REFRESH_TOKEN_SECONDS, TRUSTED_SERVER_DSA_FINGERPRINT, OPERATOR_ROLES,
                     ORDER_SWEEPER_ENABLED, ORDER_SWEEP_INTERVAL_SECONDS,
                     SHADOW_SCHEDULER_ENABLED, SHADOW_SCHEDULE_INTERVAL_SECONDS,
                     RESEARCH_WORKER_MODE, PROCESS_ROLE)
from .crypto import pqc
from .services import auth_service, signal_engine, portfolio_service, security_service, integration_service, order_entry, order_security
from .services import (canary, canary_orders, canary_start, close_orders, dataset_registry, fx_rates, fx_sheets, paper_broker, paper_profit, paper_statement, proposal_acceptance,
                       research_jobs, research_pipelines, research_sweeps, research_trials, shadow_runs, shadow_scheduler, strategy_approvals,
                       strategy_deployments, strategy_registry, strategy_validation, trial_matrix,
                       validation_manifest)
from .services import walk_forward as walk_forward_service
from .services import stat_tests as stat_tests_service
from .services import redis_store, signing_keys

log = logging.getLogger(__name__)

# A research process's settings pass production's startup checks without the
# API's secrets (backend/config.py), so the API must never run under one.
if PROCESS_ROLE != "api":
    raise RuntimeError(f"the API cannot run as QS_PROCESS_ROLE={PROCESS_ROLE}")

# Single source of truth for the product version reported by /api/meta,
# the OpenAPI schema and the compliance evidence bundle.
APP_VERSION = "1.2.0"

# Default watchlist for new users.
#
# This is deliberately identical to signal_engine.PRELOADED_ASSETS: those are
# the only tickers the SBA basket pipeline keeps warm, so a default containing
# anything else would show the user a watchlist entry that can never produce a
# signal. It also has to stay strictly below the 50-asset cap, otherwise a
# brand-new user (whose effective watchlist is this default) would be unable to
# add their first ticker.
DEFAULT_WATCHLIST = list(signal_engine.PRELOADED_ASSETS)
MAX_WATCHLIST_SIZE = 50

# ── Exchange Registry ──────────────────────────────────────────────────────────
EXCHANGE_REGISTRY = {
    "US":     {"name": "NYSE / NASDAQ", "country": "United States", "flag": "US",
               "tz": "America/New_York", "open": "09:30", "close": "16:00",
               "currency": "USD", "description": "World's largest equity market"},
    "NSE":    {"name": "NSE / BSE", "country": "India", "flag": "IN",
               "tz": "Asia/Kolkata", "open": "09:15", "close": "15:30",
               "currency": "INR", "description": "India's premier stock exchanges"},
    "LSE":    {"name": "London Stock Exchange", "country": "United Kingdom", "flag": "GB",
               "tz": "Europe/London", "open": "08:00", "close": "16:30",
               "currency": "GBP", "description": "Europe's largest equity market"},
    "XETRA":  {"name": "Deutsche Börse Xetra", "country": "Germany", "flag": "DE",
               "tz": "Europe/Berlin", "open": "09:00", "close": "17:30",
               "currency": "EUR", "description": "Germany's primary electronic trading platform"},
    "TSE":    {"name": "Tokyo Stock Exchange", "country": "Japan", "flag": "JP",
               "tz": "Asia/Tokyo", "open": "09:00", "close": "15:30",
               "currency": "JPY", "description": "Asia's second-largest stock exchange"},
    "HKEX":   {"name": "Hong Kong Stock Exchange", "country": "Hong Kong", "flag": "HK",
               "tz": "Asia/Hong_Kong", "open": "09:30", "close": "16:00",
               "currency": "HKD", "description": "Gateway to Chinese equity markets"},
    "ASX":    {"name": "Australian Securities Exchange", "country": "Australia", "flag": "AU",
               "tz": "Australia/Sydney", "open": "10:00", "close": "16:00",
               "currency": "AUD", "description": "Australia's primary securities exchange"},
    "TSX":    {"name": "Toronto Stock Exchange", "country": "Canada", "flag": "CA",
               "tz": "America/Toronto", "open": "09:30", "close": "16:00",
               "currency": "CAD", "description": "Canada's largest stock exchange"},
    "CRYPTO": {"name": "Crypto Markets", "country": "Global", "flag": "CRYPTO",
               "tz": "UTC", "open": "00:00", "close": "23:59",
               "currency": "USD", "description": "24/7 digital asset markets — never closes"},
}

def _market_status(exch_key: str) -> dict:
    """Return open/closed/pre/after-hours status for a given exchange."""
    info = EXCHANGE_REGISTRY.get(exch_key, {})
    if exch_key == "CRYPTO":
        return {"status": "open", "label": "24/7 OPEN", "next_event": None}
    tz_name = info.get("tz", "UTC")
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = dt.timezone.utc
    now = dt.datetime.now(tz)
    open_h, open_m = map(int, info.get("open", "09:30").split(":"))
    close_h, close_m = map(int, info.get("close", "16:00").split(":"))
    open_time  = now.replace(hour=open_h, minute=open_m, second=0, microsecond=0)
    close_time = now.replace(hour=close_h, minute=close_m, second=0, microsecond=0)
    # Weekends
    if now.weekday() >= 5:
        return {"status": "closed", "label": "WEEKEND", "local_time": now.strftime("%H:%M")}
    if now < open_time:
        mins = int((open_time - now).total_seconds() // 60)
        return {"status": "pre", "label": "PRE-MARKET", "opens_in_mins": mins,
                "local_time": now.strftime("%H:%M")}
    # FIX M3/B7 parity: strict < so the exchange shows CLOSED at exactly close_time,
    # not one extra minute OPEN after the bell.
    if now < close_time:
        mins = int((close_time - now).total_seconds() // 60)
        return {"status": "open", "label": "OPEN", "closes_in_mins": mins,
                "local_time": now.strftime("%H:%M")}
    return {"status": "closed", "label": "CLOSED", "local_time": now.strftime("%H:%M")}


def _user_watchlist(user: models.User) -> list[str]:
    """Return the user's watchlist, falling back to DEFAULT_WATCHLIST."""
    wl = user.watchlist
    if not wl:
        return DEFAULT_WATCHLIST[:]
    return wl

def _etag(value: str) -> str:
    # Cache validator, not a security control.
    return hashlib.sha1(value.encode(), usedforsecurity=False).hexdigest()[:16]


def _probe_tickers_parallel(tickers: list[str], max_workers: int = 10) -> set[str]:
    """Validate a batch of non-preloaded tickers against yfinance concurrently.

    Probing sequentially (one `yf.Ticker(t).fast_info` HTTP round-trip per
    ticker) turns a 50-asset watchlist save into tens of seconds of serial
    network latency. Each probe is independent I/O, so a small thread pool
    collapses that to roughly the slowest single probe.
    """
    if not tickers:
        return set()
    import yfinance as yf
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _probe(t: str) -> str | None:
        try:
            info = yf.Ticker(t).fast_info
            return t if getattr(info, "last_price", None) is not None else None
        except Exception:
            return None

    valid: set[str] = set()
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tickers))) as pool:
        futures = {pool.submit(_probe, t): t for t in tickers}
        for future in as_completed(futures, timeout=15):
            try:
                result = future.result()
            except Exception:
                result = None
            if result:
                valid.add(result)
    return valid

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

# Redis client must be created before _lifespan so the startup coroutine can reference it.
_redis_client = redis.from_url(REDIS_URL, decode_responses=True) if REDIS_URL else None


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """FastAPI lifespan handler — replaces deprecated @app.on_event('startup')."""
    # Publish the running loop so synchronous routes can safely await Redis
    # coroutines on it instead of creating (and closing) throwaway loops.
    redis_store.set_app_loop(asyncio.get_running_loop())
    init_db()
    # Register the server signing key in the DB for audit key history (Item 8)
    _enforce_server_identity_pin()
    db = SessionLocal()
    try:
        security_service.server_identity.register_in_db(db)
    finally:
        db.close()
    if _redis_client:
        try:
            await _redis_client.ping()
        except Exception as exc:
            if ENVIRONMENT == "production":
                raise RuntimeError("Redis is required and unavailable") from exc
    sweeper = asyncio.create_task(_order_sweeper()) if ORDER_SWEEPER_ENABLED else None
    scheduler = asyncio.create_task(_shadow_scheduler()) if SHADOW_SCHEDULER_ENABLED else None
    research_worker = _start_embedded_worker() if RESEARCH_WORKER_MODE == "embedded" else None
    try:
        yield  # ── application runs here ──
    finally:
        if sweeper:
            sweeper.cancel()
        if scheduler:
            scheduler.cancel()
        if research_worker:
            await asyncio.to_thread(_stop_embedded_worker, research_worker)
        redis_store.set_app_loop(None)


def _start_embedded_worker() -> subprocess.Popen:
    """Run one research worker as a child of this API process.

    It is a separate process, so research never competes with requests for
    this process's threads, GIL or database connections. Each API process
    (each gunicorn worker) starts its own; they share the queue safely. To
    scale workers independently, run them as their own service instead
    (RESEARCH_WORKER_MODE=external).
    """
    log.info("starting embedded research worker")
    # Its stdin is a lifeline: only this process holds the write end, and the
    # OS closes it when this process exits, however it exits (even killed
    # outright, as uvicorn --reload does on Windows), so the worker never
    # outlives the API process.
    return subprocess.Popen([sys.executable, "-m", "backend.worker", "--lifeline"],
                            cwd=str(BASE_DIR), stdin=subprocess.PIPE)


def _stop_embedded_worker(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    # Closing the lifeline stops the worker gracefully on every OS (it hands
    # its current job back to the queue); terminate() is a hard kill on Windows.
    proc.stdin.close()
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(5)


def _enforce_server_identity_pin() -> None:
    """Refuse to start if the signing key is not the pinned one."""
    security_service.enforce_identity_pin(TRUSTED_SERVER_DSA_FINGERPRINT)


async def _order_sweeper() -> None:
    """Fill resting paper orders as the market moves.

    Fills are driven by this clock, never by a client reading its order list.
    Each worker may run one; paper_broker's compare-and-set transitions make
    concurrent sweeps safe.
    """
    while True:
        await asyncio.sleep(ORDER_SWEEP_INTERVAL_SECONDS)
        try:
            await asyncio.to_thread(sweep_open_orders_once)
        except Exception:
            log.exception("order sweeper iteration failed")


_SWEEP_LOCK_KEY = 7_316_405_312_119


def sweep_open_orders_once() -> int:
    """One sweep, by at most one process at a time across the deployment.

    Every API process runs a sweeper; whichever takes the advisory lock
    first sweeps and the rest skip this tick, instead of all of them loading
    the same orders and fetching the same prices. Session-level lock on a
    connection of its own: fills commit several times during a sweep.
    """
    with engine.connect() as lock:
        if not lock.execute(select(func.pg_try_advisory_lock(_SWEEP_LOCK_KEY))).scalar():
            return 0
        try:
            db = SessionLocal()
            try:
                settled = 0
                for settle in (lambda: close_orders.execute(db, _redis_client),
                               lambda: paper_broker.process_open_orders(db, _redis_client),
                               lambda: paper_broker.reject_abandoned_orders(db),
                               lambda: close_orders.book(db)):
                    for trade, outcome in settle():
                        if outcome.status == "NOT_OPEN":
                            continue
                        order_entry.record_outcome(db, trade, outcome.reason)
                        settled += 1
                return settled
            finally:
                db.close()
        finally:
            lock.execute(select(func.pg_advisory_unlock(_SWEEP_LOCK_KEY)))
            lock.commit()


async def _shadow_scheduler() -> None:
    """Queue each started deployment's next shadow session as it falls due
    (services/shadow_scheduler.py)."""
    while True:
        await asyncio.sleep(SHADOW_SCHEDULE_INTERVAL_SECONDS)
        try:
            await asyncio.to_thread(schedule_shadow_sessions_once)
        except Exception:
            log.exception("shadow scheduler iteration failed")


_SHADOW_SCHEDULE_LOCK_KEY = 7_316_405_312_120


def schedule_shadow_sessions_once() -> int:
    """One tick of the shadow-session scheduler, by at most one process at a
    time across the deployment, as ``sweep_open_orders_once``: whichever
    takes the advisory lock first queues, and the rest skip this tick. Then
    it places the orders of the canaries' sessions (canary_orders.py).
    Returns how many sessions it queued."""
    with engine.connect() as lock:
        if not lock.execute(select(func.pg_try_advisory_lock(_SHADOW_SCHEDULE_LOCK_KEY))).scalar():
            return 0
        try:
            db = SessionLocal()
            try:
                queued = shadow_scheduler.schedule_once(db)
                canary_orders.place(db, _redis_client)
                return queued
            finally:
                db.close()
        finally:
            lock.execute(select(func.pg_advisory_unlock(_SHADOW_SCHEDULE_LOCK_KEY)))
            lock.commit()


# /docs, /redoc and the raw OpenAPI schema disclose every route, request/
# response model and field name. Fine for local development; an
# unauthenticated map of the entire API is unnecessary exposure once live.
_docs_enabled = ENVIRONMENT != "production"
app = FastAPI(
    title="QuantumSentinel API", version=APP_VERSION, lifespan=_lifespan,
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
app.add_middleware(GZipMiddleware, minimum_size=1024)

app.add_middleware(
    CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-CSRF-Token", "Idempotency-Key", "X-Research-Pipeline",
                   "If-None-Match", "X-QS-API-KEY", "X-QS-Key-ID", "X-QS-Timestamp",
                   "X-QS-Nonce", "X-QS-Signature"],
)


@app.exception_handler(redis_store.RiskStateUnavailable)
async def _risk_state_unavailable(_request, _exc):
    # Security-critical shared state (kill switches) could not be read:
    # refuse the action rather than assume the state is permissive.
    return JSONResponse({"detail": "risk state unavailable"}, status_code=503)


def _non_finite_as_text(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)                     # "nan", "inf", "-inf"
    if isinstance(value, dict):
        return {k: _non_finite_as_text(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_non_finite_as_text(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def _invalid_request(_request, exc: RequestValidationError):
    # FastAPI's own 422 response, except that a rejected NaN or Infinity
    # echoed back as the error's input is written as text: JSON cannot carry
    # it, and encoding it turned the 422 into a 500.
    return JSONResponse({"detail": _non_finite_as_text(jsonable_encoder(exc.errors()))}, status_code=422)


@app.exception_handler(SQLAlchemyTimeoutError)
async def _database_busy(_request, _exc):
    # Every pooled connection stayed busy for DB_POOL_TIMEOUT_SECONDS: shed
    # the request with a retryable status instead of a 500.
    log.warning("database connection pool exhausted")
    return JSONResponse({"detail": "database busy, retry shortly"}, status_code=503,
                        headers={"Retry-After": "1"})


@app.exception_handler(OperationalError)
async def _database_unavailable(_request, exc):
    # Server unreachable, connection lost, or a statement/lock timeout fired.
    log.error("database operation failed: %s", exc.orig if exc.orig is not None else exc)
    return JSONResponse({"detail": "database unavailable, retry shortly"}, status_code=503,
                        headers={"Retry-After": "5"})

HTTP_REQUESTS = Counter("quantumsentinel_http_requests_total", "HTTP requests", ["method", "path", "status"])
HTTP_LATENCY = Histogram("quantumsentinel_http_request_duration_seconds", "HTTP request latency", ["method", "path"])

# Bounded in-memory limiter for the single-process reference deployment. It
# deliberately protects write paths even before a user has authenticated.
#
# Keys are (principal, path) pairs and paths include dynamic segments such as
# /api/price/{ticker}, so the map has to be swept or it grows without bound for
# the lifetime of the process.
#
# Buckets are kept in least-recently-used order (each request moves its key to
# the end), so expired buckets and eviction candidates are always at the front.
# Housekeeping pops from the front: O(1) amortised per request. Scanning and
# sorting the whole map instead cost ~13 ms per request once it held
# _RATE_MAX_KEYS live keys, which any client can cause by requesting distinct
# paths.
_request_windows: OrderedDict[str, deque[float]] = OrderedDict()
_RATE_WINDOW_SECONDS = 60
_RATE_MAX_KEYS = 20_000

# The shared (Redis) counter: increment and give the key its expiry in one
# atomic step. As two commands, INCR then EXPIRE only when the count was 1, a
# failure between them (a dropped connection, a killed worker) left a key that
# never expires: its count only grows, and once past the limit that principal
# got 429 on that path for good. Setting the expiry whenever the key has none
# (TTL -1) also repairs any key an earlier release left in that state.
_RATE_INCR_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if redis.call('TTL', KEYS[1]) < 0 then
  redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return count
"""


def _rate_window(key: str, now: float) -> deque[float]:
    """The bucket for ``key``, after dropping buckets whose window has fully expired."""
    while _request_windows:
        oldest = next(iter(_request_windows.values()))
        if oldest and now - oldest[-1] <= _RATE_WINDOW_SECONDS:
            break
        _request_windows.popitem(last=False)
    window = _request_windows.get(key)
    if window is None:
        # Hard ceiling: evict the least-recently-seen bucket rather than let
        # memory grow without bound.
        if len(_request_windows) >= _RATE_MAX_KEYS:
            _request_windows.popitem(last=False)
        window = _request_windows[key] = deque()
    else:
        _request_windows.move_to_end(key)
    return window


# Bucket keys must name a principal the client cannot invent. Header values are
# client-chosen until verified, so keying on a raw header let a client start a
# fresh bucket on every request with a new made-up value: 30 of 30 logins under
# distinct emails reached the password check, against 10 and then 429 without
# the header. Credentials therefore count only once proven: an access token by
# its signature (keyed on its user, so re-issued tokens share one bucket), and an
# API key once this process has accepted it. Anything else, and every
# /api/auth/ route, is keyed on the client address.
_rate_users: OrderedDict[str, str] = OrderedDict()       # access token -> user id
_rate_api_keys: OrderedDict[str, None] = OrderedDict()   # sha256 of accepted keys
_RATE_PRINCIPAL_CACHE = 10_000
_HMAC_HEADERS = ("x-qs-key-id", "x-qs-timestamp", "x-qs-nonce", "x-qs-signature")


def _remember(cache: OrderedDict, key: str, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > _RATE_PRINCIPAL_CACHE:
        cache.popitem(last=False)


def _sdk_api_key_hash(request: Request) -> str | None:
    """Hash of the legacy API key that ``require_api_scope`` would check."""
    if all(request.headers.get(name) for name in _HMAC_HEADERS):
        return None  # the HMAC path ignores X-QS-API-KEY
    raw = request.headers.get("x-qs-api-key")
    return hashlib.sha256(raw.encode()).hexdigest() if raw else None


def _rate_principal(request: Request, client: str, sdk_key: str | None) -> str:
    path = request.url.path
    if path.startswith("/api/auth/"):
        return client
    if path.startswith("/api/sdk/"):
        if sdk_key in _rate_api_keys:
            _rate_api_keys.move_to_end(sdk_key)
            return f"key:{sdk_key[:16]}"
        return client
    # Same precedence as get_current_user: the cookie, then a Bearer header.
    token = request.cookies.get("qs_access")
    if not token:
        authorization = request.headers.get("authorization", "")
        token = authorization.split(" ", 1)[1] if authorization.startswith("Bearer ") else None
    if not token:
        return client
    user_id = _rate_users.get(token)
    if user_id is None:
        payload = auth_service.decode_access_token(token)
        if not payload:
            return client
        user_id = payload["sub"]
        _remember(_rate_users, token, user_id)
    else:
        _rate_users.move_to_end(token)
    return f"user:{user_id}"


class SecurityHeadersAndRateLimit:
    """Rate limiting, request metrics and security headers for every HTTP response.

    Plain ASGI rather than ``@app.middleware("http")``: that form runs each
    request in its own task group behind memory streams, which measured
    ~0.4 ms per request here — about half the time of a trivial endpoint.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        client = request.client.host if request.client else "unknown"
        sdk_key = _sdk_api_key_hash(request) if request.url.path.startswith("/api/sdk/") else None
        key = f"{_rate_principal(request, client, sdk_key)}:{request.url.path}"
        now = time.monotonic()
        limit = 10 if request.url.path.startswith("/api/auth/") else 240
        current = 0
        if _redis_client:
            try:
                current = int(await _redis_client.eval(
                    _RATE_INCR_SCRIPT, 1, f"qs:rate:{key}", _RATE_WINDOW_SECONDS))
            except Exception:
                if ENVIRONMENT == "production":
                    await JSONResponse({"detail": "Rate-limit service unavailable"},
                                       status_code=503)(scope, receive, send)
                    return
                current = 0
        if not _redis_client or current == 0:
            window = _rate_window(key, now)
            while window and now - window[0] > _RATE_WINDOW_SECONDS:
                window.popleft()
            current = len(window) + 1
            window.append(now)
        if current > limit:
            await JSONResponse({"detail": "Rate limit exceeded"}, status_code=429,
                               headers={"Retry-After": "60"})(scope, receive, send)
            return
        started = time.perf_counter()

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                if sdk_key and message["status"] < 400 and sdk_key not in _rate_api_keys:
                    _remember(_rate_api_keys, sdk_key, None)
                metric_path = getattr(scope.get("route"), "path", request.url.path)
                HTTP_REQUESTS.labels(request.method, metric_path, str(message["status"])).inc()
                HTTP_LATENCY.labels(request.method, metric_path).observe(time.perf_counter() - started)
                headers = MutableHeaders(scope=message)
                headers["X-RateLimit-Limit"] = str(limit)
                headers["X-RateLimit-Remaining"] = str(max(0, limit - current))
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
                # CSP: scripts only from this origin (Three.js is self-hosted), no
                # unsafe-inline/eval, explicit form-action/object-src.
                #
                # style-src DOES need 'unsafe-inline': the frontend renders its Research
                # and Lab result panels (and a fair amount of index.html itself) with
                # inline `style="..."` attributes rather than a stylesheet — hundreds of
                # them, generated dynamically per request (metric cards, tables, mini
                # charts). Without 'unsafe-inline' here, browsers silently drop every one
                # of those styles, so most of Research/Lab renders unstyled/broken while
                # script-src stays fully locked down (inline styles cannot execute
                # script, so this doesn't reopen the XSS surface script-src closes).
                ws_policy = "wss:" if ENVIRONMENT == "production" else "wss: ws:"
                headers["Content-Security-Policy"] = (
                    "default-src 'self'; "
                    "script-src 'self'; "
                    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                    "font-src 'self' https://fonts.gstatic.com data:; "
                    "img-src 'self' data:; "
                    f"connect-src 'self' {ws_policy} https://api.github.com https://api.pwnedpasswords.com; "
                    "frame-ancestors 'none'; "
                    "base-uri 'self'; "
                    "object-src 'none'; "
                    "form-action 'self'"
                )
            await send(message)

        await self.app(scope, receive, send_with_headers)


# Added last, so it wraps every other middleware: TrustedHost rejections and
# CORS preflights carry the security headers too.
app.add_middleware(SecurityHeadersAndRateLimit)


# Startup logic is in _lifespan() above (FastAPI lifespan context manager).


# --------------------------------------------------------------------------
# Auth dependency — MUST be defined before any route that uses Depends(get_current_user)
# --------------------------------------------------------------------------
def get_current_user(
    request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> models.User:
    """Extract auth token from HttpOnly cookie (browser) or Authorization header (SDK)."""
    token = None
    from_cookie = False
    # Priority 1: HttpOnly cookie (browser sessions)
    cookie_token = request.cookies.get("qs_access")
    if cookie_token:
        token = cookie_token
        from_cookie = True
    # Priority 2: Bearer token (SDK / API clients)
    elif authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ", 1)[1]
    if not token:
        raise HTTPException(401, "Missing authentication")
    payload = auth_service.decode_access_token(token)
    if not payload:
        raise HTTPException(401, "Invalid or expired token")
    # Validate CSRF for state-changing browser requests.
    # The token must be bound to *this* session: a merely well-signed token
    # issued to some other account would otherwise satisfy the double-submit
    # check, which defeats the point of the pattern.
    if from_cookie and request.method not in ("GET", "HEAD", "OPTIONS"):
        # The token MUST come from the custom header. Falling back to the
        # qs_csrf cookie would validate the cookie against itself: a browser
        # attaches cookies to cross-site requests automatically, so an
        # attacker's forged form/fetch would satisfy the check with zero
        # knowledge of the token. Only a header — which cross-origin callers
        # cannot set without a passing CORS preflight — proves the request
        # originated from our own JS.
        csrf_token = request.headers.get("X-CSRF-Token")
        if not csrf_token or not auth_service.verify_csrf_token(csrf_token, session_id=payload["sub"]):
            raise HTTPException(403, "Invalid or missing CSRF token")
    user = db.get(models.User, payload["sub"])
    if not user or not user.is_active:
        raise HTTPException(401, "User not found or inactive")
    return user


def get_session_user(request: Request, db: Session = Depends(get_db)) -> models.User:
    """The user of a browser session, and only of one: the request must carry
    the session cookie (and, as for any cookie on a state-changing request,
    this session's CSRF token in X-CSRF-Token). An SDK's bearer token or an
    API key is refused even when valid, so what this guards (a person
    accepting a model's proposal) is never done by a script holding a
    credential. That a person made the click is enforced by transport only:
    a script that drives the user's own browser session passes."""
    if not request.cookies.get("qs_access"):
        raise HTTPException(401, "This action needs a browser session")
    return get_current_user(request, authorization=None, db=db)


def require_api_scope(scope: str):
    """API key auth: supports both legacy bearer key and HMAC-signed requests (Item 7)."""
    async def dependency(
        request: Request,
        x_qs_api_key: str | None = Header(default=None),
        x_qs_key_id: str | None = Header(default=None),
        x_qs_timestamp: str | None = Header(default=None),
        x_qs_nonce: str | None = Header(default=None),
        x_qs_signature: str | None = Header(default=None),
        db: Session = Depends(get_db),
    ) -> models.ApiKey:
        # Path 1: HMAC-signed request (Item 7)
        if x_qs_key_id and x_qs_timestamp and x_qs_nonce and x_qs_signature:
            body = await request.body()
            key = integration_service.verify_hmac_request(
                db, x_qs_key_id, x_qs_timestamp, x_qs_nonce,
                x_qs_signature, request.method, str(request.url.path), body, scope,
            )
            if not key:
                raise HTTPException(403, "Invalid HMAC signature or insufficient scope")
            # Only an authenticated request may consume its nonce: consuming
            # first would let forged requests burn a client's valid nonces.
            # Redis when configured, otherwise the per-process store (dev).
            if not await redis_store.consume_api_nonce(_redis_client, x_qs_key_id, x_qs_nonce):
                raise HTTPException(409, "API request nonce already used")
            return key
        # Path 2: Legacy bearer API key
        if not x_qs_api_key:
            raise HTTPException(401, "Missing X-QS-API-KEY or HMAC signature headers")
        key = integration_service.verify_api_key(db, x_qs_api_key, scope)
        if not key:
            raise HTTPException(403, "Invalid API key or insufficient scope")
        return key
    return dependency


# --------------------------------------------------------------------------
# Health + metrics
# --------------------------------------------------------------------------
@app.get("/health/live", include_in_schema=False)
def liveness():
    return {"status": "ok"}


@app.get("/health/ready", include_in_schema=False)
async def readiness(db: Session = Depends(get_db)):
    # Blocking I/O: run it off the event loop so a slow or saturated database
    # cannot stall every other request this process is serving.
    await run_in_threadpool(db.execute, select(1))
    if _redis_client:
        await _redis_client.ping()
    return {"status": "ready", "database": "ok",
            "redis": "ok" if _redis_client else "not_configured"}


@app.get("/metrics", include_in_schema=False)
def metrics(user: models.User = Depends(get_current_user)):
    """Prometheus metrics — requires a valid bearer token to prevent public exposure."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)




# --------------------------------------------------------------------------
# Auth endpoints
# --------------------------------------------------------------------------
@app.post("/api/auth/register")
def register(req: schemas.RegisterRequest, request: Request, db: Session = Depends(get_db)):
    existing = db.execute(select(models.User).where(models.User.email == req.email)).scalar_one_or_none()

    # Pay the same Argon2id + PQC keygen cost whether or not the email is
    # taken. Login already does the equivalent (hash a dummy value when the
    # user doesn't exist, see the "Constant-time" comment below) so that
    # response latency can't be used to enumerate accounts; before this fix,
    # register's existing-email path returned near-instantly while the
    # new-account path spent ~100ms+ on this work, making the two paths
    # distinguishable purely by timing even if the 409 message were removed.
    password_hash = auth_service.hash_password(req.password)
    kem_pk, kem_sk, kem_ms = pqc.kem_keygen()
    dsa_pk, dsa_sk, dsa_ms = pqc.dsa_keygen()

    if existing:
        raise HTTPException(409, "Email already registered")

    user = models.User(email=req.email, password_hash=password_hash)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        # Two concurrent registrations for the same email can both pass the
        # SELECT check above before either commits; the DB's unique
        # constraint on users.email is the real guard. Without this handler
        # the second request surfaces as a raw 500 instead of the same 409
        # the first-checked path already returns.
        db.rollback()
        raise HTTPException(409, "Email already registered")
    db.refresh(user)

    # PQC identity keys were already generated above (kem_pk/kem_sk/dsa_pk/dsa_sk).
    db.add(models.KeyPair(user_id=user.id, algorithm="ML-KEM-768",
                           public_key=pqc.b64(kem_pk), private_key=security_service.protect_private_key(pqc.b64(kem_sk))))
    db.add(models.KeyPair(user_id=user.id, algorithm="ML-DSA-65",
                           public_key=pqc.b64(dsa_pk), private_key=security_service.protect_private_key(pqc.b64(dsa_sk))))
    db.commit()

    security_service.write_audit_log(db, user.id, "USER_REGISTERED", "user", user.id,
                                      {"email": user.email})

    # HIBP k-anonymity breach check (non-blocking warning only)
    hibp_count = auth_service.check_hibp(req.password)
    breach_warning = None
    if hibp_count > 0:
        breach_warning = (
            f"Your password has appeared {hibp_count:,} time(s) in known data breaches "
            "(HaveIBeenPwned). We strongly recommend choosing a different password before "
            "your first login."
        )

    return {
        "user_id": user.id, "email": user.email, "tier": user.tier,
        "created_at": user.created_at.isoformat(),
        "keygen_ms": {"ml_kem_768": round(kem_ms, 3), "ml_dsa_65": round(dsa_ms, 3)},
        "breach_warning": breach_warning,
    }


@app.post("/api/auth/login")
def login(req: schemas.LoginRequest, request: Request, db: Session = Depends(get_db)):
    client_ip = request.client.host if request.client else None

    # Rate limit check — must happen BEFORE password verification
    is_locked, retry_after = auth_service.check_rate_limit(req.email, client_ip)
    if is_locked:
        raise HTTPException(
            status_code=429,
            detail=f"Too many failed attempts. Try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    user = db.execute(select(models.User).where(models.User.email == req.email)).scalar_one_or_none()

    # Constant-time: always call verify_password even if user not found
    dummy_hash = "$argon2id$v=19$m=65536,t=3,p=4$AAAAAAAAAAAAAAAAAAAAAA$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    stored = user.password_hash if user else dummy_hash
    is_valid, needs_rehash = auth_service.verify_password(req.password, stored)

    if not user or not is_valid:
        lockout = auth_service.record_failed_attempt(req.email, client_ip)
        if lockout:
            raise HTTPException(
                status_code=429,
                detail=f"Account temporarily locked after repeated failures. Try again in {lockout} seconds.",
                headers={"Retry-After": str(lockout)},
            )
        raise HTTPException(401, "Invalid credentials")

    # Successful login — clear failure counter
    auth_service.clear_failed_attempts(req.email, client_ip)

    # Transparent hash upgrade: PBKDF2 → Argon2id
    if needs_rehash:
        user.password_hash = auth_service.hash_password(req.password)
        db.commit()

    # Item 1: Issue HttpOnly cookies instead of returning token in body
    access_token = auth_service.create_access_token(user.id, user.tier)
    refresh_raw, family_id = auth_service.create_refresh_token(db, user.id)
    csrf_token = auth_service.generate_csrf_token(user.id)

    security_service.write_audit_log(db, user.id, "USER_LOGIN", "user", user.id,
                                      {"ip": client_ip, "hash_upgraded": needs_rehash})

    # Cache refresh token in Redis for fast lookup. Dispatched onto the
    # application's own event loop (see redis_store.run_sync) rather than a
    # throwaway one — the async redis client's connections are bound to the
    # loop that created them, so running them elsewhere silently fails.
    if _redis_client:
        token_hash = hashlib.sha256(refresh_raw.encode()).hexdigest()
        redis_store.run_sync(
            redis_store.cache_refresh_token(_redis_client, token_hash, user.id, REFRESH_TOKEN_SECONDS)
        )

    response = JSONResponse(content={
        "token_type": "cookie",
        "expires_in": JWT_EXPIRE_SECONDS,
        "csrf_token": csrf_token,
        "user": {"user_id": user.id, "email": user.email, "tier": user.tier,
                 "beginner_mode": user.beginner_mode}
    })
    # Set HttpOnly access token cookie
    response.set_cookie(
        key="qs_access", value=access_token,
        httponly=True, secure=COOKIE_SECURE, samesite=COOKIE_SAMESITE,
        domain=COOKIE_DOMAIN, max_age=JWT_EXPIRE_SECONDS, path="/",
    )
    # Set HttpOnly refresh token cookie
    response.set_cookie(
        key="qs_refresh", value=refresh_raw,
        httponly=True, secure=COOKIE_SECURE, samesite=COOKIE_SAMESITE,
        domain=COOKIE_DOMAIN, max_age=REFRESH_TOKEN_SECONDS, path="/api/auth/",
    )
    # Set CSRF token as a readable cookie (double-submit pattern)
    response.set_cookie(
        key="qs_csrf", value=csrf_token,
        httponly=False, secure=COOKIE_SECURE, samesite=COOKIE_SAMESITE,
        domain=COOKIE_DOMAIN, max_age=JWT_EXPIRE_SECONDS, path="/",
    )
    return response


@app.post("/api/auth/refresh")
def refresh_session(request: Request, db: Session = Depends(get_db)):
    """Rotate the refresh token and issue a new access token via HttpOnly cookies."""
    refresh_raw = request.cookies.get("qs_refresh")
    if not refresh_raw:
        raise HTTPException(401, "Missing refresh token")

    result = auth_service.rotate_refresh_token(db, refresh_raw, _redis_client)
    if not result:
        # Clear stale cookies
        response = JSONResponse({"detail": "Invalid or expired refresh token"}, status_code=401)
        response.delete_cookie("qs_access", path="/")
        response.delete_cookie("qs_refresh", path="/api/auth/")
        response.delete_cookie("qs_csrf", path="/")
        return response

    new_refresh_raw, user_id, family_id = result
    user = db.get(models.User, user_id)
    if not user or not user.is_active:
        raise HTTPException(401, "User not found or inactive")

    new_access = auth_service.create_access_token(user.id, user.tier)
    csrf_token = auth_service.generate_csrf_token(user.id)

    # Update Redis cache
    if _redis_client:
        old_hash = hashlib.sha256(refresh_raw.encode()).hexdigest()
        new_hash = hashlib.sha256(new_refresh_raw.encode()).hexdigest()
        redis_store.run_sync(redis_store.invalidate_refresh_token(_redis_client, old_hash))
        redis_store.run_sync(
            redis_store.cache_refresh_token(_redis_client, new_hash, user.id, REFRESH_TOKEN_SECONDS)
        )

    response = JSONResponse(content={
        "token_type": "cookie",
        "expires_in": JWT_EXPIRE_SECONDS,
        "csrf_token": csrf_token,
        "user": {"user_id": user.id, "email": user.email, "tier": user.tier,
                 "beginner_mode": user.beginner_mode},
    })
    response.set_cookie(
        key="qs_access", value=new_access,
        httponly=True, secure=COOKIE_SECURE, samesite=COOKIE_SAMESITE,
        domain=COOKIE_DOMAIN, max_age=JWT_EXPIRE_SECONDS, path="/",
    )
    response.set_cookie(
        key="qs_refresh", value=new_refresh_raw,
        httponly=True, secure=COOKIE_SECURE, samesite=COOKIE_SAMESITE,
        domain=COOKIE_DOMAIN, max_age=REFRESH_TOKEN_SECONDS, path="/api/auth/",
    )
    response.set_cookie(
        key="qs_csrf", value=csrf_token,
        httponly=False, secure=COOKIE_SECURE, samesite=COOKIE_SAMESITE,
        domain=COOKIE_DOMAIN, max_age=JWT_EXPIRE_SECONDS, path="/",
    )
    return response


@app.post("/api/auth/logout")
def logout(request: Request, db: Session = Depends(get_db)):
    """Revoke refresh token and clear all auth cookies."""
    refresh_raw = request.cookies.get("qs_refresh")
    if refresh_raw:
        auth_service.revoke_refresh_token(db, refresh_raw)
        if _redis_client:
            token_hash = hashlib.sha256(refresh_raw.encode()).hexdigest()
            redis_store.run_sync(redis_store.invalidate_refresh_token(_redis_client, token_hash))
    response = JSONResponse({"status": "logged_out"})
    response.delete_cookie("qs_access", path="/")
    response.delete_cookie("qs_refresh", path="/api/auth/")
    response.delete_cookie("qs_csrf", path="/")
    return response


@app.post("/api/auth/logout-all")
def logout_all(request: Request, user: models.User = Depends(get_current_user),
                db: Session = Depends(get_db)):
    """Revoke every refresh-token family for this account ("log out everywhere"),
    e.g. after a stolen device or a shared-computer login. Requires the same
    authenticated session (JWT + CSRF) as any other state-changing endpoint —
    unlike plain /api/auth/logout, this also invalidates OTHER active sessions,
    not just the caller's own cookies."""
    client_ip = request.client.host if request.client else None
    revoked = auth_service.revoke_user_refresh_tokens(db, user.id)
    security_service.write_audit_log(db, user.id, "USER_LOGOUT_ALL", "user", user.id,
                                      {"ip": client_ip, "revoked_families": revoked})
    response = JSONResponse({"status": "logged_out_all", "revoked_sessions": revoked})
    response.delete_cookie("qs_access", path="/")
    response.delete_cookie("qs_refresh", path="/api/auth/")
    response.delete_cookie("qs_csrf", path="/")
    return response


@app.post("/api/auth/pqc-handshake")
def pqc_handshake(req: schemas.HandshakeRequest, user: models.User = Depends(get_current_user),
                   db: Session = Depends(get_db)):
    result = auth_service.perform_handshake(
        db, user.id, req.x25519_public_key, req.ml_kem_public_key, req.client_nonce,
        redis_client=_redis_client,
    )
    security_service.write_audit_log(db, user.id, "PQC_HANDSHAKE", "session",
                                      result["session_id"], {"kem_ms": result["kem_encapsulate_ms"]})
    return result


# --------------------------------------------------------------------------
# User settings endpoint
# --------------------------------------------------------------------------
@app.patch("/api/user/settings")
def update_user_settings(
    req: schemas.UserSettingsRequest,
    user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Partial update of per-user preferences (PATCH semantics — only provided fields updated)."""
    if req.beginner_mode is not None:
        user.beginner_mode = req.beginner_mode
    db.commit()
    return {
        "user_id": user.id,
        "email": user.email,
        "beginner_mode": user.beginner_mode,
    }



# --------------------------------------------------------------------------
# Signal endpoints
# --------------------------------------------------------------------------
@app.get("/api/signals/latest")
def latest_signals(
    request: Request,
    assets: Optional[str] = Query(None, description="Comma-separated tickers to filter. Omit to use user watchlist."),
    user: models.User = Depends(get_current_user),
):
    """Return cached signals, filtered to the user's watchlist (or ?assets= override).
    Supports ETag / 304 Not Modified to minimise bandwidth at scale.
    """
    data = signal_engine.get_cached_signals()

    # Determine filter list: query param > user watchlist > exchange filter > all
    if assets:
        wanted = {t.strip().upper() for t in assets.split(",") if t.strip()}
    else:
        wl = _user_watchlist(user)
        # Also apply exchange filter if user has preferences set.
        # FIX: ASSET_EXCHANGE_MAP only covers the 20 preloaded TRACKED_ASSETS
        # (see get_cached_signals below), so a watchlisted ticker outside that
        # set used to silently resolve to "US" here regardless of its real
        # exchange — infer_exchange() is the same suffix-based fallback
        # search_assets()/compute_single_asset() already use for exactly this.
        preferred_ex = set(user.preferred_exchanges or ["US"])
        exchange_map = signal_engine.ASSET_EXCHANGE_MAP
        wanted = {t for t in wl if (exchange_map.get(t) or signal_engine.infer_exchange(t)) in preferred_ex} or set(wl)

    # FIX: the ETag previously hashed data.get("n_assets") — the SHARED
    # preloaded-cache's asset count, which is always 20 and never changes —
    # not the caller's actual filtered result. The comment above this used to
    # claim it "correctly invalidates... after watchlist edit", but it never
    # did: a browser's fetch() automatically sends If-None-Match with a
    # previously-seen ETag, so after a user edited their watchlist or
    # exchange preferences the server would still recognise the old tag
    # (unchanged, since it never depended on `wanted`) and incorrectly
    # answer 304 Not Modified, silently serving the pre-edit result until the
    # shared cache happened to regenerate on its own ~30-60s cycle. Hashing
    # the resolved `wanted` set alongside the cache generation timestamp
    # makes the tag change exactly when the personalized response would.
    tag = _etag(str(data.get("generated_at", "")) + "|" + ",".join(sorted(wanted)))
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304, headers={"ETag": tag, "Cache-Control": "no-cache"})

    filtered_signals = [s for s in data.get("signals", []) if s.get("asset") in wanted]
    # FIX: get_cached_signals() only ever computes the 20 preloaded
    # TRACKED_ASSETS — any watchlisted ticker outside that set (the entire
    # point of the search/watchlist feature, which explicitly supports any
    # searchable ticker) was silently absent from `data["signals"]` and so
    # could never appear here, vanishing from the dashboard on every reload,
    # poll, or the next WebSocket push even though it was still watchlisted.
    # compute_single_asset() is the same on-demand path the search bar
    # already uses, cached for _ONDEMAND_TTL seconds, so this only pays the
    # live-fetch cost once per ticker per cache window.
    have = {s.get("asset") for s in filtered_signals}
    for ticker in wanted - have:
        extra = signal_engine.compute_single_asset(ticker)
        if extra:
            filtered_signals.append(extra)
    result = dict(data)
    result["signals"] = filtered_signals
    result["n_assets"] = len(filtered_signals)
    result["total_assets"] = data.get("n_assets", len(data.get("signals", [])))
    result["watchlist"] = sorted(wanted)

    return JSONResponse(content=result, headers={
        "ETag": tag,
        "Cache-Control": "no-cache",
        "Vary": "Authorization",
    })


@app.post("/api/signals/refresh")
def refresh_signals(user: models.User = Depends(get_current_user)):
    """Force-refresh (bypasses cache) — used by the dashboard's manual refresh button."""
    signal_engine.invalidate_cache()
    return signal_engine.get_cached_signals()


@app.get("/api/signals/asset/{ticker}")
def get_asset_signal(ticker: str, user: models.User = Depends(get_current_user)):
    """Real-time on-demand signal for a single ticker (fetched live from Yahoo Finance).

    Called when the user searches for a specific asset on the dashboard.
    Results are cached for 30s to prevent hammering Yahoo Finance on each keystroke.
    Returns 404 if the ticker is invalid or has insufficient price history.
    """
    clean = ticker.strip().upper()
    if not clean or len(clean) > 20:
        raise HTTPException(400, "Invalid ticker symbol")
    result = signal_engine.compute_single_asset(clean)
    if result is None:
        raise HTTPException(404, f"No price data found for '{clean}'. "
                            "The symbol may be delisted or incorrectly formatted.")
    return result


@app.get("/api/signals/search")
def search_assets(q: str = "", user: models.User = Depends(get_current_user)):
    """Return matching tickers. Searches preloaded assets first, then includes
    the raw query so users can search any world ticker."""
    q = q.strip().upper()
    # FIX M5: `len(q) < 1` is always False after .strip() when `not q` already
    # handles the empty-string case — the redundant len() check is removed.
    if not q:
        return {"results": [], "total": 0}
    matches = [t for t in signal_engine.TRACKED_ASSETS if q in t.upper()][:10]
    if q not in matches and len(q) >= 1:
        matches.append(q)
    results = []
    for t in matches:
        exch = signal_engine.ASSET_EXCHANGE_MAP.get(t) or signal_engine.infer_exchange(t)
        meta = signal_engine.ASSET_METADATA.get(t, {})
        results.append({
            "ticker": t, "exchange": exch,
            "company_name": meta.get("name", t),
            "sector": meta.get("sector", ""),
        })
    return {"results": results, "total": len(results), "query": q}


@app.get("/api/price/{ticker}")
def get_live_price_endpoint(ticker: str, user: models.User = Depends(get_current_user)):
    """Always-fresh price for any ticker - 5-second micro-cache.
    Used by the order price preview for current bid/ask rather than stale signal price."""
    clean = ticker.strip().upper()
    if not clean or len(clean) > 20:
        raise HTTPException(400, "Invalid ticker symbol")
    result = signal_engine.get_live_price(clean)
    if result is None:
        raise HTTPException(404, f"No live price data found for '{clean}'")
    return result


@app.get("/api/asset/info/{ticker}")
def get_asset_info_endpoint(ticker: str, user: models.User = Depends(get_current_user)):
    """Rich metadata: instrument type, exchange, market open status, trading features.
    Called by the order form on asset change so the form adapts dynamically."""
    clean = ticker.strip().upper()
    if not clean or len(clean) > 20:
        raise HTTPException(400, "Invalid ticker symbol")
    result = signal_engine.get_asset_info(clean)
    if result is None:
        raise HTTPException(404, f"No info available for '{clean}'")
    result.pop("_fetched_at", None)
    return result



# WebSocket limits. The per-user count lives in Redis when configured so the
# limit holds across gunicorn workers; the dict is the single-process fallback.
_ws_connections: dict[str, int] = defaultdict(int)
_WS_MAX_PER_USER = 3
_WS_PUSH_INTERVAL = 30
_WS_MAX_MESSAGE_SIZE = 65536  # 64KB
_WS_COUNTER_TTL = 120         # refreshed while connected; bounds leaks from crashed workers
# asyncio timers can fire up to one clock resolution early (~15.6 ms on
# Windows); close this close to expiry rather than push once more.
_WS_EXPIRY_GRACE = 0.25
# Take a slot, refresh the counter's expiry, and give the slot back if it was
# over the limit, in one atomic step: as separate commands, a failure after
# INCR returned "not acquired" while keeping the slot, and the user's other
# open sockets kept refreshing its expiry, so the slot stayed taken.
_WS_ACQUIRE_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if count > tonumber(ARGV[2]) then
  redis.call('DECR', KEYS[1])
end
redis.call('EXPIRE', KEYS[1], ARGV[1])
return count
"""


async def _ws_acquire(user_id: str) -> tuple[bool, bool]:
    """Reserve a connection slot. Returns (acquired, counted_in_redis)."""
    if _redis_client:
        key = f"qs:ws:conn:{user_id}"
        try:
            count = int(await _redis_client.eval(
                _WS_ACQUIRE_SCRIPT, 1, key, _WS_COUNTER_TTL, _WS_MAX_PER_USER))
            if count > _WS_MAX_PER_USER:
                return False, False
            return True, True
        except Exception:
            if ENVIRONMENT == "production":
                return False, False
    if _ws_connections[user_id] >= _WS_MAX_PER_USER:
        return False, False
    _ws_connections[user_id] += 1
    return True, False


async def _ws_release(user_id: str, counted_in_redis: bool) -> None:
    if counted_in_redis:
        try:
            if int(await _redis_client.decr(f"qs:ws:conn:{user_id}")) < 0:
                await _redis_client.set(f"qs:ws:conn:{user_id}", 0, ex=_WS_COUNTER_TTL)
        except Exception:
            log.warning("could not release websocket slot for %s", user_id)
    else:
        _ws_connections[user_id] = max(0, _ws_connections[user_id] - 1)


def _ws_watchlist(user_id: str) -> list[str] | None:
    """The user's watchlist, or None when the account is gone or inactive.

    A session of its own per call: a socket stays open for minutes, and a
    session kept for its lifetime would hold a pooled connection the whole
    time, so a pool's worth of open dashboards left no connection for any
    HTTP request on the worker."""
    with SessionLocal() as db:
        user = db.get(models.User, user_id)
        return _user_watchlist(user) if user and user.is_active else None


@app.websocket("/api/signals/stream")
async def signal_stream(websocket: WebSocket):
    """Authenticated signal stream.

    * Authentication is the HttpOnly ``qs_access`` cookie only; tokens are
      never accepted in the subprotocol (they would land in proxy logs).
    * Origin must be an allowed origin.
    * At most 3 connections per user across all workers (Redis).
    * The socket is closed (4401) when the access token expires or the user
      is deactivated; the client reconnects with its refreshed cookie.
    * Client messages larger than 64KB close the socket (1009).
    * Every push carries a sequence number for gap detection.
    """
    origin = websocket.headers.get("origin")
    token = websocket.cookies.get("qs_access")
    payload = auth_service.decode_access_token(token) if token else None
    origin_ok = ("*" in CORS_ORIGINS) or (origin in CORS_ORIGINS)
    if not origin_ok or not payload:
        await websocket.close(code=4401)
        return
    user_id = payload["sub"]
    # Expiry as a monotonic deadline: the waits below run on the event loop's
    # monotonic clock, so checking against wall-clock time could disagree.
    deadline = time.monotonic() + (float(payload["exp"]) - time.time())
    acquired, in_redis = await _ws_acquire(user_id)
    if not acquired:
        await websocket.close(code=4429)  # too many connections
        return
    offered = [p.strip() for p in websocket.headers.get("sec-websocket-protocol", "").split(",") if p.strip()]
    try:
        if await asyncio.to_thread(_ws_watchlist, user_id) is None:
            await websocket.close(code=4401)
            return
        await websocket.accept(subprotocol="qs" if "qs" in offered else None)
        seq = 0
        while True:
            if deadline - time.monotonic() <= _WS_EXPIRY_GRACE:
                await websocket.close(code=4401, reason="session expired")
                break
            # Re-read the user every cycle: deactivation and watchlist edits
            # take effect on the next push, not at the next reconnect.
            watchlist = await asyncio.to_thread(_ws_watchlist, user_id)
            if watchlist is None:
                await websocket.close(code=4401, reason="account inactive")
                break
            if in_redis:
                try:
                    await _redis_client.expire(f"qs:ws:conn:{user_id}", _WS_COUNTER_TTL)
                except Exception:
                    pass
            try:
                # get_cached_signals() can block on a yfinance download; keep it
                # off the event loop so other connections stay responsive.
                data = await asyncio.to_thread(signal_engine.get_cached_signals)
                wanted = set(watchlist)
                filtered = [s for s in data.get("signals", []) if s.get("asset") in wanted]
                # Watchlisted tickers outside the preloaded set are computed on
                # demand, as in /api/signals/latest.
                have = {s.get("asset") for s in filtered}
                for ticker in wanted - have:
                    extra = await asyncio.to_thread(signal_engine.compute_single_asset, ticker)
                    if extra:
                        filtered.append(extra)
                ws_payload = dict(data)
                ws_payload["signals"] = filtered
                ws_payload["n_assets"] = len(filtered)
                ws_payload["total_assets"] = data.get("n_assets", len(data.get("signals", [])))
                ws_payload["watchlist"] = sorted(wanted)
                ws_payload["sequence"] = seq
                seq += 1
                await websocket.send_json(ws_payload)
            except Exception:
                break
            try:
                message = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=max(0.0, min(_WS_PUSH_INTERVAL, deadline - time.monotonic())),
                )
                if len(message.encode("utf-8")) > _WS_MAX_MESSAGE_SIZE:
                    await websocket.close(code=1009, reason="message too large")
                    break
            except asyncio.TimeoutError:
                pass  # no client message within the push interval: send the next update
            except WebSocketDisconnect:
                break
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("signal stream error")
    finally:
        await _ws_release(user_id, in_redis)



# --------------------------------------------------------------------------
# Watchlist endpoints
# --------------------------------------------------------------------------
@app.get("/api/watchlist")
def get_watchlist(user: models.User = Depends(get_current_user)):
    """Return the current user's watchlist. Falls back to DEFAULT_WATCHLIST."""
    return {"watchlist": _user_watchlist(user), "default": not bool(user.watchlist)}


@app.put("/api/watchlist")
def set_watchlist(
    body: dict,
    user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Replace the full watchlist. Body: {"watchlist": ["AAPL","MSFT", ...]}

    Accepts any ticker that Yahoo Finance can resolve — not limited to the 20
    preloaded stocks. Unknown tickers are validated via a fast yfinance probe,
    run concurrently across a small thread pool so a full 50-ticker save
    doesn't serialise into tens of seconds of network latency.
    """
    tickers = body.get("watchlist", [])
    if not isinstance(tickers, list):
        raise HTTPException(400, "watchlist must be a list")
    if len(tickers) > MAX_WATCHLIST_SIZE:
        raise HTTPException(400, f"Watchlist limited to {MAX_WATCHLIST_SIZE} assets")

    preloaded_set = set(signal_engine.PRELOADED_ASSETS)
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in tickers:
        t = str(raw).upper().strip()
        if t and t not in seen:
            normalized.append(t)
            seen.add(t)

    to_probe = [t for t in normalized if t not in preloaded_set]
    probed_valid = _probe_tickers_parallel(to_probe)

    # Preserve the caller's requested ordering rather than "preloaded first".
    cleaned = [t for t in normalized if t in preloaded_set or t in probed_valid]

    if not cleaned:
        raise HTTPException(400, "No recognized tickers provided")
    
    db_user = db.get(models.User, user.id)
    db_user.watchlist = cleaned
    db.commit()
    return {"watchlist": cleaned, "count": len(cleaned)}


@app.post("/api/watchlist/{ticker}")
def add_to_watchlist(
    ticker: str,
    user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Add a single ticker to the user's watchlist.
    
    Accepts any ticker that Yahoo Finance can resolve — not limited to preloaded assets.
    """
    import yfinance as yf
    ticker = ticker.upper().strip()
    current = _user_watchlist(user)
    if ticker in current:
        return {"watchlist": current, "message": f"{ticker} already in watchlist"}
    if len(current) >= MAX_WATCHLIST_SIZE:
        raise HTTPException(400, f"Watchlist limited to {MAX_WATCHLIST_SIZE} assets")
    
    # Validate: preloaded assets are always valid; others are probed via yfinance
    if ticker not in signal_engine.PRELOADED_ASSETS:
        try:
            probe = yf.Ticker(ticker)
            if getattr(probe.fast_info, 'last_price', None) is None:
                raise HTTPException(404, f"{ticker} is not a recognized tradable instrument")
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(404, f"{ticker} is not a recognized tradable instrument")
    
    current.append(ticker)
    db_user = db.get(models.User, user.id)
    db_user.watchlist = current
    db.commit()
    return {"watchlist": current, "added": ticker}


@app.delete("/api/watchlist/{ticker}")
def remove_from_watchlist(
    ticker: str,
    user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Remove a single ticker from the user's watchlist."""
    ticker = ticker.upper()
    current = _user_watchlist(user)
    if ticker not in current:
        raise HTTPException(404, f"{ticker} not in watchlist")
    current = [t for t in current if t != ticker]
    if not current:
        raise HTTPException(400, "Cannot remove the last ticker — watchlist must have at least 1 asset")
    db_user = db.get(models.User, user.id)
    db_user.watchlist = current
    db.commit()
    return {"watchlist": current, "removed": ticker}

# --------------------------------------------------------------------------
# Trading endpoints
# --------------------------------------------------------------------------
@app.post("/api/trading/orders", status_code=201)
def place_order(req: schemas.OrderRequest, user: models.User = Depends(get_current_user),
                 db: Session = Depends(get_db),
                 idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
    return order_entry.submit(db, user.id, req, idempotency_key, redis_client=_redis_client)


@app.post("/api/trading/orders/preview")
def preview_order(req: schemas.OrderRequest, user: models.User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    """What this order would cost or bring in, which balances would pay and
    at what exchange rate, or the refusal it would get. Places nothing."""
    return order_entry.preview(db, user.id, req, redis_client=_redis_client)


@app.get("/api/trading/orders")
def list_orders(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    # Read-only: resting orders are filled by the background order sweeper.
    trades = db.execute(
        select(models.Trade).where(models.Trade.user_id == user.id).order_by(models.Trade.submitted_at.desc())
    ).scalars().all()
    return [order_entry.view(t) for t in trades]


@app.delete("/api/trading/orders/{order_id}")
def cancel_order(order_id: str, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    trade = db.get(models.Trade, order_id)
    if not trade or trade.user_id != user.id:
        raise HTTPException(404, "Order not found")
    if trade.status == "PENDING":
        raise HTTPException(409, "order is still being placed; retry the cancel")
    if trade.status != "ACCEPTED":
        raise HTTPException(400, f"Cannot cancel order in status {trade.status}")
    # Compare-and-set: loses cleanly to a fill that landed first.
    if not paper_broker.close_order(db, trade, "CANCELLED", paper_broker.CANCELLABLE):
        db.refresh(trade)
        if trade.status == "ACCEPTED":
            raise HTTPException(409, "the close this order is for has passed; it can no longer be cancelled")
        raise HTTPException(409, f"order is no longer open (status {trade.status})")
    security_service.write_audit_log(db, user.id, "ORDER_CANCELLED", "trade", trade.id, {})
    integration_service.emit_webhooks(db, user.id, "order.cancelled", order_entry.view(trade))
    return order_entry.view(trade)


# --------------------------------------------------------------------------
# Enterprise SDK (scoped X-QS-API-KEY authentication)
# --------------------------------------------------------------------------
@app.get("/api/sdk/portfolio")
def sdk_portfolio(key: models.ApiKey = Depends(require_api_scope("read")), db: Session = Depends(get_db)):
    rates = fx_sheets.home_rates(db, key.user_id)
    positions = portfolio_service.get_positions_with_pnl(db, key.user_id, rates)
    return {"positions": positions,
            "account": paper_broker.account_snapshot(db, key.user_id, positions, rates),
            "risk_metrics": portfolio_service.risk_metrics(db, key.user_id, rates)}


@app.post("/api/sdk/orders", status_code=201)
def sdk_order(req: schemas.OrderRequest, key: models.ApiKey = Depends(require_api_scope("trade")),
              db: Session = Depends(get_db),
              idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
    user = db.get(models.User, key.user_id)
    if not user or not user.is_active:
        raise HTTPException(401, "API-key user is inactive")
    return place_order(req, user, db, idempotency_key)


@app.get("/api/integrations/api-keys")
def list_api_keys(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    keys = db.execute(select(models.ApiKey).where(models.ApiKey.user_id == user.id)
                      .order_by(models.ApiKey.created_at.desc())).scalars().all()
    return [{"id": k.id, "name": k.name, "prefix": k.key_prefix, "scopes": k.scopes,
             "is_revoked": k.is_revoked, "created_at": k.created_at.isoformat(),
             "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None} for k in keys]


@app.post("/api/integrations/api-keys", status_code=201)
def create_api_key(req: schemas.ApiKeyRequest, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    raw, prefix, digest, hmac_secret = integration_service.generate_api_key()
    hmac_enc = integration_service.encrypt_hmac_secret(hmac_secret)
    key = models.ApiKey(user_id=user.id, name=req.name.strip(), key_prefix=prefix,
                        key_hash=digest, hmac_secret_encrypted=hmac_enc, scopes=req.scopes)
    db.add(key); db.commit(); db.refresh(key)
    security_service.write_audit_log(db, user.id, "API_KEY_CREATED", "api_key", key.id, {"scopes": req.scopes})
    return {"id": key.id, "name": key.name, "prefix": key.key_prefix, "scopes": key.scopes,
            "api_key": raw, "hmac_secret": hmac_secret}


@app.delete("/api/integrations/api-keys/{key_id}")
def revoke_api_key(key_id: str, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    key = db.get(models.ApiKey, key_id)
    if not key or key.user_id != user.id:
        raise HTTPException(404, "API key not found")
    key.is_revoked = True; db.commit()
    security_service.write_audit_log(db, user.id, "API_KEY_REVOKED", "api_key", key.id, {})
    return {"id": key.id, "is_revoked": True}


@app.get("/api/integrations/webhooks")
def list_webhooks(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    hooks = db.execute(select(models.Webhook).where(models.Webhook.user_id == user.id)
                       .order_by(models.Webhook.created_at.desc())).scalars().all()
    return [{"id": h.id, "url": h.url, "event_types": h.event_types, "is_active": h.is_active,
             "last_delivery_at": h.last_delivery_at.isoformat() if h.last_delivery_at else None} for h in hooks]


@app.post("/api/integrations/webhooks", status_code=201)
def create_webhook(req: schemas.WebhookRequest, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not integration_service._is_public_https(req.url):
        raise HTTPException(422, "webhook host must resolve to a public HTTPS address")
    secret = secrets.token_urlsafe(32)
    hook = models.Webhook(user_id=user.id, url=req.url, secret_hash=integration_service.encrypt_secret(secret),
                          event_types=req.event_types)
    db.add(hook); db.commit(); db.refresh(hook)
    security_service.write_audit_log(db, user.id, "WEBHOOK_CREATED", "webhook", hook.id, {"events": req.event_types})
    return {"id": hook.id, "url": hook.url, "event_types": hook.event_types, "signing_secret": secret}


@app.delete("/api/integrations/webhooks/{hook_id}")
def delete_webhook(hook_id: str, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    hook = db.get(models.Webhook, hook_id)
    if not hook or hook.user_id != user.id:
        raise HTTPException(404, "Webhook not found")
    hook.is_active = False; db.commit()
    security_service.write_audit_log(db, user.id, "WEBHOOK_DISABLED", "webhook", hook.id, {})
    return {"id": hook.id, "is_active": False}


# --------------------------------------------------------------------------
# Portfolio endpoints
# --------------------------------------------------------------------------
@app.get("/api/portfolio/positions")
def positions(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    return portfolio_service.get_positions_with_pnl(db, user.id)


@app.get("/api/portfolio/account")
def portfolio_account(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Server-side paper account: cash, reserved cash, buying power, equity, exposure."""
    rates = fx_sheets.home_rates(db, user.id)
    return paper_broker.account_snapshot(db, user.id, portfolio_service.get_positions_with_pnl(db, user.id, rates),
                                         rates)


def _held_currency(code: str) -> str:
    try:
        return fx_rates.currency(code)
    except fx_rates.UnsupportedCurrency as exc:
        raise HTTPException(422, str(exc)) from exc


@app.patch("/api/portfolio/account")
def change_portfolio_account(req: schemas.PaperAccountSettings, user: models.User = Depends(get_current_user),
                             db: Session = Depends(get_db)):
    """Change the paper account's home currency, what happens after a sale, or
    the conversion spread. Nothing is reset and no money moves."""
    changes = req.model_dump(exclude_unset=True)
    _held_currency(req.home_currency)
    try:
        terms = paper_broker.change_terms(db, user.id, changes)
    except fx_rates.RateUnavailable as exc:
        db.rollback()
        raise HTTPException(503, f"{exc}; the home currency was not changed") from exc
    settings = {"home_currency": terms.home, "after_sale": terms.after_sale, "fx_spread": float(terms.spread)}
    if changes:
        security_service.write_audit_log(db, user.id, "PAPER_SETTINGS_CHANGED", "paper_account", user.id, settings)
    return settings


@app.post("/api/portfolio/conversions", status_code=201)
def convert_paper_cash(req: schemas.ConversionRequest, user: models.User = Depends(get_current_user),
                       db: Session = Depends(get_db),
                       idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
    """Convert paper cash that no open order holds from one currency into
    another, at the current rate and the account's spread."""
    order_security.validate_idempotency_key(idempotency_key, "a conversion")
    try:
        made, new = paper_broker.convert(db, user.id, idempotency_key or models.gen_uuid(),
                                         _held_currency(req.from_currency), _held_currency(req.to_currency),
                                         paper_broker.to_micros(req.amount))
    except paper_broker.ConversionRefused as exc:
        raise HTTPException(409 if exc.conflict else 400, str(exc)) from exc
    except fx_rates.RateUnavailable as exc:
        raise HTTPException(503, f"{exc}; nothing was converted") from exc
    if new:
        security_service.write_audit_log(db, user.id, "PAPER_CONVERSION", "paper_account", user.id, made)
    return made


@app.get("/api/portfolio/statement")
def paper_statement_page(currency: schemas.CurrencyCode | None = None,
                         before: int | None = Query(None, ge=1, le=2**63 - 1),
                         limit: int = Query(50, ge=1, le=200), user: models.User = Depends(get_current_user),
                         db: Session = Depends(get_db)):
    """Every movement of the account's paper cash, newest first. Pass
    ``next_before`` as ``before`` for the page after."""
    return paper_statement.page(db, user.id, currency and _held_currency(currency), before, limit)


@app.get("/api/portfolio/profit")
def paper_profit_parts(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """The account's profit split into price, currency and conversion cost,
    in all, per holding (closed ones too) and on its cash."""
    return paper_profit.split(db, user.id, fx_sheets.home_rates(db, user.id))


@app.get("/api/portfolio/risk-metrics")
def risk_metrics(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    return portfolio_service.risk_metrics(db, user.id)


# --------------------------------------------------------------------------
# Visual strategy builder and historical backtesting
# --------------------------------------------------------------------------
@app.get("/api/strategies/templates")
def strategy_templates():
    return [{
        "id": "ma-crossover", "name": "Moving-average crossover",
        "description": "Buy when the fast average crosses above the slow average; sell on the reverse cross.",
        "fast_window": 20, "slow_window": 50,
    }]


@app.get("/api/strategies")
def list_strategies(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    strategies = db.execute(select(models.Strategy).where(models.Strategy.user_id == user.id)
                            .order_by(models.Strategy.created_at.desc())).scalars().all()
    return [{"id": s.id, "name": s.name, "assets": s.assets, "config": s.config,
             "is_active": s.is_active, "created_at": s.created_at.isoformat()} for s in strategies]


@app.post("/api/strategies", status_code=201)
def create_strategy(req: schemas.StrategyRequest, user: models.User = Depends(get_current_user),
                    db: Session = Depends(get_db)):
    config = {"template": "ma-crossover", "fast_window": req.fast_window, "slow_window": req.slow_window}
    strategy = models.Strategy(user_id=user.id, name=req.name.strip(), assets=[req.asset], config=config)
    db.add(strategy)
    db.commit(); db.refresh(strategy)
    security_service.write_audit_log(db, user.id, "STRATEGY_CREATED", "strategy", strategy.id,
                                     {"asset": req.asset, **config})
    return {"id": strategy.id, "name": strategy.name, "assets": strategy.assets, "config": strategy.config}


@dataclass(frozen=True)
class JobRouting:
    """Where a queued research job goes, from the request's headers: the
    caller's research pipeline (``X-Research-Pipeline``), whose budget the job
    spends, and the caller's ``Idempotency-Key``, under which a retried
    request gets the job the first one queued (research_jobs.enqueue). A
    retry is the same request when what the client sent is the same
    (``request_hash``), whatever server state the endpoint read since."""
    pipeline_id: str | None = None
    idempotency_key: str | None = None
    request_hash: str | None = None


async def job_routing(request: Request,
                      idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
                      pipeline_id: Optional[str] = Header(default=None, alias="X-Research-Pipeline")) -> JobRouting:
    idempotency_key = idempotency_key or None
    request_hash = None
    if idempotency_key is not None:
        # FastAPI has already read the body to validate it: this is a cached copy.
        request_hash = research_jobs.request_fingerprint(request.method, request.url.path, request.url.query,
                                                         await request.body())
    return JobRouting(pipeline_id=pipeline_id or None, idempotency_key=idempotency_key,
                      request_hash=request_hash)


@app.post("/api/backtests", status_code=202)
def run_backtest(req: schemas.BacktestRequest, user: models.User = Depends(get_current_user),
                 db: Session = Depends(get_db),
                 routing: JobRouting = Depends(job_routing)):
    """Queue the dashboard moving-average backtest; the finished job's result
    carries the stored backtest ``id``."""
    if req.slow_window <= req.fast_window:
        raise HTTPException(400, "slow_window must be larger than fast_window")
    return _queue_research(db, user, "ma_backtest", req, routing)


@app.get("/api/backtests")
def list_backtests(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.execute(select(models.Backtest).where(models.Backtest.user_id == user.id)
                      .order_by(models.Backtest.created_at.desc()).limit(20)).scalars().all()
    return [{"id": row.id, "created_at": row.created_at.isoformat(), **(row.result_json or {})} for row in rows]


@app.get("/api/portfolio/export")
def export_portfolio(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """CSV export for positions, metrics and audit evidence.

    Values are quoted with double-quotes to prevent CSV injection from asset
    names or float representations containing commas. Prices are counted in
    ``price_unit``; values and profits are in ``value_currency``.
    """
    def _csv_row(*values) -> str:
        return ",".join(f'"{str(v)}"' for v in values)

    rates = fx_sheets.home_rates(db, user.id)
    positions_data = portfolio_service.get_positions_with_pnl(db, user.id, rates)
    metrics = portfolio_service.risk_metrics(db, user.id, rates)
    rows = [_csv_row("section", "asset", "quantity", "avg_entry_price",
                     "current_price", "market_value", "unrealized_pnl", "price_unit", "value_currency")]
    for p in positions_data:
        rows.append(_csv_row(
            "position", p["asset"], p["quantity"], p["avg_entry_price"],
            p["current_price"], p["market_value"], p["unrealized_pnl"],
            p["price_unit"] or p["currency"], rates.home,
        ))
    for name, value in metrics.items():
        if name not in ("equity_curve", "home_currency"):
            rows.append(_csv_row("metric", name, value))
    profit = paper_profit.split(db, user.id, rates)
    for part in ("price", "currency_move", "conversion_cost", "opening_difference", "total"):
        rows.append(_csv_row("profit", part, profit[part]))
    return Response(
        "\n".join(rows) + "\n", media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=quantumsentinel-portfolio.csv"},
    )


# --------------------------------------------------------------------------
# Research Engine (Phase 1) — Advanced backtesting, walk-forward, stat tests
# --------------------------------------------------------------------------

def _queue_job(db: Session, user: models.User, kind: str, params: dict,
               same_as: tuple[str, ...] = (), routing: JobRouting = JobRouting()) -> JSONResponse:
    """Queue a research job and answer 202 with the job to poll.

    Research runs in a worker process (backend/worker.py), never in the API
    process: a heavy computation here would hold a request thread and a
    database connection for its whole duration and stall trading requests.
    """
    if not isinstance(routing, JobRouting):
        # An endpoint called as a plain function (not through FastAPI) hands
        # over its unresolved Depends(job_routing) default: no headers.
        routing = JobRouting()
    try:
        job = research_jobs.enqueue(db, user.id, kind, params, same_as=same_as,
                                    pipeline_id=routing.pipeline_id, idempotency_key=routing.idempotency_key,
                                    request_hash=routing.request_hash)
    except research_jobs.QueueFull as exc:
        raise HTTPException(429, str(exc)) from exc
    except research_jobs.JobRefused as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    return JSONResponse(research_jobs.view(db, job), status_code=202,
                        headers={"Location": f"/api/research/jobs/{job.id}"})


def _require_held_datasets(db: Session, user: models.User, req) -> None:
    # A request may name only datasets this user holds (fetched by them).
    for dataset_id in getattr(req, "dataset_ids", None) or ():
        if dataset_registry.get_for_user(db, user.id, dataset_id) is None:
            raise HTTPException(404, f"Dataset not found: {dataset_id}")


def _queue_research(db: Session, user: models.User, kind: str, req,
                    routing: JobRouting = JobRouting()) -> JSONResponse:
    _require_held_datasets(db, user, req)
    return _queue_job(db, user, kind, req.model_dump(), routing=routing)


@app.post("/api/research/backtest", status_code=202)
def advanced_backtest(req: schemas.AdvancedBacktestRequest,
                      user: models.User = Depends(get_current_user),
                      db: Session = Depends(get_db),
                      routing: JobRouting = Depends(job_routing)):
    """Queue an advanced backtest (realistic execution costs, multiple
    strategies, comprehensive risk metrics)."""
    return _queue_research(db, user, "advanced_backtest", req, routing)


@app.post("/api/research/walk-forward", status_code=202)
def walk_forward_validation(req: schemas.WalkForwardRequest,
                            user: models.User = Depends(get_current_user),
                            db: Session = Depends(get_db),
                            routing: JobRouting = Depends(job_routing)):
    """Queue walk-forward validation (rolling/expanding windows,
    out-of-sample aggregation)."""
    return _queue_research(db, user, "walk_forward", req, routing)


@app.post("/api/research/stat-test", status_code=202)
def statistical_tests(req: schemas.StatTestRequest,
                      user: models.User = Depends(get_current_user),
                      db: Session = Depends(get_db),
                      routing: JobRouting = Depends(job_routing)):
    """Queue statistical tests on strategy returns: t-test, bootstrap,
    permutation, Deflated Sharpe Ratio, and multiple-testing corrections."""
    returns = None
    trial_family = req.trial_family
    if req.returns:
        returns = list(req.returns)
    elif req.backtest_id:
        row = db.get(models.Backtest, req.backtest_id)
        if not row or row.user_id != user.id:
            raise HTTPException(404, "Backtest not found")
        rj = row.result_json or {}
        trial_family = trial_family or rj.get("trial_family")
        if rj.get("daily_returns_net"):
            # Full-resolution daily returns; the stored equity curve is
            # downsampled for charting and has the wrong periodicity.
            returns = list(rj["daily_returns_net"])
        else:
            curve = rj.get("equity_curve_net") or rj.get("equity_curve", [])
            if len(curve) > 2:
                returns = [(curve[i] - curve[i - 1]) / curve[i - 1] if curve[i - 1] else 0
                           for i in range(1, len(curve))]
    if returns is None or len(returns) < 5:
        raise HTTPException(422, "Need at least 5 return observations")
    if len(returns) > schemas.STAT_TEST_MAX_RETURNS:
        raise HTTPException(422, f"At most {schemas.STAT_TEST_MAX_RETURNS:,} return observations "
                                 f"can be tested; got {len(returns):,}")
    if not all(isinstance(r, (int, float)) and math.isfinite(r) for r in returns):
        raise HTTPException(422, "Every return observation must be a finite number")

    # The Deflated Sharpe discount uses at least every configuration the
    # server evaluated for this research family, every holdout attempt spent
    # in it and every candidate a sweep refused in it (counted now, when the
    # test is queued), whatever is declared.
    server_counted = (research_sweeps.family_trials(db, user.id, trial_family)["trials"]
                      if trial_family else 0)
    n_trials = max(req.n_strategies_tested, server_counted)
    return _queue_job(db, user, "stat_test", {
        "returns": [float(r) for r in returns], "n_trials": n_trials,
        "declared": req.n_strategies_tested, "server_counted": server_counted,
        "trial_family": trial_family, "n_bootstrap": req.n_bootstrap,
        "n_permutations": req.n_permutations,
    }, routing=routing)


# --------------------------------------------------------------------------
# Research Engine Phases 2-4 — queued research jobs
# --------------------------------------------------------------------------

@app.post("/api/research/alpha", status_code=202)
def alpha_research_endpoint(req: schemas.AlphaResearchRequest,
                             user: models.User = Depends(get_current_user),
                             db: Session = Depends(get_db),
                             routing: JobRouting = Depends(job_routing)):
    """Queue alpha research: IC, Rank IC, IC decay, hit rate, quintile
    analysis, factor turnover."""
    return _queue_research(db, user, "alpha", req, routing)


@app.post("/api/research/factor-model", status_code=202)
def factor_model_endpoint(req: schemas.FactorModelRequest,
                           user: models.User = Depends(get_current_user),
                           db: Session = Depends(get_db),
                           routing: JobRouting = Depends(job_routing)):
    """Queue a Fama-MacBeth factor model with Newey-West inference."""
    return _queue_research(db, user, "factor_model", req, routing)


@app.post("/api/research/correlation", status_code=202)
def correlation_endpoint(req: schemas.CorrelationRequest,
                          user: models.User = Depends(get_current_user),
                          db: Session = Depends(get_db),
                          routing: JobRouting = Depends(job_routing)):
    """Queue multi-method correlation analysis (Pearson, Spearman, EWMA,
    Ledoit-Wolf, OAS, PCA)."""
    return _queue_research(db, user, "correlation", req, routing)


@app.post("/api/research/optimize", status_code=202)
def portfolio_optimize_endpoint(req: schemas.PortfolioOptRequest,
                                  user: models.User = Depends(get_current_user),
                                  db: Session = Depends(get_db),
                                  routing: JobRouting = Depends(job_routing)):
    """Queue multi-method portfolio optimisation with efficient frontier."""
    return _queue_research(db, user, "optimize", req, routing)


@app.post("/api/research/event-backtest", status_code=202)
def event_backtest_endpoint(req: schemas.EventBacktestRequest,
                             user: models.User = Depends(get_current_user),
                             db: Session = Depends(get_db),
                             routing: JobRouting = Depends(job_routing)):
    """Queue an event-driven backtest (1-bar execution delay, commissions,
    spread, slippage, borrow costs)."""
    return _queue_research(db, user, "event_backtest", req, routing)


@app.post("/api/research/regime", status_code=202)
def regime_detection_endpoint(req: schemas.RegimeDetectionRequest,
                               user: models.User = Depends(get_current_user),
                               db: Session = Depends(get_db),
                               routing: JobRouting = Depends(job_routing)):
    """Queue market-regime detection (Gaussian HMM, volatility percentile,
    SMA trend)."""
    return _queue_research(db, user, "regime", req, routing)


@app.post("/api/research/neutral-strategy", status_code=202)
def neutral_strategy_endpoint(req: schemas.NeutralStrategyRequest,
                               user: models.User = Depends(get_current_user),
                               db: Session = Depends(get_db),
                               routing: JobRouting = Depends(job_routing)):
    """Queue a dollar-neutral cross-sectional long/short strategy."""
    return _queue_research(db, user, "neutral_strategy", req, routing)


@app.post("/api/research/pairs-trading", status_code=202)
def pairs_trading_endpoint(req: schemas.PairsTradingRequest,
                            user: models.User = Depends(get_current_user),
                            db: Session = Depends(get_db),
                            routing: JobRouting = Depends(job_routing)):
    """Queue pairs trading (Engle-Granger cointegration, Kalman hedge
    ratio, Z-score signals)."""
    if req.asset_y == req.asset_x:
        raise HTTPException(422, "asset_y and asset_x must be different")
    return _queue_research(db, user, "pairs_trading", req, routing)


@app.post("/api/research/latency-benchmark", status_code=202)
def latency_benchmark_endpoint(req: schemas.LatencyBenchmarkRequest,
                                user: models.User = Depends(get_current_user),
                                db: Session = Depends(get_db),
                                routing: JobRouting = Depends(job_routing)):
    """Queue an end-to-end research pipeline latency benchmark."""
    return _queue_research(db, user, "latency_benchmark", req, routing)


@app.post("/api/research/report", status_code=202)
def research_report_endpoint(req: schemas.ReportRequest,
                              user: models.User = Depends(get_current_user),
                              db: Session = Depends(get_db),
                              routing: JobRouting = Depends(job_routing)):
    """Queue the full 7-section quant research report."""
    return _queue_research(db, user, "report", req, routing)


@app.post("/api/research/datasets", status_code=202)
def snapshot_dataset(req: schemas.DatasetSnapshotRequest,
                     user: models.User = Depends(get_current_user),
                     db: Session = Depends(get_db),
                     routing: JobRouting = Depends(job_routing)):
    """Queue a snapshot: fetch daily bars for the symbols and freeze them as
    content-addressed datasets (one per family). The job's result lists the
    dataset ids; an identical request already queued or running is
    returned instead of fetching twice."""
    return _queue_job(db, user, "dataset_snapshot", req.model_dump(mode="json"),
                      same_as=("symbols", "start", "end"), routing=routing)


@app.get("/api/research/datasets")
def list_datasets(limit: int = Query(50, ge=1, le=200),
                  user: models.User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    """The datasets the caller has snapshotted, newest first."""
    return [dataset_registry.view(v) for v in dataset_registry.list_for_user(db, user.id, limit)]


@app.get("/api/research/datasets/{dataset_id}")
def get_dataset(dataset_id: str, user: models.User = Depends(get_current_user),
                db: Session = Depends(get_db)):
    """One of the caller's datasets: identity, licence, coverage and blob hashes."""
    version = dataset_registry.get_for_user(db, user.id, dataset_id)
    if version is None:
        raise HTTPException(404, "Dataset not found")
    return dataset_registry.view(version)


def _strategy_error(exc: strategy_registry.StrategyRegistryError) -> HTTPException:
    if isinstance(exc, strategy_registry.UnknownStrategyVersion):
        return HTTPException(404, "Strategy version not found")
    return HTTPException(409 if isinstance(exc, strategy_registry.TagConflict) else 422, str(exc))


@app.post("/api/research/strategies", status_code=201)
def register_strategy(req: schemas.StrategyRegisterRequest,
                      user: models.User = Depends(get_current_user),
                      db: Session = Depends(get_db)):
    """Register a strategy spec (DSL v1) as an immutable version named by its
    content hash, and optionally tag it. Registering a spec the caller, or
    anyone, registered before returns the same version."""
    try:
        version = strategy_registry.register(db, req.spec, user_id=user.id)
        if req.tag is not None:
            strategy_registry.tag(db, user.id, version.version_id, req.tag)
    except PydanticValidationError as exc:
        db.rollback()
        # The same 422 shape as any other invalid request body.
        raise RequestValidationError([{**error, "loc": ("body", "spec", *error["loc"])}
                                      for error in exc.errors(include_url=False, include_context=False)])
    except strategy_registry.StrategyRegistryError as exc:
        db.rollback()
        raise _strategy_error(exc)
    version_id = version.version_id
    security_service.write_audit_log(db, user.id, "STRATEGY_REGISTERED", "strategy_version", version_id,
                                     {"tag": req.tag})
    return strategy_registry.view(strategy_registry.held(db, user.id, version_id))


@app.get("/api/research/strategies")
def list_strategies(limit: int = Query(50, ge=1, le=200),
                    user: models.User = Depends(get_current_user),
                    db: Session = Depends(get_db)):
    """The caller's strategy versions, last registered first, with their tags."""
    return [strategy_registry.view(h) for h in strategy_registry.list_for_user(db, user.id, limit)]


@app.get("/api/research/strategies/{ref}")
def get_strategy(ref: str, user: models.User = Depends(get_current_user),
                 db: Session = Depends(get_db)):
    """One of the caller's strategy versions, by its id or one of their tags."""
    version = strategy_registry.resolve(db, user.id, ref)
    if version is None:
        raise HTTPException(404, "Strategy version not found")
    return strategy_registry.view(strategy_registry.held(db, user.id, version.version_id))


@app.post("/api/research/strategies/{version_id}/tags")
def tag_strategy(version_id: str, req: schemas.StrategyTagRequest,
                 user: models.User = Depends(get_current_user),
                 db: Session = Depends(get_db)):
    """Give one of the caller's versions a tag. A tag always names the version
    it was first given to: giving it again to that version changes nothing,
    and giving it to another is refused (409)."""
    try:
        strategy_registry.tag(db, user.id, version_id, req.label)
    except strategy_registry.StrategyRegistryError as exc:
        db.rollback()
        raise _strategy_error(exc)
    security_service.write_audit_log(db, user.id, "STRATEGY_TAGGED", "strategy_version", version_id,
                                     {"label": req.label})
    return strategy_registry.view(strategy_registry.held(db, user.id, version_id))


def _proposal_error(exc: proposal_acceptance.ProposalError) -> HTTPException:
    if isinstance(exc, proposal_acceptance.ProposalNotFound):
        return HTTPException(404, "Proposal not found")
    return HTTPException(409 if isinstance(exc, proposal_acceptance.NotProposed) else 422, str(exc))


@app.get("/api/research/proposals")
def list_proposals(status: str | None = Query("proposed", pattern="^[a-z_]{1,16}$"),
                   all_statuses: bool = Query(False, alias="all"),
                   before: dt.datetime | None = Query(None),
                   limit: int = Query(50, ge=1, le=200),
                   user: models.User = Depends(get_current_user),
                   db: Session = Depends(get_db)):
    """Strategy signals models proposed for extracted hypotheses, newest
    first, each with its hypothesis and the document it came from; only those
    with ``status`` (``proposed``, the ones that can be accepted, unless
    ``all``), and only those created before ``before`` (the ``created_at``
    of the last one of the page before). Their text is model output: data to
    show, never markup."""
    return proposal_acceptance.list_proposals(db, status=None if all_statuses else status,
                                              limit=limit, before=before)


@app.get("/api/research/proposals/{proposal_id}")
def get_proposal(proposal_id: str, user: models.User = Depends(get_current_user),
                 db: Session = Depends(get_db)):
    """One proposal, with its hypothesis and document."""
    try:
        return proposal_acceptance.get(db, proposal_id)
    except proposal_acceptance.ProposalError as exc:
        raise _proposal_error(exc) from None


@app.post("/api/research/proposals/{proposal_id}/accept")
def accept_proposal(proposal_id: str, req: schemas.ProposalAcceptRequest,
                    user: models.User = Depends(get_session_user),
                    db: Session = Depends(get_db)):
    """Accept a model's proposal with the caller's choice of everything but
    its signal, from a browser session only (cookie and CSRF; never a bearer
    token or an API key). The whole spec is parsed by the DSL: if it accepts
    it, the version is registered and held by the caller (201, or 200 for the
    same choices again); if it refuses it, the refusal is recorded and counted
    as a trial of the family (422 with ``status: refused``). Each new click
    is a signed audit entry."""
    try:
        result = proposal_acceptance.accept(db, user.id, proposal_id, req.model_dump(mode="python"))
    except proposal_acceptance.ProposalError as exc:
        db.rollback()
        raise _proposal_error(exc) from None
    except strategy_registry.StrategyRegistryError as exc:
        db.rollback()
        raise _strategy_error(exc) from None
    row = result.row
    acceptance = proposal_acceptance.acceptance_view(row)
    if result.created:
        security_service.write_audit_log(
            db, user.id, "PROPOSAL_ACCEPTED" if row.status == "accepted" else "PROPOSAL_REFUSED",
            "proposal", proposal_id, {"acceptance_id": acceptance["id"], "family_hash": row.family_hash,
                                      "candidate_sha256": row.candidate_sha256,
                                      "strategy_version_id": row.strategy_version_id})
    else:
        db.rollback()
    if acceptance["status"] == "refused":
        return JSONResponse({"detail": {**acceptance, "counted": True}}, status_code=422)
    strategy = strategy_registry.view(strategy_registry.held(db, user.id, acceptance["strategy_version_id"]))
    return JSONResponse({"acceptance": acceptance, "strategy": strategy},
                        status_code=201 if result.created else 200)


@app.post("/api/research/strategy-backtest", status_code=202)
def strategy_backtest(req: schemas.StrategyBacktestRequest,
                      user: models.User = Depends(get_current_user),
                      db: Session = Depends(get_db),
                      routing: JobRouting = Depends(job_routing)):
    """Queue a backtest of one of the caller's strategy versions, named by its
    id or one of their tags: the event engine runs its spec on its universe's
    prices over the trailing period. A tag is resolved now, so the job runs
    the version the tag names when it is queued. The run counts as a trial in
    the template's family on those symbols (the family moving-average
    backtests of the same symbols count in), and the result reports its
    Sharpe ratio, number of returns and return-series id, which are recorded
    with the trial."""
    version = strategy_registry.resolve(db, user.id, req.strategy)
    if version is None:
        raise HTTPException(404, "Strategy version not found")
    _require_held_datasets(db, user, req)
    job = schemas.StrategyBacktestJob(strategy_version_id=version.version_id, period=req.period,
                                      initial_capital=req.initial_capital, dataset_ids=req.dataset_ids)
    return _queue_job(db, user, "strategy_backtest", job.model_dump(), routing=routing)


@app.post("/api/research/validation-matrix", status_code=202)
def validation_matrix(req: schemas.ValidationMatrixRequest,
                      user: models.User = Depends(get_current_user),
                      db: Session = Depends(get_db),
                      routing: JobRouting = Depends(job_routing)):
    """Queue the trial matrix of one of the caller's strategy evaluations,
    named by the job that recorded it: every strategy version evaluated in
    its family re-runs on the datasets it read, over the period and with the
    capital it used (which must be the ones it ran with), and the result
    holds their daily returns, one column per distinct series, and how many
    of the family's trials they cover. The candidate's own re-run must
    reproduce its evaluation (409 otherwise). Building it records no trial."""
    evaluation = trial_matrix.evaluation_for_user(db, user.id, req.evaluation)
    if evaluation is None:
        raise HTTPException(404, "Evaluation not found")
    if not trial_matrix.ran_with(evaluation, req.period, req.initial_capital):
        raise HTTPException(422, "The period and initial capital are not the ones the evaluation ran with")
    job = schemas.ValidationMatrixJob(evaluation=evaluation.job_id, period=req.period,
                                      initial_capital=req.initial_capital,
                                      dataset_ids=sorted(evaluation.dataset_ids))
    _require_held_datasets(db, user, job)
    return _queue_job(db, user, "validation_matrix", job.model_dump(), routing=routing)


@app.post("/api/research/strategy-validation", status_code=202)
def validate_strategy(req: schemas.StrategyValidationRequest,
                      user: models.User = Depends(get_current_user),
                      db: Session = Depends(get_db),
                      routing: JobRouting = Depends(job_routing)):
    """Queue the validation of one of the caller's strategy evaluations,
    named as for its trial matrix: the job builds the matrix (as
    /api/research/validation-matrix does), and the worker judges the
    candidate against the validation policy and records the verdict, with
    every gate's figures (services/strategy_validation.py). The verdict is
    pre-holdout. Validating records no trial."""
    evaluation = trial_matrix.evaluation_for_user(db, user.id, req.evaluation)
    if evaluation is None:
        raise HTTPException(404, "Evaluation not found")
    if not trial_matrix.ran_with(evaluation, req.period, req.initial_capital):
        raise HTTPException(422, "The period and initial capital are not the ones the evaluation ran with")
    job = schemas.StrategyValidationJob(evaluation=evaluation.job_id, period=req.period,
                                        initial_capital=req.initial_capital,
                                        dataset_ids=sorted(evaluation.dataset_ids))
    _require_held_datasets(db, user, job)
    return _queue_job(db, user, "strategy_validation", job.model_dump(), routing=routing)


@app.get("/api/research/strategy-validations")
def list_strategy_validations(limit: int = Query(20, ge=1, le=100),
                              user: models.User = Depends(get_current_user),
                              db: Session = Depends(get_db)):
    """The caller's validation verdicts, newest first."""
    return [strategy_validation.view(row) for row in strategy_validation.list_for_user(db, user.id, limit)]


@app.get("/api/research/strategy-validations/{job_id}")
def get_strategy_validation(job_id: str, user: models.User = Depends(get_current_user),
                            db: Session = Depends(get_db)):
    """One of the caller's validation verdicts, named by its job."""
    row = strategy_validation.get_for_user(db, user.id, job_id)
    if row is None:
        raise HTTPException(404, "Validation not found")
    return strategy_validation.view(row)


@app.get("/api/research/strategy-validations/{job_id}/matrix")
def get_strategy_validation_matrix(job_id: str, user: models.User = Depends(get_current_user),
                                   db: Session = Depends(get_db)):
    """The trial matrix one of the caller's verdicts judged."""
    row = strategy_validation.get_for_user(db, user.id, job_id)
    if row is None:
        raise HTTPException(404, "Validation not found")
    return strategy_validation.matrix_of(db, row)


@app.get("/api/research/strategy-validations/{job_id}/manifest")
def get_strategy_validation_manifest(job_id: str, user: models.User = Depends(get_current_user),
                                     db: Session = Depends(get_db)):
    """The signed manifest (v3) of one of the caller's verdicts, with whether
    its signature verifies and whether it names this verdict. A verdict
    recorded before manifests existed reports none."""
    row = strategy_validation.get_for_user(db, user.id, job_id)
    if row is None:
        raise HTTPException(404, "Validation not found")
    return validation_manifest.view(db, row)


@app.get("/api/research/holdout-evaluations")
def list_holdout_evaluations(limit: int = Query(20, ge=1, le=100),
                             user: models.User = Depends(get_current_user),
                             db: Session = Depends(get_db)):
    """The caller's holdout attempts, newest first, and whether each graded
    one passed. An operator queues them (manage final-evaluate); no figure of
    the holdout is shown."""
    from .services import holdout_evaluation
    return holdout_evaluation.owner_view(db, user.id, limit)


def _approval_error(exc: strategy_approvals.ApprovalError) -> HTTPException:
    return HTTPException(404 if isinstance(exc, strategy_approvals.NotFound) else 409, str(exc))


@app.post("/api/research/strategy-approvals")
def approve_strategy(req: schemas.StrategyApprovalRequest,
                     user: models.User = Depends(get_session_user),
                     db: Session = Depends(get_db)):
    """Approve one of the caller's strategy versions (gate G2), from a
    browser session only (cookie and CSRF; never a bearer token or an API
    key), on the passing holdout grade that names it: the latest grade of the
    version on its dataset family, of a passing verdict, with both signed
    manifests verifying (services/strategy_approvals.py). 201 for a new
    approval, which is a signed audit entry; 200 for the same approval
    again; 409 if the evidence does not allow it or the version is already
    approved on other evidence."""
    try:
        result = strategy_approvals.approve(db, user.id, req.holdout_evaluation)
    except strategy_approvals.ApprovalError as exc:
        db.rollback()
        raise _approval_error(exc) from None
    row = result.row
    if result.created:
        security_service.write_audit_log(
            db, user.id, strategy_approvals.AUDIT_APPROVED, "strategy_version", row.strategy_version_id,
            {"approval_id": row.id, "seq": row.seq, "validation": row.validation_job_id,
             "validation_manifest_id": row.validation_manifest_id, "holdout_evaluation": row.holdout_job_id,
             "holdout_manifest_id": row.holdout_manifest_id})
    else:
        db.rollback()
    return JSONResponse(strategy_approvals.view(db, row), status_code=201 if result.created else 200)


@app.post("/api/research/strategy-approvals/{approval_id}/withdraw")
def withdraw_strategy_approval(approval_id: str,
                               user: models.User = Depends(get_session_user),
                               db: Session = Depends(get_db)):
    """Withdraw one of the caller's approvals, from a browser session only.
    The withdrawal is a new row and a signed audit entry (201); withdrawing
    the same approval again returns it (200)."""
    try:
        result = strategy_approvals.withdraw(db, user.id, approval_id)
    except strategy_approvals.ApprovalError as exc:
        db.rollback()
        raise _approval_error(exc) from None
    row = result.row
    if result.created:
        security_service.write_audit_log(
            db, user.id, strategy_approvals.AUDIT_WITHDRAWN, "strategy_version", row.strategy_version_id,
            {"approval_id": approval_id, "withdrawal_id": row.id, "seq": row.seq})
        if result.stopped is not None:
            _audit_deployment_stop(db, user.id, result.stopped)
    else:
        db.rollback()
    return JSONResponse(strategy_approvals.view(db, row), status_code=201 if result.created else 200)


@app.get("/api/research/strategy-approvals")
def list_strategy_approvals(limit: int = Query(50, ge=1, le=200),
                            user: models.User = Depends(get_current_user),
                            db: Session = Depends(get_db)):
    """The caller's approvals and withdrawals, newest first; an approval is
    ``in_force`` until it is withdrawn."""
    return strategy_approvals.list_for_user(db, user.id, limit)


@app.get("/api/research/strategy-approvals/{approval_id}")
def get_strategy_approval(approval_id: str, user: models.User = Depends(get_current_user),
                          db: Session = Depends(get_db)):
    """One of the caller's approvals or withdrawals."""
    row = strategy_approvals.get_for_user(db, user.id, approval_id)
    if row is None:
        raise HTTPException(404, "Approval not found")
    return strategy_approvals.view(db, row)


def _deployment_error(exc: strategy_deployments.DeploymentError) -> HTTPException:
    if isinstance(exc, strategy_deployments.NotFound):
        return HTTPException(404, str(exc))
    if isinstance(exc, strategy_deployments.NotValidatedWith):
        return HTTPException(422, str(exc))
    return HTTPException(409, str(exc))


def _audit_deployment_stop(db: Session, user_id: str, row: models.StrategyDeployment) -> None:
    security_service.write_audit_log(
        db, user_id, strategy_deployments.AUDIT_STOPPED, "strategy_version", row.strategy_version_id,
        {"stop_id": row.id, "seq": row.seq, "stop_reason": row.stop_reason})


@app.post("/api/research/strategy-deployments")
def start_strategy_deployment(req: schemas.StrategyDeploymentRequest,
                              user: models.User = Depends(get_session_user),
                              db: Session = Depends(get_db)):
    """Start one of the caller's approved strategy versions in shadow (gate
    G3), from a browser session only (cookie and CSRF; never a bearer token
    or an API key), under the approval in force for it
    (services/strategy_deployments.py), with the period and initial capital
    it was validated with. Shadow places no orders. 201 for a new start,
    which is a signed audit entry naming the approval, both manifests, the
    period and capital, and whether a canary could run the version
    unchanged; 200 for the same start again; 422 if the period and capital
    are not the validation's; 409 if the approval is not in force or another
    deployment of the version runs."""
    try:
        result = strategy_deployments.start(db, user.id, req.approval_id, req.period, req.initial_capital)
    except strategy_deployments.DeploymentError as exc:
        db.rollback()
        raise _deployment_error(exc) from None
    row = result.row
    if result.created:
        approval = db.get(models.StrategyApproval, row.approval_id)
        security_service.write_audit_log(
            db, user.id, strategy_deployments.AUDIT_STARTED, "strategy_version", row.strategy_version_id,
            {"deployment_id": row.id, "seq": row.seq, "mode": row.mode, "approval_id": row.approval_id,
             "validation_manifest_id": approval.validation_manifest_id,
             "holdout_manifest_id": approval.holdout_manifest_id, "period": row.period,
             "initial_capital": row.initial_capital,
             "canary_eligible": row.canary_eligible, "canary_reasons": row.canary_reasons})
    else:
        db.rollback()
    return JSONResponse(strategy_deployments.view(db, row), status_code=201 if result.created else 200)


@app.post("/api/research/strategy-deployments/{deployment_id}/stop")
def stop_strategy_deployment(deployment_id: str,
                             user: models.User = Depends(get_session_user),
                             db: Session = Depends(get_db)):
    """Stop one of the caller's deployments, from a browser session only.
    The stop is a new row and a signed audit entry (201); stopping the same
    deployment again returns it (200)."""
    try:
        result = strategy_deployments.stop(db, user.id, deployment_id)
    except strategy_deployments.DeploymentError as exc:
        db.rollback()
        raise _deployment_error(exc) from None
    if result.created:
        _audit_deployment_stop(db, user.id, result.row)
    else:
        db.rollback()
    return JSONResponse(strategy_deployments.view(db, result.row), status_code=201 if result.created else 200)


@app.get("/api/research/strategy-deployments")
def list_strategy_deployments(limit: int = Query(50, ge=1, le=200),
                              user: models.User = Depends(get_current_user),
                              db: Session = Depends(get_db)):
    """The caller's deployment starts and stops, newest first; a start is
    ``running`` until it is stopped."""
    return strategy_deployments.list_for_user(db, user.id, limit)


@app.get("/api/research/strategy-deployments/{deployment_id}")
def get_strategy_deployment(deployment_id: str, user: models.User = Depends(get_current_user),
                            db: Session = Depends(get_db)):
    """One of the caller's deployment starts or stops."""
    row = strategy_deployments.get_for_user(db, user.id, deployment_id)
    if row is None:
        raise HTTPException(404, "Deployment not found")
    return strategy_deployments.view(db, row)


@app.get("/api/research/strategy-deployments/{deployment_id}/sessions")
def list_shadow_sessions(deployment_id: str, limit: int = Query(100, ge=1, le=500),
                         user: models.User = Depends(get_current_user),
                         db: Session = Depends(get_db)):
    """The sessions one of the caller's deployments has run in shadow, newest
    first, each with the orders it intended. Only a canary's are placed
    (``list_canary_orders``)."""
    if strategy_deployments.get_for_user(db, user.id, deployment_id) is None:
        raise HTTPException(404, "Deployment not found")
    return shadow_runs.list_sessions(db, deployment_id, limit)


@app.get("/api/research/strategy-deployments/{deployment_id}/orders")
def list_canary_orders(deployment_id: str, limit: int = Query(20, ge=1, le=100),
                       user: models.User = Depends(get_current_user),
                       db: Session = Depends(get_db)):
    """What became of the orders the last sessions of one of the caller's
    canaries intended: the order each was placed as, or why it was not. And
    what the canary holds next to what its sessions' book says. Both are empty
    for a deployment in shadow, which places none."""
    deployment = strategy_deployments.get_for_user(db, user.id, deployment_id)
    if deployment is None:
        raise HTTPException(404, "Deployment not found")
    return canary_orders.report(db, deployment, limit)


@app.get("/api/research/strategy-deployments/{deployment_id}/canary")
def get_canary_readiness(deployment_id: str, user: models.User = Depends(get_current_user),
                         db: Session = Depends(get_db)):
    """What still keeps one of the caller's deployments from a canary
    (services/canary.py)."""
    row = strategy_deployments.get_for_user(db, user.id, deployment_id)
    if row is None or row.action != strategy_deployments.STARTED:
        raise HTTPException(404, "Deployment not found")
    return canary.readiness(db, row)


def _canary_error(exc: canary_start.CanaryError) -> HTTPException:
    return HTTPException(404 if isinstance(exc, canary_start.NotFound) else 409, str(exc))


@app.get("/api/research/strategy-deployments/{deployment_id}/canary/size")
def get_canary_size(deployment_id: str, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """How large a canary of one of the caller's deployments would be in
    their account now. 409 until the deployment is ready for one."""
    try:
        return canary_start.size(db, user.id, deployment_id)
    except canary_start.CanaryError as exc:
        raise _canary_error(exc) from None


@app.post("/api/research/strategy-deployments/{deployment_id}/canary-requests", status_code=201)
def request_canary(deployment_id: str, req: schemas.CanaryRequestBody, user: models.User = Depends(get_session_user),
                   db: Session = Depends(get_db)):
    """Ask for a canary of one of the caller's running deployments
    (services/canary_start.py), from a browser session only. 409 while
    something stands in its way. A later request replaces this one."""
    try:
        row = canary_start.request(db, user.id, deployment_id, req.max_buy_value, req.max_orders_per_session, req.days)
    except canary_start.CanaryError as exc:
        db.rollback()
        raise _canary_error(exc) from None
    security_service.write_audit_log(       # commits the request first
        db, user.id, canary_start.AUDIT_REQUESTED, "strategy_version", row.strategy_version_id,
        {"request_id": row.id, "deployment_id": row.deployment_id, "max_buy_value": str(req.max_buy_value),
         "max_orders_per_session": row.max_orders_per_session, "days": row.days})
    return canary_start.view(db, db.get(models.CanaryRequest, row.id))


@app.get("/api/research/canary-requests")
def list_canary_requests(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """The caller's own requests, newest first, and, for an operator, those
    of others that wait for an answer."""
    return {"mine": canary_start.list_for_user(db, user.id),
            "to_decide": canary_start.to_decide(db, user.id) if _is_admin(user) else []}


@app.post("/api/research/canary-requests/{request_id}/decision", status_code=201)
def decide_canary_request(request_id: str, req: schemas.CanaryDecisionBody,
                          user: models.User = Depends(get_session_user), db: Session = Depends(get_db)):
    """An operator approves or refuses another user's request, once, from a
    browser session only."""
    if not _is_admin(user):
        raise HTTPException(403, "deciding on a canary requires an operator role")
    try:
        row = canary_start.decide(db, user.id, request_id, req.approved)
    except canary_start.CanaryError as exc:
        db.rollback()
        raise _canary_error(exc) from None
    answer = {"request_id": row.request_id, "approved": row.approved}
    security_service.write_audit_log(       # commits the answer first
        db, user.id, canary_start.AUDIT_APPROVED if req.approved else canary_start.AUDIT_REFUSED, "canary_request",
        row.request_id, {"user_id": row.user_id})
    return answer


@app.get("/api/research/canary-requests/{request_id}/terms")
def get_canary_terms(request_id: str, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """The mandate to sign for one of the caller's approved requests, sized
    for their account as it is now. It has to be signed within minutes."""
    try:
        return canary_start.terms(db, user.id, request_id)
    except canary_start.CanaryError as exc:
        raise _canary_error(exc) from None


@app.post("/api/research/canary-requests/{request_id}/start")
def start_canary(request_id: str, req: schemas.CanaryStartBody, user: models.User = Depends(get_session_user),
                 db: Session = Depends(get_db)):
    """Start the canary of one of the caller's approved requests under the
    mandate they signed, from a browser session only. It takes over from the
    shadow deployment, which stops. 201 for a new start, 200 for the same
    again, 409 if anything changed since or the mandate is not good."""
    try:
        row, stopped, mandate = canary_start.start(db, user.id, request_id, req.statement, req.key_id, req.signature)
    except canary_start.CanaryError as exc:
        db.rollback()
        raise _canary_error(exc) from None
    if mandate is None:
        db.rollback()
    else:
        said = {"deployment_id": row.id, "seq": row.seq, "mode": row.mode, "approval_id": row.approval_id,
                "period": row.period, "initial_capital": row.initial_capital, "mandate_id": mandate.id,
                "takes_over_from": stopped.id, "expires_at": mandate.expires_at.isoformat()}
        _audit_deployment_stop(db, user.id, stopped)        # commits all three rows first
        security_service.write_audit_log(db, user.id, strategy_deployments.AUDIT_STARTED, "strategy_version",
                                         row.strategy_version_id, said)
    return JSONResponse(strategy_deployments.view(db, row), status_code=200 if mandate is None else 201)


@app.get("/api/research/jobs")
def list_research_jobs(limit: int = Query(20, ge=1, le=100),
                       user: models.User = Depends(get_current_user),
                       db: Session = Depends(get_db)):
    """The caller's most recent research jobs, newest first (without results)."""
    return [research_jobs.view(db, job, include_result=False)
            for job in research_jobs.list_for_user(db, user.id, limit)]


@app.get("/api/research/jobs/{job_id}")
def get_research_job(job_id: str, user: models.User = Depends(get_current_user),
                     db: Session = Depends(get_db)):
    """Status of one of the caller's research jobs; ``result`` once it
    succeeded, ``error`` (status_code, detail) if it failed."""
    job = research_jobs.get_for_user(db, user.id, job_id)
    if job is None:
        raise HTTPException(404, "Research job not found")
    return research_jobs.view(db, job)


@app.post("/api/research/jobs/{job_id}/cancel")
def cancel_research_job(job_id: str, user: models.User = Depends(get_current_user),
                        db: Session = Depends(get_db)):
    """Cancel a queued job, or ask the worker to stop a running one."""
    job = research_jobs.request_cancel(db, user.id, job_id)
    if job is None:
        raise HTTPException(404, "Research job not found")
    return research_jobs.view(db, job, include_result=False)


@app.post("/api/research/pipelines", status_code=201)
def create_research_pipeline(req: schemas.ResearchPipelineRequest,
                             user: models.User = Depends(get_current_user),
                             db: Session = Depends(get_db)):
    """Open a research pipeline: a budget of ``max_jobs`` jobs. Queue a job in
    it by sending its id in the X-Research-Pipeline header; each one spends
    one job of the budget, and of the daily RESEARCH_PIPELINE_DAILY_JOBS."""
    try:
        pipeline = research_pipelines.create(db, user.id, req.name, req.max_jobs)
    except research_pipelines.JobRefused as exc:
        raise HTTPException(exc.status_code, exc.detail) from None
    security_service.write_audit_log(db, user.id, "PIPELINE_CREATED", "research_pipeline", pipeline.id,
                                     {"max_jobs": pipeline.max_jobs})
    return research_pipelines.view(db, pipeline)


@app.get("/api/research/pipelines")
def list_research_pipelines(user: models.User = Depends(get_current_user),
                            db: Session = Depends(get_db)):
    """The caller's research pipelines, newest first."""
    return {"pipelines": [research_pipelines.view(db, p)
                          for p in research_pipelines.list_for_user(db, user.id)]}


@app.get("/api/research/pipelines/{pipeline_id}")
def get_research_pipeline(pipeline_id: str, user: models.User = Depends(get_current_user),
                          db: Session = Depends(get_db)):
    """One of the caller's pipelines, with the jobs it queued that are still kept."""
    pipeline = research_pipelines.get_for_user(db, user.id, pipeline_id)
    if pipeline is None:
        raise HTTPException(404, "Research pipeline not found")
    return research_pipelines.view(db, pipeline, include_jobs=True)


@app.post("/api/research/pipelines/{pipeline_id}/close")
def close_research_pipeline(pipeline_id: str, user: models.User = Depends(get_current_user),
                            db: Session = Depends(get_db)):
    """Close the pipeline: it queues nothing more. Jobs already queued still run."""
    before = research_pipelines.get_for_user(db, user.id, pipeline_id)
    was_open = before is not None and before.status == research_pipelines.OPEN
    pipeline = research_pipelines.close(db, user.id, pipeline_id)
    if pipeline is None:
        raise HTTPException(404, "Research pipeline not found")
    if was_open and pipeline.status == research_pipelines.CLOSED:
        security_service.write_audit_log(db, user.id, "PIPELINE_CLOSED", "research_pipeline", pipeline.id,
                                         {"jobs_queued": pipeline.jobs_queued})
    return research_pipelines.view(db, pipeline)


@app.post("/api/research/pipelines/{pipeline}/sweeps", status_code=201)
def create_research_sweep(pipeline: str, req: schemas.ResearchSweepRequest,
                          user: models.User = Depends(get_current_user),
                          db: Session = Depends(get_db),
                          routing: JobRouting = Depends(job_routing)):
    """Sweep one of the caller's strategy versions over a grid of its signal
    parameters in the pipeline: every grid point becomes a candidate, each
    valid one a strategy version backtested on the given frozen datasets
    (stage ``sweep``). The pipeline pays for every valid candidate now; the
    family's trials, with these, must stay within the minimum backtest
    length bound for the data (409 otherwise), and candidates refused as
    specs count among them. As many candidates are queued as the active-job
    limit allows; POST .../advance queues the rest. With an Idempotency-Key,
    a retry gets the sweep the first request created."""
    if not isinstance(routing, JobRouting):
        routing = JobRouting()
    # The path names the pipeline; job_routing reads X-Research-Pipeline
    # (whose parameter takes the name pipeline_id), which must agree if sent.
    pipeline_id = pipeline
    if routing.pipeline_id is not None and routing.pipeline_id != pipeline_id:
        raise HTTPException(422, "X-Research-Pipeline names another pipeline than the path")
    if research_pipelines.get_for_user(db, user.id, pipeline_id) is None:
        raise HTTPException(404, "Research pipeline not found")
    try:
        sweep, created = research_sweeps.create(db, user.id, pipeline_id, req,
                                                idempotency_key=routing.idempotency_key,
                                                request_hash=routing.request_hash)
    except research_pipelines.JobRefused as exc:
        raise HTTPException(exc.status_code, exc.detail) from None
    if created:
        security_service.write_audit_log(db, user.id, "SWEEP_CREATED", "research_sweep", sweep.id, {
            "pipeline_id": pipeline_id, "base_version_id": sweep.base_version_id,
            "n_candidates": sweep.n_candidates, "n_rejected": sweep.n_rejected,
            "trials_after": sweep.trials_after, "minbtl_cap": sweep.minbtl_cap})
    return JSONResponse(research_sweeps.view(db, sweep), status_code=201,
                        headers={"Location": f"/api/research/sweeps/{sweep.id}"})


@app.get("/api/research/sweeps/{sweep_id}")
def get_research_sweep(sweep_id: str, user: models.User = Depends(get_current_user),
                       db: Session = Depends(get_db)):
    """One of the caller's sweeps: its bound, and each candidate with its job
    (while kept) and what its run measured."""
    sweep = research_sweeps.get_for_user(db, user.id, sweep_id)
    if sweep is None:
        raise HTTPException(404, "Research sweep not found")
    return research_sweeps.view(db, sweep)


@app.post("/api/research/sweeps/{sweep_id}/advance")
def advance_research_sweep(sweep_id: str, user: models.User = Depends(get_current_user),
                           db: Session = Depends(get_db)):
    """Queue the sweep's next candidates, as many as the active-job limit
    allows (none once its pipeline is closed). Nothing queues them in the
    background: a client advances the sweep until none is left."""
    try:
        queued = research_sweeps.advance(db, user.id, sweep_id)
    except research_pipelines.JobRefused as exc:
        raise HTTPException(exc.status_code, exc.detail) from None
    sweep = research_sweeps.get_for_user(db, user.id, sweep_id)
    return {"queued": queued, **research_sweeps.view(db, sweep)}


@app.get("/api/research/queue")
def research_queue_status(user: models.User = Depends(get_current_user),
                          db: Session = Depends(get_db)):
    """Operator view of the research queue: depth, age and live workers."""
    if not _is_admin(user):
        raise HTTPException(403, "queue status requires an operator role")
    return research_jobs.queue_stats(db)


@app.get("/api/research/cpp-status", status_code=200)
def cpp_status_endpoint(user: models.User = Depends(get_current_user)):
    """Return whether the C++ performance extension is loaded.

    Reports: CPP_AVAILABLE bool, version, and kernel names.
    If CPP_AVAILABLE is False, all kernels fall back to NumPy.
    """
    from .services.cpp_ext import CPP_AVAILABLE
    status = {
        "cpp_available": CPP_AVAILABLE,
        "kernels": ["rolling_corr", "hmm_forward", "backtest_loop"],
        "description": (
            "C++ kernels active (hardware-accelerated)"
            if CPP_AVAILABLE
            else "NumPy fallback active — build cpp/ extension to enable C++ kernels"
        ),
    }
    if CPP_AVAILABLE:
        try:
            import _qs_fast  # type: ignore[import]
            status["extension_file"] = getattr(_qs_fast, "__file__", "unknown")
        except Exception:
            pass
    return status


# --------------------------------------------------------------------------
# Market Microstructure endpoints
# --------------------------------------------------------------------------

def _synthetic_tick(price: float) -> float:
    """Tick grid for a synthetic book seeded at ``price``."""
    return 0.0001 if price < 1 else 0.01


def _seed_bar(price: float, spread_pct: float, volume: float) -> dict:
    # Simulation clocks start at 0 so a given seed reproduces the same result.
    return {"timestamp": 0.0, "open": price, "high": price * (1 + spread_pct),
            "low": price * (1 - spread_pct), "close": price, "volume": volume}


@app.get("/api/microstructure/snapshot/{ticker}", status_code=200)
def microstructure_snapshot(ticker: str, levels: int = Query(10, ge=1, le=50),
                            user: models.User = Depends(get_current_user)):
    """SYNTHETIC order-book snapshot seeded at the latest price.

    The book is generated, not observed venue depth; analytics (OBI,
    microprice, spread, depth) describe that synthetic book.
    """
    from .services.market_microstructure import generate_synthetic_l2, build_snapshot_from_events, snapshot_to_dict
    price_data = signal_engine.get_live_price(ticker)
    if not price_data or not price_data.get("price"):
        raise HTTPException(404, f"No price data for {ticker}")
    price = float(price_data["price"])
    tick = _synthetic_tick(price)
    events = generate_synthetic_l2([_seed_bar(price, 0.002, 50_000)], levels=levels,
                                   seed=int(price * 100), tick_size=tick)
    d = snapshot_to_dict(build_snapshot_from_events(events, levels=levels, tick_size=tick))
    d.update({"symbol": ticker.upper(), "data_source": "synthetic", "reference_price": price, "tick_size": tick})
    return d


@app.post("/api/microstructure/analytics", status_code=200)
def microstructure_analytics(request_body: dict, user: models.User = Depends(get_current_user)):
    """Compute microstructure analytics on provided order-book data.

    Accepts ``bids`` and ``asks`` arrays and returns OBI, microprice,
    spread, depth, and microprice deviation.
    """
    from .services.market_microstructure import (
        OrderBookSnapshot, PriceLevel,
        compute_order_book_imbalance, compute_microprice, compute_spread,
        compute_spread_bps, compute_depth, compute_mid_price,
        compute_microprice_deviation,
    )
    try:
        bids = sorted((PriceLevel(float(b["price"]), float(b["size"])) for b in request_body.get("bids", [])),
                      key=lambda lvl: -lvl.price)
        asks = sorted((PriceLevel(float(a["price"]), float(a["size"])) for a in request_body.get("asks", [])),
                      key=lambda lvl: lvl.price)
        levels = int(request_body.get("levels", 5))
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, "bids/asks must be lists of {price, size} numbers") from exc
    if any(lvl.price <= 0 or lvl.size < 0 for lvl in bids + asks):
        raise HTTPException(422, "prices must be positive and sizes non-negative")
    if bids and asks and bids[0].price >= asks[0].price:
        raise HTTPException(422, "book is crossed or locked (best bid >= best ask)")
    snap = OrderBookSnapshot(timestamp=time.time(), bids=bids, asks=asks)
    return {
        "mid_price": compute_mid_price(snap),
        "spread": compute_spread(snap),
        "spread_bps": compute_spread_bps(snap),
        "microprice": compute_microprice(snap),
        "microprice_deviation_bps": compute_microprice_deviation(snap),
        "obi": compute_order_book_imbalance(snap, levels=levels),
        "depth": compute_depth(snap, levels=levels),
    }


@app.post("/api/microstructure/replay", status_code=200)
def microstructure_replay(req: schemas.MicrostructureReplayRequest,
                          user: models.User = Depends(get_current_user)):
    """Replay SYNTHETIC L2 (generated from the given OHLCV bars) through the
    OBI-momentum strategy.

    With ``execute`` the strategy trades through the paper exchange —
    latency preset, queue-aware matching, fills, portfolio and execution
    analytics are returned. Deterministic for a given seed.
    """
    from .services.l2_event_replay import L2EventStream, ObiMomentum, ReplayConfig, replay_session
    from .services.latency_model import LATENCY_PRESETS
    from .services.paper_exchange import PaperExchange
    if req.latency_preset not in LATENCY_PRESETS:
        raise HTTPException(422, f"latency_preset must be one of {sorted(LATENCY_PRESETS)}")
    stream = L2EventStream.from_synthetic([b.model_dump() for b in req.bars], seed=req.seed,
                                          events_per_bar=req.events_per_bar, tick_size=req.tick_size)
    config = ReplayConfig(
        snapshot_interval=req.snapshot_interval, warmup_events=req.warmup_events,
        tick_size=req.tick_size, order_quantity=req.order_quantity, order_style=req.order_style,
        cancel_after_events=req.cancel_after_events,
    )
    exchange = None
    if req.execute:
        exchange = PaperExchange(symbol="SYNTHETIC", tick_size=req.tick_size,
                                 latency_ms=LATENCY_PRESETS[req.latency_preset].total_latency_ms)

    # ObiMomentum, not a closure: the native core recognises it (see l2_native).
    strategy = ObiMomentum(req.obi_threshold)
    result = replay_session(stream, strategy_fn=strategy, config=config, exchange=exchange).to_dict()
    result["latency_preset"] = req.latency_preset
    return result


# --------------------------------------------------------------------------
# Paper Exchange (research simulation) endpoints
# --------------------------------------------------------------------------

_SEED_EVENTS = 60


@app.post("/api/exchange/order", status_code=200)
def exchange_submit_order(req: schemas.ExchangeSimulationRequest,
                          user: models.User = Depends(get_current_user)):
    """Simulate one paper order against a SYNTHETIC L2 book.

    A book is generated around the latest price, the order is submitted
    (after ``latency_ms``), and ``flow_events`` further synthetic events are
    replayed so a resting order can fill through its queue. Deterministic
    for a given seed. This is a research simulation: it never touches the
    user's paper account, and starting cash is fixed server-side.
    """
    from .services.market_microstructure import TradeSide, generate_synthetic_l2
    from .services.order_book import OrderType, TimeInForce
    from .services.paper_exchange import PaperExchange, PaperPosition, TradingMode

    price_data = signal_engine.get_live_price(req.symbol)
    if not price_data or not price_data.get("price"):
        raise HTTPException(404, f"No price data for {req.symbol}")
    price = float(price_data["price"])
    tick = req.tick_size or _synthetic_tick(price)
    events = generate_synthetic_l2([_seed_bar(price, 0.003, 100_000)], seed=req.seed,
                                   events_per_bar=_SEED_EVENTS + req.flow_events, tick_size=tick)
    exchange = PaperExchange(symbol=req.symbol, latency_ms=req.latency_ms, tick_size=tick)
    for event in events[:_SEED_EVENTS]:
        exchange.on_market_event(event)
    if req.initial_position > 0:
        basis = exchange.book.mid_price or price
        exchange.positions[req.symbol] = PaperPosition(symbol=req.symbol, quantity=req.initial_position,
                                                       avg_entry_price=basis)
    order = exchange.submit_order(
        side=TradeSide(req.side), quantity=req.quantity, order_type=OrderType(req.order_type),
        limit_price=req.limit_price, stop_price=req.stop_price,
        time_in_force=TimeInForce(req.time_in_force),
    )
    for event in events[_SEED_EVENTS:]:
        exchange.on_market_event(event)
    exchange.advance_to(exchange.current_time + req.latency_ms / 1000.0)
    return {
        "data_source": "synthetic",
        "reference_price": price,
        "tick_size": tick,
        "seed": req.seed,
        "order": order.to_dict(),
        "order_events": [e.to_dict() for e in exchange.event_log if e.order_id == order.order_id],
        "fills": [f.to_dict() for f in exchange.fill_history],
        "portfolio": exchange.portfolio_summary(),
        "exchange_stats": exchange.exchange_stats(),
        "execution": exchange.execution_report(),
        "trading_mode": TradingMode.PAPER.value,
    }


@app.get("/api/exchange/book/{ticker}", status_code=200)
def exchange_book(ticker: str, user: models.User = Depends(get_current_user)):
    """SYNTHETIC order book seeded at the latest price (not venue depth)."""
    from .services.market_microstructure import generate_synthetic_l2, build_snapshot_from_events, snapshot_to_dict
    price_data = signal_engine.get_live_price(ticker)
    if not price_data or not price_data.get("price"):
        raise HTTPException(404, f"No price data for {ticker}")
    price = float(price_data["price"])
    tick = _synthetic_tick(price)
    events = generate_synthetic_l2([_seed_bar(price, 0.003, 100_000)], levels=10,
                                   seed=int(price * 100), events_per_bar=100, tick_size=tick)
    d = snapshot_to_dict(build_snapshot_from_events(events, levels=10, tick_size=tick))
    d.update({"symbol": ticker.upper(), "data_source": "synthetic", "reference_price": price, "tick_size": tick})
    return d


# --------------------------------------------------------------------------
# Execution Analytics endpoints
# --------------------------------------------------------------------------

@app.post("/api/execution/analysis", status_code=200)
def execution_analysis(request_body: dict, user: models.User = Depends(get_current_user)):
    """Compute implementation shortfall decomposition for an order."""
    from .services.execution_analytics import compute_implementation_shortfall
    return compute_implementation_shortfall(
        decision_price=float(request_body.get("decision_price", 0)),
        arrival_price=float(request_body.get("arrival_price", 0)),
        execution_vwap=float(request_body.get("execution_vwap", 0)),
        side=request_body.get("side", "BUY"),
        quantity=float(request_body.get("quantity", 0)),
        spread=float(request_body.get("spread", 0)),
        fees=float(request_body.get("fees", 0)),
    )


@app.post("/api/execution/capacity", status_code=200)
def execution_capacity(request_body: dict, user: models.User = Depends(get_current_user)):
    """Capacity analysis across capital sizes."""
    from .services.execution_analytics import compute_capacity_analysis
    results = request_body.get("results_by_capital", {})
    # Convert string keys to float
    typed_results = {float(k): v for k, v in results.items()}
    return compute_capacity_analysis(typed_results)


# --------------------------------------------------------------------------
# Experiment Registry endpoints
# --------------------------------------------------------------------------

@app.post("/api/experiments/create", status_code=201)
def experiment_create(request_body: dict, user: models.User = Depends(get_current_user),
                      db: Session = Depends(get_db)):
    """Create a new experiment with full provenance tracking."""
    from .services.experiment_registry import PersistentExperimentRegistry
    registry = PersistentExperimentRegistry(db, user.id)
    exp = registry.create(
        strategy_id=request_body.get("strategy_id", ""),
        strategy_version=request_body.get("strategy_version", "1.0"),
        dataset_id=request_body.get("dataset_id", ""),
        dataset=request_body.get("dataset"),
        parameters=request_body.get("parameters"),
        random_seed=request_body.get("random_seed", 42),
        execution_model=request_body.get("execution_model", "LOB_QUEUE_V2"),
        latency_model=request_body.get("latency_model", "zero"),
    )
    return exp.to_dict()


@app.get("/api/experiments/{experiment_id}", status_code=200)
def experiment_get(experiment_id: str, user: models.User = Depends(get_current_user),
                   db: Session = Depends(get_db)):
    """Get experiment details with signed manifest."""
    from .services.experiment_registry import PersistentExperimentRegistry
    registry = PersistentExperimentRegistry(db, user.id)
    exp = registry.get(experiment_id)
    if not exp:
        raise HTTPException(404, f"Experiment {experiment_id} not found")
    return exp.to_dict()


@app.post("/api/experiments/{experiment_id}/run", status_code=202)
def experiment_run(experiment_id: str, user: models.User = Depends(get_current_user),
                   db: Session = Depends(get_db),
                   routing: JobRouting = Depends(job_routing)):
    """Queue execution of a platform strategy on the experiment's stored
    inputs; the job then records the result and signs the manifest (once).
    Submitting again while the run is queued or running returns its job."""
    from .services.experiment_registry import ExperimentError, PersistentExperimentRegistry
    try:
        params = PersistentExperimentRegistry(db, user.id).run_job_params(experiment_id)
    except ExperimentError as exc:
        raise HTTPException(422, str(exc)) from exc
    if params is None:
        raise HTTPException(404, f"Experiment {experiment_id} not found")
    return _queue_job(db, user, "experiment_run", params, same_as=("experiment_id",), routing=routing)


@app.get("/api/experiments/{experiment_id}/manifest", status_code=200)
def experiment_manifest(experiment_id: str, user: models.User = Depends(get_current_user),
                        db: Session = Depends(get_db)):
    """The signed manifest exactly as signed, verified against the key that signed it."""
    from .services.experiment_registry import PersistentExperimentRegistry
    manifest = PersistentExperimentRegistry(db, user.id).get_manifest(experiment_id)
    if manifest is None:
        raise HTTPException(404, f"Experiment {experiment_id} not found")
    return manifest


@app.post("/api/experiments/{experiment_id}/replay", status_code=202)
def experiment_replay(experiment_id: str, request_body: dict, user: models.User = Depends(get_current_user),
                      db: Session = Depends(get_db),
                      routing: JobRouting = Depends(job_routing)):
    """Queue deterministic verification of an experiment.

    Always verifies inputs: the (optionally supplied) dataset, parameters and
    seed are hashed and compared with the recorded ones. For a completed
    platform-executable experiment the job then re-executes the strategy from
    the stored inputs and compares the result hash (true replay).
    """
    from .services.experiment_registry import PersistentExperimentRegistry
    params = PersistentExperimentRegistry(db, user.id).replay_job_params(experiment_id, request_body)
    if params is None:
        raise HTTPException(404, f"Experiment {experiment_id} not found")
    return _queue_job(db, user, "experiment_replay", params, routing=routing)


@app.post("/api/experiments/{experiment_id}/validate", status_code=202)
def experiment_validate(experiment_id: str, user: models.User = Depends(get_current_user),
                        db: Session = Depends(get_db),
                        routing: JobRouting = Depends(job_routing)):
    """Queue the integrity and deployment gates (re-executing the strategy);
    the experiment becomes VALIDATED only if every gate passes. Submitting
    again while validation is queued or running returns its job."""
    from .services.experiment_registry import ExperimentError, PersistentExperimentRegistry
    try:
        params = PersistentExperimentRegistry(db, user.id).validate_job_params(experiment_id)
    except ExperimentError as exc:
        raise HTTPException(409, str(exc)) from exc
    if params is None:
        raise HTTPException(404, f"Experiment {experiment_id} not found")
    return _queue_job(db, user, "experiment_validate", params, same_as=("experiment_id",), routing=routing)


@app.post("/api/experiments/{experiment_id}/approve", status_code=200)
def experiment_approve(experiment_id: str, user: models.User = Depends(get_current_user),
                       db: Session = Depends(get_db)):
    """Approve a VALIDATED experiment for paper deployment.

    Operator role required; the owner cannot approve their own experiment.
    """
    from .services.experiment_registry import ExperimentError, approve_experiment
    if not _is_admin(user):
        raise HTTPException(403, "approving experiments requires an operator role")
    try:
        exp = approve_experiment(db, experiment_id, user.id)
    except LookupError as exc:
        raise HTTPException(404, f"Experiment {experiment_id} not found") from exc
    except ExperimentError as exc:
        raise HTTPException(409, str(exc)) from exc
    security_service.write_audit_log(db, user.id, "EXPERIMENT_APPROVED", "experiment", experiment_id,
                                     {"result_hash": exp.result_hash})
    return exp.to_dict()


# --------------------------------------------------------------------------
# Latency Model endpoints
# --------------------------------------------------------------------------

@app.get("/api/latency/presets", status_code=200)
def latency_presets(user: models.User = Depends(get_current_user)):
    """List all available latency presets."""
    from .services.latency_model import LATENCY_PRESETS
    return {name: model.to_dict() for name, model in LATENCY_PRESETS.items()}


# --------------------------------------------------------------------------
# Security endpoints
# --------------------------------------------------------------------------
@app.get("/api/security/health")
def security_health(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    health = security_service.key_health(db, user.id)
    n_keys = len(health["keys"])
    n_green = sum(1 for k in health["keys"] if k["status"] == "GREEN")
    # Cast to int: Python's round(x, 0) returns float (e.g. 75.0), which would
    # render as "75.0%" in the frontend animateCounter display.
    quantum_safety_score = int(round(100 * (n_green / n_keys))) if n_keys else 100
    # Make created_at timezone-aware if it was stored as a naive datetime
    # to prevent TypeError when subtracting from an aware datetime.
    created_at = security_service.server_identity.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=dt.timezone.utc)
    key_age_days = (dt.datetime.now(dt.timezone.utc) - created_at).days
    return {
        **health,
        "quantum_safety_score": quantum_safety_score,
        "fips_203_compliant": True,
        "fips_204_compliant": True,
        "execution_venue": "internal_paper_broker",
        "server_dsa_key_age_days": key_age_days,
    }


@app.get("/api/security/audit-log")
def audit_log(limit: int = 50, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    logs = db.execute(
        select(models.AuditLog).where(models.AuditLog.user_id == user.id)
        .order_by(models.AuditLog.created_at.desc()).limit(limit)
    ).scalars().all()

    # FIX M6: N+1 query — build a user-id → email map in ONE query instead of
    # calling db.get(User, uid) inside the loop (= 50 extra DB reads for 50 logs).
    unique_user_ids = {l.user_id for l in logs if l.user_id}
    if unique_user_ids:
        user_rows = db.execute(
            select(models.User.id, models.User.email).where(
                models.User.id.in_(unique_user_ids)
            )
        ).all()
        _uid_to_email: dict[str, str] = {row.id: row.email for row in user_rows}
    else:
        _uid_to_email = {}

    return [{
        "id": l.id, "action": l.action, "resource_type": l.resource_type,
        "resource_id": l.resource_id, "metadata": l.metadata_json,
        "user_email": _uid_to_email.get(l.user_id) if l.user_id else None,
        "signature_preview": (l.pqc_signature or "")[:24] + "...",
        "verified": security_service.verify_audit_log(db, l.id),
        "created_at": l.created_at.isoformat(),
    } for l in logs]


@app.get("/api/security/compliance-report")
def compliance_report(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Machine-readable evidence bundle for a DORA/SEC review workflow."""
    health = security_service.key_health(db, user.id)
    logs = db.execute(select(models.AuditLog).where(models.AuditLog.user_id == user.id)
                      .order_by(models.AuditLog.created_at.desc()).limit(100)).scalars().all()
    verified = sum(security_service.verify_audit_log(db, log.id) for log in logs)
    return {
        "report_type": "QuantumSentinel paper-trading compliance evidence",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "frameworks": ["FIPS 203", "FIPS 204", "DORA evidence mapping", "SEC Rule 33-11216 review aid"],
        "scope_notice": "Reference-app evidence only; not a certification or legal compliance determination.",
        "key_health": health,
        "audit_log": {"entries_reviewed": len(logs), "signatures_verified": verified,
                      "all_verified": verified == len(logs)},
    }


@app.get("/api/security/audit-chain")
def audit_chain(user: models.User = Depends(get_current_user),
                db: Session = Depends(get_transactional_db), full: bool = False):
    """Verify the tamper-evident audit chain (operators only: it spans every
    user's events). By default only links added since this worker last
    verified the chain are checked; ``?full=true`` checks every link. The
    links are streamed through a server-side cursor, which needs the
    transaction a GET request's session does not have."""
    if not _is_admin(user):
        raise HTTPException(403, "Operator role required")
    status = security_service.audit_chain_status(db, full=full)
    return {**status, "verified_at": dt.datetime.now(dt.timezone.utc).isoformat()}


@app.post("/api/security/rotate-keys")
def rotate_keys(req: schemas.RotateKeysRequest, user: models.User = Depends(get_current_user),
                 db: Session = Depends(get_db)):
    old_keys = db.execute(
        select(models.KeyPair).where(
            models.KeyPair.user_id == user.id, models.KeyPair.algorithm == req.algorithm,
            models.KeyPair.is_active.is_(True),
            # The server's own pair for the user: keys the user enrolled from
            # a device are not its to replace (signing_keys.py).
            models.KeyPair.fingerprint.is_(None),
        )
    ).scalars().all()

    if req.algorithm == "ML-KEM-768":
        pk, sk, ms = pqc.kem_keygen()
    elif req.algorithm == "ML-DSA-65":
        pk, sk, ms = pqc.dsa_keygen()
    else:
        raise HTTPException(400, "Unsupported algorithm")

    rotation_count = (old_keys[0].rotation_count + 1) if old_keys else 0
    new_key = models.KeyPair(user_id=user.id, algorithm=req.algorithm, public_key=pqc.b64(pk),
                              private_key=security_service.protect_private_key(pqc.b64(sk)), rotation_count=rotation_count)
    db.add(new_key)
    for k in old_keys:
        k.is_active = False
        k.revoked_at = dt.datetime.now(dt.timezone.utc)
    db.commit()
    db.refresh(new_key)

    security_service.write_audit_log(db, user.id, "KEY_ROTATED", "key_pair", new_key.id, {
        "algorithm": req.algorithm, "reason": req.reason, "keygen_ms": round(ms, 3),
    })
    integration_service.emit_webhooks(db, user.id, "key.rotated", {
        "algorithm": req.algorithm, "rotation_count": rotation_count, "key_pair_id": new_key.id,
    })

    return {"new_key_pair_id": new_key.id, "algorithm": req.algorithm,
            "rotation_count": rotation_count, "keygen_ms": round(ms, 3)}


# --------------------------------------------------------------------------
# The keys a user signs orders with
# --------------------------------------------------------------------------
@app.get("/api/security/signing-keys")
def list_signing_keys(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """The caller's enrolled ML-DSA-65 public keys, revoked ones too."""
    return signing_keys.list_for_user(db, user.id)


@app.post("/api/security/signing-keys", status_code=201)
def enroll_signing_key(req: schemas.SigningKeyRequest, request: Request,
                       user: models.User = Depends(get_session_user), db: Session = Depends(get_db)):
    """Enrol a public key made on the caller's device, from a browser session
    only (cookie and CSRF; never a bearer token or an API key), with the
    account's password and the key's signature over the enrolment statement."""
    client_ip = request.client.host if request.client else None
    # The password is guessed no faster here than at the login.
    is_locked, retry_after = auth_service.check_rate_limit(user.email, client_ip)
    if is_locked:
        raise HTTPException(429, f"Too many failed attempts. Try again in {retry_after} seconds.",
                            headers={"Retry-After": str(retry_after)})
    if not auth_service.verify_password(req.password, user.password_hash)[0]:
        lockout = auth_service.record_failed_attempt(user.email, client_ip)
        if lockout:
            raise HTTPException(429, f"Account temporarily locked after repeated failures. Try again in {lockout} "
                                     "seconds.", headers={"Retry-After": str(lockout)})
        # Not 401: the page takes that for an ended session.
        raise HTTPException(403, "The password is not right")
    auth_service.clear_failed_attempts(user.email, client_ip)
    try:
        key = signing_keys.enroll(db, user.id, req.public_key, req.label, req.timestamp, req.signature)
    except signing_keys.KeyConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except signing_keys.KeyRefused as exc:
        raise HTTPException(400, str(exc)) from exc
    return signing_keys.view(key)


@app.delete("/api/security/signing-keys/{key_id}")
def revoke_signing_key(key_id: str, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Revoke one of the caller's enrolled keys. It is never active again."""
    key = signing_keys.revoke(db, user.id, key_id)
    if key is None:
        raise HTTPException(404, "Signing key not found")
    return signing_keys.view(key)


# --------------------------------------------------------------------------
# Server signing key history (Item 8)
# --------------------------------------------------------------------------
@app.get("/api/security/server-keys")
def server_signing_keys(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Return current and historical server signing key fingerprints with activation times."""
    keys = db.execute(
        select(models.ServerSigningKey).order_by(models.ServerSigningKey.activated_at.desc())
    ).scalars().all()
    return {
        "current_fingerprint": security_service.server_identity.fingerprint,
        "trusted_fingerprint": TRUSTED_SERVER_DSA_FINGERPRINT,
        "keys": [{
            "key_id": k.key_id,
            "algorithm": k.algorithm,
            "fingerprint": k.fingerprint,
            "status": k.status,
            "activated_at": k.activated_at.isoformat() if k.activated_at else None,
            "retired_at": k.retired_at.isoformat() if k.retired_at else None,
        } for k in keys],
    }


# --------------------------------------------------------------------------
# Kill switch admin endpoints (Item 6)
# --------------------------------------------------------------------------
def _is_admin(user: models.User) -> bool:
    """Operator privilege comes from a provisioned role, never from the email."""
    return (user.role or "user") in OPERATOR_ROLES


@app.post("/api/risk/kill-switch")
async def manage_kill_switch(
    body: schemas.KillSwitchRequest,
    user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Set or clear a trading kill switch.

    It refuses new orders, and holds open ones unfilled until it is cleared.
    Platform-wide (`global`) and per-asset switches halt trading for every
    user, so they are restricted to configured operators. A `user`-scoped
    switch is self-service: anyone may halt their OWN trading, but targeting
    another account is an operator action. A `deployment` switch halts the
    orders of one strategy deployment, for its user or an operator to set.
    Only an operator clears a halt that an operator set.
    """
    scope, identifier, enabled = body.scope, body.identifier, body.enabled
    switches = [scope]
    if scope == "user":
        if identifier is None:
            identifier = user.id
        if identifier != user.id and not _is_admin(user):
            raise HTTPException(403, "not permitted to set a kill switch for another user")
        if enabled and db.get(models.User, identifier) is None:
            raise HTTPException(404, "no such user")
        owner = identifier
    elif scope == "deployment":
        deployment = db.get(models.StrategyDeployment, identifier)
        if deployment is None or deployment.action != strategy_deployments.STARTED or (
                deployment.user_id != user.id and not _is_admin(user)):
            raise HTTPException(404, "no such deployment")
        owner = deployment.user_id
    elif not _is_admin(user):
        raise HTTPException(403, f"{scope} kill switches require operator privileges")
    halt = order_security.OPERATOR_HALTS.get(scope)
    if halt is not None and enabled and owner != user.id:
        switches = [halt]
    elif halt is not None and not enabled:
        if _is_admin(user):
            switches = [scope, halt]
        elif (await redis_store.is_kill_switch_active(_redis_client, halt, identifier) if _redis_client
              else (halt, identifier) in order_security._KILL_SWITCHES):
            raise HTTPException(403, "an operator set this halt, and only an operator can clear it")
    for switch in switches:
        if _redis_client:
            await order_security.set_kill_switch_async(_redis_client, switch, identifier, enabled)
        else:
            order_security.set_kill_switch(switch, identifier, enabled)
    action = "KILL_SWITCH_SET" if enabled else "KILL_SWITCH_CLEARED"
    security_service.write_audit_log(db, user.id, action, "risk", None,
                                      {"scope": scope, "identifier": identifier})
    return {"scope": scope, "identifier": identifier, "enabled": enabled}


@app.get("/api/risk/kill-switch")
async def list_kill_switches_endpoint(user: models.User = Depends(get_current_user),
                                      db: Session = Depends(get_db)):
    """List active kill switches.

    Non-operators see only switches that affect them: the global one, those
    for assets, and their own and their deployments'. The others disclose the
    ids of other accounts and of what those run. ``set_by`` says whose a
    switch is to clear: the `user`'s own, or an `operator`'s.
    """
    if _redis_client:
        switches = await redis_store.list_kill_switches(_redis_client)
    else:
        switches = [{"scope": s, "identifier": i} for s, i in order_security._KILL_SWITCHES]
    halted = {halt: scope for scope, halt in order_security.OPERATOR_HALTS.items()}
    switches = [{"scope": halted.get(s["scope"], s["scope"]), "identifier": s["identifier"],
                 "set_by": "user" if s["scope"] in order_security.OPERATOR_HALTS else "operator"} for s in switches]
    if not _is_admin(user):
        named = [s["identifier"] for s in switches if s["scope"] == "deployment"]
        theirs = {("user", user.id)} | {("deployment", i) for i in db.scalars(select(models.StrategyDeployment.id).where(
            models.StrategyDeployment.user_id == user.id, models.StrategyDeployment.id.in_(named)))}
        switches = [s for s in switches
                    if s["scope"] not in ("user", "deployment") or (s["scope"], s["identifier"]) in theirs]
    return {"kill_switches": switches}


# --------------------------------------------------------------------------
# Enterprise SDK / algorithm registry
# --------------------------------------------------------------------------
@app.get("/api/algorithms")
def algorithms():
    return pqc.ALGORITHM_REGISTRY


@app.get("/api/meta")
def meta():
    exchanges_with_status = {}
    for key, info in EXCHANGE_REGISTRY.items():
        exchanges_with_status[key] = {**info, "market_status": _market_status(key)}
    return {
        "product": "QuantumSentinel", "version": APP_VERSION,
        "fips_standards": ["FIPS 203 (ML-KEM-768)", "FIPS 204 (ML-DSA-65)"],
        "tracked_assets": signal_engine.TRACKED_ASSETS,
        "asset_exchange_map": signal_engine.ASSET_EXCHANGE_MAP,
        "exchanges": exchanges_with_status,
        "execution_venue": "internal_paper_broker",
        # Whether an order needs the signature of a key the user enrolled.
        "orders_need_client_signature": order_security.ENVIRONMENT == "production",
    }


@app.get("/api/exchanges")
def get_exchanges():
    """Return all supported exchanges with live market-hours status."""
    result = {}
    for key, info in EXCHANGE_REGISTRY.items():
        result[key] = {**info, "market_status": _market_status(key),
                       "asset_count": sum(1 for e in signal_engine.ASSET_EXCHANGE_MAP.values() if e == key)}
    return result


@app.get("/api/preferences")
def get_preferences(user: models.User = Depends(get_current_user)):
    """Return the user's regional preferences (exchanges + timezone)."""
    return {
        "preferred_exchanges": user.preferred_exchanges or ["US"],
        "user_timezone": user.user_timezone or "UTC",
        "watchlist": _user_watchlist(user),
    }


@app.put("/api/preferences")
def set_preferences(
    body: dict,
    user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Update the user's regional preferences."""
    db_user = db.get(models.User, user.id)
    if "preferred_exchanges" in body:
        exchanges = [str(e).upper() for e in body["preferred_exchanges"] if str(e).upper() in EXCHANGE_REGISTRY]
        if not exchanges:
            raise HTTPException(400, "At least one valid exchange must be selected")
        db_user.preferred_exchanges = exchanges
    if "user_timezone" in body:
        tz_val = str(body["user_timezone"])
        try:
            ZoneInfo(tz_val)  # validate
            db_user.user_timezone = tz_val
        except Exception:
            raise HTTPException(400, f"Invalid timezone: {tz_val}")
    db.commit()
    return {
        "preferred_exchanges": db_user.preferred_exchanges,
        "user_timezone": db_user.user_timezone,
    }


# --------------------------------------------------------------------------
# Frontend static hosting + SPA catch-all
# --------------------------------------------------------------------------
if FRONTEND_DIR.exists():
    # Serve static files with a custom response class that adds cache headers
    from fastapi.responses import HTMLResponse
    from starlette.staticfiles import StaticFiles as _StaticFiles

    class CachedStaticFiles(_StaticFiles):
        async def get_response(self, path, scope):
            response = await super().get_response(path, scope)
            # Cache CSS/JS for 24 hours in browser; revalidate in between
            if hasattr(response, "headers") and path.endswith((".css", ".js")):
                response.headers["Cache-Control"] = "public, max-age=86400, stale-while-revalidate=3600"
            return response

    app.mount("/assets", CachedStaticFiles(directory=str(FRONTEND_DIR)), name="assets")

    # Assets are cached for a day, so index.html names each one with a hash
    # of its content: a deploy that changes app.js (e.g. to follow an API
    # change) reaches every browser on its next page load, never a day late.
    _VERSIONED_ASSETS = ("styles.css", "vendor/three-global.js", "bg3d.js", "signing.js", "app.js")
    _index_cache: tuple = (None, "")

    def _index_html() -> str:
        global _index_cache
        files = [FRONTEND_DIR / "index.html"] + [FRONTEND_DIR / name for name in _VERSIONED_ASSETS]
        key = tuple(f.stat().st_mtime_ns if f.exists() else None for f in files)
        if _index_cache[0] != key:
            html = files[0].read_text(encoding="utf-8")
            for name, path in zip(_VERSIONED_ASSETS, files[1:]):
                if path.exists():
                    version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
                    html = html.replace(f'"/assets/{name}"', f'"/assets/{name}?v={version}"')
            _index_cache = (key, html)
        return _index_cache[1]

    def _index_response() -> HTMLResponse:
        return HTMLResponse(_index_html(), headers={"Cache-Control": "no-cache"})

    @app.get("/")
    def index():
        return _index_response()

    @app.get("/robots.txt", include_in_schema=False)
    def robots():
        robots_path = FRONTEND_DIR / "robots.txt"
        if robots_path.exists():
            return FileResponse(str(robots_path), media_type="text/plain")
        return PlainTextResponse("User-agent: *\nAllow: /\nDisallow: /api/\n")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        ico_path = FRONTEND_DIR / "favicon.ico"
        if ico_path.exists():
            return FileResponse(str(ico_path), media_type="image/x-icon")
        # HTTPException is already imported at the top of the module
        raise HTTPException(404, "Not found")

    @app.get("/{path:path}", include_in_schema=False)
    def spa_fallback(path: str):
        """SPA catch-all: any unknown route serves index.html so the frontend
        router handles navigation rather than returning a JSON 404.
        Excludes /api, /assets, /health, /metrics paths which are handled above."""
        excluded = ("api/", "assets/", "health/", "health", "metrics")
        if any(path.startswith(prefix) for prefix in excluded):
            raise HTTPException(404, "Not found")
        return _index_response()
