# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — shadow sessions: an approved strategy version run on a
new session, recording the orders it would place without placing any (R7-3b).

A ``shadow_session`` job (research_jobs.KINDS[KIND]) runs one session of one
started deployment (strategy_deployments.py) in the strategy-runtime tier:

* ``inputs`` (the kind's prepare step, in the runtime's worker) checks that
  the deployment still runs and reads what the job process needs: the
  version's frozen spec, the period and initial capital the deployment
  started with, and the book its last session ended with;
* ``shadow_session`` (the job process) takes a snapshot of the universe's
  prices up to the session ``as_of`` (market_data.session(until=as_of)),
  continues the stored book on the session's bar with the event engine, and
  reports the book it ends with and the orders it stages, which fill at the
  next session's close (fill model ``next_bar_close``), each with the live
  quote seen as the job ran, if any;
* ``finalize_job`` (the runtime's worker, in the transaction that stores the
  result) checks again that the deployment runs and that no other session
  was recorded meanwhile, then writes the session and its orders
  (shadow_sessions and shadow_orders, migration 0026), which the database
  stamps with its own clock and marks late past the deadline.

The kind reads past the dataset holdouts (research_jobs.JobKind.unsealed):
the newest bars are always inside one, and a shadow session judges nothing,
so the holdout keeps its use as a seal on research.

Sessions continue one book in date order. The first starts flat with the
deployment's initial capital on the bar of ``as_of``, with the bars of the
period before it as the strategy's history; each later one must act on the
session that follows the last one recorded, in the prices of every market
the universe trades in, and continues that session's book restated in the
new snapshot's units (event_simulator.restate_state). A session that cannot
run yet (its bar is not published, or an earlier session has not run) is
refused with 409, so that it can be queued again; one that can never run as
asked (already run, under a stopped deployment) is refused with 422.

Each session records the markets whose calendars judged its date and
deadline (``markets``), and the scheduler, which cannot read the datasets
that say where a universe trades, takes the next session from them. Before
the first session nothing records them, so a deployment's first job may
leave ``as_of`` out: it then reads a short snapshot only to learn the
markets (registered with its own), and acts on the newest session every one
of them shares whose bar is final, if that session's fill session has not
closed yet (``first_session``); a first session is never late on purpose.

Each session checks the close it acts on of every symbol against each
second source that covers the symbol's instrument type (SECOND_SOURCES:
Coinbase and Kraken for crypto pairs) and records what it found
(``provenance``, migration 0028): per symbol, the close it ran on, each
second source's close with the dataset that holds it or why there was none,
and a status: ``verified`` when every one of them was compared and agrees
within CROSS_CHECK_TOLERANCE_BP, ``disagree`` when one differs by more,
``single_source`` otherwise (no second source covers the symbol, or one
could not be compared). The second sources' snapshots are registered with
the session's own but never read into its prices, and a second source that
fails or is slow leaves its symbols single_source without failing the
session.

Every session carries the labels ``execution_environment`` SIMULATION and
``fill_model`` next_bar_close, and ``labels`` lists what else qualifies it
(LABELS). Nothing here can place an order: the runtime's database role holds
no privilege on any trading table.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import math

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models, schemas
from . import dataset_format, dataset_providers, dataset_store, market_data
from .research_tasks import TaskError, TaskOutput

log = logging.getLogger(__name__)

KIND = "shadow_session"
AUDIT_ACTION = "SHADOW_SESSION"
BARS_SCHEME = "qs-shadow-bars-sha256-v1"
QUOTE_SOURCE = "yahoo_quote"
# How Yahoo dates an FX bar is not settled (market_calendars.run_window), so
# the deadline of an FX session is not known yet.
REFUSED_FAMILIES = frozenset({"FX_SPOT_EOD"})
# How far back a deployment's first session looks for a session every market
# of its universe shares (a calendar that cannot answer finds none).
FIRST_SESSION_LOOKBACK_DAYS = 14
# The window a first session reads only to learn where its universe trades.
FIRST_SESSION_PROBE_PERIOD = "1mo"

# What qualifies a session beyond its environment and fill model:
SINGLE_SOURCE = "single_source"        # a symbol's close is not confirmed by every second source (provenance)
SOURCES_DISAGREE = "sources_disagree"  # a second source's close differs from it by more than the tolerance
CURRENCY_MIXED = "currency_mixed"      # its universe is quoted in more than one currency
BARS_UNCHECKED = "bars_unchecked"      # some bars it read were not checked against a calendar
BAR_GAPS = "bar_gaps"                  # a symbol has no bar on a session of its market in the window
NO_QUOTE = "no_quote"                  # an order it stages has no live quote
LABELS = frozenset({SINGLE_SOURCE, SOURCES_DISAGREE, CURRENCY_MIXED, BARS_UNCHECKED, BAR_GAPS, NO_QUOTE})

# Where a session's closes came from (``provenance``, migration 0028).
PROVENANCE_SCHEME = "qs-shadow-provenance-v1"
PRIMARY_SOURCE = "yahoo"  # the provider a session's prices are read from (market_data.default_provider)
# The providers each instrument type's closes are checked against, in the
# order a symbol's checks list them; a type with none stays single_source.
SECOND_SOURCES = {"crypto": (dataset_providers.CoinbaseProvider, dataset_providers.KrakenProvider)}
# The most two closes may differ by and still confirm each other, in basis
# points. Over 289 days for six pairs (dataset_providers), Coinbase's closes
# were within 54 bp of Yahoo's and Kraken's within 53 bp (Kraken's within
# 19 bp of Coinbase's), so this leaves room for venues that close a little
# apart; it cannot tell a bar from the next day's on a day the price moved
# less than this.
CROSS_CHECK_TOLERANCE_BP = 100.0
VERIFIED, DISAGREE, UNCONFIRMED = "verified", "disagree", "single_source"


class ShadowRunError(ValueError):
    """A shadow session that cannot be queued."""


def _latest(db: Session, deployment_id: str) -> models.ShadowSession | None:
    """The deployment's last recorded session, if any."""
    return db.execute(select(models.ShadowSession).where(models.ShadowSession.deployment_id == deployment_id)
                      .order_by(models.ShadowSession.seq.desc()).limit(1)).scalar_one_or_none()


def queue(db: Session, deployment_id: str, as_of: dt.date | None) -> models.ResearchJob:
    """Queue the session ``as_of`` of a started deployment, for its owner; a
    queued or running job for the same session is returned instead. ``None``
    queues the deployment's first session, on a date the runtime picks."""
    from . import research_jobs, strategy_deployments

    try:
        params = schemas.ShadowSessionJob(deployment_id=deployment_id, as_of=as_of).model_dump(mode="json")
    except ValueError as exc:
        raise ShadowRunError(str(exc)) from exc
    deployment = db.get(models.StrategyDeployment, params["deployment_id"])
    if deployment is None or deployment.action != strategy_deployments.STARTED:
        db.rollback()
        raise ShadowRunError("Deployment not found")
    running = strategy_deployments.is_running(db, deployment)
    user_id = deployment.user_id
    db.rollback()
    if not running:
        raise ShadowRunError(f"The deployment of {deployment.strategy_version_id} has been stopped")
    return research_jobs.enqueue(db, user_id, KIND, params, same_as=("deployment_id", "as_of"))


# --------------------------------------------------------------------------
# The shadow_session job (research_jobs.KINDS[KIND]), run by the runtime
# --------------------------------------------------------------------------

def _running_deployment(db: Session, job: models.ResearchJob,
                        req: schemas.ShadowSessionJob) -> models.StrategyDeployment:
    """The job's deployment, checked to run still, under the version's lock
    (strategy_deployments.is_running) until the caller's transaction ends."""
    from . import strategy_deployments

    deployment = db.get(models.StrategyDeployment, req.deployment_id)
    if (deployment is None or deployment.user_id != job.user_id
            or deployment.action != strategy_deployments.STARTED):
        raise TaskError(404, "Deployment not found")
    if not strategy_deployments.is_running(db, deployment):
        raise TaskError(422, f"The deployment of {deployment.strategy_version_id} has been stopped")
    return deployment


def inputs(db: Session, job: models.ResearchJob) -> dict:
    """The kind's prepare step, in the runtime's worker: what the job
    process is given, read from the database (it has none)."""
    from . import strategy_registry, strategy_spec

    req = schemas.ShadowSessionJob.model_validate(job.params_json)
    deployment = _running_deployment(db, job, req)
    version_id = deployment.strategy_version_id
    if deployment.period is None or deployment.initial_capital is None:
        raise TaskError(422, f"{version_id} was started before a start recorded the period and initial capital "
                             "its sessions run with; stop it and start it again")
    version = db.get(models.StrategyVersion, version_id)
    if version is None:
        log.error("shadow session %s: deployment %s names no stored version", job.id, deployment.id)
        raise TaskError(500, "The deployment's strategy version could not be read")
    try:
        spec = strategy_registry.spec_of(version)
    except strategy_registry.StrategyRegistryError as exc:
        raise TaskError(422, str(exc)) from exc
    if spec.universe.family in REFUSED_FAMILIES:
        raise TaskError(422, f"Shadow sessions of {spec.universe.family} strategies are not supported yet")
    previous = _latest(db, deployment.id)
    if previous is not None and req.as_of is None:
        raise TaskError(422, "Only a deployment's first session can be queued without its date; this one has run "
                             f"the session of {previous.as_of.isoformat()}")
    if previous is not None and req.as_of <= previous.as_of:
        raise TaskError(422, f"The deployment has already run the session of {previous.as_of.isoformat()}, "
                             f"which is not before {req.as_of.isoformat()}")
    return {"deployment_id": deployment.id, "strategy_version_id": version_id,
            "spec": json.loads(strategy_spec.canonical(spec)),
            "period": deployment.period, "initial_capital": deployment.initial_capital,
            "previous": None if previous is None else {"seq": previous.seq, "as_of": previous.as_of.isoformat(),
                                                       "end_state": previous.end_state}}


def bars_sha256(dates: list[str], closes: dict[str, list[float]]) -> str:
    """The id of the closes a session ran on: the SHA-256 of their canonical
    JSON, symbols in the universe's order."""
    payload = {"scheme": BARS_SCHEME, "dates": dates, "closes": [[t, c] for t, c in closes.items()]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _markets(tickers: list[str], instruments: dict) -> list[str]:
    """The markets the universe trades in, sorted (market_calendars.market_for)."""
    from . import market_calendars

    markets = set()
    for ticker in tickers:
        info = instruments.get(ticker)
        market = market_calendars.market_for(info["instrument_type"], info["exchange"]) if info else None
        if market is None:
            raise TaskError(422, f"No market calendar covers {ticker}, so its sessions cannot be known")
        markets.add(market)
    return sorted(markets)


def _deadline(tickers: list[str], instruments: dict, as_of: dt.date) -> tuple[dt.datetime, list[str]]:
    """The earliest close of the session after ``as_of`` over the markets
    the universe trades in (market_calendars.run_window), and the markets."""
    from . import market_calendars

    markets = _markets(tickers, instruments)
    closes = []
    for market in markets:
        window = market_calendars.calendar(market).run_window(as_of)
        if window is None:
            raise TaskError(422, f"{as_of.isoformat()} is not a known {market} session followed by a known one")
        closes.append(window[1])
    return min(closes), markets


def first_session(markets: list[str], now: dt.datetime) -> dt.date:
    """The session a deployment's first session acts on: the newest that every
    one of ``markets`` holds and whose bar is final in all of them by ``now``
    (local midnight after it has passed: market_calendars.run_window).
    Refused with 409 while that session's fill session has already closed, so
    that the first session is not late from the start, and when no such
    session is known in the FIRST_SESSION_LOOKBACK_DAYS before ``now`` (a
    calendar that cannot answer); either can change as time passes."""
    from . import market_calendars

    calendars = [market_calendars.calendar(market) for market in markets]
    day = now.astimezone(dt.timezone.utc).date()
    for _ in range(FIRST_SESSION_LOOKBACK_DAYS + 1):
        windows = [c.run_window(day) for c in calendars]
        if all(w is not None for w in windows) and max(w[0] for w in windows) <= now:
            if min(w[1] for w in windows) <= now:
                raise TaskError(409, f"The newest session every market shares, {day.isoformat()}, fills at a "
                                     "close that has passed; the first session waits for the next one")
            return day
        day -= dt.timedelta(days=1)
    raise TaskError(409, f"No session that every market ({', '.join(markets)}) shares is known in the "
                         f"{FIRST_SESSION_LOOKBACK_DAYS} days before {now.date().isoformat()}")


def _first_as_of(tickers: list[str]) -> tuple[dt.date, list[str], list[dict]]:
    """The date of a deployment's first session (``first_session``), the
    markets it was judged by, and the snapshots read to learn them: a short
    window is read only to learn where the universe trades, and the session
    then reads its own, cut at that date."""
    with market_data.session(None) as data:
        market_data.download(tickers, FIRST_SESSION_PROBE_PERIOD)
        try:
            instruments = data.instruments()
        except market_data.MarketDataError as exc:
            raise TaskError(422, str(exc)) from exc
    markets = _markets(tickers, instruments)
    return first_session(markets, market_data.utcnow()), markets, data.snapshots


def _deadline_of(markets, as_of: dt.date) -> dt.datetime | None:
    """The deadline ``_deadline`` gives a session on ``as_of`` in ``markets``,
    or None if they are not known markets, sorted, holding it as a session."""
    from . import market_calendars

    if (not isinstance(markets, list) or not markets or markets != sorted(set(markets))
            or not all(isinstance(m, str) and m in market_calendars.MARKETS for m in markets)):
        return None
    windows = [market_calendars.calendar(m).run_window(as_of) for m in markets]
    return None if any(w is None for w in windows) else min(w[1] for w in windows)


def _positive(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _diff_bp(close: float, primary: float) -> float:
    """How far a second source's close is from the one a session ran on, in basis points."""
    return abs(close / primary - 1.0) * 1e4


def _status(checks: list[dict]) -> str:
    """A symbol's status from its checks: disagree if a compared close
    differs by more than the tolerance; verified if there are checks and
    every one was compared and agrees; single_source otherwise (no check, or
    one could not be compared). So one source confirming a close does not
    verify it while another could not check it."""
    compared = [check for check in checks if "agrees" in check]
    if any(not check["agrees"] for check in compared):
        return DISAGREE
    return VERIFIED if checks and len(compared) == len(checks) else UNCONFIRMED


def _closes_on(sources, as_of: dt.date) -> dict[str, tuple[str, float, str | None]]:
    """Each symbol's bar of ``as_of`` in ``sources``, (dataset id, Dataset)
    pairs: {symbol: (dataset id, close, quote currency)}."""
    found: dict[str, tuple[str, float, str | None]] = {}
    for dataset_id, dataset in sources:
        listed = dataset.table("instruments").columns
        currency = dict(zip(listed["symbol"].tolist(), listed["currency"].tolist()))
        bars = dataset.table("bars").columns
        for symbol, day, close in zip(bars["symbol"].tolist(), bars["session_date"].tolist(), bars["close"].tolist()):
            if day == as_of:
                found[symbol] = (dataset_id, float(close), currency.get(symbol))
    return found


def _cross_check(data: market_data.MarketData, tickers: list[str], instruments: dict, as_of: dt.date,
                 closes: dict[str, float]) -> dict:
    """Each symbol's close on ``as_of`` (``closes``) checked against each of
    its instrument type's second sources (SECOND_SOURCES), the session's
    ``provenance``: one check per source, in that order. Each source's
    snapshot covers ``as_of`` alone; it is stored and registered with the
    session's (MarketData.cross_check). A provider that fails, or has no bar
    of ``as_of`` for a symbol, says why in the symbol's check, which leaves
    it single_source."""
    checks: dict[tuple[type, str], dict] = {}
    groups: dict[type, list[str]] = {}
    for ticker in tickers:
        for provider_type in SECOND_SOURCES.get(instruments[ticker]["instrument_type"], ()):
            groups.setdefault(provider_type, []).append(ticker)
    for provider_type, symbols in groups.items():
        provider = provider_type()
        request = dataset_providers.SnapshotRequest(tuple(symbols), as_of, as_of + dt.timedelta(days=1))
        try:
            sources, unavailable = data.cross_check(provider, request)
        except dataset_providers.ProviderError as exc:
            sources, unavailable = [], {ticker: str(exc) for ticker in symbols}
        found = _closes_on(sources, as_of)
        for ticker in symbols:
            check = {"source": provider.name}
            if ticker not in found:
                check["reason"] = unavailable.get(ticker) or f"no bar of {as_of.isoformat()}"
            elif found[ticker][2] != instruments[ticker]["currency"]:
                check["reason"] = f"quoted in {found[ticker][2]}, not {instruments[ticker]['currency']}"
            elif not _positive(closes[ticker]):
                check["reason"] = "no positive close to compare with"
            else:
                dataset_id, close, _ = found[ticker]
                diff = _diff_bp(close, closes[ticker])
                check.update(dataset_id=dataset_id, close=close, diff_bp=diff,
                             agrees=diff <= CROSS_CHECK_TOLERANCE_BP)
            checks[(provider_type, ticker)] = check
    entries = []
    for ticker in tickers:
        found_checks = [checks[(provider_type, ticker)]
                        for provider_type in SECOND_SOURCES.get(instruments[ticker]["instrument_type"], ())]
        entries.append({"symbol": ticker, "close": closes[ticker], "status": _status(found_checks),
                        "checks": found_checks})
    return {"scheme": PROVENANCE_SCHEME, "primary": PRIMARY_SOURCE, "tolerance_bp": CROSS_CHECK_TOLERANCE_BP,
            "symbols": entries}


def _provenance_labels(provenance: dict) -> set[str]:
    """The labels a session's provenance gives it."""
    statuses = {entry["status"] for entry in provenance["symbols"]}
    labels = set()
    if statuses != {VERIFIED}:
        labels.add(SINGLE_SOURCE)
    if DISAGREE in statuses:
        labels.add(SOURCES_DISAGREE)
    return labels


def _intents(end_state: dict, allow_short: bool) -> list[tuple[str, float]]:
    """The orders an end state stages, netted per symbol (in the order first
    staged), as far as their fill is known now: a long-only strategy's sell
    is cut to the position held, as the engine cuts its fill (no new short),
    so a cross down from a flat book intends nothing. Those that come to
    nothing are left out. The end state keeps the engine's own orders, which
    the next session fills."""
    net: dict[str, float] = {}
    for ticker, quantity in end_state["orders"]:
        net[ticker] = net.get(ticker, 0.0) + quantity
    held = {ticker: quantity for ticker, quantity in end_state["positions"]}
    intents = []
    for ticker, quantity in net.items():
        if not allow_short:
            quantity = max(quantity, -max(held.get(ticker, 0.0), 0.0))
        if abs(quantity) > 1e-6:  # the engine's own fill threshold
            intents.append((ticker, quantity))
    return intents


def shadow_session(params: dict, prepared: dict) -> TaskOutput:
    """Run one session of a deployment (module docstring), in the job
    process. ``prepared`` is what ``inputs`` read."""
    from . import event_simulator, live_quotes, strategy_spec
    from .research_tasks import _strategy_panel

    req = schemas.ShadowSessionJob.model_validate(params)
    if prepared.get("deployment_id") != req.deployment_id:
        raise TaskError(500, "The shadow session was given another deployment than the one it names")
    if market_data.active_holdouts():
        raise TaskError(500, "The shadow session was given holdouts to apply")
    spec = strategy_spec.parse(prepared["spec"])
    if strategy_spec.version_id(spec) != prepared["strategy_version_id"]:
        raise TaskError(500, "The shadow session was given another strategy than its deployment's")
    compiled = strategy_spec.compile_spec(spec)
    tickers = list(compiled.tickers)
    previous = prepared.get("previous")
    if req.as_of is None and previous is not None:
        raise TaskError(500, "The shadow session was given a book to continue without its date")
    probe = None
    if req.as_of is None:
        as_of, probe_markets, probe = _first_as_of(tickers)
    else:
        as_of = req.as_of
    with market_data.session(None, until=as_of) as data:
        panel = _strategy_panel(tickers, prepared["period"])
        for ticker in tickers:
            checks = data.checks.get(ticker)
            if checks is not None and as_of in checks.closed_day_bars:
                raise TaskError(422, f"{ticker} has a bar on {as_of.isoformat()}, a day its market was closed")
            if checks is not None and as_of in checks.unknown_day_bars:
                raise TaskError(422, f"No calendar can tell whether {as_of.isoformat()} was a session for {ticker}")
        try:
            instruments = data.instruments()
        except market_data.MarketDataError as exc:
            raise TaskError(422, str(exc)) from exc
        # Before waiting for the bar: a day that is not a known session of
        # every market the universe trades in (a weekend, one market's
        # holiday) never gets one, since the panel keeps only the sessions
        # where every symbol has a price, so it is refused for good.
        deadline, markets = _deadline(tickers, instruments, as_of)
        if probe is not None and markets != probe_markets:
            raise TaskError(409, "The universe's markets changed between two reads of its prices; run it again")
        dates = panel.date_strings()
        if dates[-1] != as_of.isoformat():
            raise TaskError(409, f"The prices of {as_of.isoformat()} are not all published yet")
        # The panel's last session is as_of (just checked), so these are the closes of as_of.
        provenance = _cross_check(data, tickers, instruments, as_of,
                                  {t: float(panel.close[t].to_numpy(dtype=float)[-1]) for t in tickers})
        record = data.record()
    if probe is not None:
        # Registered with the session's own (dataset_registry.record_market_data), so a recorded session
        # accounts for every read it made. A refused one registers none (research_jobs.complete).
        record["snapshots"] = [*probe, *record["snapshots"]]
    closes = {t: [float(c) for c in panel.close[t].to_numpy(dtype=float)] for t in tickers}
    last = len(dates) - 1
    start_state = None
    if previous is not None:
        before = dates[last - 1]
        if before > previous["as_of"]:
            day = dt.date.fromisoformat(before)
            if any(day in checks.closed_day_bars or day in checks.unknown_day_bars for checks in data.checks.values()):
                # It can never run (the check above), so waiting for it would stall the deployment for good.
                raise TaskError(422, f"The prices hold a bar on {before}, which is not known to be a session of "
                                     f"their market, between the deployment's last session and {as_of.isoformat()}")
            raise TaskError(409, f"The session of {before} comes before {as_of.isoformat()} and has not run; "
                                 "it must run first")
        if before < previous["as_of"]:
            raise TaskError(409, f"The prices of {previous['as_of']}, the deployment's last session, are not all "
                                 "in today's data")
        try:
            start_state = event_simulator.restate_state(previous["end_state"],
                                                        {t: closes[t][last - 1] for t in tickers})
        except ValueError as exc:
            log.error("shadow session of %s on %s: the stored book could not be restated: %s",
                      req.deployment_id, as_of, exc)
            raise TaskError(500, "The deployment's last book could not be continued") from exc
    try:
        run = compiled.run({t: panel.close[t].to_numpy(dtype=float) for t in tickers},
                           float(prepared["initial_capital"]), start_bar=last, start_state=start_state,
                           end_state=True)
    except strategy_spec.StrategySpecError as exc:
        raise TaskError(422, str(exc)) from exc
    end_state = run["end_state"]
    orders = []
    for ticker, quantity in sorted(_intents(end_state, spec.allow_short)):
        quote = live_quotes.live_quote(ticker)
        orders.append({"symbol": ticker, "quantity": quantity, "reference_close": closes[ticker][last],
                       "quote": None if quote is None else {
                           "price": quote[0], "source": QUOTE_SOURCE,
                           "at": dt.datetime.fromtimestamp(quote[1], dt.timezone.utc).isoformat()}})
    labels = _provenance_labels(provenance)
    if len({instruments[t]["currency"] for t in tickers}) > 1:
        labels.add(CURRENCY_MIXED)
    if any(t not in data.checks or not data.checks[t].checked for t in tickers):
        labels.add(BARS_UNCHECKED)
    if any(t in data.checks and data.checks[t].gaps for t in tickers):
        labels.add(BAR_GAPS)
    if any(o["quote"] is None for o in orders):
        labels.add(NO_QUOTE)
    result = {"deployment_id": req.deployment_id, "strategy_version_id": prepared["strategy_version_id"],
              "as_of": as_of.isoformat(), "previous_as_of": previous["as_of"] if previous else None,
              "engine_version": event_simulator.ENGINE_VERSION, "end_state": end_state,
              "bars_sha256": bars_sha256(dates, closes), "deadline_at": deadline.isoformat(),
              "markets": markets, "labels": sorted(labels), "orders": orders, "provenance": provenance,
              "sessions": {"first": dates[0], "last": dates[-1], "count": len(dates)},
              "market_data": record}
    audit = {"deployment_id": req.deployment_id, "strategy_version_id": prepared["strategy_version_id"],
             "as_of": as_of.isoformat(), "orders": len(orders)}
    return TaskOutput(result, audit)


# The worker checks a market-data kind's target reads in a market-data session.
shadow_session.uses_market_data = True


def _universe(db: Session, deployment: models.StrategyDeployment) -> list[str]:
    """The symbols a deployment's version trades, in the order its sessions list them."""
    from . import strategy_registry, strategy_spec

    version = db.get(models.StrategyVersion, deployment.strategy_version_id)
    return list(strategy_spec.compile_spec(strategy_registry.spec_of(version)).tickers)


def _provenance_ok(db: Session, user_id: str, provenance, tickers: list[str], as_of: dt.date, labels: list[str],
                   orders: list[dict]) -> bool:
    """Whether a job process's ``provenance`` holds together: one entry per
    symbol of the universe, in its order; each entry's checks either none or
    one per provider of an instrument type's SECOND_SOURCES, in that order;
    each check either compared (its dataset one the owner holds from that
    provider, read back here to hold that very close for the symbol on
    ``as_of``, its difference recomputed, its agreement held to the
    tolerance) or explained; each status the one its checks give; the
    labels single_source and sources_disagree exactly as the statuses give
    them; and each order sized at its symbol's close.

    So a verified or disagree status rests on bars the runtime read back,
    from every second source of the set, not the ones a job process chose
    to cite. A check that explains why nothing was compared is taken on the
    job process's word: it does the fetching, so it can always leave a
    symbol single_source, never make one verified. The close a symbol ran
    on is the job process's, as its orders and end state are."""
    if not (isinstance(provenance, dict) and set(provenance) == {"scheme", "primary", "tolerance_bp", "symbols"}
            and provenance["scheme"] == PROVENANCE_SCHEME and provenance["primary"] == PRIMARY_SOURCE
            and provenance["tolerance_bp"] == CROSS_CHECK_TOLERANCE_BP and isinstance(provenance["symbols"], list)):
        return False
    entries = provenance["symbols"]
    if not all(isinstance(e, dict) and set(e) == {"symbol", "close", "status", "checks"} for e in entries):
        return False
    if [e["symbol"] for e in entries] != tickers:
        return False
    source_sets = {()} | {tuple(provider.name for provider in providers) for providers in SECOND_SOURCES.values()}
    datasets: dict[str, str] = {}
    for entry in entries:
        if not (_positive(entry["close"]) and isinstance(entry["checks"], list)
                and all(isinstance(check, dict) for check in entry["checks"])
                and tuple(check.get("source") for check in entry["checks"]) in source_sets):
            return False
        for check in entry["checks"]:
            if set(check) == {"source", "reason"}:
                if not (isinstance(check["reason"], str) and check["reason"]):
                    return False
            elif set(check) == {"source", "dataset_id", "close", "diff_bp", "agrees"}:
                if not (isinstance(check["dataset_id"], str) and _positive(check["close"])
                        and isinstance(check["agrees"], bool) and isinstance(check["diff_bp"], float)
                        and math.isclose(check["diff_bp"], _diff_bp(check["close"], entry["close"]),
                                         rel_tol=1e-12, abs_tol=1e-12)
                        and check["agrees"] == (check["diff_bp"] <= CROSS_CHECK_TOLERANCE_BP)
                        and datasets.setdefault(check["dataset_id"], check["source"]) == check["source"]):
                    return False
            else:
                return False
        if entry["status"] != _status(entry["checks"]):
            return False
    if {SINGLE_SOURCE, SOURCES_DISAGREE} & set(labels) != _provenance_labels(provenance):
        return False
    closes = {entry["symbol"]: entry["close"] for entry in entries}
    if any(order["reference_close"] != closes.get(order["symbol"]) for order in orders):
        return False
    held = dict(db.execute(
        select(models.DatasetVersion.dataset_id, models.DatasetVersion.provider)
        .join(models.UserDataset, models.UserDataset.dataset_id == models.DatasetVersion.dataset_id)
        .where(models.UserDataset.user_id == user_id, models.DatasetVersion.dataset_id.in_(list(datasets)))).all())
    if held != datasets:
        return False
    # Read back, as dataset_registry._register_snapshot reads every blob a job process stored.
    from ..config import DATASET_ROOT
    store = dataset_store.DatasetStore(DATASET_ROOT)
    try:
        found = {dataset_id: _closes_on([(dataset_id, store.get(dataset_id))], as_of) for dataset_id in datasets}
    except (dataset_format.DatasetError, dataset_format.DatasetIntegrityError) as exc:
        log.error("shadow provenance: a cited dataset could not be read back: %s", exc)
        return False
    return all(found[check["dataset_id"]].get(entry["symbol"], (None, None))[1] == check["close"]
               for entry in entries for check in entry["checks"] if "dataset_id" in check)


def finalize_job(db: Session, job: models.ResearchJob, result: dict, audit: dict):
    """Record the session the job process ran, with its orders, if its
    deployment still runs and nothing was recorded for it meanwhile."""
    from . import event_simulator

    # Read now: a failed flush leaves the transaction unable to load an
    # expired attribute, and the worker's commits expire the job.
    job_id = job.id
    req = schemas.ShadowSessionJob.model_validate(job.params_json)
    deployment = _running_deployment(db, job, req)
    previous = _latest(db, deployment.id)
    try:
        orders = list(result["orders"])
        labels = sorted(result["labels"])
        deadline = dt.datetime.fromisoformat(result["deadline_at"])
        as_of = dt.date.fromisoformat(result["as_of"])
        markets = result["markets"]
        # A first session (no as_of asked) picked its date, and continued no book.
        ok = (result["deployment_id"] == deployment.id and result["as_of"] == as_of.isoformat()
              and (as_of == req.as_of if req.as_of is not None else result["previous_as_of"] is None)
              and result["strategy_version_id"] == deployment.strategy_version_id
              and result["engine_version"] == event_simulator.ENGINE_VERSION
              and isinstance(result["end_state"], dict) and set(labels) <= LABELS
              and _deadline_of(markets, as_of) == deadline  # aware, so never equal to a naive one
              and isinstance(result["bars_sha256"], str)
              and all(isinstance(o, dict) for o in orders)
              and _provenance_ok(db, deployment.user_id, result["provenance"], _universe(db, deployment), as_of,
                                 labels, orders))
    except (KeyError, TypeError, ValueError) as exc:
        log.error("shadow session %s: malformed result: %s", job_id, exc)
        ok = False
    if not ok:
        log.error("shadow session %s: the job process's result was refused", job_id)
        raise TaskError(500, "The shadow session could not be recorded")
    if (previous.as_of.isoformat() if previous else None) != result["previous_as_of"]:
        raise TaskError(409, "Another session of the deployment was recorded while this one ran; run it again")
    session = models.ShadowSession(
        deployment_id=deployment.id, user_id=deployment.user_id, strategy_version_id=deployment.strategy_version_id,
        deployment_action=deployment.action, seq=previous.seq + 1 if previous else 1,
        follows=previous.seq if previous else None, as_of=as_of,
        previous_as_of=previous.as_of if previous else None, engine_version=result["engine_version"],
        end_state=result["end_state"], dataset_ids=list(result["market_data"]["datasets"]),
        bars_sha256=result["bars_sha256"], job_id=job_id, deadline_at=deadline, markets=markets, labels=labels,
        provenance=result["provenance"])
    try:
        db.add(session)
        db.flush()
        for order in orders:
            quote = order.get("quote")
            db.add(models.ShadowOrder(
                deployment_id=deployment.id, as_of=as_of, symbol=order["symbol"], quantity=order["quantity"],
                reference_close=order["reference_close"], quote_price=quote["price"] if quote else None,
                quote_at=dt.datetime.fromisoformat(quote["at"]) if quote else None,
                quote_source=quote["source"] if quote else None))
        db.flush()
    except IntegrityError as exc:
        log.error("shadow session %s: refused by the database: %s", job_id, exc.orig)
        raise TaskError(409, "The shadow session could not be recorded; run it again") from exc
    except (KeyError, TypeError, ValueError) as exc:
        log.error("shadow session %s: malformed order: %s", job_id, exc)
        raise TaskError(500, "The shadow session could not be recorded") from exc
    db.refresh(session, ["late", "created_at"])
    summary = {"shadow_session": session.id, "deployment_id": deployment.id,
               "strategy_version_id": deployment.strategy_version_id, "seq": session.seq,
               "as_of": as_of.isoformat(), "previous_as_of": result["previous_as_of"],
               "deadline_at": deadline.isoformat(), "markets": markets, "late": session.late, "labels": labels,
               "orders": [{k: o[k] for k in ("symbol", "quantity", "reference_close", "quote")} for o in orders],
               "equity": result["end_state"].get("equity"), "cash": result["end_state"].get("cash"),
               "provenance": result["provenance"], "market_data": result["market_data"]}
    return summary, ("shadow_session", session.id), {**audit, "seq": session.seq, "late": session.late}
