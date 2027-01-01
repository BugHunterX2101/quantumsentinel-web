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
run yet (its bar is not published, an earlier session has not run, or the
provider gives no prices of some symbol now: an outage, a rate limit) is
refused with 409, so that it can be queued again; one that can never run as
asked (already run, under a stopped deployment) is refused with 422. A 422
because the version itself cannot run (its spec does not load, its family is
not supported, the prices place a symbol on an exchange no calendar covers)
carries RUN_ERROR, on which the scheduler demotes the deployment at once
(decision 7).

Before a session continues a book, the job process runs the session that
left it again, from what that one recorded (``_replay``): its datasets, read
back, the closes it took from the quote API or carried, and the book it
continued itself. The prices must give the same ``bars_sha256``, and the
engine the same book and orders; if not, something else than the record made
the book (a release that reads prices or runs a spec another way, a job
process that misreported, a changed row), and the session is refused with
422 and NOT_REPRODUCIBLE, on which the scheduler demotes the deployment as
well. A dataset that cannot be read back now refuses the session with 500
instead, so that it is queued again. A session another engine version
recorded is not run again: that is a trigger of its own.

It then compares the final closes that session ran on with its own
snapshot's closes of the same days (``_restated``). The snapshots' units
differ by a split or a dividend since, which scales every earlier close of a
symbol alike; a close that moved by more than RESTATED_TOLERANCE_BP beyond
that has been restated by the history API, so the orders already recorded
rest on a price it no longer gives. The session then waits (409) until
FALLBACK_LEAD ahead of its deadline, since a later read may give the close
again, and after that it is refused with 422 and BAR_RESTATED, on which the
scheduler demotes the deployment too. A provisional close is not a final
one: replacing it is recorded (below), never a trigger.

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

When the history API has not published a symbol's close of ``as_of``, the
session may take it from Yahoo's quote API (the fallback, R7-3c-3): the
quote's previous close, which is the close of ``as_of`` once the next
session has opened and traded (live_quotes.SessionQuote). It is taken only
within FALLBACK_LEAD of the session's deadline, so that the history API has
the first chance, for a symbol whose history reaches the session before
``as_of`` (or whose close of it is carried, below), and only when the
quote's trading period is the next session of the symbol's market, that
session has opened, and the quote's last trade is from it
(``_quote_unusable``); otherwise the session waits (409). Each close so
taken is stored and registered as a one-bar dataset of provider
``yahoo_quote`` (dataset_providers.YahooQuoteCloses) that the symbol's
provenance names, with status ``provisional``, and it is checked against the
second sources as any close is. The next session, whose snapshot holds the
history API's close of that day, records each provisional close it replaces
(``replaced``: the history dataset, its close and the difference), and a
replacement is recorded, not a trigger (design decision 7). It continues the
book restated in its snapshot's units, but a provisional close is not a bar
of the earlier snapshot: restated by it, a holding would be scaled by the
revision to keep its provisional value. So the fallback also records the
last close the history API has published for the symbol (``anchor``: the
session before's, unless that one is carried), a final bar in both
snapshots, and the next session restates that holding by the change of that
close alone (``_restatable``): the revision moves the book's value at the
next session's first bar, as a price move does, never its share count. An
order filled at a provisional close stays filled at it; ``replaced`` gives
the difference.

If the history API never publishes the day (Yahoo leaves sessions out for
good: VOD.L's of 2026-07-30 and HSBA.L's of 2026-04-13 were still missing on
2026-12-18), the provisional close is carried forward (``_carry``). The next
session waits for the history API until FALLBACK_LEAD ahead of its own
deadline, as the fallback does; then it splices the close into its prices,
read back from the quote API's dataset that holds it and restated into its
snapshot's units by the change of its anchor's close, so the book continues
on the close it was marked at, and the strategy sees the prices the earlier
session acted on. Each later session whose snapshot still lacks the day
carries it again, at once, until the history API publishes it (``replaced``
then records it, in the session that first reads it) or the day, or the
anchor, leaves the period's window (``_restatable_from``). A session that
carries one says so (``carried``: the day, the quote API's close and its
dataset, the anchor and the close as spliced) and is labelled
``provisional_carried``, and ``bar_gaps`` for the gap in the history. A
session that got no close from either API has nothing to carry: it is missed
(design decision 7), and the deployment waits.

Each session records what the engine measured on its bar (``risk``,
migration 0030): the largest single position as a share of equity, valued at
the bar's close both before and after its fills, and whether equity was zero
or below at either point. Validation's risk gate measures the same two over a
backtest (event_simulator's ``risk_metrics``). The measure before the fills
cannot be had from the books, whose shares are counted in each session's own
units. The scheduler holds the deployment to its version's declared limits
from them and from the books' equity (decision 7).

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
import statistics
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models, schemas
from . import dataset_format, dataset_providers, dataset_store, market_data
from .research_tasks import BAR_RESTATED, NOT_REPRODUCIBLE, RUN_ERROR, TaskError, TaskOutput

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
PROVISIONAL_CLOSE = "provisional_close"      # a close it ran on came from the quote API (the fallback)
PROVISIONAL_REVISED = "provisional_revised"  # a provisional close it replaced differs from the history
#                                              API's by more than CROSS_CHECK_TOLERANCE_BP
PROVISIONAL_CARRIED = "provisional_carried"  # its prices hold an earlier session's provisional close
#                                              that the history API has not published (``carried``)
LABELS = frozenset({SINGLE_SOURCE, SOURCES_DISAGREE, CURRENCY_MIXED, BARS_UNCHECKED, BAR_GAPS, NO_QUOTE,
                    PROVISIONAL_CLOSE, PROVISIONAL_REVISED, PROVISIONAL_CARRIED})

# Where a session's closes came from (``provenance``, migration 0028).
# v2 (R7-3c-3): each symbol's ``fallback`` and the session's ``replaced``.
# v3 (R7-4a): the session's ``carried``.
# v4 (R7-B7): each symbol's ``instrument``.
PROVENANCE_SCHEME = "qs-shadow-provenance-v4"
# The schemes whose provisional closes a later session continues (``_pending``).
_PENDING_SCHEMES = frozenset({"qs-shadow-provenance-v2", "qs-shadow-provenance-v3", PROVENANCE_SCHEME})
PRIMARY_SOURCE = "yahoo"  # the provider a session's prices are read from (market_data.default_provider)
FALLBACK_SOURCE = dataset_providers.YahooQuoteCloses.name  # the quote API's closes (the fallback)
# How long before a session's deadline a close may come from the quote API,
# and a restated one stops waiting for the history API (``_refuse_restated``).
# The scheduler queues a session refused with 409 again after
# SHADOW_RETRY_PAUSE_SECONDS (30 minutes by default) and a job runs for at
# most 900 s, so a session waiting for its bar is tried several times in it.
FALLBACK_LEAD = dt.timedelta(hours=2)
# The providers each instrument type's closes are checked against, in the
# order a symbol's checks list them; a type with none stays single_source.
SECOND_SOURCES = {"crypto": (dataset_providers.CoinbaseProvider, dataset_providers.KrakenProvider)}
# How close a session run again must come to what it recorded, relative and
# absolute. The same build gives the same floats; another one (a new numpy, or
# another platform) may sum them another way.
REPLAY_TOLERANCE = 1e-9
# The most two closes may differ by and still confirm each other, in basis
# points. Over 289 days for six pairs (dataset_providers), Coinbase's closes
# were within 54 bp of Yahoo's and Kraken's within 53 bp (Kraken's within
# 19 bp of Coinbase's), so this leaves room for venues that close a little
# apart; it cannot tell a bar from the next day's on a day the price moved
# less than this.
CROSS_CHECK_TOLERANCE_BP = 100.0
# The most a final close may move from one session's snapshot to the next's,
# beyond what every close of its symbol moved by, before it counts as
# restated (``_restated``), in basis points. Of six symbols' year of closes
# read on 2026-12-14 and again on 2026-12-19, none had moved by 0.1 bp.
RESTATED_TOLERANCE_BP = 100.0
VERIFIED, DISAGREE, UNCONFIRMED, PROVISIONAL = "verified", "disagree", "single_source", "provisional"


# What a session records of the engine's risk measurements (``risk``). Not its
# max_drawdown: over one bar that is the fall from the last mark, not from the
# deployment's peak, which shadow_scheduler reads from the sessions' equity.
_RISK_KEYS = frozenset({"max_position_share", "equity_exhausted"})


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
        raise TaskError(422, str(exc), RUN_ERROR) from exc
    if spec.universe.family in REFUSED_FAMILIES:
        raise TaskError(422, f"Shadow sessions of {spec.universe.family} strategies are not supported yet",
                        RUN_ERROR)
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
            "previous": None if previous is None else {**_book(previous), "recorded": _recorded(db, previous)}}


def _book(session: models.ShadowSession) -> dict:
    """What the session after ``session`` continues."""
    as_of = session.as_of.isoformat()
    return {"seq": session.seq, "as_of": as_of, "end_state": session.end_state,
            "pending": _pending(session.provenance, as_of), "anchors": _anchors(session.provenance)}


def _recorded(db: Session, session: models.ShadowSession) -> dict:
    """What ``session`` recorded of its run beside its book, with the book it
    continued itself (None for the first): what ``_replay`` runs it again from."""
    before = None if session.follows is None else db.execute(
        select(models.ShadowSession).where(models.ShadowSession.deployment_id == session.deployment_id,
                                           models.ShadowSession.seq == session.follows)).scalar_one()
    o = models.ShadowOrder
    orders = db.execute(select(o.symbol, o.quantity, o.reference_close).where(
        o.deployment_id == session.deployment_id, o.as_of == session.as_of)).all()
    return {"engine_version": session.engine_version, "dataset_ids": list(session.dataset_ids),
            "bars_sha256": session.bars_sha256, "provenance": session.provenance,
            "orders": sorted(list(order) for order in orders),  # in Python's order, not a collation's
            "continued": None if before is None else _book(before)}


def _pending(provenance, as_of: str) -> list[dict]:
    """The provisional closes a recorded session of ``as_of`` leaves to the
    next one, the history API's close of which no session has read yet: each
    it carried, then each it took from the quote API itself, so in the order
    of their days and then of the universe. Each is {symbol, as_of,
    provisional (the quote API's close), dataset_id (the dataset that holds
    it), anchor ({as_of, close}: the history API's last close before it, in
    the snapshot of the session that took it)}. None in a provenance of an
    earlier scheme than v2, or none at all."""
    if not (isinstance(provenance, dict) and provenance.get("scheme") in _PENDING_SCHEMES):
        return []
    carried = [{key: entry[key] for key in ("symbol", "as_of", "provisional", "dataset_id", "anchor")}
               for entry in provenance.get("carried", [])]
    taken = [{"symbol": entry["symbol"], "as_of": as_of, "provisional": entry["close"],
              "dataset_id": entry["fallback"]["dataset_id"], "anchor": dict(entry["fallback"]["anchor"])}
             for entry in provenance["symbols"] if entry["status"] == PROVISIONAL]
    return carried + taken


def _anchors(provenance) -> dict[str, list]:
    """The anchor of each close a recorded session took from the quote API,
    {symbol: [day, close]}: the history API's last close before it, in that
    session's snapshot (``_fallback``); none as in _pending."""
    if not (isinstance(provenance, dict) and provenance.get("scheme") in _PENDING_SCHEMES):
        return {}
    return {entry["symbol"]: [entry["fallback"]["anchor"]["as_of"], entry["fallback"]["anchor"]["close"]]
            for entry in provenance["symbols"] if entry["status"] == PROVISIONAL}


def bars_sha256(dates: list[str], closes: dict[str, list[float]]) -> str:
    """The id of the closes a session ran on: the SHA-256 of their canonical
    JSON, symbols in the universe's order."""
    payload = {"scheme": BARS_SCHEME, "dates": dates, "closes": [[t, c] for t, c in closes.items()]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _markets(tickers: list[str], instruments: dict) -> list[str]:
    """The markets the universe trades in, sorted (market_calendars.market_for).
    A ticker the prices describe on an exchange no calendar covers can never
    run (RUN_ERROR); one they do not describe is data, not the spec."""
    from . import market_calendars

    markets = set()
    for ticker in tickers:
        info = instruments.get(ticker)
        market = market_calendars.market_for(info["instrument_type"], info["exchange"]) if info else None
        if market is None:
            raise TaskError(422, f"No market calendar covers {ticker}, so its sessions cannot be known",
                            None if info is None else RUN_ERROR)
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


def _read(data: market_data.MarketData, tickers: list[str], period: str) -> pd.DataFrame:
    """``market_data.download`` of the universe over ``period`` in the
    session ``data``, refused with 409 while the provider gives no prices of
    some symbol (an outage, a rate limit, an empty answer), so that the
    session is queued again: decision 7 retries a provider's errors until
    the deadline, and only then counts the session missed. Without this, a
    symbol missing from the frame read as one no calendar covers (``_markets``)
    and refused the session for good."""
    try:
        raw = market_data.download(tickers, period)
    except market_data.MarketDataUnavailable as exc:
        raise TaskError(409, f"The prices could not be read now: {exc}") from exc
    absent = [t for t in tickers if ("Close", t) not in raw.columns]
    if absent:
        raise TaskError(409, "The prices could not be read now: "
                             + "; ".join(f"{t}: {data.unavailable.get(t, 'no prices')}" for t in absent))
    return raw


def _first_as_of(tickers: list[str]) -> tuple[dt.date, list[str], list[dict]]:
    """The date of a deployment's first session (``first_session``), the
    markets it was judged by, and the snapshots read to learn them: a short
    window is read only to learn where the universe trades, and the session
    then reads its own, cut at that date."""
    with market_data.session(None) as data:
        _read(data, tickers, FIRST_SESSION_PROBE_PERIOD)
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
                 closes: dict[str, float], fallbacks: dict[str, dict] | None = None) -> dict:
    """Each symbol's close on ``as_of`` (``closes``) checked against each of
    its instrument type's second sources (SECOND_SOURCES), the session's
    ``provenance``: one check per source, in that order. Each source's
    snapshot covers ``as_of`` alone; it is stored and registered with the
    session's (MarketData.cross_check). A provider that fails, or has no bar
    of ``as_of`` for a symbol, says why in the symbol's check, which leaves
    it single_source. A symbol whose close came from the quote API has its
    ``fallback`` (``_fallback``) and status provisional, whatever its checks
    say; ``replaced`` starts empty (``shadow_session`` fills it). Each
    symbol's ``instrument`` is what the session's datasets say it is
    (``instruments``), from which canary.py decides what a canary may trade."""
    fallbacks = fallbacks or {}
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
        fallback = fallbacks.get(ticker)
        entries.append({"symbol": ticker, "instrument": dict(instruments[ticker]), "close": closes[ticker],
                        "status": PROVISIONAL if fallback is not None else _status(found_checks),
                        "checks": found_checks, "fallback": fallback})
    return {"scheme": PROVENANCE_SCHEME, "primary": PRIMARY_SOURCE, "tolerance_bp": CROSS_CHECK_TOLERANCE_BP,
            "symbols": entries, "replaced": [], "carried": []}


def _provenance_labels(provenance: dict) -> set[str]:
    """The labels a session's provenance gives it. single_source and
    sources_disagree follow what each symbol's checks say (``_status``),
    whether its close is provisional or not."""
    verdicts = {_status(entry["checks"]) for entry in provenance["symbols"]}
    labels = set()
    if verdicts != {VERIFIED}:
        labels.add(SINGLE_SOURCE)
    if DISAGREE in verdicts:
        labels.add(SOURCES_DISAGREE)
    if any(entry["status"] == PROVISIONAL for entry in provenance["symbols"]):
        labels.add(PROVISIONAL_CLOSE)
    if any(r["diff_bp"] > CROSS_CHECK_TOLERANCE_BP for r in provenance["replaced"]):
        labels.add(PROVISIONAL_REVISED)
    if provenance["carried"]:
        # The history has no close of each carried day. The bar checks see a gap only between two
        # closes it has (market_data.bar_report), so not one of the days just before this session.
        labels |= {PROVISIONAL_CARRIED, BAR_GAPS}
    return labels


def _unpublished(raw: pd.DataFrame, tickers: list[str], as_of: dt.date) -> list[str]:
    """The tickers of ``raw`` (market_data.download's frame) with no usable
    close of ``as_of``, in the universe's order. A ticker missing from
    ``raw`` altogether is not one: ``_read`` refuses it first."""
    day = pd.Timestamp(as_of)
    lacking = []
    for ticker in tickers:
        if ("Close", ticker) not in raw.columns:
            continue
        value = raw[("Close", ticker)].get(day, float("nan"))
        if not _positive(None if pd.isna(value) else float(value)):
            lacking.append(ticker)
    return lacking


def _last_close_day(raw: pd.DataFrame, ticker: str, leaving_out: set[dt.date] = frozenset()) -> dt.date | None:
    """The last session of ``raw`` with a usable close of ``ticker``, the
    days ``leaving_out`` aside."""
    close = pd.to_numeric(raw[("Close", ticker)], errors="coerce")
    close = close[close.notna() & (close > 0)].drop([pd.Timestamp(day) for day in leaving_out], errors="ignore")
    return close.index.max().date() if len(close) else None


def _listing(sources, ticker: str) -> tuple | None:
    """Where ``ticker`` trades, as the first of ``sources`` ((id, Dataset)
    pairs) that holds its bars says: (the dataset's identity, the ticker's
    instruments row), or None."""
    for _, dataset in sources:
        if ticker not in dataset.table("bars").columns["symbol"].tolist():
            continue
        listed = dataset.table("instruments").columns
        symbols = listed["symbol"].tolist()
        if ticker in symbols:
            row = symbols.index(ticker)
            return dataset.identity, {name: listed[name].tolist()[row]
                                      for name in ("instrument_type", "exchange", "timezone", "currency")}
    return None


def _quote_unusable(quote, fill: dt.date, timezone: str, now: dt.datetime) -> str | None:
    """Why ``quote`` (live_quotes.SessionQuote) does not give the close of the
    session before ``fill``, in a market whose time zone is ``timezone``, or
    None if it does. Its current trading period must be the session of
    ``fill`` and have opened by ``now``, and its last trade must be from it:
    before a session opens the period is already that session while the
    previous close is still the close before the last one, and a pre-open
    trade can be timed before the period starts (live_quotes.SessionQuote)."""
    if quote is None:
        return "the quote API gave no previous close"
    if quote.timezone != timezone:
        return f"the quote is of a market in {quote.timezone}, not {timezone}"
    try:
        period = dt.datetime.fromtimestamp(quote.period_start, ZoneInfo(timezone)).date()
    except (ZoneInfoNotFoundError, ValueError, OverflowError, OSError):
        return f"its trading period cannot be read in {timezone}"
    if period != fill:
        return f"its trading period is the session of {period.isoformat()}, not of {fill.isoformat()}"
    if now.timestamp() < quote.period_start:
        return f"the session of {fill.isoformat()} has not opened"
    if quote.market_time < quote.period_start:
        return f"it has no trade from the session of {fill.isoformat()} yet"
    return None


def _utc_iso(epoch: float) -> str:
    return dt.datetime.fromtimestamp(epoch, dt.timezone.utc).isoformat()


def _fallback(data: market_data.MarketData, raw: pd.DataFrame, lacking: list[str], carried: list[dict],
              as_of: dt.date, deadline: dt.datetime, now: dt.datetime) -> tuple[dict[str, float], dict[str, dict]]:
    """Closes of ``as_of`` from the quote API for the ``lacking`` tickers,
    whose history API has none yet (module docstring): ({ticker: close},
    {ticker: its provenance ``fallback``}). The closes are stored and
    registered as a snapshot of provider FALLBACK_SOURCE
    (MarketData.cross_check), and each is the close that snapshot holds.
    Each is anchored on the last close of ``raw`` that is not one of
    ``carried`` (``_carry``, already in ``raw``): a carried close is no final
    bar, and anchored on one, a holding would be rescaled by its revision.
    Refused with 409, so that the session is queued again, before
    FALLBACK_LEAD ahead of ``deadline`` and when any one ticker's quote does
    not give the close."""
    from . import live_quotes, market_calendars

    waiting = f"The prices of {as_of.isoformat()} are not all published yet"
    opens = deadline - FALLBACK_LEAD
    if now < opens:
        raise TaskError(409, f"{waiting} ({', '.join(lacking)}); a close from the quote API is taken from "
                             f"{opens.isoformat()}")
    sources = data.datasets_used()
    closes, quotes, anchors = [], {}, {}
    for ticker in lacking:
        listing = _listing(sources, ticker)
        market = (market_calendars.market_for(listing[1]["instrument_type"], listing[1]["exchange"])
                  if listing is not None else None)
        calendar = market_calendars.calendar(market) if market is not None else None
        before = calendar.previous_session(as_of) if calendar is not None else None
        fill = calendar.next_session(as_of) if calendar is not None else None
        if before is None or fill is None:
            reason = "its market's sessions around it are not known"
        elif _last_close_day(raw, ticker) != before:
            reason = f"its history does not reach {before.isoformat()}, the session before"
        else:
            quote = live_quotes.session_quote(ticker)
            reason = _quote_unusable(quote, fill, listing[1]["timezone"], now)
        if reason is not None:
            raise TaskError(409, f"{waiting}, and the quote API gives no close of it for {ticker}: {reason}")
        identity, instrument = listing
        quotes[ticker] = quote
        # There is one: ``before`` itself, or the anchor of the close carried on it (_carry).
        final = _last_close_day(raw, ticker, {dt.date.fromisoformat(c["as_of"]) for c in carried
                                              if c["symbol"] == ticker})
        anchors[ticker] = {"as_of": final.isoformat(), "close": _close_in(raw, ticker, final)}
        closes.append(dataset_providers.QuoteClose(ticker, as_of, quote.previous_close, identity.family,
                                                   identity.session_boundary, instrument))
    request = dataset_providers.SnapshotRequest(tuple(lacking), as_of, as_of + dt.timedelta(days=1))
    try:
        stored, _ = data.cross_check(dataset_providers.YahooQuoteCloses(closes, now), request)
    except (dataset_providers.ProviderError, market_data.MarketDataError) as exc:
        raise TaskError(409, f"{waiting}, and the quote API's closes of it could not be stored: {exc}") from exc
    found = _closes_on(stored, as_of)
    if set(found) != set(lacking):
        raise TaskError(500, "The quote API's closes were not all stored")
    return ({ticker: found[ticker][1] for ticker in lacking},
            {ticker: {"source": FALLBACK_SOURCE, "dataset_id": found[ticker][0],
                      "quote_time": _utc_iso(quotes[ticker].market_time),
                      "period_start": _utc_iso(quotes[ticker].period_start),
                      "anchor": anchors[ticker]} for ticker in lacking})


def _close_in(raw: pd.DataFrame, ticker: str, day: dt.date) -> float | None:
    """``ticker``'s usable close of ``day`` in ``raw``, or None."""
    if ("Close", ticker) not in raw.columns:
        return None
    value = raw[("Close", ticker)].get(pd.Timestamp(day), float("nan"))
    value = None if pd.isna(value) else float(value)
    return value if _positive(value) else None


def _window_first(raw: pd.DataFrame, tickers: list[str]) -> dt.date | None:
    """The first session of ``raw`` on which every one of ``tickers`` has a
    usable close: where the panel starts (historical_data.aligned_panel).
    Splicing closes of that day or later leaves it where it is."""
    rows = [pd.to_numeric(raw[("Close", t)], errors="coerce") if ("Close", t) in raw.columns
            else pd.Series(float("nan"), index=raw.index) for t in tickers]
    close = pd.concat(rows, axis=1)
    usable = (close > 0).all(axis=1)
    return close.index[usable].min().date() if usable.any() else None


def _restatable_from(raw: pd.DataFrame, pending: list[dict]) -> pd.DataFrame:
    """``raw`` from its first session on which no close of ``pending`` would
    be carried (``_carry``) without its anchor. Once the window starts after
    the anchor of a close the history API has still not published, that close
    cannot be restated into ``raw``'s units, and no retry brings the anchor
    back: the window follows from the session's date. An anchor is the
    symbol's last published close before the day, or before a run of days
    just left out, so the days this drops are the window's first few.
    ``pending`` is in the order of its days (``_pending``)."""
    for p in pending:
        day = dt.date.fromisoformat(p["as_of"])
        if (len(raw) and dt.date.fromisoformat(p["anchor"]["as_of"]) < raw.index.min().date()
                and _close_in(raw, p["symbol"], day) is None):
            raw = raw[raw.index > pd.Timestamp(day)]
    return raw


def _carry(raw: pd.DataFrame, tickers: list[str], pending: list[dict], last: str, deadline: dt.datetime,
           now: dt.datetime) -> tuple[list[dict], list[dict]]:
    """Which of ``pending`` (``_pending``: the provisional closes the
    deployment's last session, of ``last``, leaves) this session carries,
    because the history API has still not published them in ``raw``, and
    which it records as replaced (module docstring): (carried, to replace),
    each in ``pending``'s order. One of a day before the period's window
    (``_window_first``) is neither: it can no longer reach a session's
    prices. One of ``last`` itself is carried only from FALLBACK_LEAD ahead
    of ``deadline``, so that the history API has the first chance: before,
    the session waits (409). Each carried close is read back from the quote
    API's dataset that holds it, and restated into ``raw``'s units by the
    change of its anchor's close (``_restatable`` does the same for the
    book): it is entered as ``close``. A missing anchor holds the session
    back (409), as it does the restatement."""
    first = _window_first(raw, tickers)
    if first is None:
        return [], []
    carried, replace, store = [], [], None
    for p in pending:
        day = dt.date.fromisoformat(p["as_of"])
        if day < first:
            continue
        if _close_in(raw, p["symbol"], day) is not None:
            replace.append(p)
            continue
        opens = deadline - FALLBACK_LEAD
        if p["as_of"] == last and now < opens:
            raise TaskError(409, f"The prices of {last}, the deployment's last session, are not all in today's data: "
                                 f"the history API has not published the close of {p['symbol']}, which came from the "
                                 f"quote API; it is carried forward from {opens.isoformat()}")
        if store is None:
            from ..config import DATASET_ROOT
            store = dataset_store.DatasetStore(DATASET_ROOT)
        try:
            stored = _closes_on([(p["dataset_id"], store.get(p["dataset_id"]))], day).get(p["symbol"])
        except (dataset_format.DatasetError, dataset_format.DatasetIntegrityError) as exc:
            log.error("shadow session: the quote API's dataset %s could not be read back: %s", p["dataset_id"], exc)
            stored = None
        if stored is None or stored[1] != p["provisional"]:
            raise TaskError(500, f"The quote API's close of {p['symbol']} on {p['as_of']} could not be read back")
        anchor_day = dt.date.fromisoformat(p["anchor"]["as_of"])
        later = _close_in(raw, p["symbol"], anchor_day)
        if later is None:
            raise TaskError(409, f"The close of {p['symbol']} on {p['anchor']['as_of']}, from which its provisional "
                                 f"close of {p['as_of']} is restated, is not in today's data")
        carried.append({**p, "anchor": dict(p["anchor"]),
                        "close": p["provisional"] * later / p["anchor"]["close"]})
    return carried, replace


def _spliced(raw: pd.DataFrame, as_of: dt.date, closes: dict[str, float]) -> pd.DataFrame:
    """``raw`` with ``closes`` as the closes of ``as_of``; nothing else of
    that day (the panel takes a bar's high and low from its close and
    carries its volume forward: historical_data.aligned_panel)."""
    day = pd.Timestamp(as_of)
    frame = raw.reindex(raw.index.union(pd.DatetimeIndex([day], name=raw.index.name)))
    for ticker, close in closes.items():
        frame.loc[day, ("Close", ticker)] = close
    return frame


def _with_carried(raw: pd.DataFrame, carried: list[dict]) -> pd.DataFrame:
    """``raw`` with each close of ``carried`` (a provenance's) spliced in."""
    for day in sorted({c["as_of"] for c in carried}):
        raw = _spliced(raw, dt.date.fromisoformat(day), {c["symbol"]: c["close"] for c in carried if c["as_of"] == day})
    return raw


def _closes_of(panel, tickers: list[str]) -> dict[str, list[float]]:
    return {t: [float(c) for c in panel.close[t].to_numpy(dtype=float)] for t in tickers}


def _continued(book: dict, raw: pd.DataFrame, closes: dict[str, list[float]]) -> dict:
    """The start state of a session that continues ``book`` (``_book``), the
    one before the last of ``closes``: restated in the units of ``raw``, the
    session's own prices. ValueError if the stored book cannot be."""
    from . import event_simulator

    restated = {t: values[-2] for t, values in closes.items()}
    return event_simulator.restate_state(_restatable(book["end_state"], book.get("anchors") or {}, raw, restated),
                                         restated)


def _run_bar(compiled, panel, initial_capital: float, start_state: dict | None) -> dict:
    """The engine's run of the last bar of ``panel``, from ``start_state``."""
    return compiled.run({t: panel.close[t].to_numpy(dtype=float) for t in compiled.tickers}, initial_capital,
                        risk_metrics=True, start_bar=len(panel) - 1, start_state=start_state, end_state=True)


def _restatable(end_state: dict, anchors: dict[str, list], raw: pd.DataFrame, closes: dict[str, float]) -> dict:
    """``end_state`` ready for event_simulator.restate_state(..., ``closes``),
    the new snapshot's closes of the session it ended on. restate_state
    scales each holding by the state's close over the new one: for a final
    bar, the change of units since the earlier snapshot (a split, or a
    dividend in the total-return series). A provisional close differs from
    the history API's by its revision as well, so for each symbol of
    ``anchors`` (_anchors: the day and close of a bar final in the earlier
    snapshot) the state's close is replaced by the one that scales its
    holding by the change of that bar's close alone, read from ``raw``, the
    new snapshot (module docstring)."""
    if not anchors:
        return end_state
    restated = []
    for ticker, close in end_state["closes"]:
        if ticker in anchors:
            day, earlier = anchors[ticker]
            column = raw[("Close", ticker)] if ("Close", ticker) in raw.columns else pd.Series(dtype=float)
            later = column.get(pd.Timestamp(day), float("nan"))
            later = None if pd.isna(later) else float(later)
            if not _positive(later):
                raise TaskError(409, f"The close of {ticker} on {day}, from which its provisional close is "
                                     "restated, is not in today's data")
            close = closes[ticker] * earlier / later
        restated.append([ticker, close])
    return {**end_state, "closes": restated}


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


def _same(recorded, replayed) -> bool:
    """Whether two pieces of a session are equal, their numbers within
    REPLAY_TOLERANCE and their lists in the same order."""
    if isinstance(recorded, dict) and isinstance(replayed, dict):
        return recorded.keys() == replayed.keys() and all(_same(recorded[k], replayed[k]) for k in recorded)
    if isinstance(recorded, (list, tuple)) and isinstance(replayed, (list, tuple)):
        return len(recorded) == len(replayed) and all(map(_same, recorded, replayed))
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (recorded, replayed)):
        return type(recorded) is type(replayed) and recorded == replayed
    return math.isclose(recorded, replayed, rel_tol=REPLAY_TOLERANCE, abs_tol=REPLAY_TOLERANCE)


def _replay(compiled, allow_short: bool, period: str, initial_capital: float,
            previous: dict) -> dict[str, dict[str, float]] | None:
    """Run the deployment's last session again from what it recorded
    (``previous``: ``_book`` with ``_recorded``), refusing with 422 and
    NOT_REPRODUCIBLE if that does not give the prices, the book and the
    orders it recorded (module docstring). Returns the final closes it ran
    on, {symbol: {day: close}}: its prices but those from the quote API, its
    own or carried. None for a session another engine version recorded, which
    is not run again."""
    from ..config import DATASET_ROOT
    from . import event_simulator
    from .research_tasks import _aligned_strategy_panel

    recorded, as_of = previous["recorded"], dt.date.fromisoformat(previous["as_of"])
    if recorded["engine_version"] != event_simulator.ENGINE_VERSION:
        return None  # the scheduler demotes for that itself (shadow_scheduler._engine_mismatch)
    store = dataset_store.DatasetStore(DATASET_ROOT)
    try:
        sources = [(dataset_id, store.get(dataset_id)) for dataset_id in recorded["dataset_ids"]]
    except (dataset_format.DatasetError, dataset_format.DatasetIntegrityError) as exc:
        log.error("shadow session of %s: a dataset it read could not be read back: %s", as_of, exc)
        raise TaskError(500, f"The prices of {as_of.isoformat()}, the deployment's last session, could not be "
                             "read back") from exc
    tickers, book, provenance = list(compiled.tickers), recorded["continued"], recorded["provenance"] or {}
    quoted = {e["symbol"]: e["close"] for e in provenance.get("symbols", []) if e.get("fallback") is not None}
    differs = None
    try:
        raw, _, _ = market_data.frame_from(sources, tickers, period, until=as_of)
        raw = _with_carried(_restatable_from(raw, book["pending"] if book is not None else []),
                            provenance.get("carried", []))
        panel = _aligned_strategy_panel(_spliced(raw, as_of, quoted) if quoted else raw, tickers)
        closes = _closes_of(panel, tickers)
        if bars_sha256(panel.date_strings(), closes) != recorded["bars_sha256"]:
            differs = "its prices differ"
        else:
            end_state = _run_bar(compiled, panel, initial_capital,
                                 None if book is None else _continued(book, raw, closes))["end_state"]
            orders = [[t, quantity, closes[t][-1]] for t, quantity in sorted(_intents(end_state, allow_short))]
            if not _same(previous["end_state"], end_state):
                differs = "its book differs"
            elif not _same(recorded["orders"], orders):
                differs = "its orders differ"
    except (TaskError, ValueError) as exc:  # market_data.MarketDataError and StrategySpecError are ValueErrors
        log.error("shadow session of %s could not be run again: %s", as_of, exc)
        differs = "it cannot be run again"
    if differs is not None:
        raise TaskError(422, f"The deployment's last session, of {as_of.isoformat()}, is not reproduced by what it "
                             f"recorded ({differs}), so its book is not continued", NOT_REPRODUCIBLE)
    provisional = {(t, previous["as_of"]) for t in quoted} | {(c["symbol"], c["as_of"])
                                                             for c in provenance.get("carried", [])}
    return {t: {day: close for day, close in zip(panel.date_strings(), closes[t]) if (t, day) not in provisional}
            for t in tickers}


def _restated(final: dict[str, dict[str, float]], dates: list[str],
              closes: dict[str, list[float]]) -> tuple[str, str, float, float] | None:
    """The close of ``final`` (``_replay``: the final closes the last session
    ran on) that this session's prices (``closes`` on ``dates``) restate the
    most, if by more than RESTATED_TOLERANCE_BP: (symbol, day, the close it
    would have in this session's units, the close it has now).

    A split, or a dividend in the total-return series, scales every close
    before it alike, so a symbol's change of units is the median of its
    closes' ratios, and what one close differs from it by is a restatement.
    The low median is one of the ratios: between two halves of the days, the
    mean of the middle two would put half of the difference on each. A day
    only one of the two sessions has is not compared (a bar gone from the
    history is a gap: BAR_GAPS)."""
    most = None
    for ticker, earlier in final.items():
        now = {day: close for day, close in zip(dates, closes[ticker]) if day in earlier}
        if not now:
            continue
        units = statistics.median_low(close / earlier[day] for day, close in now.items())
        for day, close in now.items():
            expected = earlier[day] * units
            moved = _diff_bp(close, expected)
            if moved > RESTATED_TOLERANCE_BP and (most is None or moved > _diff_bp(most[3], most[2])):
                most = ticker, day, expected, close
    return most


def _refuse_restated(final: dict[str, dict[str, float]], dates: list[str], closes: dict[str, list[float]],
                     deadline: dt.datetime, now: dt.datetime) -> None:
    """Refuse a session whose prices restate a final close the last session
    ran on (``_restated``): with 409 until FALLBACK_LEAD ahead of its
    ``deadline``, so that it is queued again and a passing error of the
    history API demotes nothing; then with 422 and BAR_RESTATED."""
    restated = _restated(final, dates, closes)
    if restated is None:
        return
    ticker, day, expected, found = restated
    why = (f"The history API has restated the close of {ticker} on {day}, which the deployment's last session ran "
           f"on, by {_diff_bp(found, expected):.1f} bp, more than {RESTATED_TOLERANCE_BP:g} (from {expected:.6g} to "
           f"{found:.6g} in today's units)")
    opens = deadline - FALLBACK_LEAD
    if now < opens:
        raise TaskError(409, f"{why}; if it still does at {opens.isoformat()}, the deployment is demoted")
    raise TaskError(422, why, BAR_RESTATED)


def shadow_session(params: dict, prepared: dict) -> TaskOutput:
    """Run one session of a deployment (module docstring), in the job
    process. ``prepared`` is what ``inputs`` read."""
    from . import event_simulator, live_quotes, strategy_spec
    from .research_tasks import _aligned_strategy_panel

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
    # The provisional closes the last session leaves (_pending): this session replaces or carries each.
    pending = (previous.get("pending") or []) if previous is not None else []
    final = None if previous is None else _replay(compiled, spec.allow_short, prepared["period"],
                                                  float(prepared["initial_capital"]), previous)
    with market_data.session(None, until=as_of) as data:
        try:
            raw = _read(data, tickers, prepared["period"])
        except market_data.MarketDataError as exc:
            raise TaskError(422, str(exc)) from exc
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
        raw = _restatable_from(raw, pending)
        carried, to_replace = ([], []) if not pending else _carry(raw, tickers, pending, previous["as_of"],
                                                                  deadline, market_data.utcnow())
        raw = _with_carried(raw, carried)
        fallbacks = {}
        lacking = _unpublished(raw, tickers, as_of)
        if lacking:
            quoted, fallbacks = _fallback(data, raw, lacking, carried, as_of, deadline, market_data.utcnow())
            raw = _spliced(raw, as_of, quoted)
        panel = _aligned_strategy_panel(raw, tickers)
        dates = panel.date_strings()
        if dates[-1] != as_of.isoformat():
            raise TaskError(409, f"The prices of {as_of.isoformat()} are not all published yet")
        closes = _closes_of(panel, tickers)
        if final is not None:
            _refuse_restated(final, dates, closes, deadline, market_data.utcnow())
        # The panel's last session is as_of (just checked), so these are the closes of as_of.
        provenance = _cross_check(data, tickers, instruments, as_of, {t: closes[t][-1] for t in tickers}, fallbacks)
        provenance["carried"] = carried
        # The history API's closes of each day whose provisional close is replaced, as its datasets hold them.
        confirmed = {day: _closes_on(data.datasets_used(), dt.date.fromisoformat(day))
                     for day in {p["as_of"] for p in to_replace}}
        record = data.record()
    if probe is not None:
        # Registered with the session's own (dataset_registry.record_market_data), so a recorded session
        # accounts for every read it made. A refused one registers none (research_jobs.complete).
        record["snapshots"] = [*probe, *record["snapshots"]]
    start_state = None
    if previous is not None:
        before = dates[-2]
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
        for p in to_replace:
            found = confirmed[p["as_of"]].get(p["symbol"])
            if found is None:  # raw holds its close (_carry), so a dataset read holds its bar
                raise TaskError(500, f"The history API's close of {p['symbol']} on {p['as_of']} was not found")
            dataset_id, close, _ = found
            provenance["replaced"].append({
                "symbol": p["symbol"], "as_of": p["as_of"], "provisional": p["provisional"],
                "dataset_id": dataset_id, "close": close, "diff_bp": _diff_bp(close, p["provisional"])})
        try:
            start_state = _continued(previous, raw, closes)
        except ValueError as exc:
            log.error("shadow session of %s on %s: the stored book could not be restated: %s",
                      req.deployment_id, as_of, exc)
            raise TaskError(500, "The deployment's last book could not be continued") from exc
    try:
        run = _run_bar(compiled, panel, float(prepared["initial_capital"]), start_state)
    except strategy_spec.StrategySpecError as exc:
        raise TaskError(422, str(exc)) from exc
    end_state = run["end_state"]
    orders = []
    for ticker, quantity in sorted(_intents(end_state, spec.allow_short)):
        quote = live_quotes.live_quote(ticker)
        orders.append({"symbol": ticker, "quantity": quantity, "reference_close": closes[ticker][-1],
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
              "risk": {key: run["risk"][key] for key in sorted(_RISK_KEYS)},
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


_PROVENANCE_KEYS = {"scheme", "primary", "tolerance_bp", "symbols", "replaced", "carried"}
_ENTRY_KEYS = {"symbol", "instrument", "close", "status", "checks", "fallback"}
_FALLBACK_KEYS = {"source", "dataset_id", "quote_time", "period_start", "anchor"}
_REPLACED_KEYS = {"symbol", "as_of", "provisional", "dataset_id", "close", "diff_bp"}
_CARRIED_KEYS = {"symbol", "as_of", "provisional", "dataset_id", "anchor", "close"}


def _anchor_ok(anchor, as_of: dt.date) -> bool:
    """Whether a fallback's ``anchor`` is a positive close of a day before
    ``as_of``. Its close is the job process's, as its end state is: the next
    session restates the holding by it (``_restatable``)."""
    if not (isinstance(anchor, dict) and set(anchor) == {"as_of", "close"} and isinstance(anchor["as_of"], str)
            and _positive(anchor["close"])):
        return False
    try:
        return dt.date.fromisoformat(anchor["as_of"]) < as_of
    except ValueError:
        return False


def _aware_time(value) -> bool:
    """Whether ``value`` is an ISO time with its offset."""
    if not isinstance(value, str):
        return False
    try:
        return dt.datetime.fromisoformat(value).tzinfo is not None
    except ValueError:
        return False


def _provenance_ok(db: Session, user_id: str, provenance, tickers: list[str], as_of: dt.date, labels: list[str],
                   orders: list[dict], used: list[str], previous: tuple[list[dict], str] | None) -> bool:
    """Whether a job process's ``provenance`` holds together:

    * one entry per symbol of the universe, in its order, each with the
      ``instrument`` the datasets the session read (``used``, the owner's,
      from PRIMARY_SOURCE) say it is, read back;
    * each entry's checks either none or one per provider of an instrument
      type's SECOND_SOURCES, in that order; each check either compared (its
      dataset one the owner holds from that provider, read back here to hold
      that very close for the symbol on ``as_of``, its difference
      recomputed, its agreement held to the tolerance) or explained;
    * each fallback, if any, naming a dataset the owner holds from the quote
      API (FALLBACK_SOURCE), read back to hold the symbol's close on
      ``as_of``; each status provisional where there is a fallback and
      otherwise the one its checks give;
    * each replaced close citing a dataset the session read (``used``, the
      owner's, from PRIMARY_SOURCE), read back to hold that close for the
      symbol on its day, with its difference recomputed;
    * each carried close citing a dataset the owner holds from the quote
      API, read back to hold its quote API's close for the symbol on its
      day, with an anchor before that day; and
      no dataset the session read holding a close of it, so that a
      published close is never carried in place of being replaced;
    * when ``previous`` is given (the provisional closes the last recorded
      session leaves, ``_pending``, and the first session of the job
      process's prices), each of those closes of a day from that first
      session on replaced or carried, once, in their order, from the same
      close (and, carried, the same dataset and anchor), and nothing else.
      finalize_job passes None when the job process continued another
      session than the last one recorded, and then refuses it;
    * the labels single_source, sources_disagree, provisional_close,
      provisional_revised and provisional_carried exactly as the provenance
      gives them (``_provenance_labels``), with bar_gaps where it gives that
      (the bar checks give it too), and each order sized at its symbol's
      close.

    So a verified or disagree status rests on bars the runtime read back,
    from every second source of the set, not the ones a job process chose
    to cite, and a provisional close or a replacement on a stored bar. A
    check that explains why nothing was compared is taken on the job
    process's word: it does the fetching, so it can always leave a symbol
    single_source, never make one verified. The close a symbol ran on is the
    job process's, as its orders and end state are; so are a fallback's
    quote times."""
    if not (isinstance(provenance, dict) and set(provenance) == _PROVENANCE_KEYS
            and provenance["scheme"] == PROVENANCE_SCHEME and provenance["primary"] == PRIMARY_SOURCE
            and provenance["tolerance_bp"] == CROSS_CHECK_TOLERANCE_BP and isinstance(provenance["symbols"], list)
            and isinstance(provenance["replaced"], list) and isinstance(provenance["carried"], list)):
        return False
    entries, replaced, carried = provenance["symbols"], provenance["replaced"], provenance["carried"]
    if not all(isinstance(e, dict) and set(e) == _ENTRY_KEYS for e in entries):
        return False
    if [e["symbol"] for e in entries] != tickers:
        return False
    source_sets = {()} | {tuple(provider.name for provider in providers) for providers in SECOND_SOURCES.values()}
    datasets: dict[str, str] = {}  # each dataset cited: its provider
    reads: list[tuple[str, dt.date, str, float]] = []  # what each must hold: (dataset id, day, symbol, close)

    def cite(dataset_id, provider: str) -> bool:
        return isinstance(dataset_id, str) and datasets.setdefault(dataset_id, provider) == provider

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
                if not (_positive(check["close"])
                        and isinstance(check["agrees"], bool) and isinstance(check["diff_bp"], float)
                        and math.isclose(check["diff_bp"], _diff_bp(check["close"], entry["close"]),
                                         rel_tol=1e-12, abs_tol=1e-12)
                        and check["agrees"] == (check["diff_bp"] <= CROSS_CHECK_TOLERANCE_BP)
                        and cite(check["dataset_id"], check["source"])):
                    return False
                reads.append((check["dataset_id"], as_of, entry["symbol"], check["close"]))
            else:
                return False
        fallback = entry["fallback"]
        if fallback is not None:
            if not (isinstance(fallback, dict) and set(fallback) == _FALLBACK_KEYS
                    and fallback["source"] == FALLBACK_SOURCE and cite(fallback["dataset_id"], FALLBACK_SOURCE)
                    and _aware_time(fallback["quote_time"]) and _aware_time(fallback["period_start"])
                    and _anchor_ok(fallback["anchor"], as_of)):
                return False
            reads.append((fallback["dataset_id"], as_of, entry["symbol"], entry["close"]))
        if entry["status"] != (PROVISIONAL if fallback is not None else _status(entry["checks"])):
            return False
    if not all(isinstance(r, dict) and set(r) == _REPLACED_KEYS for r in replaced):
        return False
    for r in replaced:
        try:
            day = dt.date.fromisoformat(r["as_of"])
        except (TypeError, ValueError):
            return False
        if not (r["symbol"] in tickers and _positive(r["close"]) and _positive(r["provisional"])
                and isinstance(r["diff_bp"], float)
                and math.isclose(r["diff_bp"], _diff_bp(r["close"], r["provisional"]), rel_tol=1e-12, abs_tol=1e-12)
                and r["dataset_id"] in used and cite(r["dataset_id"], PRIMARY_SOURCE)):
            return False
        reads.append((r["dataset_id"], day, r["symbol"], r["close"]))
    if not all(isinstance(c, dict) and set(c) == _CARRIED_KEYS for c in carried):
        return False
    lacking: list[tuple[dt.date, str]] = []  # what no dataset read may hold a close of: (day, symbol)
    for c in carried:
        try:
            day = dt.date.fromisoformat(c["as_of"])
        except (TypeError, ValueError):
            return False
        if not (c["symbol"] in tickers and _positive(c["close"]) and _positive(c["provisional"])
                and _anchor_ok(c["anchor"], day) and cite(c["dataset_id"], FALLBACK_SOURCE)):
            return False
        reads.append((c["dataset_id"], day, c["symbol"], c["provisional"]))
        lacking.append((day, c["symbol"]))
    if not all(cite(dataset_id, PRIMARY_SOURCE) for dataset_id in used):
        return False
    if previous is not None:
        pending, first = previous
        expected = {(p["symbol"], p["as_of"]): p for p in pending if p["as_of"] >= first}
        keys = [(r["symbol"], r["as_of"]) for r in replaced], [(c["symbol"], c["as_of"]) for c in carried]
        if sorted(keys[0] + keys[1]) != sorted(expected) or any(
                part != [key for key in expected if key in part] for part in keys):
            return False
        if any(r["provisional"] != expected[(r["symbol"], r["as_of"])]["provisional"] for r in replaced):
            return False
        if any({k: c[k] for k in ("provisional", "dataset_id", "anchor")}
               != {k: expected[(c["symbol"], c["as_of"])][k] for k in ("provisional", "dataset_id", "anchor")}
               for c in carried):
            return False
    shown = {SINGLE_SOURCE, SOURCES_DISAGREE, PROVISIONAL_CLOSE, PROVISIONAL_REVISED, PROVISIONAL_CARRIED}
    given = _provenance_labels(provenance)
    if not (given <= set(labels) and shown & set(labels) <= given):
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
        blobs = {dataset_id: store.get(dataset_id) for dataset_id in datasets}
    except (dataset_format.DatasetError, dataset_format.DatasetIntegrityError) as exc:
        log.error("shadow provenance: a cited dataset could not be read back: %s", exc)
        return False
    history = [(dataset_id, blobs[dataset_id]) for dataset_id in used]
    try:
        listed = market_data.instruments_of(history)
    except market_data.MarketDataError as exc:
        log.error("shadow provenance: %s", exc)
        return False
    return (all(entry["instrument"] == listed.get(entry["symbol"]) for entry in entries)
            and all(_closes_on([(dataset_id, blobs[dataset_id])], day).get(symbol, (None, None))[1] == close
                    for dataset_id, day, symbol, close in reads)
            and not any(_positive(_closes_on(history, day).get(symbol, (None, None))[1]) for day, symbol in lacking))


def _risk_ok(risk, end_state: dict) -> bool:
    """Whether the ``risk`` a job process reports is one, and covers the book
    it ended with: the engine measures that book too, after its fills. What
    the bar's positions were worth before them is the job process's word."""
    if not (isinstance(risk, dict) and set(risk) == _RISK_KEYS and isinstance(risk["equity_exhausted"], bool)):
        return False
    share, equity = risk["max_position_share"], end_state["equity"]
    if not (all(isinstance(v, float) and math.isfinite(v) for v in (share, equity)) and share >= 0):
        return False
    if equity <= 0:
        return risk["equity_exhausted"]
    closes = dict(end_state["closes"])
    return share >= max((abs(quantity) * closes[t] for t, quantity in end_state["positions"]), default=0.0) / equity


def list_sessions(db: Session, deployment_id: str, limit: int) -> list[dict]:
    """The deployment's sessions, newest first: the book each one ended with,
    what qualifies it, and the orders it intended."""
    sessions = db.execute(select(models.ShadowSession).where(models.ShadowSession.deployment_id == deployment_id)
                          .order_by(models.ShadowSession.seq.desc()).limit(limit)).scalars().all()
    if not sessions:
        return []
    orders: dict[dt.date, list[dict]] = {}
    for order in db.execute(select(models.ShadowOrder)
                            .where(models.ShadowOrder.deployment_id == deployment_id,
                                   models.ShadowOrder.as_of >= sessions[-1].as_of)
                            .order_by(models.ShadowOrder.symbol)).scalars():
        orders.setdefault(order.as_of, []).append({
            "symbol": order.symbol, "quantity": order.quantity, "reference_close": order.reference_close,
            "quote_price": order.quote_price, "quote_at": _utc(order.quote_at), "quote_source": order.quote_source})
    return [_session_view(session, orders.get(session.as_of, [])) for session in sessions]


def _utc(moment: dt.datetime | None) -> str | None:
    return None if moment is None else moment.astimezone(dt.timezone.utc).isoformat()


def _session_view(session: models.ShadowSession, orders: list[dict]) -> dict:
    book = session.end_state
    closes = dict(book["closes"])  # finalize_job read the closes, positions and equity, but not the cash (_risk_ok)
    return {
        "seq": session.seq,
        "as_of": session.as_of.isoformat(),
        "equity": book["equity"],
        "cash": book.get("cash"),
        # The engine keeps a closed position at 0.0.
        "positions": [{"symbol": symbol, "quantity": quantity, "close": closes[symbol]}
                      for symbol, quantity in sorted(book["positions"]) if quantity],
        "orders": orders,
        "labels": session.labels,
        "markets": session.markets,
        "engine_version": session.engine_version,
        "late": session.late,
        "deadline_at": _utc(session.deadline_at),
        "recorded_at": _utc(session.created_at),
        "execution_environment": session.execution_environment,
        "fill_model": session.fill_model,
    }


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
        last = previous.as_of.isoformat() if previous else None
        # What the job process's replacements must account for, when it continued the last session recorded.
        replaces = ((_pending(previous.provenance, last) if previous else [], result["sessions"]["first"])
                    if result["previous_as_of"] == last else None)
        # A first session (no as_of asked) picked its date, and continued no book.
        ok = (result["deployment_id"] == deployment.id and result["as_of"] == as_of.isoformat()
              and (as_of == req.as_of if req.as_of is not None else result["previous_as_of"] is None)
              and result["strategy_version_id"] == deployment.strategy_version_id
              and result["engine_version"] == event_simulator.ENGINE_VERSION
              and isinstance(result["end_state"], dict) and _risk_ok(result["risk"], result["end_state"])
              and set(labels) <= LABELS
              and _deadline_of(markets, as_of) == deadline  # aware, so never equal to a naive one
              and isinstance(result["bars_sha256"], str)
              and all(isinstance(o, dict) for o in orders)
              and _provenance_ok(db, deployment.user_id, result["provenance"], _universe(db, deployment), as_of,
                                 labels, orders, list(result["market_data"]["datasets"]), replaces))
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
        provenance=result["provenance"], risk=result["risk"])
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
               "risk": result["risk"],
               "provenance": result["provenance"], "market_data": result["market_data"]}
    return summary, ("shadow_session", session.id), {**audit, "seq": session.seq, "late": session.late}
