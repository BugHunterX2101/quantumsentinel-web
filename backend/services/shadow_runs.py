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
asked is refused with 422.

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

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models, schemas
from . import market_data
from .research_tasks import TaskError, TaskOutput

log = logging.getLogger(__name__)

KIND = "shadow_session"
AUDIT_ACTION = "SHADOW_SESSION"
BARS_SCHEME = "qs-shadow-bars-sha256-v1"
QUOTE_SOURCE = "yahoo_quote"
# How Yahoo dates an FX bar is not settled (market_calendars.run_window), so
# the deadline of an FX session is not known yet.
REFUSED_FAMILIES = frozenset({"FX_SPOT_EOD"})

# What qualifies a session beyond its environment and fill model:
SINGLE_SOURCE = "single_source"    # its prices come from one provider, unconfirmed by another
CURRENCY_MIXED = "currency_mixed"  # its universe is quoted in more than one currency
BARS_UNCHECKED = "bars_unchecked"  # some bars it read were not checked against a calendar
BAR_GAPS = "bar_gaps"              # a symbol has no bar on a session of its market in the window
NO_QUOTE = "no_quote"              # an order it stages has no live quote
LABELS = frozenset({SINGLE_SOURCE, CURRENCY_MIXED, BARS_UNCHECKED, BAR_GAPS, NO_QUOTE})


class ShadowRunError(ValueError):
    """A shadow session that cannot be queued."""


def _latest(db: Session, deployment_id: str) -> models.ShadowSession | None:
    """The deployment's last recorded session, if any."""
    return db.execute(select(models.ShadowSession).where(models.ShadowSession.deployment_id == deployment_id)
                      .order_by(models.ShadowSession.seq.desc()).limit(1)).scalar_one_or_none()


def queue(db: Session, deployment_id: str, as_of: dt.date) -> models.ResearchJob:
    """Queue the session ``as_of`` of a started deployment, for its owner; a
    queued or running job for the same session is returned instead."""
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
        raise TaskError(409, f"The deployment of {deployment.strategy_version_id} has been stopped")
    return deployment


def inputs(db: Session, job: models.ResearchJob) -> dict:
    """The kind's prepare step, in the runtime's worker: what the job
    process is given, read from the database (it has none)."""
    from . import strategy_registry, strategy_spec

    req = schemas.ShadowSessionJob.model_validate(job.params_json)
    deployment = _running_deployment(db, job, req)
    version_id = deployment.strategy_version_id
    if deployment.period is None or deployment.initial_capital is None:
        raise TaskError(409, f"{version_id} was started before a start recorded the period and initial capital "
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
    if previous is not None and req.as_of <= previous.as_of:
        raise TaskError(409, f"The deployment has already run the session of {previous.as_of.isoformat()}, "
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


def _deadline(tickers: list[str], instruments: dict, as_of: dt.date) -> tuple[dt.datetime, list[str]]:
    """The earliest close of the session after ``as_of`` over the markets
    the universe trades in (market_calendars.run_window), and the markets."""
    from . import market_calendars

    markets = set()
    for ticker in tickers:
        info = instruments.get(ticker)
        market = market_calendars.market_for(info["instrument_type"], info["exchange"]) if info else None
        if market is None:
            raise TaskError(422, f"No market calendar covers {ticker}, so its sessions cannot be known")
        markets.add(market)
    closes = []
    for market in sorted(markets):
        window = market_calendars.calendar(market).run_window(as_of)
        if window is None:
            raise TaskError(422, f"{as_of.isoformat()} is not a known {market} session followed by a known one")
        closes.append(window[1])
    return min(closes), sorted(markets)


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
    as_of = req.as_of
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
        dates = panel.date_strings()
        if dates[-1] != as_of.isoformat():
            raise TaskError(409, f"The prices of {as_of.isoformat()} are not all published yet")
        record = data.record()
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
    labels = {SINGLE_SOURCE}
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
              "markets": markets, "labels": sorted(labels), "orders": orders,
              "sessions": {"first": dates[0], "last": dates[-1], "count": len(dates)},
              "market_data": record}
    audit = {"deployment_id": req.deployment_id, "strategy_version_id": prepared["strategy_version_id"],
             "as_of": as_of.isoformat(), "orders": len(orders)}
    return TaskOutput(result, audit)


# The worker checks a market-data kind's target reads in a market-data session.
shadow_session.uses_market_data = True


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
        ok = (result["deployment_id"] == deployment.id and result["as_of"] == req.as_of.isoformat()
              and result["strategy_version_id"] == deployment.strategy_version_id
              and result["engine_version"] == event_simulator.ENGINE_VERSION
              and isinstance(result["end_state"], dict) and set(labels) <= LABELS
              and deadline.tzinfo is not None and isinstance(result["bars_sha256"], str)
              and all(isinstance(o, dict) for o in orders))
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
        follows=previous.seq if previous else None, as_of=req.as_of,
        previous_as_of=previous.as_of if previous else None, engine_version=result["engine_version"],
        end_state=result["end_state"], dataset_ids=list(result["market_data"]["datasets"]),
        bars_sha256=result["bars_sha256"], job_id=job_id, deadline_at=deadline, labels=labels)
    try:
        db.add(session)
        db.flush()
        for order in orders:
            quote = order.get("quote")
            db.add(models.ShadowOrder(
                deployment_id=deployment.id, as_of=req.as_of, symbol=order["symbol"], quantity=order["quantity"],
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
               "as_of": req.as_of.isoformat(), "previous_as_of": result["previous_as_of"],
               "deadline_at": deadline.isoformat(), "late": session.late, "labels": labels,
               "orders": [{k: o[k] for k in ("symbol", "quantity", "reference_close", "quote")} for o in orders],
               "equity": result["end_state"].get("equity"), "cash": result["end_state"].get("cash"),
               "market_data": result["market_data"]}
    return summary, ("shadow_session", session.id), {**audit, "seq": session.seq, "late": session.late}
