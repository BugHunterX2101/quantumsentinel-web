# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — whether a shadow deployment has earned a canary (R7-B7).

A canary would place a strategy's orders on a small share of its owner's
paper account. Nothing can start one yet: this only reports what stands in
the way, from what the deployment's own sessions recorded.

* its version: what a start records (strategy_deployments.canary_reasons),
  read again here, without ``instruments_not_determined``, which a start
  can never rule out;
* its record: SESSIONS_NEEDED sessions in a row on time, up to now. A
  session recorded late starts the count again, and one that is overdue
  leaves none. Sessions are recorded in date order with none left out
  (shadow_runs), so a row of them on time has no gap;
* what it trades: what each of those sessions read its symbols to be
  (``provenance``, which the runtime read back from the datasets). Every
  symbol must be something the paper account can hold, and all of them
  priced in one unit, since a strategy adds its prices up as they are: pence
  and pounds are two.
"""
from __future__ import annotations

from itertools import takewhile

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import models
from . import fx_rates, market_data, shadow_scheduler, strategy_deployments

SESSIONS_NEEDED = 20
# An index, a fund, a continuous future and a currency pair are prices to follow, not things this account can own.
TRADEABLE = frozenset({"equity", "etf", "crypto"})


def readiness(db: Session, deployment: models.StrategyDeployment) -> dict:
    """What keeps ``deployment``, a start, from a canary now (``reasons``,
    sorted; none: it is ready), and how far its record is."""
    reasons = set(strategy_deployments.canary_reasons(db, db.get(models.StrategyApproval, deployment.approval_id)))
    reasons.discard("instruments_not_determined")
    running = strategy_deployments.view(db, deployment)["running"]
    if not running:
        reasons.add("not_running")
    s = models.ShadowSession
    rows = db.execute(select(s.as_of, s.late, s.markets, s.provenance).where(s.deployment_id == deployment.id)
                      .order_by(s.seq.desc()).limit(SESSIONS_NEEDED)).all()
    counted = list(takewhile(lambda row: not row.late, rows))
    if running and rows and shadow_scheduler.unrecorded(list(rows[0].markets), rows[0].as_of,
                                                        market_data.utcnow(), 1):
        reasons.add("session_overdue")
        counted = []
    if len(counted) < SESSIONS_NEEDED:
        reasons.add("too_few_sessions")
    found, currency = _instruments([row.provenance for row in counted])
    return {"deployment_id": deployment.id, "ready": not (reasons | found), "reasons": sorted(reasons | found),
            "sessions_on_time": len(counted), "sessions_needed": SESSIONS_NEEDED, "currency": currency}


def _instruments(provenances: list) -> tuple[set[str], str | None]:
    """What the sessions' symbols put in the way, and the one currency they
    are priced in (None: not one, or not known)."""
    # A session from before migration 0028 has no provenance, and one before scheme v4 no instruments in it.
    listed = [entry.get("instrument") for p in provenances for entry in (p["symbols"] if p else [{}])]
    if not listed or None in listed:
        return {"instruments_not_determined"}, None
    reasons = set()
    if not {i["instrument_type"] for i in listed} <= TRADEABLE:
        reasons.add("instrument_not_tradeable")
    units = {i["currency"] for i in listed}
    if len(units) > 1:
        return reasons | {"mixed_currency"}, None
    try:
        return reasons, fx_rates.unit(units.pop()).currency
    except fx_rates.UnsupportedCurrency:
        return reasons | {"currency_not_supported"}, None
