# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — a person accepts a strategy signal a model proposed.

The AI tier (backend/ai/proposals.py) proposes, for an extracted hypothesis,
only a signal: a template, its parameters and ``allow_short``. It writes
``proposals`` in the AI schema and has no privilege on any table here, so a
proposal never becomes a strategy by itself. A person reads it through the
application, and accepting it is the one way one becomes a strategy version:
they choose everything else the spec holds (the universe, sizing, cost model,
leverage and risk limits), and the result is parsed by the DSL like any spec
(services/strategy_spec.py) and registered (services/strategy_registry.py).

Every click on a proposal is a row of ``proposal_acceptances`` (migration
0023, append-only): ``accepted`` with the version it registered, or
``refused`` with why the DSL refused the spec. A refused spec is a trial
spent in its family (template and symbols): research_sweeps.family_trials
counts it, so trying choices against the same signal until one parses still
deflates every statistic of the family. A click with no family (an unknown
dataset family, a malformed symbol) is an invalid request, not a trial, and
leaves no row. The same choices on the same proposal are one row: a repeated
click returns it and counts nothing again.

The proposal's text (the rationale, the hypothesis's statement and quote) is
the model's output, and is returned as data to show, never as markup.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models
from ..db_roles import ai_schema_for
from . import research_trials, strategy_registry
from .strategy_spec import SPEC_SCHEME

REJECTION_LENGTH = 500
PARAMS = {"ma_crossover": ("fast", "slow"), "momentum": ("lookback", "n_long", "n_short"),
          "mean_reversion": ("window", "n_std_centi")}


class ProposalError(ValueError):
    """A proposal request that cannot be honoured."""


class ProposalNotFound(ProposalError):
    """No proposal by that id."""


class NotJSON(ProposalError):
    """The choices cannot be written as JSON (NaN, infinity, nesting too deep)."""


class NotProposed(ProposalError):
    """The proposal holds no signal to accept (the model found none, or its
    answer was refused, truncated or invalid)."""


@dataclass(frozen=True)
class Acceptance:
    row: models.ProposalAcceptance
    created: bool


def _ai(db: Session) -> str:
    schema = ai_schema_for(db.execute(text("SELECT current_schema()")).scalar())
    return '"' + schema.replace('"', '""') + '"'


def _select(db: Session) -> str:
    q = _ai(db)
    return f"""
        SELECT p.id, p.status, p.error, p.template, p.fast, p.slow, p.lookback, p.n_long, p.n_short,
               p."window", p.n_std_centi, p.allow_short, p.rationale, p.prompt_version,
               p.requested_model, p.response_model, p.created_at,
               h.statement, h.evidence_quote, h.asset_class, h.signal_family, h.direction, h.horizon,
               h.reported_metric, h.reported_value, h.model_confidence, h.rationale AS hypothesis_rationale,
               d.source, d.source_id, d.title, d.reuse_class
        FROM {q}.proposals p
        JOIN {q}.hypotheses h ON h.extraction_id = p.extraction_id AND h.ordinal = p.ordinal
        JOIN {q}.extractions e ON e.id = p.extraction_id
        JOIN {q}.documents d ON d.id = e.document_id"""


def signal_of(row) -> dict | None:
    """The DSL signal a proposal row holds, or None for one with none."""
    if row.template is None:
        return None
    return {"template": row.template, **{name: getattr(row, name) for name in PARAMS[row.template]}}


def view(row) -> dict:
    """A proposal as the API reports it, with the hypothesis it is for and
    the document that hypothesis came from."""
    return {
        "id": row.id,
        "status": row.status,
        "error": row.error,
        "signal": signal_of(row),
        "allow_short": row.allow_short,
        "rationale": row.rationale,
        "prompt_version": row.prompt_version,
        "requested_model": row.requested_model,
        "response_model": row.response_model,
        "created_at": row.created_at.astimezone(dt.timezone.utc).isoformat(),
        "hypothesis": {
            "statement": row.statement, "evidence_quote": row.evidence_quote,
            "asset_class": row.asset_class, "signal_family": row.signal_family,
            "direction": row.direction, "horizon": row.horizon,
            "reported_metric": row.reported_metric, "reported_value": row.reported_value,
            "model_confidence": row.model_confidence, "rationale": row.hypothesis_rationale,
        },
        "document": {"source": row.source, "source_id": row.source_id, "title": row.title,
                     "reuse_class": row.reuse_class},
    }


def list_proposals(db: Session, *, status: str | None = "proposed", limit: int = 50,
                   before: dt.datetime | None = None) -> list[dict]:
    """Proposals, newest first; only those with ``status`` unless it is None,
    and only those created before ``before`` (the last one of the page before)."""
    where, params = [], {"limit": limit}
    if status is not None:
        where.append("p.status = :status")
        params["status"] = status
    if before is not None:
        where.append("p.created_at < :before")
        params["before"] = before
    sql = _select(db) + (" WHERE " + " AND ".join(where) if where else "") + \
        " ORDER BY p.created_at DESC, p.id LIMIT :limit"
    return [view(row) for row in db.execute(text(sql), params)]


def _get(db: Session, proposal_id: str):
    row = db.execute(text(_select(db) + " WHERE p.id = :id"), {"id": proposal_id}).one_or_none()
    if row is None:
        raise ProposalNotFound(proposal_id)
    return row


def get(db: Session, proposal_id: str) -> dict:
    return view(_get(db, proposal_id))


def candidate(row, choice: dict[str, Any]) -> dict:
    """The spec a click asks for: the proposal's signal and ``allow_short``,
    the person's ``choice`` of everything else, and the DSL's fixed fields."""
    signal = signal_of(row)
    if signal is None or row.status != "proposed":
        raise NotProposed(f"proposal {row.id} is {row.status}, not proposed")
    return {"dsl": SPEC_SCHEME, "signal": signal, "allow_short": row.allow_short,
            "execution": "next_bar_close", **choice}


def candidate_sha256(spec: dict) -> str:
    """The hash that makes one click of the same choices one row. Not the
    strategy's version id: a refused spec has none, and the DSL's canonical
    form refuses the very values (such as floats) a refused spec may hold."""
    try:
        data = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise NotJSON(f"the choices are not plain JSON: {exc}") from None
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def _rejection(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors(include_url=False, include_context=False, include_input=False):
        loc = ".".join(str(part) for part in error["loc"])
        parts.append(f"{loc}: {error['msg']}" if loc else error["msg"])
    reason = "; ".join(parts) or "invalid spec"
    return reason if len(reason) <= REJECTION_LENGTH else reason[:REJECTION_LENGTH - 3] + "..."


def _existing(db: Session, user_id: str, proposal_id: str, candidate_sha256: str):
    return db.execute(select(models.ProposalAcceptance).where(
        models.ProposalAcceptance.user_id == user_id,
        models.ProposalAcceptance.proposal_id == proposal_id,
        models.ProposalAcceptance.candidate_sha256 == candidate_sha256)).scalar_one_or_none()


def accept(db: Session, user_id: str, proposal_id: str, choice: dict[str, Any]) -> Acceptance:
    """Record ``user_id``'s click on a proposal with their ``choice`` (a
    validated schemas.ProposalAcceptRequest as a dict, its universe already
    canonical) in the caller's transaction, and register the spec if the DSL
    accepts it. Raises ProposalNotFound, NotProposed or NotJSON and writes
    nothing for a click that is not a trial."""
    row = _get(db, proposal_id)
    spec = candidate(row, choice)
    digest = candidate_sha256(spec)
    family = research_trials.family_hash(row.template, choice["universe"]["symbols"])
    found = _existing(db, user_id, proposal_id, digest)
    if found is not None:
        return Acceptance(found, created=False)
    savepoint = db.begin_nested()
    try:
        try:
            version_id, rejection = strategy_registry.register(db, spec, user_id=user_id).version_id, None
        except ValidationError as exc:
            version_id, rejection = None, _rejection(exc)
        acceptance = models.ProposalAcceptance(
            user_id=user_id, proposal_id=proposal_id, family_hash=family, candidate_sha256=digest,
            status="accepted" if version_id else "refused", strategy_version_id=version_id,
            rejection=rejection, created_at=dt.datetime.now(dt.timezone.utc))
        db.add(acceptance)
        db.flush()
        savepoint.commit()
    except IntegrityError:
        # Another click with the same choices won the race: it is this one.
        savepoint.rollback()
        found = _existing(db, user_id, proposal_id, digest)
        if found is None:
            raise
        return Acceptance(found, created=False)
    return Acceptance(acceptance, created=True)


def acceptance_view(row: models.ProposalAcceptance) -> dict:
    """A click as the API reports it."""
    return {
        "id": row.id,
        "proposal_id": row.proposal_id,
        "status": row.status,
        "strategy_version_id": row.strategy_version_id,
        "rejection": row.rejection,
        "family_hash": row.family_hash,
        "candidate_sha256": row.candidate_sha256,
        "created_at": row.created_at.astimezone(dt.timezone.utc).isoformat(),
    }
