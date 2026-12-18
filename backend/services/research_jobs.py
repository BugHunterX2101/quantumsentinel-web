# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — research job queue.

Research is CPU-heavy and slow (market-data downloads, parameter searches),
so the API only records a job here and returns; a worker process
(``python -m backend.worker``) claims it, runs the computation in a child
process and stores the outcome. Clients poll ``GET /api/research/jobs/{id}``.

Every state change is a compare-and-set UPDATE, so concurrent workers and
API processes never apply conflicting transitions:

    queued --claim--> running --complete--> succeeded
                         |     --fail-----> failed
                         |     --cancel---> cancelled
                         +--lease expired--> queued again (or failed after
                                             max_attempts runs)
    queued --cancel--> cancelled

A worker owns a running job only while its lease is current. Each write it
makes is conditional on (worker_id, attempts, status='running'), so a worker
that was presumed dead and replaced can never overwrite the newer attempt.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import json
import math
import re
import contextlib
import threading
from dataclasses import dataclass

import numpy as np
from fastapi.encoders import jsonable_encoder
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models, schemas
from ..config import (RESEARCH_JOB_MAX_ATTEMPTS, RESEARCH_JOB_RETENTION_DAYS,
                      RESEARCH_MAX_ACTIVE_JOBS_PER_USER, RESEARCH_PIPELINE_DAILY_JOBS)
from . import dataset_registry, research_pipelines, research_trials, security_service
from .research_pipelines import JobRefused
from .research_tasks import TaskError

QUEUED, RUNNING, SUCCEEDED, FAILED, CANCELLED = "queued", "running", "succeeded", "failed", "cancelled"
ACTIVE = (QUEUED, RUNNING)
TERMINAL = (SUCCEEDED, FAILED, CANCELLED)

# A worker that has not heartbeated for this long is not counted as online.
WORKER_ONLINE_SECONDS = 30

# Conditional UPDATE/DELETE statements here are decided by the database. Every
# caller commits right after, which expires the loaded objects anyway, so
# skip SQLAlchemy's in-memory re-evaluation of their criteria.
_UNSYNCED = {"synchronize_session": False}


# The worker tiers, and the process roles (config.PROCESS_ROLE) whose workers
# make up each. A job kind names the one tier that claims it:
# * RESEARCH: the API (its embedded worker inherits the API's environment)
#   and the research-worker service. They never see the holdout.
# * EVALUATOR: the research evaluator, which grades strategies on the holdout
#   the research tier never may see (R1-5b).
# * RUNTIME: the strategy runtime, which runs approved strategy versions on
#   new sessions (R7-3). The holdout seal would blind a research job to
#   every new bar, so these run in a tier of their own.
RESEARCH, EVALUATOR, RUNTIME = "research", "evaluator", "strategy-runtime"
RESEARCH_ROLES = ("api", "research-worker")
EVALUATOR_ROLE = "research-evaluator"
RUNTIME_ROLE = "strategy-runtime"
TIER_ROLES: dict[str, tuple[str, ...]] = {
    RESEARCH: RESEARCH_ROLES,
    EVALUATOR: (EVALUATOR_ROLE,),
    RUNTIME: (RUNTIME_ROLE,),
}


@dataclass(frozen=True)
class JobKind:
    schema: type
    target: str          # "module:function" run in the job process
    audit_action: str
    # "module:function"(db, job, result, audit) run in the worker process
    # when the task succeeds, inside the transaction that stores the result:
    # it may write rows and returns (result, (resource_type, resource_id),
    # audit); a TaskError fails the job instead, recording nothing.
    finalize: str | None = None
    # The task reads prices (research_tasks.uses_market_data): the worker
    # registers the snapshot it took and names the datasets in the result
    # and audit event (dataset_registry.record_market_data).
    market_data: bool = False
    # "module:function"(db, job) run in the worker process before the job
    # process runs the task: it reads what the task needs from the database
    # (the job process has none) and returns it, a dict the task takes as its
    # second argument. A TaskError fails the job before it runs.
    prepare: str | None = None
    # The worker tier that claims it (TIER_ROLES): RESEARCH, EVALUATOR for a
    # kind that grades a strategy on its holdout (R1-5b), or RUNTIME for one
    # that runs an approved strategy (R7-3). Each tier claims only its own
    # kinds (claimable_kinds).
    tier: str = RESEARCH
    # The job spends its attempt as it starts (holdout_evaluation.inputs), so
    # a worker shutting down fails it instead of handing it back, which would
    # run it again.
    attempt_spent_at_start: bool = False
    # Attempts a job of the kind gets, or None for RESEARCH_JOB_MAX_ATTEMPTS.
    # A holdout evaluation gets one: its attempt is spent once it starts.
    max_attempts: int | None = None
    # The task reads prices past the dataset holdouts: the worker applies no
    # holdout starts to it and complete() requires it to report none. Only a
    # strategy-runtime kind that reads market data may (a shadow session reads
    # the newest bars, which a holdout always covers; R7-3b), so the research
    # and evaluator tiers stay sealed whatever a kind says.
    unsealed: bool = False

    def __post_init__(self):
        if self.unsealed and (self.tier != RUNTIME or not self.market_data):
            raise ValueError("only a strategy-runtime kind that reads market data may read past the holdouts")


_TASKS = "backend.services.research_tasks"
_EXPERIMENTS = "backend.services.experiment_registry"
_STRATEGIES = "backend.services.strategy_registry"
_MATRIX = "backend.services.trial_matrix"
_VALIDATION = "backend.services.strategy_validation"
_HOLDOUT = "backend.services.holdout_evaluation"
_SHADOW = "backend.services.shadow_runs"
KINDS: dict[str, JobKind] = {
    "ma_backtest": JobKind(schemas.BacktestRequest, f"{_TASKS}:ma_backtest", "BACKTEST_COMPLETED",
                           market_data=True),
    "advanced_backtest": JobKind(schemas.AdvancedBacktestRequest, f"{_TASKS}:advanced_backtest",
                                 "ADVANCED_BACKTEST", market_data=True),
    "walk_forward": JobKind(schemas.WalkForwardRequest, f"{_TASKS}:walk_forward", "WALK_FORWARD",
                            market_data=True),
    "event_backtest": JobKind(schemas.EventBacktestRequest, f"{_TASKS}:event_backtest", "EVENT_BACKTEST",
                              market_data=True),
    "alpha": JobKind(schemas.AlphaResearchRequest, f"{_TASKS}:alpha_research", "ALPHA_RESEARCH",
                     market_data=True),
    "factor_model": JobKind(schemas.FactorModelRequest, f"{_TASKS}:factor_model", "FACTOR_MODEL",
                            market_data=True),
    "correlation": JobKind(schemas.CorrelationRequest, f"{_TASKS}:correlation", "CORRELATION_ANALYSIS",
                           market_data=True),
    "optimize": JobKind(schemas.PortfolioOptRequest, f"{_TASKS}:portfolio_optimization", "PORTFOLIO_OPT",
                        market_data=True),
    "regime": JobKind(schemas.RegimeDetectionRequest, f"{_TASKS}:regime_detection", "REGIME_DETECTION",
                      market_data=True),
    "neutral_strategy": JobKind(schemas.NeutralStrategyRequest, f"{_TASKS}:neutral_strategy",
                                "NEUTRAL_STRATEGY", market_data=True),
    "pairs_trading": JobKind(schemas.PairsTradingRequest, f"{_TASKS}:pairs_trading", "PAIRS_TRADING",
                             market_data=True),
    "latency_benchmark": JobKind(schemas.LatencyBenchmarkRequest, f"{_TASKS}:latency_benchmark",
                                 "LATENCY_BENCHMARK", market_data=True),
    "report": JobKind(schemas.ReportRequest, f"{_TASKS}:research_report", "RESEARCH_REPORT",
                      market_data=True),
    "stat_test": JobKind(schemas.StatTestJob, f"{_TASKS}:statistical_tests", "STAT_TEST"),
    "experiment_run": JobKind(schemas.ExperimentJob, f"{_TASKS}:experiment_execution", "EXPERIMENT_RUN",
                              f"{_EXPERIMENTS}:finalize_run_job"),
    "experiment_validate": JobKind(schemas.ExperimentJob, f"{_TASKS}:experiment_execution",
                                   "EXPERIMENT_VALIDATED", f"{_EXPERIMENTS}:finalize_validate_job"),
    "experiment_replay": JobKind(schemas.ExperimentJob, f"{_TASKS}:experiment_execution",
                                 "EXPERIMENT_REPLAYED", f"{_EXPERIMENTS}:finalize_replay_job"),
    "dataset_snapshot": JobKind(schemas.DatasetSnapshotRequest, f"{_TASKS}:dataset_snapshot", "DATASET_SNAPSHOT",
                                "backend.services.dataset_registry:finalize_snapshot_job"),
    "strategy_backtest": JobKind(schemas.StrategyBacktestJob, f"{_TASKS}:strategy_backtest", "STRATEGY_BACKTEST",
                                 f"{_STRATEGIES}:finalize_backtest_job", market_data=True,
                                 prepare=f"{_STRATEGIES}:backtest_inputs"),
    "validation_matrix": JobKind(schemas.ValidationMatrixJob, f"{_TASKS}:validation_matrix", "VALIDATION_MATRIX",
                                 f"{_MATRIX}:finalize_matrix_job", market_data=True,
                                 prepare=f"{_MATRIX}:matrix_inputs"),
    "strategy_validation": JobKind(schemas.StrategyValidationJob, f"{_TASKS}:strategy_validation",
                                   "STRATEGY_VALIDATION", f"{_VALIDATION}:finalize_validation_job",
                                   market_data=True, prepare=f"{_MATRIX}:matrix_inputs"),
    # Not market_data: it reads only the evaluation's stored datasets, sets
    # its own cut, and the worker hands it no holdout starts.
    "final_evaluation": JobKind(schemas.FinalEvaluationJob, f"{_TASKS}:final_evaluation", "HOLDOUT_EVALUATION",
                                f"{_HOLDOUT}:finalize_job", prepare=f"{_HOLDOUT}:inputs", tier=EVALUATOR,
                                attempt_spent_at_start=True, max_attempts=1),
    # One session of a started deployment, in the strategy runtime. It reads
    # the newest bars, which a holdout always covers (unsealed), and only
    # from a snapshot it takes. A session refused as not ready (409) is
    # queued again by the scheduler, not retried by the worker.
    "shadow_session": JobKind(schemas.ShadowSessionJob, f"{_SHADOW}:shadow_session", "SHADOW_SESSION",
                              f"{_SHADOW}:finalize_job", market_data=True, prepare=f"{_SHADOW}:inputs",
                              tier=RUNTIME, unsealed=True),
}


def claimable_kinds(role: str) -> tuple[str, ...]:
    """The job kinds a worker running as ``role`` may claim: its tier's.

    Fail-closed: a role in no tier claims nothing, a kind naming no tier is
    claimed by no one, and no role claims a kind this code does not know (a
    newer release's job stays queued for a worker that knows it, instead of
    being failed by one that does not).
    """
    return tuple(sorted(name for name, kind in KINDS.items() if role in TIER_ROLES.get(kind.tier, ())))


def claiming_roles(kind_name: str) -> tuple[str, ...]:
    """The worker roles that claim jobs of this kind (none for an unknown kind)."""
    kind = KINDS.get(kind_name)
    return TIER_ROLES.get(kind.tier, ()) if kind is not None else ()


def _pool(kind_name: str) -> tuple[str, ...]:
    """The kinds claimed by the same workers as ``kind_name``."""
    kind = KINDS.get(kind_name)
    if kind is None:
        return (kind_name,)
    return tuple(sorted(name for name, other in KINDS.items() if other.tier == kind.tier))


class QueueFull(Exception):
    """The user already has the maximum number of active jobs."""

    def __init__(self, active: int, limit: int):
        super().__init__(f"You already have {active} research jobs queued or running "
                         f"(limit {limit}). Wait for one to finish or cancel one.")
        self.active, self.limit = active, limit


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _aware(value: dt.datetime | None) -> dt.datetime | None:
    # SQLite returns naive datetimes; every stored value is UTC.
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=dt.timezone.utc)
    return value


def _iso(value: dt.datetime | None) -> str | None:
    value = _aware(value)
    return value.isoformat() if value else None


def json_safe(value):
    """Encode a task result exactly as the API used to (FastAPI's encoder),
    plus numpy types, with non-finite floats as null (JSON has no NaN)."""
    encoded = jsonable_encoder(value, custom_encoder={
        np.ndarray: lambda a: a.tolist(),
        np.generic: lambda v: v.item(),
    })
    return _finite(encoded)


def _finite(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


# --------------------------------------------------------------------------
# API side
# --------------------------------------------------------------------------

# Orders the active-job count and insert between threads of one process;
# the user-row lock below extends that across processes.
_enqueue_lock = threading.Lock()


IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9_-]{8,128}")   # the order desk's policy
STAGE = re.compile(r"[a-z][a-z0-9_]{0,63}")


class IdempotencyConflict(JobRefused):
    def __init__(self):
        super().__init__(409, "Idempotency-Key was already used for a different research job")


def request_fingerprint(method: str, path: str, query: str, body: bytes) -> str:
    """What a client sent, as a sha256: the method, path, query and body (a
    JSON body canonically, so key order and spacing do not matter). An
    idempotent retry is matched on this, not on the job's params: an
    endpoint fills params from server state at request time (stat-test's
    trial count, a tag's strategy version), which may have moved by the
    retry."""
    try:
        content = json.dumps(json.loads(body), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (UnicodeDecodeError, ValueError):
        content = body.hex()
    canonical = json.dumps([method.upper(), path, query, content], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _params_fingerprint(kind: str, params: dict) -> str:
    """The fingerprint of a job queued outside an HTTP request: its kind and
    params."""
    return hashlib.sha256(json.dumps([kind, params], sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def enqueue(db: Session, user_id: str, kind: str, params: dict,
            same_as: tuple[str, ...] = (), *, pipeline_id: str | None = None,
            stage: str | None = None, idempotency_key: str | None = None,
            request_hash: str | None = None) -> models.ResearchJob:
    """Queue a job, or raise QueueFull when the user is at their active limit
    (which a strategy-runtime kind is outside: ``_outside_limit``).

    With ``same_as`` (names of params fields), a queued or running job of
    this kind in the same pipeline (or outside any, like this one) whose
    params match on all of them is returned instead of queueing a duplicate.

    With ``pipeline_id``, the job spends one job of that pipeline's budget
    and of the user's daily pipeline budget (research_pipelines.charge), or
    is refused with JobRefused; ``stage`` names the step of the pipeline it
    runs.

    With ``idempotency_key``, a job this user queued under the same key is
    returned instead (whatever its status, while it is kept), spending
    nothing, if it is the same request: same kind, pipeline, stage and
    ``request_hash`` (request_fingerprint of what the client sent; for a
    job queued outside a request, the hash of its kind and params). A
    different request under a used key is refused (IdempotencyConflict). A job ``same_as`` returns keeps its own key (if
    any): the new key is not recorded on it.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown research job kind {kind!r}")
    if idempotency_key is not None and not IDEMPOTENCY_KEY.fullmatch(idempotency_key):
        raise JobRefused(400, "invalid Idempotency-Key")
    if stage is not None and (pipeline_id is None or not STAGE.fullmatch(stage)):
        raise ValueError(f"invalid pipeline stage {stage!r}")
    params = json_safe(params)
    if idempotency_key is None:
        request_hash = None
    elif request_hash is None:
        request_hash = _params_fingerprint(kind, params)
    # The user's row lock serialises one user's enqueues, so the key lookup
    # below sees any job an earlier request queued under it. The unique index
    # is a backstop: if another path ever inserted first, the retry finds it.
    for attempt in (1, 2):
        with _enqueue_lock:
            try:
                job = _enqueue_locked(db, user_id, kind, params, same_as, pipeline_id, stage, idempotency_key,
                                      request_hash)
                db.commit()
            except IntegrityError:
                db.rollback()
                if idempotency_key is None or attempt == 2:
                    raise
                continue
            except Exception:
                db.rollback()
                raise
        db.refresh(job)
        return job
    raise AssertionError("unreachable")


def _same_request(job: models.ResearchJob, kind: str, request_hash: str, pipeline_id: str | None,
                  stage: str | None) -> bool:
    return (job.kind == kind and job.request_hash == request_hash and job.pipeline_id == pipeline_id
            and job.stage == stage)


def _lock_user(db: Session, user_id: str) -> None:
    db.execute(text("SELECT id FROM users WHERE id = :uid FOR UPDATE"), {"uid": user_id})


@contextlib.contextmanager
def queue_transaction(db: Session, user_id: str):
    """One transaction that holds this process's enqueue lock and the user's
    row lock, as ``enqueue`` does: committed when the block ends, rolled back
    if it raises. For code that queues on a user's behalf outside
    ``enqueue`` (research_sweeps), so it is serialised with every enqueue of
    that user."""
    with _enqueue_lock:
        try:
            _lock_user(db, user_id)
            yield
            db.commit()
        except Exception:
            db.rollback()
            raise


def _outside_limit() -> tuple[str, ...]:
    """The kinds RESEARCH_MAX_ACTIVE_JOBS_PER_USER does not cover: the
    strategy runtime's. The limit bounds a user's share of the research and
    evaluator workers, which never run them. Only the shadow scheduler queues
    one (no endpoint takes a kind from a request), for a deployment a person
    started under an approval, and at most one per deployment at a time
    (shadow_scheduler.due). Counted, a user's research would hold back their
    own sessions until they missed their deadlines (design review 3.3 and
    decision 7), and a session would take a research slot."""
    return tuple(sorted(name for name, kind in KINDS.items() if kind.tier == RUNTIME))


def active_jobs(db: Session, user_id: str) -> int:
    """The user's queued and running jobs, which RESEARCH_MAX_ACTIVE_JOBS_PER_USER caps:
    all but the strategy runtime's (``_outside_limit``)."""
    return int(db.execute(
        select(func.count()).select_from(models.ResearchJob).where(
            models.ResearchJob.user_id == user_id,
            models.ResearchJob.status.in_(ACTIVE),
            models.ResearchJob.kind.not_in(_outside_limit()))
    ).scalar() or 0)


def insert_prepaid(db: Session, user_id: str, kind: str, params: dict, pipeline_id: str,
                   stage: str) -> models.ResearchJob:
    """Queue a pipeline job its pipeline has already paid for, inside a
    ``queue_transaction`` of the user: research_sweeps charges a sweep's
    pipeline for every candidate when the sweep is created and queues them
    here as slots free. Nothing is charged; the pipeline must still be open
    (PipelineClosed) and the active-job limit still applies (QueueFull).
    Only that service calls this: no request header or parameter reaches
    it."""
    if kind not in KINDS:
        raise ValueError(f"unknown research job kind {kind!r}")
    if not pipeline_id or not STAGE.fullmatch(stage or ""):
        raise ValueError(f"a prepaid job needs a pipeline and a stage, not {pipeline_id!r}, {stage!r}")
    if research_pipelines.lock_open(db, pipeline_id) is None:
        raise research_pipelines.PipelineClosed()
    active = active_jobs(db, user_id)
    if active >= RESEARCH_MAX_ACTIVE_JOBS_PER_USER:
        raise QueueFull(active, RESEARCH_MAX_ACTIVE_JOBS_PER_USER)
    return _insert_job(db, user_id, kind, json_safe(params), pipeline_id, stage, None, None)


def _insert_job(db: Session, user_id: str, kind: str, params: dict, pipeline_id: str | None,
                stage: str | None, idempotency_key: str | None, request_hash: str | None) -> models.ResearchJob:
    job = models.ResearchJob(user_id=user_id, kind=kind, params_json=params, status=QUEUED,
                             max_attempts=KINDS[kind].max_attempts or RESEARCH_JOB_MAX_ATTEMPTS,
                             pipeline_id=pipeline_id, stage=stage, idempotency_key=idempotency_key,
                             request_hash=request_hash)
    db.add(job)
    db.flush()
    return job


def _enqueue_locked(db: Session, user_id: str, kind: str, params: dict, same_as: tuple[str, ...],
                    pipeline_id: str | None, stage: str | None,
                    idempotency_key: str | None, request_hash: str | None) -> models.ResearchJob:
    _lock_user(db, user_id)
    if idempotency_key is not None:
        earlier = db.execute(select(models.ResearchJob).where(
            models.ResearchJob.user_id == user_id,
            models.ResearchJob.idempotency_key == idempotency_key)).scalar_one_or_none()
        if earlier is not None:
            if not _same_request(earlier, kind, request_hash, pipeline_id, stage):
                raise IdempotencyConflict()
            return earlier
    if same_as:
        duplicate = next((existing for existing in db.execute(
            select(models.ResearchJob).where(
                models.ResearchJob.user_id == user_id, models.ResearchJob.kind == kind,
                models.ResearchJob.status.in_(ACTIVE),
                models.ResearchJob.pipeline_id.is_(None) if pipeline_id is None
                else models.ResearchJob.pipeline_id == pipeline_id)
            .order_by(models.ResearchJob.created_at)).scalars()
            if all((existing.params_json or {}).get(f) == params.get(f) for f in same_as)), None)
        if duplicate is not None:
            return duplicate
    if kind not in _outside_limit():
        active = active_jobs(db, user_id)
        if active >= RESEARCH_MAX_ACTIVE_JOBS_PER_USER:
            raise QueueFull(active, RESEARCH_MAX_ACTIVE_JOBS_PER_USER)
    if pipeline_id is not None:
        research_pipelines.charge(db, user_id, pipeline_id, RESEARCH_PIPELINE_DAILY_JOBS, utcnow().date())
    return _insert_job(db, user_id, kind, params, pipeline_id, stage, idempotency_key, request_hash)


def get_for_user(db: Session, user_id: str, job_id: str) -> models.ResearchJob | None:
    job = db.get(models.ResearchJob, job_id)
    return job if job is not None and job.user_id == user_id else None


def list_for_user(db: Session, user_id: str, limit: int = 20) -> list[models.ResearchJob]:
    return list(db.execute(
        select(models.ResearchJob).where(models.ResearchJob.user_id == user_id)
        .order_by(models.ResearchJob.created_at.desc()).limit(limit)
    ).scalars())


def request_cancel(db: Session, user_id: str, job_id: str) -> models.ResearchJob | None:
    """Cancel a queued job now; ask a running one's worker to stop it.

    A running job stops at the worker's next check (within seconds). If it
    finishes before that check, it keeps its result.
    """
    job = get_for_user(db, user_id, job_id)
    if job is None:
        return None
    if job.status == QUEUED:
        done = db.execute(
            update(models.ResearchJob).execution_options(**_UNSYNCED)
            .where(models.ResearchJob.id == job_id, models.ResearchJob.status == QUEUED)
            .values(status=CANCELLED, finished_at=utcnow())
        ).rowcount
        db.commit()
        db.refresh(job)
        if done:
            return job
    if job.status == RUNNING:
        db.execute(update(models.ResearchJob).execution_options(**_UNSYNCED)
                   .where(models.ResearchJob.id == job_id, models.ResearchJob.status == RUNNING)
                   .values(cancel_requested=True))
        db.commit()
        db.refresh(job)
    return job


def workers_online(db: Session, roles: tuple[str, ...]) -> int:
    """Live workers that run as one of ``roles``."""
    if not roles:
        return 0
    cutoff = utcnow() - dt.timedelta(seconds=WORKER_ONLINE_SECONDS)
    return int(db.execute(
        select(func.count()).select_from(models.ResearchWorker)
        .where(models.ResearchWorker.last_seen_at >= cutoff, models.ResearchWorker.role.in_(roles))
    ).scalar() or 0)


def view(db: Session, job: models.ResearchJob, include_result: bool = True) -> dict:
    """The job as the API reports it."""
    out = {
        "job_id": job.id,
        "kind": job.kind,
        "status": job.status,
        "cancel_requested": bool(job.cancel_requested),
        "attempts": job.attempts,
        "created_at": _iso(job.created_at),
        "started_at": _iso(job.started_at),
        "finished_at": _iso(job.finished_at),
        "poll_url": f"/api/research/jobs/{job.id}",
    }
    if job.pipeline_id is not None:
        out["pipeline_id"], out["stage"] = job.pipeline_id, job.stage
    if job.status in ACTIVE:
        # Only the workers that may claim it, its kind's tier: no evaluator
        # or runtime runs a research job, and nothing runs a kind this build
        # does not know.
        out["workers_online"] = workers_online(db, claiming_roles(job.kind))
    if job.status == QUEUED:
        # Only jobs the same workers claim are ahead of this one.
        out["queue_position"] = 1 + int(db.execute(
            select(func.count()).select_from(models.ResearchJob).where(
                models.ResearchJob.status == QUEUED,
                models.ResearchJob.kind.in_(_pool(job.kind)),
                models.ResearchJob.created_at < job.created_at)
        ).scalar() or 0)
    if job.status == FAILED:
        out["error"] = {"status_code": job.error_status or 500,
                        "detail": job.error_detail or "Research job failed"}
        if job.error_code is not None:
            out["error"]["code"] = job.error_code
    if job.status == SUCCEEDED and include_result:
        out["result"] = job.result_json
    return out


def queue_stats(db: Session) -> dict:
    counts = dict(db.execute(
        select(models.ResearchJob.status, func.count()).where(models.ResearchJob.status.in_(ACTIVE))
        .group_by(models.ResearchJob.status)
    ).all())
    oldest = _aware(db.execute(
        select(func.min(models.ResearchJob.created_at)).where(models.ResearchJob.status == QUEUED)
    ).scalar())
    return {
        "queued": int(counts.get(QUEUED, 0)),
        "running": int(counts.get(RUNNING, 0)),
        "oldest_queued_seconds": round((utcnow() - oldest).total_seconds(), 1) if oldest else None,
        "workers_online": workers_online(db, TIER_ROLES[RESEARCH]),
        "evaluators_online": workers_online(db, TIER_ROLES[EVALUATOR]),
        "runtimes_online": workers_online(db, TIER_ROLES[RUNTIME]),
    }


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------

def claim_next(db: Session, worker_id: str, lease_seconds: float,
               role: str) -> models.ResearchJob | None:
    """Atomically take the oldest queued job a worker running as ``role`` may
    run (claimable_kinds), or return None."""
    kinds = claimable_kinds(role)
    if not kinds:
        return None
    for _ in range(5):
        # SKIP LOCKED: workers polling together each take a different job
        # instead of queueing on the same row. The kind filter is part of the
        # locking read, so a job another role runs is never claimed, not even
        # briefly: a claim spends one of the job's attempts.
        query = (select(models.ResearchJob.id).where(models.ResearchJob.status == QUEUED,
                                                     models.ResearchJob.kind.in_(kinds))
                 .order_by(models.ResearchJob.created_at).limit(1).with_for_update(skip_locked=True))
        job_id = db.execute(query).scalar()
        if job_id is None:
            db.rollback()
            return None
        now = utcnow()
        claimed = db.execute(
            update(models.ResearchJob).execution_options(**_UNSYNCED)
            .where(models.ResearchJob.id == job_id, models.ResearchJob.status == QUEUED)
            .values(status=RUNNING, worker_id=worker_id, attempts=models.ResearchJob.attempts + 1,
                    started_at=now, lease_expires_at=now + dt.timedelta(seconds=lease_seconds))
        ).rowcount
        db.commit()
        if claimed:
            job = db.get(models.ResearchJob, job_id)
            db.refresh(job)
            return job
        # Another worker claimed it between the read and the update: retry.
    return None


def _resolve(target: str):
    module_name, _, attr = target.partition(":")
    return getattr(importlib.import_module(module_name), attr)


def _owned(job: models.ResearchJob, worker_id: str, attempt: int):
    return (models.ResearchJob.id == job.id, models.ResearchJob.worker_id == worker_id,
            models.ResearchJob.attempts == attempt, models.ResearchJob.status == RUNNING)


def renew_lease(db: Session, job: models.ResearchJob, worker_id: str, attempt: int,
                lease_seconds: float) -> str:
    """Extend the lease. Returns "ok", "cancel" (cancellation requested) or
    "lost" (the job is no longer this worker's)."""
    renewed = db.execute(
        update(models.ResearchJob).execution_options(**_UNSYNCED).where(*_owned(job, worker_id, attempt))
        .values(lease_expires_at=utcnow() + dt.timedelta(seconds=lease_seconds))
    ).rowcount
    db.commit()
    if not renewed:
        return "lost"
    return "cancel" if cancel_requested(db, job.id) else "ok"


def cancel_requested(db: Session, job_id: str) -> bool:
    """Whether the job's owner asked to stop it. A read only, cheap enough
    for the worker to check every tick between lease renewals."""
    requested = db.execute(select(models.ResearchJob.cancel_requested)
                           .where(models.ResearchJob.id == job_id)).scalar()
    db.commit()  # end the read transaction; never sit idle in one
    return bool(requested)


def _finish(db: Session, job: models.ResearchJob, worker_id: str, attempt: int, **values) -> bool:
    return bool(db.execute(
        update(models.ResearchJob).execution_options(**_UNSYNCED).where(*_owned(job, worker_id, attempt))
        .values(finished_at=utcnow(), lease_expires_at=None, **values)
    ).rowcount)


def complete(db: Session, job: models.ResearchJob, worker_id: str, attempt: int,
             result: dict, audit: dict, trials: dict | None) -> bool:
    """Store a successful result with its side effects (the kind's finalizer,
    if any, records them in the same transaction). False if the job is no
    longer this worker's (nothing is stored then, apart from trials: the
    configurations were evaluated whether or not the result is kept). A
    finalizer that refuses the outcome fails the job instead."""
    kind = KINDS[job.kind]
    result = dict(result)
    if trials:
        result["trial_family"] = trials["family"]
        result["trials_in_family"] = research_trials.record(
            db, job.user_id, trials["family"], trials["configs"], trials["source"])
    resource_type, resource_id = "research", None
    try:
        if kind.market_data:
            result, audit = dataset_registry.record_market_data(db, job, result, audit, sealed=not kind.unsealed)
        if kind.finalize is not None:
            result, (resource_type, resource_id), audit = _resolve(kind.finalize)(db, job, result, audit)
        if job.kind == "ma_backtest":
            # The dashboard backtest keeps its history row, as before.
            result = json_safe(result)
            record = models.Backtest(
                user_id=job.user_id, initial_capital=result["initial_capital"],
                final_capital=result["final_capital"], sharpe_ratio=result["sharpe_ratio"],
                max_drawdown=result["max_drawdown"], win_rate=result["win_rate"],
                total_trades=result["total_trades"], result_json=result)
            db.add(record)
            db.flush()
            result = {"id": record.id, **result}
            resource_type, resource_id = "backtest", record.id
        if not _finish(db, job, worker_id, attempt, status=SUCCEEDED, result_json=json_safe(result)):
            db.rollback()
            return False
        db.commit()
    except TaskError as exc:
        # The finalizer refused the outcome (e.g. the experiment changed
        # while the job waited): nothing it wrote is kept; the job fails.
        db.rollback()
        return fail(db, job, worker_id, attempt, exc.status_code, exc.detail, exc.error_code)
    except Exception:
        db.rollback()
        raise
    security_service.write_audit_log(db, job.user_id, kind.audit_action, resource_type, resource_id,
                                     {**json_safe(audit), "job_id": job.id})
    return True


def fail(db: Session, job: models.ResearchJob, worker_id: str, attempt: int,
         status_code: int, detail: str, error_code: str | None = None) -> bool:
    done = _finish(db, job, worker_id, attempt, status=FAILED,
                   error_status=int(status_code), error_detail=str(detail)[:2000], error_code=error_code)
    db.commit()
    return done


def mark_cancelled(db: Session, job: models.ResearchJob, worker_id: str, attempt: int) -> bool:
    done = _finish(db, job, worker_id, attempt, status=CANCELLED)
    db.commit()
    return done


def release(db: Session, job: models.ResearchJob, worker_id: str, attempt: int) -> bool:
    """Hand an interrupted job back to the queue (worker shutting down);
    the interrupted run does not count as an attempt."""
    done = bool(db.execute(
        update(models.ResearchJob).execution_options(**_UNSYNCED).where(*_owned(job, worker_id, attempt))
        .values(status=QUEUED, worker_id=None, lease_expires_at=None,
                attempts=models.ResearchJob.attempts - 1)
    ).rowcount)
    db.commit()
    return done


WORKER_LOST_DETAIL = "The research worker stopped responding while running this job."


def reap_expired(db: Session) -> int:
    """Requeue (or fail, after max_attempts) running jobs whose lease lapsed."""
    now = utcnow()
    expired = db.execute(
        select(models.ResearchJob).where(models.ResearchJob.status == RUNNING,
                                         models.ResearchJob.lease_expires_at < now)
    ).scalars().all()
    reaped = 0
    for job in expired:
        stale = (models.ResearchJob.id == job.id, models.ResearchJob.status == RUNNING,
                 models.ResearchJob.worker_id == job.worker_id,
                 models.ResearchJob.attempts == job.attempts,
                 models.ResearchJob.lease_expires_at < now)
        if job.cancel_requested:
            values = dict(status=CANCELLED, finished_at=now, lease_expires_at=None)
        elif job.attempts < job.max_attempts:
            values = dict(status=QUEUED, worker_id=None, lease_expires_at=None)
        else:
            values = dict(status=FAILED, finished_at=now, lease_expires_at=None,
                          error_status=500, error_detail=WORKER_LOST_DETAIL)
        reaped += db.execute(update(models.ResearchJob).execution_options(**_UNSYNCED).where(*stale).values(**values)).rowcount
    db.commit()
    return reaped


def heartbeat_worker(db: Session, worker_id: str, hostname: str, pid: int,
                     current_job_id: str | None, role: str) -> None:
    now = utcnow()
    touched = db.execute(
        update(models.ResearchWorker).execution_options(**_UNSYNCED).where(models.ResearchWorker.id == worker_id)
        .values(last_seen_at=now, current_job_id=current_job_id, role=role)
    ).rowcount
    if not touched:
        db.add(models.ResearchWorker(id=worker_id, hostname=hostname[:255], pid=pid,
                                     started_at=now, last_seen_at=now, current_job_id=current_job_id,
                                     role=role))
    db.commit()


def remove_worker(db: Session, worker_id: str) -> None:
    db.execute(delete(models.ResearchWorker).execution_options(**_UNSYNCED).where(models.ResearchWorker.id == worker_id))
    db.commit()


def purge_finished(db: Session, retention_days: float = RESEARCH_JOB_RETENTION_DAYS) -> int:
    """Delete finished jobs past retention and workers gone for a day."""
    now = utcnow()
    purged = db.execute(
        delete(models.ResearchJob).execution_options(**_UNSYNCED).where(
            models.ResearchJob.status.in_(TERMINAL),
            models.ResearchJob.finished_at < now - dt.timedelta(days=retention_days))
    ).rowcount
    db.execute(delete(models.ResearchWorker).execution_options(**_UNSYNCED).where(
        models.ResearchWorker.last_seen_at < now - dt.timedelta(days=1)))
    db.commit()
    return purged
