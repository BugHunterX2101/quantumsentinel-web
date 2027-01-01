# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — ORM models (mirrors the PRD PostgreSQL schema, simplified)."""
import uuid
import datetime as dt

from sqlalchemy import (
    Column, String, Boolean, Date, DateTime, Numeric, Integer, BigInteger, Float, ForeignKey, Text, JSON,
    LargeBinary, UniqueConstraint, Sequence, Identity, Index, ForeignKeyConstraint, text,
)
from sqlalchemy.orm import relationship

from .database import Base


def gen_uuid() -> str:
    return str(uuid.uuid4())


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class User(Base):
    __tablename__ = "users"
    id = Column(String, primary_key=True, default=gen_uuid)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String, nullable=False)
    tier = Column(String, default="free")  # free | pro | enterprise
    beginner_mode = Column(Boolean, default=True)
    is_active = Column(Boolean, default=True)
    watchlist = Column(JSON, nullable=True)  # list[str] of ticker symbols; None → use default
    preferred_exchanges = Column(JSON, nullable=True)  # list[str] e.g. ["US","NSE","CRYPTO"]
    user_timezone = Column(String(64), nullable=True)  # IANA tz e.g. "Asia/Kolkata"
    # Provisioned out of band (python -m backend.manage set-role), never by
    # registration: user | risk_admin | admin.
    role = Column(String(32), nullable=False, default="user", server_default="user")
    created_at = Column(DateTime(timezone=True), default=utcnow)

    key_pairs = relationship("KeyPair", back_populates="user")
    trades = relationship("Trade", back_populates="user")
    positions = relationship("Position", back_populates="user")


class KeyPair(Base):
    """A user's key pair. One with a ``fingerprint`` was made on the user's own
    device and enrolled (services/signing_keys.py): the server has only its
    public half, and orders are signed with it. Any other was made, and is
    held, by the server."""
    __tablename__ = "key_pairs"
    __table_args__ = (Index("uq_key_pairs_fingerprint", "fingerprint", unique=True),)
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    algorithm = Column(String(50), nullable=False)  # ML-KEM-768 | ML-DSA-65 | X25519
    public_key = Column(Text, nullable=False)  # base64
    private_key = Column(Text, nullable=True)  # encrypted; never set for an enrolled key (ck_key_pairs_enrolled)
    fingerprint = Column(String(64), nullable=True)  # SHA-256 of an enrolled public key
    label = Column(String(80), nullable=True)  # an enrolled key's device, as the user named it
    is_active = Column(Boolean, default=True)
    rotation_count = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    expires_at = Column(DateTime(timezone=True), nullable=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)

    user = relationship("User", back_populates="key_pairs")


class Strategy(Base):
    __tablename__ = "strategies"
    __table_args__ = (Index("ix_strategies_user_created", "user_id", "created_at"),)
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    name = Column(String, nullable=False)
    assets = Column(JSON, default=list)
    config = Column(JSON, default=dict)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class Backtest(Base):
    __tablename__ = "backtests"
    id = Column(String, primary_key=True, default=gen_uuid)
    strategy_id = Column(String, ForeignKey("strategies.id"), nullable=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    start_date = Column(DateTime(timezone=True), nullable=True)
    end_date = Column(DateTime(timezone=True), nullable=True)
    initial_capital = Column(Numeric, default=100_000)
    final_capital = Column(Numeric, nullable=False)
    sharpe_ratio = Column(Numeric, default=0)
    max_drawdown = Column(Numeric, default=0)
    win_rate = Column(Numeric, default=0)
    total_trades = Column(Integer, default=0)
    status = Column(String, default="COMPLETED")
    result_json = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class ApiKey(Base):
    __tablename__ = "api_keys"
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    name = Column(String(80), nullable=False)
    key_prefix = Column(String(16), nullable=False)
    key_hash = Column(String(128), nullable=False, unique=True, index=True)
    hmac_secret_encrypted = Column(Text, nullable=True)  # Fernet-encrypted HMAC secret for signed requests
    scopes = Column(JSON, default=list)
    last_used_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=True)
    is_revoked = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class Webhook(Base):
    __tablename__ = "webhooks"
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    url = Column(String(2048), nullable=False)
    # Fernet ciphertext of the signing secret (about 140 characters), not a hash.
    secret_hash = Column(Text, nullable=False)
    event_types = Column(JSON, default=list)
    is_active = Column(Boolean, default=True)
    last_delivery_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class Trade(Base):
    __tablename__ = "trades"
    # Every per-user read (orders, positions, exposure, holdings) filters on
    # user_id and usually status; the sweeper reads only resting orders, by asset.
    __table_args__ = (Index("ix_trades_user_status_filled", "user_id", "status", "filled_at"),
                      Index("ix_trades_accepted_asset", "asset", "submitted_at",
                            postgresql_where=text("status = 'ACCEPTED'")))
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    asset = Column(String, nullable=False)
    side = Column(String, nullable=False)  # buy | sell
    quantity = Column(Numeric, nullable=False)
    # The currency the order is paid in. No default: an order that does not
    # say is refused, never taken for dollars.
    currency = Column(String(3), nullable=False)
    # What its prices are counted in, spelled as Yahoo does ("GBp": pence,
    # paid in GBP). NULL: a trade from before units were recorded (migration
    # 0034), booked in dollars at face value.
    price_unit = Column(String(3), nullable=True)
    # What an open buy has reserved: millionths per balance, as {"USD": 1}.
    # NULL for every other order (ck_trades_holds), which reserves nothing.
    holds = Column(JSON(none_as_null=True), nullable=True)
    order_type = Column(String, default="market")  # market | limit | stop | stop_limit | on_close
    limit_price = Column(Numeric, nullable=True)
    stop_price = Column(Numeric, nullable=True)
    time_in_force = Column(String, default="day")
    status = Column(String, default="PENDING")
    alpaca_order_id = Column(String, nullable=True)
    filled_price = Column(Numeric, nullable=True)
    pqc_signature = Column(Text, nullable=True)  # ML-DSA-65 signature (base64)
    submitted_at = Column(DateTime(timezone=True), default=utcnow)
    filled_at = Column(DateTime(timezone=True), nullable=True)
    # An on_close order alone has these (services/close_orders.py, migration
    # 0038's check): the session whose close fills it, when that close is,
    # when it has to be known by, and when the order was found due and in force.
    fill_session = Column(Date, nullable=True)
    due_at = Column(DateTime(timezone=True), nullable=True)
    book_by = Column(DateTime(timezone=True), nullable=True)
    executed_at = Column(DateTime(timezone=True), nullable=True)

    user = relationship("User", back_populates="trades")


class Position(Base):
    __tablename__ = "positions"
    __table_args__ = (Index("ix_positions_user_asset", "user_id", "asset"),)
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    asset = Column(String, nullable=False)
    quantity = Column(Numeric, default=0)
    # As in Trade. The average entry price is counted in price_unit (NULL:
    # dollars at face value), the realized profit in currency.
    currency = Column(String(3), nullable=False)
    price_unit = Column(String(3), nullable=True)
    avg_entry_price = Column(Numeric, default=0)
    realized_pnl = Column(Numeric, default=0)
    updated_at = Column(DateTime(timezone=True), default=utcnow)

    user = relationship("User", back_populates="positions")


class PaperAccount(Base):
    """A user's paper-trading account and its settings (fx_sheets.Terms). Its
    cash is in PaperBalance; its row is what a fill locks, so one user's fills
    happen one after another (paper_broker.fill_order)."""
    __tablename__ = "paper_accounts"
    user_id = Column(String, ForeignKey("users.id"), primary_key=True)
    home_currency = Column(String(3), nullable=False, default="USD", server_default="USD")
    after_sale = Column(String(8), nullable=False, default="keep", server_default="keep")  # keep | convert
    fx_spread = Column(Numeric(7, 6), nullable=True)  # NULL: the server's PAPER_FX_SPREAD
    created_at = Column(DateTime(timezone=True), default=utcnow)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class PaperBalance(Base):
    """An account's cash in one currency, and how much of it open buy orders
    have reserved: the running total of its PaperEntry rows, written in the
    transaction that writes the entry.

    Money is stored in millionths of the currency, as integers, so that the
    atomic compare-and-swap reservations in paper_broker are exact.
    """
    __tablename__ = "paper_balances"
    __table_args__ = (ForeignKeyConstraint(["user_id"], ["paper_accounts.user_id"],
                                           name="fk_paper_balances_account"),)
    user_id = Column(String, primary_key=True)
    currency = Column(String(3), primary_key=True)
    cash_micros = Column(BigInteger, nullable=False)
    reserved_micros = Column(BigInteger, nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class FxSheet(Base):
    """An exchange rate sheet (services/fx_rates.py) that paper money moved
    at: {currency: {"per_dollar", "at", "source"}}. Its id is the hash of its
    content, so a sheet is stored once. Append-only (migration 0034's
    triggers)."""
    __tablename__ = "fx_sheets"
    __table_args__ = (Index("ix_fx_sheets_taken_at", "taken_at"),)
    id = Column(String(64), primary_key=True)
    taken_at = Column(DateTime(timezone=True), nullable=False)
    rates = Column(JSON, nullable=False)


class PaperEntry(Base):
    """One movement of paper cash: the opening balance, what a filled buy
    took (negative) or a filled sell brought in, or one side of a conversion,
    with the rates it was made at. A conversion is part of a trade, or one the
    user asked for: then ``conversion_id`` is that request's idempotency key.

    Append-only: migration 0033 adds triggers that refuse UPDATE, DELETE and
    TRUNCATE, and the CHECKs on the values. A reservation is no movement and
    leaves no row.
    """
    __tablename__ = "paper_entries"
    __table_args__ = (
        ForeignKeyConstraint(["user_id", "currency"], ["paper_balances.user_id", "paper_balances.currency"],
                             name="fk_paper_entries_balance"),
        ForeignKeyConstraint(["trade_id"], ["trades.id"], name="fk_paper_entries_trade"),
        ForeignKeyConstraint(["sheet_id"], ["fx_sheets.id"], name="fk_paper_entries_sheet"),
        Index("ix_paper_entries_balance", "user_id", "currency", "id"),
        Index("uq_paper_entries_opening", "user_id", "currency", unique=True,
              postgresql_where=text("reason = 'opening'")),
        Index("uq_paper_entries_trade", "trade_id", unique=True,
              postgresql_where=text("reason IN ('buy', 'sell')")),
        Index("uq_paper_entries_convert", "trade_id", "currency", unique=True,
              postgresql_where=text("reason = 'convert'")),
        Index("uq_paper_entries_conversion", "user_id", "conversion_id", "currency", unique=True,
              postgresql_where=text("conversion_id IS NOT NULL")),
    )
    id = Column(BigInteger, Identity(always=True), primary_key=True)
    user_id = Column(String, nullable=False)
    currency = Column(String(3), nullable=False)
    amount_micros = Column(BigInteger, nullable=False)
    reason = Column(String(16), nullable=False)  # opening | buy | sell | convert
    trade_id = Column(String, nullable=True)
    sheet_id = Column(String(64), nullable=True)
    conversion_id = Column(String(128), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class SignalRecord(Base):
    __tablename__ = "signals"
    id = Column(String, primary_key=True, default=gen_uuid)
    asset = Column(String, nullable=False)
    signal_type = Column(String, nullable=False)  # BUY | SELL | HOLD
    confidence = Column(Numeric, nullable=False)
    features = Column(JSON, default=dict)
    sba_iterations = Column(Integer, default=100)
    engine_version = Column(String, default="1.0.0-py")
    generated_at = Column(DateTime(timezone=True), default=utcnow)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (Index("ix_audit_logs_user_created", "user_id", "created_at"),)
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=True)
    action = Column(String, nullable=False)
    resource_type = Column(String, nullable=True)
    resource_id = Column(String, nullable=True)
    metadata_json = Column(JSON, default=dict)
    pqc_signature = Column(Text, nullable=True)
    signing_key_id = Column(String, nullable=True)  # FK to server_signing_keys for historical verification
    created_at = Column(DateTime(timezone=True), default=utcnow)


class OrderSecurityRecord(Base):
    """Immutable security envelope retained separately from broker state."""
    __tablename__ = "order_security_records"
    __table_args__ = (UniqueConstraint("user_id", "nonce", name="uq_order_security_user_nonce"),
                      Index("ix_order_security_records_mandate", "mandate_id", "mandate_as_of"))

    id = Column(String, primary_key=True, default=gen_uuid)
    trade_id = Column(String, ForeignKey("trades.id"), nullable=False, unique=True, index=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    canonical_order = Column(Text, nullable=False)
    request_hash = Column(String(64), nullable=False)
    nonce = Column(String(128), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    signer_key_id = Column(String, nullable=True)
    signature = Column(Text, nullable=False)
    signature_mode = Column(String(32), nullable=False)  # client_mldsa | development_server | server_mandate
    # An order a deployment placed: the mandate that allowed it and the
    # session it is for (server_mandate only; migration 0037's check).
    mandate_id = Column(String, ForeignKey("strategy_mandates.id", name="fk_order_security_records_mandate"),
                        nullable=True)
    mandate_as_of = Column(Date, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)

    # Declares the dependency on trades so a flush that adds an order and its
    # record together inserts the trade first; without it the record could be
    # inserted first and violate its foreign key.
    trade = relationship("Trade")


class IdempotencyRecord(Base):
    """Stores the first response for a caller supplied idempotency key.

    ``id`` is that of the order the key was used for, stored in the same
    transaction. While ``response_json`` is null, the order itself says what
    became of it. A record without an order is one that an earlier release
    left behind when its process ended."""
    __tablename__ = "idempotency_records"
    __table_args__ = (UniqueConstraint("user_id", "idempotency_key", name="uq_idempotency_user_key"),)

    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    idempotency_key = Column(String(128), nullable=False)
    request_hash = Column(String(64), nullable=False)
    response_json = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class ResearchExperiment(Base):
    """Durable, user-owned research experiment and its immutable inputs."""
    __tablename__ = "research_experiments"

    id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    strategy_id = Column(String, nullable=False)
    strategy_version = Column(String, nullable=False)
    dataset_id = Column(String, nullable=False)
    dataset_json = Column(JSON, nullable=True)
    dataset_hash = Column(String(64), nullable=False)
    parameters_json = Column(JSON, nullable=False, default=dict)
    parameter_hash = Column(String(64), nullable=False)
    code_commit = Column(String, nullable=False)
    random_seed = Column(Integer, nullable=False)
    execution_model = Column(String, nullable=False)
    latency_model = Column(String, nullable=False)
    status = Column(String(32), nullable=False)
    result_hash = Column(String(64), nullable=False, default="")
    results_json = Column(JSON, nullable=False, default=dict)
    validation_gates_json = Column(JSON, nullable=False, default=dict)
    manifest_signature = Column(Text, nullable=False, default="")
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    # Provenance captured at creation / completion (manifest v2)
    strategy_hash = Column(String(64), nullable=True)
    dependency_lock_hash = Column(String(64), nullable=True)
    engine_version = Column(String(32), nullable=True)
    signing_key_id = Column(String, nullable=True)
    # The exact manifest that was signed, stored verbatim so verification
    # never depends on re-deriving it from lossy column types.
    manifest_json = Column(JSON, nullable=True)
    approved_by = Column(String, ForeignKey("users.id"), nullable=True)
    approved_at = Column(DateTime(timezone=True), nullable=True)


class ResearchTrial(Base):
    """One distinct strategy configuration a user has evaluated.

    A "family" is one research question (the same strategy on the same
    assets); every distinct parameter set tried for it is a trial. The
    Deflated Sharpe test must discount a result by at least this many
    trials, however few the user declares.
    """
    __tablename__ = "research_trials"
    __table_args__ = (UniqueConstraint("user_id", "family_hash", "config_hash",
                                       name="uq_research_trial_config"),)

    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    family_hash = Column(String(64), nullable=False, index=True)
    config_hash = Column(String(64), nullable=False)
    source = Column(String(32), nullable=False)  # backtest | walk_forward | event_backtest | strategy_backtest
    created_at = Column(DateTime(timezone=True), default=utcnow)


class ResearchTrialEvaluation(Base):
    """One accepted run of a strategy version: the trial it counted as, and
    the Sharpe ratio, number of returns and return-series hash of its result
    (research_trials.evaluation_metrics), with the datasets it read.

    One row per job, written with the job's result, so a result the worker
    refuses (a holdout set while it ran, data of another family) or loses
    (its lease lapsed) leaves the trial counted and no evaluation. ``job_id``
    names the job but has no foreign key: finished jobs are purged, and these
    rows stay.

    Immutable: migration 0007 adds triggers that refuse UPDATE, DELETE and
    TRUNCATE, and the CHECKs on the values (PostgreSQL SQL, so they live in
    the migration only).
    """
    __tablename__ = "research_trial_evaluations"
    __table_args__ = (
        ForeignKeyConstraint(["user_id", "family_hash", "config_hash"],
                             ["research_trials.user_id", "research_trials.family_hash",
                              "research_trials.config_hash"],
                             name="fk_research_trial_evaluations_trial"),
    )

    job_id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False)
    family_hash = Column(String(64), nullable=False)
    config_hash = Column(String(64), nullable=False)
    strategy_version_id = Column(String(80), ForeignKey("strategy_versions.version_id"), nullable=False)
    sharpe = Column(Float, nullable=False)
    n_obs = Column(Integer, nullable=False)
    returns_sha256 = Column(String(96), nullable=False)
    dataset_ids = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class TrialMatrix(Base):
    """A trial matrix a strategy validation judged (services/trial_matrix.py),
    stored once under its id: ``canonical`` is the canonical JSON the id
    hashes. Immutable, and the id is held to the hash by a CHECK (migration
    0008, PostgreSQL SQL, so it lives in the migration only)."""
    __tablename__ = "trial_matrices"

    matrix_id = Column(String(96), primary_key=True)
    canonical = Column(LargeBinary, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class StrategyValidation(Base):
    """The validation policy's verdict on one strategy evaluation
    (services/strategy_validation.py), one row per job: the policy (its id
    and canonical JSON), the matrix it judged, whether every gate passed,
    and every gate's figures. ``job_id`` has no foreign key: finished jobs
    are purged, and verdicts stay.

    Immutable: migration 0008 adds triggers that refuse UPDATE, DELETE and
    TRUNCATE, and CHECKs that hold the policy id to its JSON and the
    verdict's passed, policy and candidate to the columns."""
    __tablename__ = "strategy_validations"
    # The key with the columns an approval names (migration 0024).
    __table_args__ = (UniqueConstraint("job_id", "user_id", "strategy_version_id", "passed",
                                       name="uq_strategy_validations_approval"),)

    job_id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    evaluation_job_id = Column(String, ForeignKey("research_trial_evaluations.job_id"), nullable=False)
    strategy_version_id = Column(String(80), ForeignKey("strategy_versions.version_id"), nullable=False)
    family_hash = Column(String(64), nullable=False)
    matrix_id = Column(String(96), ForeignKey("trial_matrices.matrix_id"), nullable=False)
    policy_id = Column(String(96), nullable=False)
    policy_canonical = Column(LargeBinary, nullable=False)
    passed = Column(Boolean, nullable=False)
    verdict = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class ValidationManifest(Base):
    """The signed manifest (v3) of one strategy validation's verdict
    (services/validation_manifest.py), stored once under its id: the hash
    of ``canonical``, the manifest's canonical JSON, which ``signature``
    signs with the key ``signing_key_id`` names (None for the HMAC that only
    a non-production deployment may use). Verdicts recorded before manifests
    existed have none.

    Immutable: migration 0009 adds triggers that refuse UPDATE, DELETE and
    TRUNCATE, and CHECKs that hold the id to the hash, the manifest's job and
    key to the row's, and the signature to its form (PostgreSQL SQL, so they
    live in the migration only)."""
    __tablename__ = "validation_manifests"
    __table_args__ = (UniqueConstraint("job_id", "manifest_id", name="uq_validation_manifests_approval"),)

    manifest_id = Column(String(96), primary_key=True)
    job_id = Column(String, ForeignKey("strategy_validations.job_id"), nullable=False, unique=True)
    canonical = Column(LargeBinary, nullable=False)
    signature = Column(Text, nullable=False)
    signing_key_id = Column(String, ForeignKey("server_signing_keys.key_id"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class HoldoutAttempt(Base):
    """One attempt at grading a validated strategy version on its dataset
    family's sealed holdout (services/holdout_evaluation.py). The research
    evaluator writes it when it claims the ``final_evaluation`` job, before it
    reads any data, so a run that then fails has still spent it. One per
    user, version, dataset family and holdout start. The rows of a research
    family count as trials of that family (trial_matrix.family_state).

    Immutable: migration 0011 adds triggers that refuse UPDATE, DELETE and
    TRUNCATE."""
    __tablename__ = "holdout_attempts"
    __table_args__ = (
        UniqueConstraint("user_id", "strategy_version_id", "dataset_family", "holdout_start",
                         name="uq_holdout_attempts_once_per_holdout"),
        Index("ix_holdout_attempts_family", "user_id", "family_hash"),
        UniqueConstraint("job_id", "user_id", "validation_job_id", "strategy_version_id",
                         name="uq_holdout_attempts_approval"),
    )

    job_id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    validation_job_id = Column(String, ForeignKey("strategy_validations.job_id"), nullable=False)
    strategy_version_id = Column(String(80), ForeignKey("strategy_versions.version_id"), nullable=False)
    family_hash = Column(String(64), nullable=False)
    dataset_family = Column(String(64), nullable=False)
    holdout_start = Column(Date, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class HoldoutEvaluation(Base):
    """The grade of one holdout attempt, with every figure it rests on, and
    its signed manifest (services/holdout_evaluation.py). Nothing else holds
    the figures: the job's result and audit event carry ids and pass/fail
    only, and the research worker cannot read this table (db_roles.py).

    Immutable: migration 0011 adds triggers that refuse UPDATE, DELETE and
    TRUNCATE, and CHECKs that hold the policy id and manifest id to their
    hashes, ``passed`` to the grade and the manifest, and the manifest to its
    row (PostgreSQL SQL, so they live in the migration only)."""
    __tablename__ = "holdout_evaluations"
    __table_args__ = (UniqueConstraint("job_id", "manifest_id", "passed", name="uq_holdout_evaluations_approval"),)

    job_id = Column(String, ForeignKey("holdout_attempts.job_id"), primary_key=True)
    policy_id = Column(String(96), nullable=False)
    policy_canonical = Column(LargeBinary, nullable=False)
    passed = Column(Boolean, nullable=False)
    grade = Column(JSON, nullable=False)
    manifest_id = Column(String(96), nullable=False, unique=True)
    canonical = Column(LargeBinary, nullable=False)
    signature = Column(Text, nullable=False)
    signing_key_id = Column(String, ForeignKey("server_signing_keys.key_id"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

class StrategyApproval(Base):
    """A person's approval of a strategy version they hold, or the
    withdrawal of one (services/strategy_approvals.py, gate G2).

    The rows of one user and version are numbered from 1 with no gap: odd
    rows approve, each even row withdraws the approval before it
    (``follows``), so the last row is the version's state. An approval names
    its evidence: a passing verdict and its signed manifest, and the passing
    grade of a holdout attempt of that verdict, with its manifest. Foreign
    keys tie them to this user and version, and to ``passed`` (the
    ``*_passed`` columns are always true); a withdrawal names none.

    Append-only (migration 0024's triggers). The CHECKs on the numbering
    and the evidence live in the migration only.
    """
    __tablename__ = "strategy_approvals"
    __table_args__ = (
        UniqueConstraint("user_id", "strategy_version_id", "seq", name="uq_strategy_approvals_seq"),
        ForeignKeyConstraint(["user_id", "strategy_version_id"],
                             ["user_strategy_versions.user_id", "user_strategy_versions.version_id"],
                             name="fk_strategy_approvals_held_version"),
        ForeignKeyConstraint(["user_id", "strategy_version_id", "follows"],
                             ["strategy_approvals.user_id", "strategy_approvals.strategy_version_id",
                              "strategy_approvals.seq"],
                             name="fk_strategy_approvals_follows"),
        ForeignKeyConstraint(["validation_job_id", "user_id", "strategy_version_id", "validation_passed"],
                             ["strategy_validations.job_id", "strategy_validations.user_id",
                              "strategy_validations.strategy_version_id", "strategy_validations.passed"],
                             name="fk_strategy_approvals_validation"),
        ForeignKeyConstraint(["validation_job_id", "validation_manifest_id"],
                             ["validation_manifests.job_id", "validation_manifests.manifest_id"],
                             name="fk_strategy_approvals_validation_manifest"),
        ForeignKeyConstraint(["holdout_job_id", "user_id", "validation_job_id", "strategy_version_id"],
                             ["holdout_attempts.job_id", "holdout_attempts.user_id",
                              "holdout_attempts.validation_job_id", "holdout_attempts.strategy_version_id"],
                             name="fk_strategy_approvals_holdout_attempt"),
        ForeignKeyConstraint(["holdout_job_id", "holdout_manifest_id", "holdout_passed"],
                             ["holdout_evaluations.job_id", "holdout_evaluations.manifest_id",
                              "holdout_evaluations.passed"],
                             name="fk_strategy_approvals_holdout_grade"),
        Index("ix_strategy_approvals_user_id", "user_id"),
        # Reached by strategy_deployments' foreign key (migration 0025).
        UniqueConstraint("id", "user_id", "strategy_version_id", "action", name="uq_strategy_approvals_deployment"),
    )

    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, nullable=False)
    strategy_version_id = Column(String(80), nullable=False)
    seq = Column(Integer, nullable=False)
    follows = Column(Integer, nullable=True)
    action = Column(String(16), nullable=False)  # approved | withdrawn
    validation_job_id = Column(String, nullable=True)
    validation_manifest_id = Column(String(96), nullable=True)
    validation_passed = Column(Boolean, nullable=True)
    holdout_job_id = Column(String, nullable=True)
    holdout_manifest_id = Column(String(96), nullable=True)
    holdout_passed = Column(Boolean, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class StrategyDeployment(Base):
    """A person's start of an approved strategy version in shadow, or the
    stop of one (services/strategy_deployments.py, gate G3).

    The rows of one user and version are numbered from 1 with no gap: odd
    rows start, each even row stops the start before it (``follows``), so
    the last row is the version's stop flag. A start names the approval it
    runs under (a foreign key holds it to an approval row of this user and
    version; ``approval_action`` is always 'approved'), its mode, and
    whether a canary could run the version unchanged, with the reasons it
    could not, and the period and initial capital the version was validated
    with (migration 0027), which its sessions run with. A stop names why it
    stopped, and a demotion by the runtime what showed its trigger
    (migration 0029).

    Append-only (migration 0025's triggers). The CHECKs on the numbering and
    the fields live in the migration only.
    """
    __tablename__ = "strategy_deployments"
    __table_args__ = (
        UniqueConstraint("user_id", "strategy_version_id", "seq", name="uq_strategy_deployments_seq"),
        # What a shadow session's foreign key reaches (migration 0026).
        UniqueConstraint("id", "user_id", "strategy_version_id", "action", name="uq_strategy_deployments_session"),
        ForeignKeyConstraint(["user_id", "strategy_version_id"],
                             ["user_strategy_versions.user_id", "user_strategy_versions.version_id"],
                             name="fk_strategy_deployments_held_version"),
        ForeignKeyConstraint(["user_id", "strategy_version_id", "follows"],
                             ["strategy_deployments.user_id", "strategy_deployments.strategy_version_id",
                              "strategy_deployments.seq"],
                             name="fk_strategy_deployments_follows"),
        ForeignKeyConstraint(["approval_id", "user_id", "strategy_version_id", "approval_action"],
                             ["strategy_approvals.id", "strategy_approvals.user_id",
                              "strategy_approvals.strategy_version_id", "strategy_approvals.action"],
                             name="fk_strategy_deployments_approval"),
        Index("ix_strategy_deployments_user_id", "user_id"),
    )

    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, nullable=False)
    strategy_version_id = Column(String(80), nullable=False)
    seq = Column(Integer, nullable=False)
    follows = Column(Integer, nullable=True)
    action = Column(String(16), nullable=False)  # started | stopped
    mode = Column(String(16), nullable=True)  # shadow | canary (starts only)
    approval_id = Column(String, nullable=True)
    approval_action = Column(String(16), nullable=True)
    canary_eligible = Column(Boolean, nullable=True)
    canary_reasons = Column(JSON, nullable=True)
    # What the version was validated with (starts only; migration 0027 holds
    # starts made since to having both, and starts before it have neither).
    period = Column(String(8), nullable=True)
    initial_capital = Column(Float, nullable=True)
    # Stops only: owner_stopped | approval_withdrawn | canary_started |
    # mandate_expired | key_revoked (migration 0040), or the trigger the
    # runtime demoted it on (migration 0029), with what showed it in
    # ``demotion`` (a JSON object; demotions only).
    stop_reason = Column(String(32), nullable=True)
    # None is stored as SQL NULL, not JSON null: migration 0029's check
    # wants NULL on every row but a demotion.
    demotion = Column(JSON(none_as_null=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class StrategyMandate(Base):
    """What a user signed for a deployment to place orders within limits
    (services/strategy_mandates.py): ``statement``, the text itself, and the
    signature of one of the user's own keys over it. At most one per
    deployment (its start row: ``deployment_action`` is always 'started').

    Append-only (migration 0037's triggers)."""
    __tablename__ = "strategy_mandates"
    __table_args__ = (
        UniqueConstraint("deployment_id", name="uq_strategy_mandates_deployment"),
        ForeignKeyConstraint(["deployment_id", "user_id", "strategy_version_id", "deployment_action"],
                             ["strategy_deployments.id", "strategy_deployments.user_id",
                              "strategy_deployments.strategy_version_id", "strategy_deployments.action"],
                             name="fk_strategy_mandates_deployment"),
        ForeignKeyConstraint(["signer_key_id"], ["key_pairs.id"], name="fk_strategy_mandates_signer_key"),
        Index("ix_strategy_mandates_user_id", "user_id"),
    )

    id = Column(String, primary_key=True, default=gen_uuid)
    deployment_id = Column(String, nullable=False)
    user_id = Column(String, nullable=False)
    strategy_version_id = Column(String(80), nullable=False)
    deployment_action = Column(String(16), nullable=False)
    statement = Column(Text, nullable=False)
    signature = Column(Text, nullable=False)
    signer_key_id = Column(String, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class ShadowSession(Base):
    """One session a shadow deployment ran (R7-3b): the book the engine ended
    it with, which the next session continues.

    The sessions of one deployment (its start row: ``deployment_action`` is
    always 'started') are numbered from 1 with no gap, and each one after the
    first follows the one before it, which is dated earlier
    (``previous_as_of``), so a book is continued once and in date order.
    ``end_state`` is the engine's JSON state, verbatim. ``late`` is whether
    the row was written after ``deadline_at``, the close of the session that
    fills its orders. A trigger sets ``created_at`` (the database's clock),
    ``late`` by that clock and ``write_txid`` (the inserting transaction)
    whatever the writer sends. ``markets`` names the markets whose calendars
    decided that ``as_of`` was a session and when it was due
    (market_calendars.MARKETS); the scheduler takes the next session from
    them.

    Append-only (migration 0026's triggers). The CHECKs on the chain, the
    labels and the values live in the migration only.
    """
    __tablename__ = "shadow_sessions"
    __table_args__ = (
        UniqueConstraint("deployment_id", "seq", name="uq_shadow_sessions_seq"),
        UniqueConstraint("deployment_id", "as_of", name="uq_shadow_sessions_as_of"),
        UniqueConstraint("deployment_id", "seq", "as_of", name="uq_shadow_sessions_chain"),
        UniqueConstraint("deployment_id", "as_of", "write_txid", name="uq_shadow_sessions_write"),
        ForeignKeyConstraint(["deployment_id", "user_id", "strategy_version_id", "deployment_action"],
                             ["strategy_deployments.id", "strategy_deployments.user_id",
                              "strategy_deployments.strategy_version_id", "strategy_deployments.action"],
                             name="fk_shadow_sessions_deployment"),
        ForeignKeyConstraint(["deployment_id", "follows", "previous_as_of"],
                             ["shadow_sessions.deployment_id", "shadow_sessions.seq", "shadow_sessions.as_of"],
                             name="fk_shadow_sessions_follows"),
        Index("ix_shadow_sessions_user_id", "user_id"),
    )

    id = Column(String, primary_key=True, default=gen_uuid)
    deployment_id = Column(String, nullable=False)
    user_id = Column(String, nullable=False)
    strategy_version_id = Column(String(80), nullable=False)
    deployment_action = Column(String(16), nullable=False, default="started")
    seq = Column(Integer, nullable=False)
    follows = Column(Integer, nullable=True)
    as_of = Column(Date, nullable=False)
    previous_as_of = Column(Date, nullable=True)
    engine_version = Column(String(32), nullable=False)
    end_state = Column(JSON, nullable=False)
    dataset_ids = Column(JSON, nullable=False)
    bars_sha256 = Column(String(64), nullable=False)
    job_id = Column(String, nullable=False)
    deadline_at = Column(DateTime(timezone=True), nullable=False)
    late = Column(Boolean, nullable=False)
    markets = Column(JSON, nullable=False)
    execution_environment = Column(String(16), nullable=False, default="SIMULATION")
    fill_model = Column(String(32), nullable=False, default="next_bar_close")
    labels = Column(JSON, nullable=False)
    # Where each symbol's close came from (shadow_runs._cross_check; migration
    # 0028 holds sessions written since to having it, and those before have none).
    provenance = Column(JSON, nullable=True)
    # What the engine measured on the session's bar (shadow_runs._RISK_KEYS;
    # migration 0030, with none before it as above).
    risk = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    write_txid = Column(BigInteger, nullable=False)


class ShadowOrder(Base):
    """An order a shadow session intends (R7-3b): at most one per deployment,
    session and symbol, added only in the transaction that wrote its session
    (``write_txid``, set by a trigger with ``created_at``). ``quantity`` is in
    shares (negative sells), sized at ``reference_close``; the live quote seen
    when it was written is all three ``quote_`` fields, or none when no quote
    could be had.

    Append-only (migration 0026's triggers). The CHECKs on the values live in
    the migration only.
    """
    __tablename__ = "shadow_orders"
    __table_args__ = (
        UniqueConstraint("deployment_id", "as_of", "symbol", name="uq_shadow_orders_intent"),
        ForeignKeyConstraint(["deployment_id", "as_of", "write_txid"],
                             ["shadow_sessions.deployment_id", "shadow_sessions.as_of", "shadow_sessions.write_txid"],
                             name="fk_shadow_orders_session"),
    )

    id = Column(String, primary_key=True, default=gen_uuid)
    deployment_id = Column(String, nullable=False)
    as_of = Column(Date, nullable=False)
    symbol = Column(String(20), nullable=False)
    quantity = Column(Float, nullable=False)
    reference_close = Column(Float, nullable=False)
    quote_price = Column(Float, nullable=True)
    quote_at = Column(DateTime(timezone=True), nullable=True)
    quote_source = Column(String(32), nullable=True)
    execution_environment = Column(String(16), nullable=False, default="SIMULATION")
    fill_model = Column(String(32), nullable=False, default="next_bar_close")
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    write_txid = Column(BigInteger, nullable=False)


class CanaryRequest(Base):
    """A user's request to run one of their deployments as a canary
    (services/canary_start.py), with the limits they ask for. Its id becomes
    the id of the canary's own start row.

    Append-only (migration 0040's triggers)."""
    __tablename__ = "canary_requests"
    __table_args__ = (
        UniqueConstraint("id", "user_id", name="uq_canary_requests_user"),
        ForeignKeyConstraint(["deployment_id", "user_id", "strategy_version_id", "deployment_action"],
                             ["strategy_deployments.id", "strategy_deployments.user_id",
                              "strategy_deployments.strategy_version_id", "strategy_deployments.action"],
                             name="fk_canary_requests_deployment"),
        Index("ix_canary_requests_deployment", "deployment_id", "created_at"),
    )

    id = Column(String, primary_key=True, default=gen_uuid)
    deployment_id = Column(String, nullable=False)
    user_id = Column(String, nullable=False)
    strategy_version_id = Column(String(80), nullable=False)
    deployment_action = Column(String(16), nullable=False)
    max_buy_value = Column(Numeric(20, 6), nullable=False)      # of the currency its prices are paid in
    max_orders_per_session = Column(Integer, nullable=False)
    days = Column(Integer, nullable=False)                      # the longest the mandate may run
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class CanaryDecision(Base):
    """An operator's answer to a request, never the request's own user's (a
    CHECK in migration 0040). Append-only."""
    __tablename__ = "canary_decisions"
    __table_args__ = (ForeignKeyConstraint(["request_id", "user_id"], ["canary_requests.id", "canary_requests.user_id"],
                                           name="fk_canary_decisions_request"),)

    request_id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False)
    decided_by = Column(String, ForeignKey("users.id", name="fk_canary_decisions_decided_by"), nullable=False)
    approved = Column(Boolean, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class CanaryRefusal(Base):
    """Why an order that a canary's session intended was not placed at the
    last attempt, ``tried_at`` (services/canary_orders.py). One row per
    intended order, and none for one placed at the first. ``final``: it is not
    tried again."""
    __tablename__ = "canary_refusals"
    __table_args__ = (ForeignKeyConstraint(["deployment_id", "as_of", "symbol"],
                                           ["shadow_orders.deployment_id", "shadow_orders.as_of",
                                            "shadow_orders.symbol"], name="fk_canary_refusals_order"),)

    deployment_id = Column(String, primary_key=True)
    as_of = Column(Date, primary_key=True)
    symbol = Column(String(20), primary_key=True)
    reason = Column(Text, nullable=False)
    final = Column(Boolean, nullable=False)
    tried_at = Column(DateTime(timezone=True), nullable=False)


class ResearchJob(Base):
    """A research computation queued by the API and run by a worker process.

    status: queued -> running -> succeeded | failed | cancelled. A running
    job is owned by ``worker_id`` only while ``lease_expires_at`` is in the
    future; every write a worker makes is conditional on still holding it.
    """
    __tablename__ = "research_jobs"
    __table_args__ = (Index("ix_research_jobs_status_created", "status", "created_at"),
                      Index("ix_research_jobs_user_status", "user_id", "status"),
                      Index("ix_research_jobs_pipeline", "pipeline_id"),
                      # A retry that names the same key gets the job the first
                      # request queued (research_jobs.enqueue), while the job
                      # is kept (RESEARCH_JOB_RETENTION_DAYS).
                      Index("uq_research_jobs_idempotency", "user_id", "idempotency_key", unique=True,
                            postgresql_where=text("idempotency_key IS NOT NULL")))

    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    kind = Column(String(64), nullable=False)
    params_json = Column(JSON, nullable=False)
    status = Column(String(16), nullable=False, default="queued")
    cancel_requested = Column(Boolean, nullable=False, default=False)
    attempts = Column(Integer, nullable=False, default=0)
    max_attempts = Column(Integer, nullable=False, default=2)
    worker_id = Column(String(128), nullable=True)
    lease_expires_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    started_at = Column(DateTime(timezone=True), nullable=True)
    finished_at = Column(DateTime(timezone=True), nullable=True)
    result_json = Column(JSON, nullable=True)
    error_status = Column(Integer, nullable=True)   # HTTP-style status of a failure
    error_detail = Column(Text, nullable=True)      # user-safe message, never a traceback
    # What a failure's status does not say: run_error, a shadow session's
    # spec that cannot run as asked (migration 0029), not_reproducible, the
    # session before it not reproduced by its record (0031), or bar_restated,
    # a final close that session ran on restated since (0032; failed jobs only).
    error_code = Column(String(32), nullable=True)
    # The pipeline the job was queued in (its budget paid for it), the step
    # of that pipeline it runs, the caller's idempotency key, and the sha256
    # of the request queued under it (research_jobs.request_fingerprint),
    # which a retry under the key must match.
    pipeline_id = Column(String, ForeignKey("research_pipelines.id"), nullable=True)
    stage = Column(String(64), nullable=True)
    idempotency_key = Column(String(128), nullable=True)
    request_hash = Column(String(64), nullable=True)


class ResearchPipeline(Base):
    """A bounded run of research jobs: it may queue at most ``max_jobs``.

    ``jobs_queued`` counts every job ever queued in the pipeline, whatever
    became of it, and is never lowered: a finished job is purged after
    RESEARCH_JOB_RETENTION_DAYS, but the budget it spent stays spent.
    Migration 0018 adds CHECKs holding the counter within the budget and
    ``closed_at`` to the status.
    """
    __tablename__ = "research_pipelines"
    __table_args__ = (Index("ix_research_pipelines_user_created", "user_id", "created_at"),)

    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    name = Column(String(120), nullable=False)
    max_jobs = Column(Integer, nullable=False)
    jobs_queued = Column(Integer, nullable=False, default=0)
    status = Column(String(16), nullable=False, default="open")   # open | closed
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    closed_at = Column(DateTime(timezone=True), nullable=True)


class ResearchPipelineDay(Base):
    """How many pipeline jobs a user queued on one UTC day, for the daily
    budget (RESEARCH_PIPELINE_DAILY_JOBS). Like a pipeline's counter, it
    counts every job queued and is never lowered."""
    __tablename__ = "research_pipeline_days"

    user_id = Column(String, ForeignKey("users.id"), primary_key=True)
    day = Column(Date, primary_key=True)
    jobs_queued = Column(Integer, nullable=False, default=0)


class ResearchSweep(Base):
    """One strategy version expanded over a parameter grid in a pipeline
    (services/research_sweeps.py): the grid points it generated, how many of
    them were refused as specs, and the MinBTL cap the family was held to.

    Append-only (migration 0019's triggers): a refused candidate counts
    toward its family's trials, so ``n_rejected`` is never lowered. The
    CHECKs on the counts live in the migration.
    """
    __tablename__ = "research_sweeps"
    __table_args__ = (Index("ix_research_sweeps_user_family", "user_id", "family_hash"),
                      Index("ix_research_sweeps_pipeline", "pipeline_id"),
                      # A retried request gets the sweep the first one created.
                      Index("uq_research_sweeps_idempotency", "user_id", "idempotency_key", unique=True,
                            postgresql_where=text("idempotency_key IS NOT NULL")))

    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    pipeline_id = Column(String, ForeignKey("research_pipelines.id"), nullable=False)
    base_version_id = Column(String(80), ForeignKey("strategy_versions.version_id"), nullable=False)
    family_hash = Column(String(64), nullable=False)
    grid = Column(JSON, nullable=False)
    period = Column(String(8), nullable=False)
    initial_capital = Column(Float, nullable=False)
    dataset_ids = Column(JSON, nullable=False)
    n_candidates = Column(Integer, nullable=False)
    n_rejected = Column(Integer, nullable=False)
    # The family's trials once every candidate has run, and the most the
    # MinBTL bound allowed for the sweep's period.
    trials_after = Column(Integer, nullable=False)
    minbtl_cap = Column(Integer, nullable=False)
    idempotency_key = Column(String(128), nullable=True)
    request_hash = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class ResearchSweepCandidate(Base):
    """One grid point of a sweep: the strategy version it registered and the
    trial config its backtest runs as, or why its spec was refused. Its
    backtest job is named once, when it is queued (migration 0019's trigger
    refuses any other change); the job is purged later, the name stays."""
    __tablename__ = "research_sweep_candidates"

    sweep_id = Column(String, ForeignKey("research_sweeps.id"), primary_key=True)
    ordinal = Column(Integer, primary_key=True)
    params = Column(JSON, nullable=False)
    strategy_version_id = Column(String(80), ForeignKey("strategy_versions.version_id"), nullable=True)
    config_hash = Column(String(64), nullable=True)
    rejection = Column(String(500), nullable=True)
    job_id = Column(String, nullable=True)
    queued_at = Column(DateTime(timezone=True), nullable=True)


class ProposalAcceptance(Base):
    """A person's click on a model's strategy proposal
    (services/proposal_acceptance.py): the signal the model proposed, with
    the universe, sizing, costs and limits the person chose, either
    registered as a strategy version or refused as a spec, with the reason.

    Append-only (migration 0023's triggers). A refused spec still counts as a
    configuration tried in its family (research_sweeps.family_trials), so a
    row is never removed. One row per user, proposal and candidate spec, so
    the same click sent twice is recorded once. ``proposal_id`` names a row
    of the AI tier's ``proposals``, which the trusted tier never references
    by a foreign key.
    """
    __tablename__ = "proposal_acceptances"
    __table_args__ = (UniqueConstraint("user_id", "proposal_id", "candidate_sha256",
                                       name="uq_proposal_acceptances_once"),
                      Index("ix_proposal_acceptances_user_family", "user_id", "family_hash"))

    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    proposal_id = Column(String(36), nullable=False)
    family_hash = Column(String(64), nullable=False)
    candidate_sha256 = Column(String(64), nullable=False)
    status = Column(String(16), nullable=False)  # accepted | refused
    strategy_version_id = Column(String(80), ForeignKey("strategy_versions.version_id"), nullable=True)
    rejection = Column(String(500), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class DatasetVersion(Base):
    """A frozen, content-addressed dataset (services/dataset_registry.py).

    Immutable: migration 0004 adds triggers that refuse UPDATE, DELETE and
    TRUNCATE, and CHECKs that the id is the hash of ``manifest_canonical``
    and the identity columns are the identity inside it. Those are
    PostgreSQL SQL, so they live in the migration only (alembic's schema
    comparison ignores CHECKs, and the SQLite import tests build this model).
    """
    __tablename__ = "dataset_versions"

    dataset_id = Column(String(80), primary_key=True)
    family = Column(String(64), nullable=False)
    provider = Column(String(64), nullable=False)
    licence_id = Column(String(64), nullable=False)
    frequency = Column(String(64), nullable=False)
    session_boundary = Column(String(64), nullable=False)
    adjustment = Column(String(64), nullable=False)
    survivorship = Column(String(64), nullable=False)
    personal_use_only = Column(Boolean, nullable=False)
    redistribution_allowed = Column(Boolean, nullable=False)
    point_in_time = Column(Boolean, nullable=False)
    coverage_start = Column(Date, nullable=False)
    coverage_end = Column(Date, nullable=False)
    symbols = Column(JSON, nullable=False)
    manifest_canonical = Column(LargeBinary, nullable=False)
    tables_json = Column(JSON, nullable=False)
    blob_format = Column(String(32), nullable=False)
    blob_sha256 = Column(String(64), nullable=False)
    blob_size = Column(BigInteger, nullable=False)
    provider_client = Column(String(64), nullable=False)
    request_json = Column(JSON, nullable=False)
    retrieved_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class UserDataset(Base):
    """A user's claim on a dataset they snapshotted; datasets under a
    personal-use licence are listed only to the users who fetched them."""
    __tablename__ = "user_datasets"

    user_id = Column(String, ForeignKey("users.id"), primary_key=True)
    dataset_id = Column(String(80), ForeignKey("dataset_versions.dataset_id"), primary_key=True)
    job_id = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class DatasetHoldout(Base):
    """Where a dataset family's sealed final holdout starts
    (services/dataset_holdouts.py): research sees the family's data only
    before the latest row's ``holdout_start``.

    Append-only: migration 0005 adds triggers that refuse UPDATE, DELETE and
    TRUNCATE, and an insert whose start is not later than the family's
    current one. Those are PostgreSQL SQL, so they live in the migration only.
    """
    __tablename__ = "dataset_holdouts"

    family = Column(String(64), primary_key=True)
    holdout_start = Column(Date, primary_key=True)
    set_by = Column(String(320), nullable=False)
    reason = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class StrategyVersion(Base):
    """A strategy spec, stored as its canonical JSON under its content hash
    (services/strategy_registry.py). One row serves every user who wrote the
    same spec.

    Immutable: migration 0006 adds triggers that refuse UPDATE, DELETE and
    TRUNCATE, and CHECKs that the id is the hash of ``spec_canonical`` and
    ``dsl``, ``template`` and ``family`` are the values inside it. Those are
    PostgreSQL SQL, so they live in the migration only.
    """
    __tablename__ = "strategy_versions"

    version_id = Column(String(80), primary_key=True)
    dsl = Column(String(32), nullable=False)
    template = Column(String(32), nullable=False)
    family = Column(String(64), nullable=False)
    spec_canonical = Column(LargeBinary, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class UserStrategyVersion(Base):
    """A user who registered a strategy version; append-only (migration 0006)."""
    __tablename__ = "user_strategy_versions"

    user_id = Column(String, ForeignKey("users.id"), primary_key=True)
    version_id = Column(String(80), ForeignKey("strategy_versions.version_id"), primary_key=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class UserStrategyTag(Base):
    """A user's own name for a version they hold. A tag is never moved or
    removed (migration 0006): it always names the version it was given to."""
    __tablename__ = "user_strategy_tags"
    __table_args__ = (
        ForeignKeyConstraint(["user_id", "version_id"],
                             ["user_strategy_versions.user_id", "user_strategy_versions.version_id"],
                             name="fk_user_strategy_tags_held_version"),
    )

    user_id = Column(String, primary_key=True)
    label = Column(String(64), primary_key=True)
    version_id = Column(String(80), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class ResearchWorker(Base):
    """Liveness record of a research worker process (heartbeat)."""
    __tablename__ = "research_workers"

    id = Column(String(128), primary_key=True)
    hostname = Column(String(255), nullable=False)
    pid = Column(Integer, nullable=False)
    started_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    last_seen_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    current_job_id = Column(String, nullable=True)
    # The QS_PROCESS_ROLE it runs as, which decides the job kinds it claims.
    role = Column(String(32), nullable=False, default="research-worker",
                  server_default="research-worker")


class AuditChainLink(Base):
    """Hash-chain link for tamper-evident audit history."""
    __tablename__ = "audit_chain_links"

    id = Column(String, primary_key=True, default=gen_uuid)
    sequence = Column(BigInteger, nullable=False, unique=True)
    audit_log_id = Column(String, ForeignKey("audit_logs.id"), nullable=False, unique=True, index=True)
    previous_hash = Column(String(64), nullable=False)
    entry_hash = Column(String(64), nullable=False, unique=True)
    checkpoint_signature = Column(Text, nullable=False)
    signing_key_id = Column(String, nullable=True)  # FK to server_signing_keys for historical verification
    created_at = Column(DateTime(timezone=True), default=utcnow)


# --- Refresh Token (Item 1: cookie-based auth with rotation) ------------------

class RefreshToken(Base):
    """Refresh tokens for cookie-based session management with family rotation."""
    __tablename__ = "refresh_tokens"
    __table_args__ = (UniqueConstraint("token_hash", name="uq_refresh_token_hash"),)

    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    token_hash = Column(String(64), nullable=False)  # SHA-256 of the opaque token (unique: uq_refresh_token_hash)
    family_id = Column(String, nullable=False, index=True)       # rotation chain family
    is_used = Column(Boolean, default=False)                     # set True on rotation
    is_revoked = Column(Boolean, default=False)                  # set True on reuse-detection
    created_at = Column(DateTime(timezone=True), default=utcnow)
    expires_at = Column(DateTime(timezone=True), nullable=False)


# --- Server Signing Key History (Item 8: audit key rotation) ------------------

class ServerSigningKey(Base):
    """Historical record of server ML-DSA signing keys for audit verification."""
    __tablename__ = "server_signing_keys"

    key_id = Column(String, primary_key=True, default=gen_uuid)
    algorithm = Column(String(32), nullable=False, default="ML-DSA-65")
    public_key = Column(Text, nullable=False)      # base64 public key
    fingerprint = Column(String(64), nullable=False, unique=True)  # SHA-256 of public key bytes
    status = Column(String(16), nullable=False, default="active")  # active | retired | revoked
    created_at = Column(DateTime(timezone=True), default=utcnow)
    activated_at = Column(DateTime(timezone=True), default=utcnow)
    retired_at = Column(DateTime(timezone=True), nullable=True)
