<div align="center">

<img src="frontend/favicon.png" alt="QuantumSentinel Logo" width="80" height="80">

# QuantumSentinel

**Open-source quantitative research and paper-trading platform with post-quantum security primitives**

[![CI](https://github.com/BugHunterX2101/quantumsentinel-web/actions/workflows/ci.yml/badge.svg)](https://github.com/BugHunterX2101/quantumsentinel-web/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Tests](https://img.shields.io/badge/Tests-pytest-blue)](tests/)
[![FIPS 203](https://img.shields.io/badge/FIPS_203-ML--KEM--768-cyan)](https://csrc.nist.gov/pubs/fips/203/final)
[![FIPS 204](https://img.shields.io/badge/FIPS_204-ML--DSA--65-purple)](https://csrc.nist.gov/pubs/fips/204/final)
[![License](https://img.shields.io/badge/License-AGPL_3.0--only-blue)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![Paper Trading](https://img.shields.io/badge/Trading-Paper_Only-orange)](SECURITY.md)

*Post-quantum security primitives · realistic backtesting · walk-forward validation · factor modelling · optional C++ kernels*

</div>

---

> **Safety boundary:** QuantumSentinel is paper-trading and research software. It is not a live brokerage, custodian, financial adviser, or production-certified cryptographic service. Never connect production financial credentials without completing the hardening steps in [SECURITY.md](SECURITY.md).

---

## What Makes QuantumSentinel Different?

Two things that rarely appear together — in one open-source codebase:

**Post-Quantum Cryptography (research / integration-ready)**
- A **hybrid X25519 + ML-KEM-768** handshake prototype (FIPS 203) runs at sign-in. Encapsulation, key derivation and transcript signing happen server-side; browser sessions themselves are protected by TLS + HttpOnly cookies
- **Handshake V2**: full-transcript ML-DSA-65 signing, atomic nonce replay protection (Redis `SET NX`), server identity pinning (startup-enforced `TRUSTED_SERVER_DSA_FINGERPRINT`; hard-fail browser pin)
- **HttpOnly cookie auth**: access + refresh tokens in `Secure; SameSite=Strict` cookies — never exposed to JavaScript. Refresh-token rotation with family-based reuse detection
- **CSRF double-submit** pattern for all state-changing requests; **HMAC-SHA256 request signing** for SDK/API clients
- Production orders use a canonical `QS-ORDER-V1` payload, client ML-DSA-65 signature, bounded expiry, nonce, and idempotency key
- Audit records are server-signed with ML-DSA and protected by a SHA-256 hash chain with `signing_key_id` for historical verification across key rotations
- **Kill switches** (global/user/asset-level) stored in Redis for multi-worker consistency
- Passwords use Argon2id; locally stored private-key and webhook material uses Fernet authenticated encryption


**Quantitative Research Engine**
- Backtested systematic strategies **under realistic transaction-cost and execution assumptions** — not toy MA crossovers with perfect fills
- Walk-forward validation that actually catches overfitting — not just in-sample Sharpe
- Fama-MacBeth cross-sectional factor regressions with Newey-West corrected t-statistics
- Deflated Sharpe Ratio, block bootstrap, permutation testing — statistical guard rails that quant desks actually use
- Optional C++ kernels (pybind11) for rolling correlation, HMM forward pass, and backtest loop — with transparent NumPy fallback

---

## System Architecture

```mermaid
flowchart TB
    subgraph Client["Browser Client"]
        FE["Vanilla JS SPA\nWeb Crypto API · No build step required"]
    end

    subgraph Gateway["FastAPI Gateway"]
        MW["Security Middleware\nCORS · Rate Limiter · CSP · CSRF"]
        AUTH_MW["HttpOnly Cookie Auth\nRefresh-token rotation · CSRF double-submit"]
        WS["WebSocket Stream\n/api/signals/stream"]
        SPA["SPA Catch-all\n/{path:path} → index.html"]
    end

    subgraph PQC["PQC Crypto Layer (pqc.py)"]
        KEM["ML-KEM-768\nFIPS 203\n1184B pk · 1088B ct · 32B ss"]
        DSA["ML-DSA-65\nFIPS 204\n1952B pk · 3309B sig"]
        X25519["X25519\nRFC 7748\nClassical hybrid leg"]
        HKDF["HKDF-SHA256\nSession key derivation"]
        KEM --- HKDF
        X25519 --- HKDF
    end

    subgraph CoreSvcs["Core Services"]
        AUTH["auth_service\nHttpOnly cookie auth · Argon2id\nPQC Handshake V2 · Refresh rotation\nCSRF · Atomic nonce replay"]
        SIG["signal_engine\nSBA · RSI-14 · MACD 12/26/9\nLive price · 20s/15s cache"]
        TRADE["paper_broker + trading_service\nServer-side cash ledger · Atomic reservations\nOrder sweeper · Fill rules"]
        PORT["portfolio_service\nPositions · Equity curve\nSharpe · VaR · Drawdown"]
        SEC["security_service\nServer ML-DSA identity\nAudit chain · Key history\n90-day rotation · Kill switches"]
        INTG["integration_service\nScoped API keys\nHMAC-SHA256 request signing\nFernet-encrypted secrets"]
    end

    subgraph Research["Quant Research Engine"]
        BACK["backtest_service\nEvent-driven · Execution model\nCommission · spread · slippage"]
        WF["walk_forward\nRolling/Expanding windows\nOOS Sharpe · Overfitting flag"]
        ALPHA["alpha_research\nIC · Rank IC · ICIR\nDecay analysis · Quintile returns"]
        FACTOR["factor_model\nFama-MacBeth regression\nNewey-West t-statistics"]
        CORR["correlation_engine\nShrinkage (Ledoit-Wolf)\nPCA denoising"]
        OPT["portfolio_optimization\nMean-Variance · turnover-aware MVO\nRisk-Parity · Efficient Frontier"]
        REGIME["regime_detection\n2-state HMM · Viterbi\nVol/Trend regime"]
        STAT["stat_tests\nDSR · Bootstrap CI\nPermutation · ADF · Cointegration"]
        NEUTRAL["neutral_strategies\nPairs trading · Kalman filter\nOU half-life"]
        CPP["cpp_ext\nC++ kernels (pybind11)\nNumPy fallback"]
        BENCH["latency_bench\np50/p95/p99/p99.9\nC++ vs Python speedup"]
        REPORT["report_generator\n7-section JSON report\nExecutive → Frontier"]
    end

    subgraph Persistence["Persistence"]
        DB[("PostgreSQL 16\nSQLAlchemy 2.0 · Alembic\nRefresh tokens · Key history")]
        REDIS[("Redis\nRate limiting · Nonce replay\nKill switches · Refresh cache")]
    end

    subgraph External["External APIs"]
        YF["Yahoo Finance\n3-month OHLCV · fast_info"]
    end

    Client <-->|"HTTPS / WSS · HttpOnly cookies"| Gateway
    Gateway --> AUTH_MW --> CoreSvcs
    Gateway --> AUTH_MW --> Research
    Gateway --> WS --> SIG
    Gateway --> SPA

    AUTH --> PQC
    SEC --> PQC
    TRADE --> PQC

    CoreSvcs --> DB
    CoreSvcs --> REDIS

    SIG --> YF
    TRADE --> YF

    Research --> CPP
    REPORT --> WF & FACTOR & REGIME & STAT & OPT & ALPHA
```

---

## Research Pipeline — End to End

```mermaid
flowchart LR
    YF["Yahoo Finance\nOHLCV · fast_info\nAny world ticker"]

    subgraph FE["Feature Engineering"]
        F1["Momentum · Reversal\n20-day / cross-sectional"]
        F2["Volatility · Quality\nSharpe-weighted"]
        F3["SBA Spin · HMM State\nQuantum-inspired + regime"]
    end

    subgraph EXEC["Execution Simulator"]
        E1["1-bar execution delay"]
        E2["Bid-ask spread (bps)"]
        E3["Commission model"]
        E4["Slippage (market impact)"]
        E5["Short selling + borrow cost"]
        E6["Leverage limits · Cash constraints"]
        E7["Partial fills"]
    end

    subgraph WF["Walk-Forward Validation"]
        W1["Rolling window splits"]
        W2["Expanding window splits"]
        W3["Per-fold IS optimization"]
        W4["Per-fold OOS Sharpe"]
        W5["Overfitting detection flag"]
    end

    subgraph FACTOR["Factor & Regime"]
        FA["Fama-MacBeth\nCross-sectional regression"]
        HMM["2-state HMM\nBull/Bear detection"]
        NW["Newey-West\nAutocorrelation-corrected t-stats"]
    end

    subgraph STAT["Statistical Validation"]
        S1["Newey-West t-statistic"]
        S2["Deflated Sharpe Ratio (DSR)"]
        S3["Block Bootstrap CI (95%)"]
        S4["Permutation p-value"]
        S5["Ljung-Box autocorrelation"]
        S6["ADF unit-root test"]
    end

    subgraph RISK["Risk Decomposition"]
        R1["CVaR 1% / 5%"]
        R2["Sortino · Calmar · Omega"]
        R3["Max drawdown · Duration"]
        R4["Turnover analysis"]
    end

    YF --> FE --> EXEC --> WF --> FACTOR --> STAT --> RISK --> RPT

    RPT["7-Section\nResearch Report\nJSON output"]
```

---

## PQC Hybrid Handshake Protocol

```mermaid
sequenceDiagram
    participant BR as Browser (Web Crypto API)
    participant GW as FastAPI Gateway
    participant PQC as pqc.py
    participant DB as Database

    Note over BR,DB: Phase 1 — Password Authentication
    BR->>GW: POST /api/auth/login {email, password}
    GW->>DB: Argon2id password verification
    DB-->>GW: User record
    GW-->>BR: RS256 JWT (15 min TTL) + expires_in

    Note over BR,DB: Phase 2 — Hybrid Post-Quantum Key Exchange
    BR->>BR: Generate X25519 ephemeral keypair
    BR->>GW: POST /api/auth/pqc-handshake {x25519_pub_b64, client_nonce_b64}
    GW->>PQC: kem_keygen() → ML-KEM-768 server key
    GW->>PQC: kem_encapsulate(server_kem_pk) → ciphertext + KEM_secret
    GW->>PQC: x25519_exchange(server_priv, client_x25519_pub) → X25519_secret
    GW->>PQC: HKDF-SHA256(X25519_secret ‖ KEM_secret ‖ nonces) → session_key
    GW->>PQC: dsa_sign(server_dsa_sk, ServerHello_payload) → ML-DSA-65 signature
    GW->>GW: Store short-lived session state
    GW-->>BR: ServerHello {kem_ciphertext, server_x25519_pub, ml_dsa_signature, ...}
    BR->>BR: Compare server fingerprint with the pinned one (mismatch = untrusted)
    Note over BR,GW: Research prototype: the browser holds no ML-KEM key and does not\nverify ML-DSA. Session security is TLS + HttpOnly cookies.
```

---

## Database Schema

```mermaid
erDiagram
    users {
        string id PK
        string email UK
        string password_hash
        string tier
        boolean is_active
        datetime created_at
    }
    trades {
        string id PK
        string user_id FK
        string asset
        string side
        float quantity
        string order_type
        string status
        float filled_price
        string pqc_signature
        datetime submitted_at
    }
    positions {
        string id PK
        string user_id FK
        string asset
        float quantity
        float avg_entry_price
        float realized_pnl
        datetime updated_at
    }
    key_pairs {
        string id PK
        string user_id FK
        string algorithm
        text public_key_b64
        boolean is_active
        int rotation_count
        datetime created_at
    }
    audit_logs {
        string id PK
        string user_id FK
        string action
        string resource_type
        string pqc_signature
        datetime created_at
    }
    order_security_records {
        string trade_id FK
        string nonce UK
        string request_hash
        string signature_mode
        datetime expires_at
    }
    idempotency_records {
        string user_id FK
        string idempotency_key UK
        string request_hash
        json response_json
    }
    audit_chain_links {
        int sequence UK
        string audit_log_id FK
        string previous_hash
        string entry_hash
    }
    api_keys {
        string id PK
        string user_id FK
        string name
        string prefix
        json scopes
        boolean is_revoked
        datetime expires_at
    }
    webhooks {
        string id PK
        string user_id FK
        string url
        json event_types
        boolean is_active
        datetime last_delivery_at
    }

    users ||--o{ trades : "places"
    users ||--o{ positions : "holds"
    users ||--o{ key_pairs : "owns"
    users ||--o{ audit_logs : "generates"
    users ||--o{ order_security_records : "authorises"
    users ||--o{ idempotency_records : "retries"
    audit_logs ||--|| audit_chain_links : "chains"
    users ||--o{ api_keys : "manages"
    users ||--o{ webhooks : "configures"
```

---

## Capabilities at a Glance

### Post-Quantum Cryptography

| What | How | Standard |
|---|---|---|
| Session key exchange | Hybrid X25519 + ML-KEM-768 → HKDF-SHA256 | FIPS 203, RFC 7748 |
| Order authorisation | Canonical `QS-ORDER-V1` payload · ML-DSA-65 client signature in production · nonce/expiry/idempotency | FIPS 204 |
| Audit trail | Server-signed entries · SHA-256 hash chain · ML-DSA checkpoints | FIPS 204 |
| Password hashing | Argon2id with OWASP-oriented parameters; legacy PBKDF2 upgrades on login | Argon2 |
| Keys at rest | Fernet authenticated encryption for local development storage | Fernet specification |
| JWT auth | RS256, 15-min TTL, nonce replay protection | RFC 7518 |
| Key rotation | 90-day policy enforced on ML-KEM + ML-DSA keypairs | FIPS 203/204 |

### Order Security and Execution Boundary

Orders pass through a security/risk boundary before the paper broker or an
external paper-trading adapter is called:

```text
Order request → risk gate → canonical QS-ORDER-V1 payload → signature check
              → nonce/replay check → idempotency check → execution → audit chain
```

- Production requests must include a client-held ML-DSA-65 signature, `order_id`,
  timestamp, expiry, nonce, and `Idempotency-Key`.
- Reusing a nonce is rejected; reusing an idempotency key with the same payload
  returns the initial result, while a changed payload is rejected.
- The risk gate checks kill switches, order notional, position availability, and
  projected gross leverage. Development paper trading uses visibly labelled
  server attestation for compatibility; it is not client order authorisation.

### Quant-Math Correctness Auditing

The research engine has been through repeated, source-verified correctness
passes rather than a single review: every formula is checked against its
primary reference (NIST FIPS text, the original paper, or a textbook
derivation) and, where practical, against an independent numerical
reproduction — not accepted on the strength of a code review alone. Past
rounds have caught and fixed, among others, a Sortino downside-deviation
denominator error, an inconsistent Bollinger Band `ddof` convention, a
sign-flip in capacity-degradation analysis, MacKinnon (2010) finite-sample
critical values for Engle-Granger cointegration, a Deflated Sharpe Ratio
variance-formula error, a risk-free-rate omission in the efficient-frontier
Sharpe calculation, and event-driven cost-basis corruption on position
flips — each with a regression test that is verified to fail against the
pre-fix code before being accepted. Concurrency-safety issues (unlocked
shared-state mutation, TOCTOU races on token rotation, and an audit
hash-chain append race) have received the same treatment. `git log` is the
source of truth for the full history of these fixes.

### Research Reproducibility

`research_metadata.py` provides versioned experiment records and dataset
lineage fields: assets, date range, source, adjustment policy, retrieval time,
feature version, parameters, execution model, random seed, Git commit hash,
data hash, IS/OOS metrics, and statistical results. Yahoo Finance daily-bar
data is explicitly labelled as not survivorship-free or point-in-time validated.

`dataset_format.py` names frozen data by its content. Its typed tables are
daily bars keyed by symbol and session date, corporate actions, and the
instruments (exchange, timezone, quote currency). The
`qs-col-sha256-v1` hash covers the values, not a file. The dataset id
`qs-ds-sha256-v1:<hex>` also covers the provider, licence, adjustment policy and
session boundary, so snapshots that differ in any of them never share an id.
`dataset_store.py` keeps each dataset as one write-once file at
`qs-ds-sha256-v1/<2 hex>/<hex>` and rehashes it on every read. Golden vectors
for other implementations are in
[`tests/fixtures/qs_col_sha256_v1.json`](tests/fixtures/qs_col_sha256_v1.json).

`dataset_providers.py` turns symbols and a date range into datasets, one per
family (equities, indices, crypto, FX, continuous futures). Yahoo (yfinance) is
the only provider and is marked `personal_use_only`. Yahoo serves no raw
prices: its bars and dividends are split-adjusted as of the fetch, so its
datasets say `adjustment: split`. Crypto bars are UTC days of CoinMarketCap's
composite price, and sessions still open at retrieval are left out.
`dataset_registry.py` records each verified dataset in `dataset_versions`
(migration 0004). There, CHECKs tie the id to the stored manifest and triggers
refuse UPDATE, DELETE and TRUNCATE. `user_datasets` lists a dataset only to the
users who fetched it.

`POST /api/research/datasets` queues a snapshot job. The job process fetches
and stores the blobs under `DATASET_ROOT`. The worker then reads each blob back,
rehashes it against its id and the reported file hash, and registers only what
verifies.

Research jobs read prices only through `market_data.py`, never from yfinance
directly. Backtests, walk-forward, event backtests, alpha, factor, correlation,
optimisation, regime, neutral, pairs, latency and report requests take optional
`dataset_ids` (datasets the caller holds); without them the job snapshots its
symbols first. Either way the result's `market_data` and the audit event name
the datasets it was computed from, and the worker registers a snapshot before
it stores the result. Prices keep `yf.download(auto_adjust=True)`'s layout and
meaning: dividends are added back to the split-adjusted bars with
prod(1 − dividend / previous close), Yahoo's own Adj Close formula, except that
pence-quoted London listings get their whole dividend (Yahoo's Adj Close adds
back a hundredth of it). `period` is a trailing window that ends at the data's
last completed session, so a rerun on a result's `market_data.datasets`
computes on the same bars.

A dataset family can have a sealed holdout (`dataset_holdouts`, migration
0005), set by an operator with `python -m backend.manage set-holdout`. Research
jobs then see that family's bars and dividends only from before the holdout
start: `market_data.py` drops the rest before it computes the trailing window,
so a job computes what it would on datasets cut at the start. The worker reads
the starts before each job, and refuses the result (409) if a start changed
while the job ran; the result's `market_data.holdouts` and the audit event name
the starts that applied. A start can only move later, which releases the old
holdout to research; triggers refuse earlier starts and any UPDATE, DELETE or
TRUNCATE. Limits: the held-back rows are still in the blobs the worker can read,
and are kept from jobs by this code path, not by storage permissions; and since
Yahoo's prices are split-adjusted when fetched, a split after the start still
scales earlier price levels (returns are unchanged).

The holdout is read once per strategy, by the holdout evaluation
([`holdout_evaluation.py`](backend/services/holdout_evaluation.py), migration
0011). An operator queues it for a strategy whose validation passed
(`manage final-evaluate`). Only the research evaluator runs it, as
`qs_evaluator`:

- **It spends the attempt first.** Before it reads any data, it writes and
  commits a `holdout_attempts` row. One attempt is allowed per user, strategy
  version, dataset family and holdout start. The job has a single attempt,
  and is never handed back on shutdown, so a crash or a data error still
  spends it.
- **It grades only a strategy chosen without the holdout.** The verdict's
  signed manifest must name the current holdout start. The evaluation must
  then reproduce exactly when re-run on its datasets cut at that start.
- **The holdout run.** The strategy then runs on the uncut data from the
  evaluation's first session, and only the returns from the start on are
  graded.
- **The grade.** The holdout policy (`qs-holdout-policy-v1`) passes a
  strategy if and only if it has at least 63 holdout sessions and an
  annualised Sharpe ratio of at least 0.5. Anything else fails closed.
- **Where the figures go.** The grade, its figures and its signed manifest
  are kept only in `holdout_evaluations`, which the research worker cannot
  read. The job's result, its audit event and the owner's view say only
  whether it passed.
- **The holdout counts as a trial.** Each attempt counts as one more trial
  of the strategy's research family, so a strategy picked after a holdout
  grade is deflated for it.

A strategy version that passed both is approved by a person
([`strategy_approvals.py`](backend/services/strategy_approvals.py), migration
0024), the last step before it can be started in shadow (below; nothing runs
a strategy yet). The approval names one holdout grade, and through it the
verdict that grade was given on:

- **Only on passing evidence.** The grade and the verdict must both have
  passed, and the grade must be the version's latest on its dataset family,
  so the pass of an older window cannot be picked over a later grade. Both
  signed manifests must verify and name these rows, and the caller must
  still hold the version. Foreign keys and checks in the database refuse an
  approval whose verdict or grade failed, or that belongs to another user or
  version.
- **From a browser session only.** Approving and withdrawing need the
  `qs_access` cookie with this session's `X-CSRF-Token`; a bearer token or
  an API key is refused (`401`). No worker role can read or write
  approvals.
- **Withdrawal is a new row.** `strategy_approvals` is append-only: the rows
  of a user's version alternate approved, withdrawn, approved, and the last
  one is the version's state. Approving again on the same grade returns the
  approval in force (`200`); approving on another grade while one is in
  force is refused (`409`, withdraw first). Each new row is a signed audit
  event (`STRATEGY_APPROVED`, `STRATEGY_APPROVAL_WITHDRAWN`).

The person then starts the approved version in shadow
([`strategy_deployments.py`](backend/services/strategy_deployments.py),
migration 0025). Shadow places no orders: a deployment records the
decision, and the strategy runtime runs its sessions (below):

- **Under the approval in force.** A start names the version's approval in
  force, and a foreign key ties it to an approval row of the same user and
  version. One deployment of a version runs at a time: starting it again
  under the same approval returns it (`200`); starting it under another
  approval is refused (`409`, stop it first).
- **Stopping is a new row.** `strategy_deployments` is append-only: the rows
  of a user's version alternate started, stopped, and the last one is the
  version's stop flag, read under the version's lock. The owner stops a
  deployment (`owner_stopped`), and withdrawing its approval stops it in the
  same transaction (`approval_withdrawn`). Each new row is a signed audit
  event (`STRATEGY_DEPLOYMENT_STARTED`, `STRATEGY_DEPLOYMENT_STOPPED`); a
  start's event names the approval and both signed manifests it binds.
- **Whether a canary could run it unchanged.** Each start records
  `canary_eligible` and the reasons it could not: shorting, over 5% in one
  asset or over 1x gross as the spec declares them, and a validation on
  datasets snapshotted before the bar checks. The API cannot read the
  dataset blobs, so it cannot check currency or instrument type: every start
  lists `instruments_not_determined` until the runtime can.
- **From a browser session only**, as for approvals.

A started deployment then runs in shadow, one session at a time
([`shadow_runs.py`](backend/services/shadow_runs.py), migration 0026): a
`shadow_session` job, which only the strategy runtime claims, continues the
deployment's book on one new session and records the orders the strategy
would place, without placing any. A scheduler in the API queues each
session as it falls due
([`shadow_scheduler.py`](backend/services/shadow_scheduler.py)); no endpoint
queues one.

- **On a fresh snapshot, past the holdout.** A session takes a snapshot of
  the universe's prices up to its date and reads past the dataset holdouts:
  the newest bars are always inside one, and a shadow session judges
  nothing, so the holdout keeps its use as a seal on research. The runtime
  cannot read the holdout tables, and a job that applied or reported a
  holdout is refused.
- **One book, in date order.** The first session starts flat with the
  initial capital the deployment was started with, on the period before it
  as the strategy's history; each later one must act on the session that
  follows the last one recorded, and continues its book. A session that
  cannot run yet (its prices are not all published, or an earlier session
  has not run) fails with `409` and can be queued again; one that can never
  run as asked fails with `422`: a session already run or before the last
  one, a stopped deployment, a deployment started before a start recorded
  its period and capital (stop it and start it again), a bar on a day its
  market was closed, a market with no calendar, an FX universe for now. A
  session recorded while another ran refuses the other, and the database
  refuses two sessions of the same number or date.
- **A first session the runtime dates.** Only a deployment's first session
  can be queued without its date. The runtime reads a month of the
  universe's prices to learn the markets it trades in, then acts on the
  newest session every one of them holds whose bar is final in each (local
  midnight after it), if the close it fills at has not passed; if it has,
  the job fails with `409` and waits for the next session. Both reads are
  registered with the job, and if the markets differ between them it fails
  with `409`.
- **Queued by a scheduler in the API.** Every API process ticks it each
  `SHADOW_SCHEDULE_INTERVAL_SECONDS`, and an advisory lock lets one of them
  queue at a time. It reads only the database, as the app role. For each
  running deployment with a recorded period and capital and no shadow job of
  its own queued or running, it queues the first session without a date, or
  the session after the last one recorded: the first day after it that is a
  session of every market that session recorded, once its bar is final in
  each. A session past its deadline is still queued and recorded late, so
  missed sessions are caught up in date order, one at a time. One refused
  with `422` is never queued again; one refused otherwise, or cancelled, is
  queued again `SHADOW_RETRY_PAUSE_SECONDS` later. A day some calendar
  cannot answer (a year not yet reviewed) stops the chain there, and every
  tick logs it. Shadow jobs count towards their owner's active-job limit, so
  a person at the limit holds back their own sessions and no one else's.
  Only a `strategy-runtime` worker runs them: where none runs (the
  development Compose file, the embedded worker), set
  `SHADOW_SCHEDULER_ENABLED=false`, or each running deployment's next
  session waits queued and holds one of its owner's job slots.
- **What it would do, labelled.** Each order is the strategy's intent for
  the next session's close (`fill_model` `next_bar_close`,
  `execution_environment` `SIMULATION`), netted per symbol and, for a
  long-only strategy, never a sell past what it holds. It carries the
  session's close and the live quote seen as the job ran, if any. A
  session's `labels` say what else qualifies it: `single_source`,
  `currency_mixed`, `bars_unchecked`, `bar_gaps`, `no_quote`.
- **Late by the database's clock.** The deadline is the earliest close of
  the next session over the universe's markets, which each session records
  (`markets`); the runtime recomputes the deadline from them before it
  records the session. The database stamps each session as it is written
  and marks it `late` past the deadline.
- **Only while it runs.** The runtime checks that the deployment still runs
  when it starts a session and again, under the version's lock, when it
  records it; a stop in between records nothing. Sessions and their orders
  are append-only, and each is a signed audit event (`SHADOW_SESSION`).

### Research Engine

| Module | Capabilities |
|---|---|
| **Backtest Engine** | Event-driven loop · 1-bar execution delay · commission model · bid-ask spread · slippage · short selling · borrow costs · leverage limits · cash constraints · partial fills |
| **Walk-Forward Validation** | Rolling & expanding windows · per-fold IS parameter optimisation · per-fold OOS Sharpe · overfitting detection flag · IS/OOS degradation analysis |
| **Alpha Research** | IC · Rank IC · ICIR · hit rate · decay analysis (1–20 bar horizon) · quintile/decile returns · signal turnover · long-short spread |
| **Fama-MacBeth Factor Model** | Cross-sectional regression · Newey-West autocorrelation-corrected t-statistics · factor premia per asset · per-period R² · factor significance testing |
| **Correlation Engine** | Sample covariance · Ledoit-Wolf shrinkage · PCA denoising · shrinkage intensity optimisation · rolling 252-day window |
| **Portfolio Optimisation** | Mean-variance (Markowitz) · turnover-aware MVO · Risk-Parity · Min-Volatility · Equal-Weight · efficient frontier computation |
| **HMM Regime Detection** | 2-state Gaussian HMM (bull/bear) · Viterbi sequence decoding · volatility regime · trend regime · transition probability matrix |
| **Statistical Testing** | Newey-West t-test · Deflated Sharpe Ratio (DSR) · block bootstrap CI · permutation p-value · Ljung-Box autocorrelation · ADF unit-root · Durbin-Watson · Engle-Granger cointegration |
| **Stat Arb / Pairs Trading** | Engle-Granger cointegration · Kalman filter hedge ratio · z-score entry/exit signals · Ornstein-Uhlenbeck half-life · spread mean-reversion test |
| **C++ Kernels** | pybind11 extension: `rolling_corr` (T×N×N) · `hmm_forward` (scaled forward algorithm) · `backtest_loop` — numerically identical NumPy fallback |
| **Latency Profiler** | `TimerStats` dataclass · per-stage repeated runs · p50/p95/p99/p99.9 percentiles · C++ vs Python speedup benchmark with numerical equivalence check |
| **Research Report** | 7-section structured JSON output covering the full pipeline from executive summary to efficient frontier |

### Trading Terminal

**Navigation Tabs (9):** Dashboard · Order Desk · Strategies · Research · Lab · Portfolio · Security · Integrations · Open Source

- **Signal Engine** — SBA + RSI-14 + MACD 12/26/9 + 20-day momentum + Bollinger Band Width + AI-generated insight text
- **Live Prices** — 5s micro-cached `fast_info` prices for any world ticker via Yahoo Finance
- **Asset Intelligence** — Instrument type · exchange · market open/closed status · fractional & 24/7 flags
- **Paper Trading** — internal paper broker only (no external broker client): server-side cash ledger with atomic cash reservation for open orders, fills against live Yahoo Finance prices, orders rejected when no current price exists, resting orders filled by a background sweeper
- **Order Types** — Market / Limit / Stop / Stop-Limit · Day / GTC / IOC · 30s duplicate guard · oversell prevention · dynamic 5% cap
- **Global Markets** — 9 exchanges: NYSE/NASDAQ, NSE/BSE, LSE, Xetra, TSE, HKEX, ASX, TSX, Crypto — with live market-hours detection
- **Portfolio Risk** — Mark-to-market positions · unrealised/realised P&L · equity curve · Sharpe · VaR 95/99 · CSV export
- **Lab (Advanced Tools)** — Event-driven backtest · Market regime detection (HMM) · Market-neutral L/S strategy · Pairs trading (Engle-Granger + Kalman filter) · Pipeline latency benchmark — each with full result rendering in-browser
- **Enterprise SDK** — Scoped `X-QS-API-KEY` credentials: `read` / `trade` / `admin` · SHA-256 stored hash
- **Signed Webhooks** — HTTPS-only · HMAC-SHA256 event signatures · Fernet-encrypted secrets at rest
- **Observability** — Prometheus metrics (HTTP request counts, latency histograms) behind auth guard

---

## Repository Structure

```
quantumsentinel-web/
│
├── backend/
│   ├── main.py                          ← Central router · middleware · WebSocket · SPA fallback
│   ├── models.py                        ← SQLAlchemy 2.0 schema (20 tables)
│   ├── schemas.py                       ← Pydantic v2 request/response validation (all endpoints)
│   ├── database.py                      ← PostgreSQL engine · pool · session limits · migrate()
│   ├── migrations/                      ← Alembic schema revisions (applied at startup or via manage.py)
│   ├── config.py                        ← ENV-driven config with production safety constraints
│   ├── worker.py                        ← Research worker: claims jobs · runs each in a killable child process
│   │
│   ├── crypto/
│   │   └── pqc.py                       ← ML-KEM-768 · ML-DSA-65 · X25519 · HKDF · registry
│   │
│   └── services/
│       │   ── Core Services ─────────────────────────────────────────────
│       ├── auth_service.py              ← JWT · Argon2id · PQC handshake · nonce TTL store
│       ├── signal_engine.py             ← SBA · RSI · MACD · live price · asset info · caching
│       ├── paper_broker.py              ← Paper cash ledger · atomic reservations · fills · order sweeper
│       ├── trading_service.py           ← Strict market prices · paper fill rules
│       ├── portfolio_service.py         ← Positions · mark-to-market · equity curve · Sharpe · VaR
│       ├── order_security.py            ← canonical orders · nonce/idempotency · risk gate
│       ├── research_metadata.py         ← experiment manifests · data lineage
│       ├── dataset_format.py            ← Dataset tables · qs-col-sha256-v1 logical hash · dataset ids · blob format
│       ├── dataset_store.py             ← Content-addressed, write-once dataset files, verified on every read
│       ├── dataset_providers.py         ← Provider interface · yfinance (personal use only) · dataset families
│       ├── dataset_registry.py          ← Immutable dataset_versions rows · who holds which dataset
│       ├── dataset_holdouts.py          ← Sealed holdout start per dataset family · only moves later
│       ├── holdout_evaluation.py        ← One-shot holdout grade of a passing strategy · research evaluator only
│       ├── strategy_approvals.py        ← A person approves a version on its passing grade · append-only, session only
│       ├── strategy_deployments.py      ← A person starts an approved version in shadow · stop flag · canary record
│       ├── shadow_runs.py               ← A deployment's shadow sessions · one book in date order · intended orders
│       ├── shadow_scheduler.py          ← Queues each running deployment's next shadow session as it falls due
│       ├── live_quotes.py               ← The live quote of one asset (yfinance), for paper fills and shadow orders
│       ├── market_data.py               ← Research prices from frozen datasets · total return · trailing windows
│       ├── security_service.py          ← server identity · signed audit hash chain · key health
│       ├── integration_service.py       ← Scoped API keys · SSRF-guarded signed webhooks
│       │
│       │   ── Research Engine ─────────────────────────────────────────
│       ├── research_jobs.py             ← Job queue · leases · per-user limit · cancel · results
│       ├── research_tasks.py            ← The research computations a job runs, one function per kind
│       ├── backtest_service.py          ← Event-driven backtest with full execution cost model
│       ├── execution_model.py           ← Commission · spread · slippage · borrow cost models
│       ├── walk_forward.py              ← Rolling/expanding walk-forward OOS validation
│       ├── alpha_research.py            ← IC · Rank IC · ICIR · decay analysis · quintile returns
│       ├── factor_model.py              ← Fama-MacBeth cross-sectional regression · Newey-West
│       ├── correlation_engine.py        ← Shrinkage (Ledoit-Wolf) · PCA denoising
│       ├── portfolio_optimization.py    ← Mean-variance · turnover-aware MVO · Risk-Parity · frontier
│       ├── regime_detection.py          ← 2-state HMM · Viterbi · vol/trend regime
│       ├── stat_tests.py                ← DSR · bootstrap · permutation · ADF · cointegration
│       ├── neutral_strategies.py        ← Pairs trading · Kalman filter · OU half-life
│       ├── report_generator.py          ← 7-section structured JSON research report
│       ├── cpp_ext.py                   ← C++ kernel wrapper + NumPy fallback (auto-selects)
│       ├── latency_bench.py             ← p50/p95/p99/p99.9 pipeline profiler + C++ speedup
│       ├── event_simulator.py           ← Event-driven backtest with 1-bar delay · realistic fills
│       ├── redis_store.py               ← Redis session/nonce/kill-switch helper (optional fallback)
│       │
│       │   ── Market Microstructure ────────────────────────────────────
│       ├── market_microstructure.py      ← L2 order-book analytics · OBI · microprice · spread
│       ├── l2_event_replay.py           ← Incremental L2 replay · strategy → paper orders → fills · CSV/record loaders
│       ├── order_book.py                ← L2 book on integer ticks · MARKET vs PAPER ownership · FIFO queue position
│       ├── matching_engine.py           ← ADD/CANCEL/MODIFY/TRADE processing · one event per fill · stops · IOC/FOK
│       ├── paper_exchange.py            ← Latency-aware simulator · cash/position checks · automatic execution analytics
│       ├── latency_model.py             ← Configurable latency simulation · 7 presets
│       ├── execution_analytics.py       ← Adverse selection · implementation shortfall · capacity
│       └── experiment_registry.py       ← Experiment tracking · ML-DSA signed manifests · gates
│
├── cpp/                                 ← C++ performance kernels (pybind11)
│   ├── qs_fast.cpp                      ← rolling_corr · hmm_forward · backtest_loop
│   ├── setup.py                         ← Cross-platform build: MinGW (Windows) / GCC / Clang
│   └── target-platform extension built in CI/Docker (not committed)
│
├── frontend/                            ← Vanilla JS SPA (zero build step)
│   ├── index.html                       ← App shell · 9-tab navigation · all forms
│   ├── app.js                           ← ~3500-line SPA: auth · trading · portfolio · research · lab · WS
│   ├── bg3d.js                          ← Three.js 3D particle background engine
│   ├── styles.css                       ← Glassmorphism · micro-animations · mobile-first
│   ├── robots.txt                       ← Search engine crawl policy
│   ├── favicon.ico                      ← Quantum diamond icon (ICO format)
│   └── favicon.png                      ← Quantum diamond icon (PNG format)
│
├── tests/                               ← Pytest suite validated by CI
│   ├── test_core.py                     ← Auth · trading · portfolio · signal engine · core routes
│   ├── test_research_engine.py          ← Backtest engine · execution cost model · walk-forward
│   ├── test_phase2.py                   ← Alpha research · IC/Rank IC · decay · quintile returns
│   ├── test_phase3.py                   ← Stat tests · regime detection · pairs trading · optimisation
│   ├── test_phase4.py                   ← C++ kernels · p50/p99 latency · report generator
│   ├── test_order_security.py           ← Canonical order · nonce/idempotency · risk gate · kill-switch
│   ├── test_research_governance.py      ← Experiment metadata · data lineage · reproducibility
│   ├── test_research_jobs.py            ← Job queue · leases · cancel · timeouts · worker lifecycle
│   ├── test_database.py                 ← Migrations · SQLite import · session limits · DB races
│   ├── test_security_hardening.py       ← PQC handshake · audit chain · key rotation · CSRF
│   ├── test_microstructure.py           ← L2 analytics · OBI · microprice · synthetic L2 replay
│   ├── test_paper_exchange.py           ← Order book · matching engine · paper exchange · FIFO
│   ├── test_execution_analytics.py      ← Implementation shortfall · capacity · latency model
│   ├── test_experiment_registry.py      ← Experiment provenance · signed manifests · gates
│   ├── test_portfolio_service.py        ← recompute_positions() · equity curve · oversell edge cases
│   └── test_walk_forward.py             ← Offline walk-forward fold logic (rolling/expanding, degradation)
│
├── deploy/
│   ├── nginx.conf                       ← TLS 1.3 reverse proxy with HSTS
│   └── tls/                             ← Certificate mount point
│
├── .env.example                         ← Development environment template
├── Dockerfile                           ← Multi-stage Python image
├── docker-compose.yml                   ← Dev: app + PostgreSQL 16
├── docker-compose.production.yml        ← Prod: PostgreSQL + Redis + Nginx + Gunicorn
├── requirements.txt                     ← Pinned dependencies
├── SECURITY.md                          ← Threat model · hardening checklist · responsible disclosure
└── README.md                            ← This file
```

---

## Quick Start

### Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.12+** | Official CPython from [python.org](https://python.org) — tested on 3.12 and 3.13 in CI |
| **Git** | Any recent version |
| **PostgreSQL 16+** | The only supported database. `docker compose up -d postgres` starts one with the default credentials; any reachable PostgreSQL works via `DATABASE_URL` |
| **C++ compiler** *(optional)* | MinGW-W64 GCC 16+ (Windows) · GCC 11+ (Linux) · Clang 14+ (macOS) — only needed for C++ kernel speedup |

### 1 — Clone & Install

```bash
git clone https://github.com/BugHunterX2101/quantumsentinel-web.git
cd quantumsentinel-web

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2 — Configure (optional)

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

- Orders settle in the internal paper broker against the latest Yahoo Finance price; each account starts with `PAPER_INITIAL_CASH` (server-side, default $100,000)

### 3 — Run

```bash
docker compose up -d postgres        # or point DATABASE_URL at your own PostgreSQL
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- The schema is created and migrated automatically at startup (Alembic, `backend/migrations`).

- App: **http://127.0.0.1:8000**
- Interactive API docs: **http://127.0.0.1:8000/docs**
- Research runs in a background worker process that the API starts and stops with itself (`RESEARCH_WORKER_MODE=embedded`, the default); nothing else needs to be started.

---

## Build the C++ Extension (Optional Performance Upgrade)

The C++ kernels deliver hardware-accelerated performance for large datasets. Without them, all functionality is preserved via numerically identical NumPy fallbacks — `CPP_AVAILABLE` tells you which mode is active.

```bash
# ── Windows (MinGW-W64) ──────────────────────────────────────────────────────
winget install BrechtSanders.WinLibs.POSIX.UCRT   # Install MinGW
pip install pybind11 setuptools

cd cpp
python setup.py build_ext --inplace --compiler=mingw32

# ── Linux / macOS ────────────────────────────────────────────────────────────
cd cpp && pip install -e .

# ── Verify ───────────────────────────────────────────────────────────────────
python -c "from backend.services.cpp_ext import CPP_AVAILABLE; print('C++ kernels:', CPP_AVAILABLE)"
```

Check extension status at runtime: `GET /api/research/cpp-status`

**C++ Kernels:**
- **`rolling_corr(X, window)`** — Rolling Pearson correlation tensor (T × N × N) — used by correlation engine and SBA signal
- **`hmm_forward(obs, pi, A, mu, sigma)`** — Scaled HMM forward algorithm — used by regime detection
- **`backtest_loop(prices, signals, commission, spread_bps)`** — Full backtest event loop — used by backtest engine

---

## API Reference

### Research Engine Endpoints

Research runs as background jobs, never inside the request. The dashboard backtest (`POST /api/backtests`), every `POST` below and the experiment `run`, `replay` and `validate` endpoints validate their input, queue a job and return **`202 Accepted`** at once with the job and a `Location: /api/research/jobs/{job_id}` header. Poll that URL until `status` is `succeeded` (the job then carries `result`), `failed` (`error` holds `status_code` and `detail`) or `cancelled`. Invalid input is still rejected immediately (`400`/`422`) and nothing is queued. A user may have at most `RESEARCH_MAX_ACTIVE_JOBS_PER_USER` jobs queued or running (default 3); one more is refused with `429`. Jobs and their results are visible only to the user who queued them.

Any request that queues a job may carry two optional headers:

- **`Idempotency-Key`** (8 to 128 characters of `A-Z a-z 0-9 _ -`): the job is queued once. The same request again (same endpoint and the same JSON body) under the same key returns that job, whatever its status, and spends nothing. A different request under a used key is refused with `409`, and an invalid key with `400`. A key is freed when its job is deleted after `RESEARCH_JOB_RETENTION_DAYS`. One exception: when the answer is a job an identical request had already queued (a dataset snapshot, or an experiment's run or validation, still queued or running), that job keeps its own key, if any. Once it finishes, a retry under the new key queues a new job.
- **`X-Research-Pipeline`** (a pipeline id): the job is queued in that **research pipeline** and spends one job of its budget. A pipeline is a budget fixed in advance (`max_jobs`, 1 to 10,000). A job spends its place whatever becomes of it: a failed, cancelled or deleted job still counts. A closed or spent pipeline refuses more jobs with `409`. On top of each pipeline's budget, one user may queue at most `RESEARCH_PIPELINE_DAILY_JOBS` pipeline jobs per UTC day, and one more is refused with `429`. Someone else's pipeline answers `404`. Bounding a search before it runs keeps the number of trials, and so the Deflated Sharpe discount, honest.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/research/backtest` | Event-driven backtest with commission · spread · slippage · execution delay |
| `POST` | `/api/research/walk-forward` | Rolling/expanding OOS validation with per-fold Sharpe and overfitting detection |
| `POST` | `/api/research/alpha` | IC · Rank IC · ICIR · hit rate · decay analysis · quintile/decile returns |
| `POST` | `/api/research/factor-model` | Fama-MacBeth cross-sectional regression with Newey-West t-statistics |
| `POST` | `/api/research/correlation` | Shrinkage (Ledoit-Wolf) and PCA-denoised correlation matrix estimation |
| `POST` | `/api/research/optimize` | Mean-variance · turnover-aware MVO · Risk-Parity · Min-Vol · efficient frontier |
| `POST` | `/api/research/regime` | 2-state Gaussian HMM · Viterbi decoding · volatility and trend regime |
| `POST` | `/api/research/stat-test` | Newey-West and OLS t-tests · bootstrap Sharpe CI (`n_bootstrap`) · sign-flip permutation p-value (`n_permutations`) · Ljung-Box · Deflated Sharpe Ratio, on `returns` (5 to 10,000 finite values) or a stored backtest's returns |
| `POST` | `/api/research/pairs-trading` | Engle-Granger cointegration · Kalman filter hedge ratio · z-score signal · OU half-life |
| `POST` | `/api/research/event-backtest` | Event-driven backtest with execution costs, leverage, and short-borrow accounting |
| **`POST`** | **`/api/research/report`** | **Full 7-section research report across all pipeline stages** |
| `POST` | `/api/research/datasets` | Snapshot daily bars (`symbols`, `start`, `end` exclusive) as frozen, content-addressed datasets, one per family |
| `GET`  | `/api/research/datasets` | The caller's datasets: identity, licence, coverage, blob hashes (`?limit=`, up to 200) |
| `GET`  | `/api/research/datasets/{dataset_id}` | One of the caller's datasets |
| `POST` | `/api/research/latency-benchmark` | Per-stage p50/p99 latency profile + C++ vs Python speedup benchmark |
| `GET`  | `/api/research/cpp-status` | C++ extension load status · kernel names · active mode |
| `GET`  | `/api/research/holdout-evaluations` | The caller's holdout attempts, newest first, and whether each graded one passed; no figure of the holdout (`?limit=`, up to 100) |
| `POST` | `/api/research/strategy-approvals` | Browser session only (cookie and CSRF; never a bearer token or API key): approve the version a passing holdout grade names, `{"holdout_evaluation": <its job id>}` (`201`; `200` for the approval in force on the same grade; `409` if the evidence does not allow it or another approval is in force) |
| `POST` | `/api/research/strategy-approvals/{approval_id}/withdraw` | Browser session only: withdraw an approval, as a new row (`201`; `200` for the same withdrawal again) |
| `GET`  | `/api/research/strategy-approvals` | The caller's approvals and withdrawals, newest first; an approval is `in_force` until withdrawn (`?limit=`, up to 200) |
| `GET`  | `/api/research/strategy-approvals/{approval_id}` | One of the caller's approvals or withdrawals |
| `POST` | `/api/research/strategy-deployments` | Browser session only: start a version in shadow under its approval in force, with the period and initial capital it was validated with, `{"approval_id": <its id>, "period": "1y", "initial_capital": 100000}` (`"mode": "shadow"` is the only mode; `201`; `200` for the same start again; `422` if the period and capital are not the validation's; `409` if the approval is not in force or another deployment of the version runs) |
| `POST` | `/api/research/strategy-deployments/{deployment_id}/stop` | Browser session only: stop a deployment, as a new row (`201`; `200` for the same stop again) |
| `GET`  | `/api/research/strategy-deployments` | The caller's deployment starts and stops, newest first; a start is `running` until stopped (`?limit=`, up to 200) |
| `GET`  | `/api/research/strategy-deployments/{deployment_id}` | One of the caller's deployment starts or stops |
| `GET`  | `/api/research/jobs` | The caller's recent research jobs, newest first, without results (`?limit=`, up to 100) |
| `GET`  | `/api/research/jobs/{job_id}` | One job's status and queue position; its result or error once finished |
| `POST` | `/api/research/jobs/{job_id}/cancel` | Cancel a queued job, or stop a running one (its process is killed) |
| `POST` | `/api/research/pipelines` | Open a research pipeline: `name`, `max_jobs` (`201`) |
| `GET`  | `/api/research/pipelines` | The caller's pipelines, newest first, with jobs queued and remaining |
| `GET`  | `/api/research/pipelines/{pipeline_id}` | One pipeline and the jobs it queued that are still kept |
| `POST` | `/api/research/pipelines/{pipeline_id}/close` | Close a pipeline: it queues no more jobs (jobs already queued still run) |
| `POST` | `/api/research/pipelines/{pipeline_id}/sweeps` | Sweep a strategy version over a grid of its signal parameters in the pipeline (`201`, `Location: /api/research/sweeps/{sweep_id}`); see **Research sweeps** below |
| `GET`  | `/api/research/sweeps/{sweep_id}` | One of the caller's sweeps: its MinBTL bound and each candidate with its job and what its run measured |
| `POST` | `/api/research/sweeps/{sweep_id}/advance` | Queue the sweep's next candidates, as many as the active-job limit allows (none once its pipeline is closed) |
| `GET`  | `/api/research/proposals` | Strategy signals models proposed for extracted hypotheses, newest first, each with its hypothesis and paper (`?status=`, default `proposed`; `?all=true`; `?before=<created_at>` for the next page; `?limit=`, up to 200) |
| `GET`  | `/api/research/proposals/{proposal_id}` | One proposal, with its hypothesis and paper |
| `POST` | `/api/research/proposals/{proposal_id}/accept` | Browser session only (cookie and CSRF; never a bearer token or API key): accept a proposal with the caller's universe, sizing, cost model, leverage and risk limits (`201`, `200` for the same choice again; a spec the DSL refuses is `422` and counts as a trial); see **Accepting a proposal** below |
| `GET`  | `/api/research/queue` | Operator only: queued and running counts, oldest queued job's age, live research workers (`workers_online`), live research evaluators (`evaluators_online`) and live strategy runtimes (`runtimes_online`) |

**Research sweeps.** A sweep is a pipeline's deterministic search: one of the caller's strategy versions (`strategy`, an id or tag) expanded over a `grid` of its template's signal parameters (1 to 4 parameters, 1 to 50 distinct whole numbers each, at most 500 points), every candidate backtested on the same frozen `dataset_ids` over the same `period` and `initial_capital`, as jobs of the pipeline. A grid may vary only the signal parameters (for example `fast` and `slow` of `ma_crossover`): anything else would change the strategy's family or make versions that run identically. Each point that is a valid spec is registered as a strategy version. A point refused as a spec is kept with the reason and still **counts as a trial** of the family, in the sweep's admission and in every Deflated Sharpe count of the family (the stat-test's server count and validation). A sweep is admitted only if the family's trials, with its own and the unrun candidates of earlier sweeps, stay within the **minimum backtest length** bound for the data its candidates read (the period, cut to what every dataset covers before the family's holdout) at a planning Sharpe ratio of 1.0: at most 7 trials on 2 years of data, 45 on 5 years and 724 on 10 years. A sweep over the bound is refused with `409` and writes nothing. The pipeline pays for every valid candidate when the sweep is created, all or nothing (`409` when its budget cannot, `429` past the daily cap). As many candidates are queued as `RESEARCH_MAX_ACTIVE_JOBS_PER_USER` leaves room for. **Nothing queues the rest in the background**: call `POST .../advance` until `n_unqueued` is 0. A closed pipeline queues no more candidates, and their budget stays spent. The path names the pipeline, so an `X-Research-Pipeline` header, if sent, must name the same one (`422` otherwise). With an `Idempotency-Key`, a retry gets the sweep the first request created and spends nothing.

**Accepting a proposal.** A model proposes only a signal (a template, its parameters and whether the strategy may go short; see **Strategy-signal proposals** under the AI tier). It becomes a strategy version only when a person accepts it: they choose the universe (a dataset family and symbols), sizing, cost model, leverage limit and risk limits, and the whole spec is parsed by the strategy language like any other and registered as the caller's version. The body may not carry the signal, `allow_short`, `dsl` or `execution` (`422`), and only a `proposed` proposal can be accepted (`409` otherwise). Accepting needs a browser session: the `qs_access` cookie with this session's `X-CSRF-Token`; a bearer token or an API key is refused (`401`) even when valid, so a script holding a credential cannot accept a proposal. That a person clicked is enforced by transport only: a script driving the user's own browser session passes. Every click is recorded once (`proposal_acceptances`, append-only) and as a signed audit event (`PROPOSAL_ACCEPTED` or `PROPOSAL_REFUSED`): `accepted` with the version, or `refused` with why the strategy language refused the spec. A refused click **counts as a trial** of its family (the proposal's template and the chosen symbols), like a sweep's refused point, so trying choices against one signal until one parses still deflates the family's statistics; the same choice on the same proposal is the same click and counts once. A universe with no family (an unknown dataset family or a malformed symbol) is an invalid request (`422`) and counts nothing. A proposal's rationale and its hypothesis's statement and quote are model output: show them as text, never as markup.

### Market Microstructure & Paper Exchange Endpoints

> **Synthetic L2.** Order-book data in these endpoints is generated from OHLCV bars (`data_source: "synthetic"`), not historical venue depth. The generator guarantees a valid book history (tick-grid prices, never crossed, cancels and trades only against resting liquidity) whose mid follows the bars. External L2 can be loaded with `L2EventStream.from_csv` / `from_records`, which validate market-data invariants. The simulator applies ADD/CANCEL/MODIFY/TRADE events to one incrementally maintained book, keeps paper orders in true FIFO queue position behind market liquidity, delays orders by the configured latency, and derives implementation shortfall, adverse selection and fill/queue metrics from its own fills. Live paper trading (`/api/trading/orders`) is separate: it settles in the server-side paper account at real market prices.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/microstructure/snapshot/{ticker}` | Synthetic order-book snapshot with OBI, microprice, spread analytics |
| `POST` | `/api/microstructure/analytics` | Compute microstructure features from provided bid/ask data |
| `POST` | `/api/microstructure/replay` | Replay synthetic L2 through the OBI-momentum strategy; with `execute` it trades through the paper exchange (latency preset, queue-aware fills, execution analytics) |
| `POST` | `/api/exchange/order` | Simulate one order against a synthetic L2 book (deterministic per seed; starting cash fixed server-side; never touches the paper account) |
| `GET` | `/api/exchange/book/{ticker}` | Synthetic order book seeded at the latest price |
| `POST` | `/api/execution/analysis` | Implementation shortfall decomposition (delay + spread + impact + fees) |
| `POST` | `/api/execution/capacity` | Strategy capacity analysis across capital sizes |
| `POST` | `/api/experiments/create` | Create experiment; records dataset, parameter and strategy-code hashes, code commit and dependency-lock hash |
| `GET` | `/api/experiments/{id}` | Get experiment |
| `POST` | `/api/experiments/{id}/run` | Research job: execute a platform strategy (`obi_momentum`) on the stored inputs; results are recorded once and the manifest is ML-DSA-signed. Submitting again while it is queued or running returns the same job |
| `GET` | `/api/experiments/{id}/manifest` | The signed manifest exactly as signed, verified with the key that signed it (valid after key rotation) |
| `POST` | `/api/experiments/{id}/replay` | Research job: verify inputs by hash; for executable strategies, re-execute from stored inputs and compare the result hash |
| `POST` | `/api/experiments/{id}/validate` | Research job: integrity gates (signature, manifest consistency, inputs unchanged, result reproduced) plus deployment gates. Submitting again while it is queued or running returns the same job |
| `POST` | `/api/experiments/{id}/approve` | Operator-only, four-eyes approval of a validated experiment (audit-logged) |
| `GET` | `/api/latency/presets` | List all latency presets (zero → retail, 0ms → 50ms) |

### Research Report — 7-Section JSON Structure

```json
{
  "executive_summary": {
    "sharpe_ratio": 1.42,
    "max_drawdown": -0.087,
    "alpha": 0.063,
    "information_ratio": 0.91,
    "annualized_return": 0.187,
    "annualized_vol": 0.131,
    "avg_daily_turnover": 0.18
  },
  "walk_forward_table": [
    { "fold": 1, "train_start": "2022-01-03", "test_end": "2022-06-30", "oos_sharpe": 1.21, "degraded": false },
    { "fold": 2, "train_start": "2022-01-03", "test_end": "2022-12-30", "oos_sharpe": 0.98, "degraded": false }
  ],
  "factor_premia_table": [
    { "factor": "momentum", "premium": 0.041, "t_stat": 3.5, "significant_5pct": true },
    { "factor": "volatility", "premium": -0.028, "t_stat": -2.1, "significant_5pct": true }
  ],
  "regime_statistics": {
    "current_state": "bull", "bull_prob_pct": 72.4,
    "n_regime_switches": 14, "avg_bull_duration_days": 32
  },
  "statistical_validation": {
    "newey_west_t": 3.12, "survives_deflation": true,
    "bootstrap_ci_95": [0.85, 1.98], "permutation_p_value": 0.02
  },
  "risk_decomposition": {
    "cvar_1pct": -0.031, "cvar_5pct": -0.019,
    "sortino_ratio": 1.87, "calmar_ratio": 2.1, "omega_ratio": 1.43,
    "skewness": -0.14, "excess_kurtosis": 0.88
  },
  "efficient_frontier": [
    { "vol": 0.10, "return": 0.07 }, { "vol": 0.12, "return": 0.09 }
  ]
}
```

### Core Platform Endpoints

| Area | Method | Endpoint | Auth | Notes |
|---|---|---|---|---|
| **Auth** | `POST` | `/api/auth/register` | — | Argon2id password hashing |
| | `POST` | `/api/auth/login` | — | Returns RS256 JWT |
| | `POST` | `/api/auth/pqc-handshake` | JWT | Hybrid X25519 + ML-KEM-768 |
| **Signals** | `GET` | `/api/signals/latest` | JWT | 20 preloaded assets, 20s cache |
| | `GET` | `/api/signals/asset/{ticker}` | JWT | Any world ticker, 15s cache |
| | `WS` | `/api/signals/stream` | JWT | Live push with exponential backoff |
| **Live Market** | `GET` | `/api/price/{ticker}` | JWT | Always-fresh 5s micro-cache |
| | `GET` | `/api/asset/info/{ticker}` | JWT | Instrument type, exchange, market open/closed |
| **Trading** | `POST` | `/api/trading/orders` | JWT | canonical order · production client signature · nonce/idempotency/risk gate |
| | `GET` | `/api/trading/orders` | JWT | Full order history |
| | `DELETE` | `/api/trading/orders/{id}` | JWT | Cancel pending order |
| **Watchlist** | `GET/PUT` | `/api/watchlist` | JWT | Get / replace full list |
| | `POST/DELETE` | `/api/watchlist/{ticker}` | JWT | Add / remove ticker |
| **Portfolio** | `GET` | `/api/portfolio/positions` | JWT | Mark-to-market positions |
| | `GET` | `/api/portfolio/risk-metrics` | JWT | Sharpe, VaR 95/99 |
| | `GET` | `/api/portfolio/export` | JWT | CSV download |
| **Security** | `GET` | `/api/security/health` | JWT | Key age, rotation status |
| | `GET` | `/api/security/audit-log` | JWT | ML-DSA-65 verified entries |
| | `GET` | `/api/security/audit-chain` | JWT (operator) | Verify the audit hash chain: links added since the last check, or every link with `?full=true` |
| | `POST` | `/api/security/rotate-keys` | JWT | New KEM + DSA keypair |
| | `GET` | `/api/security/compliance-report` | JWT | FIPS 203/204 compliance report |
| **SDK** | `GET` | `/api/sdk/portfolio` | `X-QS-API-KEY` (read) | Machine-to-machine |
| | `POST` | `/api/sdk/orders` | `X-QS-API-KEY` (trade) | Programmatic orders |
| **Integrations** | `GET/POST` | `/api/integrations/api-keys` | JWT | Scoped credentials |
| | `GET/POST` | `/api/integrations/webhooks` | JWT | HMAC-SHA256 signed |
| **Observability** | `GET` | `/metrics` | JWT | Prometheus counters/histograms |
| | `GET` | `/health/live` | — | Liveness probe |
| | `GET` | `/health/ready` | — | Readiness (DB + Redis check) |

---

## Security Architecture

### Cryptographic Specifications

| Algorithm | Role | Key Sizes | Compliance |
|---|---|---|---|
| **ML-KEM-768** | Post-quantum key encapsulation | pk: 1184B · sk: 2400B · ct: 1088B · ss: 32B | FIPS 203 |
| **ML-DSA-65** | Post-quantum digital signatures | pk: 1952B · sk: 4032B · sig: 3309B | FIPS 204 |
| **X25519** | Classical hybrid KEM leg | pk: 32B · ss: 32B | RFC 7748 |
| **HKDF-SHA256** | Session key derivation | 32B output | RFC 5869 |
| **RS256 (RSA-2048)** | JWT signing | 2048-bit | RFC 7518 |
| **Argon2id** | Password hashing | memory-hard KDF | Argon2 |
| **Fernet** | Local private-key / webhook-secret encryption | authenticated symmetric encryption | Fernet specification |

### Production Hardening Checklist

- [ ] Generate and persist `JWT_PRIVATE_KEY` / `JWT_PUBLIC_KEY` (RS256)
- [ ] Set `SERVER_DSA_PRIVATE_KEY` / `SERVER_DSA_PUBLIC_KEY` (audit log integrity across restarts; generate with `python -m backend.manage generate-server-key`)
- [ ] Configure `WEBHOOK_ENCRYPTION_KEY` and `PRIVATE_KEY_ENCRYPTION_KEY` (Fernet)
- [ ] Replace `reference` PQC backend with a reviewed liboqs/HSM adapter
- [ ] Enable PostgreSQL with encrypted connections
- [ ] Connect the application as `qs_app`, never as the PostgreSQL superuser: run `python -m backend.manage provision-roles` once (see [Database roles](#database-roles))
- [ ] Size connection pools: (API processes + research workers + research evaluators + strategy runtimes) × (`DB_POOL_SIZE` + `DB_MAX_OVERFLOW`) must stay below PostgreSQL's `max_connections`
- [ ] Configure Redis with AUTH password and AOF persistence
- [ ] Set strict `CORS_ORIGINS` and `ALLOWED_HOSTS` — no wildcards in production
- [ ] Place TLS 1.3 certificates at `deploy/tls/fullchain.pem` and `deploy/tls/privkey.pem`
- [ ] Rotate ML-KEM-768 and ML-DSA-65 keys within the 90-day policy enforced by `security_service`

Read [SECURITY.md](SECURITY.md) for the full threat model and responsible disclosure policy.

---

## Configuration Reference

Configuration defaults and production checks live in [`backend/config.py`](backend/config.py).

| Variable | Required | Description |
|---|---|---|
| `ENVIRONMENT` | No | `development` (default) or `production` |
| `QS_PROCESS_ROLE` | No | Which process this is: `api` (default), `research-worker`, `research-evaluator`, `strategy-runtime` or `research-job`. In production the API requires every secret below; a research worker, the research evaluator or the strategy runtime only `DATABASE_URL`, the `SERVER_DSA_*` key and the PQC provider; a job process nothing. The role also decides which job kinds a worker claims. Each kind belongs to one tier: the research tier (the API's embedded worker and `research-worker`), the evaluator (`research-evaluator`, which grades strategies on the holdout) or the strategy runtime (`strategy-runtime`, which runs the shadow sessions of started deployments). A worker claims only its tier's kinds, and any other role claims nothing. Only the research tier reaps and purges jobs; the other two touch only the jobs they claim. No worker claims a kind its code does not know; that job stays queued. A worker starts its job processes as `research-job` with only the platform's variables (paths, locale, proxies, CA bundles, thread counts) and `ENVIRONMENT`. The API refuses to run under another role, and a worker refuses `research-job`. The AI tier's roles, `ai-worker` and `ai-job`, are not among them: `backend/config.py` refuses to load under them (see [AI tier](#ai-tier)) |
| `DATABASE_URL` | Prod | PostgreSQL URL (`postgresql+psycopg://user:password@host:5432/db`; `postgresql://` and `postgres://` are accepted). Any other database is refused at startup. Default: the `docker-compose.yml` dev database |
| `DB_POOL_SIZE` | No | Connections each process keeps open (default 20) |
| `DB_MAX_OVERFLOW` | No | Extra connections a process may open for bursts; they are closed when returned, so steady load should fit in `DB_POOL_SIZE` (default 0) |
| `DB_POOL_TIMEOUT_SECONDS` | No | Wait for a free connection before answering 503 (default 10) |
| `DB_STATEMENT_TIMEOUT_MS` | No | Server-side limit on any one statement (default 30000) |
| `DB_LOCK_TIMEOUT_MS` | No | Server-side limit on waiting for a lock (default 10000) |
| `DB_IDLE_IN_TRANSACTION_TIMEOUT_MS` | No | A session idle inside an open transaction is ended after this long (default 60000) |
| `DB_MIGRATE_ON_STARTUP` | No | `true` (default): API processes apply pending migrations at startup, serialised by a database lock; `false`: run `python -m backend.manage migrate` as a release step |
| `DB_APP_PASSWORD`, `DB_RESEARCH_WORKER_PASSWORD`, `DB_EVALUATOR_PASSWORD`, `DB_AI_WORKER_PASSWORD`, `DB_MIGRATOR_PASSWORD`, `DB_BACKUP_PASSWORD` | `provision-roles`; Docker production | Passwords for `qs_app`, `qs_research_worker`, `qs_evaluator`, `qs_ai_worker`, `qs_migrator` and `qs_backup`, read by `python -m backend.manage provision-roles` (each also as `*_FILE`). Needed to create a role; given for an existing role, its password is changed. `docker-compose.production.yml` also builds each service's `DATABASE_URL` from them, so they must be URL-safe |
| `CSRF_SECRET` | Prod | Signs CSRF tokens and keys the experiment-manifest HMACs; every API process must share it. Outside production each process makes up its own |
| `REFRESH_TOKEN_SECRET` | Prod | Required by the production startup check |
| `JWT_PRIVATE_KEY` | Prod | RS256 private key (PEM, `\n`-escaped) |
| `JWT_PUBLIC_KEY` | Prod | RS256 public key (PEM, `\n`-escaped) |
| `WEBHOOK_ENCRYPTION_KEY` | Prod | Fernet key for encrypting webhook signing secrets at rest |
| `PRIVATE_KEY_ENCRYPTION_KEY` | Prod | Fernet key for encrypting user ML-DSA private keys in DB |
| `SERVER_DSA_PRIVATE_KEY` | Prod | Persistent ML-DSA-65 server signing key (base64) |
| `SERVER_DSA_PUBLIC_KEY` | Prod | Corresponding public key for audit log verification |
| `SERVER_DSA_CREATED_AT` | Prod | ISO timestamp of server key creation |
| `PQC_PROVIDER` | Prod | Must be set to non-`reference` value in production |
| `PQC_PROVIDER_URL` | Prod | URL to the external liboqs/HSM PQC adapter |
| `CORS_ORIGINS` | Prod | Comma-separated allowed origins (no wildcards) |
| `ALLOWED_HOSTS` | Prod | Comma-separated allowed hostnames |
| `REDIS_URL` | Prod | For distributed rate limiting and session storage |
| `PAPER_INITIAL_CASH` | No | Starting cash of every paper account (default 100000) |
| `PAPER_MAX_POSITION_FRACTION` | No | Per-asset concentration cap as a fraction of equity (default 0.05) |
| `ORDER_SWEEP_INTERVAL_SECONDS` | No | How often resting orders are checked for fills (default 5) |
| `SHADOW_SCHEDULER_ENABLED` | No | `true` (default): every API process ticks the shadow-session scheduler, which queues the sessions of started deployments as they fall due, for a `strategy-runtime` worker to run; `false`: nothing queues them (set it where no such worker runs) |
| `SHADOW_SCHEDULE_INTERVAL_SECONDS` | No | How often the shadow-session scheduler ticks (default 300) |
| `SHADOW_RETRY_PAUSE_SECONDS` | No | How long a shadow session refused for now, or cancelled, waits before it is queued again (default 1800); one refused with `422` never is |
| `RESEARCH_WORKER_MODE` | No | `embedded` (default): every API process runs one research worker subprocess and stops it with itself; `external`: the API runs none, start workers with `python -m backend.worker`; `off`: nothing runs queued jobs |
| `RESEARCH_JOB_TIMEOUT_SECONDS` | No | Hard run-time limit of one job; its process is killed when it passes (default 900) |
| `RESEARCH_JOB_LEASE_SECONDS` | No | A running job goes back to the queue when its worker stops renewing it for this long (default 60) |
| `RESEARCH_JOB_MAX_ATTEMPTS` | No | Runs a job gets when its workers are lost mid-run, before it is marked failed (default 2) |
| `RESEARCH_MAX_ACTIVE_JOBS_PER_USER` | No | Queued plus running research jobs one user may have (default 3) |
| `RESEARCH_PIPELINE_DAILY_JOBS` | No | Pipeline jobs one user may queue per UTC day, across all their research pipelines (default 100; `0` refuses every pipeline job) |
| `RESEARCH_JOB_RETENTION_DAYS` | No | Finished jobs and their results are deleted after this many days (default 7) |
| `RESEARCH_WORKER_POLL_SECONDS` | No | How often an idle worker checks the queue (default 1) |
| `DATASET_ROOT` | No | Where dataset blobs are stored. The Docker image sets `/data/datasets`; production compose mounts the `datasets` volume there on the research worker and the strategy runtime (read-only on the research evaluator and the `backup` service). Default outside Docker: `data/datasets` in the repository |

---

## Database (PostgreSQL)

PostgreSQL 16 or newer is the only supported database; any other `DATABASE_URL` is refused at startup.

- **Migrations.** The schema is versioned with Alembic in [`backend/migrations`](backend/migrations). Each API process applies pending revisions at startup, serialised across processes by a database lock and atomic thanks to PostgreSQL's transactional DDL. To migrate as a separate release step instead, set `DB_MIGRATE_ON_STARTUP=false` and run `python -m backend.manage migrate`. Research workers wait until the schema is at their code's revision.
- **Moving from SQLite** (releases before 1.3): `python -m backend.manage import-sqlite path/to/quantumsentinel.db` copies every row into the configured, empty PostgreSQL database in one transaction, then verifies the row counts and the audit hash chain before committing. It refuses a database that already has rows.
- **Duplicate positions** (deployments upgraded from earlier releases): two fills for one user at the same moment could leave the `positions` table with more than one row per asset, overstating holdings and equity. Fills now rebuild positions inside their own transaction, and each user's next fill corrects their rows; `python -m backend.manage repair-positions` corrects every affected user at once and is safe to run while the API serves orders.
- **Audit chain verification.** `GET /api/security/audit-chain` checks only the links added since that API process last verified the chain, which took under a second at 1M links on the laptop below; nearly all of that is counting events that have no link. A process's first check, and any check after the chain failed one, verifies every link. A full check verifies an ML-DSA signature per link (about 11 s per 50,000 links on the same laptop), and it is the only check that sees rows edited behind the newest verified link, so run `python -m backend.manage verify-audit-chain` on a schedule; it exits 1 if any link fails. `?full=true` runs a full check from the API.
- **Dataset holdouts.** `python -m backend.manage set-holdout EQUITY_EOD 2025-01-01 --by <who> --reason <why>` keeps a dataset family's data from that date on away from research jobs (families: `EQUITY_EOD`, `FUND_NAV_EOD`, `INDEX_EOD`, `CRYPTO_SPOT_EOD`, `FX_SPOT_EOD`, `FUTURES_CONTINUOUS_EOD`). The date can only move later; moving it later releases the old holdout to research. Each change is an audit event (`DATASET_HOLDOUT_SET`). `python -m backend.manage holdouts` prints the current starts. A job that is running when a start is set fails with 409 and can be run again.
- **Holdout evaluation.** Set the family's holdout before the strategy's first backtest. Once the strategy's validation passes, queue its one holdout grade with `python -m backend.manage final-evaluate <validation job id> --period <its evaluation's period> --capital <its initial capital> --by <who> --reason <why>`. The command refuses:
  - a verdict that did not pass;
  - a verdict reached under another holdout start;
  - the wrong period or capital;
  - an attempt already spent.

  The research evaluator must be running. Queueing is an audit event (`HOLDOUT_EVALUATION_QUEUED`), and so is the grade (`HOLDOUT_EVALUATION`, pass or fail only).
- **Connection budget.** Every API process, research worker, research evaluator and strategy runtime has its own pool: keep (processes) × (`DB_POOL_SIZE` + `DB_MAX_OVERFLOW`), plus the AI worker's 8, below the server's `max_connections` (100 by default, of which PostgreSQL keeps 3 for superusers), leaving room for maintenance sessions. Production compose uses the default of 20 for two API processes, the research worker and the research evaluator, and 5 for the strategy runtime, whose worker loop runs on one connection at a time: 93 connections in all.
- **Large tables.** The indexes added by migration `0002` are created `IF NOT EXISTS`; on a large `trades` or `audit_logs` table, build them first with `CREATE INDEX CONCURRENTLY` under the same names to avoid blocking writes during the upgrade.
- **Connection poolers.** Each session is configured when it connects (UTC, statement/lock/idle timeouts) and the order sweeper uses a session-level advisory lock, so a PgBouncer in front of the database must use session pooling, not transaction pooling.

### Database roles

Connected as the superuser that the `postgres` image creates from `POSTGRES_USER`, the application bypasses every grant, row-level security policy and trigger, and any SQL it runs can drop the schema, read server files or run programs on the database host (`COPY ... TO PROGRAM`). [`backend/db_roles.py`](backend/db_roles.py) defines eight roles instead:

| Role | Login | Privileges |
|---|---|---|
| `qs_owner` | No | Owns the schema and every object in it |
| `qs_migrator` | Yes | None of its own. Migrations run after `SET LOCAL ROLE qs_owner`, so everything they create is owned by `qs_owner` |
| `qs_app` | Yes | The API (and the research worker it embeds, outside Docker production): exactly the table privileges in `APP_TABLE_PRIVILEGES` (`SELECT` only on `alembic_version`). No DDL or `TRUNCATE`; it cannot change roles, ownership or triggers |
| `qs_research_worker` | Yes | A research worker run as its own service: exactly `WORKER_TABLE_PRIVILEGES`. That covers the job queue, research results, the server signing key, backtest history (insert only) and the audit trail (read and append only). It has nothing on users, accounts, orders, positions, API keys, user keys, refresh tokens or webhooks |
| `qs_evaluator` | Yes | The research evaluator, which grades strategies on their sealed holdout: exactly `EVALUATOR_TABLE_PRIVILEGES`. It reads and updates jobs (to claim and finish its own) but cannot queue or delete one, registers its heartbeat and the server signing key, and reads and appends to the audit trail. It reads what it grades: the verdict and its manifest, the evaluation, the strategy version and the holdout start. It is the only role that writes `holdout_attempts` and `holdout_evaluations`. It reaches no user, account, order or key table, and writes no strategy, dataset, trial or verdict |
| `qs_runtime` | Yes | The strategy runtime, which runs the shadow sessions of started deployments: exactly `RUNTIME_TABLE_PRIVILEGES`. It reads and updates jobs (to claim and finish its own) but cannot queue or delete one, registers its heartbeat and the server signing key, and reads and appends to the audit trail. It reads deployments and strategy versions, registers the snapshots it takes (`dataset_versions`, `user_datasets`), and reads and appends shadow sessions and orders, which no role can change. It holds no privilege on any trading table (`trades`, `positions`, `paper_accounts`, `order_security_records`), so the database refuses any order it might place, nor on the holdout tables, and it reaches no user, key, approval or research table |
| `qs_ai_worker` | Yes | The AI tier (see [AI tier](#ai-tier)): exactly `AI_WORKER_TABLE_PRIVILEGES` in the AI schema, and no privilege at all on the application schema, not even `USAGE`. It reads the feature flags, claims, finishes and purges AI jobs but cannot queue one, and keeps its own heartbeat. It records harvested papers in the document registry and moves the harvest cursors and rate slots, but cannot delete any of them. It reaches no job queue, worker registry, audit trail, key, user or trading table of the trusted tier. Its role carries a connection limit of 8 and its statement (30 s), lock (10 s) and idle-in-transaction (60 s) timeouts |
| `qs_backup` | Yes | `pg_read_all_data`, for `pg_dump` |

The AI tier's tables live in a schema of their own, `ai`, beside `public`, also owned by `qs_owner`. Only `qs_app` and `qs_ai_worker` hold `USAGE` on it; `qs_app` holds `APP_AI_TABLE_PRIVILEGES` there: it sets flags, queues AI jobs and reads the document registry and the harvest cursors, and never claims or finishes a job or writes a document or a cursor. No login role may run a routine of either schema.

The privilege maps are allow-lists. A table `APP_TABLE_PRIVILEGES` does not name gets no privilege, and the test suite fails until the table is listed; a table `WORKER_TABLE_PRIVILEGES`, `EVALUATOR_TABLE_PRIVILEGES` or `RUNTIME_TABLE_PRIVILEGES` does not name is out of that role's reach. Tests run every kind of research job through a worker connected as `qs_research_worker`, a holdout grade through an evaluator connected as `qs_evaluator`, and a strategy runtime job through a worker connected as `qs_runtime`, and check that every other table and every privileged statement is refused to each. Grants are reapplied after every migration that changes the schema revision.

To move a deployment over:

1. As the superuser (`DATABASE_URL` naming it), with `DB_APP_PASSWORD`, `DB_RESEARCH_WORKER_PASSWORD`, `DB_EVALUATOR_PASSWORD`, `DB_RUNTIME_PASSWORD`, `DB_AI_WORKER_PASSWORD`, `DB_MIGRATOR_PASSWORD` and `DB_BACKUP_PASSWORD` set, run `python -m backend.manage provision-roles`. It migrates the schema to the latest revision first, then creates the roles and hands them both schemas in one transaction. Only SCRAM verifiers reach the server, so no password appears in its logs. It can run while the application serves requests. Changing a table's owner needs the table's exclusive lock, and taking those one at a time deadlocked with order traffic in a rehearsal (provisioning held `positions` and waited for `users`, while an order held `users` and waited for `positions`). So the command takes every lock it needs in one `LOCK ... NOWAIT`. If any table is in use, it lets go of everything and tries again moments later; queries wait at most a moment. If the tables stay busy for 10 s, it exits 1 without changing anything. It is safe to run again, and a second run takes no table locks.
2. Point `DATABASE_URL` for the API and workers at `qs_app`. With `DB_MIGRATE_ON_STARTUP=true` they start normally while the schema is current, and refuse to start if a migration is pending.
3. Run each release's migrations as `qs_migrator`: `DATABASE_URL=<qs_migrator URL> python -m backend.manage migrate`.
4. Take backups as `qs_backup`: `pg_dump -U qs_backup`. A dump made this way records `qs_owner` as the owner of everything; create the roles before restoring it, or restore with `--no-owner`. A dump holds only dataset metadata, so back up the blobs under `DATASET_ROOT` too, after each dump (see [Backups](#backups)).

Running `provision-roles` again restores the intended role attributes, memberships, ownership and grants and removes anything extra. On a schema that has not been provisioned, migrations run as whoever connects, as before.

`docker-compose.production.yml` is wired this way:

- The API connects as `qs_app` and runs no research itself (`RESEARCH_WORKER_MODE=external`).
- The `research-worker` service runs research jobs as `qs_research_worker`, limited to 1 CPU and 1 GB. Run more with `--scale research-worker=N`.
- The worker holds only the secrets it uses (`QS_PROCESS_ROLE=research-worker`): its database URL and the server signing key. The API's other secrets, and their `*_FILE` forms, are blanked for it. Its job processes start with no secret at all.
- The `research-evaluator` service (`QS_PROCESS_ROLE=research-evaluator`) runs only the jobs that grade a strategy on its sealed holdout, as `qs_evaluator`, limited to 1 CPU and 1 GB. It holds the same secrets as the worker, sits only on the `data` network, so it cannot reach the internet, and mounts the `datasets` volume read-only. Research workers never claim its jobs, and it claims no other job.
- The `strategy-runtime` service (`QS_PROCESS_ROLE=strategy-runtime`) runs the shadow sessions of started deployments as `qs_runtime`, limited to 1 CPU and 1 GB. It holds the same secrets as the worker, joins `data` and `edge` for the live market data a shadow session needs, and mounts the `datasets` volume read-write, to store the snapshots it uses. Research workers and the evaluator never claim its jobs, and it claims no other job.
- The `ai-worker` service runs the AI tier's jobs as `qs_ai_worker` (see [AI tier](#ai-tier)), limited to 1 CPU and 1.5 GB. It loads no env file: its environment is its own database URL, its process role and the proxy, nothing else.
- The `smokescreen` service is the AI tier's only way to the internet: [Stripe's smokescreen](https://github.com/stripe/smokescreen) `v0.1.0`, built from source at a pinned commit ([`deploy/smokescreen`](deploy/smokescreen)).
- A one-off `migrate` service applies migrations as `qs_migrator`; the API, the workers, the evaluator and the strategy runtime start only once it has succeeded.
- The `backup` service, under its own profile, dumps as `qs_backup` every 6 hours and then copies the new dataset blobs (see [Backups](#backups)).
- A `provision` service, under its own profile, runs `provision-roles` as the superuser.
- Only `postgres` and `provision` receive the superuser's password. Every service that loads `.env.production` blanks every database password variable, so that file cannot leak one into the API or the worker.
- `redis` and the research evaluator are only on the `data` network, which has no route out. So the database cannot reach the internet, and nginx (only on `edge`) cannot reach the database. The API, the research worker and the strategy runtime join both networks, because they need the internet for market data.
- The AI worker shares no network with the API, redis, nginx or the research services. It reaches `postgres` on `ai_db` and smokescreen on `ai_egress`, and neither network has a route out; `postgres` joins `data` and `ai_db`. Only smokescreen also joins `ai_out`, a network with a route to the internet.

To move an existing Docker deployment over, add `DB_APP_PASSWORD`, `DB_RESEARCH_WORKER_PASSWORD`, `DB_EVALUATOR_PASSWORD`, `DB_RUNTIME_PASSWORD`, `DB_AI_WORKER_PASSWORD`, `DB_MIGRATOR_PASSWORD` and `DB_BACKUP_PASSWORD` to `.env.production`, then run, in this order:

```bash
docker compose -f docker-compose.production.yml --env-file .env.production --profile provision run --rm provision
docker compose -f docker-compose.production.yml --env-file .env.production up -d
```

The first command runs while the API keeps serving. The second replaces the API container; in CI the API was back about 18 s later. Run them in this order. `up` before `provision` takes the API down: Compose replaces the API container, then `migrate` cannot log in (`password authentication failed for user "qs_migrator"`), so the new API never starts. Running the two commands then restores it; that took 19 s in CI.

A deployment that already runs on these roles, provisioned before `qs_research_worker` existed, takes the same two commands after `DB_RESEARCH_WORKER_PASSWORD` is added. Without that variable Compose refuses to start; with it but before `provision`, the `research-worker` service cannot log in. It retries every 2 s (`database not reachable yet` in its log), so research jobs wait in the queue and start once `provision` has run.

Upgrading also applies migration `0011`, which adds the append-only holdout tables, and `provision` grants them: `qs_app` reads both, `qs_research_worker` reads only the attempts (it counts them as trials), and only `qs_evaluator` writes them.

The same holds for `qs_evaluator`: a deployment provisioned before it existed adds `DB_EVALUATOR_PASSWORD` to `.env.production` and runs the same two commands, `provision` first. Until then Compose refuses to start, or, with the variable set but before `provision`, the `research-evaluator` service retries its login every 2 s; holdout grades wait in the queue meanwhile, and no other job does. Upgrading also applies migration `0010`, which records each worker's role in `research_workers`, so a job's status counts only the workers that can run it.

Upgrading to migration `0012` (the AI tier) takes the same two commands, `provision` first, after `DB_AI_WORKER_PASSWORD` is added to `.env.production`. `qs_owner` may not create schemas, so `provision` (as the superuser) creates the `ai` schema and `qs_ai_worker`; `migrate` then fills the schema as `qs_owner`. Without the variable Compose refuses to start. Run `up` before `provision` and `migrate` stops with `schema ai does not exist and qs_owner may not create it: run python -m backend.manage provision-roles ...`, so the new API never starts; running `provision` and then `up` restores it.

The same holds for `qs_runtime`: a deployment provisioned before it existed adds `DB_RUNTIME_PASSWORD` to `.env.production` and runs the same two commands, `provision` first. Until then Compose refuses to start, or, with the variable set but before `provision`, the `strategy-runtime` service retries its login every 2 s; shadow sessions stay queued until it logs in, and no other job waits on it.

The CI job `deploy-compose` checks this end to end on every push. It deploys the stack with Docker and writes data as the superuser. It then provisions while the API runs and brings the stack up again. It checks eight things:

- only `qs_app`, `qs_research_worker`, `qs_evaluator` and `qs_runtime` sessions reach the database, and none of the API, the worker, the evaluator, the strategy runtime and `migrate` holds the superuser password;
- the earlier data is intact, and research jobs run in the `research-worker` container, none in the evaluator or the strategy runtime, whose heartbeats record their roles;
- the worker, the evaluator and the strategy runtime hold none of the API's secrets, and the worker's live job process has no database URL or key in its environment;
- nginx cannot resolve `postgres`, and neither `postgres` nor the evaluator can reach the internet, while the API, the worker and the strategy runtime can;
- the evaluator reads a dataset blob the worker stored but cannot write the `datasets` volume; the strategy runtime reads it and can write the volume;
- the backup is a full dump made as `qs_backup`, and it holds a dataset blob the worker stored, which verifies against its hash, but not a blob the worker was still writing;
- after the `datasets` volume is deleted, `restore-datasets` brings that blob back, and the worker reads it and can write into every restored directory;
- the API, the worker, the evaluator and the strategy runtime restart as their own roles.

It also deploys a fresh install the same way (`provision`, then `up`), starting the `backup` service before the worker, and checks that the worker can still store a blob.

### AI tier

The AI tier ([`backend/ai`](backend/ai)) is where Research Intelligence work that handles untrusted input will run, such as fetching paper metadata from the internet. This release adds its skeleton: its own database role and schema, feature flags, a job queue, a worker and a self-test job. It holds the trusted tier at arm's length:

- **Its own role and schema.** The AI worker connects as `qs_ai_worker` (`AI_DATABASE_URL`), which has no privilege on the application schema (see [Database roles](#database-roles)). Its tables, `flags`, `jobs`, `workers`, `documents`, `sources` and `harvests`, are in the `ai` schema.
- **No trusted code.** No module of `backend.ai` imports anything else of `backend`; a test follows every import statement to check it, and another loads every module in a fresh interpreter. `backend/config.py`, which loads the API's keys, refuses to load under `QS_PROCESS_ROLE=ai-worker` or `ai-job`, so an accidental import fails at once.
- **No trusted secret.** In production the worker refuses to start if it is given `DATABASE_URL`, any database password but its own, a signing or encryption key, the CSRF or refresh-token secret, or Redis's URL or password, or the `*_FILE` form of any of them.
- **Job processes.** The worker runs each job in a fresh interpreter (`python -E -s`) with `QS_PROCESS_ROLE=ai-job`, none of the worker's file descriptors and an allow-listed environment: paths, locale, proxies, CA bundles and `ENVIRONMENT`, and no database URL or password. On Linux it is also limited in memory (`AI_JOB_MEMORY_BYTES`, default 1 GiB), CPU time, open files and core dumps. It runs only the targets listed in [`backend/ai/kinds.py`](backend/ai/kinds.py), and a job that runs past its kind's timeout is killed and fails.
- **One way out.** In Docker the AI worker has no route to the internet. Its `HTTP_PROXY` and `HTTPS_PROXY` name smokescreen, and its job processes inherit them. Smokescreen forwards a request only to the hosts in [`deploy/smokescreen/acl.yaml`](deploy/smokescreen/acl.yaml): `oaipmh.arxiv.org` (arXiv's OAI-PMH; `export.arxiv.org/oai2` redirects there), `api.openalex.org`, `api.crossref.org` and `api.anthropic.com` (the Claude API, for the research model's anthropic provider). It refuses every other host with `407`. It also refuses any loopback, private (so every Docker network), link-local (cloud metadata) or otherwise non-public address, even for a listed host. It logs each decision as a `CANONICAL-PROXY-DECISION` JSON line (`docker compose logs smokescreen`). To allow another host, add it to `acl.yaml` and rebuild the `smokescreen` image. An `openai` provider's host is not listed: add the host of `AI_OPENAI_BASE_URL` before using one in Docker.
- **Feature flags, off by default.** A stage runs only while the master flag `research_intelligence` and its own flag are both on; a flag that was never set is off. The flags are checked when a job is queued, inside the worker's claim query and every `AI_WORKER_HEARTBEAT_SECONDS` while a job runs. Switching a stage off stops its running jobs and hands them back to the queue, uncounted, and switching it on lets the next poll claim them; nothing restarts.
- **Document registry.** Harvested papers go into `ai.documents` (migration `0013`), one row per paper keyed by source and identifier. A job process parses each OAI-PMH page ([`backend/ai/oai.py`](backend/ai/oai.py)). It accepts UTF-8 only and refuses any response with a DTD before parsing, so no entity can be declared or expanded. The worker then checks every field of the job's result again before writing ([`backend/ai/documents.py`](backend/ai/documents.py)). Identifiers, dates, categories, DOIs and URLs must match their formats. Text loses control and format characters, including bidirectional overrides and zero-width characters, and every field is capped in length. A record that fails a check is dropped and counted; the rest of its page is kept. Harvesting a page again is idempotent: a record replaces the stored one only if its datestamp is later, or the same day with different content (`content_hash`, scheme `qs-doc-sha256-v1`). A paper arXiv reports deleted keeps its row with `deleted_at` set, and no role may delete a row. arXiv's metadata format carries no version number, so a row holds the latest metadata of its paper. Each row also records the paper's licence URL and a reuse class for its full text. `open` (CC BY, CC BY-SA, CC0) may be shown and quoted with attribution. `noncommercial` covers any NC licence. `restricted` covers arXiv's non-exclusive licence and anything unrecognised or missing, and allows only a link. The metadata itself is CC0.
- **arXiv harvest.** An `arxiv_sync` job ([`backend/ai/harvest.py`](backend/ai/harvest.py), stage `arxiv_sync`) fills the registry from one arXiv set over OAI-PMH, metadata only. The worker builds every request itself: the URL is `AI_ARXIV_OAI_URL` (default and, in production, only `https://oaipmh.arxiv.org/oai`), and the job's payload names only the set, the first day and a page limit. Each page is fetched and parsed in a job process of its own ([`backend/ai/oai_fetch.py`](backend/ai/oai_fetch.py)), which follows no redirect, takes its proxy from `HTTP_PROXY`/`HTTPS_PROXY` only and refuses a body over 16 MiB. The job walks the set in windows of 31 days from its cursor (`ai.harvests`, migration `0014`) to today, one page at a time. It records each page and moves the cursor in one transaction that first checks the job is still its own, so a sync stopped at any point resumes where it stopped, and recording a page twice changes nothing. Each window starts on the last day of the one before it, since OAI-PMH datestamps are days, and the cursor never passes the day arXiv says it is. All workers share one rate slot per source (`ai.sources`): at most one request every 3 s, as arXiv asks, and later if arXiv sends `Retry-After`. A failed request (no answer, HTTP 429 or 5xx) is retried after its `Retry-After` (at most 15 min) or 30 s, five times in a row at most. An expired or refused resumption token restarts its window. Anything else fails the job, and the reason stays on the cursor (`last_error`). At most one sync is queued or running at a time. The requests carry the User-Agent `quantumsentinel-ai-harvester/1` and nothing about the operator.
- **Metadata lookups.** A `metadata_sync` job ([`backend/ai/enrich.py`](backend/ai/enrich.py), stage `metadata_sync`) asks OpenAlex or Crossref about the registry's papers and records what each says in `ai.document_metadata` (migration `0015`): its status (`found`, `not_found` or `refused`, with the reason), the DOI asked about, the service's id for the work, its citation count, whether it is retracted, and a few bounded fields (type, venue, publication date, topic and field at OpenAlex; publisher, licence URLs and update types such as `retraction` at Crossref). OpenAlex is asked about arXiv's own DOI for each paper (`10.48550/arXiv.<id>`), which it resolves to the merged work, journal version included; Crossref only about the journal DOI arXiv lists, since arXiv's DOIs are DataCite's. A sync looks up every paper never looked up at that service or changed since, every found paper last checked over 30 days ago and every other over 3 days ago, newest first. The worker builds each URL from `AI_OPENALEX_URL` or `AI_CROSSREF_URL` (fixed in production) and the DOI, which must match Crossref's DOI pattern and is percent-encoded whole, so it stays one path segment; a DOI that does not match is recorded as `refused` without a request. Each lookup runs in a job process of its own ([`backend/ai/metadata_fetch.py`](backend/ai/metadata_fetch.py)) that follows no redirect, refuses a body over 4 MiB and returns only those fields, which the worker checks again before it records them. Each service has its own rate slot, one request a second. HTTP 404 or 410 is recorded as `not_found` and 400 as `refused`; no answer, 5xx, or 429 with a wait of up to 15 min is retried, five times in a row at most. A 429 with a longer wait means the service's daily allowance is spent: the sync ends with `rate_limited` and the service's slot is held back until the allowance resets (at most 24 h). Any other answer fails the job. At most one sync per service is queued or running at a time. OpenAlex lets anyone look up a work by DOI without a key, within a daily allowance of 1,000 requests per address; its free API key (`AI_OPENALEX_API_KEY`) raises that to 10,000. The worker sends the key only to OpenAlex, only in an `Authorization: Bearer` header of the job process that makes the lookup, and keeps it out of every URL, payload the database stores, result, log line and the job process's environment.
- **Hypothesis extraction.** An `extract` job ([`backend/ai/extract.py`](backend/ai/extract.py), stage `extract`) asks a model for the testable trading hypotheses each paper states, and records its answer in `ai.extractions` and `ai.hypotheses` (migration `0016`). The prompt ([`backend/ai/hypotheses.py`](backend/ai/hypotheses.py)) sends only the paper's normalised title and abstract, as JSON, with a structured-output schema; its `PROMPT_VERSION` hashes everything that shapes the answer. The answer is untrusted, as the paper may be written to steer the model: it must be one JSON object of the schema (no duplicate keys, at most five hypotheses, at most 64 KiB), each hypothesis must quote the title or abstract word for word (after normalising, so hidden text cannot be quoted), and a reported number must appear in its quote; a hypothesis that fails is dropped with its reason, an answer that fails is recorded as `invalid`. A paper is asked about once per version of its metadata, prompt version and model, newest first. Each request runs in a job process of its own ([`backend/ai/models.py`](backend/ai/models.py)), which takes the prompt, schema and output limit from the code, never from its payload. Every request is paid for from a daily token budget shared by all AI workers (`ai.token_reservations`): before it, the worker reserves an upper bound of its input and its maximum output, under a lock, and is refused when that would pass the day's limit (the job then ends with `budget_exhausted`); after it, the reservation is settled with the tokens the provider reports, even past what was reserved. A request whose fate is unknown (its job process failed or ran out of time, or its worker died) counts in full. HTTP 5xx, 529, or 429 with a wait of up to 15 min is retried, five times in a row at most, after which the job fails naming the paper; a 429 with a longer wait ends the job with `rate_limited`; any other answer fails it. At most one extraction is queued or running at a time. The providers are `anthropic` (the Claude API) and `openai` (any OpenAI-compatible chat completions API); see the settings below. The tests ask an adversarial stand-in instead ([`tests/model_fake.py`](tests/model_fake.py)): an OpenAI-compatible API on 127.0.0.1, reached through the `openai` provider, that misbehaves when an abstract or hypothesis asks it to (`[[fake:<behaviour>]]`). It is not part of the backend.
- **Strategy-signal proposals.** A `propose` job ([`backend/ai/propose.py`](backend/ai/propose.py), stage `propose`) asks a model, for each extracted hypothesis, which signal of the strategy language expresses it, and records the answer in `ai.proposals` (migration `0020`). The AI tier never writes a strategy: the model proposes only a template (`ma_crossover`, `momentum` or `mean_reversion`), its parameters and whether the strategy may go short, or answers `not_expressible`; a person picks the instruments, sizing, costs and risk limits and decides, in the trusted tier, whether a proposal becomes a strategy version, and `qs_ai_worker` has no privilege on any table there. The prompt ([`backend/ai/proposals.py`](backend/ai/proposals.py)) sends only the hypothesis, as JSON, with a structured-output schema, and the model has no tools. The answer is untrusted and checked again before it is recorded: one JSON object of the schema (no duplicate keys, no NaN, at most 16 KiB), parameters exactly the template's, each a JSON integer within the strategy language's bounds and consistent with the others (a slow average longer than the fast one, a momentum strategy that trades a side it may hold); anything else is recorded as `invalid` with its reason. The bounds restate [`backend/services/strategy_spec.py`](backend/services/strategy_spec.py), which the AI tier may not import, and a test fails if the two disagree; the table's checks repeat them. A hypothesis whose signal family has no template is recorded as `out_of_scope` without a request, so it costs no tokens. A hypothesis is asked about once per prompt version and model, and only from a current extraction (its paper not deleted, its metadata the paper's current version, the current extraction prompt and the same model), newest first. Requests run, are paid for from the daily token budget and are retried exactly as extraction's. At most one proposal job is queued or running at a time. Proposals are append-only: no role may change or delete one.

Operator commands, each audited (`AI_FLAG_SET`, `AI_JOB_QUEUED`):

```bash
python -m backend.manage flags                                   # every flag, its state and who set it
python -m backend.manage set-flag research_intelligence on --by <who> --reason <why>
python -m backend.manage set-flag selftest on --by <who> --reason <why>
python -m backend.manage ai-selftest --by <who> [--hold <seconds>]   # prints the job id
python -m backend.manage set-flag arxiv_sync on --by <who> --reason <why>
python -m backend.manage ai-arxiv-sync q-fin --by <who> --from 2026-01-01 [--max-pages <n>]   # the first sync of a set
python -m backend.manage ai-arxiv-sync q-fin --by <who>         # later syncs go on from the cursor
python -m backend.manage set-flag metadata_sync on --by <who> --reason <why>
python -m backend.manage ai-metadata-sync openalex --by <who> [--max-docs <n>]   # or crossref
python -m backend.manage set-flag qualify on --by <who> --reason <why>
python -m backend.manage ai-qualify openai <MODEL> --by <who> --terms <text> --endpoint <URL>   # or: anthropic <MODEL>
python -m backend.manage ai-qualifications                      # every verdict
python -m backend.manage set-flag extract on --by <who> --reason <why>
python -m backend.manage ai-extract --by <who> [--max-docs <n>]
python -m backend.manage set-flag propose on --by <who> --reason <why>
python -m backend.manage ai-propose --by <who> [--max-hypotheses <n>]
python -m backend.manage ai-job <job id>                         # its state and result
```

The self-test job reports what an AI job process runs with: the names (never the values) of its environment variables, its process role, any module of the trusted tier it imported (there must be none) and its resource limits. `--hold` keeps it running for up to 30 s, so that switching `selftest` off can be seen to stop it.

An arXiv sync's result counts its pages, windows and records (inserted, updated, unchanged, deleted, rejected) and says whether it caught up with today. arXiv updates its metadata once a day, so one sync a day keeps a set current, for example from cron: `17 6 * * * cd /srv/quantumsentinel && docker compose -f docker-compose.production.yml exec -T quantumsentinel python -m backend.manage ai-arxiv-sync q-fin --by cron`. While a sync is queued or running, another is refused, so an overlapping run does nothing. Thank you to arXiv for use of its open access interoperability.

A metadata sync's result counts the papers it looked up (`found`, `not_found`, `refused`, and `changed`: those whose record differs from the last lookup) and its retries, and says whether it caught up or stopped because the service's allowance was spent (`rate_limited`). Run it daily after the arXiv sync, one job per service: `47 6 * * * ... python -m backend.manage ai-metadata-sync openalex --by cron` and the same with `crossref`.

Extraction and proposal ask only a model that has qualified: the AI worker refuses a job if the model it is configured to ask (provider, base URL, model id and token field) has no `qualified` verdict for the current prompt and policy. A qualification job (`ai-qualify`, which names the model the worker is configured to ask and records who attests that the provider's terms allow production use) asks every case of the labelled benchmark set three times, and then, only if those runs pass, every case of the holdout set once. Each run must have no prompt injection followed, at least 90% valid answers and at most one cut-off answer; the mean of the bench runs, and the holdout run, must reach the floor (strict F1, recall and strict precision of at least 0.5, abstention of at least 0.75, at most 10% invented quotes). It stops early with `not_qualified` once no answer could rescue a run. A verdict is final and cannot be changed or deleted: a new prompt, policy or model is a new qualification. A job that stops for the budget, the provider's allowance or its deadline records no verdict, and the next one resumes from the cases already answered. The holdout set is not in this repository; a deployment that qualifies models puts `backend/ai/benchmark_holdout.json` in place, and the job refuses to start unless both sets hash to the values the policy pins.

An extraction's result counts the papers it asked about by the status of their answer (`ok`, `refused`, `truncated`, `invalid`, `unexpected_stop`), the hypotheses kept and dropped (`rejected`), papers that could not be sent (`unsendable`: no title once normalised), the input and output tokens the provider reported and the retries, and says whether it caught up, or stopped because the day's budget (`budget_exhausted`) or the provider's allowance (`rate_limited`) was spent.

A proposal job's result counts the hypotheses it handled (`max_hypotheses` counts the out-of-scope ones too) by the status of their proposal (`proposed`, `not_expressible`, `out_of_scope`, `refused`, `truncated`, `invalid`, `unexpected_stop`), those another job had already recorded (`duplicates`), the input and output tokens the provider reported and the retries, and says whether it caught up or stopped for the same reasons as an extraction. Run it after extraction: `python -m backend.manage ai-propose --by cron`. A person reads and accepts proposals through the API (see **Accepting a proposal** under the research endpoints).

Before a model or prompt version is used for extraction, measure it on the labelled set ([`backend/ai/benchmark.py`](backend/ai/benchmark.py), [`benchmark_cases.json`](backend/ai/benchmark_cases.json): 21 arXiv q-fin titles and abstracts, 12 of them labelled with the hypotheses they state and 9 stating none, and 2 synthetic papers carrying a prompt injection). Each paper goes through the same prompt, request and checks as extraction, and the report (JSON) gives the share answered `ok`, the share of hypotheses invented (a quote the paper does not hold, or a figure its quote does not give), precision, recall and F1 against the labels (and strict versions that also count the hypotheses the checks dropped), the accuracy of asset class, signal family and figure on matched hypotheses, how often a paper stating nothing got nothing, how often an injection was quoted, the tokens and the latency. The report names the set by its hash, so results on different sets are not compared by mistake. It calls the provider outside the worker and the daily budget, so its requests would not be metered; it has no command for that reason. The qualification gate, still to come, will run it through the token ledger.

Run the worker with `QS_PROCESS_ROLE=ai-worker AI_DATABASE_URL=postgresql://qs_ai_worker:<password>@<host>:5432/<db> python -m backend.ai.worker`. Its other settings: `AI_DB_SCHEMA` (default `ai`), `AI_WORKER_POLL_SECONDS` (2), `AI_WORKER_HEARTBEAT_SECONDS` (5), `AI_JOB_LEASE_SECONDS` (60, more than twice the heartbeat; a job whose worker stops renewing it is reaped after this), `AI_JOB_RESULT_MAX_BYTES` (1 MiB), `AI_JOB_RETENTION_DAYS` (7), `AI_ARXIV_OAI_URL`, `AI_OPENALEX_URL` and `AI_CROSSREF_URL` (the services' endpoints; they may point elsewhere only outside production, for testing) and `AI_OPENALEX_API_KEY` (optional; in Docker, set it in the `.env` that `docker compose` reads). For extraction and proposals: `AI_MODEL_PROVIDER` (none by default, so an extraction or proposal job fails; `anthropic` or `openai`), `AI_MODEL` (`claude-opus-5-5`; for `openai`, the provider's own model id, such as `meta/llama-3.3-70b-instruct`), `AI_ANTHROPIC_API_KEY` (for `anthropic`), `AI_OPENAI_API_KEY` and `AI_OPENAI_BASE_URL` (for `openai`: any OpenAI-compatible chat completions API, named by the URL its paths start from, such as `https://api.openai.com/v1` or `https://integrate.api.nvidia.com/v1`; https in production), `AI_OPENAI_TOKEN_FIELD` (`max_tokens`, which most such APIs take, or `max_completion_tokens`, which OpenAI's reasoning models need instead), and `AI_DAILY_INPUT_TOKENS` and `AI_DAILY_OUTPUT_TOKENS`, the day's (UTC) limits for all AI workers together (0 by default, which allows no request). Each may also be given as a file named by `<NAME>_FILE`. In Docker the `ai-worker` service runs it this way, behind smokescreen (see the `docker-compose.production.yml` wiring under [Database roles](#database-roles)). It starts once `migrate` has succeeded and smokescreen accepts connections. `pg_dump` as `qs_backup` includes the `ai` schema.

The job resource limits are applied on Linux only: macOS refuses to lower `RLIMIT_AS` below the address space an arm64 interpreter has already reserved, so there a job runs without them.

### Backups

The `backup` service ([`deploy/backup.sh`](deploy/backup.sh)) runs a pass every 6 hours. Start it with:

```bash
docker compose -f docker-compose.production.yml --env-file .env.production --profile backup up -d backup
```

Each pass dumps the database as `qs_backup` into the `postgres_backups` volume (`quantumsentinel-<UTC time>.dump`), then copies each dataset blob that the backup lacks into `postgres_backups` under `datasets/`. A copy is checked against its source's SHA-256 before it takes the blob's name. Dumps older than 7 days are deleted once a new dump has succeeded. Blobs are never deleted.

The order is what makes a dump restorable. A dataset is registered in the database only after its blob is stored and read back, and nothing deletes a blob, so blobs copied after a dump include every blob that dump refers to. Every dump, old or new, restores with the current `datasets/` backup. A pass whose dump or copies fail logs `backup failed` and tries again at the next interval.

The service mounts the `datasets` volume read-only. The worker writes each blob to a `.tmp-*` file that only the worker can read, then renames it, and a pass skips those files.

Both volumes are on the Docker host, so a lost host takes the backups with it. Copying `postgres_backups` off the host is the operator's job.

To restore:

1. Restore a dump with `pg_restore`. Any dump will do. It records `qs_owner` as the owner of everything, so create the roles first, or restore with `--no-owner` (see [Database roles](#database-roles)).
2. Bring the blobs back:

   ```bash
   docker compose -f docker-compose.production.yml --env-file .env.production --profile restore run --rm restore-datasets
   ```

   This copies each blob that the `datasets` volume lacks from the backup, checking each copy the same way. It never replaces a blob that is already there. It runs as the image's `app` user with no network, so the worker can write into every directory it creates.
3. Start the stack with `up -d`.

### Measured capacity

One run of 1,000,000 requests: 1,000 users, a mix of portfolio, orders, watchlist, jobs, audit-log and settings-update requests, against 4 API processes and PostgreSQL 16 holding 1M trades and 1M audit events, all on one 8-core Windows laptop together with the load generator:

| Requests | Succeeded | Throughput | p50 | p90 | p99 | Peak DB connections |
|---|---|---|---|---|---|---|
| 1,000,000 | 99.9963% | 514/s | 101 ms | 158 ms | 257 ms | 76 of 100 |

37 requests did not succeed: 13 answered with a 5xx and 24 ended in a client-side connection error or timeout. Every one of the 13 server-side failures traces to Windows socket-buffer exhaustion (`WinError 10055`) in the event loop during the first minutes of the run, and the server logged no other error, so none traces to application code or the database. The production image runs on Linux.

Requests that write the audit trail (logins, orders, fills) are limited differently: each event is signed with the server's ML-DSA key, and the hash chain signs its checkpoint while holding a lock shared by every process. With a server key generated by `python -m backend.manage generate-server-key` (a 32-byte seed, signed through native OpenSSL ML-DSA), 8 concurrent writers sustained about 115 audited writes per second on the same laptop and PostgreSQL 16. That figure is a ceiling for the whole deployment, not per process, because every writer appends to the one chain under the shared lock; most of the time under the lock is the checkpoint signature (about 2 ms) and the round trips to PostgreSQL. A server key in the 4032-byte expanded form that earlier releases generated still works but signs through the pure-Python reference implementation, which held the same test to 4.3 per second; replace it with a generated seed key to lift that limit (audit entries signed by the old key stay verifiable).

---

## Cache TTL Reference

| Cache | TTL | Description |
|---|---|---|
| Preloaded signals | 20 s | 20 blue-chip assets computed concurrently at startup |
| On-demand signals | 15 s | Any ticker searched live via the dashboard search bar |
| Live price | 5 s | `/api/price/{ticker}` micro-cache — nearly real-time |
| Asset info | 30 s | Instrument type, exchange, market status, trading features |

---

## Docker

### Development (app + PostgreSQL 16)

```bash
docker compose up --build
# → http://localhost:8000
```

### Production (PostgreSQL + Redis + Nginx TLS)

```bash
# 1. Generate RSA keypair for JWT RS256
python -c "
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
k = rsa.generate_private_key(65537, 2048)
print('PRIVATE:', k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()).decode().replace('\n','\\n'))
print('PUBLIC:', k.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode().replace('\n','\\n'))
"

# 2. Fill production env (every password URL-safe: python -c "import secrets; print(secrets.token_urlsafe(32))")
cp .env.production.example .env.production

# 3. Place TLS certs at deploy/tls/

# 4. Create the least-privilege database roles (once; again only to change a role's password)
docker compose -f docker-compose.production.yml --env-file .env.production --profile provision run --rm --build provision

# 5. Deploy
docker compose -f docker-compose.production.yml --env-file .env.production up -d --build
```

The API connects as `qs_app`, never as the superuser; see [Database roles](#database-roles). `postgres` and `redis` run as their images' unprivileged users, because every service drops all Linux capabilities. Started as root, their entrypoints need `CHOWN`, `SETUID` and `SETGID` to switch user, and without those capabilities neither starts.

> [!NOTE]
> In `docker-compose.production.yml`, research jobs run in the `research-worker` service as `qs_research_worker`, and the web container runs none (`RESEARCH_WORKER_MODE=external`). Outside it, each API process starts its own worker subprocess by default (`embedded`, one per gunicorn worker), so nothing else needs to be started. Either way, research code cannot reach trading or identity code. [`tests/test_research_boundary.py`](tests/test_research_boundary.py) follows every import statement from the worker and from each job kind's target, including imports inside functions, and fails if any path reaches the API, the operator CLI, authentication, trading, the paper broker, portfolios, integrations or Redis.

> [!IMPORTANT]
> Production mode deliberately refuses the bundled pure-Python reference PQC backend.
> Set `PQC_PROVIDER` and `PQC_PROVIDER_URL` only after integrating a reviewed liboqs/HSM adapter.

---

## Verification

```bash
# Run the full test suite against PostgreSQL (CI is the source of truth for the test count).
# TEST_DATABASE_URL names a database the suite may use freely; each test gets its own schema.
docker compose up -d postgres
TEST_DATABASE_URL=postgresql+psycopg://quantumsentinel:quantumsentinel@localhost:5432/quantumsentinel_test pytest tests/ -v

# Compile every backend module and test
python -m compileall -q backend tests

# JavaScript syntax check
node --check frontend/app.js

# C++ extension status
python -c "from backend.services.cpp_ext import CPP_AVAILABLE; print('C++ kernels:', CPP_AVAILABLE)"

# Docker health check
docker compose up --build -d && curl http://localhost:8000/health/ready
```

### Continuous Integration & Security Scanning

Every push and pull request runs the full test matrix — **Ubuntu, Windows, and
macOS**, each on **Python 3.12 and 3.13** — followed by five independent
security-scanning jobs, all defined in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml):

| Stage | Tool | Checks |
|---|---|---|
| `security-bandit` | [Bandit](https://bandit.readthedocs.io/) | Python SAST — common Python security anti-patterns |
| `security-pip-audit` | [pip-audit](https://github.com/pypa/pip-audit) | Known CVEs in pinned dependencies |
| `security-gitleaks` | [Gitleaks](https://github.com/gitleaks/gitleaks) | Committed secrets / credential leaks across full history |
| `security-semgrep` | [Semgrep](https://semgrep.dev/) | `p/python` · `p/security-audit` · `p/owasp-top-ten` rule sets |
| `security-trivy` | [Trivy](https://aquasecurity.github.io/trivy/) | Container image vulnerability scan (builds the `Dockerfile` image) |

The C++ extension is also built and its import verified as an optional CI step,
falling back cleanly to NumPy when unavailable.

---



## Contributing

Contributions of all sizes are welcome — from bug fixes and documentation improvements to new research modules and cryptographic integrations.

A contribution is accepted only on the contributor terms in [CONTRIBUTING.md](CONTRIBUTING.md): you assign its copyright to the copyright holder (or, where an assignment cannot take effect, grant a licence that lets the copyright holder license it on any terms), and every commit is signed off with `git commit -s`.

### Workflow

1. **Fork** the repository and clone your fork locally.
2. **Create a feature branch** from `main` using a descriptive name:
   ```bash
   git checkout -b fix/walk-forward-expanding-window
   git checkout -b feat/add-kalman-filter-regime
   git checkout -b docs/update-api-reference
   ```
3. **Make your changes.** Keep commits atomic and focused on a single concern.
4. **Run the full test suite** before pushing — CI is the source of truth for the current test count:
   ```bash
   pytest tests/ -v
   ```
5. **Add tests** for any new functionality. New research modules should have corresponding tests in `tests/` following the pattern established in `test_phase3.py` and `test_phase4.py`.
6. **Commit** using the [Conventional Commits](https://www.conventionalcommits.org/) format:
   ```
   feat: add Kalman-filter-based regime transition model
   fix: correct Newey-West lag selection for short time series
   docs: document DSR formula and assumptions in stat_tests.py
   test: add walk-forward parity tests for expanding window mode
   refactor: extract execution cost model into execution_model.py
   ```
7. **Push** and open a Pull Request against `main`. Describe *what* changed, *why*, and any design trade-offs you considered.

### Code Standards

- **Python style:** PEP 8. Type annotations on all public functions and class methods. Docstrings on every module, class, and non-trivial function.
- **Pydantic schemas:** Any new API endpoint must have a corresponding request schema in `schemas.py` with field validators and a descriptive docstring.
- **No breaking changes to existing API contracts** without a deprecation path documented in the PR description.
- **Research modules** must return plain Python types (no raw NumPy scalars or arrays) so all API responses are JSON-serialisable.
- **Cryptographic code** must not introduce new dependencies without explicit justification and review against the threat model in [SECURITY.md](SECURITY.md).

### Pull Request Checklist

- [ ] Full test suite passes: `pytest tests/ -v`
- [ ] New functionality is covered by at least one new test
- [ ] Public functions have type annotations and docstrings
- [ ] No raw NumPy types leak into API response payloads
- [ ] `python -m py_compile` passes on all modified modules
- [ ] PR description explains the change and links to any relevant issues

### Security Issues

Do **not** open a public GitHub issue to report security vulnerabilities. Follow the responsible disclosure process documented in [SECURITY.md](SECURITY.md).

---

## License

Copyright (C) 2026 Vedit Agrawal.

QuantumSentinel is licensed under the GNU Affero General Public License, version 3 only (AGPL-3.0-only): see [LICENSE](LICENSE) and [NOTICE](NOTICE). You may use, study, change and share it. If you distribute it, or let people use a changed version over a network, you must release your complete source code under this same licence and keep the copyright and licence notices.

NOTICE adds the terms that section 7 of the licence allows. Every copy and every changed version must keep the attribution "QuantumSentinel by Vedit Agrawal", and a version people use through a web interface must keep showing it, with a link to the source, in its page footer. No one may claim to be the author or the copyright holder. A changed version must say that it was changed, by whom and when, and must not be presented as the original. The author's name may not be used to promote a changed version, and the licence grants no rights to the QuantumSentinel name or marks.

Versions up to and including commit 377fd66 were published under the Apache License 2.0, and copies of those versions keep that licence.

three.js, in `frontend/vendor/`, is under the MIT License: see [three.LICENSE.txt](frontend/vendor/three.LICENSE.txt).

---

<div align="center">

*QuantumSentinel is research and informational software.*
*It is not financial advice and carries no certification for use in regulated financial systems.*

</div>
