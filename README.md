<div align="center">

<img src="frontend/favicon.png" alt="QuantumSentinel Logo" width="80" height="80">

# QuantumSentinel

**Quantitative research and paper-trading platform that makes overfitting hard to hide: frozen datasets, server-counted trials, fail-closed validation gates, a one-shot sealed holdout and shadow deployment, with post-quantum signing primitives.**

[![CI](https://github.com/BugHunterX2101/quantumsentinel-web/actions/workflows/ci.yml/badge.svg)](https://github.com/BugHunterX2101/quantumsentinel-web/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16+-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org)
[![FIPS 203](https://img.shields.io/badge/FIPS_203-ML--KEM--768-cyan)](https://csrc.nist.gov/pubs/fips/203/final)
[![FIPS 204](https://img.shields.io/badge/FIPS_204-ML--DSA--65-purple)](https://csrc.nist.gov/pubs/fips/204/final)
[![License](https://img.shields.io/badge/License-AGPL_3.0--only-blue)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![Paper Trading](https://img.shields.io/badge/Trading-Paper_Only-orange)](SECURITY.md)

</div>

---

> **Safety boundary:** QuantumSentinel is paper-trading and research software. It is not a live brokerage, custodian, financial adviser or production-certified cryptographic service. Shadow deployments record the orders a strategy would place and place none; a canary places them on the paper account. Never connect production financial credentials without completing the hardening steps in [SECURITY.md](SECURITY.md).

---

## Highlights

**Research that cannot quietly overfit**
- **Frozen, content-addressed data.** A dataset id (`qs-ds-sha256-v1:<hex>`) hashes the values plus provider, licence, adjustment policy and session boundary. Blobs are write-once and rehashed on every read. Research jobs read prices only through `market_data.py`.
- **Strategies are data, never code.** DSL `qs-strategy-v1` offers three tested templates (`ma_crossover`, `momentum`, `mean_reversion`) with integer-only fields. A version id (`qs-sv-sha256-v1:<hex>`) is the SHA-256 of its RFC 8785 canonical JSON. No generated code runs.
- **The server counts the trials.** Every configuration evaluated is recorded per research family (`research_trials`), including refused sweep points and refused proposal acceptances. The Deflated Sharpe discount never relies on a count the client declares.
- **Searches are bounded before they run.** A sweep is admitted only within the minimum backtest length bound, at a planning Sharpe of 1.0: at most 7 trials on 2 years of data, 45 on 5 years, 724 on 10 years.
- **Validation policy v2 (`qs-validation-policy-v2`).** Every gate fails closed:

  | Gate | Threshold |
  |---|---|
  | Deflated Sharpe ratio | ≥ 0.95 |
  | Probability of backtest overfitting (CSCV) | ≤ 5%, over ≥ 10 distinct return series |
  | Haircut Sharpe (Benjamini-Hochberg-Yekutieli) | ≥ 0.5 a year |
  | t-statistic | ≥ 3.0 |
  | Backtest length | ≥ minimum backtest length for the family's trials |
  | Declared risk limits | drawdown and position ≤ 25%, never breached in the backtest |
  | Cost stress | haircut Sharpe and t-statistic still pass with every cost doubled |

- **The trial matrix is re-run, not trusted.** Every version tried in the family re-runs on the candidate's own datasets, and the candidate must reproduce its recorded return-series hash.
- **Signed verdicts.** Manifest v3 (`qs-vm-sha256-v1`) binds:
  - the strategy version, the evaluation and its datasets;
  - the holdout start, the policy id and the trial matrix;
  - the engine version, the dependency lock and the code commit.

  The server signs it with ML-DSA-65.
- **A one-shot sealed holdout.**
  - An operator seals each dataset family's newest data, and research jobs never see it.
  - A passing strategy gets exactly one attempt, spent before any data is read.
  - It passes with ≥ 63 holdout sessions and an annualised Sharpe ≥ 0.5.
  - Only the evaluator tier can read the figures.
- **A person decides.** Approving a strategy and starting its deployment need a browser session (cookie + CSRF). Bearer tokens and API keys get `401`.
- **Shadow runtime.**
  - A dedicated `strategy-runtime` tier runs each deployment's sessions on fresh snapshots and records the intended orders (`next_bar_close`, `SIMULATION`).
  - Each session records where its closes came from. Crypto closes are checked against Coinbase and Kraken. A close is confirmed only when both were compared and agree, and a session is labelled `single_source` unless every close is confirmed.
  - When Yahoo's history API has not published a close by two hours before the session's deadline, the session takes the quote API's previous close once the next session has opened and traded. That close is stored as its own dataset, marked `provisional`, and the next session records the history API's close that replaces it.
  - Its database role holds no privilege on any trading table, so the database refuses any order.

**Defence in depth**
- **Three trusted job tiers:**
  - research: the API's embedded worker or `research-worker`;
  - `research-evaluator`;
  - `strategy-runtime`.

  Each claims only its own job kinds, and every job runs in a killable child process with an allow-listed environment.
- **Eight PostgreSQL roles** with allow-list privilege maps. Tests run every job kind under its own role and check that every other table and every privileged statement is refused.
- **An isolated AI tier.**
  - It has its own `ai` schema and a role with no privilege on the application schema.
  - It never imports trusted code; tests check every import.
  - Its only route to the internet is a [smokescreen](https://github.com/stripe/smokescreen) proxy with a four-host allow-list.
- **Import boundary.** [`tests/test_research_boundary.py`](tests/test_research_boundary.py) fails if any import path from the research worker or a job target reaches the API, authentication, trading, the paper broker, portfolios, integrations or Redis.

**Post-quantum primitives (research-grade)**
- **Hybrid handshake.**
  - X25519 + ML-KEM-768 (FIPS 203), combined by HKDF-SHA256.
  - The ServerHello is signed with ML-DSA-65 (FIPS 204).
  - Replay protection: Redis `SET NX EX 300`.
- **Audit trail.** Entries are ML-DSA-65 signed on a SHA-256 hash chain, and stay verifiable across key rotations (`signing_key_id`).
- **Production refuses the bundled pure-Python reference PQC backend.**
- **Caveat:** the browser holds no ML-KEM key and does not verify ML-DSA. Browser sessions are protected by TLS and HttpOnly cookies.

**Measured**
- **1,000,000 requests** from 1,000 users, on 4 API processes and PostgreSQL 16 holding 1M trades and 1M audit events:
  - 99.9963% succeeded;
  - 514 requests/s;
  - p50 101 ms, p99 257 ms;
  - one 8-core laptop, load generator included.
- **About 115 audited writes/s** across the whole deployment. Every writer appends to one hash chain under a shared lock, and the checkpoint signature takes about 2 ms.

---

## Architecture

From the deployment down to the tables: [deployment](#deployment) · [request path](#request-path) · [job queue](#job-queue) · [shadow session](#shadow-session) · [hybrid handshake](#hybrid-handshake) · [AI tier](#ai-tier) · [data model](#data-model).

### Deployment

```mermaid
flowchart LR
    B["Browser SPA<br/>vanilla JS · no build step"] -->|"HTTPS · TLS 1.3"| N["nginx"]
    N --> API["API<br/>FastAPI · gunicorn + uvicorn<br/>role qs_app"]
    subgraph data["data network · no route out"]
        PG[("PostgreSQL 16<br/>8 roles · schemas public + ai")]
        R[("Redis<br/>rate limits · nonces · kill switches")]
        EV["research-evaluator<br/>qs_evaluator · holdout grades"]
    end
    API --> PG
    API --> R
    W["research-worker<br/>qs_research_worker<br/>jobs in a killable child process"] --> PG
    RT["strategy-runtime<br/>qs_runtime · shadow sessions"] --> PG
    EV --> PG
    API -->|"edge"| Y["Yahoo Finance"]
    W -->|"edge"| Y
    RT -->|"edge"| Y
    RT -->|"edge"| CB["Coinbase Exchange<br/>crypto cross-check"]
    RT -->|"edge"| KR["Kraken<br/>crypto cross-check"]
    DS[("datasets volume<br/>write-once blobs")]
    W -- "read-write" --> DS
    RT -- "read-write" --> DS
    EV -- "read-only" --> DS
    subgraph ai["AI tier"]
        AW["ai-worker<br/>qs_ai_worker"] --> SM["smokescreen<br/>host allow-list"]
    end
    AW -->|"ai_db"| PG
    SM -->|"ai_out"| EXT["arXiv OAI-PMH · OpenAlex<br/>Crossref · Claude API"]
```

- **Networks.** `data`, `ai_db` and `ai_egress` have no route out. Only the API, the research worker and the strategy runtime join `edge`, for market data. Only smokescreen joins `ai_out`.
- **Release order.** A one-off `migrate` service applies migrations as `qs_migrator`. The API, the workers, the evaluator and the strategy runtime start only after it succeeds.
- **Backups.** A `backup` service dumps as `qs_backup` every 6 hours, then copies the new dataset blobs.

### Request path

```mermaid
flowchart LR
    B["Browser SPA"] -->|"HTTPS"| N["nginx<br/>TLS 1.3 · HSTS"]
    K["SDK client<br/>scoped API key"] -->|"HTTPS"| N
    N --> RL["SecurityHeadersAndRateLimit<br/>60 s window per principal and path:<br/>10 on /api/auth/*, 240 elsewhere"]
    RL --> CO["CORS"] --> GZ["GZip"] --> TH["TrustedHost"] --> RT{"route"}
    RL -. "counters" .-> RD[("Redis")]
    RT -->|"/api/*"| AU["get_current_user<br/>HttpOnly JWT cookie,<br/>X-CSRF-Token on writes"]
    RT -->|"/api/sdk/*"| SK["require_api_scope<br/>HMAC-signed request,<br/>or X-QS-API-KEY"]
    RT -->|"/api/signals/stream"| WS["WebSocket stream"]
    RT -->|"/assets · any other path"| SP["static files · index.html"]
    AU --> SV["backend/services/"]
    SK --> SV
    SV --> PG[("PostgreSQL")]
    SV --> RD
    SV -->|"research POST"| Q["research_jobs row<br/>202 + Location"]
```

The middleware runs in this order, outermost first. Every response gets `X-Content-Type-Options`, `X-Frame-Options` and `Referrer-Policy`, plus the rate-limit headers.

### Job queue

Every research computation runs as a job: the API queues it and a worker of the right tier runs it in a child process.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as API (qs_app)
    participant D as PostgreSQL
    participant W as Worker of the kind's tier
    participant P as Job process (no database)
    C->>A: POST /api/research/… with Idempotency-Key
    A->>D: validate · per-user active limit · insert research_jobs (queued)
    A-->>C: 202 Accepted · Location: /api/research/jobs/{id}
    W->>D: claim the oldest queued job of its tier (FOR UPDATE SKIP LOCKED) · take a lease
    W->>D: prepare: read what the task needs
    W->>P: run the kind's target in a spawned child process
    loop while it runs
        W->>D: renew the lease · check for a cancel
    end
    Note over W,P: a timeout or a cancel kills the child
    P-->>W: result + audit fields
    W->>D: one transaction: register the datasets read · kind's finalizer · store the result
    W->>D: append the audit event
    C->>A: GET /api/research/jobs/{id}
    A-->>C: status, then the result
```

| Tier | Process roles | Claims |
|---|---|---|
| research | `api` (embedded worker), `research-worker` | every other kind: backtests, walk-forward, statistics, alpha and factor research, reports, experiments, dataset snapshots, strategy backtests and validations |
| evaluator | `research-evaluator` | `final_evaluation`: the one-shot holdout grade |
| strategy-runtime | `strategy-runtime` | `shadow_session` |

A worker claims only its own tier's kinds, and none it does not know (`research_jobs.claimable_kinds`). The job process gets an allow-listed environment and no database connection. The worker recycles it every 50 jobs.

### Shadow session

How the strategy runtime runs one session of a started deployment. It records the orders the strategy would place and places none.

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler (loop in the API)
    participant D as PostgreSQL
    participant R as strategy-runtime worker
    participant P as Job process
    participant Y as Yahoo Finance
    participant C as Coinbase Exchange
    participant K as Kraken
    S->>D: deployment due and nothing queued: queue a shadow_session job
    R->>D: claim · inputs(): strategy version, period, capital, last session's book
    R->>P: run shadow_session
    P->>Y: snapshot daily bars up to the session
    P->>P: calendar checks: the bar is final, no bar on a closed day
    opt a close not published, within 2 h of the deadline
        P->>Y: quote API: previous close, once the next session has opened and traded
        P->>P: store it as a yahoo_quote dataset · status provisional
    end
    opt crypto symbols
        P->>C: snapshot of the same day (unadjusted, UTC days)
        P->>K: snapshot of the same day (unadjusted, UTC days)
        P->>P: each close: verified (both within 100 bp), disagree or single_source
    end
    P->>P: continue the last book one bar · stage the intended orders
    P->>Y: live quote per order, for reference
    P-->>R: session, orders, provenance, labels
    R->>D: finalize: check the provenance · append shadow_sessions + shadow_orders
```

- A session refused as not ready (`409`, for example a bar not yet published) is queued again by the scheduler, not retried by the worker.
- A session's labels say what it ran on, for example `single_source`, `sources_disagree`, `bar_gaps`, `no_quote` or `provisional_close`.
- The session after a provisional close records the history API's close that replaced it, and is labelled `provisional_revised` if the two differ by more than 100 bp.
- If the history API never publishes that day, later sessions carry the provisional close in their prices, labelled `provisional_carried`, until it does.
- Both tables are append-only, and each session names the one before it.

### Hybrid handshake

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant A as API
    participant R as Redis
    participant Q as pqc.py
    Note over B,A: needs a signed-in session: qs_access cookie + X-CSRF-Token
    B->>B: X25519 key pair (Web Crypto) · 32-byte nonce
    B->>A: POST /api/auth/pqc-handshake {x25519_public_key, client_nonce}
    A->>R: SET NX EX 300 on the nonce
    alt nonce seen before
        A-->>B: 409 HANDSHAKE_REPLAY
    end
    Note over A,Q: the browser sends no ML-KEM key, so the server makes a stand-in<br/>key pair and says so (simulated_client_kem_keypair: true)
    A->>Q: X25519 shared secret · ML-KEM-768 encapsulation
    A->>Q: HKDF-SHA256(X25519 ‖ ML-KEM secrets, salt = both nonces) → session key
    A->>Q: ML-DSA-65 signature over the SHA-256 of the canonical transcript
    A-->>B: ciphertext · server X25519 key · server nonce · signature · key fingerprint · session id
    B->>B: compare the fingerprint with the one pinned in this browser (trust on first use)
```

- Production requires Redis and refuses the handshake with `503` when it cannot reach it. Without Redis, development checks nonces per process.
- **Caveat:** this is a research prototype. The browser does not verify the ML-DSA signature, and browser sessions are protected by TLS and HttpOnly cookies.

### AI tier

The AI tier reads untrusted papers and never writes a strategy: a person accepts a proposal in the trusted tier. Details are in [docs/ai-tier.md](docs/ai-tier.md).

```mermaid
flowchart LR
    ARX[arXiv OAI-PMH] --> H[arxiv_sync]
    OA[OpenAlex / Crossref] --> M[metadata_sync]
    H --> D[(ai.documents)]
    M --> DM[(ai.document_metadata)]
    D --> E[extract]
    E --> HY[(ai.hypotheses)]
    HY --> P[propose]
    P --> PR[(ai.proposals)]
    PR -->|person accepts, trusted tier| SV[strategy version]
    Q[qualify] -. gates .-> E
    Q -. gates .-> P
```

### Data model

Schema `public` has 44 tables, defined in [`backend/models.py`](backend/models.py). The two diagrams below show every foreign key in it.

**Accounts, trading and audit.**

```mermaid
erDiagram
    users ||--o{ trades : "user_id"
    users ||--o{ positions : "user_id"
    users ||--o| paper_accounts : "user_id"
    paper_accounts ||--|{ paper_balances : "user_id"
    paper_balances ||--|{ paper_entries : "user_id, currency"
    trades ||--o{ paper_entries : "trade_id"
    fx_sheets |o--o{ paper_entries : "sheet_id"
    users ||--o{ order_security_records : "user_id"
    trades ||--o| order_security_records : "trade_id"
    users ||--o{ idempotency_records : "user_id"
    users |o--o{ audit_logs : "user_id"
    audit_logs ||--o| audit_chain_links : "audit_log_id"
    users ||--o{ refresh_tokens : "user_id"
    users ||--o{ key_pairs : "user_id"
    users ||--o{ api_keys : "user_id"
    users ||--o{ webhooks : "user_id"
    users ||--o{ strategies : "user_id"
    strategies |o--o{ backtests : "strategy_id"
    users ||--o{ backtests : "user_id"
    users ||--o{ research_experiments : "user_id"
    users |o--o{ research_experiments : "approved_by"
```

**Research lifecycle.** Most of these tables also carry a `user_id`. Several foreign keys span more than one column, for example `(user_id, strategy_version_id)`, so a row can only point at the same user's rows.

```mermaid
erDiagram
    dataset_versions ||--o{ user_datasets : "dataset_id"
    strategy_versions ||--o{ user_strategy_versions : "version_id"
    user_strategy_versions ||--o{ user_strategy_tags : "user_id, version_id"
    research_pipelines |o--o{ research_jobs : "pipeline_id"
    research_pipelines ||--o{ research_sweeps : "pipeline_id"
    strategy_versions ||--o{ research_sweeps : "base_version_id"
    research_sweeps ||--o{ research_sweep_candidates : "sweep_id"
    strategy_versions |o--o{ research_sweep_candidates : "strategy_version_id"
    research_trials ||--o{ research_trial_evaluations : "user_id, family_hash, config_hash"
    strategy_versions ||--o{ research_trial_evaluations : "strategy_version_id"
    trial_matrices ||--o{ strategy_validations : "matrix_id"
    research_trial_evaluations ||--o{ strategy_validations : "evaluation_job_id"
    strategy_versions ||--o{ strategy_validations : "strategy_version_id"
    strategy_validations ||--o| validation_manifests : "job_id"
    server_signing_keys |o--o{ validation_manifests : "signing_key_id"
    strategy_validations ||--o{ holdout_attempts : "validation_job_id"
    strategy_versions ||--o{ holdout_attempts : "strategy_version_id"
    holdout_attempts ||--o| holdout_evaluations : "job_id"
    server_signing_keys |o--o{ holdout_evaluations : "signing_key_id"
    user_strategy_versions ||--o{ strategy_approvals : "user_id, strategy_version_id"
    strategy_validations |o--o{ strategy_approvals : "validation_job_id"
    validation_manifests |o--o{ strategy_approvals : "validation_manifest_id"
    holdout_attempts |o--o{ strategy_approvals : "holdout_job_id"
    holdout_evaluations |o--o{ strategy_approvals : "holdout_manifest_id"
    strategy_approvals |o--o{ strategy_approvals : "follows"
    strategy_approvals |o--o{ strategy_deployments : "approval_id"
    user_strategy_versions ||--o{ strategy_deployments : "user_id, strategy_version_id"
    strategy_deployments |o--o{ strategy_deployments : "follows"
    strategy_deployments ||--o| strategy_mandates : "deployment_id"
    strategy_deployments ||--o{ canary_requests : "deployment_id"
    canary_requests ||--o| canary_decisions : "request_id"
    users ||--o{ canary_decisions : "decided_by"
    strategy_mandates |o--o{ order_security_records : "mandate_id"
    strategy_deployments ||--o{ shadow_sessions : "deployment_id"
    shadow_sessions |o--o{ shadow_sessions : "follows, previous_as_of"
    shadow_sessions ||--o{ shadow_orders : "deployment_id, as_of, write_txid"
    shadow_orders ||--o| canary_refusals : "deployment_id, as_of, symbol"
    strategy_versions |o--o{ proposal_acceptances : "strategy_version_id"
```

Tables with no foreign key: `dataset_holdouts`, `research_workers`, `signals`, and the user-keyed `research_pipeline_days` and `research_trials`. The AI tier keeps its own tables in schema `ai`.

## Research lifecycle

```mermaid
flowchart LR
    D["Dataset snapshot<br/>qs-ds-sha256-v1"] --> BT["Backtest<br/>counted trial"]
    S["Strategy version<br/>qs-sv-sha256-v1"] --> BT
    BT --> V{"Validation<br/>policy v2"}
    V -- pass --> H{"One-shot holdout<br/>≥ 63 sessions · Sharpe ≥ 0.5"}
    H -- pass --> A["Approval<br/>browser session"]
    A --> DEP["Shadow deployment"]
    DEP --> SS["Shadow sessions<br/>intended orders · none placed"]
    SS -- "20 in a row on time" --> C["Canary<br/>operator approval · signed mandate"]
    C --> O["Paper orders<br/>at a small, fixed scale"]
```

| Stage | Enforced by |
|---|---|
| Datasets | `dataset_format.py`, `dataset_store.py` (write-once, verified on read), `dataset_registry.py` (append-only `dataset_versions`) |
| Holdout seal | `dataset_holdouts.py`: the start only moves later; a job whose holdout start changed while it ran is refused (`409`) |
| Strategies | `strategy_spec.py` (DSL v1 and its compiler), `strategy_registry.py` (immutable versions, per-user tags) |
| Trials and sweeps | `research_trials.py` (server ledger), `research_sweeps.py` (MinBTL admission), `research_pipelines.py` (budgets fixed in advance) |
| Validation | `trial_matrix.py`, `validation_stats.py` (DSR, PBO, MinBTL, haircut), `validation_policy.py`, `validation_manifest.py` |
| Holdout grade | `holdout_evaluation.py`: research evaluator only, one attempt per user, version, family and holdout start |
| Approval and deployment | `strategy_approvals.py`, `strategy_deployments.py`: append-only rows, browser session only |
| Shadow sessions | `shadow_runs.py` (one book in date order), `shadow_scheduler.py` (queues each session as it falls due) |
| Canary | `canary.py` (readiness), `canary_start.py` (request, operator's answer, signed start), `strategy_mandates.py` (each order against the signed limits), `canary_orders.py` and `close_orders.py` (placing and filling) |

Every rule, status code and table is in [docs/research-lifecycle.md](docs/research-lifecycle.md).

---

## Capabilities

### Research engine

| Area | Implemented |
|---|---|
| Event-driven backtest | Next-bar execution · commission, spread and slippage models · short selling with borrow cost · leverage limit · partial fills |
| Walk-forward | Rolling and expanding windows · per-fold in-sample optimisation · out-of-sample Sharpe · degradation flag |
| Alpha research | Pearson and Spearman IC · ICIR · hit rate · IC decay up to `max_horizon` (default 20, at most 60) · quintile returns · factor turnover |
| Factor model | Fama-MacBeth regression with Newey-West standard errors · Barra-style risk decomposition |
| Correlation | Pearson · Spearman · EWMA · Ledoit-Wolf and OAS shrinkage · PCA covariance |
| Portfolio optimisation | Equal-weight · minimum-variance · maximum-Sharpe · maximum-diversification · risk-parity · turnover-aware mean-variance · efficient frontier |
| Regime detection | 2-state Gaussian HMM (Baum-Welch, Viterbi) · volatility and trend regimes · transition matrix |
| Statistical tests | Newey-West t-test · bootstrap Sharpe CI · sign-flip permutation · Ljung-Box · Deflated Sharpe · Bonferroni, Benjamini-Hochberg, Benjamini-Yekutieli |
| Validation statistics | PBO by CSCV · minimum backtest length · BHY haircut Sharpe · DSR with implied number of trials |
| Pairs and neutral | Engle-Granger cointegration (residual ADF, MacKinnon critical values) · Kalman hedge ratio · z-score signals · dollar-neutral long/short · factor neutralisation |
| Microstructure | Synthetic L2 from OHLCV bars · order-book imbalance · microprice · FIFO queue position · latency-aware paper exchange (7 presets) · implementation shortfall · adverse selection · capacity |
| C++ kernels (pybind11) | `rolling_corr`, `hmm_forward`, `backtest_loop`; the NumPy fallback matches to `1e-10` in tests |
| Native L2 core (Rust) | Runs an L2 replay through the paper exchange; the result is the Python reference's to the last bit, which tests compare, and Python runs whatever the core does not reproduce |
| Research report | 7-section JSON: `executive_summary`, `walk_forward_table`, `factor_premia_table`, `regime_statistics`, `statistical_validation`, `risk_decomposition`, `efficient_frontier` |

### Trading terminal

- **9 tabs:** Dashboard · Order Desk · Strategies · Research · Lab · Portfolio · Security · Integrations · Open Source.
- **Signals.** The simulated bifurcation algorithm runs on an Ising coupling of asset return correlations, alongside RSI-14 (Wilder), MACD 12/26/9, 20-day momentum and Bollinger band width. Each signal carries a rule-based insight text.
- **Caches:**

  | Data | Cache | Notes |
  |---|---|---|
  | Preloaded signals | 20 s | 20 assets |
  | On-demand signals | 15 s | |
  | Prices | 5 s | |
  | Asset info | 30 s | |

- **Paper broker.**
  - Server-side cash with atomic reservations, starting at `PAPER_INITIAL_CASH` (default 100,000), and an append-only ledger of every movement.
  - Fills at the live Yahoo Finance price. An order with no current price is rejected.
  - An account starts with US dollars and holds cash in up to 26 currencies. An order is paid in the currency its price is in; a buy converts only what that balance is missing, at a checked Yahoo Finance rate plus `PAPER_FX_SPREAD` (default 0.03%). What a sale brings in stays in its currency.
  - Each account chooses its home currency (US dollars at first), whether a sale's proceeds are converted into it, and its own conversion spread. Changing them resets nothing and moves no money.
  - Totals, profits and limits are in the home currency at the current rates. Cash can also be converted by hand, and a statement lists every movement.
  - The profit is split into price, currency and conversion cost, for the account and for each holding, and the parts add up. The account also says how much of it each currency carries.
  - An order can be previewed: what it would cost, which balances would pay and at what rate, or why it would be refused. Nothing is placed.
  - The Portfolio tab shows all of this and has the settings, the conversions and the statement. The Order Desk has the preview.
  - Resting orders are swept every `ORDER_SWEEP_INTERVAL_SECONDS` (default 5).
- **Orders:**
  - market, limit, stop and stop-limit;
  - time in force: `day`, `gtc`, `ioc`.
- **Risk gate:**
  - global, per-user, per-asset and per-deployment kill switches, kept in Redis: they refuse new orders and hold resting ones unfilled;
  - a per-asset cap of `PAPER_MAX_POSITION_FRACTION` of equity (default 5%);
  - no sell beyond the paper position;
  - a leverage limit.
- **9 venues with market-hours status:** US, NSE/BSE, LSE, Xetra, TSE, HKEX, ASX, TSX and crypto.
- **SDK.**
  - `X-QS-API-KEY` keys scoped `read` and/or `trade`, stored as a SHA-256 hash.
  - Optional HMAC-SHA256 request signing over method, path, timestamp, nonce and body hash (`X-QS-Key-ID`, `X-QS-Timestamp` within ±30 s, single-use `X-QS-Nonce`, `X-QS-Signature`).
- **Webhooks:** HTTPS only, SSRF-guarded, HMAC-SHA256 signed, with secrets Fernet-encrypted at rest.
- **Observability:** Prometheus `/metrics` behind authentication; `/health/live`; `/health/ready` checks the database and Redis.

### Security

- **Passwords:** Argon2id; legacy PBKDF2 hashes are upgraded at the next login.
- **Sessions.**
  - An RS256 access JWT (`JWT_EXPIRE_SECONDS`, default 900) and a refresh token (24 h), both in HttpOnly cookies: `SameSite=Strict`, `Secure` in production. Login returns no token in its body.
  - The refresh token rotates. Reuse of a rotated token revokes its whole family.
  - `POST /api/auth/logout-all` revokes every session.
- **CSRF:** double-submit token on every state-changing request.
- **Orders.**
  - Users enrol the public half of an ML-DSA-65 key made on their own device (password and proof of possession; `/api/security/signing-keys`). The server never has the private half.
  - Production orders carry a canonical `QS-ORDER-V1` payload, the client's ML-DSA-65 signature, an `order_id`, a timestamp, an expiry, a nonce and an `Idempotency-Key`.
  - A reused nonce is rejected. A reused key returns the first result for the same payload and is rejected for a changed one.
  - The web page makes its own key (Security tab) and signs with it, in a browser whose Web Crypto has ML-DSA-65: Chrome and Edge are tested.
  - In development an order without a signature gets a visibly labelled server attestation instead.
- **Audit chain.**
  - Each entry is ML-DSA signed and hash-chained.
  - `GET /api/security/audit-chain` verifies the links added since its last check; `?full=true` verifies every link.
  - `python -m backend.manage verify-audit-chain` runs a full check and exits 1 on any failure.
- **Keys.**
  - Server identity can be pinned with `TRUSTED_SERVER_DSA_FINGERPRINT`, checked at startup.
  - ML-KEM and ML-DSA keys follow a 90-day rotation policy.

| Algorithm | Role | Sizes | Standard |
|---|---|---|---|
| ML-KEM-768 | Key encapsulation | pk 1184 B · sk 2400 B · ct 1088 B · ss 32 B | FIPS 203 |
| ML-DSA-65 | Signatures | pk 1952 B · sk 4032 B · sig 3309 B | FIPS 204 |
| X25519 | Classical hybrid leg | pk 32 B · ss 32 B | RFC 7748 |
| HKDF-SHA256 | Session key derivation | 32 B output | RFC 5869 |
| RS256 | JWT signing | RSA-2048 | RFC 7518 |
| Argon2id | Password hashing | memory-hard | RFC 9106 |
| Fernet | Webhook secrets and user private keys at rest | AES-128-CBC + HMAC-SHA256 | Fernet spec |

Threat model and disclosure policy: [SECURITY.md](SECURITY.md).

---

## Quick start

**Prerequisites:**
- Python 3.12+ (CI tests 3.12 and 3.13 on Ubuntu, Windows and macOS)
- PostgreSQL 16+, the only supported database
- Git
- A C++ compiler, only for the optional kernels

```bash
git clone https://github.com/BugHunterX2101/quantumsentinel-web.git
cd quantumsentinel-web
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # Windows: copy .env.example .env
docker compose up -d postgres        # or point DATABASE_URL at your own PostgreSQL
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- **App:** http://127.0.0.1:8000. **Interactive API docs:** http://127.0.0.1:8000/docs.
- **Migrations:** the schema is created and migrated at startup (Alembic, [`backend/migrations`](backend/migrations)).
- **Research jobs:** they run in a worker subprocess that the API starts and stops (`RESEARCH_WORKER_MODE=embedded`, the default).
- **Shadow sessions** run only in a `strategy-runtime` worker. Either:
  - run one: `QS_PROCESS_ROLE=strategy-runtime python -m backend.worker`; or
  - set `SHADOW_SCHEDULER_ENABLED=false` in `.env`. Otherwise each running deployment's next session waits in the queue and holds one of its owner's job slots.

**Optional C++ kernels:**
```bash
cd cpp && pip install -e .                                          # Linux / macOS
# Windows (MinGW-W64): pip install pybind11 setuptools && python setup.py build_ext --inplace --compiler=mingw32
python -c "from backend.services.cpp_ext import CPP_AVAILABLE; print(CPP_AVAILABLE)"
```
`GET /api/research/cpp-status` reports the active mode.

**Optional native L2 core** (needs [Rust](https://rustup.rs) 1.85 or later):
```bash
python -m pip install ./rust/qs_core
python -c "from backend.services import l2_native; print(l2_native.module())"
```
L2 replays then run in it, with the same results. `QS_L2_NATIVE=off` keeps them in Python ([operations](docs/operations.md)).

---

## Production deployment (Docker)

```bash
# 1. RS256 keypair for JWTs (paste both PEMs, \n-escaped, into .env.production)
python -c "
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
k = rsa.generate_private_key(65537, 2048)
print('PRIVATE:', k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()).decode().replace('\n','\\n'))
print('PUBLIC:', k.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode().replace('\n','\\n'))
"

# 2. Production env; every password URL-safe: python -c "import secrets; print(secrets.token_urlsafe(32))"
cp .env.production.example .env.production

# 3. TLS certificates: deploy/tls/fullchain.pem and deploy/tls/privkey.pem

# 4. Least-privilege database roles (once; again only to change a password)
docker compose -f docker-compose.production.yml --env-file .env.production --profile provision run --rm --build provision

# 5. Deploy
docker compose -f docker-compose.production.yml --env-file .env.production up -d --build
```

- **Order matters.** Run `provision` before `up`. Run the other way round, `migrate` cannot log in as `qs_migrator`, so the new API never starts. CI's `deploy-compose` job deploys a fresh install in exactly this order.
- **No superuser at runtime.**
  - The API connects as `qs_app`.
  - Only `postgres` and `provision` receive the superuser password.
  - Every service drops all Linux capabilities.
- **Production refuses the reference PQC backend.** Set `PQC_PROVIDER` and `PQC_PROVIDER_URL` only after integrating a reviewed liboqs/HSM adapter.
- **Upgrades** that add a role need its password in `.env.production` first, then the same two commands, `provision` first. See [docs/operations.md](docs/operations.md#upgrading-a-deployment).

### Hardening checklist

- [ ] Persist `JWT_PRIVATE_KEY` / `JWT_PUBLIC_KEY` (RS256)
- [ ] Persist the server ML-DSA key (`SERVER_DSA_*`). Generate it with `python -m backend.manage generate-server-key`: a 32-byte seed signs through native OpenSSL ML-DSA
- [ ] Set `WEBHOOK_ENCRYPTION_KEY` and `PRIVATE_KEY_ENCRYPTION_KEY` (Fernet), `CSRF_SECRET` and `REFRESH_TOKEN_SECRET`
- [ ] Replace the `reference` PQC backend with a reviewed liboqs/HSM adapter
- [ ] Provision the database roles; never connect the application as the superuser
- [ ] Keep (processes × (`DB_POOL_SIZE` + `DB_MAX_OVERFLOW`)) + 8 for the AI worker below PostgreSQL's `max_connections`
- [ ] Redis with AUTH and AOF persistence; strict `CORS_ORIGINS` and `ALLOWED_HOSTS`, no wildcards
- [ ] Copy the `postgres_backups` volume off the Docker host

---

## Documentation

| Document | Contents |
|---|---|
| [docs/research-lifecycle.md](docs/research-lifecycle.md) | Datasets and providers, holdouts, the strategy language, trials and sweeps, validation, holdout grade, approvals, deployments, shadow sessions |
| [docs/api.md](docs/api.md) | The job model (`202` + `Location`, `Idempotency-Key`, `X-Research-Pipeline`) and every endpoint |
| [docs/operations.md](docs/operations.md) | Configuration reference, PostgreSQL, database roles, the Compose wiring, upgrades, backups, measured capacity |
| [docs/ai-tier.md](docs/ai-tier.md) | The isolated AI tier: arXiv harvest, metadata lookups, hypothesis extraction, strategy-signal proposals, model qualification |
| [SECURITY.md](SECURITY.md) | Threat model, hardening, responsible disclosure |

## Repository structure

```
quantumsentinel-web/
├── backend/
│   ├── main.py                     FastAPI app: routes, middleware, WebSocket stream, shadow scheduler loop, SPA fallback
│   ├── config.py                   Settings from the environment, with production safety checks
│   ├── database.py                 PostgreSQL via SQLAlchemy 2 and psycopg 3; migrations at startup
│   ├── models.py                   ORM models: the 44 tables of schema public
│   ├── schemas.py                  Pydantic v2 request and job schemas
│   ├── db_roles.py                 Least-privilege PostgreSQL roles and their privilege allow-lists
│   ├── manage.py                   Operator CLI: migrations, roles, keys, holdouts, flags, AI jobs, audit-chain and paper-ledger checks
│   ├── worker.py                   Job worker: claims its tier's jobs, runs each in a killable child process
│   ├── crypto/
│   │   ├── pqc.py                  ML-KEM-768, ML-DSA-65, X25519, HKDF-SHA256, backend registry
│   │   └── message_protocol.py     Per-message AEAD for session-encrypted messages
│   ├── migrations/                 Alembic; versions/ holds revisions 0001 to 0040
│   ├── ai/                         The AI tier: no imports from the rest of backend (docs/ai-tier.md)
│   │   ├── worker.py · queue.py · kinds.py · child.py      Worker, job queue, job kinds, job process
│   │   ├── settings.py · flags.py · ledger.py · pacing.py  Settings, feature flags, daily token budget, remote pacing
│   │   ├── harvest.py · oai.py · oai_fetch.py              arXiv OAI-PMH harvest (arxiv_sync)
│   │   ├── enrich.py · metadata_fetch.py                   OpenAlex and Crossref lookups (metadata_sync)
│   │   ├── documents.py                                    Document registry
│   │   ├── extract.py · hypotheses.py                      Hypotheses read out of papers (extract)
│   │   ├── propose.py · proposals.py                       Strategy-signal proposals (propose)
│   │   ├── qualify.py · qualifications.py · benchmark.py   Model qualification gate and benchmark
│   │   ├── models.py                                       Research model adapters (Anthropic, OpenAI-compatible)
│   │   └── selftest.py                                     ai_selftest job
│   └── services/
│       │   Trading, accounts and security
│       ├── auth_service.py         Argon2id, RS256 JWTs, refresh rotation, CSRF, hybrid handshake
│       ├── canary_orders.py        Places the orders a canary's sessions intend
│       ├── close_orders.py         Orders that fill at a later close: what a deployment places
│       ├── order_entry.py          Places an order: checks, signature, cash reservation, paper fill
│       ├── order_security.py       Canonical orders, nonce and idempotency, paper-trading risk gate
│       ├── signing_keys.py         The ML-DSA-65 public keys users enrol to sign orders
│       ├── paper_broker.py         Paper cash ledger, reservations, fills, order sweeper
│       ├── trading_service.py      Market prices and the paper broker's fill rules
│       ├── portfolio_service.py    Positions, P&L, VaR, Sharpe, drawdown
│       ├── live_quotes.py          Live last-trade quote from Yahoo Finance
│       ├── signal_engine.py        SBA signal, RSI, MACD, cached prices
│       ├── security_service.py     Server ML-DSA identity, signed audit hash chain, key rotation
│       ├── integration_service.py  Scoped SDK API keys, HMAC-signed requests, signed webhooks
│       ├── redis_store.py          Shared state in Redis: nonces, kill switches, sessions, refresh tokens
│       │   Datasets and market data
│       ├── dataset_format.py       Dataset tables, their logical hash, file format
│       ├── dataset_store.py        Content-addressed, write-once dataset blobs, verified on read
│       ├── dataset_providers.py    Providers of frozen datasets: Yahoo Finance, Coinbase Exchange, Kraken
│       ├── dataset_registry.py     Append-only dataset_versions; who holds which dataset
│       ├── dataset_holdouts.py     Sealed holdout start per dataset family
│       ├── market_data.py          Research prices from frozen datasets only
│       ├── historical_data.py      Date-aligned price panels
│       ├── market_calendars.py     Which days each market trades and when its session closes
│       ├── bar_checks.py           A provider's daily bars checked against the calendar
│       │   Research jobs
│       ├── research_jobs.py        Job queue: tiers, leases, per-user limit, cancel, results
│       ├── research_tasks.py       The computation each job kind runs
│       ├── research_pipelines.py   Bounded runs of jobs with budgets fixed in advance
│       ├── research_sweeps.py      One strategy over a parameter grid, MinBTL admission
│       ├── research_trials.py      Server-side trial count
│       ├── research_metadata.py    Reproducibility and point-in-time metadata
│       ├── experiment_registry.py  Experiments and ML-DSA signed manifests
│       │   Strategies, validation and deployment
│       ├── strategy_spec.py        Strategy language (DSL v1), version ids, compiler
│       ├── strategy_signals.py     Each built-in strategy's signal
│       ├── strategy_registry.py    Immutable strategy versions, per-user tags
│       ├── trial_matrix.py         Trial matrix
│       ├── validation_stats.py     DSR, PBO, MinBTL, haircut
│       ├── validation_policy.py    Validation policy gates
│       ├── strategy_validation.py  Strategy validation jobs
│       ├── validation_manifest.py  Signed validation manifests (v3)
│       ├── holdout_evaluation.py   One-shot holdout grade, research evaluator only
│       ├── strategy_approvals.py   A person approves a validated version (gate G2)
│       ├── strategy_deployments.py A person deploys an approved version in shadow (gate G3)
│       ├── strategy_mandates.py    What a user signs for a deployment to place orders
│       ├── canary.py               What still keeps a shadow deployment from a canary
│       ├── canary_start.py         Starts a canary: asked for, approved by an operator, signed for (gate G4)
│       ├── shadow_runs.py          Shadow sessions: intended orders, provenance, none placed
│       ├── shadow_scheduler.py     Queues each running deployment's next session as it falls due
│       ├── proposal_acceptance.py  A person accepts a model's proposed signal
│       │   Research engine
│       ├── backtest_service.py · event_simulator.py · execution_model.py   Backtests and the cost model
│       ├── walk_forward.py         Rolling and expanding walk-forward validation
│       ├── alpha_research.py       IC, rank IC, ICIR, decay, quintile returns
│       ├── factor_model.py         Fama-MacBeth regression, Newey-West
│       ├── correlation_engine.py   Ledoit-Wolf shrinkage, PCA denoising
│       ├── portfolio_optimization.py  Mean-variance, turnover-aware MVO, risk parity, frontier
│       ├── regime_detection.py     Two-state HMM, Viterbi
│       ├── stat_tests.py           DSR, bootstrap, permutation, ADF, cointegration
│       ├── neutral_strategies.py   Pairs trading, Kalman filter, OU half-life
│       ├── report_generator.py     Seven-section JSON research report
│       ├── cpp_ext.py · latency_bench.py   C++ kernels with NumPy fallback; latency profiler
│       │   Market microstructure (paper simulation)
│       ├── order_book.py · matching_engine.py · paper_exchange.py   L2 book, queue-aware matching, paper exchange
│       ├── market_microstructure.py · l2_event_replay.py           L2 analytics and replay
│       ├── l2_native.py            Runs the replay in the Rust core when the result is the same
│       └── latency_model.py · execution_analytics.py               Latency presets, shortfall, adverse selection
├── frontend/                       Single-page app, no build step
│   ├── index.html · app.js · styles.css
│   ├── signing.js                  The browser's own ML-DSA-65 key: enrolment, signed orders and canary mandates
│   ├── bg3d.js                     three.js background
│   └── vendor/                     three.js 0.161.0 (MIT)
├── cpp/
│   ├── qs_fast.cpp                 pybind11 kernels: rolling_corr, hmm_forward, backtest_loop
│   └── setup.py · pyproject.toml   Build for MinGW, GCC or Clang
├── rust/qs_core/                   L2 book, matching engine, paper exchange and replay (PyO3)
├── deploy/
│   ├── nginx.conf                  TLS 1.3 reverse proxy, HSTS
│   ├── smokescreen/                The AI tier's egress proxy and its host allow-list
│   └── backup.sh                   Database dump and dataset-blob copy
├── docs/                           research-lifecycle.md · api.md · operations.md · ai-tier.md
├── tests/                          94 test modules run against PostgreSQL, with helpers and fixtures
├── .github/
│   ├── workflows/ci.yml            Tests on Linux, macOS and Windows; compose deploy; bandit, pip-audit, gitleaks, semgrep, trivy
│   └── scripts/                    Compose cutover and smoke checks
├── docker-compose.yml              Development: app + PostgreSQL
├── docker-compose.production.yml   Production: PostgreSQL, Redis, API, workers, evaluator, runtime, AI tier, nginx, backups
├── Dockerfile
├── requirements.txt
├── SECURITY.md · CONTRIBUTING.md · NOTICE · LICENSE
└── README.md
```
| `tests/` | Pytest suite, run against PostgreSQL |

---

## Verification

```bash
# Test suite against PostgreSQL; each test gets its own schema
docker compose up -d postgres
TEST_DATABASE_URL=postgresql+psycopg://quantumsentinel:quantumsentinel@localhost:5432/quantumsentinel_test pytest tests/ -q

python -m compileall -q backend tests          # compile every module
node --check frontend/app.js && node --check frontend/signing.js    # JavaScript syntax
docker compose up --build -d && curl http://localhost:8000/health/ready
```

Every push and pull request runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

| Job | Checks |
|---|---|
| `test` | Full suite on Ubuntu, Windows and macOS × Python 3.12 and 3.13, against PostgreSQL; builds the C++ extension (optional, NumPy fallback) and the native L2 core (required) |
| `deploy-compose` | Deploys `docker-compose.production.yml`, moves it onto the least-privilege roles while the API serves, then checks that roles, secrets, network isolation, dataset volumes, backup and restore hold; also deploys a fresh install |
| `security-bandit` | [Bandit](https://bandit.readthedocs.io/) Python SAST |
| `security-pip-audit` | [pip-audit](https://github.com/pypa/pip-audit): known CVEs in dependencies |
| `security-gitleaks` | [Gitleaks](https://github.com/gitleaks/gitleaks): secrets across the full history |
| `security-semgrep` | [Semgrep](https://semgrep.dev/) `p/python`, `p/security-audit`, `p/owasp-top-ten` |
| `security-trivy` | [Trivy](https://aquasecurity.github.io/trivy/) scan of the Docker image |

---

## Contributing

A contribution is accepted only on the contributor terms in [CONTRIBUTING.md](CONTRIBUTING.md):
- you assign its copyright to the copyright holder, or, where an assignment cannot take effect, grant a licence that lets the copyright holder license it on any terms;
- every commit is signed off with `git commit -s`.

- **Branch** from `main` and open the pull request against `main`. Explain what changed, why, and the trade-offs.
- **Test.** New behaviour needs a test that fails without the change. Run `pytest tests/ -q` against PostgreSQL before pushing; CI is the source of truth.
- **API changes.** Every new endpoint validates its input with a Pydantic schema in `backend/schemas.py`. Research results are plain JSON types, never raw NumPy values. A breaking change to an existing contract needs a deprecation path in the PR description.
- **Cryptographic changes.** New dependencies need justification against the threat model in [SECURITY.md](SECURITY.md).
- **Security issues.** Never in a public issue: follow [SECURITY.md](SECURITY.md).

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
