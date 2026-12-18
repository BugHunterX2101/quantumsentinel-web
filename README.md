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

> **Safety boundary:** QuantumSentinel is paper-trading and research software. It is not a live brokerage, custodian, financial adviser or production-certified cryptographic service. Shadow deployments record the orders a strategy would place and place none. Never connect production financial credentials without completing the hardening steps in [SECURITY.md](SECURITY.md).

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
  - Each session records where its closes came from. Crypto closes are checked against Coinbase, and a session is labelled `single_source` unless every close is confirmed.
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
  - Server-side cash ledger with atomic reservations, starting at `PAPER_INITIAL_CASH` (default 100,000).
  - Fills at the live Yahoo Finance price. An order with no current price is rejected.
  - Resting orders are swept every `ORDER_SWEEP_INTERVAL_SECONDS` (default 5).
- **Orders:**
  - market, limit, stop and stop-limit;
  - time in force: `day`, `gtc`, `ioc`.
- **Risk gate:**
  - global, per-user and per-asset kill switches, kept in Redis;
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
  - Production orders carry a canonical `QS-ORDER-V1` payload, the client's ML-DSA-65 signature, an `order_id`, a timestamp, an expiry, a nonce and an `Idempotency-Key`.
  - A reused nonce is rejected. A reused key returns the first result for the same payload and is rejected for a changed one.
  - Development uses visibly labelled server attestation instead.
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

## Repository map

| Path | Contents |
|---|---|
| `backend/main.py` | FastAPI app: routes, middleware, WebSocket stream, SPA fallback |
| `backend/services/` | Trading, research, dataset, validation, holdout, approval, deployment and shadow services |
| `backend/crypto/pqc.py` | ML-KEM-768, ML-DSA-65, X25519, HKDF, provider registry |
| `backend/worker.py` | Job worker: claims its tier's jobs and runs them in a spawned child process, killed on timeout or cancel and recycled every 50 jobs |
| `backend/ai/` | The AI tier (no imports from the rest of `backend`) |
| `backend/db_roles.py` | Database roles and their privilege allow-lists |
| `backend/manage.py` | Operator CLI: migrations, roles, keys, holdouts, AI jobs |
| `backend/migrations/` | Alembic revisions |
| `cpp/` | pybind11 kernels (`qs_fast.cpp`) |
| `frontend/` | Vanilla JS single-page app, no build step |
| `deploy/` | nginx (TLS 1.3, HSTS), smokescreen, backup script |
| `tests/` | Pytest suite, run against PostgreSQL |

---

## Verification

```bash
# Test suite against PostgreSQL; each test gets its own schema
docker compose up -d postgres
TEST_DATABASE_URL=postgresql+psycopg://quantumsentinel:quantumsentinel@localhost:5432/quantumsentinel_test pytest tests/ -q

python -m compileall -q backend tests          # compile every module
node --check frontend/app.js                    # JavaScript syntax
docker compose up --build -d && curl http://localhost:8000/health/ready
```

Every push and pull request runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

| Job | Checks |
|---|---|
| `test` | Full suite on Ubuntu, Windows and macOS × Python 3.12 and 3.13, against PostgreSQL; builds the C++ extension (optional, NumPy fallback) |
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
