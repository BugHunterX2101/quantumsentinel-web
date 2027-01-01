# Operations

Configuration, PostgreSQL, database roles, the production Compose wiring, upgrades, backups and measured capacity. Defaults and startup checks live in [`backend/config.py`](../backend/config.py); every setting read through `_setting` may also be given as a file named by `<NAME>_FILE`.

## Configuration

### Process and secrets

| Variable | Default | Notes |
|---|---|---|
| `ENVIRONMENT` | `development` | `production` turns on the startup checks below, `Secure` cookies and mandatory order signatures |
| `QS_PROCESS_ROLE` | `api` | `api`, `research-worker`, `research-evaluator`, `strategy-runtime` or `research-job`. Decides which secrets are required and which job kinds a worker claims. `ai-worker` and `ai-job` are refused: `config.py` will not load under them ([AI tier](ai-tier.md)) |
| `DATABASE_URL` | the `docker-compose.yml` dev database | PostgreSQL only (`postgresql+psycopg://`, `postgresql://`, `postgres://`); anything else is refused at startup |
| `JWT_PRIVATE_KEY`, `JWT_PUBLIC_KEY` | — | RS256 PEMs, `\n`-escaped. Required for the API in production |
| `CSRF_SECRET` | random per process | Signs CSRF tokens and keys experiment-manifest HMACs; all API processes must share it. Required in production |
| `REFRESH_TOKEN_SECRET` | random per process | Required in production |
| `WEBHOOK_ENCRYPTION_KEY` | — | Fernet key for webhook secrets at rest. Required for the API in production |
| `PRIVATE_KEY_ENCRYPTION_KEY` | — | Fernet key for users' ML-DSA private keys. Required for the API in production; without it an ephemeral key is generated and earlier keys become unreadable |
| `SERVER_DSA_PRIVATE_KEY`, `SERVER_DSA_PUBLIC_KEY`, `SERVER_DSA_CREATED_AT` | — | The server's ML-DSA-65 signing identity. Required in production for every role except `research-job`. Generate with `python -m backend.manage generate-server-key` |
| `TRUSTED_SERVER_DSA_FINGERPRINT` | unset | When set, the API and every worker refuse to start if the signing key's SHA-256 fingerprint differs |
| `PQC_PROVIDER`, `PQC_PROVIDER_URL` | `reference`, unset | Production refuses `reference`; point these at a reviewed liboqs/HSM adapter |
| `REDIS_URL` | unset | Rate limits, nonces, kill switches, WebSocket counts across processes. Required for the API in production |
| `CORS_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | No `*` in production |
| `ALLOWED_HOSTS` | `localhost,127.0.0.1,testserver` | |
| `QS_CODE_COMMIT` | unset | Build commit, recorded in validation manifests (Dockerfile build argument) |

### Sessions

| Variable | Default | Notes |
|---|---|---|
| `JWT_EXPIRE_SECONDS` | `900` | Access-token lifetime |
| `JWT_ISSUER`, `JWT_AUDIENCE` | `quantumsentinel`, `quantumsentinel-api` | |
| `REFRESH_TOKEN_SECONDS` | `86400` | Sliding window each rotation grants |
| `REFRESH_ABSOLUTE_SESSION_SECONDS` | `2592000` (30 days) | Hard cap on a refresh family, however often it rotates |
| `COOKIE_DOMAIN` | unset | Browser infers from the origin |
| `COOKIE_SAMESITE` | `strict` | |

### Trading

| Variable | Default | Notes |
|---|---|---|
| `PAPER_INITIAL_CASH` | `100000` | Starting cash of every paper account, in US dollars; clients cannot choose it |
| `PAPER_MAX_POSITION_FRACTION` | `0.05` | Per-asset cap as a fraction of equity |
| `PAPER_FX_SPREAD` | `0.0003` | What converting paper cash costs on top of the exchange rate, as a fraction (0.03%), for every account that has not set its own |
| `CANARY_SELF_APPROVAL` | `false` | `true` lets a user start a canary 24 hours after asking for it, without another person's approval, as long as no other user is an operator |
| `ORDER_SWEEPER_ENABLED`, `ORDER_SWEEP_INTERVAL_SECONDS` | `true`, `5` | Background fills of resting orders, and the release of orders a crash left half placed; reads never fill |
| `MAX_QUOTE_AGE_SECONDS` | `1200` | An order executes only against a quote whose last trade (exchange timestamp) is at most this old: admits ~15-minute-delayed feeds, excludes a closed market's last close |

### Research and shadow sessions

| Variable | Default | Notes |
|---|---|---|
| `RESEARCH_WORKER_MODE` | `embedded` | `embedded`: each API process runs one worker subprocess. `external`: start workers with `python -m backend.worker`. `off`: nothing runs jobs |
| `QS_L2_NATIVE` | `auto` | L2 replays run in the native core (`rust/qs_core`) when it is installed and reproduces the run exactly, else in Python with the same result. `off`: always Python. `require`: an error if the core is missing, fails, or was not verified against this version of the Python code |
| `RESEARCH_JOB_TIMEOUT_SECONDS` | `900` | Hard limit; the job's process is killed |
| `RESEARCH_JOB_LEASE_SECONDS` | `60` | A job whose worker stops renewing it returns to the queue |
| `RESEARCH_JOB_MAX_ATTEMPTS` | `2` | Runs before a job lost mid-run is marked failed |
| `RESEARCH_MAX_ACTIVE_JOBS_PER_USER` | `3` | Queued + running per user, shadow sessions excluded |
| `RESEARCH_PIPELINE_DAILY_JOBS` | `100` | Pipeline jobs per user per UTC day; `0` refuses all |
| `RESEARCH_JOB_RETENTION_DAYS` | `7` | Finished jobs and results are then deleted |
| `RESEARCH_WORKER_POLL_SECONDS` | `1` | Idle poll interval |
| `DATASET_ROOT` | `data/datasets` (Docker image: `/data/datasets`) | Dataset blob store |
| `SHADOW_SCHEDULER_ENABLED` | `true` | Each API process ticks the shadow scheduler (an advisory lock lets one queue at a time). Set `false` where no `strategy-runtime` worker runs |
| `SHADOW_SCHEDULE_INTERVAL_SECONDS` | `300` | Scheduler tick |
| `SHADOW_RETRY_PAUSE_SECONDS` | `1800` | Wait before re-queueing a session refused for now or cancelled; one refused with `422` never is |

### PostgreSQL connections and roles

| Variable | Default | Notes |
|---|---|---|
| `DB_POOL_SIZE` | `20` | Connections each process keeps open |
| `DB_MAX_OVERFLOW` | `0` | Burst connections, closed on return |
| `DB_POOL_TIMEOUT_SECONDS` | `10` | Wait for a connection before `503` |
| `DB_STATEMENT_TIMEOUT_MS` | `30000` | Per statement, server-side |
| `DB_LOCK_TIMEOUT_MS` | `10000` | Per lock wait, server-side |
| `DB_IDLE_IN_TRANSACTION_TIMEOUT_MS` | `60000` | Ends sessions idle inside a transaction |
| `DB_MIGRATE_ON_STARTUP` | `true` | API processes migrate at startup under a database lock; `false`: run `python -m backend.manage migrate` as a release step |
| `DB_APP_PASSWORD`, `DB_RESEARCH_WORKER_PASSWORD`, `DB_EVALUATOR_PASSWORD`, `DB_RUNTIME_PASSWORD`, `DB_AI_WORKER_PASSWORD`, `DB_MIGRATOR_PASSWORD`, `DB_BACKUP_PASSWORD` | — | Read by `provision-roles` for `qs_app`, `qs_research_worker`, `qs_evaluator`, `qs_runtime`, `qs_ai_worker`, `qs_migrator`, `qs_backup`. Required to create a role; given for an existing one, its password changes. Production Compose builds each service's `DATABASE_URL` from them, so they must be URL-safe |

## PostgreSQL

PostgreSQL 16+ is the only supported database.

- **Migrations.** Alembic, [`backend/migrations`](../backend/migrations). Each API process applies pending revisions at startup, serialised by a database lock and atomic through transactional DDL. Workers wait until the schema reaches their code's revision.
- **From SQLite** (releases before 1.3): `python -m backend.manage import-sqlite path/to/quantumsentinel.db` copies every row into an empty PostgreSQL database in one transaction, verifying row counts and the audit hash chain before commit. It refuses a non-empty database.
- **Duplicate positions** (upgrades from earlier releases): concurrent fills could leave several `positions` rows per asset. Fills now rebuild positions in their own transaction; `python -m backend.manage repair-positions` fixes every user at once and is safe under live order traffic.
- **Paper ledger.**
  - `paper_balances` holds each account's cash per currency, and `paper_entries` every movement of it, append-only. `fx_sheets`, append-only too, keeps the exchange rates of each conversion.
  - `python -m backend.manage verify-paper-ledger` compares the two and exits 1 if a balance differs.
  - Migration `0033` moves the cash out of `paper_accounts`. An API process of an earlier release that is still running then answers trading and account requests with an error until it is replaced; no cash is lost.
  - Migration `0034` records the currency of every trade. Trades from before it were booked in US dollars whatever their price was counted in, and stay so: those shares are valued and sold at that number. A resting buy among them is turned down once its asset is quoted in another currency. An API process of an earlier release that is still running can then place no order, fill none and cancel no resting buy until it is replaced; no cash moves. The migration can be undone until an account has used another currency.
  - Migration `0035` adds each account's settings and conversions made by hand. An API process of an earlier release that is still running goes on working, but values accounts and converts as if nothing had been set. The migration can be undone until an account has settings of its own or has made a conversion.
- **Audit chain.**
  - `GET /api/security/audit-chain` checks only links added since that process last verified: under 1 s at 1M links on the laptop below.
  - A process's first check, and any check after a failure, verifies every link.
  - A full check verifies one ML-DSA signature per link, about 11 s per 50,000 links, and is the only check that sees rows edited behind the newest verified link.
  - Schedule `python -m backend.manage verify-audit-chain` (exit 1 on any failure), or call the API with `?full=true`.
- **Holdouts.** `set-holdout`, `holdouts` and `final-evaluate`: see [Sealed holdouts](research-lifecycle.md#3-sealed-holdouts) and [One-shot holdout grade](research-lifecycle.md#7-one-shot-holdout-grade).
- **Connection budget.** Keep Σ processes × (`DB_POOL_SIZE` + `DB_MAX_OVERFLOW`), plus the AI worker's 8, below `max_connections` (100 by default, 3 reserved for superusers). Production Compose: 2 API processes × 20 + research worker 20 + evaluator 20 + strategy runtime 5 (one connection at a time in its loop) + AI worker 8 = **93**.
- **Large tables.** Migration `0002` creates its indexes `IF NOT EXISTS`; on a large `trades` or `audit_logs`, build them first with `CREATE INDEX CONCURRENTLY` under the same names.
- **Poolers.** Sessions are configured at connect time (UTC, timeouts) and the order sweeper holds a session-level advisory lock, so PgBouncer must use **session** pooling.

## Database roles

The image's superuser bypasses every grant, RLS policy and trigger, and can run `COPY ... TO PROGRAM` on the database host. [`backend/db_roles.py`](../backend/db_roles.py) defines eight roles instead, all `NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS`:

| Role | Login | Reach |
|---|---|---|
| `qs_owner` | No | Owns the schema and every object |
| `qs_migrator` | Yes | Nothing of its own; migrations run after `SET LOCAL ROLE qs_owner`, so `qs_owner` owns what they create |
| `qs_app` | Yes | The API: exactly `APP_TABLE_PRIVILEGES` (`SELECT` only on `alembic_version`). No DDL, `TRUNCATE`, role, ownership or trigger changes |
| `qs_research_worker` | Yes | `WORKER_TABLE_PRIVILEGES`: job queue, research results, server signing key, backtest history (insert only), audit trail (read + append). Nothing on users, accounts, orders, positions, API keys, user keys, refresh tokens or webhooks |
| `qs_evaluator` | Yes | `EVALUATOR_TABLE_PRIVILEGES`: claims and finishes its own jobs (cannot queue or delete), heartbeat, signing key, audit trail; reads the verdict, manifest, evaluation, version and holdout start. **Sole writer** of `holdout_attempts` and `holdout_evaluations`. No user, account, order or key table |
| `qs_runtime` | Yes | `RUNTIME_TABLE_PRIVILEGES`: claims and finishes its own jobs, heartbeat, signing key, audit trail; reads deployments and versions; registers its snapshots (`dataset_versions`, `user_datasets`); reads and appends shadow sessions and orders, which no role can change. **No privilege on any trading table** (`trades`, `positions`, `paper_accounts`, `paper_balances`, `paper_entries`, `order_security_records`), so the database refuses any order it might place; none on holdout, user, key, approval or research tables |
| `qs_ai_worker` | Yes | `AI_WORKER_TABLE_PRIVILEGES` in the `ai` schema only; not even `USAGE` on `public`. Connection limit 8; role-level statement 30 s, lock 10 s, idle-in-transaction 60 s |
| `qs_backup` | Yes | `pg_read_all_data`, for `pg_dump` |

- **AI schema.** `ai` sits beside `public`, owned by `qs_owner`. Only `qs_app` and `qs_ai_worker` hold `USAGE`. `qs_app` holds `APP_AI_TABLE_PRIVILEGES`: set flags, queue AI jobs, read documents and cursors; never claim or finish a job or write a document or cursor.
- **No routines.** No login role may execute a routine of either schema.
- **Allow-lists.** A table missing from `APP_TABLE_PRIVILEGES` gets no privilege and the test suite fails until it is listed; a table missing from the worker, evaluator or runtime map is out of that role's reach.
- **Tested per role.** Every research job kind runs through a worker connected as `qs_research_worker`, a holdout grade as `qs_evaluator`, a shadow session as `qs_runtime`; every other table and privileged statement is checked to be refused.
- **Re-granted** after every migration that changes the schema revision.

### Moving a deployment onto the roles

1. As the superuser, with all seven `DB_*_PASSWORD` variables set: `python -m backend.manage provision-roles`.
   - Migrates to the latest revision first, then creates the roles and hands over both schemas in one transaction.
   - Sends only SCRAM-SHA-256 verifiers, so no password reaches the server logs.
   - Safe under live traffic: it takes every table lock in one `LOCK ... NOWAIT` (one-at-a-time ownership changes deadlocked with order traffic in a rehearsal), backs off and retries if any table is busy, and exits 1 unchanged after 10 s.
   - Idempotent: a second run takes no table locks, and restores intended attributes, memberships, ownership and grants, removing anything extra.
2. Point the API's and workers' `DATABASE_URL` at `qs_app`. With `DB_MIGRATE_ON_STARTUP=true` they start while the schema is current and refuse while a migration is pending.
3. Run each release's migrations as `qs_migrator`: `DATABASE_URL=<qs_migrator URL> python -m backend.manage migrate`.
4. Back up as `qs_backup` (`pg_dump -U qs_backup`). The dump records `qs_owner` as owner: create the roles before restoring, or use `--no-owner`. Back up `DATASET_ROOT` blobs too, after each dump ([Backups](#backups)).

### Production Compose wiring

| Service | Role | Networks | Limits | Notes |
|---|---|---|---|---|
| `quantumsentinel` (API) | `qs_app` | `data`, `edge` | 1.5 CPU, 2 GB | `RESEARCH_WORKER_MODE=external`; `WEB_CONCURRENCY` gunicorn workers (default 2) |
| `research-worker` | `qs_research_worker` | `data`, `edge` | 1 CPU, 1 GB | Only its DB URL and the signing key; the API's other secrets (and `*_FILE` forms) blanked; job processes get no secret. Scale with `--scale research-worker=N` |
| `research-evaluator` | `qs_evaluator` | `data` only (no internet) | 1 CPU, 1 GB | Holdout grades only; `datasets` volume read-only |
| `strategy-runtime` | `qs_runtime` | `data`, `edge` | 1 CPU, 1 GB | Shadow sessions only; `datasets` read-write for its snapshots; `DB_POOL_SIZE=5` |
| `ai-worker` | `qs_ai_worker` | `ai_db`, `ai_egress` | 1 CPU, 1.5 GB | No env file: its DB URL, process role and proxy only |
| `smokescreen` | — | `ai_egress`, `ai_out` | 0.5 CPU, 256 MB | The AI tier's only route out ([AI tier](ai-tier.md#isolation)) |
| `migrate` | `qs_migrator` | `data` | | One-off; API, workers, evaluator and runtime start only after it succeeds |
| `backup` | `qs_backup` | `data` | | Profile `backup`; every 6 h ([Backups](#backups)) |
| `provision` | superuser | `data` | | Profile `provision`; runs `provision-roles` |

- **Superuser password** reaches only `postgres` and `provision`. Every service that loads `.env.production` blanks every database password variable.
- **`data` has no route out:** `postgres`, `redis` and the evaluator cannot reach the internet; nginx (only on `edge`) cannot resolve `postgres`.
- **AI isolation:** the AI worker shares no network with the API, redis, nginx or research services. `ai_db` and `ai_egress` have no route out; only smokescreen joins `ai_out`.
- **Capabilities:** every service drops all Linux capabilities; `postgres` and `redis` therefore run as their images' unprivileged users.

## Upgrading a deployment

Any release that adds a role: add its password to `.env.production`, then run, **in this order**:

```bash
docker compose -f docker-compose.production.yml --env-file .env.production --profile provision run --rm provision
docker compose -f docker-compose.production.yml --env-file .env.production up -d
```

- `provision` runs while the API keeps serving; `up` replaces the API container (back in about 18 s in CI).
- **`up` before `provision`** takes the API down: `migrate` fails with `password authentication failed for user "qs_migrator"`, so the new API never starts. Running the two commands in order restores it (19 s in CI).
- **Without the new variable** Compose refuses to start. **With it but before `provision`**, the new service retries its login every 2 s (`database not reachable yet`) and its jobs wait in the queue.

| Upgrade | Password | What waits until `provision` | Migration notes |
|---|---|---|---|
| `qs_research_worker` | `DB_RESEARCH_WORKER_PASSWORD` | Research jobs | `0011` adds the append-only holdout tables: `qs_app` reads both, `qs_research_worker` reads attempts (counted as trials), only `qs_evaluator` writes |
| `qs_evaluator` | `DB_EVALUATOR_PASSWORD` | Holdout grades only | `0010` records each worker's role, so a job's status counts only workers that can run it |
| AI tier (`0012`) | `DB_AI_WORKER_PASSWORD` | — | `qs_owner` may not create schemas, so `provision` creates `ai` and `qs_ai_worker`; `up` first stops `migrate` with `schema ai does not exist and qs_owner may not create it` |
| `qs_runtime` | `DB_RUNTIME_PASSWORD` | Shadow sessions only | — |

## CI: `deploy-compose`

Runs on every push. It deploys the stack with Docker, writes data as the superuser, provisions while the API runs, brings the stack up again and checks:

- only `qs_app`, `qs_research_worker`, `qs_evaluator` and `qs_runtime` sessions reach the database, and no runtime service or `migrate` holds the superuser password;
- earlier data is intact; research jobs run in `research-worker`, none in the evaluator or runtime, whose heartbeats record their roles;
- worker, evaluator and runtime hold none of the API's secrets; a live job process has no database URL or key in its environment;
- nginx cannot resolve `postgres`; neither `postgres` nor the evaluator reaches the internet, while the API, worker and runtime do;
- the evaluator reads a blob the worker stored but cannot write the volume; the runtime reads and writes it;
- the backup is a full dump made as `qs_backup` and holds a stored blob that verifies against its hash, but not a blob still being written;
- after the `datasets` volume is deleted, `restore-datasets` brings the blob back and the worker can write every restored directory;
- API, worker, evaluator and runtime restart as their own roles.

It also deploys a fresh install (`provision`, then `up`), starting `backup` before the worker, and checks the worker can still store a blob.

## Backups

[`deploy/backup.sh`](../deploy/backup.sh), every `BACKUP_INTERVAL` seconds (default 21600, 6 h):

```bash
docker compose -f docker-compose.production.yml --env-file .env.production --profile backup up -d backup
```

- **Pass:** `pg_dump` as `qs_backup` into the `postgres_backups` volume (`quantumsentinel-<UTC time>.dump`), then copy each dataset blob the backup lacks into `datasets/`. A copy takes the blob's name only after its SHA-256 matches.
- **Retention:** dumps older than `RETENTION_DAYS` (default 7) are deleted after a new dump succeeds. Blobs are never deleted.
- **Why the order:** a dataset is registered only after its blob is stored and read back, and nothing deletes blobs, so blobs copied after a dump cover every blob it references. Every dump restores with the current `datasets/` backup.
- **In-flight blobs:** the worker writes `.tmp-*` files only it can read and then renames them; a pass skips them. The service mounts `datasets` read-only.
- **Failure:** a pass logs `backup failed` and retries next interval.
- **Off-host copies** of `postgres_backups` are the operator's job: both volumes live on the Docker host.

**Restore:**

1. `pg_restore` any dump: create the roles first, or use `--no-owner`.
2. Bring the blobs back (copies only what is missing, verifies each, never replaces; runs as the image's `app` user with no network):
   ```bash
   docker compose -f docker-compose.production.yml --env-file .env.production --profile restore run --rm restore-datasets
   ```
3. `up -d`.

## Measured capacity

One run of 1,000,000 requests from 1,000 users (portfolio, orders, watchlist, jobs, audit log, settings) against 4 API processes and PostgreSQL 16 holding 1M trades and 1M audit events, all on one 8-core Windows laptop with the load generator:

| Requests | Succeeded | Throughput | p50 | p90 | p99 | Peak DB connections |
|---|---|---|---|---|---|---|
| 1,000,000 | 99.9963% | 514/s | 101 ms | 158 ms | 257 ms | 76 of 100 |

- **The 37 failures:** 13 server-side 5xx, all traced to Windows socket-buffer exhaustion (`WinError 10055`) in the first minutes; 24 client-side connection errors or timeouts. The server logged no other error. The production image runs on Linux.
- **Audited writes** (logins, orders, fills) are bounded by the single hash chain: each event is ML-DSA-signed and the checkpoint is signed under a lock shared by every process.
  - With a seed key from `generate-server-key` (native OpenSSL ML-DSA): about **115 audited writes/s** with 8 concurrent writers. A deployment-wide ceiling, not per process; the checkpoint signature (~2 ms) and PostgreSQL round trips dominate.
  - A 4032-byte expanded key from earlier releases signs through the pure-Python reference: **4.3/s** on the same test. Replace it with a seed key; old entries stay verifiable.

## Research isolation

- In production Compose, research jobs run only in `research-worker`; the web container runs none.
- Outside it, each API process (each gunicorn worker) starts its own worker subprocess.
- Either way, [`tests/test_research_boundary.py`](../tests/test_research_boundary.py) follows every import, including those inside functions, from the worker and each job kind's target, and fails if any path reaches the API, the operator CLI, authentication, trading, the paper broker, portfolios, integrations or Redis.
