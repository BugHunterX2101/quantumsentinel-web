# API reference

Every route the FastAPI app serves, grouped by area. The interactive schema is at `/docs` (Swagger UI) and `/redoc`; the source is [`backend/main.py`](../backend/main.py).

## Authentication

| Auth | What the request carries | Enforced by |
|---|---|---|
| **User** | The `qs_access` HttpOnly cookie, or `Authorization: Bearer <access JWT>` (RS256, `JWT_EXPIRE_SECONDS`, default 900). The cookie wins when both are sent. A cookie-authenticated `POST`/`PUT`/`PATCH`/`DELETE` also needs this session's `X-CSRF-Token` header; the `qs_csrf` cookie alone is refused (`403`) | `get_current_user` |
| **Session** | A browser session only: the cookie plus `X-CSRF-Token`. A valid bearer token or API key is refused (`401`), so a script holding a credential cannot take the action. A script driving the user's own browser still passes | `get_session_user` |
| **Operator** | **User**, and `users.role` is `admin` or `risk_admin` (set with `python -m backend.manage set-role`; never derived from the email). Otherwise `403` | `_is_admin` |
| **API key** | `X-QS-API-KEY: <key>`, or an HMAC-signed request: `X-QS-Key-ID`, `X-QS-Timestamp` (within ±30 s), `X-QS-Nonce` (single use) and `X-QS-Signature` = hex HMAC-SHA256, keyed with the key's HMAC secret, of `f"{METHOD}\|\|{path}\|\|{timestamp}\|\|{nonce}\|\|{sha256_hex(body)}"` (literal `\|\|`; `path` without the query string; `timestamp` in integer Unix seconds). Keys carry `read` and/or `trade` scope | `require_api_scope` |
| **Public** | Nothing | — |

- Login returns `{"token_type": "cookie", "expires_in", "csrf_token", "user"}`; the JWT itself is set only as the `qs_access` HttpOnly cookie.
- `POST /api/auth/refresh` rotates the refresh token (the `qs_refresh` cookie, scoped to `/api/auth/`). Replaying a used refresh token revokes its whole family.
- The WebSocket authenticates from the `qs_access` cookie only (never a subprotocol token) and checks `Origin`.

## Research jobs

Research never runs in the request. Every route marked **job** below validates its input, queues a job and answers **`202 Accepted`** with the job and `Location: /api/research/jobs/{job_id}`.

- **Poll** `GET /api/research/jobs/{job_id}` until `status` is `succeeded` (`result` is set), `failed` (`error` holds `status_code` and `detail`) or `cancelled`.
- **Invalid input** is refused at once (`400`/`422`) and queues nothing.
- **Limit:** `RESEARCH_MAX_ACTIVE_JOBS_PER_USER` (default 3) queued or running jobs per user; one more is `429`. Shadow sessions, which only the scheduler queues, do not count.
- **Visibility:** a job and its result are visible only to the user who queued it.
- **Retention:** finished jobs are deleted after `RESEARCH_JOB_RETENTION_DAYS` (default 7).
- **Cancel:** `POST /api/research/jobs/{job_id}/cancel` dequeues a queued job or kills a running job's process.

### `Idempotency-Key`

- 8 to 128 characters of `A-Z a-z 0-9 _ -`; anything else is `400`.
- The same request (same endpoint, same JSON body) under the same key returns the first job, whatever its status, and spends nothing.
- A different request under a used key is `409`.
- A key is freed when its job is deleted after `RESEARCH_JOB_RETENTION_DAYS`.
- Exception: when the answer is a job an identical request already queued (a dataset snapshot, or an experiment's run or validation, still queued or running), that job keeps its own key. Once it finishes, a retry under the new key queues a new job.

### `X-Research-Pipeline`

- Names a research pipeline (a budget fixed in advance, `max_jobs` 1 to 10,000); the job spends one place of it.
- A job spends its place whatever becomes of it: failed, cancelled and deleted jobs still count.
- A closed or spent pipeline is `409`; someone else's pipeline is `404`.
- Across all pipelines, a user may queue `RESEARCH_PIPELINE_DAILY_JOBS` (default 100) pipeline jobs per UTC day; one more is `429`.
- Why: bounding a search before it runs keeps the trial count, and so the Deflated Sharpe discount, honest. See [Trials, pipelines and sweeps](research-lifecycle.md#5-trials-pipelines-and-sweeps).

## Research engine

All **User**, all **job**.

| Method | Endpoint | Computes |
|---|---|---|
| `POST` | `/api/research/backtest` | Event-driven backtest with commission, spread, slippage and execution delay |
| `POST` | `/api/research/event-backtest` | Event-driven backtest with leverage and short-borrow accounting |
| `POST` | `/api/research/walk-forward` | Rolling or expanding out-of-sample folds, per-fold Sharpe, degradation flag |
| `POST` | `/api/research/alpha` | IC, rank IC, ICIR, hit rate, IC decay, quantile returns |
| `POST` | `/api/research/factor-model` | Fama-MacBeth regression with Newey-West t-statistics |
| `POST` | `/api/research/correlation` | Ledoit-Wolf / OAS shrinkage and PCA-denoised correlation |
| `POST` | `/api/research/optimize` | Mean-variance, turnover-aware MVO, risk parity, minimum variance, efficient frontier |
| `POST` | `/api/research/regime` | 2-state Gaussian HMM, Viterbi path, volatility and trend regimes |
| `POST` | `/api/research/stat-test` | Newey-West and OLS t-tests, bootstrap Sharpe CI (`n_bootstrap`), sign-flip permutation p-value (`n_permutations`), Ljung-Box, Deflated Sharpe; on `returns` (5 to 10,000 finite values) or a stored backtest's returns |
| `POST` | `/api/research/pairs-trading` | Engle-Granger cointegration (residual ADF), Kalman hedge ratio, z-score signal |
| `POST` | `/api/research/neutral-strategy` | Dollar-neutral long/short portfolio |
| `POST` | `/api/research/latency-benchmark` | Per-stage p50/p99 latency, C++ vs Python speedup |
| `POST` | `/api/research/report` | The 7-section report (keys below) |
| `GET` | `/api/research/cpp-status` | C++ extension load status, kernel names, active mode (not a job) |

**Report sections:** `executive_summary` · `walk_forward_table` · `factor_premia_table` · `regime_statistics` · `statistical_validation` · `risk_decomposition` · `efficient_frontier`.

## Datasets, strategies and validation

Lifecycle and rules: [research-lifecycle.md](research-lifecycle.md).

| Method | Endpoint | Auth | Notes |
|---|---|---|---|
| `POST` | `/api/research/datasets` | User · **job** | Snapshot daily bars (`symbols`, `start`, `end` exclusive) as frozen, content-addressed datasets, one per family |
| `GET` | `/api/research/datasets` | User | The caller's datasets: identity, licence, coverage, blob hashes (`?limit=` ≤ 200) |
| `GET` | `/api/research/datasets/{dataset_id}` | User | One dataset |
| `POST` | `/api/research/strategies` | User | Register a strategy spec as a version (`201`); the same spec returns the same version |
| `GET` | `/api/research/strategies` | User | The caller's versions |
| `GET` | `/api/research/strategies/{ref}` | User | One version, by id or tag |
| `POST` | `/api/research/strategies/{version_id}/tags` | User | Tag a version; `409` if the tag names another version |
| `POST` | `/api/research/strategy-backtest` | User · **job** | Backtest a version on frozen datasets; a tag is resolved at queue time; counts as a trial |
| `POST` | `/api/research/validation-matrix` | User · **job** | Trial matrix of an evaluation: every version evaluated in its family re-runs on its own datasets, period and capital (T sessions × N trials); the candidate's re-run must reproduce its evaluation (`409`); records no trial |
| `POST` | `/api/research/strategy-validation` | User · **job** | Build the matrix and judge the candidate against the validation policy: a pre-holdout verdict with every gate's figures and a signed manifest; records no trial |
| `GET` | `/api/research/strategy-validations` | User | The caller's verdicts |
| `GET` | `/api/research/strategy-validations/{job_id}` | User | One verdict |
| `GET` | `/api/research/strategy-validations/{job_id}/manifest` | User | The signed manifest; the signature is verified and names the verdict |
| `GET` | `/api/research/strategy-validations/{job_id}/matrix` | User | The verdict's trial matrix |
| `GET` | `/api/research/holdout-evaluations` | User | The caller's holdout attempts and whether each graded one passed; no holdout figure (`?limit=` ≤ 100) |

## Pipelines, sweeps and AI proposals

| Method | Endpoint | Auth | Notes |
|---|---|---|---|
| `POST` | `/api/research/pipelines` | User | Open a pipeline: `name`, `max_jobs` (`201`) |
| `GET` | `/api/research/pipelines` | User | The caller's pipelines, with jobs queued and remaining |
| `GET` | `/api/research/pipelines/{pipeline_id}` | User | One pipeline and its kept jobs |
| `POST` | `/api/research/pipelines/{pipeline_id}/close` | User | Queue no more jobs; queued jobs still run |
| `POST` | `/api/research/pipelines/{pipeline_id}/sweeps` | User | Sweep a version over a parameter grid (`201`, `Location: /api/research/sweeps/{sweep_id}`); `409` past the MinBTL bound or the budget, `429` past the daily cap; an `X-Research-Pipeline` header must name the same pipeline (`422`) |
| `GET` | `/api/research/sweeps/{sweep_id}` | User | MinBTL bound and each candidate with its job and result |
| `POST` | `/api/research/sweeps/{sweep_id}/advance` | User | Queue the next candidates the active-job limit allows; call until `n_unqueued` is 0 |
| `GET` | `/api/research/proposals` | User | Model-proposed signals with hypothesis and paper (`?status=`, default `proposed`; `?all=true`; `?before=<created_at>`; `?limit=` ≤ 200) |
| `GET` | `/api/research/proposals/{proposal_id}` | User | One proposal |
| `POST` | `/api/research/proposals/{proposal_id}/accept` | **Session** | Accept with the caller's universe, sizing, costs, leverage and risk limits (`201`; `200` for the same choice again; a spec the DSL refuses is `422` and counts as a trial). See [Accepting an AI proposal](research-lifecycle.md#accepting-an-ai-proposal) |

Rationale, statement and quote fields of a proposal are model output: render them as text, never as markup.

## Approval and deployment

| Method | Endpoint | Auth | Notes |
|---|---|---|---|
| `POST` | `/api/research/strategy-approvals` | **Session** | `{"holdout_evaluation": <job id>}` approves the version a passing grade names (`201`; `200` for the approval in force on the same grade; `409` if the evidence does not allow it or another approval is in force) |
| `POST` | `/api/research/strategy-approvals/{approval_id}/withdraw` | **Session** | Withdraw, as a new row (`201`; `200` again) |
| `GET` | `/api/research/strategy-approvals` | User | Approvals and withdrawals; an approval is `in_force` until withdrawn (`?limit=` ≤ 200) |
| `GET` | `/api/research/strategy-approvals/{approval_id}` | User | One row |
| `POST` | `/api/research/strategy-deployments` | **Session** | `{"approval_id", "period", "initial_capital"}` starts a shadow deployment (`201`; `200` again; `422` if period or capital differ from the validation's; `409` if the approval is not in force or the version already runs) |
| `POST` | `/api/research/strategy-deployments/{deployment_id}/stop` | **Session** | Stop, as a new row (`201`; `200` again) |
| `GET` | `/api/research/strategy-deployments` | User | Starts and stops; a start is `running` until stopped (`?limit=` ≤ 200) |
| `GET` | `/api/research/strategy-deployments/{deployment_id}` | User | One row |
| `GET` | `/api/research/strategy-deployments/{deployment_id}/sessions` | User | The sessions it has run in shadow, newest first: equity, cash, positions at their closes, labels, and the orders it intended, which only a canary's are placed for (see `/orders`; `?limit=` ≤ 500) |
| `GET` | `/api/research/strategy-deployments/{deployment_id}/orders` | User | What became of the orders its last sessions intended, newest first: each at the mandate's scale, with the `order` it was placed as (`null` if none) and the `reason` it was refused or ended unfilled. `holdings` puts what the deployment holds next to its last session's book at that scale (`in_book`). Both are empty without a mandate (`?limit=` sessions ≤ 100) |
| `GET` | `/api/research/strategy-deployments/{deployment_id}/canary` | User | What still keeps it from a canary: `ready`, `reasons`, `sessions_on_time` of `sessions_needed` (20), the `price_unit` its prices and its capital are counted in (`GBp`: pence), and that unit's `currency` |
| `GET` | `/api/research/strategy-deployments/{deployment_id}/canary/size` | User | How large a canary of it would be in the account now: the `scale` of its orders, and what the strategy's whole capital comes to at it (`invested`, in `currency`). `409` until it is ready |
| `POST` | `/api/research/strategy-deployments/{deployment_id}/canary-requests` | **Session** | `{"max_buy_value", "max_orders_per_session", "days"}` asks for a canary (`201`; `409` with the reasons while it is not ready). `max_buy_value` is in the currency its prices are paid in; at most 50 orders and 90 days. It replaces an earlier request |
| `GET` | `/api/research/canary-requests` | User | `mine`: the caller's requests, each with its `status` (`waiting`, `approved`, `refused`, `replaced`, `expired` after 30 days, `started`). `to_decide`: for an operator, other users' waiting requests with the strategy and its record |
| `POST` | `/api/research/canary-requests/{request_id}/decision` | **Session**, operator | `{"approved": true}` or `false` answers another user's request, once (`201`; `409` for one's own or one that no longer waits) |
| `GET` | `/api/research/canary-requests/{request_id}/terms` | User | For an approved request: the mandate to sign (`statement`), sized for the account as it is now, and when it ends. It has to be signed and sent within minutes |
| `POST` | `/api/research/canary-requests/{request_id}/start` | **Session** | `{"statement", "key_id", "signature"}` starts the canary under that mandate; the shadow deployment stops (`201`; `200` again; `409` if anything changed since or the mandate is not good) |

## Jobs and queue

| Method | Endpoint | Auth | Notes |
|---|---|---|---|
| `GET` | `/api/research/jobs` | User | Recent jobs, newest first, without results (`?limit=` ≤ 100) |
| `GET` | `/api/research/jobs/{job_id}` | User | Status and queue position; result or error once finished |
| `POST` | `/api/research/jobs/{job_id}/cancel` | User | Cancel queued, kill running |
| `GET` | `/api/research/queue` | **Operator** | Queued and running counts, oldest queued age, `workers_online`, `evaluators_online`, `runtimes_online` |

## Microstructure, paper exchange and experiments

> Order-book data here is **synthetic L2** generated from OHLCV bars (`data_source: "synthetic"`), not venue depth. The generator keeps prices on the tick grid, never crosses the book, and trades or cancels only against resting liquidity. External L2 loads through `L2EventStream.from_csv` / `from_records`, which validate the same invariants. Live paper trading (`/api/trading/orders`) is separate and fills at real market prices.

All **User**.

| Method | Endpoint | Notes |
|---|---|---|
| `GET` | `/api/microstructure/snapshot/{ticker}` | Synthetic book with OBI, microprice, spread |
| `POST` | `/api/microstructure/analytics` | Features from supplied bid/ask data |
| `POST` | `/api/microstructure/replay` | Replay synthetic L2 through the OBI-momentum strategy; `execute` trades through the paper exchange (latency preset, FIFO queue position) |
| `POST` | `/api/exchange/order` | One order against a synthetic book; deterministic per seed; never touches the paper account |
| `GET` | `/api/exchange/book/{ticker}` | Synthetic book seeded at the latest price |
| `POST` | `/api/execution/analysis` | Implementation shortfall: delay + spread + impact + fees |
| `POST` | `/api/execution/capacity` | Capacity across capital sizes |
| `GET` | `/api/latency/presets` | `zero`, `colocated`, `datacenter`, `regional`, `cloud`, `cross_region`, `retail` |
| `POST` | `/api/experiments/create` | Records dataset, parameter and strategy-code hashes, code commit and dependency-lock hash |
| `GET` | `/api/experiments/{experiment_id}` | One experiment |
| `POST` | `/api/experiments/{experiment_id}/run` | **job**: run `obi_momentum` on the stored inputs; ML-DSA-signed manifest; a repeat while queued or running returns the same job |
| `GET` | `/api/experiments/{experiment_id}/manifest` | The manifest as signed, verified with the key that signed it (valid after rotation) |
| `POST` | `/api/experiments/{experiment_id}/replay` | **job**: verify inputs by hash; re-execute and compare the result hash |
| `POST` | `/api/experiments/{experiment_id}/validate` | **job**: integrity gates (signature, manifest, inputs, reproduction) plus deployment gates |
| `POST` | `/api/experiments/{experiment_id}/approve` | **Operator**: four-eyes approval of a validated experiment, audited |

## Trading, portfolio and market data

| Method | Endpoint | Auth | Notes |
|---|---|---|---|
| `POST` | `/api/trading/orders` | User | Market, limit, stop, stop-limit; `day`/`gtc`/`ioc`. `Idempotency-Key` makes retries safe: the same request again gets the order the first one placed, as it was answered then. If the server stopped before it answered, it gets that order as it is now, or `409` (`is in progress`) while it is neither filled nor resting, which ends within minutes. Risk gate before any fill. An order is paid in `currency`, the one its price is in; `price_unit` says what its prices count (`GBp` is pence, `null` an order from before units were recorded, booked in dollars at face value). A buy converts what that balance is missing from the account's other currencies: 400 for a currency the account cannot hold or too little cash, 409 for mixing currencies in one holding, 503 without a usable exchange rate. A resting buy whose rate is missing when it could fill stays open. In production the order needs a client ML-DSA-65 signature (`key_id` + `signature`) over the canonical order ([how to sign](#signing-orders)); outside production the server attests instead and records `development_server` |
| `POST` | `/api/trading/orders/preview` | User | The same body, checked the same way, with nothing placed, reserved or signed: `amount` in `currency` and in the home currency; `cash`, what each balance would pay (negative) or get; and `conversions`, each with its `rate` before the spread and `rate_at`, when that rate was quoted. An order that would be refused gets that refusal, except for what is wrong with its signature. `note` says so if a sale's money could not be converted home now |
| `GET` | `/api/trading/orders` | User | Order history. `due_at` is set on an order of a deployment (`order_type` `on_close`): the close it fills at |
| `DELETE` | `/api/trading/orders/{order_id}` | User | Cancel a resting order. 409 once its `due_at` has passed |
| `GET` | `/api/portfolio/positions` | User | Mark-to-market positions. The two prices count `price_unit`; value and profits are in `home_currency` at the current rate, and `home_per_price` is what one unit of the price is worth in it |
| `GET` | `/api/portfolio/account` | User | Cash, reserved cash, buying power, equity and exposure in `currency`, the account's home currency; `balances`: the cash in each currency; `by_currency`: cash and shares by currency, which add up to the equity, and the share of it each is; and the settings. `initial_cash` is the opening US dollars at the current rate. `rates_stale`: a currency had no usable rate now and is valued at the last one saved |
| `PATCH` | `/api/portfolio/account` | User | Change `home_currency`, `after_sale` (`keep` what a sale brings in, or `convert` it home) or `fx_spread` (a fraction from 0 to 0.05; `null` for the server's own). What is not given stays; nothing is reset and no money moves. 503 if the new home currency has no usable rate. While it has none, a buy in another currency is refused, because the position limit is counted in the home currency; a sale is not. Audited |
| `POST` | `/api/portfolio/conversions` | User | Convert paper cash: `from_currency`, `to_currency`, `amount` (of the first, to six decimals). `Idempotency-Key` makes retries safe and is required in production: a repeated request gets the conversion that was made, and 409 if it asks for another. 400 for more than is free of open orders, 503 without a usable rate. Audited |
| `GET` | `/api/portfolio/statement` | User | Every movement of paper cash, newest first: the amount, the balance it left, its trade or conversion and the exchange rate. `?currency=`, `?limit=` (default 50, at most 200); pass `next_before` as `?before=` for the next page |
| `GET` | `/api/portfolio/profit` | User | `total_pnl` in parts, in the home currency at the current rates. `price`: what the shares gained in their own currency, at the rate of the sale for those sold and at today's for those held. `currency_move`: what exchange rates did to the money put into shares and to the cash held. `conversion_cost`: the spread paid, never positive. `holdings` has them for each asset, sold ones included, and `cash` for the rest. `opening_difference` is 0 unless the account opened with another amount than `PAPER_INITIAL_CASH` is now |
| `GET` | `/api/portfolio/risk-metrics` | User | Sharpe, Sortino, Calmar, Omega, VaR and CVaR 95/99, max drawdown, beta, alpha, tracking error, information ratio, and an equity curve in `home_currency` |
| `GET` | `/api/portfolio/export` | User | CSV: positions, metrics and the profit's parts. Prices count `price_unit`; values are in `value_currency` |
| `GET` | `/api/price/{ticker}` | User | Live price, 5 s cache |
| `GET` | `/api/asset/info/{ticker}` | User | Instrument type, exchange, market open/closed, 30 s cache |
| `GET` | `/api/signals/latest` | User | 20 preloaded assets, 20 s cache |
| `GET` | `/api/signals/asset/{ticker}` | User | Any ticker, 15 s cache |
| `GET` | `/api/signals/search` | User | `?q=`: matching preloaded tickers, plus the raw query as any world ticker |
| `POST` | `/api/signals/refresh` | User | Force a recompute |
| `WS` | `/api/signals/stream` | Cookie | At most 3 sockets per user; sequence-numbered pushes; closes `4401` on expiry or deactivation, `4429` over the limit, `1009` on messages over 64 KB |
| `GET` `PUT` | `/api/watchlist` | User | Read / replace |
| `POST` `DELETE` | `/api/watchlist/{ticker}` | User | Add / remove |
| `GET` `PUT` | `/api/preferences` | User | `preferred_exchanges`, `user_timezone`, `watchlist` |
| `PATCH` | `/api/user/settings` | User | `beginner_mode` |
| `GET` `POST` | `/api/strategies` | User | MA-crossover strategies (audited `STRATEGY_CREATED`) |
| `GET` | `/api/strategies/templates` | Public | `ma-crossover` 20/50 |
| `POST` | `/api/backtests` | User · **job** | Queue an MA-crossover backtest |
| `GET` | `/api/backtests` | User | Last 20 |

## Security, risk and integrations

| Method | Endpoint | Auth | Notes |
|---|---|---|---|
| `POST` | `/api/auth/register` | Public | Argon2id; constant work whether or not the email exists |
| `POST` | `/api/auth/login` | Public | Sets `qs_access`, `qs_refresh`, `qs_csrf` cookies |
| `POST` | `/api/auth/refresh` | `qs_refresh` cookie | Rotate refresh token, new access cookie |
| `POST` | `/api/auth/logout` | `qs_refresh` cookie | Revoke this refresh token, clear cookies |
| `POST` | `/api/auth/logout-all` | User | Revoke every refresh family |
| `POST` | `/api/auth/pqc-handshake` | User | Hybrid X25519 + ML-KEM-768; client nonce single-use for 300 s |
| `GET` | `/api/security/health` | User | The caller's key ages and rotation status, server key age |
| `POST` | `/api/security/rotate-keys` | User | New server-held ML-KEM-768 or ML-DSA-65 key pair for the caller; old one revoked; audited and webhooked. Keys the caller enrolled are not touched |
| `GET` | `/api/security/signing-keys` | User | The keys the caller enrolled to sign orders, revoked ones too: `id`, `label`, `fingerprint`, `is_active` |
| `POST` | `/api/security/signing-keys` | **Browser session** | Enrol a public key made on the caller's device: `public_key`, `label`, `timestamp`, `signature`, `password`. 400 for a wrong proof, 403 for a wrong password, 409 for a key enrolled before or an eleventh active one, 429 after five wrong passwords ([how to sign](#signing-orders)) |
| `DELETE` | `/api/security/signing-keys/{id}` | User | Revoke one of the caller's keys, for good |
| `GET` | `/api/security/server-keys` | User | Current and historical server signing-key fingerprints, and the pinned `TRUSTED_SERVER_DSA_FINGERPRINT` |
| `GET` | `/api/security/audit-log` | User | The caller's audit events, each ML-DSA-65 signature verified (`?limit=`, default 50) |
| `GET` | `/api/security/audit-chain` | **Operator** | Verify the hash chain: links since the last check, or all with `?full=true` |
| `GET` | `/api/security/compliance-report` | User | FIPS 203/204 evidence bundle for the caller; states it is not a certification |
| `POST` | `/api/risk/kill-switch` | User / **Operator** | Refuses new orders and holds resting ones unfilled until it is cleared. `user` and `deployment` scopes are self-service for the caller's own trading and strategy deployments; `global`, `asset` and other users need Operator. `asset` and `deployment` name theirs in `identifier`, `global` takes none. 422 for a switch that would stop nothing, 404 for a user or deployment that does not exist (or is not the caller's), 503 when it could not be saved. Audited |
| `GET` | `/api/risk/kill-switch` | User | Active switches; non-operators see only those that affect them. `set_by` is `user` for one a user set on their own trading or deployment, else `operator`. Only an operator can clear an `operator` one: 403 otherwise |
| `GET` `POST` | `/api/integrations/api-keys` | User | List / create a key with `read` and/or `trade` scope. Creation returns the raw `api_key`, its `id` (the `X-QS-Key-ID`) and the `hmac_secret`, once; only a hash and an encrypted secret are stored |
| `DELETE` | `/api/integrations/api-keys/{key_id}` | User | Revoke, audited |
| `GET` `POST` | `/api/integrations/webhooks` | User | HTTPS endpoints only; each delivery carries `X-QS-Event` and `X-QS-Signature: sha256=<HMAC-SHA256>` |
| `DELETE` | `/api/integrations/webhooks/{hook_id}` | User | Remove |
| `GET` | `/api/sdk/portfolio` | API key `read` | Positions, account, risk metrics |
| `POST` | `/api/sdk/orders` | API key `trade` | Same pipeline as `/api/trading/orders` |

## Platform

| Method | Endpoint | Auth | Notes |
|---|---|---|---|
| `GET` | `/health/live` | Public | Liveness |
| `GET` | `/health/ready` | Public | Readiness: `SELECT 1` on PostgreSQL, `PING` on Redis when configured |
| `GET` | `/metrics` | User | Prometheus exposition |
| `GET` | `/api/meta` | Public | Product, version, FIPS flags, tracked assets, exchanges |
| `GET` | `/api/exchanges` | Public | Exchanges with market-hours status |
| `GET` | `/api/algorithms` | Public | The PQC algorithm registry |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Public | Generated API schema |

## Signing orders

In production every order carries the user's ML-DSA-65 signature. The key pair is made on the user's device, and only its public half is sent.

**What is signed** is a JSON object as UTF-8 text: keys in alphabetical order, no spaces, characters outside ASCII as they are.

- **To enrol a key:** `fingerprint` (SHA-256 of the 1,952 public key bytes, in hex), `protocol` (`QS-KEY-ENROLL-V1`), `timestamp` (Unix seconds, at most 5 minutes old) and `user_id`.
- **To place an order:** the fields in the example below. `asset`, `side`, `order_type` and `time_in_force` are in upper case. Numbers are text: the shortest decimal that gives the same 64-bit float, without an exponent or trailing zeros (`"225.5"`, `"100"`, `"0.0000001"`). A price that is not set is `null`.

`expires_at` is at most 5 minutes after `timestamp`. To repeat a request whose answer was lost, send the same body with the same `Idempotency-Key`: a new signature is another order.

```python
import base64, hashlib, json, secrets, time, uuid
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

key = MLDSA65PrivateKey.generate()                  # keep key.private_bytes_raw() safe on this device
public = key.public_key().public_bytes_raw()

def sign(said: dict) -> str:
    text = json.dumps(said, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return base64.b64encode(key.sign(text.encode())).decode()

def enrolment(user_id: str, password: str, label: str) -> dict:
    """The body of POST /api/security/signing-keys; its answer has the key's id."""
    said = {"protocol": "QS-KEY-ENROLL-V1", "user_id": user_id, "timestamp": int(time.time()),
            "fingerprint": hashlib.sha256(public).hexdigest()}
    return {"public_key": base64.b64encode(public).decode(), "label": label, "password": password,
            "timestamp": said["timestamp"], "signature": sign(said)}

def market_order(user_id: str, key_id: str, asset: str, side: str, quantity: int) -> dict:
    """The body of POST /api/trading/orders or /api/sdk/orders."""
    now = int(time.time())
    envelope = {"order_id": str(uuid.uuid4()), "timestamp": now, "expires_at": now + 120,
                "nonce": secrets.token_urlsafe(24)}
    said = {**envelope, "protocol": "QS-ORDER-V1", "user_id": user_id, "asset": asset.upper(), "side": side.upper(),
            "quantity": str(quantity), "order_type": "MARKET", "limit_price": None, "stop_price": None,
            "time_in_force": "DAY"}
    return {**envelope, "asset": asset, "side": side, "quantity": quantity, "order_type": "market",
            "time_in_force": "day", "key_id": key_id, "signature": sign(said)}
```
