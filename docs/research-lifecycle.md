# Research lifecycle

This page follows a strategy from a frozen dataset to a shadow deployment. Each rule is enforced in code, and where noted, by the database too. Endpoints are listed in [api.md](api.md). Operator commands and roles are in [operations.md](operations.md).

## 1. Datasets

- **Format.** [`dataset_format.py`](../backend/services/dataset_format.py) defines typed tables:
  - daily bars, keyed by symbol and session date;
  - corporate actions;
  - instruments: exchange, timezone and quote currency.
- **Content hash.** `qs-col-sha256-v1` covers the values, not a file.
- **Dataset id.** `qs-ds-sha256-v1:<hex>` also covers the provider, licence, adjustment policy and session boundary, so snapshots that differ in any of them never share an id.
- **Write-once store.** [`dataset_store.py`](../backend/services/dataset_store.py) keeps each dataset as one write-once file at `qs-ds-sha256-v1/<2 hex>/<hex>` and rehashes it on every read.
- **Golden vectors** for other implementations: [`tests/fixtures/qs_col_sha256_v1.json`](../tests/fixtures/qs_col_sha256_v1.json).
- **Providers.** [`dataset_providers.py`](../backend/services/dataset_providers.py) turns symbols and a date range into one dataset per family: equities, indices, crypto, FX and continuous futures.
  - Yahoo (yfinance) is the only provider research reads, marked `personal_use_only`.
  - Coinbase Exchange's public daily candles are a second source for crypto pairs. Only shadow sessions use them, to check their closes (see [Shadow sessions](#10-shadow-sessions)). Its datasets hold unadjusted prints (`adjustment: raw`), which research refuses to read.
  - Coinbase's terms could not be read when it was added (the page refused automated requests). Its licence `coinbase-market-data` is therefore marked `personal_use_only` with no redistribution until someone reviews them.
  - Kraken's public daily candles are a third source for crypto pairs, used exactly as Coinbase's are. Kraken serves only the last 720 completed days.
  - Kraken's terms could not be read either (every www.kraken.com legal page refused automated requests), so its licence `kraken-market-data` is marked the same way.
  - Yahoo serves no raw prices. Its bars and dividends are split-adjusted as of the fetch, so its datasets say `adjustment: split`.
  - Crypto bars are UTC days of CoinMarketCap's composite price.
  - Sessions still open at retrieval are left out.
- **Registry.** [`dataset_registry.py`](../backend/services/dataset_registry.py) records each verified dataset in `dataset_versions` (migration 0004).
  - CHECK constraints tie the id to the stored manifest.
  - Triggers refuse `UPDATE`, `DELETE` and `TRUNCATE`.
  - `user_datasets` lists a dataset only to the users who fetched it.
- **Snapshot job.**
  - `POST /api/research/datasets` queues it.
  - The job process fetches the data and stores the blobs under `DATASET_ROOT`.
  - The worker reads each blob back, rehashes it against its id and the reported file hash, and registers only what verifies.

## 2. Prices for research

- **One path to prices.** Research jobs read prices only through [`market_data.py`](../backend/services/market_data.py), never from yfinance directly.
- **Which datasets.** Backtest, walk-forward, event backtest, alpha, factor, correlation, optimisation, regime, neutral, pairs, latency and report requests take optional `dataset_ids`: datasets the caller holds. Without them, the job snapshots its symbols first.
- **Provenance.** The result's `market_data` and the audit event name the datasets the result was computed from. The worker registers a snapshot before it stores the result.
- **Total return.** Prices keep the layout and meaning of `yf.download(auto_adjust=True)`.
  - Dividends are added back to the split-adjusted bars with prod(1 − dividend / previous close), Yahoo's own Adj Close formula.
  - The exception is pence-quoted London listings. They get their whole dividend, where Yahoo's Adj Close adds back a hundredth of it.
- **Reproducible windows.** `period` is a trailing window that ends at the data's last completed session, so a rerun on a result's `market_data.datasets` computes on the same bars.

## 3. Sealed holdouts

- **Setting one.** An operator sets a dataset family's holdout start with `python -m backend.manage set-holdout` (`dataset_holdouts`, migration 0005).
- **What jobs see.** Research jobs see only the family's bars and dividends from before the start. `market_data.py` drops the rest before it computes the trailing window, so a job computes exactly what it would on datasets cut at the start.
- **A start that changes mid-job.** The worker reads the starts before each job. It refuses the result (`409`) if a start changed while the job ran. The result's `market_data.holdouts` and the audit event name the starts that applied.
- **Only later.** A start can only move later, which releases the old holdout to research. Triggers refuse earlier starts and any `UPDATE`, `DELETE` or `TRUNCATE`.
- **Sessions shadow has run.** Shadow deployments read past the start, and their owners see the results, so a holdout that contains those sessions is no longer unseen.
  - `set-holdout` sets the start but warns when shadow deployments of the family have already run sessions from that date on. It counts every user's deployments, stopped ones too.
  - The warning names the day after the last of them, the first start that holds back only sessions not run yet. A grade needs 63 sessions (section 7), so a holdout from there on cannot pass one for about three months of trading days.
  - A deployment that is still running goes on to run sessions of the new holdout. Stop it first if they must stay unseen.
  - `manage holdouts` prints the sessions run so far next to each start, so look there before choosing a date.
- **Limits:**
  - The held-back rows are still in the blobs the worker can read. This code path keeps them from jobs; storage permissions do not.
  - Yahoo's prices are split-adjusted when fetched, so a split after the start still scales earlier price levels. Returns are unchanged.

## 4. Strategies

- **A spec is data.** In DSL `qs-strategy-v1` ([`strategy_spec.py`](../backend/services/strategy_spec.py)), a spec names one of the engine's tested templates with its parameters. The compiler turns it into the arguments of `event_simulator.run_event_backtest`. No generated code ever runs.

  | Field | Values |
  |---|---|
  | `signal.template` | `ma_crossover`, `momentum` (rebalances every fifth bar), `mean_reversion` |
  | `sizing.method` | `fixed_fractional`, `volatility_target` |
  | `cost_model` | `zero_cost`, `retail`, `institutional` |
  | `execution` | `next_bar_close`: an order fills at the close of the bar after its signal |

- **No defaults.** A spec's canonical form is exactly what was given, after symbols are upper-cased and sorted. Values the engine would clamp or ignore are refused rather than stored.
- **Integers only.**
  - Fractions are basis points (`*_bps`), and the mean-reversion band width is in hundredths (`n_std_centi`).
  - Floats are refused, so an id never depends on how a language prints a float.
- **Id.** `qs-sv-sha256-v1:<hex>` is the SHA-256 of the spec's canonical JSON (RFC 8785 on a restricted domain). Golden vectors: [`tests/fixtures/qs_sv_sha256_v1.json`](../tests/fixtures/qs_sv_sha256_v1.json).
- **Declared, not enforced.** `risk_limits` are declared limits. The validation gate checks that a backtest never breached them; nothing enforces them while it runs. `universe.family` selects the data and its holdout.
- **Target positions.** A signal sets a target position; it does not add to one.
  - A flat signal closes the position.
  - A signal in the direction already held keeps the position.
  - Any other signal trades to the sized target. Without shorting, it can only close.
- **Immutable versions.** [`strategy_registry.py`](../backend/services/strategy_registry.py) stores rows that never change (migration 0006): a changed strategy is a new version. Registering a spec that already exists keeps the first row and records that this user holds it, so no user learns who else wrote the same spec.
- **Tags.** A tag is a user's own alias for a version they hold, such as `1.2.0`. It always names the version it was first given to: giving it to another version is refused (`409`). It means nothing to any gate.

## 5. Trials, pipelines and sweeps

- **Server ledger.** [`research_trials.py`](../backend/services/research_trials.py) records every distinct configuration the server evaluated for a user, grouped by research family (the same strategy on the same assets). The Deflated Sharpe test uses at least that many trials.
- **Evaluations.** A run of a strategy version records:
  - its Sharpe ratio;
  - its number of returns;
  - its return-series id, `qs-returns-v1:<hex>`. Each return r becomes round(r × 10¹²) as a signed 64-bit big-endian integer, and the id hashes those words with SHA-256. [`tests/test_trial_evaluations.py`](../tests/test_trial_evaluations.py) holds a golden vector.
- **Research pipelines** fix a budget in advance (`max_jobs`, 1 to 10,000).
  - A job spends its place whatever becomes of it: failed, cancelled and deleted jobs still count.
  - A closed or spent pipeline refuses more jobs (`409`).
  - On top of the pipeline budgets, `RESEARCH_PIPELINE_DAILY_JOBS` caps a user's pipeline jobs per UTC day (`429`).
  - Someone else's pipeline answers `404`.
- **Sweeps** ([`research_sweeps.py`](../backend/services/research_sweeps.py)) are a pipeline's deterministic search.
  - **The grid.** A sweep takes one of the caller's strategy versions over a `grid` of its template's signal parameters: 1 to 4 parameters, 1 to 50 distinct whole numbers each, at most 500 points.
  - **Same data.** Every candidate is backtested on the same frozen `dataset_ids`, `period` and `initial_capital`.
  - **Signal parameters only.** Anything else would change the strategy's family or produce versions that run identically.
  - **Refused points still count.** A point refused as a spec is kept with its reason and counts as a trial of the family: in the sweep's admission and in every Deflated Sharpe count of the family.
  - **MinBTL admission.** A sweep is admitted only if the family's trials, with its own candidates and the unrun candidates of earlier sweeps, stay within the minimum backtest length bound, at a planning Sharpe of 1.0.
    - The bound is computed on the period, cut to what every dataset covers before the family's holdout.
    - It allows at most 7 trials on 2 years of data, 45 on 5 years and 724 on 10 years.
    - A sweep over the bound is refused (`409`) and writes nothing.
  - **Paid in full up front.** The pipeline pays for every valid candidate when the sweep is created, all or nothing: `409` when its budget cannot, `429` past the daily cap.
  - **Nothing queues in the background.**
    - Candidates are queued only as far as `RESEARCH_MAX_ACTIVE_JOBS_PER_USER` leaves room.
    - Call `POST /api/research/sweeps/{sweep_id}/advance` until `n_unqueued` is 0.
    - A closed pipeline queues no more candidates, and their budget stays spent.
  - **Headers.** An `X-Research-Pipeline` header, if sent, must name the pipeline in the path (`422` otherwise). With an `Idempotency-Key`, a retry gets the sweep the first request created and spends nothing.

## 6. Validation

- **The trial matrix** ([`trial_matrix.py`](../backend/services/trial_matrix.py)) is T sessions × N trials.
  - **Columns.** One for each distinct strategy version among the user's evaluations in the candidate's family. A version registered but never run is not a trial.
  - **Re-run on the candidate's inputs.** Every version re-runs, with today's engine, on exactly the datasets, period and capital of the candidate's evaluation.
  - **Reproduce or refuse.** The candidate's own re-run must reproduce its recorded `returns_sha256`; otherwise the matrix is refused and the candidate must be backtested again. A version that cannot re-run refuses the whole matrix, since a missing column would understate the trials.
  - **Shared columns.** Versions that differ only in fields the engine does not read (`risk_limits`, `universe.family`) share a column.
  - **Id.** Returns are stored as the integers round(r × 10¹²). The matrix id is `qs-tm-sha256-v1:<hex>`.
  - **Coverage and counting.** The matrix reports how many of the ledger's trials it covers (`ledger`). Building one records no trial.
- **The validation policy** ([`validation_policy.py`](../backend/services/validation_policy.py)):
  - **Policy as data.** Its thresholds are frozen integers, and its id is `qs-vp-sha256-v1:<hex>`, so a verdict stays tied to the exact thresholds it was reached under.
  - **Pure gates.** No database, clock or randomness.
  - **Fail closed.** A gate that cannot be evaluated fails.

  | Gate | `qs-validation-policy-v2` (current) |
  |---|---|
  | `risk` | Declared drawdown and position limits ≤ 25%; the backtest's drawdown and largest position within them; equity never exhausted |
  | `deflated_sharpe` | DSR ≥ 0.95 |
  | `overfitting` | PBO by CSCV ≤ 5%, from ≥ 10 distinct return series, with the first of 16/12/8 splits whose blocks hold ≥ 21 sessions |
  | `haircut_sharpe` | Sharpe left after the BHY multiple-testing haircut ≥ 0.5 a year |
  | `t_statistic` | SR × √T ≥ 3.0 |
  | `backtest_length` | Backtest ≥ minimum backtest length for the family's trials |
  | `cost_stress` | `haircut_sharpe` and `t_statistic` still pass on the candidate re-run with every cost × 2; a zero-cost candidate fails |

  - **Annualisation.** A Sharpe ratio is annualised only to compare it with a yearly threshold: 365 sessions a year for `CRYPTO_SPOT_EOD`, 252 for the other families.
  - **v1 and v2.** Policy v1 is v2 without the cost stress, and verdicts reached under it keep its id.
- **Statistics** ([`validation_stats.py`](../backend/services/validation_stats.py)): pure, per-period and fail-closed, with formulas checked against the papers:
  - PBO by CSCV: Bailey, Borwein, López de Prado and Zhu, *The Probability of Backtest Overfitting*.
  - Minimum backtest length: Bailey et al., *Pseudo-Mathematics and Financial Charlatanism*, Notices of the AMS 61(5), 2014.
  - Haircut Sharpe: Harvey and Liu, *Backtesting*, JPM 2015.
  - Deflated Sharpe ratio, with an implied number of independent trials: Bailey and López de Prado, JPM 40(5), 2014.
- **The validation job** ([`strategy_validation.py`](../backend/services/strategy_validation.py)):
  - **The job process measures.** It builds the matrix, reports the candidate's risk measurements, and re-runs the candidate under the policy's cost multiplier.
  - **The worker judges.** It accepts the matrix, checks that the candidate's column is its evaluation's return series, and computes the verdict itself. Nothing the job process says about the verdict is kept.
  - **Stored append-only.** The verdict and the matrix are stored in the transaction that stores the result (migration 0008).
  - **No trial.** The validation job records none.
- **Signed manifest v3** ([`validation_manifest.py`](../backend/services/validation_manifest.py), migration 0009):
  - **What it binds:** the candidate version, the evaluation (its return-series hash and datasets), the family's holdout start, the policy, the trial matrix, the verdict (by hash), the engine version, the dependency lock and the code commit.
  - **Id:** `qs-vm-sha256-v1:<sha256>` of its canonical JSON.
  - **Signature:** `ml-dsa:<hex>` with the server's ML-DSA-65 key, named by `signing_key_id`, so it verifies after rotation.
  - **Fallback:** outside production only, an `hmac-sha256` signature when ML-DSA is unavailable.
- **A verdict is pre-holdout.** Passing makes the candidate eligible for the one-shot holdout grade; it is not that grade.

## 7. One-shot holdout grade

[`holdout_evaluation.py`](../backend/services/holdout_evaluation.py), migration 0011. An operator queues it for a strategy whose validation passed (`manage final-evaluate`). Only the research evaluator runs it, as `qs_evaluator`.

- **The attempt is spent first.**
  - Before it reads any data, the job writes and commits a `holdout_attempts` row.
  - One attempt is allowed per user, strategy version, dataset family and holdout start.
  - The job has a single attempt and is never handed back on shutdown, so a crash or a data error still spends it.
- **Only a strategy chosen without the holdout is graded.** The verdict's signed manifest must name the current holdout start and this release's engine version, both checked before the attempt is spent. The evaluation must then reproduce exactly when re-run on its datasets cut at that start.
- **The holdout run.** The strategy runs on the uncut data from the evaluation's first session, and only the returns from the start on are graded.
- **The grade.** `qs-holdout-policy-v1` passes a strategy only with ≥ 63 holdout sessions and an annualised Sharpe ratio ≥ 0.5. Anything else fails closed.
- **The figures stay sealed.** The grade, its figures and its signed manifest live only in `holdout_evaluations`, which the research worker cannot read. The job's result, its audit event and the owner's view say only whether it passed.
- **It counts as a trial.** Each attempt is one more trial of the family, so a strategy picked after a holdout grade is deflated for it.

## 8. Approval

[`strategy_approvals.py`](../backend/services/strategy_approvals.py), migration 0024. A person approves a version that passed both, the last step before it can run in shadow. The approval names one holdout grade, and through it the verdict that grade was given on.

- **Only on passing evidence.**
  - The grade and the verdict must both have passed.
  - The grade must be the version's latest on its family, so the pass of an older window cannot be picked over a later grade.
  - Both signed manifests must verify and name these rows, and the caller must still hold the version.
  - Foreign keys and CHECKs refuse an approval whose verdict or grade failed, or that belongs to another user or version.
- **Browser session only.**
  - Approving and withdrawing need the `qs_access` cookie with the session's `X-CSRF-Token`. A bearer token or an API key gets `401`.
  - No worker role can read or write approvals.
- **Withdrawal is a new row.**
  - `strategy_approvals` is append-only: a version's rows alternate approved and withdrawn, and the last one is its state.
  - Approving again on the same grade returns the approval in force (`200`). Approving on another grade while one is in force is refused (`409`; withdraw first).
  - Each row is a signed audit event: `STRATEGY_APPROVED` or `STRATEGY_APPROVAL_WITHDRAWN`.

## 9. Deployment

[`strategy_deployments.py`](../backend/services/strategy_deployments.py), migration 0025. It records the decision, and the strategy runtime runs its sessions. A shadow deployment places no orders; a canary, which takes over from one, does.

- **Under the approval in force.**
  - A start names the version's approval in force; a foreign key ties it to an approval of the same user and version.
  - One deployment of a version runs at a time. Starting it again under the same approval returns it (`200`); under another approval it is refused (`409`; stop it first).
  - The start must carry the period and initial capital the version was validated with (`422` otherwise).
  - It is refused (`409`) when this release runs another engine version (`event_simulator.ENGINE_VERSION`) than the one the version's validation manifest names.
- **Stopping is a new row.**
  - `strategy_deployments` is append-only: rows alternate started and stopped, and the last one is the stop flag, read under the version's lock.
  - The owner can stop a deployment (`owner_stopped`), and withdrawing its approval stops it in the same transaction (`approval_withdrawn`).
  - The shadow scheduler demotes a deployment on a trigger of decision 7 (migration 0029). For now the triggers are, in the order the stop names one when several hold:
    - **A run error (`run_error`), at once:** a session refused because the version cannot run as asked (its spec does not load, its family is not supported, or the prices place a symbol on an exchange no market calendar covers).
    - **A session not reproduced by its own record (`not_reproducible`), at once:** before a session continues a book, the runtime runs the session that left it again, from the datasets, closes and book that one recorded. It must give the same prices (`bars_sha256`), book and orders.
      - So a release that changes how prices are read or a spec is run, without changing `ENGINE_VERSION`, demotes every deployment that has recorded a session. Treat such a change as an engine change.
      - A dataset that cannot be read back does not demote at once: the session is refused with `500` and queued again, and counts as missed after its deadline.
      - A session recorded on another engine version is not run again; `engine_mismatch` names that.
    - **A final close restated (`bar_restated`):** Yahoo's history API moved a close that the last session ran on by more than 100 bp (`RESTATED_TOLERANCE_BP`).
      - What every earlier close of the symbol moved by does not count: a split scales them alike, and so does a dividend in the total-return series.
      - A split or a dividend that Yahoo adds late, for a day the last session's prices already held, moves only the closes before it. So it counts, if it moves them by more than 100 bp.
      - The next session finds it, in its own snapshot. It waits (`409`) until two hours before its deadline (`FALLBACK_LEAD`), because a later read may give the close again. After that the deployment is demoted.
      - A provisional close replaced by the history API's is recorded, and never demotes. A close that is gone is a gap, not a restatement.
      - Each session is compared with the one before it, so a close that moves by less than that at each session is not found.
    - **Its equity used up (`equity_exhausted`):** a session measured it at zero or below.
    - **A declared risk limit passed (`risk_breach`):** the deployment is held to its version's `risk_limits`, measured as validation measures the backtest.
      - `max_drawdown_bps`: a session's fall from the highest equity so far, the initial capital included.
      - `max_position_bps`: the largest single position as a share of equity, at the session's close, before or after its fills.
      - Exactly at a limit is within it. A position that outgrows its limit because its price rose counts, as it does in validation.
      - It counts whatever the source of the closes, so a wrong close can stop a deployment. The stop keeps the session's `labels`, which say if one was provisional or a second source disagreed.
      - Sessions recorded before migration 0030 have no position measure and are held to the drawdown only.
    - **Another engine version (`engine_mismatch`):** this release, or the runtime that recorded a session, runs another engine version than the one the version was validated on. So a release that changes `ENGINE_VERSION` demotes every running deployment. Each version then needs a new validation, grade and approval, and a version is graded once per holdout, so the holdout start must move later first (`manage.py set-holdout`).
    - **Two missed sessions in a row (`missed_sessions`):** a session is missed when it was recorded late, or when its deadline passed with no row, whatever the reason (no close from either API, a refusal, or the API or the runtime down). So a host switched off for two sessions comes back to a demoted deployment.
      - A day a calendar cannot answer counts as well, at the end of the next weekday in that market: XBOM records India's holidays up to the end of 2027 (`exchange_calendars` 4.13.5; 4.13.4 ended with 2026). A deployment trading in India is demoted early in 2028 unless a release that covers 2028, or a reviewed year (`market_calendars.REVIEWED_YEARS`), is added first.
      - A deployment that has not recorded its first session has none counted.
  - The stop names the trigger, keeps what showed it in `demotion` (for a breach: each limit passed, the first session past it, and by how much; for misses: each session, its deadline, when it was recorded if it was, and the last job's error while that job is kept), and is a signed `STRATEGY_DEPLOYMENT_DEMOTED` event. Only a new start runs the version again.
  - Each row is a signed audit event (`STRATEGY_DEPLOYMENT_STARTED`, `STRATEGY_DEPLOYMENT_STOPPED`, or `STRATEGY_DEPLOYMENT_DEMOTED` for a demotion). A start's event names the approval and both signed manifests it binds.
- **Canary eligibility is recorded.**
  - Each start records `canary_eligible` and the reasons it could not be: shorting, which the paper account cannot do, or a validation on datasets snapshotted before the bar checks. How much the spec allows in one asset, or its leverage, is no reason: a canary's orders are scaled to the account (below).
  - The API cannot read dataset blobs, so every start lists `instruments_not_determined`.
- **A canary places orders under a mandate.** [`strategy_mandates.py`](../backend/services/strategy_mandates.py) (migration 0037) holds what its user signed for it: the scale of its orders, the unit of its prices, the most a buy may be worth, the most orders in a session, and an end at most 90 days away. Every order placed under it is checked against the signed text and stored with the mandate's id and its session. An order is refused unless all of these hold as well:
  - Its session recorded that order (section 10): the same symbol and side, and at least that quantity once scaled.
  - The API's own reading of the sizing day's close is within 1% of the one the session recorded. This refuses a share split since, whose quantity is wrong.
  - The close it is for is known, has not passed, and comes before the mandate ends.
  - A sale is of shares the deployment bought itself under this mandate, less what its open sales already promise. The user's other shares are not its to sell.
  - The user's deployments placed fewer than 30 orders in the last minute (429 otherwise).
  - No kill switch covers it: global, the user's, the asset's or the deployment's own (423 otherwise).
- **Every order of a canary is placed at one scale,** so the strategy's weights stay as validated. Its sessions keep sizing orders for the capital it was validated with, and the signed scale turns each into the quantity for the account, rounded down to a billionth of a share.
  - **How large:** the strategy gets at most 4.5% of the account's equity at the start, divided by the leverage its spec allows, or 0.9 of the cap on one asset if the server sets that below 5%. All of it in one asset is then still under the cap at the top of the price collar, and it borrows nothing.
  - **The unit counts.** A strategy on London shares adds up pence, so its capital of 100,000 is 1,000 pounds. The mandate names that unit (`GBp`), and an order whose price is in another is refused.
  - **Fixed at the start.** The exchange rate the capital was converted at is signed with the scale, and has to be within 1% of the rate then. Later gains, losses and rates do not change the scale.
  - **The cap on one asset still counts everything the user holds,** so a buy can be refused although the scale allows it.
- **The API places them, not the strategy runtime,** after each tick of the session scheduler ([`canary_orders.py`](../backend/services/canary_orders.py), migration 0039):
  - **Which:** the orders of the deployment's latest session, those not tried yet first, and sales before buys. The closes of older sessions have passed. A sale waits while an earlier order in the same symbol is open, because what the deployment holds is known only then.
  - **A refused order is tried again** every four minutes until its close, for example once a kill switch is cleared. The last reason is kept in `canary_refusals`.
  - **Not placed at all:** an order that rounds down to nothing, one over 1,000,000 units, and a sale of shares the deployment does not hold. A larger sale than it holds is cut to what it holds.
  - **The account can differ from the sessions' book,** which takes every order for filled. A sale that missed its close is not made good, so the deployment can go on holding shares its strategy has sold. Its user sells those. `GET /api/research/strategy-deployments/{deployment_id}/orders` shows each intended order next to what became of it, and each holding next to the book's.
- **Such an order fills at a close, as the validated strategy does.** [`close_orders.py`](../backend/services/close_orders.py) (migration 0038, order type `on_close`, which no request can ask for):
  - **Which close:** its own market's on the next day that all the deployment's markets trade. In a deployment of US shares and crypto, Friday's orders all fill on Monday.
  - **Until then** it rests, with the cash for the sizing close plus 10% reserved. The mandate's limit and the 5% cap are held against that amount too. Its user can cancel it.
  - **At the close** the sweeper executes it or ends it, once. It is cancelled if the deployment was stopped, the mandate's key was revoked or a kill switch covers it. It expires if no sweep ran within 15 minutes. From the close on nobody can cancel it: they could have seen the price.
  - **Afterwards** it is booked at the close the deployment's next session recorded, if the API reads the same within 1%, for both days and in the same currency. If no session recorded that close by the next one's deadline, the API books it at its own reading: a deployment stopped after the close runs no more sessions, and stopping it does not take the order back.
  - **It expires unfilled** if that close is more than 10% from the one it was sized at, or if after that deadline two attempts a minute apart still cannot confirm it.
- **Whether a deployment has earned a canary** is read from its sessions, by [`canary.py`](../backend/services/canary.py) (`GET /api/research/strategy-deployments/{deployment_id}/canary`). It is ready when none of these holds:
  - **Its version:** the reasons above, except `instruments_not_determined`.
  - **Its record:** fewer than 20 sessions in a row on time (`too_few_sessions`). A late session starts the count again, and while one is overdue (`session_overdue`) none counts. A stopped deployment is `not_running`.
  - **What it trades,** as each of those sessions recorded it:
    - something other than shares, ETFs and crypto (`instrument_not_tradeable`);
    - prices in more than one unit (`mixed_currency`), pounds and pence included, because a strategy adds its prices up as they are;
    - a currency the paper account does not hold (`currency_not_supported`).
    - Sessions recorded before this release do not say, so they give `instruments_not_determined` until 20 later ones exist.
- **Starting a canary (gate G4)** takes three steps, in [`canary_start.py`](../backend/services/canary_start.py) (migration 0040):
  - **Its user asks for it,** with the most one buy may be worth, the most orders in a session and the days it may run. The deployment has to be ready. A new request replaces the one before.
  - **An operator other than that user approves or refuses it,** once, within 30 days. With `CANARY_SELF_APPROVAL=true` a user may go on without an answer 24 hours after asking, but only while no other user is an operator.
  - **Its user signs the mandate** for the account as it is then, and starts it. Readiness, the request and the approval are all checked again. In one transaction the shadow deployment stops (`canary_started`) and the canary starts, with the request's id as its own.
  - **Its book starts flat** at the validated capital, and its sessions run as a shadow deployment's do, with the same triggers that stop one. It sells only what it bought itself.
  - **It is stopped once it can place nothing more:** an hour after its mandate ended (`mandate_expired`), or when the key that signed it was revoked (`key_revoked`). What it holds stays in the account, for its user to sell.
- **All of this is on the page,** in the Research tab: under a running shadow deployment, what it still lacks, the request and the signature; for an operator, the requests to answer; under a canary, its orders and the button that stops it. Starting the shadow deployment itself still takes the API.
- **Browser session only**, as for approvals.

## 10. Shadow sessions

[`shadow_runs.py`](../backend/services/shadow_runs.py), migration 0026. A `shadow_session` job, which only the strategy runtime claims, continues the deployment's book on one new session. It records the orders the strategy would place, without placing any.

- **A fresh snapshot, past the holdout.**
  - Each session snapshots the universe's prices up to its date and reads past the dataset holdouts: the newest bars are always inside one.
  - A shadow session judges nothing, so the holdout keeps its use as a seal on research.
  - The runtime cannot read the holdout tables, and a job that applied or reported a holdout is refused.
- **One book, in date order.**
  - The first session starts flat with the deployment's initial capital, taking the period before it as the strategy's history.
  - Each later session must act on the session after the last one recorded, and continues its book.
- **`409` means not yet; it can be queued again:**
  - its prices are not all published;
  - an earlier session has not run.
- **`422` means never:**
  - a session already run, or before the last one;
  - a stopped deployment;
  - a deployment started before starts recorded their period and capital (stop it and start it again);
  - a bar on a day its market was closed;
  - a market with no calendar;
  - an FX universe, for now.
- **Concurrency.** A session recorded while another ran refuses the other. The database refuses two sessions with the same number or date.
- **Dating the first session.**
  - Only a deployment's first session can be queued without a date. The runtime reads a month of the universe's prices to learn its markets.
  - It then acts on the newest session that every market holds and whose bar is final in each (local midnight after it), if the close it fills at has not passed.
  - If that close has passed, the job fails with `409` and waits for the next session.
  - Both reads are registered with the job. If the markets differ between them, it fails with `409`.
- **The scheduler** ([`shadow_scheduler.py`](../backend/services/shadow_scheduler.py)):
  - **Ticks.** Every API process ticks it each `SHADOW_SCHEDULE_INTERVAL_SECONDS`; an advisory lock lets one of them queue at a time.
  - **Reads only the database**, as the app role. No endpoint queues a session.
  - **What it queues.** For each running deployment with a recorded period and capital and no shadow job queued or running, it queues either the first session (undated) or the session after the last one recorded. That is the first day after it that is a session of every market the last session recorded, once its bar is final in each.
  - **Catching up.** A session past its deadline is still queued and recorded late, so one missed session is caught up before the next, if it can still run. Two in a row demote the deployment instead.
  - **Retries.** A session refused with `422` is never queued again. Nothing after it is recorded either, so the deployment is demoted at the next session's deadline. One refused otherwise, or cancelled, is queued again `SHADOW_RETRY_PAUSE_SECONDS` later.
  - **Unreviewed years.** A day some calendar cannot answer stops the chain there, and every tick logs it.
  - **Job slots.** Shadow jobs are outside `RESEARCH_MAX_ACTIVE_JOBS_PER_USER` and do not count toward it: the owner's research can neither hold a session back past its deadline nor lose a slot to one. They are bounded by the scheduler instead, at most one queued or running per running deployment, and only a person starts a deployment.
  - **Where no runtime runs** (the development Compose file, the embedded worker), set `SHADOW_SCHEDULER_ENABLED=false`.
- **What it records.**
  - Each order is the strategy's intent for the next session's close (`fill_model` `next_bar_close`, `execution_environment` `SIMULATION`), netted per symbol.
  - A long-only strategy never sells past what it holds.
  - Each order carries the session's close and the live quote seen as the job ran, if any.
  - `risk` (migration 0030) is what the engine measured on the session's bar: the largest position as a share of equity, before and after the bar's fills, and whether equity was zero or below. The runtime checks that it covers the book the session ended with; the measure before the fills is the job process's word.
  - A session's `labels` qualify it: `single_source`, `sources_disagree`, `currency_mixed`, `bars_unchecked`, `bar_gaps`, `no_quote`, `provisional_close`, `provisional_revised`, `provisional_carried`.
- **Where its closes came from (`provenance`).**
  - Each session checks the close it acts on, for every symbol, against each second source that covers the symbol's instrument type. For now that means Coinbase and Kraken for crypto pairs. It asks each for the session's day only.
  - For each symbol it records the close it ran on, each second source's close with the dataset holding it (or why there was none), and a status:
    - `verified`: every second source was compared and agrees within 100 bp;
    - `disagree`: one differs by more;
    - `single_source`: otherwise. Either no second source covers the symbol, or one could not be compared (the source failed or ran out of its 30 s budget, it had no bar, or the quote currency differs). One source confirming a close does not verify it while another could not check it;
    - `provisional`: the close came from Yahoo's quote API (below), whatever its checks found.
  - `single_source` labels the session unless every symbol's checks verify it; `sources_disagree` labels it if any symbol's checks disagree. A disagreement only labels the session: the session still runs on the primary close and is recorded.
  - The second sources' snapshots are registered with the session's own data but never read into its prices.
  - The runtime checks the provenance before recording it:
    - each symbol's checks name either no source or all of an instrument type's second sources, in their order, so a job process cannot pick which of them a symbol is checked against;
    - each comparison is recomputed;
    - each status and label follows from its checks;
    - each symbol's `instrument` is the one the datasets the session read give it, read back from them;
    - each order is sized at the recorded close;
    - the owner holds each cited dataset, from that source;
    - each compared close is read back from the dataset it cites, for that symbol and day;
    - each provisional close is read back from its quote-API dataset, and the session's replacements are exactly the last session's provisional closes, each read back from a history dataset the session read.
  - So a `verified` or `disagree` status rests on stored bars. A check that says why nothing was compared is the job process's word: the job process does the fetching, so it can leave a symbol `single_source` but cannot make one `verified`. The close a session ran on is the job process's, as its orders and end state are.
  - The database holds every session written since migration 0028 to carrying a provenance. Sessions recorded before it have none. Scheme `qs-shadow-provenance-v2` adds each symbol's `fallback` and the session's `replaced`, v3 the session's `carried`, and v4 each symbol's `instrument` (its type, exchange and currency); earlier sessions keep theirs, and the provisional closes of a v2 or v3 session are still carried or replaced.
- **A close from the quote API (the fallback).**
  - Yahoo's history API can publish a session's close late: at 07:30 UTC on 2026-12-18, LSE and XETRA stocks still had a row for the 17th with no close. A session waits for it (`409`), and the scheduler retries.
  - Within the last two hours before the session's deadline (`FALLBACK_LEAD`), a symbol whose history API still has no close takes the quote API's previous close instead. That close is the session's close once the next session has opened and traded; before that it is the close of the day before. So it is taken only when:
    - the symbol's history reaches the session before;
    - the quote's trading period is the next session of the symbol's market, in its time zone;
    - that session has opened, and the quote's last trade is from it. Before the open the period already names the new session while the previous close is still the old one, and a pre-open trade can be timed before the open (both measured on 2026-12-18).
  - Otherwise the session keeps waiting. Each close taken is stored and registered as a one-bar dataset of provider `yahoo_quote`, named in the symbol's provenance (`fallback`), with status `provisional`, and the session is labelled `provisional_close`.
  - **Replacement.** The next session that reads the history API's close of that day records each provisional close it replaces (`replaced`: the history dataset, its close and the difference). A replacement is recorded, not a trigger. A difference over 100 bp labels the session `provisional_revised`.
  - **The book after a replacement.** A session continues the book restated in its snapshot's units, by the ratio of each symbol's close of the last session in the two snapshots. A provisional close is not a bar of the earlier snapshot: restated by it, a holding would be scaled by the revision and keep its provisional value for good. So the fallback also records the last close the history API has published for the symbol (`anchor`: the session before's, unless that one is carried, below), a final bar in both snapshots, and the next session restates that holding by the change of that close alone (a split, or a dividend in the total-return series). The revision then moves the book's value at the next session's first bar, as a price move does, and never its share count. An order filled at a provisional close stays filled at that price; `replaced` gives the difference.
  - **A close the history API never publishes is carried forward.** Yahoo leaves some sessions out for good: on 2026-12-18 VOD.L still had no bar for 2026-07-30, nor HSBA.L for 2026-04-13. Without its close the next session cannot continue the book. So:
    - The next session waits for the history API (`409`) until `FALLBACK_LEAD` before its own deadline, as the fallback does.
    - Then it splices the provisional close into its prices, read back from the `yahoo_quote` dataset that holds it and restated into its snapshot's units by the change of its anchor's close. The book continues on the close it was marked at, and the strategy sees the prices the earlier session acted on.
    - Each later session whose snapshot still lacks the day carries it again at once, until the history API publishes it (the session that reads it records it in `replaced`) or the day leaves the period's window. Once the window starts after the anchor, a close still missing cannot be restated, so the session's prices start after that day.
    - A symbol left out two sessions running is covered too: the second session carries the first day's close and takes its own from the quote API.
    - A session that carries one lists it in `carried` (the day, the quote API's close and its dataset, the anchor, the close as spliced) and is labelled `provisional_carried`, and `bar_gaps` for the gap in the history.
    - The runtime reads each carried close back from its dataset before recording the session, and refuses a carried close that a dataset the session read does hold: a published close is replaced, never carried.
    - A session that got no close from either API has nothing to carry. It is missed (design decision 7): the deployment waits, and is demoted if the next one is missed too.
  - A row Yahoo serves with no close can still carry a dividend going ex that day, which adjusts every earlier close. So a provider snapshot keeps the corporate actions of every completed row, with a close or not.
- **Late by the database's clock.**
  - The deadline is the earliest close of the next session across the universe's markets, which each session records (`markets`).
  - The runtime recomputes it before recording. The database stamps each session as it is written and marks it `late` past the deadline.
- **Only while the deployment runs.**
  - The runtime checks that the deployment still runs when it starts a session, and again, under the version's lock, when it records it. A stop in between records nothing.
  - Sessions and orders are append-only, and each session is a signed audit event (`SHADOW_SESSION`).
- **Reading them.** The owner reads a deployment's sessions, newest first, from `GET /api/research/strategy-deployments/{deployment_id}/sessions`: each book's equity, cash and positions, its labels, whether it was late, and its intended orders. A stopped deployment keeps its sessions.

## Accepting an AI proposal

A model proposes only a signal: a template, its parameters, and whether the strategy may go short (see [ai-tier.md](ai-tier.md#strategy-signal-proposals)). It becomes a strategy version only when a person accepts it ([`proposal_acceptance.py`](../backend/services/proposal_acceptance.py)).

- **The person chooses the rest:** the universe (a dataset family and symbols), sizing, cost model, leverage limit and risk limits. The whole spec is parsed by the strategy language like any other.
- **Refused bodies.**
  - A body carrying the signal, `allow_short`, `dsl` or `execution` is refused (`422`).
  - Only a `proposed` proposal can be accepted (`409` otherwise).
- **Browser session only.**
  - A bearer token or an API key gets `401`, even when valid.
  - That a person clicked is enforced by transport only: a script driving the user's own browser session passes.
- **Every click is recorded once.**
  - It goes into `proposal_acceptances` (append-only) and becomes a signed audit event, `PROPOSAL_ACCEPTED` or `PROPOSAL_REFUSED`.
  - A refused click counts as a trial of its family, so trying choices against one signal until one parses still deflates the family's statistics.
  - The same choice on the same proposal counts once.
  - A universe with no family (an unknown dataset family or a malformed symbol) is an invalid request (`422`) and counts nothing.
- **Untrusted text.** A proposal's rationale, and its hypothesis's statement and quote, are model output: show them as text, never as markup.
