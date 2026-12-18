# AI tier

[`backend/ai`](../backend/ai) handles untrusted input for Research Intelligence: it harvests paper metadata from the internet, asks a model for the trading hypotheses each paper states, and proposes strategy signals for them. It never writes a strategy. A person decides, in the trusted tier, whether a proposal becomes one ([Accepting an AI proposal](research-lifecycle.md#accepting-an-ai-proposal)).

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

## Isolation

- **Own role and schema.** The worker connects as `qs_ai_worker` (`AI_DATABASE_URL`), which has no privilege on the application schema, not even `USAGE` ([Database roles](operations.md#database-roles)). Its tables live in the `ai` schema (migrations `0012`-`0017`, `0020`-`0022`).
- **No trusted code.** No `backend.ai` module imports anything else of `backend`. One test follows every import statement; another loads every module in a fresh interpreter. `backend/config.py`, which loads the API's keys, refuses to load under `QS_PROCESS_ROLE=ai-worker` or `ai-job`.
- **No trusted secret.** In production the worker refuses to start if given `DATABASE_URL`, any database password but its own, a signing or encryption key, the CSRF or refresh-token secret, or Redis's URL or password, or the `*_FILE` form of any of them.
- **Job processes.** Each job runs in a fresh interpreter (`python -E -s`) as `QS_PROCESS_ROLE=ai-job`:
  - none of the worker's file descriptors;
  - an allow-listed environment (paths, locale, proxies, CA bundles, `ENVIRONMENT`), with no database URL or password;
  - on Linux, limits on memory (`AI_JOB_MEMORY_BYTES`, default 1 GiB), CPU time, open files and core dumps. macOS refuses to lower `RLIMIT_AS` below what an arm64 interpreter has reserved, so there jobs run without them;
  - only the targets in [`kinds.py`](../backend/ai/kinds.py); a job past its kind's timeout is killed and fails.
- **One way out.** In Docker the worker has no route to the internet. `HTTP_PROXY`/`HTTPS_PROXY` name [smokescreen](https://github.com/stripe/smokescreen) `v0.1.0`, built from source at a pinned commit ([`deploy/smokescreen`](../deploy/smokescreen)):
  - it forwards only to the hosts in [`acl.yaml`](../deploy/smokescreen/acl.yaml): `oaipmh.arxiv.org`, `api.openalex.org`, `api.crossref.org`, `api.anthropic.com`. Every other host gets `407`;
  - it refuses loopback, private (so every Docker network), link-local (cloud metadata) and other non-public addresses, even for a listed host;
  - it logs each decision as a `CANONICAL-PROXY-DECISION` JSON line (`docker compose logs smokescreen`);
  - to allow a host, add it to `acl.yaml` and rebuild. An `openai` provider's host is not listed: add the host of `AI_OPENAI_BASE_URL` before using one in Docker.
- **Fixed endpoints.** In production `AI_ARXIV_OAI_URL`, `AI_OPENALEX_URL`, `AI_CROSSREF_URL` and `AI_ANTHROPIC_URL` cannot be changed, and `AI_OPENAI_BASE_URL` must be https.

## Feature flags

- Off by default. A stage runs only while the master flag `research_intelligence` and its own flag are both on; a flag never set is off.
- Checked when a job is queued, inside the worker's claim query, and every `AI_WORKER_HEARTBEAT_SECONDS` while a job runs.
- Switching a stage off stops its running jobs and returns them to the queue, uncounted; switching it on lets the next poll claim them.

## Document registry

`ai.documents` (`0013`): one row per paper, keyed by source and identifier.

- **Parsing** ([`oai.py`](../backend/ai/oai.py)) runs in a job process: UTF-8 only; any response with a DTD is refused before parsing, so no entity can be declared or expanded.
- **Re-checked by the worker** ([`documents.py`](../backend/ai/documents.py)) before writing:
  - identifiers, dates, categories, DOIs and URLs must match their formats;
  - text loses control and format characters, including bidirectional overrides and zero-width characters;
  - every field is length-capped;
  - a failing record is dropped and counted; the rest of its page is kept.
- **Idempotent.** A record replaces the stored one only if its datestamp is later, or the same day with different content (`content_hash`, scheme `qs-doc-sha256-v1`).
- **Never deleted.** A paper arXiv reports deleted keeps its row with `deleted_at`; no role may delete a row. arXiv's format carries no version, so a row holds the paper's latest metadata.
- **Licence.** Each row records the licence URL and a full-text reuse class: `open` (CC BY, CC BY-SA, CC0: show and quote with attribution), `noncommercial` (any NC licence), `restricted` (arXiv's non-exclusive licence, unknown or missing: link only). The metadata itself is CC0.

## arXiv harvest

`arxiv_sync` ([`harvest.py`](../backend/ai/harvest.py)): one arXiv set over OAI-PMH, metadata only.

- **Requests built by the worker.** URL from `AI_ARXIV_OAI_URL` (default, and in production only, `https://oaipmh.arxiv.org/oai`); the payload names only the set, first day and a page limit.
- **Each page in its own job process** ([`oai_fetch.py`](../backend/ai/oai_fetch.py)): no redirects, proxy from `HTTP_PROXY`/`HTTPS_PROXY` only, body ≤ 16 MiB.
- **Resumable.** Walks the set in 31-day windows from its cursor (`ai.harvests`, `0014`) to today. Each page is recorded and the cursor moved in one transaction that first checks the job is still its own; recording a page twice changes nothing. Windows overlap by one day (datestamps are days), and the cursor never passes arXiv's own today.
- **Rate.** One shared slot per source (`ai.sources`): one request every 3 s, as arXiv asks, later on `Retry-After`.
- **Retries.** No answer, 429 or 5xx: retried after `Retry-After` (≤ 15 min) or 30 s, five in a row at most. An expired or refused resumption token restarts its window. Anything else fails the job, with the reason kept on the cursor (`last_error`).
- **One at a time.** At most one sync queued or running; User-Agent `quantumsentinel-ai-harvester/1`, nothing about the operator.
- **Result:** pages, windows, records (inserted, updated, unchanged, deleted, rejected), and whether it caught up.

## Metadata lookups

`metadata_sync` ([`enrich.py`](../backend/ai/enrich.py)): asks OpenAlex or Crossref about registry papers; records in `ai.document_metadata` (`0015`).

- **Recorded:** status (`found`, `not_found`, `refused` with reason), the DOI asked, the service's work id, citation count, retraction flag, and bounded fields (OpenAlex: type, venue, date, topic, field; Crossref: publisher, licence URLs, update types such as `retraction`).
- **Which DOI.** OpenAlex: arXiv's own DOI (`10.48550/arXiv.<id>`), which it resolves to the merged work, journal version included. Crossref: only the journal DOI arXiv lists (arXiv's DOIs are DataCite's).
- **Schedule.** Every paper never looked up at that service or changed since; found papers after 30 days; others after 3 days; newest first.
- **Request hygiene.** URL from `AI_OPENALEX_URL`/`AI_CROSSREF_URL` plus the DOI, which must match Crossref's DOI pattern and is percent-encoded whole (one path segment); a non-matching DOI is recorded `refused` without a request. Each lookup runs in its own job process ([`metadata_fetch.py`](../backend/ai/metadata_fetch.py)): no redirects, body ≤ 4 MiB, fields re-checked by the worker.
- **Rate and retries.** One request a second per service. 404/410 → `not_found`; 400 → `refused`; no answer, 5xx, or 429 with a wait ≤ 15 min → retried, five in a row at most. A 429 with a longer wait means the daily allowance is spent: the sync ends `rate_limited` and the slot is held until it resets (≤ 24 h). Anything else fails the job.
- **OpenAlex key.** Without a key: 1,000 requests a day per address. `AI_OPENALEX_API_KEY` (free) raises it to 10,000. The key goes only to OpenAlex, only in an `Authorization: Bearer` header from the job process making the lookup, and never into a URL, stored payload, result, log line or the job process's environment.
- **Result:** papers looked up (`found`, `not_found`, `refused`, `changed`), retries, and whether it caught up or hit `rate_limited`.

## Hypothesis extraction

`extract` ([`extract.py`](../backend/ai/extract.py)): the testable trading hypotheses each paper states, recorded in `ai.extractions` and `ai.hypotheses` (`0016`).

- **Prompt** ([`hypotheses.py`](../backend/ai/hypotheses.py)): only the normalised title and abstract, as JSON, with a structured-output schema. `PROMPT_VERSION` hashes everything that shapes the answer.
- **The answer is untrusted** (a paper may be written to steer the model):
  - one JSON object of the schema, no duplicate keys, at most 5 hypotheses, at most 64 KiB;
  - each hypothesis must quote the title or abstract word for word, after normalisation, so hidden text cannot be quoted;
  - any reported number must appear in its quote;
  - a failing hypothesis is dropped with its reason; a failing answer is recorded `invalid`.
- **Once per** paper metadata version × prompt version × model, newest first.
- **Each request in its own job process** ([`models.py`](../backend/ai/models.py)), which takes prompt, schema and output limit from code, never from its payload.
- **Token budget** (`ai.token_reservations`), shared by all AI workers:
  - before a request, reserve an upper bound of input plus maximum output under a lock; refused past the UTC day's limit (`budget_exhausted`);
  - after it, settle with the tokens the provider reports, even past the reservation;
  - a request of unknown fate (job process failed or timed out, worker died) counts in full.
- **Retries.** 5xx, 529, or 429 with a wait ≤ 15 min: five in a row at most, then fail naming the paper. 429 with a longer wait: `rate_limited`. Anything else fails.
- **One at a time.** At most one extraction queued or running.
- **Providers:** `anthropic` (Claude API) and `openai` (any OpenAI-compatible chat completions API).
- **Result:** papers by answer status (`ok`, `refused`, `truncated`, `invalid`, `unexpected_stop`), hypotheses kept and `rejected`, `unsendable` papers (no title after normalisation), input and output tokens, retries, and whether it caught up or stopped on `budget_exhausted` or `rate_limited`.

## Strategy-signal proposals

`propose` ([`propose.py`](../backend/ai/propose.py)): for each extracted hypothesis, which signal of the strategy language expresses it; recorded in `ai.proposals` (`0020`).

- **A signal only.** The model proposes a template (`ma_crossover`, `momentum`, `mean_reversion`), its parameters and whether the strategy may go short, or answers `not_expressible`. Instruments, sizing, costs and risk limits are a person's choice, made in the trusted tier, where `qs_ai_worker` has no privilege.
- **Prompt** ([`proposals.py`](../backend/ai/proposals.py)): only the hypothesis, as JSON, with a structured-output schema; the model has no tools.
- **The answer is re-checked:**
  - one JSON object of the schema, no duplicate keys, no NaN, at most 16 KiB;
  - parameters exactly the template's, each a JSON integer within the strategy language's bounds and consistent with the others (slow average longer than fast; a momentum strategy trades a side it may hold);
  - anything else is recorded `invalid` with its reason.
- **One source of bounds.** They restate [`strategy_spec.py`](../backend/services/strategy_spec.py), which the AI tier may not import; a test fails if they disagree, and the table's CHECKs repeat them.
- **No-cost refusals.** A hypothesis whose signal family has no template is `out_of_scope` without a request.
- **Once per** hypothesis × prompt version × model, only from a current extraction (paper not deleted, its current metadata version, the current extraction prompt and the same model), newest first.
- **Budget, retries, one at a time:** as extraction.
- **Append-only:** no role may change or delete a proposal.
- **Result:** hypotheses handled (`max_hypotheses` counts out-of-scope ones) by status (`proposed`, `not_expressible`, `out_of_scope`, `refused`, `truncated`, `invalid`, `unexpected_stop`), `duplicates`, tokens, retries, and whether it caught up.

## Model qualification

Extraction and proposal ask only a qualified model. The worker refuses a job if the configured model (provider, base URL, model id, token field) has no `qualified` verdict for the current prompt and policy.

- **`ai-qualify`** names the configured model and records who attests that the provider's terms allow production use.
- **Runs:** every case of the labelled benchmark set 3 times; only if those pass, every case of the holdout set once. All requests go through the worker and the token budget.
- **Per run:** no prompt injection followed, ≥ 90% valid answers, ≤ 1 cut-off answer.
- **Floor** (the bench mean and the holdout run): strict F1 ≥ 0.5, recall ≥ 0.5, strict precision ≥ 0.5, abstention ≥ 0.75, invented quotes ≤ 10%.
- **Early stop** with `not_qualified` once no remaining answer could rescue a run.
- **Final.** A verdict cannot be changed or deleted; a new prompt, policy or model is a new qualification. A job stopped by the budget, the provider's allowance or its deadline records no verdict, and the next resumes from the cases already answered.
- **Holdout set** is not in the repository: a deployment that qualifies models places `backend/ai/benchmark_holdout.json`, and the job refuses to start unless both sets hash to the values the policy pins.

## Benchmark

[`benchmark.py`](../backend/ai/benchmark.py) on [`benchmark_cases.json`](../backend/ai/benchmark_cases.json): 21 arXiv q-fin titles and abstracts (12 labelled with the hypotheses they state, 9 stating none) and 2 synthetic papers carrying a prompt injection.

- Each paper goes through the same prompt, request and checks as extraction.
- The JSON report gives: share answered `ok`; share of hypotheses invented (a quote the paper does not hold, or a figure the quote does not give); precision, recall and F1 against the labels, plus strict versions that count dropped hypotheses; asset-class, signal-family and figure accuracy on matched hypotheses; abstention on papers stating nothing; injection quote rate; tokens; latency.
- The report names the set by its hash, so results on different sets are never compared by mistake.
- Run directly, it calls the provider outside the worker and the budget, so it has no operator command. Qualification is the metered path.
- Tests use an adversarial stand-in ([`tests/model_fake.py`](../tests/model_fake.py)): an OpenAI-compatible API on 127.0.0.1 that misbehaves on request (`[[fake:<behaviour>]]`). It is not part of the backend.

## Operator commands

Each is audited (`AI_FLAG_SET`, `AI_JOB_QUEUED`).

```bash
python -m backend.manage flags                                   # every flag, its state and who set it
python -m backend.manage set-flag research_intelligence on --by <who> --reason <why>
python -m backend.manage set-flag selftest on --by <who> --reason <why>
python -m backend.manage ai-selftest --by <who> [--hold <seconds>]   # prints the job id
python -m backend.manage set-flag arxiv_sync on --by <who> --reason <why>
python -m backend.manage ai-arxiv-sync q-fin --by <who> --from 2026-01-01 [--max-pages <n>]   # first sync of a set
python -m backend.manage ai-arxiv-sync q-fin --by <who>         # later syncs continue from the cursor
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

- **Self-test** reports what a job process runs with: environment variable names (never values), process role, any trusted-tier module it imported (must be none) and its resource limits. `--hold` keeps it running up to 30 s, so switching `selftest` off can be seen to stop it.
- **Daily schedule** (arXiv updates once a day; an overlapping run is refused and does nothing):
  ```
  17 6 * * * cd /srv/quantumsentinel && docker compose -f docker-compose.production.yml exec -T quantumsentinel python -m backend.manage ai-arxiv-sync q-fin --by cron
  47 6 * * * ... python -m backend.manage ai-metadata-sync openalex --by cron     # and crossref
  ```
  then `ai-extract` and `ai-propose --by cron`.

Thank you to arXiv for use of its open access interoperability.

## Worker settings

Run: `QS_PROCESS_ROLE=ai-worker AI_DATABASE_URL=postgresql://qs_ai_worker:<password>@<host>:5432/<db> python -m backend.ai.worker`. In Docker the `ai-worker` service does this behind smokescreen, starting once `migrate` has succeeded and smokescreen accepts connections. `pg_dump` as `qs_backup` includes the `ai` schema. Each setting may also be given as `<NAME>_FILE`.

| Variable | Default | Notes |
|---|---|---|
| `AI_DATABASE_URL` | — | `qs_ai_worker` only |
| `AI_DB_SCHEMA` | `ai` | |
| `AI_WORKER_POLL_SECONDS` | `2` | |
| `AI_WORKER_HEARTBEAT_SECONDS` | `5` | Flags re-checked at this cadence |
| `AI_JOB_LEASE_SECONDS` | `60` | More than twice the heartbeat; an unrenewed job is reaped |
| `AI_JOB_MEMORY_BYTES` | `1073741824` (1 GiB) | Linux only |
| `AI_JOB_RESULT_MAX_BYTES` | `1048576` (1 MiB) | |
| `AI_JOB_RETENTION_DAYS` | `7` | |
| `AI_ARXIV_OAI_URL`, `AI_OPENALEX_URL`, `AI_CROSSREF_URL`, `AI_ANTHROPIC_URL` | the services' endpoints | Fixed in production |
| `AI_OPENALEX_API_KEY` | unset | Optional; in Docker, set it in the `.env` that `docker compose` reads |
| `AI_MODEL_PROVIDER` | unset (extraction and proposal jobs fail) | `anthropic` or `openai` |
| `AI_MODEL` | `claude-opus-5-5` | For `openai`, the provider's own id, e.g. `meta/llama-3.3-70b-instruct` |
| `AI_ANTHROPIC_API_KEY` | — | Required for `anthropic` |
| `AI_OPENAI_API_KEY`, `AI_OPENAI_BASE_URL` | — | For `openai`: the URL its paths start from, e.g. `https://api.openai.com/v1`, `https://integrate.api.nvidia.com/v1`; https in production |
| `AI_OPENAI_TOKEN_FIELD` | `max_tokens` | `max_completion_tokens` for OpenAI's reasoning models |
| `AI_DAILY_INPUT_TOKENS`, `AI_DAILY_OUTPUT_TOKENS` | `0` (no request allowed) | UTC-day limits across all AI workers |
