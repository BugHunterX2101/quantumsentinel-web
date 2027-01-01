# Security Policy

## Cryptography

- **ML-KEM-768** (FIPS 203) is implemented via the pure-Python reference
  package `kyber-py`. **ML-DSA-65** (FIPS 204) uses OpenSSL's
  implementation through `cryptography` (>= 48, whose wheels bundle
  OpenSSL >= 3.5) when the installed build supports it, and the
  pure-Python `dilithium-py` otherwise; server keys in the expanded format
  of earlier releases also sign through `dilithium-py`. The pure-Python
  packages are spec-compliant but are **not constant-time / side-channel
  hardened**. Do not use this repo's crypto module for a production
  deployment handling real financial assets without a reviewed provider
  such as `liboqs` (via `python-oqs`) or a hardware-backed equivalent.
- **The production provider setting is a startup gate only.** With
  `ENVIRONMENT=production` the API, the research worker, the research
  evaluator and the strategy runtime refuse to start,
  and every PQC operation raises, unless `PQC_PROVIDER` is set to something
  other than `reference` and `PQC_PROVIDER_URL` is set
  (`backend/config.py`, `backend/crypto/pqc.py`). Nothing calls that URL yet:
  key encapsulation and signing still run in-process with the libraries
  above. Integrating a real liboqs/HSM adapter is the deployer's work.
- The hybrid handshake combines a classical X25519 ECDH exchange with
  ML-KEM-768 via HKDF-SHA256, so an attacker must break **both** primitives
  to recover a session key (defense against Harvest-Now-Decrypt-Later).
- **Handshake v2** (`QS-HANDSHAKE-V2`): the server signs a canonical JSON
  transcript of the full handshake (protocol version, all public keys,
  nonces, algorithm identifiers, and session context), not just a partial
  hash. Client nonces are consumed atomically with Redis `SET NX EX 300`
  (`qs:pqc:nonce:<sha256>`); a reused nonce gets 409. In production a Redis
  failure refuses the handshake instead of falling back to a per-process
  check.
- **Server identity pinning**: when `TRUSTED_SERVER_DSA_FINGERPRINT` is set,
  the API, the research worker, the research evaluator and the strategy
  runtime refuse to start unless the server's
  ML-DSA-65 key has exactly that fingerprint (SHA-256 of the public key).
  The browser additionally pins the first fingerprint it sees in
  `localStorage`; a later mismatch marks the handshake untrusted (hard
  failure, not a warning) until the user deliberately re-pins after a
  verified rotation.
- **Scope of the handshake**: the hybrid X25519 + ML-KEM-768 handshake is a
  research prototype. Key encapsulation, derivation and transcript signing
  run on the server; the browser holds no ML-KEM key and does not verify
  ML-DSA signatures. Browser sessions are protected by TLS and HttpOnly
  cookies, not by the handshake's session key.
- Production trade orders use a deterministic `QS-ORDER-V1` canonical payload,
  client-held ML-DSA-65 signing key, bounded expiry, and one-time nonce. In
  development, an order without such a signature gets a clearly labelled
  server attestation, so it is never confused with client authorisation.
- **Signing keys**: a user enrols the public half of a key pair made on their
  own device (`POST /api/security/signing-keys`): from a browser session, with
  the account's password (failed attempts count towards the login lockout) and
  the key's signature over a statement that names the user and the key. The
  server never has the private half, and a database check refuses an enrolled
  key with one. The pair the server makes for each user at registration does
  not sign orders. A key is enrolled once: a revoked one stays revoked.
  The web page makes its key with Web Crypto and keeps it in IndexedDB as a
  non-extractable key object (`frontend/signing.js`): a script on the page
  cannot copy it, though it could sign with it while the page is open. The
  page writes the signed text itself and does not sign text the server sends.
  For a canary's mandate the limits are those the user asked for; the scale,
  currency rate and time come from the server. The page shows the limits, the
  scale, what it comes to and the end before it signs, and signs nothing if
  the server's text differs from its own.
- Order retries use `Idempotency-Key`; reusing a key with a different payload
  is rejected. The key is stored in the same transaction as the order, so a
  server that stops half way leaves both or neither, and a retry after that
  cannot place the order twice. Audit entries are ML-DSA signed and linked in a signed SHA-256
  hash chain to make modification, deletion, or reordering detectable.
- **Per-message AEAD**: `backend/crypto/message_protocol.py` implements
  AES-256-GCM with sequence-number replay protection over a handshake
  session key. It is a library module; no endpoint uses it yet.

## Authentication & session management

- **HttpOnly cookie-based auth**: the access and refresh tokens (JWT, RS256)
  are delivered as `HttpOnly` cookies with `SameSite=Strict` (configurable
  through `COOKIE_SAMESITE`), marked `Secure` in production. JavaScript never
  sees them, which removes XSS-based token theft. Only the `qs_csrf` cookie is
  readable by the page, by design.
- **Refresh-token rotation with family reuse detection**: refresh tokens are
  stored in PostgreSQL (durable) with a Redis cache (fast lookup). If a
  refresh token is used twice (reuse detection), the entire token family
  is revoked, preventing stolen-token replay.
- **CSRF**: state-changing requests authenticated by cookie must carry an
  `X-CSRF-Token` header. The token is an HMAC-SHA256 (keyed with
  `CSRF_SECRET`) over the user id and its issue time, valid for 24 hours, and
  is accepted only for the user whose access token made the request. The
  `qs_csrf` cookie is never accepted in place of the header: a browser
  attaches cookies to cross-site requests, but only same-origin script (or a
  passing CORS preflight) can set the header.
- **Browser-session-only actions**: accepting a model's strategy proposal
  (`POST /api/research/proposals/{id}/accept`) requires the `qs_access`
  cookie and this session's CSRF header, and refuses a bearer token or an
  API key with 401 even when valid, so a credential held by a script cannot
  turn AI output into a strategy. Approving a validated strategy version
  and withdrawing an approval (`POST /api/research/strategy-approvals` and
  `.../{id}/withdraw`) are refused the same way, and so are starting and
  stopping a shadow deployment (`POST /api/research/strategy-deployments`
  and `.../{id}/stop`). This enforces the transport, not a human:
  a script driving the user's own logged-in browser passes. Proposal text
  (rationale, hypothesis statement and quote) is model output and is
  returned as data, never markup; a UI must render it as text.
- **HMAC-signed API requests**: SDK/trading clients can authenticate via
  `X-QS-KEY-ID`, `X-QS-TIMESTAMP`, `X-QS-NONCE`, `X-QS-SIGNATURE` headers.
  The signature is the hex HMAC-SHA256, keyed with the API key's secret, of
  `METHOD||path||timestamp||nonce||sha256hex(body)`: the five fields joined by
  a literal `||`, the method upper-cased. The timestamp must be within ±30
  seconds. The nonce is consumed (Redis `SET NX EX 300`) only after the
  signature verifies, so forged requests cannot burn a client's nonces.
- **Rate limiting**: every HTTP request is counted per principal and path in
  a 60-second window held in Redis (`qs:rate:*`), which all API workers
  share. `/api/auth/*` allows 10 requests a minute per client address; every
  other path allows 240 a minute per user, SDK key, or (unauthenticated)
  client address. In production a request is refused with 503 when Redis is
  unreachable; outside production the API falls back to a per-process window.
- **Login lockout**: 5 failed logins for one email from one client address
  within 15 minutes lock that pair out for 15 minutes.
- **Client address**: the API takes the client address (rate limits, lockout,
  audit records) from `X-Forwarded-For`, which it trusts from any peer
  (`FORWARDED_ALLOW_IPS: "*"` in `docker-compose.production.yml`). That is safe
  only because the API port is not published and the bundled nginx replaces
  the header with the address of the connection it accepted. A proxy that
  appends to a client-supplied header instead would let clients choose their
  address. Behind a load balancer or CDN, configure nginx's `set_real_ip_from`
  and `real_ip_header` so that `$remote_addr` is still the client.

## Audit trail

- **Signing key history**: all server ML-DSA signing keys are recorded in the
  `server_signing_keys` table with fingerprints and activation/retirement
  timestamps. Each audit log entry and chain link records `signing_key_id`
  for historical verification across key rotations.
- **Chain ordering**: an append takes a PostgreSQL transaction-scoped advisory
  lock (`pg_advisory_xact_lock`), reads the chain head, and writes the next
  links in sequence after it. Concurrent writers in every process and
  container therefore serialise on one lock, and the lock is released when
  the links commit. Pending events are appended in batches, one lock per
  batch.
- An operator's halt of a user or of their deployment is a kill switch beside
  the user's own, so the user cannot clear it. An operator can clear both.
- Kill switches are stored in Redis (`qs:risk:kill:*`) for multi-worker
  consistency and audit-logged for compliance. Every process goes by Redis
  alone, so a switch set through one and cleared through another is cleared
  everywhere. A switch covers everything, one user, one asset or one strategy
  deployment. It refuses new orders, and the resting ones it covers are held
  unfilled until it is cleared. A deployment's order is checked against all
  four again in the transaction that stores it. In production no order is
  accepted or filled from the book while Redis cannot be read.

## Frontend security

- **No unsanitized data reaches innerHTML**: the auth screen, dashboard,
  trading, portfolio and security views render via the DOM API
  (`createElement`, `textContent`, `replaceChildren`) or pre-escape any
  server/API string through `escapeHtml()` before it is interpolated into a
  template string. The Research and Lab result panels build their markup
  with `innerHTML` template strings for layout convenience, but the values
  interpolated there are server-computed numbers/labels (Sharpe ratios,
  p-values, metric names) — never raw user or third-party text — so this is
  a rendering-convenience choice, not an unescaped-user-input path.
- **Content Security Policy (CSP)**, sent by the API on every response:
  - `default-src 'self'` — anything not listed below is same-origin only.
  - `script-src 'self'` — only same-origin scripts; no `unsafe-inline` or
    `unsafe-eval`. Three.js is self-hosted (`frontend/vendor`, npm tarball
    verified against its published sha512 integrity), so no third-party
    script host is trusted.
  - `style-src 'self' 'unsafe-inline' https://fonts.googleapis.com` — the
    Research/Lab result panels and parts of the base markup use inline
    `style="..."` attributes rather than a stylesheet, so `unsafe-inline` is
    required here for those views to render at all. This does not reopen the
    script-injection surface `script-src` closes: inline styles cannot
    execute JavaScript, only affect presentation.
  - `font-src 'self' https://fonts.gstatic.com data:` — Google Fonts only.
  - `connect-src 'self' wss: https://api.github.com https://api.pwnedpasswords.com`
    in production; development also allows `ws:`.
  - `img-src 'self' data:` — inline data URIs for icons/avatars.
  - `object-src 'none'` — blocks plugins.
  - `frame-ancestors 'none'` — prevents clickjacking.
  - `form-action 'self'` — prevents form hijacking.
  - `base-uri 'self'` — prevents `<base>` tag injection.
- **Other response headers**: `X-Content-Type-Options: nosniff`,
  `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` and a
  `Permissions-Policy` that disables camera, microphone and geolocation.
  The bundled nginx accepts TLS 1.3 only and adds
  `Strict-Transport-Security: max-age=63072000; includeSubDomains`.
- **WebSocket hardening** (`/api/signals/stream`):
  - authentication is the HttpOnly `qs_access` cookie only; tokens are never
    accepted in the URL or subprotocol;
  - the `Origin` header must be one of `CORS_ORIGINS`, else the socket is
    closed with 4401;
  - at most 3 connections per user across all workers, counted in Redis
    (`qs:ws:conn:<user>`, expiring after 120 seconds unless a live connection
    refreshes it; a slot is taken in one atomic script); a fourth is closed
    with 4429, and in production so is any connection while Redis is
    unreachable;
  - the socket is closed with 4401 when the access token expires or the
    account is deactivated, and the client reconnects with its refreshed
    cookie;
  - a client message over 64 KB closes the socket with 1009;
  - every push carries a sequence number for gap detection.
  There is no idle timeout: an authenticated connection stays open until its
  token expires.

## Container security

- Dockerfile runs as non-root `app` user (UID 10001).
- Production compose: the application services (`quantumsentinel`,
  `research-worker`, `research-evaluator`, `strategy-runtime`, `migrate`,
  `provision`) share
  `read_only: true` (with
  tmpfs for `/tmp` and `/var/run`), `security_opt: ["no-new-privileges:true"]`
  and `cap_drop: ["ALL"]`. `postgres`, `redis`, `nginx` and the backup
  services also run with `no-new-privileges` and every capability dropped;
  nginx adds back only `NET_BIND_SERVICE`, `CHOWN`, `SETUID` and `SETGID`.
- Memory limits: `mem_limit: 2g` for the API and `1g` each for the research
  worker, the research evaluator and the strategy runtime.
- The database is on an internal network with no route out, and nginx is not
  on it. The research evaluator, which grades strategies on sealed holdout
  data, is on that network alone and mounts the dataset blobs read-only.
- A holdout grade is kept only in `holdout_evaluations`, which only the
  research evaluator writes and the research worker cannot read. The job
  result and the audit event, which the research worker can read, carry
  pass or fail only. Each strategy version gets one attempt per holdout
  start, spent before any data is read.
- A strategy approval (`strategy_approvals`) is append-only and only the
  API can write it. Foreign keys tie each approval to a passing verdict and
  a passing holdout grade of the same user and version, with their signed
  manifests, so even the API's role cannot record an approval its evidence
  does not support.
- A strategy deployment (`strategy_deployments`) is append-only and only
  the API can write it; of the workers only the strategy runtime can read
  it. A foreign key ties each start to an approval row of the same user and
  version, and the last row of a version is its stop flag.
- A deployment can place orders only under a mandate (`strategy_mandates`):
  a statement its user signed with a key of their own, which names the
  deployment and limits the currency, the value of a buy, the orders in a
  session and the time. The signature is checked again, and the limits are
  read from the signed text, in the transaction that stores each order.
  The order must also be one its session recorded in `shadow_orders`: the
  same side and at most that quantity. A sale is only of shares the
  deployment bought itself, and a user's deployments together place at most
  30 orders a minute (a few more if they arrive at the same moment).
  Stopping the deployment or revoking the key ends it. The server
  signs the order, which names the mandate. The API places these orders
  itself (`canary_orders.py`); the strategy runtime can neither place one nor
  read what became of it.
- Such a deployment, a canary, starts only from a shadow deployment of the
  same version with 20 sessions in a row on time, after an operator other
  than its user approved the request (`canary_requests`, `canary_decisions`;
  the database refuses one's own approval), and with that user's signature
  over the mandate. All of it is checked again in the transaction that starts
  it. `CANARY_SELF_APPROVAL=true` lets a user do without the approval 24 hours
  after asking, but only while no other user is an operator. Whoever can write
  the database or set roles as the server does can get around this.
- Such an order fills at a later close (`close_orders.py`). Until then it can
  be cancelled; after it nobody can, since they could have seen the price.
  Whether it was stopped, its key revoked or a kill switch set is settled
  once, by the first sweep after the close; an order no sweep found within
  15 minutes expires. The close comes from the strategy runtime, so the API
  reads it itself as well, with the one the order was sized at, and books
  nothing that differs by more than 1% or lies more than 10% from it. A
  deployment stopped after the close records none; its executed order is
  then booked at the API's own reading, so stopping takes nothing back.
- The strategy runtime, which runs the shadow sessions of started
  deployments, connects as `qs_runtime`. It holds no privilege on `trades`,
  `positions`, `order_security_records` or the paper account's tables
  (`paper_accounts`, `paper_balances`, `paper_entries`), so the database
  refuses any order it might place; it claims and finishes only
  its own tier's jobs, can neither queue nor delete one, and holds none of
  the API's secrets. Its sessions read past the dataset holdouts, but it
  holds no privilege on the holdout tables, and a session that applied or
  reported a holdout is refused. It records a session only while its
  deployment runs, checked under the version's lock; sessions and their
  orders are append-only, and the database stamps them with its own clock.
- The AI tier (`backend/ai`), which will handle untrusted input such as
  paper metadata, runs as `qs_ai_worker`: a role with no privilege on the
  application schema, not even `USAGE`, whose tables are in a schema of
  their own. It imports no trusted module (`backend/config.py` refuses to
  load under its process roles), refuses the trusted tier's secrets in
  production, and runs each job in a process with an allow-listed
  environment and no database connection. Every stage is behind feature
  flags that start off and are checked while a job runs.
- In Docker the AI worker shares no network with the API, redis, nginx or
  the research services, and has no route to the internet of its own. Its
  only way out is the smokescreen egress proxy, built from a pinned
  release. Smokescreen forwards only to `oaipmh.arxiv.org`,
  `api.openalex.org`, `api.crossref.org` and `api.anthropic.com` and
  refuses every other host,
  and any private, loopback or link-local address (cloud metadata
  included), with 407. It logs every decision. The AI worker loads no env
  file, so it holds no secret but its own database password and, if the
  operator sets them, OpenAlex's free API key and the key of the research
  model's provider (the Claude API, or an OpenAI-compatible API). A model
  key reaches a job process only in its stdin payload, and the request
  follows no redirect. An OpenAI-compatible provider's base URL is the
  operator's choice (https in production); its host is reachable only once
  the operator adds it to smokescreen's allow-list.
- Paper metadata from the internet is parsed only in an AI job process,
  and only if it is UTF-8 with no DTD, so no XML entity can be declared or
  expanded. The AI worker checks every field of the job's result again
  (formats, lengths, control and bidirectional characters) before it
  writes the document registry; a malformed record is dropped, not
  stored. No role may delete a document, and the application only reads
  them.
- The arXiv harvest sends only requests the AI worker builds itself, to
  the one OAI-PMH URL its settings name (fixed in production); a job's
  payload names a set, a date and a page limit, never a URL. The job
  process that fetches a page follows no redirect, uses only the proxy in
  its environment and refuses a body over 16 MiB. Every worker shares one
  rate slot per source, so the tier never sends arXiv more than one
  request every 3 s, and the requests carry a generic User-Agent with no
  operator detail.
- The metadata lookups likewise send only requests the AI worker builds,
  to the OpenAlex or Crossref URL its settings name (fixed in production).
  The DOI in a URL must match Crossref's DOI pattern and is percent-encoded
  whole, so it cannot add a path segment, a query or a fragment. The job
  process follows no redirect and refuses a body over 4 MiB, and the
  worker checks every field it returns before recording it. The OpenAlex
  API key, when set, reaches only the job process of an OpenAlex lookup,
  through its standard input, and leaves it only in an `Authorization`
  header to OpenAlex (over TLS through smokescreen). It must be 8 to 128
  letters, digits, `-` or `_`, so it cannot inject a header. It is in no
  URL, job environment, stored payload, result or log line, and no error
  message repeats it.

## CI security pipeline

| Scanner       | Purpose                              | Fails the build on |
|---------------|--------------------------------------|--------------------|
| **Bandit**    | Python static analysis (SAST)        | High severity with high confidence (the uploaded report lists medium and above) |
| **pip-audit** | Dependency CVE scanning              | Any known vulnerability |
| **Gitleaks**  | Secret detection across git history  | Any finding |
| **Semgrep**   | SAST (`p/python`, `p/security-audit`, `p/owasp-top-ten`) | Any finding |
| **Trivy**     | Container image vulnerability scan   | Critical/High with a fix available |

## Known simplifications vs. the full architecture spec

- One API service (gunicorn running `WEB_CONCURRENCY` uvicorn workers) and
  one research-worker service, which runs each research job in a child
  process that holds no secrets, instead of 4 microservices (API Gateway /
  Rust Signal Engine / Trading Engine / PQC Crypto Service).
- The portable web mode encrypts user PQC private keys at rest with
  `PRIVATE_KEY_ENCRYPTION_KEY`. A production mobile client should generate
  private keys on-device and never upload them from a Secure Enclave or
  Android Keystore.
- JWT uses RS256. In production the API refuses to start without
  `JWT_PRIVATE_KEY` and `JWT_PUBLIC_KEY`; rotate them through a
  key-management system.
- Login lockout state lives in each API worker's memory, not in Redis: with
  `WEB_CONCURRENCY` workers a client can make up to that many times the
  failed attempts before every worker has locked it out, and a restart
  clears the lockout. The Redis-backed limit of 10 requests a minute on
  `/api/auth/*` applies regardless.
- The server's audit-signing identity comes from `SERVER_DSA_PRIVATE_KEY`
  and `SERVER_DSA_PUBLIC_KEY`, which production requires; outside production
  a process without them generates an ephemeral key at start. The keys are
  environment values: hold them in an HSM/KMS before relying on them for
  real assets.

## Deployment baseline

- Set `ENVIRONMENT=production`. The API then refuses to start without
  `DATABASE_URL` (PostgreSQL only), `REDIS_URL`, `JWT_PRIVATE_KEY` and
  `JWT_PUBLIC_KEY`, `SERVER_DSA_PRIVATE_KEY` and `SERVER_DSA_PUBLIC_KEY`,
  `PRIVATE_KEY_ENCRYPTION_KEY`, `WEBHOOK_ENCRYPTION_KEY`,
  `REFRESH_TOKEN_SECRET`, `CSRF_SECRET`, `PQC_PROVIDER`/`PQC_PROVIDER_URL`
  (see Cryptography), or with `*` in `CORS_ORIGINS`. Also set explicit
  `ALLOWED_HOSTS`.
- Terminate TLS 1.3 at a reverse proxy; do not expose the API port directly
  to the public internet. The bundled nginx does both.
- Use a managed secret store and a hardened liboqs/HSM crypto service for
  production. This repository remains paper-trading only.
- `docker-compose.production.yml` provides the operational baseline, but
  certificate issuance/renewal, secret-manager integration, alert routing,
  off-host backup replication, penetration testing, and formal compliance
  evidence must be owned by the deploying organization.

## Reporting a vulnerability

> **Please do NOT open a public GitHub issue for security vulnerabilities.**

If you discover a security vulnerability, please report it responsibly:

1. **GitHub Security Advisory** (preferred): use the
   [private security advisory](https://github.com/BugHunterX2101/quantumsentinel-web/security/advisories/new)
   feature to report privately.
2. **Email**: contact the maintainer directly at the email listed in the
   GitHub profile.

### What to include

- A clear description of the vulnerability and its potential impact.
- Steps to reproduce (proof-of-concept code or screenshots if applicable).
- Affected version(s) and component(s).
- Suggested fix or mitigation (if you have one).

### Response timeline

| Action                    | Target      |
|---------------------------|-------------|
| Acknowledgement           | 48 hours    |
| Initial triage            | 5 days      |
| Fix released (critical)   | 7 days      |
| Fix released (high)       | 14 days     |
| Fix released (medium/low) | 30 days     |

We will credit reporters in the release notes unless anonymity is requested.
