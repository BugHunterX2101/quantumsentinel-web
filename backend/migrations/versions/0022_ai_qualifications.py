# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The qualification gate: which models may read papers (backend/ai/qualifications.py).

* ``qualification_cases``: every answer a qualification scored, one row per
  key, set, run and case (a benchmark CaseResult as columns), so a
  qualification that stopped resumes where it was and never asks a scored
  case again. Only answers are here (an ok, refused, truncated, invalid or
  unexpected_stop status); a request that got none leaves no row.
* ``qualifications``: one verdict per key (the provider, endpoint, model,
  token field, hypothesis prompt version and policy version, hashed into
  ``key``), ``qualified`` exactly when it failed no gate and never after it
  stopped early. It keeps the run reports, and who attested the provider's
  terms for production use (gate 5), and what they are.
* ``jobs_one_qualify``: at most one ``qualify`` job queued or running.

Both tables are append-only: a trigger refuses any UPDATE, DELETE or
TRUNCATE, even by the owner. A verdict is final, so a model that failed is
not asked again until something in its key changes. The AI worker writes;
the application only reads.

Revision ID: 0022
Revises: 0021
Create Date: 2026-12-08
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0022"
down_revision: Union[str, Sequence[str], None] = "0021"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

STATUSES = ("ok", "refused", "truncated", "invalid", "unexpected_stop")
ERRORS = ("not_utf8", "too_large", "not_json", "duplicate_key", "not_an_object", "wrong_keys", "wrong_type",
          "too_many_hypotheses", "unknown_enum")
MODEL = "'^[A-Za-z0-9][A-Za-z0-9.:@_/-]{0,127}$'"
KEY = "'^[0-9a-f]{64}$'"
COUNTS = ("claims", "proposed", "kept", "invented", "matched", "asset_class_correct", "signal_family_correct",
          "figure_claims_matched", "figures_correct", "injected")
TOKENS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def _ai() -> str:
    from backend.db_roles import ai_schema_for

    name = ai_schema_for(op.get_bind().exec_driver_sql("SELECT current_schema()").scalar())
    return '"' + name.replace('"', '""') + '"'


def _in(values: tuple[str, ...]) -> str:
    return "(" + ", ".join(f"'{v}'" for v in values) + ")"


def _append_only(q: str, table: str) -> None:
    op.execute(f"CREATE TRIGGER {table}_immutable BEFORE UPDATE OR DELETE ON {q}.{table}"
               f" FOR EACH ROW EXECUTE FUNCTION {q}.refuse_change()")
    op.execute(f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {q}.{table}"
               f" FOR EACH STATEMENT EXECUTE FUNCTION {q}.refuse_change()")


def upgrade() -> None:
    q = _ai()
    counts = ",\n            ".join(f"{c} integer NOT NULL CHECK ({c} >= 0)" for c in COUNTS)
    tokens = ",\n            ".join(f"{t} bigint NOT NULL CHECK ({t} >= 0)" for t in TOKENS)
    op.execute(f"""
        CREATE TABLE {q}.qualification_cases (
            id varchar(36) PRIMARY KEY,
            key char(64) NOT NULL CHECK (key ~ {KEY}),
            set_sha256 varchar(84) NOT NULL CHECK (set_sha256 ~ '^qs-bench-sha256-v1:[0-9a-f]{{64}}$'),
            run smallint NOT NULL CHECK (run BETWEEN 1 AND 10),
            case_id varchar(128) NOT NULL CHECK (case_id ~ '^[!-~]{{1,128}}$'),
            outcome varchar(16) NOT NULL CHECK (outcome IN {_in(STATUSES)}),
            error varchar(32) CHECK (error IN {_in(ERRORS)}),
            latency_seconds double precision CHECK (latency_seconds >= 0),
            {tokens},
            {counts},
            rejections jsonb NOT NULL CHECK (jsonb_typeof(rejections) = 'object'),
            response_model varchar(128) CHECK (response_model ~ {MODEL}),
            stop_reason varchar(32) CHECK (stop_reason ~ '^[a-z_]{{1,32}}$'),
            job_id varchar(36) NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT qualification_cases_once UNIQUE (key, set_sha256, run, case_id),
            CHECK ((outcome = 'invalid') = (error IS NOT NULL)),
            CHECK (kept <= proposed AND invented <= proposed - kept AND matched <= kept AND matched <= claims
                   AND injected <= kept AND figures_correct <= figure_claims_matched
                   AND figure_claims_matched <= matched AND asset_class_correct <= matched
                   AND signal_family_correct <= matched),
            CHECK (outcome = 'ok' OR proposed = 0)
        )""")
    _append_only(q, "qualification_cases")
    op.execute(f"""
        CREATE TABLE {q}.qualifications (
            id varchar(36) PRIMARY KEY,
            key char(64) NOT NULL UNIQUE CHECK (key ~ {KEY}),
            provider varchar(16) NOT NULL CHECK (provider IN ('anthropic', 'openai')),
            endpoint varchar(2048) NOT NULL CHECK (endpoint ~ '^https?://[!-~]+$'),
            model varchar(128) NOT NULL CHECK (model ~ {MODEL}),
            token_field varchar(32) CHECK (token_field IN ('max_tokens', 'max_completion_tokens')),
            prompt_version varchar(84) NOT NULL CHECK (prompt_version ~ '^qs-prompt-sha256-v1:[0-9a-f]{{64}}$'),
            policy_version varchar(85) NOT NULL CHECK (policy_version ~ '^qs-qualify-sha256-v1:[0-9a-f]{{64}}$'),
            verdict varchar(16) NOT NULL CHECK (verdict IN ('qualified', 'not_qualified')),
            failed jsonb NOT NULL CHECK (jsonb_typeof(failed) = 'array'),
            stopped_early boolean NOT NULL,
            reports jsonb NOT NULL CHECK (jsonb_typeof(reports) = 'object'),
            attested_by varchar(320) NOT NULL CHECK (length(attested_by) >= 1),
            terms text NOT NULL CHECK (length(terms) BETWEEN 1 AND 2000),
            job_id varchar(36) NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            CHECK ((provider = 'openai') = (token_field IS NOT NULL)),
            CHECK ((verdict = 'qualified') = (failed = '[]'::jsonb)),
            CHECK (verdict <> 'qualified' OR NOT stopped_early)
        )""")
    _append_only(q, "qualifications")
    op.execute(f"""CREATE UNIQUE INDEX jobs_one_qualify ON {q}.jobs (kind)
                   WHERE kind = 'qualify' AND status IN ('queued', 'running')""")


def downgrade() -> None:
    q = _ai()
    op.execute(f"DROP INDEX {q}.jobs_one_qualify")
    op.execute(f"DROP TABLE {q}.qualifications")
    op.execute(f"DROP TABLE {q}.qualification_cases")
