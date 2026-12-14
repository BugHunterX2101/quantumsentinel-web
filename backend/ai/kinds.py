# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The kinds of AI job and the code each runs.

A kind's target is ``module:function`` under backend.ai. The function runs
in a job process (backend/ai/child.py) with no database connection and no
secret but the one its payload may carry (the OpenAlex API key, which only
the metadata_sync driver hands over, or the model provider's, which only the
extract, propose and qualify drivers do; no stored payload holds either); it takes
a payload and returns JSON. The job process refuses any
target not listed here.

A kind without a driver runs its target once, with the job's payload, and
the target's result becomes the job's result. A kind with a driver
(``module:function`` under backend.ai) is run by that function inside the
AI worker instead: it may run the target many times, one job process each,
and checks and records what they return (backend/ai/harvest.py).
"""
from __future__ import annotations

from dataclasses import dataclass

from . import flags


@dataclass(frozen=True)
class AiKind:
    name: str
    target: str
    stage: str
    # The whole job's deadline.
    timeout_seconds: float
    max_attempts: int = 1
    driver: str | None = None
    # Each job process's deadline (and CPU limit); the job's deadline if None.
    child_timeout_seconds: float | None = None
    # The most a job process may print; AI_JOB_RESULT_MAX_BYTES if None.
    child_output_max_bytes: int | None = None


KINDS: dict[str, AiKind] = {
    # Reports the job process's environment and loaded modules, so an
    # operator can see what an AI job runs with (manage ai-selftest).
    "ai_selftest": AiKind("ai_selftest", "backend.ai.selftest:run", "selftest", timeout_seconds=60),
    # Harvests one arXiv set's metadata into the document registry
    # (manage ai-arxiv-sync). Each job process fetches and parses one
    # OAI-PMH page; a full page parses to about 2.5 MB of JSON.
    "arxiv_sync": AiKind("arxiv_sync", "backend.ai.oai_fetch:fetch_page", "arxiv_sync",
                         timeout_seconds=6 * 3600, max_attempts=3, driver="backend.ai.harvest:run",
                         child_timeout_seconds=180, child_output_max_bytes=32 * 1024 * 1024),
    # Looks up the registry's documents at OpenAlex or Crossref
    # (manage ai-metadata-sync). Each job process makes one lookup and
    # returns a few fields of the work.
    "metadata_sync": AiKind("metadata_sync", "backend.ai.metadata_fetch:fetch_work", "metadata_sync",
                            timeout_seconds=6 * 3600, max_attempts=3, driver="backend.ai.enrich:run",
                            child_timeout_seconds=60, child_output_max_bytes=64 * 1024),
    # Reads hypotheses out of the registry's papers (manage ai-extract).
    # Each job process makes one model request; its output holds an answer
    # of at most hypotheses.MAX_OUTPUT_BYTES (and a few bytes) even when
    # every byte of it is escaped six-fold as JSON.
    "extract": AiKind("extract", "backend.ai.models:answer", "extract", timeout_seconds=6 * 3600,
                      max_attempts=3, driver="backend.ai.extract:run", child_timeout_seconds=180,
                      child_output_max_bytes=512 * 1024),
    # Proposes a strategy signal for each extracted hypothesis whose family
    # is a DSL template (manage ai-propose). Each job process makes one
    # model request; its answer is at most proposals.MAX_OUTPUT_BYTES.
    "propose": AiKind("propose", "backend.ai.models:answer", "propose", timeout_seconds=6 * 3600,
                      max_attempts=3, driver="backend.ai.propose:run", child_timeout_seconds=180,
                      child_output_max_bytes=128 * 1024),
    # Qualifies the configured model on the labelled sets (manage
    # ai-qualify, backend/ai/qualify.py). Each job process makes one model
    # request, the extract driver's own, so its output is bounded as there.
    "qualify": AiKind("qualify", "backend.ai.models:answer", "qualify", timeout_seconds=6 * 3600,
                      max_attempts=3, driver="backend.ai.qualify:run", child_timeout_seconds=180,
                      child_output_max_bytes=512 * 1024),
}
TARGETS = frozenset(kind.target for kind in KINDS.values())


def check(kinds: dict[str, AiKind]) -> None:
    """Raise RuntimeError unless every kind runs code under backend.ai and
    belongs to a known stage."""
    if not all(kind.target.startswith("backend.ai.") and kind.stage in flags.STAGES
               and (kind.driver is None or kind.driver.startswith("backend.ai."))
               for kind in kinds.values()):
        raise RuntimeError("every AI kind runs code under backend.ai and belongs to a known stage")


check(KINDS)
