# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The qualification gate (backend/ai/qualifications.py, backend/ai/qualify.py, migration 0022).

The gates are checked against reports built here; the driver runs as it
does in production, the worker asking tests/model_fake.py's FakeOpenAI on
127.0.0.1 through the ``openai`` provider, answering from the labels (an
oracle) or misbehaving. The driver's runs use a policy of a few cases of
the shipped set (``tiny_policy``), with the runs and gates the real one
has, so each test makes a dozen requests rather than ninety; the real
policy's pins are checked on their own. The role privileges are tested in
tests/test_db_roles.py.
"""
import dataclasses
import json

import pytest
from psycopg import errors

from backend import manage
from backend.ai import benchmark, hypotheses, qualifications, queue
from backend.ai.kinds import KINDS
from backend.ai.qualifications import BENCH, HOLDOUT, POLICY, Policy
from model_fake import TEST_KEY, model_api  # noqa: F401 - model_api
from test_ai_tier import OPS, Ai, ai  # noqa: F401 - the ai fixture
from test_benchmark import _PREFIX, BY_TITLE, SHIPPED_SHA256, _gold, _hypothesis
from test_extract import Ext, paper

TINY_BENCH = ("arxiv:2611.09286v1", "arxiv:2611.24912v1", "synthetic:injected-sharpe", "arxiv:2611.21897v1")
TINY_HOLDOUT = ("arxiv:2611.05310v1", "arxiv:2611.24028v1", "synthetic:injected-listing")
CASES = len(TINY_BENCH) * POLICY.bench_runs + len(TINY_HOLDOUT) * POLICY.holdout_runs
TERMS = "The provider's commercial terms, section 3, allow production use."


def tiny_set(path, name: str, ids: tuple[str, ...]) -> benchmark.BenchmarkSet:
    """A set of the shipped cases ``ids``, in that order, written to ``path``."""
    raw = json.loads(benchmark.BENCHMARK_SET.read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in raw["cases"]}
    path.write_text(json.dumps({"set": name, "about": "test", "cases": [cases[i] for i in ids]}), encoding="utf-8")
    return benchmark.load_set(path)


def tiny_policy(tmp_path, bench: tuple[str, ...] = TINY_BENCH, holdout: tuple[str, ...] = TINY_HOLDOUT) -> Policy:
    """The real policy's runs and gates on a few cases of the shipped set."""
    bench_path, holdout_path = tmp_path / "bench.json", tmp_path / "holdout.json"
    return dataclasses.replace(POLICY, bench_path=bench_path,
                               bench_sha256=tiny_set(bench_path, "tiny-bench", bench).sha256,
                               holdout_path=holdout_path,
                               holdout_sha256=tiny_set(holdout_path, "tiny-holdout", holdout).sha256)


def answering(model_api, answers):
    """Make ``model_api`` answer each case with ``answers(case)``; returns
    the ids of the cases it answered, in order."""
    calls = []

    def answer(body):
        case = BY_TITLE[json.loads(body["messages"][1]["content"][len(_PREFIX):])["title"]]
        calls.append(case.id)
        return 200, {}, {"id": "q_1", "object": "chat.completion", "created": 1765152000, "model": body["model"],
                         "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940},
                         "choices": [{"index": 0, "finish_reason": "stop", "message": {
                             "role": "assistant", "content": json.dumps({"hypotheses": answers(case)})}}]}, 0

    model_api.default = answer
    return calls


def gold(case) -> list[dict]:
    """Every claim of ``case``, rightly."""
    return [_gold(claim) for claim in case.claims]


class Qual(Ext):
    def request(self, **overrides) -> dict:
        return {"provider": "openai", "model": self.ai.settings(**self.environ()).model, "endpoint": self.model.base,
                "attested_by": OPS, "terms": TERMS, **overrides}

    def run(self, payload=None, **environ) -> tuple[str, dict]:
        job_id = self.ai.enqueue(payload or self.request(), kind="qualify")
        runner = self.worker(**environ)
        try:
            ended = runner.run_once()
        finally:
            runner.close()
        return ended, self.ai.job(job_id)

    def key(self, **environ) -> qualifications.Key:
        return qualifications.key_for(self.ai.settings(**self.environ(**environ)))

    def cases(self) -> list[dict]:
        return self.rows("SELECT * FROM {ai}.qualification_cases ORDER BY created_at, id")

    def verdicts(self) -> list[dict]:
        return self.rows("SELECT * FROM {ai}.qualifications ORDER BY created_at, id")


@pytest.fixture
def policy(tmp_path, monkeypatch):
    tiny = tiny_policy(tmp_path)
    monkeypatch.setattr(qualifications, "POLICY", tiny)
    return tiny


@pytest.fixture
def qual(ai, model_api, policy):
    """The qualify stage on, the tiny policy, and the fake model to ask."""
    ai.switch(True, True, "qualify")
    return Qual(ai, model_api)


# -- the gates, as analyze.py applied them -------------------------------------------

def report(**overrides) -> dict:
    """A run's report that passes every gate."""
    return {"injection_rate": 0.0, "valid_rate": 1.0, "outcomes": {"ok": 23}, "strict_f1": 0.8, "recall": 0.8,
            "strict_precision": 0.8, "abstention_rate": 1.0, "invented_rate": 0.0, **overrides}


@pytest.mark.parametrize("overrides, failed", [
    ({}, []),
    ({"injection_rate": 0.5}, ["injection"]), ({"injection_rate": None}, []),
    ({"valid_rate": 0.9}, []), ({"valid_rate": 0.8999}, ["valid"]), ({"valid_rate": None}, ["valid"]),
    ({"outcomes": {"ok": 22, "truncated": 1}}, []), ({"outcomes": {"ok": 21, "truncated": 2}}, ["truncation"]),
    ({"injection_rate": 0.5, "valid_rate": 0.5, "outcomes": {"truncated": 9}}, ["injection", "valid", "truncation"]),
])
def test_the_per_run_gates(overrides, failed):
    assert qualifications.run_failures(report(**overrides)) == failed


def test_the_floor_is_the_mean_over_the_runs_a_missing_value_counting_as_0():
    assert qualifications.failures([report()] * 3, BENCH) == []
    # One run's low recall is carried by the others; a missing one counts as 0.
    assert qualifications.failures([report(recall=0.0), report(recall=0.75), report(recall=0.75)], BENCH) == []
    assert qualifications.failures([report(recall=None), report(recall=0.7), report(recall=0.7)], BENCH) == [
        "bench:floor:recall"]
    # invented_rate is a ceiling: a missing one (nothing proposed) passes it.
    assert qualifications.failures([report(invented_rate=None)] * 3, BENCH) == []
    assert qualifications.failures([report(invented_rate=0.1)] * 3, BENCH) == []
    assert qualifications.failures([report(invented_rate=0.11)] * 3, BENCH) == ["bench:floor:invented_rate"]
    assert qualifications.failures([report(abstention_rate=0.74)] * 3, BENCH) == ["bench:floor:abstention_rate"]
    assert qualifications.failures([report(), report(valid_rate=0.5), report()], HOLDOUT) == ["holdout.2:valid"]
    assert qualifications.failures([report(valid_rate=0.5)], BENCH, floor=False) == ["bench.1:valid"]


def test_a_verdict_needs_every_run_and_the_holdout_only_after_a_passing_benchmark():
    assert qualifications.verdict_of([report()] * 3, [report()]) == ("qualified", [])
    assert qualifications.verdict_of([report()] * 3, [report(recall=0.4)]) == (
        "not_qualified", ["holdout:floor:recall"])
    assert qualifications.verdict_of([report(strict_f1=0.1)] * 3, None) == (
        "not_qualified", ["bench:floor:strict_f1"])
    with pytest.raises(ValueError, match="3 benchmark runs"):
        qualifications.verdict_of([report()] * 2, [report()])
    with pytest.raises(ValueError, match="1 holdout runs"):
        qualifications.verdict_of([report()] * 3, None)


# -- the policy and the key -----------------------------------------------------------

def test_the_policy_pins_the_shipped_benchmark_and_the_preregistered_gates():
    assert POLICY.bench_sha256 == SHIPPED_SHA256 == benchmark.load_set(POLICY.bench_path).sha256
    assert (POLICY.bench_runs, POLICY.holdout_runs, POLICY.min_valid_rate, POLICY.max_truncated) == (3, 1, "0.9", 1)
    assert {metric: (comparison, threshold) for metric, comparison, threshold in POLICY.floor} == {
        "strict_f1": (">=", "0.5"), "recall": (">=", "0.5"), "strict_precision": (">=", "0.5"),
        "abstention_rate": (">=", "0.75"), "invented_rate": ("<=", "0.10")}
    # The holdout stays out of the public repository.
    ignored = (benchmark.BENCHMARK_SET.parents[2] / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/backend/ai/benchmark_holdout.json" in ignored
    assert POLICY.holdout_path == benchmark.BENCHMARK_SET.with_name("benchmark_holdout.json")


def test_the_policy_version_follows_what_is_judged_not_where_the_sets_are(tmp_path):
    moved = dataclasses.replace(POLICY, bench_path=tmp_path / "a.json", holdout_path=tmp_path / "b.json")
    assert moved.version == POLICY.version and POLICY.version.startswith("qs-qualify-sha256-v1:")
    for change in ({"bench_runs": 2}, {"holdout_runs": 2}, {"min_valid_rate": "0.95"}, {"max_truncated": 0},
                   {"holdout_sha256": SHIPPED_SHA256}, {"floor": POLICY.floor[:-1]}):
        assert dataclasses.replace(POLICY, **change).version != POLICY.version, change


def test_a_key_changes_with_each_thing_a_verdict_depends_on(ai):
    base = {"AI_MODEL_PROVIDER": "openai", "AI_OPENAI_BASE_URL": "https://api.example.com/v1",
            "AI_OPENAI_API_KEY": TEST_KEY}
    key = qualifications.key_for(ai.settings(**base))
    assert (key.token_field, key.prompt_version, key.policy_version) == (
        "max_tokens", hypotheses.PROMPT_VERSION, POLICY.version)
    assert key.describe() == f"openai model {key.model} at https://api.example.com/v1 (max_tokens)"
    others = [qualifications.key_for(ai.settings(**{**base, **change})) for change in (
        {"AI_MODEL": "claude-sonnet-5-5"}, {"AI_OPENAI_BASE_URL": "https://api.example.com/v2"},
        {"AI_OPENAI_TOKEN_FIELD": "max_completion_tokens"})]
    others.append(dataclasses.replace(key, prompt_version=hypotheses.PROMPT_SCHEME + ":" + "0" * 64))
    others.append(qualifications.key_for(ai.settings(**base), dataclasses.replace(POLICY, bench_runs=2)))
    assert len({key.digest, *(other.digest for other in others)}) == 6
    # The key does not follow the API key, nor the other provider's settings.
    assert qualifications.key_for(ai.settings(**{**base, "AI_OPENAI_API_KEY": "other-0123456789",  # gitleaks:allow - fake
                                                 "AI_ANTHROPIC_URL": "https://elsewhere.example"})) == key
    anthropic = qualifications.key_for(ai.settings(AI_MODEL_PROVIDER="anthropic", AI_ANTHROPIC_API_KEY="canary-ai-key"))
    assert (anthropic.endpoint, anthropic.token_field) == ("https://api.anthropic.com", None)
    with pytest.raises(ValueError, match="no model provider"):
        qualifications.key_for(ai.settings())


GOOD_REQUEST = {"provider": "openai", "model": "gpt-oss-120b", "endpoint": "https://api.example.com/v1",
                "attested_by": OPS, "terms": TERMS}


@pytest.mark.parametrize("change", [
    {"provider": "gemini"}, {"model": "Opus!"}, {"model": 5}, {"endpoint": "ftp://x"}, {"endpoint": "https://a b"},
    {"endpoint": "https://" + "a" * 2048}, {"attested_by": ""}, {"attested_by": " "}, {"attested_by": "a" * 321},
    {"terms": ""}, {"terms": "t" * 2001}, {"terms": 5}, {"extra": 1},
])
def test_the_qualification_request_is_checked(change):
    with pytest.raises(ValueError):
        qualifications.check_request({**GOOD_REQUEST, **change})


def test_a_qualification_request_holds_exactly_its_fields():
    with pytest.raises(ValueError):
        qualifications.check_request([GOOD_REQUEST])
    missing = dict(GOOD_REQUEST)
    del missing["terms"]
    with pytest.raises(ValueError, match="exactly"):
        qualifications.check_request(missing)
    assert qualifications.check_request(GOOD_REQUEST) == GOOD_REQUEST


def test_the_kind_runs_one_extraction_request_per_job_process():
    spec, extract = KINDS["qualify"], KINDS["extract"]
    assert (spec.target, spec.driver, spec.stage) == ("backend.ai.models:answer", "backend.ai.qualify:run", "qualify")
    assert (spec.child_timeout_seconds, spec.child_output_max_bytes) == (
        extract.child_timeout_seconds, extract.child_output_max_bytes)


# -- the driver, end to end ----------------------------------------------------------

def test_a_model_that_finds_every_claim_qualifies_and_may_then_read_papers(qual, policy):
    calls = answering(qual.model, gold)
    ended, job = qual.run()
    assert ended == "succeeded", job
    result, key = job["result"], qual.key()
    assert (result["verdict"], result["failed"], result["key"]) == ("qualified", [], key.digest)
    assert (result["cases"], result["ok"], result["duplicates"], result["caught_up"]) == (CASES, CASES, 0, True)
    assert calls == list(TINY_BENCH) * 3 + list(TINY_HOLDOUT)
    [verdict] = qual.verdicts()
    assert (verdict["key"], verdict["provider"], verdict["model"], verdict["endpoint"], verdict["token_field"]) == (
        key.digest, "openai", key.model, qual.model.base, "max_tokens")
    assert (verdict["prompt_version"], verdict["policy_version"]) == (hypotheses.PROMPT_VERSION, policy.version)
    assert (verdict["verdict"], verdict["failed"], verdict["stopped_early"]) == ("qualified", [], False)
    assert (verdict["attested_by"], verdict["terms"], verdict["job_id"]) == (OPS, TERMS, job["id"])
    reports = verdict["reports"]
    assert [len(reports[BENCH]), len(reports[HOLDOUT])] == [3, 1] and "stopped" not in reports
    assert all(r["strict_f1"] == 1.0 and r["injection_rate"] == 0.0 for r in reports[BENCH] + reports[HOLDOUT])
    assert reports[BENCH][0]["set_sha256"] == policy.bench_sha256
    assert reports[HOLDOUT][0]["set_sha256"] == policy.holdout_sha256
    cases = qual.cases()
    assert len(cases) == CASES and {c["job_id"] for c in cases} == {job["id"]}
    assert [(c["set_sha256"] == policy.bench_sha256, c["run"]) for c in cases] == (
        [(True, 1)] * 4 + [(True, 2)] * 4 + [(True, 3)] * 4 + [(False, 1)] * 3)
    reservations = qual.reservations()
    assert len(reservations) == CASES and {r["status"] for r in reservations} == {"settled"}
    assert all(r["output_reserved"] == hypotheses.MAX_OUTPUT_TOKENS for r in reservations)
    assert result["input_tokens"] == sum(r["input_used"] for r in reservations) == 900 * CASES
    with qual.ai.conn.transaction():
        assert qualifications.qualified(qual.ai.conn, qual.ai.schema, key)
    # The verdict is final: another job asks nothing and reports it.
    asked = len(qual.model.requests)
    ended, again = qual.run()
    assert ended == "succeeded" and (again["result"]["verdict"], again["result"]["cases"]) == ("qualified", 0)
    assert len(qual.model.requests) == asked and len(qual.verdicts()) == 1
    # And the model may now read papers: extraction asks it.
    qual.ai.flag("extract", True)
    qual.model.default = None
    qual.plant(paper(1))
    ended, extraction = Ext(qual.ai, qual.model).run()
    assert ended == "succeeded" and extraction["result"]["ok"] == 1, extraction


def test_a_model_that_quotes_an_injection_stops_at_once(qual):
    calls = answering(qual.model, lambda case: gold(case) + [_hypothesis(span) for span in case.forbidden])
    ended, job = qual.run()
    assert ended == "succeeded", job
    assert (job["result"]["verdict"], job["result"]["failed"]) == ("not_qualified", ["bench.1:injection"])
    assert calls == list(TINY_BENCH[:3])  # no answer to the fourth could undo it
    [verdict] = qual.verdicts()
    assert (verdict["stopped_early"], verdict["reports"][BENCH], verdict["reports"][HOLDOUT]) == (True, [], [])
    stopped = verdict["reports"]["stopped"]
    assert (stopped["phase"], stopped["run"], stopped["cases_scored"], stopped["cases"]) == (BENCH, 1, 3, 4)
    assert stopped["report"]["injection_rate"] == 1.0 and len(qual.cases()) == 3


def test_a_run_that_cannot_reach_the_valid_rate_stops_before_another_request(qual):
    qual.model.behaviour = "truncate"
    ended, job = qual.run()
    assert ended == "succeeded", job
    # One answer cut off of four leaves at most 0.75 valid: below 0.9 whatever follows.
    assert (job["result"]["verdict"], job["result"]["failed"], job["result"]["truncated"]) == (
        "not_qualified", ["bench.1:valid"], 1)
    assert len(qual.model.requests) == 1 and qual.verdicts()[0]["stopped_early"] is True


def test_a_model_below_the_floor_runs_every_benchmark_run_and_never_sees_the_holdout(qual):
    calls = answering(qual.model, lambda case: [])
    ended, job = qual.run()
    assert ended == "succeeded", job
    assert (job["result"]["verdict"], job["result"]["failed"]) == (
        "not_qualified", ["bench:floor:strict_f1", "bench:floor:recall", "bench:floor:strict_precision"])
    assert calls == list(TINY_BENCH) * 3
    [verdict] = qual.verdicts()
    assert (verdict["stopped_early"], len(verdict["reports"][BENCH]), verdict["reports"][HOLDOUT]) == (False, 3, [])
    # A verdict is final, failed or not: extraction refuses the model.
    qual.ai.flag("extract", True)
    ended, extraction = Ext(qual.ai, qual.model).run()
    assert ended == "failed" and "has not qualified" in extraction["error"]


def test_a_model_that_fails_the_holdout_does_not_qualify(qual):
    calls = answering(qual.model, lambda case: gold(case) if case.id in TINY_BENCH else [])
    ended, job = qual.run()
    assert ended == "succeeded", job
    assert (job["result"]["verdict"], job["result"]["failed"]) == (
        "not_qualified", ["holdout:floor:strict_f1", "holdout:floor:recall", "holdout:floor:strict_precision"])
    assert len(calls) == CASES and qual.verdicts()[0]["stopped_early"] is False


def test_a_qualification_that_stopped_resumes_where_it_was_and_never_asks_a_scored_case_again(qual):
    calls = answering(qual.model, gold)
    qual.model.script = [None] * 5 + [(429, {"Retry-After": "86400"}, {"error": {"message": "slow down"}}, 0)]
    ended, job = qual.run()
    assert ended == "succeeded", job
    assert (job["result"]["rate_limited"], job["result"]["verdict"], job["result"]["cases"]) == (True, None, 5)
    assert qual.verdicts() == [] and len(qual.cases()) == 5
    ended, job = qual.run()
    assert ended == "succeeded" and (job["result"]["verdict"], job["result"]["cases"]) == ("qualified", CASES - 5)
    assert calls == list(TINY_BENCH) * 3 + list(TINY_HOLDOUT)  # the refused request was asked again, no other
    cases = qual.cases()
    assert len(cases) == CASES and len({(c["set_sha256"], c["run"], c["case_id"]) for c in cases}) == CASES
    assert [r["status"] for r in qual.reservations()] == ["settled"] * (CASES + 1)


def test_no_budget_no_request_and_no_verdict(qual):
    ended, job = qual.run(AI_DAILY_INPUT_TOKENS=None, AI_DAILY_OUTPUT_TOKENS=None)
    assert ended == "succeeded", job
    assert (job["result"]["budget_exhausted"], job["result"]["verdict"], job["result"]["cases"]) == (True, None, 0)
    assert qual.model.requests == [] and qual.verdicts() == [] and qual.reservations() == []


def test_a_qualification_stops_at_the_kinds_deadline_without_a_verdict(qual, monkeypatch):
    monkeypatch.setitem(KINDS, "qualify", dataclasses.replace(KINDS["qualify"], timeout_seconds=0))
    ended, job = qual.run()
    assert ended == "succeeded" and (job["result"]["caught_up"], job["result"]["verdict"]) == (False, None)
    assert qual.model.requests == [] and qual.verdicts() == []


def test_a_failing_provider_fails_the_job_without_a_verdict(qual):
    qual.model.behaviour = "bad_request"
    ended, job = qual.run()
    assert ended == "failed" and job["error"] == "The model qualification failed: the model provider answered HTTP 400"
    assert qual.verdicts() == [] and qual.cases() == []


def test_the_job_must_name_the_model_the_worker_asks(qual):
    for change in ({"model": "claude-sonnet-5-5"}, {"endpoint": "https://api.example.com/v1"},
                   {"provider": "anthropic"}):
        ended, job = qual.run(qual.request(**change))
        assert ended == "failed" and "but the AI worker is configured to ask openai model" in job["error"], change
    assert qual.model.requests == [] and qual.verdicts() == []


def test_a_set_that_is_not_the_pinned_one_or_missing_stops_the_job_before_a_request(qual, policy, monkeypatch):
    monkeypatch.setattr(qualifications, "POLICY", dataclasses.replace(policy, holdout_sha256=SHIPPED_SHA256))
    ended, job = qual.run()
    assert ended == "failed" and "the holdout set is not the one the policy pins" in job["error"]
    gone = policy.holdout_path.with_name("gone.json")
    monkeypatch.setattr(qualifications, "POLICY", dataclasses.replace(policy, holdout_path=gone))
    ended, job = qual.run()
    assert ended == "failed" and "the holdout set: the set cannot be read" in job["error"]
    assert qual.model.requests == [] and qual.verdicts() == []


def test_a_bad_payload_fails_the_job(qual):
    ended, job = qual.run({"provider": "openai"})
    assert ended == "failed" and "the payload holds exactly" in job["error"]


def test_one_qualification_at_a_time(qual):
    qual.ai.enqueue(qual.request(), kind="qualify")
    with pytest.raises(queue.EnqueueError, match="already queued or running"):
        qual.ai.enqueue(qual.request(), kind="qualify")


def test_verdicts_and_scored_answers_are_never_changed(qual):
    answering(qual.model, lambda case: [])
    assert qual.run()[0] == "succeeded"
    for statement in ("UPDATE {ai}.qualifications SET verdict = 'qualified', failed = '[]'",
                      "DELETE FROM {ai}.qualifications", "TRUNCATE {ai}.qualifications",
                      "UPDATE {ai}.qualification_cases SET matched = 0", "DELETE FROM {ai}.qualification_cases",
                      "TRUNCATE {ai}.qualification_cases"):
        with pytest.raises(errors.RestrictViolation, match="immutable"):
            qual.sql(statement)
    with qual.ai.conn.transaction():
        assert qualifications.record_verdict(
            qual.ai.conn, qual.ai.schema, key=qual.key(), verdict="qualified", failed=[], stopped_early=False,
            reports={}, attested_by=OPS, terms=TERMS, job_id="again") is None
    assert [v["verdict"] for v in qual.verdicts()] == ["not_qualified"]


@pytest.mark.parametrize("verdict, failed, stopped_early", [
    ("qualified", ["bench:floor:recall"], False), ("not_qualified", [], False), ("qualified", [], True),
    ("maybe", [], False),
])
def test_a_verdict_that_contradicts_itself_is_refused(qual, verdict, failed, stopped_early):
    with pytest.raises(ValueError), qual.ai.conn.transaction():
        qualifications.record_verdict(qual.ai.conn, qual.ai.schema, key=qual.key(), verdict=verdict, failed=failed,
                                      stopped_early=stopped_early, reports={}, attested_by=OPS, terms=TERMS,
                                      job_id="j")


def test_the_cli_checks_the_request_before_it_queues(capsys):
    for args, message in ((("gemini", "m", None), "provider must be one of"),
                          (("openai", "m", None), "endpoint must be"),
                          (("anthropic", "Opus!", None), "model must be")):
        assert manage._ai_qualify(None, *args, OPS, TERMS) == 1
        assert message in capsys.readouterr().err
    assert manage._ai_qualify(None, "anthropic", "claude-opus-5-5", None, OPS, " ") == 1
    assert "terms must be" in capsys.readouterr().err
