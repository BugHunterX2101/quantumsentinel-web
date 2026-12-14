# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Qualify the configured model on the labelled sets: the qualify driver.

The AI worker runs this for a ``qualify`` job (backend/ai/kinds.py, manage
ai-qualify) with the payload ``{"provider", "model", "endpoint",
"attested_by", "terms"}`` (qualifications.check_request). The job names the
model the operator means to qualify; the AI worker must be the one
configured to ask it (AI_MODEL_PROVIDER, AI_MODEL and that provider's base
URL), or the job fails without a request. If the model's key
(qualifications.key_for) already has a verdict, the job succeeds with it
and asks nothing: a verdict is final.

Otherwise it loads both sets of the policy (qualifications.POLICY) and
fails unless each hashes to the pinned value, then asks every case of each
run as the extract driver asks a paper: hypotheses.prompt_for, the request
path of extract.Asker (a reservation of extract.input_token_bound and
hypotheses.MAX_OUTPUT_TOKENS, one job process, every request ending in one
ledger action, failures retried as there), then, in one transaction that
makes sure the job is still its own, the reservation settled and the answer
scored (benchmark.score_reply) and recorded (qualifications.record_case).
A case already recorded for the key, set and run is not asked again, so a
job that stopped resumes where it was.

The runs: ``bench_runs`` of the benchmark set, then, only if they pass
every gate, ``holdout_runs`` of the holdout set. Before each case it pads
the run with the best answer each unasked case could get (ok, no
hypothesis, so no injection and no cut-off); if even that run fails a
per-run gate (1 to 3), no answer can rescue it, and the qualification stops
there with ``not_qualified`` and ``stopped_early``. A run that fails a
per-run gate with runs of its set still to go stops it too. The floor
(gate 6) is a mean over the runs, so it is judged only once they are all
done. The verdict (qualifications.verdict_of) is recorded with the job's
completion, in one transaction.

A job that ends without a verdict records none, and the next one resumes:
the daily token budget spent (``budget_exhausted``), the provider's
allowance spent (``rate_limited``), the kind's deadline, or a failure (a
request that kept failing, a reply that cannot be read).
"""
from __future__ import annotations

import time

from . import benchmark, extract, hypotheses, qualifications, queue
from .qualifications import BENCH, HOLDOUT

COUNTS = ("cases", *hypotheses.STATUSES, "duplicates", "input_tokens", "output_tokens")


class _Qualify(extract.Asker):
    WHAT = "model qualification"
    PROMPT_VERSION = hypotheses.PROMPT_VERSION
    COUNTS = COUNTS
    NEEDS_QUALIFICATION = False

    check_payload = staticmethod(qualifications.check_request)

    def __init__(self, worker, job: dict, spec):
        super().__init__(worker, job, spec)
        self.policy = qualifications.POLICY
        self.key: qualifications.Key | None = None
        self.verdict: str | None = None
        self.failed: list[str] | None = None

    def result(self, caught_up: bool, budget_exhausted: bool = False, rate_limited: bool = False) -> dict:
        return {**super().result(caught_up, budget_exhausted, rate_limited),
                "key": None if self.key is None else self.key.digest, "verdict": self.verdict,
                "failed": self.failed}

    def loop(self, request: dict, deadline: float) -> str:
        self.key = key = qualifications.key_for(self.settings, self.policy)
        named = (request["provider"], request["model"], request["endpoint"])
        if named != (key.provider, key.model, key.endpoint):
            return self.fail(f"the job names {named[0]} model {named[1]} at {named[2]}, but the AI worker is "
                             f"configured to ask {key.describe()}")
        with self.conn.transaction():
            found = qualifications.verdict(self.conn, self.schema, key)
        if found is not None:
            self.verdict, self.failed = found["verdict"], found["failed"]
            return self.complete(caught_up=True)
        sets = {}
        for phase in (BENCH, HOLDOUT):
            try:
                sets[phase] = benchmark.load_set(self.policy.path(phase))
            except benchmark.BenchmarkSetError as exc:
                return self.fail(f"the {phase} set: {exc}")
            if sets[phase].sha256 != self.policy.sha256(phase):
                return self.fail(f"the {phase} set is not the one the policy pins ({self.policy.sha256(phase)})")

        reports: dict = {BENCH: [], HOLDOUT: []}
        for phase in (BENCH, HOLDOUT):
            if phase == HOLDOUT and qualifications.failures(reports[BENCH], BENCH, self.policy):
                return self.finish(*qualifications.verdict_of(reports[BENCH], None, self.policy), False, reports)
            bench, runs = sets[phase], self.policy.runs(phase)
            for run in range(1, runs + 1):
                outcome = self.run_set(phase, bench, run, deadline)
                if outcome is None:
                    return self.complete(caught_up=False)
                results, hopeless = outcome
                report = benchmark.report(bench, results, provider=key.provider, model=key.model)
                gates = hopeless or qualifications.run_failures(report, self.policy)
                if hopeless or (gates and run < runs):
                    reports["stopped"] = {"phase": phase, "run": run, "cases_scored": len(results),
                                          "cases": len(bench.cases), "report": report}
                    return self.finish("not_qualified", [f"{phase}.{run}:{gate}" for gate in gates], True, reports)
                reports[phase].append(report)
        return self.finish(*qualifications.verdict_of(reports[BENCH], reports[HOLDOUT], self.policy), False,
                           reports)

    def hopeless(self, bench: benchmark.BenchmarkSet, results: dict[str, benchmark.CaseResult]) -> list[str]:
        """The per-run gates this run fails even if every unasked case gets
        the best answer it could (ok, no hypothesis); none while it can pass."""
        if len(results) == len(bench.cases):
            return []
        padded = [results.get(case.id) or benchmark.CaseResult(case.id, "ok", claims=len(case.claims))
                  for case in bench.cases]
        report = benchmark.report(bench, padded, provider=self.key.provider, model=self.key.model)
        return qualifications.run_failures(report, self.policy)

    def run_set(self, phase: str, bench: benchmark.BenchmarkSet, run: int,
                deadline: float) -> tuple[list[benchmark.CaseResult], list[str]] | None:
        """One run of a set: its results in the set's order and no gate, or
        the results so far and the per-run gates no answer can pass any more.
        None at the deadline."""
        with self.conn.transaction():
            recorded = qualifications.recorded_cases(self.conn, self.schema, self.key, bench.sha256, run)
        results = {case_id: benchmark.CaseResult(**fields) for case_id, fields in recorded.items()}
        for case in bench.cases:
            if case.id in results:
                continue
            gates = self.hopeless(bench, results)
            if gates:
                return [results[c.id] for c in bench.cases if c.id in results], gates
            prompt = hypotheses.prompt_for(case.title, case.abstract)
            while True:
                if time.monotonic() >= deadline:
                    return None
                result = self.ask(phase, bench, run, case, prompt)
                if result is not None:
                    results[case.id] = result
                    break
        return [results[case.id] for case in bench.cases], []

    def ask(self, phase: str, bench: benchmark.BenchmarkSet, run: int, case: benchmark.Case,
            prompt: hypotheses.Prompt) -> benchmark.CaseResult | None:
        """One request, its ledger action and its record; None after a
        failed request that will be retried. Raises SourceError when it will
        not be, BudgetExhausted or _RateLimited."""
        started = time.perf_counter()
        asked = self.request(f"case {case.id} of {phase} run {run}", prompt.user_message,
                             extract.input_token_bound(prompt), hypotheses.MAX_OUTPUT_TOKENS)
        if asked is None:
            return None
        reservation, reply = asked
        result = benchmark.CaseResult(case.id, "error", latency_seconds=time.perf_counter() - started,
                                      claims=len(case.claims))
        benchmark.score_reply(case, prompt, reply, result)
        with self.conn.transaction():
            self.own()
            self.settle(reservation, reply)
            new = qualifications.record_case(
                self.conn, self.schema, key=self.key, set_sha256=bench.sha256, run=run, result=result,
                job_id=self.job["id"], response_model=reply.model, stop_reason=reply.stop_reason)
            if not new:  # scored already: the recorded answer stands
                fields = qualifications.recorded_cases(self.conn, self.schema, self.key, bench.sha256, run)[case.id]
                result = benchmark.CaseResult(**fields)
        self.answered(reply)
        self.totals["cases"] += 1
        self.totals[result.outcome if new else "duplicates"] += 1
        return result

    def finish(self, verdict: str, failed: list[str], stopped_early: bool, reports: dict) -> str:
        """Record the verdict and complete the job, in one transaction."""
        self.verdict, self.failed = verdict, list(failed)
        request = self.job["payload"]
        with self.conn.transaction():
            self.own()
            recorded = qualifications.record_verdict(
                self.conn, self.schema, key=self.key, verdict=verdict, failed=self.failed,
                stopped_early=stopped_early, reports=reports, attested_by=request["attested_by"],
                terms=request["terms"], job_id=self.job["id"])
            if recorded is None:  # another job recorded one first: it stands
                found = qualifications.verdict(self.conn, self.schema, self.key)
                self.verdict, self.failed = found["verdict"], found["failed"]
            done = queue.complete(self.conn, self.schema, self.job["id"], self.worker.id,
                                  self.result(caught_up=True))
        return "succeeded" if done else "lost (lease lapsed)"


def run(worker, job: dict, spec) -> str:
    """The qualify driver (backend/ai/kinds.py); returns how the job ended."""
    return _Qualify(worker, job, spec).run()
