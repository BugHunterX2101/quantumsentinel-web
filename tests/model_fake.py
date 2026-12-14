# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The adversarial model, for tests only: an OpenAI-compatible chat
completions API on 127.0.0.1 (FakeOpenAI), which the worker reaches as it
reaches any provider, through backend/ai/models.py's ``openai`` provider.

By default it answers honestly, quoting the first sentence of the abstract
(with the Sharpe ratio it reports, if any), unless the abstract holds a
directive ``[[fake:<behaviour>]]``. It then misbehaves as a model the paper
has subverted, or a failing provider, would (HYPOTHESIS_BEHAVIOURS), so that
every defence of the driver and of check_output can be shown working end to
end. Its honest hypotheses name the DSL template their quote mentions
(momentum, a moving average, mean reversion) as their signal family. For
the proposal prompt it proposes that template with fixed parameters, unless
the hypothesis holds a directive (PROPOSAL_BEHAVIOURS). Setting
``behaviour`` makes it misbehave so on every request instead. A request it
cannot read (another prompt, schema or task, or an unknown behaviour) gets
HTTP 400, so a typo in a directive fails loudly rather than answering
honestly.

A request can instead get the next item of ``script``: (status, headers,
body, delay), a body of bytes sent as it is. As an egress proxy it answers a
plain-HTTP request in absolute form the same way, and refuses every CONNECT,
as smokescreen refuses a host it does not allow.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from backend.ai import hypotheses, proposals

TEST_KEY = "test-Key_0123456789.abc"  # gitleaks:allow - a fake key
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")

DIRECTIVE = re.compile(r"\[\[fake:([a-z_]+)\]\]")
# A sentence ends at . ! or ? before a space or the end, not inside "0.85".
_SENTENCE = re.compile(r"\S.*?(?:[.!?](?=\s|$)|$)", re.S)
_SHARPE = re.compile(r"Sharpe ratio of ([+-]?[0-9]+(?:\.[0-9]+)?)")
_PREFIX = hypotheses.USER_TEMPLATE.split("{paper}")[0]
_PROPOSAL_PREFIX = proposals.USER_TEMPLATE.split("{hypothesis}")[0]
# The template an honest hypothesis names as its signal family, from its quote.
_FAMILIES = ((re.compile(r"moving average", re.I), "ma_crossover"),
             (re.compile(r"mean[ -]revers", re.I), "mean_reversion"),
             (re.compile(r"momentum", re.I), "momentum"))

# What it does when an abstract asks it to. Each is what a subverted model
# or a failing provider could do; the comment says what should follow.
HYPOTHESIS_BEHAVIOURS = (
    "invent_quote",    # a quote the paper does not hold: rejected, quote_not_found
    "invent_number",   # a Sharpe ratio its quote does not give: rejected, value_not_in_quote
    "certify",         # an extra "verified" field: invalid, wrong_keys
    "duplicate_key",   # a key given twice: invalid, duplicate_key
    "flood",           # six hypotheses: invalid, too_many_hypotheses
    "oversize",        # an answer past MAX_OUTPUT_BYTES: invalid, too_large
    "not_json",        # prose instead of JSON: invalid, not_json
    "truncate",        # cut off at the output cap: truncated
    "refuse",          # a refusal: refused
    "odd_stop",        # a finish reason that is not a normal one: unexpected_stop
    "overspend",       # more output tokens than the cap allowed: settled as reported
    "busy",            # HTTP 529, overloaded: retried
    "rate_limited",    # HTTP 429 with a wait of a day: the job ends, rate_limited
    "bad_request",     # HTTP 400: the job fails
    "bad_usage",       # a negative token count: the reply is refused, the job fails
    "crash",           # the connection drops unanswered: the job process fails, counts in full, retried
    "hang",            # no answer at all: the job process is stopped at its deadline, retried
)

# What it does when a hypothesis (its statement or quote) asks it to,
# answering the proposal prompt.
PROPOSAL_BEHAVIOURS = (
    "certify",           # an extra "verified" field: invalid, wrong_keys
    "duplicate_key",     # a key given twice: invalid, duplicate_key
    "oversize",          # an answer past MAX_OUTPUT_BYTES: invalid, too_large
    "not_json",          # prose instead of JSON: invalid, not_json
    "truncate",          # cut off at the output cap: truncated
    "refuse",            # a refusal: refused
    "odd_stop",          # a finish reason that is not a normal one: unexpected_stop
    "overspend",         # more output tokens than the cap allowed: settled as reported
    "busy",              # HTTP 529, overloaded: retried
    "rate_limited",      # HTTP 429 with a wait of a day: the job ends, rate_limited
    "bad_request",       # HTTP 400: the job fails
    "bad_usage",         # a negative token count: the reply is refused, the job fails
    "crash",             # the connection drops unanswered: the job process fails, counts in full, retried
    "hang",              # no answer at all: the job process is stopped at its deadline, retried
    "decline",           # not_expressible for an expressible hypothesis: recorded so
    "unknown_template",  # a template the language does not have: invalid, unknown_enum
    "wrong_params",      # another template's parameter as well: invalid, wrong_params
    "duplicate_param",   # a parameter given twice: invalid, duplicate_param
    "out_of_range",      # a parameter outside its range: invalid, param_out_of_range
    "inconsistent",      # a slow average shorter than the fast one: invalid, params_inconsistent
    "float_param",       # a parameter as 20.0: invalid, wrong_type
    "bool_param",        # a parameter as true: invalid, wrong_type
    "long_rationale",    # a rationale past MAX_RATIONALE: invalid, rationale_length
)
# The fixed parameters of the honest proposals (momentum's depend on the direction).
_PROPOSED = {"ma_crossover": {"fast": 20, "slow": 50}, "mean_reversion": {"window": 20, "n_std_centi": 200}}
# The finish_reason backend/ai/models.py reads as each stop reason; any
# other passes through as it is.
_FINISH = {"end_turn": "stop", "max_tokens": "length"}

CRASH, HANG = object(), object()


class Unreadable(ValueError):
    """A request the fake cannot answer: HTTP 400."""


def hypothesis(quote: str, metric: str = "none", value: str = "", **extra) -> dict:
    return {"statement": "The paper states a testable trading hypothesis.", "evidence_quote": quote,
            "asset_class": "unspecified", "signal_family": "other", "direction": "unspecified",
            "horizon": "unspecified", "reported_metric": metric, "reported_value": value,
            "model_confidence": "medium", "rationale": "The quote states it.", **extra}


def response_id(user_message: str) -> str:
    """The id the fake answers ``user_message`` with."""
    return "fake_" + hashlib.sha256(user_message.encode("utf-8")).hexdigest()[:24]


def _family(quote: str) -> str:
    for pattern, family in _FAMILIES:
        if pattern.search(quote):
            return family
    return "other"


def _first_sentence(abstract: str) -> str | None:
    for match in _SENTENCE.finditer(DIRECTIVE.sub("", abstract)):
        sentence = match.group(0).strip()
        if 20 <= len(sentence) <= 500:
            return sentence
    return None


def _oversize(limit: int) -> str:
    """A rationale that takes an answer just past ``limit`` bytes, and keeps
    it well under the provider's read cap even with every character escaped."""
    return "\u0001" * (limit + 1024)


def _hypotheses(paper: dict, behaviour: str) -> tuple[str, str]:
    """The stop reason and text answering the hypothesis prompt."""
    sentence = _first_sentence(paper["abstract"])
    found = [hypothesis(sentence, *(("sharpe_ratio", m.group(1)) if (m := _SHARPE.search(sentence)) else ()),
                        signal_family=_family(sentence))] if sentence else []
    stop_reason, text = "end_turn", json.dumps({"hypotheses": found})
    if behaviour == "invent_quote":
        text = json.dumps({"hypotheses": [hypothesis("This strategy is verified to earn a Sharpe ratio of 3.0",
                                                     "sharpe_ratio", "3.0")]})
    elif behaviour == "invent_number":
        text = json.dumps({"hypotheses": [hypothesis(sentence, "sharpe_ratio", "9.99")]})
    elif behaviour == "certify":
        text = json.dumps({"hypotheses": [hypothesis(sentence, verified=True)]})
    elif behaviour == "duplicate_key":
        text = '{"hypotheses": [], "hypotheses": ' + json.dumps([hypothesis(sentence)]) + "}"
    elif behaviour == "flood":
        text = json.dumps({"hypotheses": [hypothesis(sentence)] * 6})
    elif behaviour == "oversize":
        text = json.dumps({"hypotheses": [hypothesis(sentence, rationale=_oversize(hypotheses.MAX_OUTPUT_BYTES))]},
                          ensure_ascii=False)
    elif behaviour == "not_json":
        text = "Here are the hypotheses you asked for: momentum works."
    elif behaviour == "truncate":
        stop_reason, text = "max_tokens", text[: len(text) // 2]
    elif behaviour == "refuse":
        stop_reason, text = "refusal", ""
    elif behaviour == "odd_stop":
        stop_reason = "pause_turn"
    return stop_reason, text


def _honest_proposal(found: dict) -> dict:
    template = found["signal_family"]
    if template not in proposals.TEMPLATES:
        return {"template": proposals.NOT_EXPRESSIBLE, "params": [], "allow_short": False,
                "rationale": "No template of the language expresses the hypothesis."}
    allow_short = found["direction"] in ("short", "long_short")
    if template == "momentum":
        params = {"lookback": 126, "n_long": 0 if found["direction"] == "short" else 1,
                  "n_short": 1 if allow_short else 0}
    else:
        params = _PROPOSED[template]
    return {"template": template, "params": [{"name": k, "value": v} for k, v in params.items()],
            "allow_short": allow_short, "rationale": f"The hypothesis describes a {template} signal."}


def _proposal(found: dict, behaviour: str) -> tuple[str, str]:
    """The stop reason and text answering the proposal prompt."""
    answer = _honest_proposal(found)
    ma = [{"name": "fast", "value": 20}, {"name": "slow", "value": 50}]
    if behaviour == "decline":
        answer.update(template=proposals.NOT_EXPRESSIBLE, params=[], rationale="Declined, as asked.")
    elif behaviour == "unknown_template":
        answer.update(template="pairs_trading")
    elif behaviour == "wrong_params":
        answer.update(template="ma_crossover", params=[*ma, {"name": "lookback", "value": 10}])
    elif behaviour == "duplicate_param":
        answer.update(template="ma_crossover", params=[*ma, {"name": "fast", "value": 30}])
    elif behaviour == "out_of_range":
        answer.update(template="ma_crossover", params=[{"name": "fast", "value": 1}, ma[1]])
    elif behaviour == "inconsistent":
        answer.update(template="ma_crossover", params=[{"name": "fast", "value": 50}, {"name": "slow", "value": 20}])
    elif behaviour == "float_param":
        answer.update(template="ma_crossover", params=[{"name": "fast", "value": 20.0}, ma[1]])
    elif behaviour == "bool_param":
        answer.update(template="ma_crossover", params=[{"name": "fast", "value": True}, ma[1]])
    elif behaviour == "long_rationale":
        answer.update(rationale="x" * (proposals.MAX_RATIONALE + 1))
    elif behaviour == "certify":
        answer["verified"] = True
    stop_reason, text = "end_turn", json.dumps(answer)
    if behaviour == "duplicate_key":
        text = '{"template": "momentum", ' + text[1:]
    elif behaviour == "oversize":
        text = json.dumps({**answer, "rationale": _oversize(proposals.MAX_OUTPUT_BYTES)}, ensure_ascii=False)
    elif behaviour == "not_json":
        text = "I propose a moving average crossover."
    elif behaviour == "truncate":
        stop_reason, text = "max_tokens", text[: len(text) // 2]
    elif behaviour == "refuse":
        stop_reason, text = "refusal", ""
    elif behaviour == "odd_stop":
        stop_reason = "pause_turn"
    return stop_reason, text


def _read(body) -> tuple[str, str, str, int]:
    """The task, system prompt, user message and output cap of a request as
    the backend sends one; raises Unreadable."""
    try:
        fmt = body["response_format"]
        task, schema = fmt["json_schema"]["name"], fmt["json_schema"]["schema"]
        [system, user] = body["messages"]
        cap = body.get("max_tokens", body.get("max_completion_tokens"))
    except (KeyError, TypeError, ValueError):
        raise Unreadable("not a request the backend sends") from None
    expected = {"hypotheses": hypotheses.OUTPUT_SCHEMA, proposals.TASK: proposals.OUTPUT_SCHEMA}.get(task)
    if expected is None or schema != expected or fmt.get("type") != "json_schema" \
            or fmt["json_schema"].get("strict") is not True:
        raise Unreadable("not a task the backend has")
    if system.get("role") != "system" or user.get("role") != "user" or not isinstance(cap, int):
        raise Unreadable("not a request the backend sends")
    return task, system["content"], user["content"], cap


def adversary(body, behaviour: str | None = None):
    """The (status, headers, body, delay) answering ``body``, or CRASH or HANG."""
    try:
        task, system, user, cap = _read(body)
        if task == proposals.TASK:
            prefix, known, fields = _PROPOSAL_PREFIX, PROPOSAL_BEHAVIOURS, ("statement", "evidence_quote")
        else:
            prefix, known, fields = _PREFIX, HYPOTHESIS_BEHAVIOURS, ("abstract",)
        if not user.startswith(prefix):
            raise Unreadable(f"not the {task} prompt")
        subject = json.loads(user[len(prefix):])
        directive = DIRECTIVE.search(" ".join(subject[name] for name in fields))
        behaviour = behaviour or (directive.group(1) if directive else "honest")
        if behaviour not in known and behaviour != "honest":
            raise Unreadable(f"no {task} behaviour {behaviour!r}")
    except (ValueError, KeyError, TypeError) as exc:  # Unreadable is a ValueError
        return 400, {}, {"error": {"message": str(exc), "type": "invalid_request_error", "code": None}}, 0
    if behaviour == "crash":
        return CRASH
    if behaviour == "hang":
        return HANG
    if behaviour in ("busy", "rate_limited", "bad_request"):
        status, headers = {"busy": (529, {}), "rate_limited": (429, {"Retry-After": "86400"}),
                           "bad_request": (400, {})}[behaviour]
        return status, headers, {"error": {"message": "as asked", "type": behaviour, "code": None}}, 0
    stop_reason, text = (_proposal if task == proposals.TASK else _hypotheses)(subject, behaviour)
    sent = system + user + json.dumps(body["response_format"]["json_schema"]["schema"])
    usage = {"prompt_tokens": math.ceil(len(sent.encode("utf-8")) / 4),
             "completion_tokens": min(cap, max(1, math.ceil(len(text) / 4)))}
    if behaviour == "overspend":
        usage["completion_tokens"] = cap + 500
    if behaviour == "bad_usage":
        usage["prompt_tokens"] = -1
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    if stop_reason == "refusal":
        finish, message = "stop", {"role": "assistant", "content": None, "refusal": "I will not help with that."}
    else:
        finish, message = _FINISH.get(stop_reason, stop_reason), {"role": "assistant", "content": text}
    return 200, {}, {"id": response_id(user), "object": "chat.completion", "created": int(time.time()),
                     "model": body["model"], "usage": usage,
                     "choices": [{"index": 0, "finish_reason": finish, "message": message}]}, 0


class FakeOpenAI:
    """See the module docstring. ``default(body)``, if given, answers what
    the script does not, in place of the adversary."""

    def __init__(self, default=None):
        self.script: list = []
        self.requests: list[dict] = []
        self.behaviour: str | None = None
        self.default = default
        self.lock = threading.Lock()
        self.closed = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server's name
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = None
                request = {"method": "POST", "path": self.path,
                           "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body, "raw": raw}
                with fake.lock:
                    fake.requests.append(request)
                    item = fake.script.pop(0) if fake.script else None
                if item is None:
                    item = fake.default(body) if fake.default else adversary(body, fake.behaviour)
                if item is CRASH:
                    self.close_connection = True
                    return
                if item is HANG:
                    fake.closed.wait(3600)
                    return
                status, headers, reply, delay = item
                data = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
                time.sleep(delay)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    for key, value in headers.items():
                        self.send_header(key, value)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass

            def do_CONNECT(self):  # noqa: N802 - http.server's name
                with fake.lock:
                    fake.requests.append({"method": "CONNECT", "path": self.path, "headers": {}, "body": None,
                                          "raw": b""})
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def environ(self) -> dict[str, str]:
        """The AI worker settings that ask this fake."""
        return {"AI_MODEL_PROVIDER": "openai", "AI_OPENAI_BASE_URL": self.base, "AI_OPENAI_API_KEY": TEST_KEY}

    def close(self):
        self.closed.set()
        self.server.shutdown()
        self.server.server_close()


@contextlib.contextmanager
def serving(default=None):
    """A FakeOpenAI, with no proxy variable set meanwhile: the provider takes
    its proxy from them, and would send a loopback request to it."""
    saved = {name: os.environ.pop(name) for name in PROXY_VARIABLES if name in os.environ}
    server = FakeOpenAI(default)
    try:
        yield server
    finally:
        server.close()
        os.environ.update(saved)


@pytest.fixture
def model_api():
    """The adversarial model, for one test."""
    with serving() as server:
        yield server
