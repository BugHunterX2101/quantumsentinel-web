"""The OpenAI-compatible provider (backend/ai/models.py, OpenAIModel) against a fake API.

Each request goes the way it goes in production: through a job process
(backend/ai/child.py), here to an HTTP server on 127.0.0.1 that records
what it is sent and answers from a script in the chat completions format.
No test reaches a real provider or spends a token.
"""
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from backend.ai import child, hypotheses, models, proposals
from backend.ai import settings as ai_settings
from test_ai_tier import ai  # noqa: F401 - the ai fixture
from test_arxiv_sync import PROXY_VARIABLES
from test_extract import SENTENCE, TITLE, ext, paper  # noqa: F401 - the ext fixture
from test_proposals import HYPOTHESIS

TEST_KEY = "test-Key_0123456789.abc"  # gitleaks:allow - a fake key
CLAUDE_KEY = "test-Key_0123456789"  # gitleaks:allow - a fake key the Claude provider takes
MODEL = "meta/Llama-3.3-70B-Instruct"
TARGET = "backend.ai.models:answer"
HONEST = json.dumps({"hypotheses": [models._hypothesis(SENTENCE, "sharpe_ratio", "0.85")]})
USAGE = {"prompt_tokens": 1200, "completion_tokens": 180, "total_tokens": 1380}
# What OpenAI's own clients read from their environment, and the worker's
# own settings: none of it may reach a request.
CANARIES = {"OPENAI_API_KEY": "canary-openai-key", "OPENAI_BASE_URL": "http://canary.invalid",
            "OPENAI_ORG_ID": "canary-org", "AI_OPENAI_API_KEY": "canary-ai-key",
            "AI_OPENAI_BASE_URL": "http://canary.invalid"}


def completion(model: str, text=HONEST, *, finish_reason="stop", usage=None, message=None) -> dict:
    return {"id": "chatcmpl-fake0123", "object": "chat.completion", "created": 1765152000, "model": model,
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": message or {"role": "assistant", "content": text}}],
            "usage": USAGE if usage is None else usage}


def error(kind: str) -> dict:
    return {"error": {"message": "scripted", "type": kind, "code": None}}


class FakeOpenAI:
    """POST <anything>/chat/completions on 127.0.0.1. Each request gets the
    next item of the script, (status, headers, body, delay), if any, or else
    an honest completion from the model it asked for. A body of bytes is
    sent as it is. As an egress proxy it answers a plain-HTTP request in
    absolute form the same way, and refuses every CONNECT, as smokescreen
    refuses a host it does not allow."""

    def __init__(self):
        self.script: list = []
        self.requests: list[dict] = []
        self.lock = threading.Lock()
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
                status, headers, reply, delay = item or (200, {}, None, 0)
                if reply is None:
                    reply = completion(body["model"])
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

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def api(monkeypatch):
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in CANARIES.items():
        monkeypatch.setenv(name, value)
    server = FakeOpenAI()
    yield server
    server.close()


def payload(base_url: str, **overrides) -> dict:
    return {"provider": "openai", "model": MODEL, "timeout_seconds": 30, "api_key": TEST_KEY,
            "base_url": base_url, "user_message": hypotheses.prompt_for(TITLE, SENTENCE).user_message,
            **overrides}


def run(request: dict, timeout: float = 60) -> tuple[int, bytes, bytes]:
    """The request in a job process, with the memory a worker gives one."""
    process = child.start(1 << 30, timeout)
    stdout, stderr = process.communicate(child.request(TARGET, request), timeout=timeout)
    return process.returncode, stdout, stderr


def ok(request: dict) -> dict:
    code, stdout, stderr = run(request)
    assert code == 0, stderr
    assert TEST_KEY.encode() not in stdout + stderr and b"canary" not in stdout + stderr
    return json.loads(stdout)


def failed(request: dict) -> str:
    """The last line a failed job process wrote, which names no secret."""
    code, stdout, stderr = run(request)
    assert (code, stdout) == (1, b""), stderr
    assert TEST_KEY.encode() not in stderr and b"canary" not in stderr
    return stderr.decode().strip().splitlines()[-1]


# -- one request -------------------------------------------------------------------

def test_a_request_carries_the_key_and_the_strict_schema_and_nothing_from_the_environment(api):
    api.script.append((200, {}, completion(MODEL, message={
        "role": "assistant", "content": HONEST, "reasoning_content": "Weighing the abstract.", "refusal": None}),
        0))
    reply = ok(payload(api.base))
    assert reply == {"http_status": 200, "stop_reason": "end_turn", "text": HONEST, "model": MODEL,
                     "id": "chatcmpl-fake0123", "usage": {"input_tokens": 1200, "cache_creation_input_tokens": 0,
                                                          "cache_read_input_tokens": 0, "output_tokens": 180}}
    prompt = hypotheses.prompt_for(TITLE, SENTENCE)
    assert hypotheses.check_output(reply["stop_reason"], reply["text"], prompt).status == "ok"
    [sent] = api.requests
    assert sent["path"] == "/v1/chat/completions"
    headers = sent["headers"]
    assert headers["authorization"] == f"Bearer {TEST_KEY}"
    assert headers["content-type"] == "application/json" and headers["user-agent"] == models.OPENAI_USER_AGENT
    assert not any(name.startswith("openai-") for name in headers)
    assert sent["body"] == {
        "model": MODEL, "stream": False, "max_tokens": hypotheses.MAX_OUTPUT_TOKENS,
        "messages": [{"role": "system", "content": hypotheses.SYSTEM_PROMPT},
                     {"role": "user", "content": prompt.user_message}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "hypotheses", "schema": hypotheses.OUTPUT_SCHEMA, "strict": True}}}
    assert TEST_KEY.encode() not in sent["raw"] and b"canary" not in sent["raw"]


def test_a_proposal_request_takes_the_proposal_prompt_schema_and_limit(api):
    api.script.append((200, {}, completion(MODEL, "{}"), 0))
    user_message = proposals.prompt_for(HYPOTHESIS).user_message
    reply = ok(payload(api.base, task=proposals.TASK, user_message=user_message))
    assert reply["text"] == "{}"
    [sent] = api.requests
    assert sent["body"] == {
        "model": MODEL, "stream": False, "max_tokens": proposals.MAX_OUTPUT_TOKENS,
        "messages": [{"role": "system", "content": proposals.SYSTEM_PROMPT},
                     {"role": "user", "content": user_message}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": proposals.TASK, "schema": proposals.OUTPUT_SCHEMA, "strict": True}}}


def test_the_output_cap_can_go_in_max_completion_tokens_instead(api):
    ok(payload(api.base, token_field="max_completion_tokens"))
    [sent] = api.requests
    assert sent["body"]["max_completion_tokens"] == hypotheses.MAX_OUTPUT_TOKENS
    assert "max_tokens" not in sent["body"]


@pytest.mark.parametrize("finish_reason, stop_reason", [
    ("stop", "end_turn"), ("length", "max_tokens"), ("content_filter", "refusal"),
    ("tool_calls", "tool_calls"), (None, None), (7, None),
])
def test_a_finish_reason_becomes_the_stop_reason_check_output_reads(finish_reason, stop_reason):
    reply = models.read_chat_completion(json.dumps(completion(MODEL, finish_reason=finish_reason)).encode())
    assert (reply["stop_reason"], reply["text"]) == (stop_reason, HONEST)


def test_a_refusal_in_the_message_is_a_refusal_with_no_text():
    body = completion(MODEL, message={"role": "assistant", "content": None, "refusal": "I can't help with that."},
                      usage={"prompt_tokens": 900, "completion_tokens": 7})
    reply = models.read_chat_completion(json.dumps(body).encode())
    assert (reply["stop_reason"], reply["text"]) == ("refusal", "")
    assert reply["usage"]["input_tokens"] == 900 and reply["usage"]["output_tokens"] == 7
    prompt = hypotheses.prompt_for(TITLE, SENTENCE)
    assert hypotheses.check_output(reply["stop_reason"], reply["text"], prompt).status == "refused"


def test_cached_and_reasoning_tokens_are_counted_once():
    """prompt_tokens already counts the cached tokens, and completion_tokens
    the reasoning tokens: adding either again would count them twice."""
    body = completion(MODEL, usage={"prompt_tokens": 1200, "completion_tokens": 180, "total_tokens": 1380,
                                    "prompt_tokens_details": {"cached_tokens": 1024},
                                    "completion_tokens_details": {"reasoning_tokens": 150}})
    assert models.read_chat_completion(json.dumps(body).encode())["usage"] == {
        "input_tokens": 1200, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 180}


@pytest.mark.parametrize("body, message", [
    (b"<html>busy</html>", "not JSON"),
    (json.dumps(error("server_error")).encode(), "not a chat completion"),
    (json.dumps({**completion(MODEL), "choices": []}).encode(), "not a chat completion"),
    (json.dumps({**completion(MODEL), "choices": [{"finish_reason": "stop"}]}).encode(), "not a chat completion"),
    (json.dumps([completion(MODEL)]).encode(), "not a chat completion"),
    (json.dumps({k: v for k, v in completion(MODEL).items() if k != "usage"}).encode(), "how many tokens"),
    (json.dumps(completion(MODEL, usage={"prompt_tokens": 1200})).encode(), "how many tokens"),
    (json.dumps(completion(MODEL, usage={"prompt_tokens": 1200, "completion_tokens": None})).encode(),
     "how many tokens"),
    (json.dumps(completion(MODEL, usage={"prompt_tokens": True, "completion_tokens": 180})).encode(),
     "how many tokens"),
    (json.dumps(completion(MODEL, usage={"prompt_tokens": "1200", "completion_tokens": 180})).encode(),
     "how many tokens"),
    (json.dumps(completion(MODEL, usage={"prompt_tokens": 1200.0, "completion_tokens": 180})).encode(),
     "how many tokens"),
])
def test_a_200_that_is_no_chat_completion_is_no_answer(body, message):
    with pytest.raises(ValueError, match=message):
        models.read_chat_completion(body)


def test_a_200_without_token_counts_fails_the_job_process_so_the_reservation_counts_in_full(api):
    api.script.append((200, {}, {k: v for k, v in completion(MODEL).items() if k != "usage"}, 0))
    assert failed(payload(api.base)) == "ValueError: the answer does not say how many tokens it used"


def test_an_answer_past_the_byte_limit_is_not_read(api):
    api.script.append((200, {}, completion(MODEL, "\u0001" * (models.MAX_RESPONSE_BYTES // 6 + 1)), 0))
    assert failed(payload(api.base)) == f"ValueError: the answer is larger than {models.MAX_RESPONSE_BYTES} bytes"


@pytest.mark.parametrize("status, headers, retry_after", [
    (429, {"retry-after": "30"}, 30), (529, {}, None), (503, {"retry-after": "soon"}, None),
    (500, {}, None), (401, {}, None), (400, {}, None), (404, {}, None),
])
def test_an_error_status_is_answered_once_with_its_status_and_retry_after(api, status, headers, retry_after):
    api.script.append((status, headers, error("scripted"), 0))
    assert ok(payload(api.base)) == {"http_status": status, "retry_after": retry_after}
    assert len(api.requests) == 1  # one attempt: the driver retries, and counts the tokens


def test_a_redirect_is_not_followed(api):
    """The key would go with a followed redirect."""
    api.script.append((307, {"Location": api.base + "/elsewhere"}, error("scripted"), 0))
    assert ok(payload(api.base)) == {"http_status": 307, "retry_after": None}
    assert [r["path"] for r in api.requests] == ["/v1/chat/completions"]


def test_no_connection_fails_the_process_naming_neither_the_key_nor_the_url(api):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    code, stdout, stderr = run(payload(f"http://127.0.0.1:{port}/v1"))
    assert (code, stdout) == (1, b"")
    assert stderr.strip().splitlines()[-1] == b"ConnectionError: the model provider request failed: URLError"
    assert TEST_KEY.encode() not in stderr and str(port).encode() not in stderr


def test_a_slow_answer_times_out_once(api):
    api.script.append((200, {}, None, 5))
    started = time.monotonic()
    last = failed(payload(api.base, timeout_seconds=1))
    assert last.startswith("ConnectionError: the model provider request failed: ")
    assert last.rsplit(" ", 1)[1] in ("TimeoutError", "URLError")
    assert len(api.requests) == 1 and time.monotonic() - started < 30


# -- the egress proxy ------------------------------------------------------------------
# In production a job process's only way out is smokescreen, named by
# HTTPS_PROXY in its environment (backend/ai/child.py, CHILD_ENVIRONMENT).

def test_a_plain_http_request_goes_through_the_proxy(api, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", api.base.rsplit("/", 1)[0])
    assert ok(payload("http://api.invalid/v1"))["http_status"] == 200
    [sent] = api.requests
    assert (sent["method"], sent["path"]) == ("POST", "http://api.invalid/v1/chat/completions")
    assert sent["headers"]["authorization"] == f"Bearer {TEST_KEY}"


def test_an_https_request_tunnels_through_the_proxy_and_a_refusal_fails_the_process(api, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", api.base.rsplit("/", 1)[0])
    last = failed(payload("https://api.invalid/v1"))
    assert [(r["method"], r["path"]) for r in api.requests] == [("CONNECT", "api.invalid:443")]
    assert last == "ConnectionError: the model provider request failed: URLError"


# -- the request's checks ----------------------------------------------------------

def test_the_request_takes_the_key_url_and_token_field_and_hides_the_key():
    provider, request = models.request_from(payload("http://127.0.0.1:8080/v1"))
    assert provider == "openai"
    assert (request.api_key, request.base_url, request.token_field) == (TEST_KEY, "http://127.0.0.1:8080/v1",
                                                                         "max_tokens")
    assert TEST_KEY not in repr(request)
    _, request = models.request_from(payload("http://127.0.0.1:8080/v1", token_field="max_completion_tokens",
                                             task=proposals.TASK))
    assert (request.token_field, request.max_tokens) == ("max_completion_tokens", proposals.MAX_OUTPUT_TOKENS)
    assert models.request_from(payload("http://127.0.0.1:8080", api_key="k" * 256))[1].api_key == "k" * 256


@pytest.mark.parametrize("overrides, message", [
    ({"api_key": None}, "needs an api_key"), ({"api_key": "short"}, "needs an api_key"),
    ({"api_key": "has a space 0123"}, "needs an api_key"), ({"api_key": "k" * 257}, "needs an api_key"),
    ({"api_key": 12345678}, "api_key must be text"),
    ({"base_url": None}, "needs a base_url"), ({"base_url": "ftp://127.0.0.1"}, "needs a base_url"),
    ({"base_url": "http://127.0.0.1/v1/"}, "needs a base_url"), ({"base_url": "http://127.0.0.1?x=1"}, "base_url"),
    ({"base_url": "http://127.0.0.1#x"}, "base_url"), ({"base_url": "http://user:pw@127.0.0.1/v1"}, "base_url"),
    ({"base_url": "http:///v1"}, "base_url"), ({"base_url": "http://a b"}, "base_url"),
    ({"base_url": 5}, "base_url"),
    ({"token_field": "max_output_tokens"}, "token_field must be one of"), ({"token_field": 5}, "token_field"),
    ({"provider": "anthropic", "base_url": None, "api_key": CLAUDE_KEY, "token_field": "max_tokens"},
     "takes no token_field"),
    ({"provider": "fake", "base_url": None, "token_field": "max_tokens"}, "takes no token_field"),
])
def test_the_request_is_checked(overrides, message):
    with pytest.raises(ValueError, match=message) as raised:
        models.request_from({**payload("http://127.0.0.1:8080/v1"), **overrides})
    assert TEST_KEY not in str(raised.value)


def test_in_production_the_request_goes_only_over_https(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(PermissionError, match="must be https"):
        models.request_from(payload("http://127.0.0.1:8080/v1"))
    _, request = models.request_from(payload("https://integrate.api.nvidia.com/v1"))
    assert request.base_url == "https://integrate.api.nvidia.com/v1"


# -- the worker's settings ---------------------------------------------------------

WORKER = {"QS_PROCESS_ROLE": "ai-worker", "AI_DATABASE_URL": "postgresql+psycopg://u:p@db/x"}
PROVIDER = {"AI_MODEL_PROVIDER": "openai", "AI_OPENAI_API_KEY": TEST_KEY,
            "AI_OPENAI_BASE_URL": "https://api.example.com/v1"}


@pytest.mark.parametrize("environ, message", [
    ({"AI_MODEL_PROVIDER": "openai"}, "needs AI_OPENAI_API_KEY"),
    ({**PROVIDER, "AI_OPENAI_API_KEY": ""}, "needs AI_OPENAI_API_KEY"),
    ({**PROVIDER, "AI_OPENAI_BASE_URL": ""}, "and AI_OPENAI_BASE_URL"),
    ({"AI_OPENAI_API_KEY": "bad key!!"}, "AI_OPENAI_API_KEY must be"),
    ({"AI_OPENAI_API_KEY": "k" * 257}, "AI_OPENAI_API_KEY must be"),
    ({"AI_OPENAI_BASE_URL": "https://api.example.com/v1/"}, "AI_OPENAI_BASE_URL must be"),
    ({"AI_OPENAI_BASE_URL": "https://key@api.example.com/v1"}, "AI_OPENAI_BASE_URL must be"),
    ({"AI_OPENAI_BASE_URL": "https://api.example.com/v1?x=1"}, "AI_OPENAI_BASE_URL must be"),
    ({"AI_OPENAI_BASE_URL": "http://127.0.0.1:8000/v1", "ENVIRONMENT": "production"}, "https in production"),
    ({"AI_OPENAI_TOKEN_FIELD": "max_output_tokens"}, "AI_OPENAI_TOKEN_FIELD must be one of"),
])
def test_the_openai_settings_are_checked(environ, message):
    with pytest.raises(ai_settings.SettingsError, match=message) as raised:
        ai_settings.load({**WORKER, **environ})
    assert "bad key" not in str(raised.value) and TEST_KEY not in str(raised.value)


def test_the_openai_settings_and_their_defaults(tmp_path):
    key_file = tmp_path / "openai_api_key"
    key_file.write_text(TEST_KEY + "\n", encoding="utf-8")
    environ = {**WORKER, **PROVIDER, "AI_MODEL": MODEL, "AI_OPENAI_API_KEY_FILE": str(key_file)}
    del environ["AI_OPENAI_API_KEY"]
    settings = ai_settings.load(environ)
    assert (settings.model_provider, settings.model, settings.openai_api_key, settings.openai_base_url,
            settings.openai_token_field) == ("openai", MODEL, TEST_KEY, "https://api.example.com/v1", "max_tokens")
    assert TEST_KEY not in repr(settings)
    settings = ai_settings.load({**WORKER, **PROVIDER, "AI_OPENAI_TOKEN_FIELD": "max_completion_tokens",
                                 "ENVIRONMENT": "production"})
    assert settings.openai_token_field == "max_completion_tokens"
    unset = ai_settings.load(WORKER)
    assert (unset.openai_api_key, unset.openai_base_url, unset.openai_token_field) == (None, None, "max_tokens")


def test_a_job_process_inherits_no_openai_setting():
    kept = child.child_environment({"PATH": "/bin", **CANARIES, "AI_OPENAI_API_KEY_FILE": "/run/secrets/k",
                                    "AI_OPENAI_TOKEN_FIELD": "max_tokens"})
    assert set(kept) <= {"PATH", "QS_PROCESS_ROLE"} and "canary" not in json.dumps(kept)


# -- end to end ----------------------------------------------------------------------

def test_the_worker_extracts_a_paper_through_the_provider_and_settles_what_it_reports(ext, api):
    ext.plant(paper(1))
    ended, job = ext.run(AI_MODEL_PROVIDER="openai", AI_MODEL=MODEL, AI_OPENAI_BASE_URL=api.base,
                         AI_OPENAI_API_KEY=TEST_KEY, AI_OPENAI_TOKEN_FIELD="max_completion_tokens")
    assert ended == "succeeded", job
    row = ext.extractions()["2611.00001"]
    assert (row["status"], row["hypothesis_count"]) == ("ok", 1)
    assert (row["requested_model"], row["response_model"], row["response_id"]) == (MODEL, MODEL,
                                                                                   "chatcmpl-fake0123")
    [reservation] = ext.reservations()
    assert (reservation["status"], reservation["model"], reservation["input_used"], reservation["output_used"],
            reservation["cache_creation_used"], reservation["cache_read_used"]) == ("settled", MODEL, 1200, 180, 0, 0)
    [sent] = api.requests
    assert sent["headers"]["authorization"] == f"Bearer {TEST_KEY}" and TEST_KEY.encode() not in sent["raw"]
    assert sent["body"]["max_completion_tokens"] == hypotheses.MAX_OUTPUT_TOKENS
    stored = ext.rows("SELECT payload, result, error FROM {ai}.jobs")
    assert TEST_KEY not in json.dumps(stored, default=str)


def test_a_response_model_that_is_no_model_id_is_recorded_as_none(ext, api):
    api.script.append((200, {}, completion("not a model id!"), 0))
    ext.plant(paper(1))
    ended, job = ext.run(AI_MODEL_PROVIDER="openai", AI_MODEL=MODEL, AI_OPENAI_BASE_URL=api.base,
                         AI_OPENAI_API_KEY=TEST_KEY)
    assert ended == "succeeded", job
    row = ext.extractions()["2611.00001"]
    assert (row["status"], row["requested_model"], row["response_model"]) == ("ok", MODEL, None)
