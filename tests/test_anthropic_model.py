# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The Claude provider (backend/ai/models.py, AnthropicModel) against a fake Claude API.

Each request goes the way it goes in production: through a job process
(backend/ai/child.py) and the official SDK, here to an HTTP server on
127.0.0.1 that records what it is sent and answers from a script. No test
reaches the real API or spends a token.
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
from model_fake import hypothesis, model_api  # noqa: F401 - ext's fixture
from test_proposals import HYPOTHESIS

TEST_KEY = "test-Key_0123456789"  # gitleaks:allow - a fake key
MODEL = "claude-haiku-5-5"
TARGET = "backend.ai.models:answer"
HONEST = json.dumps({"hypotheses": [hypothesis(SENTENCE, "sharpe_ratio", "0.85")]})
USAGE = {"input_tokens": 1200, "output_tokens": 180, "cache_creation_input_tokens": None,
         "cache_read_input_tokens": None}
# What the SDK reads from its environment, and the worker's own key: none
# of it may reach a request.
CANARIES = {"ANTHROPIC_API_KEY": "canary-anthropic-key", "ANTHROPIC_AUTH_TOKEN": "canary-token",
            "ANTHROPIC_BASE_URL": "http://canary.invalid", "ANTHROPIC_CUSTOM_HEADERS": "X-Canary: canary",
            "ANTHROPIC_PROFILE": "canary", "AI_ANTHROPIC_API_KEY": "canary-ai-key"}


def message(model: str, text: str = HONEST, *, content=None, stop_reason="end_turn", usage=None) -> dict:
    return {"id": "msg_fake0123", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": text}] if content is None else content,
            "stop_reason": stop_reason, "stop_sequence": None, "usage": usage or USAGE}


def error(kind: str) -> dict:
    return {"type": "error", "error": {"type": kind, "message": "scripted"}}


class FakeClaude:
    """POST /v1/messages on 127.0.0.1. Each request gets the next item of the
    script, (status, headers, body, delay), if any, or else an honest
    message from the model it asked for. As an egress proxy it answers a
    plain-HTTP request in absolute form the same way, and refuses every
    CONNECT, as smokescreen refuses a host it does not allow."""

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
                    reply = message(body["model"])
                data = json.dumps(reply).encode()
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
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def claude(monkeypatch):
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in CANARIES.items():
        monkeypatch.setenv(name, value)
    server = FakeClaude()
    yield server
    server.close()


def payload(base_url: str, **overrides) -> dict:
    return {"provider": "anthropic", "model": MODEL, "timeout_seconds": 30, "api_key": TEST_KEY,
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


# -- one request -------------------------------------------------------------------

def test_a_request_carries_the_key_the_schema_and_the_effort_and_nothing_from_the_environment(claude):
    claude.script.append((200, {}, message(MODEL, content=[
        {"type": "thinking", "thinking": "Weighing the abstract.", "signature": "c2ln"},
        {"type": "text", "text": HONEST}]), 0))
    reply = ok(payload(claude.base))
    assert reply == {"http_status": 200, "stop_reason": "end_turn", "text": HONEST, "model": MODEL,
                     "id": "msg_fake0123", "usage": {"input_tokens": 1200, "cache_creation_input_tokens": 0,
                                                     "cache_read_input_tokens": 0, "output_tokens": 180}}
    prompt = hypotheses.prompt_for(TITLE, SENTENCE)
    assert hypotheses.check_output(reply["stop_reason"], reply["text"], prompt).status == "ok"
    [sent] = claude.requests
    assert sent["path"] == "/v1/messages"
    headers = sent["headers"]
    # SDK 2.x sends an API key as a bearer token (anthropic/_client.py, _api_key_auth).
    assert headers["authorization"] == f"Bearer {TEST_KEY}" and "x-api-key" not in headers
    assert "x-canary" not in headers
    assert headers["anthropic-version"]
    assert sent["body"] == {
        "model": MODEL, "max_tokens": hypotheses.MAX_OUTPUT_TOKENS, "system": hypotheses.SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt.user_message}],
        "output_config": {"format": {"type": "json_schema", "schema": hypotheses.OUTPUT_SCHEMA},
                          "effort": hypotheses.EFFORT}}
    assert TEST_KEY.encode() not in sent["raw"] and b"canary" not in sent["raw"]


def test_a_proposal_request_takes_the_proposal_prompt_limit_and_effort(claude):
    claude.script.append((200, {}, message(MODEL, "{}"), 0))
    user_message = proposals.prompt_for(HYPOTHESIS).user_message
    reply = ok(payload(claude.base, task=proposals.TASK, user_message=user_message))
    assert reply["text"] == "{}"
    [sent] = claude.requests
    assert sent["body"] == {
        "model": MODEL, "max_tokens": proposals.MAX_OUTPUT_TOKENS, "system": proposals.SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_message}],
        "output_config": {"format": {"type": "json_schema", "schema": proposals.OUTPUT_SCHEMA},
                          "effort": proposals.EFFORT}}


def test_a_refusal_comes_back_as_its_stop_reason_and_no_text(claude):
    claude.script.append((200, {}, message(MODEL, content=[], stop_reason="refusal",
                                           usage={"input_tokens": 900, "output_tokens": 0}), 0))
    reply = ok(payload(claude.base))
    assert (reply["stop_reason"], reply["text"]) == ("refusal", "")
    assert reply["usage"] == {"input_tokens": 900, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                              "output_tokens": 0}


@pytest.mark.parametrize("status, headers, kind, retry_after", [
    (429, {"retry-after": "30"}, "rate_limit_error", 30),
    (529, {}, "overloaded_error", None),
    (500, {"retry-after": "soon"}, "api_error", None),
    (401, {}, "authentication_error", None),
    (400, {}, "invalid_request_error", None),
])
def test_an_error_status_is_answered_once_with_its_status_and_retry_after(claude, status, headers, kind,
                                                                          retry_after):
    claude.script.append((status, headers, error(kind), 0))
    assert ok(payload(claude.base)) == {"http_status": status, "retry_after": retry_after}
    assert len(claude.requests) == 1  # the SDK's own retries are off


def test_a_redirect_is_not_followed(claude):
    """The key goes with a followed redirect; the API never sends one."""
    claude.script.append((307, {"Location": claude.base + "/v1/elsewhere"}, error("api_error"), 0))
    assert ok(payload(claude.base)) == {"http_status": 307, "retry_after": None}
    assert [r["path"] for r in claude.requests] == ["/v1/messages"]


def test_no_connection_fails_the_process_naming_neither_the_key_nor_the_url(claude):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    code, stdout, stderr = run(payload(f"http://127.0.0.1:{port}"))
    assert (code, stdout) == (1, b"")
    assert stderr.strip().splitlines()[-1] == b"ConnectionError: the Claude API request failed: APIConnectionError"
    assert TEST_KEY.encode() not in stderr and str(port).encode() not in stderr


def test_a_slow_answer_times_out_once(claude):
    claude.script.append((200, {}, None, 5))
    started = time.monotonic()
    code, stdout, stderr = run(payload(claude.base, timeout_seconds=1))
    assert (code, stdout) == (1, b"")
    assert stderr.strip().splitlines()[-1] == b"ConnectionError: the Claude API request failed: APITimeoutError"
    assert len(claude.requests) == 1 and time.monotonic() - started < 30


# -- the egress proxy ------------------------------------------------------------------
# In production a job process's only way out is smokescreen, named by
# HTTPS_PROXY in its environment (backend/ai/child.py, CHILD_ENVIRONMENT).

def test_a_plain_http_request_goes_through_the_proxy(claude, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", claude.base)
    assert ok(payload("http://api.invalid"))["http_status"] == 200
    [sent] = claude.requests
    assert (sent["method"], sent["path"]) == ("POST", "http://api.invalid/v1/messages")
    assert sent["headers"]["authorization"] == f"Bearer {TEST_KEY}"


def test_an_https_request_tunnels_through_the_proxy_and_a_refusal_fails_the_process(claude, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", claude.base)
    code, stdout, stderr = run(payload("https://api.invalid"))
    assert [(r["method"], r["path"]) for r in claude.requests] == [("CONNECT", "api.invalid:443")]
    assert (code, stdout) == (1, b"")
    assert stderr.strip().splitlines()[-1] == b"ConnectionError: the Claude API request failed: APIConnectionError"
    assert TEST_KEY.encode() not in stderr


# -- the request's checks ----------------------------------------------------------

def test_the_request_takes_the_key_url_and_effort_and_hides_the_key():
    provider, request = models.request_from(payload("http://127.0.0.1:8080"))
    assert provider == "anthropic"
    assert (request.api_key, request.base_url, request.effort) == (TEST_KEY, "http://127.0.0.1:8080",
                                                                    hypotheses.EFFORT)
    assert TEST_KEY not in repr(request)
    _, request = models.request_from(payload("http://127.0.0.1:8080", task=proposals.TASK))
    assert (request.effort, request.max_tokens) == (proposals.EFFORT, proposals.MAX_OUTPUT_TOKENS)
    _, request = models.request_from({k: v for k, v in payload("x").items() if k != "base_url"})
    assert request.base_url == ai_settings.ANTHROPIC_URL


@pytest.mark.parametrize("overrides, message", [
    ({"api_key": None}, "needs an api_key"), ({"api_key": "short"}, "needs an api_key"),
    ({"api_key": "has a space 0123"}, "needs an api_key"), ({"api_key": "k" * 129}, "needs an api_key"),
    ({"base_url": "ftp://127.0.0.1"}, "base_url"), ({"base_url": "http://127.0.0.1/"}, "base_url"),
    ({"base_url": "http://127.0.0.1?x=1"}, "base_url"), ({"base_url": "http://127.0.0.1#x"}, "base_url"),
    ({"base_url": "http://a b"}, "base_url"), ({"base_url": 5}, "base_url"),
])
def test_the_request_is_checked(overrides, message):
    with pytest.raises(ValueError, match=message) as raised:
        models.request_from({**payload("http://127.0.0.1:8080"), **overrides})
    assert TEST_KEY not in str(raised.value)


def test_in_production_the_request_goes_only_to_the_claude_api(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(PermissionError, match="in production the Claude API is"):
        models.request_from(payload("http://127.0.0.1:8080"))
    _, request = models.request_from(payload(ai_settings.ANTHROPIC_URL))
    assert request.base_url == ai_settings.ANTHROPIC_URL


# -- the worker's settings ---------------------------------------------------------

WORKER = {"QS_PROCESS_ROLE": "ai-worker", "AI_DATABASE_URL": "postgresql+psycopg://u:p@db/x"}


@pytest.mark.parametrize("environ, message", [
    ({"AI_MODEL_PROVIDER": "anthropic"}, "needs AI_ANTHROPIC_API_KEY"),
    ({"AI_ANTHROPIC_API_KEY": "bad key!!"}, "AI_ANTHROPIC_API_KEY must be"),
    ({"AI_ANTHROPIC_URL": "http://127.0.0.1:8080/"}, "AI_ANTHROPIC_URL must be"),
    ({"AI_ANTHROPIC_URL": "http://127.0.0.1:8080", "ENVIRONMENT": "production"}, "may not be changed in production"),
])
def test_the_claude_settings_are_checked(environ, message):
    with pytest.raises(ai_settings.SettingsError, match=message) as raised:
        ai_settings.load({**WORKER, **environ})
    assert "bad key" not in str(raised.value)


def test_the_key_can_come_from_a_file_and_stays_out_of_repr(tmp_path):
    key_file = tmp_path / "anthropic_api_key"
    key_file.write_text(TEST_KEY + "\n", encoding="utf-8")
    settings = ai_settings.load({**WORKER, "AI_MODEL_PROVIDER": "anthropic",
                                 "AI_ANTHROPIC_API_KEY_FILE": str(key_file)})
    assert (settings.model_provider, settings.anthropic_api_key) == ("anthropic", TEST_KEY)
    assert settings.anthropic_url == ai_settings.ANTHROPIC_URL
    assert TEST_KEY not in repr(settings)


def test_a_job_process_inherits_no_claude_setting():
    kept = child.child_environment({"PATH": "/bin", **CANARIES, "AI_ANTHROPIC_API_KEY_FILE": "/run/secrets/k",
                                    "AI_ANTHROPIC_URL": "http://canary.invalid"})
    assert set(kept) <= {"PATH", "QS_PROCESS_ROLE"} and "canary" not in json.dumps(kept)


# -- end to end ----------------------------------------------------------------------

def test_the_worker_extracts_a_paper_through_claude_and_settles_what_it_reports(ext, claude):
    ext.plant(paper(1))
    environ = {"AI_MODEL_PROVIDER": "anthropic", "AI_MODEL": MODEL, "AI_ANTHROPIC_URL": claude.base,
               "AI_ANTHROPIC_API_KEY": TEST_KEY}
    ext.qualify(**environ)
    ended, job = ext.run(**environ)
    assert ended == "succeeded", job
    row = ext.extractions()["2611.00001"]
    assert (row["status"], row["hypothesis_count"]) == ("ok", 1)
    assert (row["requested_model"], row["response_model"], row["response_id"]) == (MODEL, MODEL, "msg_fake0123")
    [reservation] = ext.reservations()
    assert (reservation["status"], reservation["model"], reservation["input_used"], reservation["output_used"],
            reservation["cache_creation_used"], reservation["cache_read_used"]) == ("settled", MODEL, 1200, 180, 0, 0)
    [sent] = claude.requests
    assert sent["headers"]["authorization"] == f"Bearer {TEST_KEY}" and TEST_KEY.encode() not in sent["raw"]
    assert sent["body"]["output_config"]["effort"] == hypotheses.EFFORT
    stored = ext.rows("SELECT payload, result, error FROM {ai}.jobs")
    assert TEST_KEY not in json.dumps(stored, default=str)
