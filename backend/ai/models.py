# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The research model: what answers the hypothesis prompt (backend/ai/hypotheses.py).

The extract driver (backend/ai/extract.py) never calls a model itself. For
each paper it runs ``answer`` in a job process (backend/ai/child.py) with
the payload ``{"provider", "model", "user_message", "timeout_seconds"}``,
plus, for a provider that needs them, ``api_key`` and ``base_url`` (and, for
``openai``, ``token_field``): handed to that process alone, like the OpenAlex
key, and in no payload the database keeps.

The system prompt, the output schema, max_tokens and the effort are not in
the payload:
``answer`` takes them from the code of the payload's ``task`` (TASKS):
``hypotheses`` (the default) from backend/ai/hypotheses.py, ``proposal``
from backend/ai/proposals.py (the propose driver, backend/ai/propose.py).
Each module's PROMPT_VERSION hashes them, so the prompt version a row
records is always the prompt that was sent.

A provider is a ResearchModel: ``answer(request)`` returns one reply,

* ``{"http_status": 200, "stop_reason": ..., "text": ..., "usage": {...},
  "model": ..., "id": ...}`` for an answer, ``usage`` holding the provider's
  input_tokens, cache_creation_input_tokens, cache_read_input_tokens and
  output_tokens;
* ``{"http_status": 429, "retry_after": 30}`` (or any other status) when the
  provider refused the request.

A text longer than its task's MAX_OUTPUT_BYTES is cut here to just past
that size: check_output refuses it as too large either way, and the job
process's output stays bounded. The driver checks the rest of the reply.

Providers (PROVIDERS):

* ``anthropic``: the Claude API, through the official SDK (AnthropicModel).
  One request per job process: the SDK's own retries are off, because the
  driver retries a job and counts its tokens; redirects are not followed,
  because the API never sends one and the key would go with it. The
  structured-output schema and the task's effort go in ``output_config``;
  no thinking or sampling parameter is sent. In production the base URL can
  only be ANTHROPIC_URL.

* ``openai``: any OpenAI-compatible chat completions API (OpenAI, NVIDIA's
  API catalog, Groq, OpenRouter, a vLLM server...), over plain HTTP
  (OpenAIModel): one POST to ``<base_url>/chat/completions``, with the key
  as a bearer token. Like the Claude provider it makes one attempt and
  follows no redirect; the proxy comes only from HTTP_PROXY/HTTPS_PROXY, as
  in backend/ai/oai_fetch.py. The output schema goes in ``response_format``
  as a strict ``json_schema`` named for the task, and nothing else does: no
  JSON-mode or provider-specific fallback, and no sampling or reasoning
  parameter. Whether a model keeps to the schema is the qualification
  gate's to find out. The reply is read into the Claude provider's shape:
  ``finish_reason`` stop, length and content_filter become end_turn,
  max_tokens and refusal (as does a ``refusal`` in the message), any other
  is passed on as it is; only the message's ``content`` is read, never a
  reasoning field; ``prompt_tokens``, which counts cached tokens too,
  becomes input_tokens. A 200 without both token counts is no answer: the
  job process fails, so the reservation counts in full rather than as
  nothing. In production the base URL must be https; which hosts are
  reachable is the egress proxy's allow-list (deploy/smokescreen/acl.yaml).
"""
from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

from . import proposals
from .hypotheses import EFFORT, MAX_OUTPUT_BYTES, MAX_OUTPUT_TOKENS, OUTPUT_SCHEMA, SYSTEM_PROMPT
from .settings import ANTHROPIC_URL, MODEL_ID, OPENAI_API_KEY, OPENAI_TOKEN_FIELDS, openai_url_ok

PAYLOAD_KEYS = frozenset({"provider", "model", "user_message", "timeout_seconds", "api_key", "base_url", "task",
                          "token_field"})
MAX_USER_MESSAGE = 64 * 1024
MAX_TIMEOUT_SECONDS = 600
_API_KEY = re.compile(r"[A-Za-z0-9_-]{8,128}")
_BASE_URL = re.compile(r"https?://[!-~]+")
_RETRY_AFTER = re.compile(r"[0-9]{1,9}")


@dataclass(frozen=True)
class Task:
    """What a prompt is: its system prompt, output schema, limits and effort."""
    system: str
    output_schema: dict
    max_tokens: int
    max_output_bytes: int
    effort: str


TASKS: dict[str, Task] = {
    "hypotheses": Task(SYSTEM_PROMPT, OUTPUT_SCHEMA, MAX_OUTPUT_TOKENS, MAX_OUTPUT_BYTES, EFFORT),
    proposals.TASK: Task(proposals.SYSTEM_PROMPT, proposals.OUTPUT_SCHEMA, proposals.MAX_OUTPUT_TOKENS,
                         proposals.MAX_OUTPUT_BYTES, proposals.EFFORT),
}


@dataclass(frozen=True)
class Request:
    """One request for a prompt of TASKS."""
    model: str
    system: str
    user_message: str
    output_schema: dict
    max_tokens: int
    timeout_seconds: float
    api_key: str | None = field(default=None, repr=False)
    task: str = "hypotheses"
    base_url: str | None = None
    effort: str = EFFORT
    token_field: str = "max_tokens"


class ResearchModel(Protocol):
    def answer(self, request: Request) -> dict:
        """The provider's reply to ``request`` (see the module docstring)."""


# -- the Claude API ------------------------------------------------------------------

def _retry_after(headers) -> int | None:
    value = (headers.get("retry-after") or "").strip() if headers is not None else ""
    return int(value) if _RETRY_AFTER.fullmatch(value) else None


class AnthropicModel:
    """See the module docstring."""

    def answer(self, request: Request) -> dict:
        # Imported here: only a job process that asks Claude pays for the SDK.
        import anthropic

        timeout = anthropic.Timeout(request.timeout_seconds, connect=min(10.0, request.timeout_seconds))
        http = anthropic.DefaultHttpxClient(follow_redirects=False, timeout=timeout)
        client = anthropic.Anthropic(api_key=request.api_key, base_url=request.base_url, max_retries=0,
                                     timeout=timeout, http_client=http)
        with client:
            try:
                message = client.messages.create(
                    model=request.model, max_tokens=request.max_tokens, system=request.system,
                    messages=[{"role": "user", "content": request.user_message}],
                    output_config={"format": {"type": "json_schema", "schema": request.output_schema},
                                   "effort": request.effort})
            except anthropic.APIStatusError as exc:
                return {"http_status": exc.status_code, "retry_after": _retry_after(exc.response.headers)}
            except anthropic.AnthropicError as exc:
                # Only the class: the SDK's message or its cause could name
                # the URL, and nothing of the request leaves this process.
                raise ConnectionError(f"the Claude API request failed: {type(exc).__name__}") from None
        usage = message.usage
        return {"http_status": 200, "stop_reason": message.stop_reason,
                "text": "".join(block.text for block in message.content if block.type == "text"),
                "usage": {name: getattr(usage, name, None) or 0
                          for name in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                                       "output_tokens")},
                "model": message.model, "id": message.id}


# -- OpenAI-compatible APIs -------------------------------------------------------------

OPENAI_USER_AGENT = "quantumsentinel-ai-model/1"
# The most of a chat completion read: the task's answer (at most 64 KiB, as
# much as six times longer as JSON text) and its envelope.
MAX_RESPONSE_BYTES = 1 << 20
_OPENAI_STOPS = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # urllib then raises HTTPError with the 3xx status


def _opener() -> urllib.request.OpenerDirector:
    proxies = {scheme: os.environ[name] for scheme, name in (("http", "HTTP_PROXY"), ("https", "HTTPS_PROXY"))
               if os.environ.get(name)}
    return urllib.request.build_opener(urllib.request.ProxyHandler(proxies), _NoRedirect())


def _count(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("the answer does not say how many tokens it used")
    return value


def read_chat_completion(body: bytes) -> dict:
    """A chat completion, read into the Claude provider's reply shape; raises
    ValueError when it is not one."""
    try:
        out = json.loads(body)
    except ValueError:
        raise ValueError("the answer is not JSON") from None
    choices = out.get("choices") if isinstance(out, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict) \
            or not isinstance(choices[0].get("message"), dict):
        raise ValueError("the answer is not a chat completion")
    usage = out.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("the answer does not say how many tokens it used")
    counts = {"input_tokens": _count(usage.get("prompt_tokens")), "cache_creation_input_tokens": 0,
              "cache_read_input_tokens": 0, "output_tokens": _count(usage.get("completion_tokens"))}
    choice, message = choices[0], choices[0]["message"]
    content, refusal, finish = message.get("content"), message.get("refusal"), choice.get("finish_reason")
    if isinstance(refusal, str) and refusal:
        stop_reason, text = "refusal", ""
    else:
        stop_reason = _OPENAI_STOPS.get(finish, finish) if isinstance(finish, str) else None
        text = content if isinstance(content, str) else ""
    return {"http_status": 200, "stop_reason": stop_reason, "text": text, "usage": counts,
            "model": out.get("model"), "id": out.get("id")}


class OpenAIModel:
    """See the module docstring."""

    def answer(self, request: Request) -> dict:
        body = {"model": request.model, "stream": False, request.token_field: request.max_tokens,
                "messages": [{"role": "system", "content": request.system},
                             {"role": "user", "content": request.user_message}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": request.task, "schema": request.output_schema, "strict": True}}}
        post = urllib.request.Request(
            request.base_url + "/chat/completions", data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {request.api_key}", "Content-Type": "application/json",
                     "Accept": "application/json", "Accept-Encoding": "identity", "User-Agent": OPENAI_USER_AGENT})
        try:
            # request_from allows only an http(s) base URL.
            with _opener().open(post, timeout=request.timeout_seconds) as response:  # nosec B310
                status, headers = response.status, response.headers
                data = response.read(MAX_RESPONSE_BYTES + 1) if status == 200 else b""
        except urllib.error.HTTPError as exc:
            with exc:
                return {"http_status": exc.code, "retry_after": _retry_after(exc.headers)}
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
            # Only the class: the message could name the URL, and nothing of
            # the request leaves this process.
            raise ConnectionError(f"the model provider request failed: {type(exc).__name__}") from None
        if status != 200:
            return {"http_status": status, "retry_after": _retry_after(headers)}
        if len(data) > MAX_RESPONSE_BYTES:
            raise ValueError(f"the answer is larger than {MAX_RESPONSE_BYTES} bytes")
        return read_chat_completion(data)


PROVIDERS: dict[str, type] = {"anthropic": AnthropicModel, "openai": OpenAIModel}


# -- the job process's target ------------------------------------------------------

def _bounded(text, limit: int = MAX_OUTPUT_BYTES):
    """``text``, cut to just past ``limit`` bytes if it is longer."""
    if not isinstance(text, str):
        return text
    data = text.encode("utf-8", "surrogatepass")
    if len(data) <= limit:
        return text
    # A cut inside a character loses at most three bytes, so what is left is
    # still longer than the limit.
    return data[: limit + 4].decode("utf-8", "ignore")


def request_from(payload) -> tuple[str, Request]:
    """The provider and request a payload names; raises ValueError."""
    if not isinstance(payload, dict):
        raise ValueError("the payload is a JSON object")
    unknown = set(payload) - PAYLOAD_KEYS
    if unknown:
        raise ValueError(f"unknown payload keys: {', '.join(sorted(unknown))}")
    provider = payload.get("provider")
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {', '.join(sorted(PROVIDERS))}")
    production = (os.environ.get("ENVIRONMENT") or "").lower() == "production"
    model, message, timeout = payload.get("model"), payload.get("user_message"), payload.get("timeout_seconds")
    if not isinstance(model, str) or not MODEL_ID.fullmatch(model):
        raise ValueError("model is not a model id")
    if not isinstance(message, str) or not message or len(message) > MAX_USER_MESSAGE:
        raise ValueError(f"user_message must be text of at most {MAX_USER_MESSAGE} characters")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= MAX_TIMEOUT_SECONDS:
        raise ValueError(f"timeout_seconds must be from 1 to {MAX_TIMEOUT_SECONDS}")
    api_key, base_url = payload.get("api_key"), payload.get("base_url")
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError("api_key must be text")
    if provider == "anthropic":
        if api_key is None or not _API_KEY.fullmatch(api_key):
            raise ValueError("the anthropic provider needs an api_key of 8 to 128 letters, digits, - or _")
        base_url = ANTHROPIC_URL if base_url is None else base_url
        if not isinstance(base_url, str) or not _BASE_URL.fullmatch(base_url) or any(c in base_url for c in "?#") \
                or base_url.endswith("/"):
            raise ValueError("base_url must be an http(s) URL without a query or a final /")
        if production and base_url != ANTHROPIC_URL:
            raise PermissionError(f"in production the Claude API is {ANTHROPIC_URL}")
    elif provider == "openai":
        if api_key is None or not OPENAI_API_KEY.fullmatch(api_key):
            raise ValueError("the openai provider needs an api_key of 8 to 256 letters, digits, ., - or _")
        if not openai_url_ok(base_url, False):
            raise ValueError("the openai provider needs a base_url: an http(s) URL without a user, a query, "
                             "a fragment or a final /")
        if production and not openai_url_ok(base_url, True):
            raise PermissionError("in production an OpenAI-compatible base_url must be https")
    token_field = payload.get("token_field")
    if provider != "openai" and token_field is not None:
        raise ValueError(f"the {provider} provider takes no token_field")
    token_field = "max_tokens" if token_field is None else token_field
    if token_field not in OPENAI_TOKEN_FIELDS:
        raise ValueError(f"token_field must be one of {', '.join(OPENAI_TOKEN_FIELDS)}")
    name = payload.get("task", "hypotheses")
    if not isinstance(name, str) or name not in TASKS:
        raise ValueError(f"task must be one of {', '.join(sorted(TASKS))}")
    task = TASKS[name]
    return provider, Request(model, task.system, message, task.output_schema, task.max_tokens, float(timeout),
                             api_key, name, base_url, task.effort, token_field)


def answer(payload: dict) -> dict:
    """The ``extract`` and ``propose`` kinds' job process target: one request, its reply."""
    provider, request = request_from(payload)
    reply = PROVIDERS[provider]().answer(request)
    if not isinstance(reply, dict):
        raise TypeError("the provider returned no reply object")
    if "text" in reply:
        reply = {**reply, "text": _bounded(reply["text"], TASKS[request.task].max_output_bytes)}
    return reply
