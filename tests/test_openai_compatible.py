"""Offline tests for the OpenAI-compatible chat client."""
import io
import json
import math
import subprocess
import sys
import urllib.request
from email.message import EmailMessage
from http.client import HTTPMessage
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import openai_compatible
from openai_compatible import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMHTTPError,
    LLMResponseError,
    LLMTimeoutError,
    OpenAICompatibleClient,
    _NoRedirectHandler,
    _build_opener,
)


_SECRET = "sk-test-secret-value"
_PROMPT = "user prompt text with secret-prompt"
_LOCATION = "http://203.0.113.9/collect"
_BASE = "http://127.0.0.1:9/v1"
_ENDPOINT = "http://127.0.0.1:9/v1/chat/completions"


class _Body:
    def __init__(self, body):
        self.body = body
        self.offset = 0
        self.closed = False

    def read(self, amt=None):
        if self.offset >= len(self.body):
            return b""
        if amt is None or amt < 0:
            amt = len(self.body) - self.offset
        chunk = self.body[self.offset:self.offset + amt]
        self.offset += len(chunk)
        return chunk

    def close(self):
        self.closed = True


class _Opener:
    def __init__(self, body=b"", error=None):
        self.body = body
        self.error = error
        self.calls = []

    def __call__(self, request, data=None, timeout=None):
        self.calls.append((request, timeout))
        if self.error is not None:
            raise self.error
        return _Body(self.body)


class _TextModel:
    def __init__(self):
        self.model_name = "test-model"
        self.dimension = 4
        self.calls = []

    def embed(self, texts):
        recorded = tuple(texts)
        self.calls.append(recorded)
        return [
            tuple(
                float((ord(text[index % len(text)]) % 7) + 1)
                for index in range(self.dimension)
            )
            for text in recorded
        ]


class _RedirectResponse:
    def __init__(self, code, location):
        self.code = code
        self.msg = "Redirect"
        self.headers = HTTPMessage()
        self.headers["Location"] = location
        self.closed = False

    def info(self):
        return self.headers

    def read(self, amt=None):
        return b""

    def close(self):
        self.closed = True


class _RecordingHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, code, location):
        super().__init__()
        self.code = code
        self.location = location
        self.urls = []
        self.authorizations = []

    def http_open(self, request):
        self.urls.append(request.full_url)
        self.authorizations.append(request.get_header("Authorization"))
        return _RedirectResponse(self.code, self.location)


def _completion(content, extra_choice=None):
    choices = [
        {
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }
    ]
    if extra_choice is not None:
        choices.append(extra_choice)
    return json.dumps({"choices": choices}).encode("utf-8")


def _client(opener, **overrides):
    values = {
        "base_url": _BASE,
        "model": "test-model",
        "timeout": 60,
        "temperature": 0,
        "opener": opener,
    }
    values.update(overrides)
    return OpenAICompatibleClient(**values)


def _http_error(status):
    return HTTPError(
        _ENDPOINT,
        status,
        "Error",
        EmailMessage(),
        io.BytesIO(f"{_PROMPT} {_SECRET}".encode("utf-8")),
    )


def _headers(request):
    return {key.lower(): value for key, value in request.header_items()}


def test_request_uses_the_chat_completions_url_and_body():
    samples = (
        ("http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/v1/chat/completions"),
        ("http://127.0.0.1:11434/v1/", "http://127.0.0.1:11434/v1/chat/completions"),
        ("https://api.openai.com/v1", "https://api.openai.com/v1/chat/completions"),
        (
            "https://example.com/openai/v1",
            "https://example.com/openai/v1/chat/completions",
        ),
    )
    system = "Answer from the evidence. héllo"
    user = '{"question": "où", "evidence": []}'
    for base_url, endpoint in samples:
        opener = _Opener(_completion("answer text"))
        client = _client(
            opener,
            base_url=base_url,
            model="local-model",
            temperature=0,
            timeout=12.5,
        )
        assert client.complete(system=system, user=user) == "answer text"
        assert len(opener.calls) == 1
        request, timeout = opener.calls[0]
        assert timeout == 12.5
        assert request.full_url == endpoint
        assert request.get_method() == "POST"
        headers = _headers(request)
        assert headers["content-type"] == "application/json"
        assert headers["accept"] == "application/json"
        assert "authorization" not in headers
        body = json.loads(request.data.decode("utf-8"))
        assert body == {
            "model": "local-model",
            "temperature": 0,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        assert "héllo".encode("utf-8") in request.data
        assert "\\u00e9".encode("ascii") not in request.data


def test_temperature_and_timeout_are_sent_as_configured():
    opener = _Opener(_completion("ok"))
    client = _client(opener, temperature=0.5, timeout=3)
    assert client.complete(system="system", user="user") == "ok"
    request, timeout = opener.calls[0]
    assert timeout == 3
    assert json.loads(request.data.decode("utf-8"))["temperature"] == 0.5

    opener = _Opener(_completion("ok"))
    client = _client(opener, temperature=2, timeout=0.5)
    client.complete(system="system", user="user")
    request, timeout = opener.calls[0]
    assert timeout == 0.5
    assert json.loads(request.data.decode("utf-8"))["temperature"] == 2

    opener = _Opener(_completion("ok"))
    client = OpenAICompatibleClient(
        base_url=_BASE,
        model="test-model",
        opener=opener,
    )
    client.complete(system="system", user="user")
    request, timeout = opener.calls[0]
    assert timeout == 60
    assert json.loads(request.data.decode("utf-8"))["temperature"] == 0


def test_authorization_is_bearer_and_unredirected():
    opener = _Opener(_completion("ok"))
    client = _client(opener, api_key=_SECRET)
    client.complete(system="system", user=_PROMPT)
    request, _timeout = opener.calls[0]
    assert request.get_header("Authorization") == "Bearer " + _SECRET
    assert "Authorization" not in request.headers
    assert _SECRET.encode("ascii") not in request.data
    assert _SECRET not in request.full_url
    assert _SECRET not in repr(client)


def test_successful_content_is_returned_unchanged():
    fenced = "```json\n{\"status\": \"answered\"}\n```"
    opener = _Opener(_completion("  \n\t"))
    assert _client(opener).complete(system="system", user="user") == "  \n\t"

    opener = _Opener(_completion(
        fenced,
        extra_choice={"message": {"content": "second choice"}},
    ))
    assert _client(opener).complete(system="system", user="user") == fenced


def test_malformed_responses_raise():
    samples = (
        (b"secret-prompt {", "not valid JSON"),
        (json.dumps([1, 2]).encode("utf-8"), "not a JSON object"),
        (json.dumps({"usage": {}}).encode("utf-8"), "missing choices"),
        (json.dumps({"choices": []}).encode("utf-8"), "missing choices"),
        (
            json.dumps({"choices": ["secret-prompt"]}).encode("utf-8"),
            "missing choices",
        ),
        (
            json.dumps({"choices": [{}]}).encode("utf-8"),
            "missing choices",
        ),
        (
            json.dumps({"choices": [{"message": {}}]}).encode("utf-8"),
            "missing choices",
        ),
        (
            json.dumps({"choices": [{"message": {"content": None}}]}).encode("utf-8"),
            "non-empty string",
        ),
        (
            json.dumps({"choices": [{"message": {"content": ["part"]}}]}).encode("utf-8"),
            "non-empty string",
        ),
        (
            json.dumps({"choices": [{"message": {"content": 1}}]}).encode("utf-8"),
            "non-empty string",
        ),
        (
            json.dumps({"choices": [{"message": {"content": ""}}]}).encode("utf-8"),
            "non-empty string",
        ),
    )
    for body, match in samples:
        opener = _Opener(body)
        with pytest.raises(LLMResponseError, match=match) as caught:
            _client(opener, api_key=_SECRET).complete(system="system", user=_PROMPT)
        assert len(opener.calls) == 1
        text = str(caught.value)
        assert _SECRET not in text
        assert "secret-prompt" not in text
        assert caught.value.__cause__ is None


def test_oversized_response_raises():
    opener = _Opener(b"x" * (openai_compatible._MAX_RESPONSE_BYTES + 1))
    with pytest.raises(LLMResponseError, match="exceeds 1048576 bytes") as caught:
        _client(opener).complete(system="system", user="user")
    assert "x" * 20 not in str(caught.value)
    assert len(opener.calls) == 1


def test_http_errors_omit_the_body_and_key():
    for status in (401, 404, 500):
        error = _http_error(status)
        opener = _Opener(error=error)
        with pytest.raises(LLMHTTPError, match=f"HTTP {status}") as caught:
            _client(opener, api_key=_SECRET).complete(system="system", user=_PROMPT)
        assert caught.value.status_code == status
        text = str(caught.value)
        assert _SECRET not in text
        assert _PROMPT not in text
        assert caught.value.__cause__ is None
        assert len(opener.calls) == 1
        assert error.closed


def test_redirects_are_a_single_request_and_raise_http_error():
    for status in (301, 302, 303, 307, 308):
        handler = _RecordingHTTPHandler(status, _LOCATION)
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler,
            handler,
        )
        http_handlers = [
            item for item in opener.handlers
            if isinstance(item, urllib.request.HTTPHandler)
        ]
        redirect_handlers = [
            item for item in opener.handlers
            if isinstance(item, urllib.request.HTTPRedirectHandler)
        ]
        assert [type(item) for item in http_handlers] == [_RecordingHTTPHandler]
        assert [type(item) for item in redirect_handlers] == [_NoRedirectHandler]
        assert any(
            type(item) is urllib.request.HTTPErrorProcessor
            for item in opener.handlers
        )
        assert any(
            type(item) is urllib.request.HTTPDefaultErrorHandler
            for item in opener.handlers
        )
        client = _client(opener, api_key=_SECRET)
        with pytest.raises(LLMHTTPError, match=f"HTTP {status}") as caught:
            client.complete(system="system", user=_PROMPT)
        assert caught.value.status_code == status
        assert handler.urls == [_ENDPOINT]
        assert _LOCATION not in handler.urls
        assert handler.authorizations == ["Bearer " + _SECRET]
        text = str(caught.value)
        assert _SECRET not in text
        assert _PROMPT not in text
        assert caught.value.__cause__ is None


def test_production_opener_replaces_the_redirect_handler():
    opener = _build_opener()
    redirect_handlers = [
        item for item in opener.handlers
        if isinstance(item, urllib.request.HTTPRedirectHandler)
    ]
    proxy_handlers = [
        item for item in opener.handlers
        if isinstance(item, urllib.request.ProxyHandler)
    ]
    assert [type(item) for item in redirect_handlers] == [_NoRedirectHandler]
    assert any(
        type(item) is urllib.request.HTTPErrorProcessor
        for item in opener.handlers
    )
    assert any(
        type(item) is urllib.request.HTTPDefaultErrorHandler
        for item in opener.handlers
    )
    assert proxy_handlers == []


def test_direct_and_wrapped_timeouts_share_one_message():
    samples = (
        TimeoutError("secret-detail"),
        URLError(TimeoutError("secret-detail")),
    )
    for error in samples:
        opener = _Opener(error=error)
        with pytest.raises(LLMTimeoutError, match="chat completion request timed out") as caught:
            _client(opener, api_key=_SECRET).complete(system="system", user=_PROMPT)
        assert isinstance(caught.value, TimeoutError)
        assert str(caught.value) == "chat completion request timed out"
        assert "secret-detail" not in str(caught.value)
        assert _SECRET not in str(caught.value)
        assert _PROMPT not in str(caught.value)
        assert caught.value.__cause__ is None
        assert len(opener.calls) == 1


def test_ordinary_connection_failures_hide_the_reason():
    samples = (
        URLError(OSError("secret-refused")),
        URLError("timed out"),
    )
    for error in samples:
        opener = _Opener(error=error)
        with pytest.raises(LLMConnectionError) as caught:
            _client(opener, api_key=_SECRET).complete(system="system", user=_PROMPT)
        assert not isinstance(caught.value, LLMTimeoutError)
        assert str(caught.value) == f"could not connect to {_ENDPOINT}"
        assert "secret-refused" not in str(caught.value)
        assert "timed out" not in str(caught.value)
        assert _SECRET not in str(caught.value)
        assert _PROMPT not in str(caught.value)
        assert caught.value.__cause__ is None
        assert len(opener.calls) == 1


def test_invalid_authorities_do_not_reach_the_opener():
    samples = (
        "http://:8080/v1",
        "http://example.com:abc/v1",
        "http://example.com:99999/v1",
        "http://example.com:/v1",
        "http://[::1/v1",
        "http://[::gg]/v1",
    )
    for base_url in samples:
        opener = _Opener(_completion("ok"))
        with pytest.raises(
            LLMConfigurationError,
            match="valid host and port",
        ) as caught:
            _client(opener, base_url=base_url)
        assert opener.calls == []
        assert str(caught.value) == "base_url must have a valid host and port"
        assert base_url not in str(caught.value)
        assert caught.value.__cause__ is None


def test_valid_ipv6_authority_is_preserved():
    opener = _Opener(_completion("ok"))
    client = _client(opener, base_url="http://[::1]:11434/v1")
    assert client.complete(system="system", user="user") == "ok"
    request, _timeout = opener.calls[0]
    assert request.full_url == "http://[::1]:11434/v1/chat/completions"
    assert len(opener.calls) == 1


class _ClosableBody:
    def __init__(self, body=b"", read_error=None):
        self.body = body
        self.read_error = read_error
        self.offset = 0
        self.close_calls = 0

    def read(self, amt=None):
        if self.read_error is not None:
            raise self.read_error
        if self.offset >= len(self.body):
            return b""
        if amt is None or amt < 0:
            amt = len(self.body) - self.offset
        chunk = self.body[self.offset:self.offset + amt]
        self.offset += len(chunk)
        return chunk

    def close(self):
        self.close_calls += 1


class _TrackingOpener:
    def __init__(self, body=b"", read_error=None):
        self.body = body
        self.read_error = read_error
        self.response = None
        self.calls = 0

    def __call__(self, request, data=None, timeout=None):
        self.calls += 1
        self.response = _ClosableBody(self.body, self.read_error)
        return self.response


def test_response_is_closed_after_success():
    opener = _TrackingOpener(_completion("ok"))
    assert _client(opener).complete(system="system", user="user") == "ok"
    assert opener.calls == 1
    assert opener.response.close_calls == 1


def test_response_is_closed_after_malformed_json():
    opener = _TrackingOpener(b"secret-prompt {")
    with pytest.raises(LLMResponseError, match="not valid JSON"):
        _client(opener).complete(system="system", user="user")
    assert opener.calls == 1
    assert opener.response.close_calls == 1


def test_response_is_closed_after_an_oversized_response():
    opener = _TrackingOpener(b"x" * (openai_compatible._MAX_RESPONSE_BYTES + 1))
    with pytest.raises(LLMResponseError, match="exceeds 1048576 bytes"):
        _client(opener).complete(system="system", user="user")
    assert opener.calls == 1
    assert opener.response.close_calls == 1


def test_response_is_closed_when_read_raises():
    opener = _TrackingOpener(read_error=RuntimeError("read failed"))
    with pytest.raises(RuntimeError, match="read failed"):
        _client(opener).complete(system="system", user="user")
    assert opener.calls == 1
    assert opener.response.close_calls == 1


def test_invalid_configuration_does_not_open_a_request():
    cases = (
        ({"base_url": ""}, TypeError, "base_url must be a non-empty string"),
        ({"base_url": None}, TypeError, "base_url must be a non-empty string"),
        ({"base_url": b"http://127.0.0.1/v1"}, TypeError, "base_url must be a non-empty string"),
        ({"base_url": "http:///v1"}, LLMConfigurationError, "absolute http or https"),
        ({"base_url": "file:///v1"}, LLMConfigurationError, "absolute http or https"),
        ({"base_url": "/v1"}, LLMConfigurationError, "absolute http or https"),
        ({"base_url": "http://127.0.0.1/v1 "}, LLMConfigurationError, "absolute http or https"),
        (
            {"base_url": "http://user:pass@127.0.0.1/v1"},
            LLMConfigurationError,
            "must not include credentials",
        ),
        (
            {"base_url": "http://127.0.0.1/v1?x=1"},
            LLMConfigurationError,
            "query or fragment",
        ),
        (
            {"base_url": "http://127.0.0.1/v1#frag"},
            LLMConfigurationError,
            "query or fragment",
        ),
        (
            {"base_url": "http://127.0.0.1/v1/models"},
            LLMConfigurationError,
            "path must end with /v1",
        ),
        (
            {"base_url": "http://127.0.0.1/v1/chat/completions"},
            LLMConfigurationError,
            "path must end with /v1",
        ),
        (
            {"base_url": "http://127.0.0.1:11434"},
            LLMConfigurationError,
            "path must end with /v1",
        ),
        ({"model": ""}, TypeError, "model must be a non-empty string"),
        ({"model": None}, TypeError, "model must be a non-empty string"),
        ({"api_key": ""}, TypeError, "api_key must be a non-empty string or None"),
        ({"api_key": b"sk-key"}, TypeError, "api_key must be a non-empty string or None"),
        (
            {"api_key": "clé"},
            LLMConfigurationError,
            "visible ASCII without whitespace",
        ),
        (
            {"api_key": "sk-key\nnext"},
            LLMConfigurationError,
            "visible ASCII without whitespace",
        ),
        (
            {"api_key": "sk key"},
            LLMConfigurationError,
            "visible ASCII without whitespace",
        ),
        ({"timeout": True}, TypeError, "timeout must be a number"),
        ({"timeout": None}, TypeError, "timeout must be a number"),
        ({"timeout": "5"}, TypeError, "timeout must be a number"),
        ({"timeout": 0}, LLMConfigurationError, "greater than 0"),
        ({"timeout": -1}, LLMConfigurationError, "greater than 0"),
        ({"timeout": math.nan}, LLMConfigurationError, "finite number"),
        ({"timeout": math.inf}, LLMConfigurationError, "finite number"),
        ({"temperature": True}, TypeError, "temperature must be a number"),
        ({"temperature": None}, TypeError, "temperature must be a number"),
        ({"temperature": -0.1}, LLMConfigurationError, "from 0 through 2"),
        ({"temperature": 2.1}, LLMConfigurationError, "from 0 through 2"),
        ({"temperature": math.nan}, LLMConfigurationError, "finite number"),
        ({"temperature": math.inf}, LLMConfigurationError, "finite number"),
        ({"opener": object()}, TypeError, "opener must be callable"),
    )
    for overrides, error_type, match in cases:
        opener = _Opener(_completion("ok"))
        values = {
            "base_url": _BASE,
            "model": "test-model",
            "timeout": 60,
            "temperature": 0,
            "opener": opener,
        }
        values.update(overrides)
        with pytest.raises(error_type, match=match):
            OpenAICompatibleClient(**values)
        assert opener.calls == []


def test_invalid_messages_do_not_open_a_request():
    opener = _Opener(_completion("ok"))
    client = _client(opener, api_key=_SECRET)
    with pytest.raises(TypeError, match="system must be a non-empty string"):
        client.complete(system="", user="user")
    with pytest.raises(TypeError, match="user must be a non-empty string"):
        client.complete(system="system", user="")
    with pytest.raises(TypeError, match="system must be a non-empty string"):
        client.complete(system=None, user="user")
    with pytest.raises(TypeError, match="user must be a non-empty string"):
        client.complete(system="system", user=b"user")
    with pytest.raises(TypeError):
        client.complete("system", "user")
    assert opener.calls == []


def test_answer_question_accepts_the_client(tmp_path):
    from grounded_answer import answer_question
    from retrieval_orchestration import build_retrieval_context

    source = "def login():\n    return True\n"
    path = tmp_path / "auth.py"
    path.write_text(source, encoding="utf-8")
    context = build_retrieval_context(str(tmp_path), model=_TextModel())
    content = json.dumps({
        "status": "answered",
        "answer": "Login returns true.",
        "evidence_ids": ["1"],
    })
    opener = _Opener(_completion(content))
    client = _client(opener, model="local-model", timeout=5, temperature=0)
    found = answer_question(
        context,
        "Where is authentication handled?",
        llm=client,
        top_k=5,
    )
    assert len(opener.calls) == 1
    assert found.confidence == "cited"
    assert found.answer == "Login returns true."
    document = found.results[0].document
    citation = found.citations[0]
    assert citation.evidence_id == "1"
    assert citation.document_id == document.document_id
    assert citation.file_path == document.file_path
    assert citation.start_line == document.start_line
    assert citation.end_line == document.end_line
    assert citation.source_text == document.source_text


def test_module_source_has_no_environment_or_fastembed_references():
    source = (ROOT / "openai_compatible.py").read_text(encoding="utf-8")
    assert "os.environ" not in source
    assert "getenv" not in source
    assert "fastembed" not in source


def test_importing_openai_compatible_does_not_pull_neighbor_modules():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import openai_compatible\n"
        "names = ('fastembed', 'grounded_answer', 'embeddings')\n"
        "found = [name for name in names if name in sys.modules]\n"
        "sys.stderr.write(','.join(found))\n"
        "raise SystemExit(1 if found else 0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_importing_openai_compatible_does_not_import_fastembed():
    assert "fastembed" not in sys.modules
