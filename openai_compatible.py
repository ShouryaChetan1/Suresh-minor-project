"""OpenAI-compatible chat completion client.

``complete`` sends one non-streaming POST to ``/v1/chat/completions``
and returns the assistant message content. The caller supplies the
endpoint, model, key, timeout, and temperature. Redirects are declined
and proxies from the process environment are not consulted.
"""
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)


_MAX_RESPONSE_BYTES = 1048576
_READ_CHUNK_BYTES = 65536


class LLMClientError(Exception):
    """A chat completion request failed."""


class LLMConfigurationError(LLMClientError, ValueError):
    """The client configuration is not usable."""


class LLMConnectionError(LLMClientError):
    """The chat completions endpoint could not be reached."""


class LLMTimeoutError(LLMClientError, TimeoutError):
    """The chat completion request timed out."""


class LLMHTTPError(LLMClientError):
    """The endpoint returned a non-success HTTP status."""

    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__(
            f"chat completion request failed with HTTP {status_code}"
        )


class LLMResponseError(LLMClientError, ValueError):
    """The response body is not a usable chat completion."""


class _NoRedirectHandler(HTTPRedirectHandler):
    """Decline redirects so the default HTTP error handler raises HTTPError.

    Returning None tells the opener to continue with ``http_error_default``.
    No follow-up request is created, and headers are not copied onto one.
    Each status method is defined on this class because the base class
    binds 301, 303, 307, and 308 to the base ``http_error_302`` function.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

    def http_error_301(self, req, fp, code, msg, headers):
        return None

    def http_error_302(self, req, fp, code, msg, headers):
        return None

    def http_error_303(self, req, fp, code, msg, headers):
        return None

    def http_error_307(self, req, fp, code, msg, headers):
        return None

    def http_error_308(self, req, fp, code, msg, headers):
        return None


def _build_opener():
    """Return an opener that does not follow redirects or use a proxy.

    ``ProxyHandler({})`` replaces the default handler, which would read
    proxy settings from the process environment. An empty mapping adds
    no protocol methods, so the opener keeps no proxy handler at all.
    """
    return build_opener(ProxyHandler({}), _NoRedirectHandler)


def _accepts_request(opener):
    if callable(opener):
        return True
    return callable(getattr(opener, "open", None))


def _call_opener(opener, request, timeout):
    """Call a function, or an ``OpenerDirector`` via its ``open`` method.

    ``OpenerDirector`` is not callable. Its ``open`` method takes the
    timeout by keyword because the second positional argument is data.
    """
    open_request = getattr(opener, "open", None)
    if callable(open_request):
        return open_request(request, timeout=timeout)
    return opener(request, timeout=timeout)


def _require_nonempty_string(name, value):
    if type(value) is not str or value == "":
        raise TypeError(f"{name} must be a non-empty string")
    return value


def _empty_explicit_port(netloc):
    hostinfo = netloc.rpartition("@")[2]
    if hostinfo.startswith("["):
        return hostinfo.partition("]")[2] == ":"
    return ":" in hostinfo and hostinfo.partition(":")[2] == ""


def _endpoint_url(base_url):
    _require_nonempty_string("base_url", base_url)
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in base_url):
        raise LLMConfigurationError(
            "base_url must be an absolute http or https URL"
        )
    try:
        parts = urlsplit(base_url)
    except ValueError:
        raise LLMConfigurationError(
            "base_url must have a valid host and port"
        ) from None
    if parts.scheme not in ("http", "https") or parts.netloc == "":
        raise LLMConfigurationError(
            "base_url must be an absolute http or https URL"
        )
    if parts.username is not None or parts.password is not None:
        raise LLMConfigurationError("base_url must not include credentials")
    if parts.query != "" or parts.fragment != "":
        raise LLMConfigurationError(
            "base_url must not include a query or fragment"
        )
    try:
        hostname = parts.hostname
        port = parts.port
    except ValueError:
        raise LLMConfigurationError(
            "base_url must have a valid host and port"
        ) from None
    if not hostname or (port is None and _empty_explicit_port(parts.netloc)):
        raise LLMConfigurationError(
            "base_url must have a valid host and port"
        )
    path = parts.path.rstrip("/")
    if path != "/v1" and not path.endswith("/v1"):
        raise LLMConfigurationError("base_url path must end with /v1")
    return urlunsplit((
        parts.scheme,
        parts.netloc,
        path + "/chat/completions",
        "",
        "",
    ))


def _require_api_key(api_key):
    if api_key is None:
        return None
    if type(api_key) is not str or api_key == "":
        raise TypeError("api_key must be a non-empty string or None")
    try:
        api_key.encode("ascii")
    except UnicodeEncodeError:
        raise LLMConfigurationError(
            "api_key must be visible ASCII without whitespace"
        ) from None
    for char in api_key:
        if char.isspace() or ord(char) < 32 or ord(char) == 127:
            raise LLMConfigurationError(
                "api_key must be visible ASCII without whitespace"
            )
    return api_key


def _require_finite_number(name, value):
    if type(value) is not int and type(value) is not float:
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise LLMConfigurationError(f"{name} must be a finite number")
    return value


def _require_timeout(timeout):
    value = _require_finite_number("timeout", timeout)
    if value <= 0:
        raise LLMConfigurationError(
            "timeout must be a finite number greater than 0"
        )
    return value


def _require_temperature(temperature):
    value = _require_finite_number("temperature", temperature)
    if value < 0 or value > 2:
        raise LLMConfigurationError(
            "temperature must be a finite number from 0 through 2"
        )
    return value


def _build_request(endpoint, model, api_key, temperature, system, user):
    body = {
        "model": model,
        "temperature": temperature,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    request = Request(
        endpoint,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        method="POST",
    )
    request.add_header("Content-Type", "application/json")
    request.add_header("Accept", "application/json")
    if api_key is not None:
        request.add_unredirected_header("Authorization", "Bearer " + api_key)
    return request


def _read_limited(response):
    chunks = []
    total = 0
    while total <= _MAX_RESPONSE_BYTES:
        remaining = _MAX_RESPONSE_BYTES - total + 1
        chunk = response.read(min(_READ_CHUNK_BYTES, remaining))
        if not chunk:
            break
        if type(chunk) is not bytes:
            raise LLMResponseError("chat completion response is not valid JSON")
        total += len(chunk)
        if total > _MAX_RESPONSE_BYTES:
            raise LLMResponseError(
                "chat completion response exceeds 1048576 bytes"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _missing_content():
    raise LLMResponseError(
        "chat completion response is missing choices[0].message.content"
    )


def _parse_response(raw):
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, UnicodeError):
        raise LLMResponseError(
            "chat completion response is not valid JSON"
        ) from None
    if type(value) is not dict:
        raise LLMResponseError("chat completion response is not a JSON object")
    choices = value.get("choices")
    if type(choices) is not list or not choices or type(choices[0]) is not dict:
        _missing_content()
    message = choices[0].get("message")
    if type(message) is not dict or "content" not in message:
        _missing_content()
    content = message["content"]
    if type(content) is not str or content == "":
        raise LLMResponseError(
            "chat completion content must be a non-empty string"
        )
    return content


class OpenAICompatibleClient:
    """One explicit OpenAI-compatible chat client.

    ``opener`` injects a fake for tests. Omitting it uses the standard
    library opener from ``_build_opener``. ``api_key`` is sent only as
    an unredirected ``Authorization`` header, and only when it is not
    ``None``.
    """

    def __init__(
        self,
        *,
        base_url,
        model,
        api_key=None,
        timeout=60,
        temperature=0,
        opener=None,
    ):
        self._endpoint = _endpoint_url(base_url)
        self._base_url = base_url
        self._model = _require_nonempty_string("model", model)
        self._api_key = _require_api_key(api_key)
        self._timeout = _require_timeout(timeout)
        self._temperature = _require_temperature(temperature)
        if opener is not None and not _accepts_request(opener):
            raise TypeError("opener must be callable")
        if opener is None:
            opener = _build_opener()
        self._opener = opener

    def __repr__(self):
        return (
            "OpenAICompatibleClient("
            f"base_url={self._base_url!r}, "
            f"model={self._model!r}, "
            f"timeout={self._timeout!r}, "
            f"temperature={self._temperature!r})"
        )

    def complete(self, *, system, user):
        """Return the assistant content for one system and user message."""
        _require_nonempty_string("system", system)
        _require_nonempty_string("user", user)
        request = _build_request(
            self._endpoint,
            self._model,
            self._api_key,
            self._temperature,
            system,
            user,
        )
        response = None
        try:
            try:
                response = _call_opener(
                    self._opener,
                    request,
                    self._timeout,
                )
                raw = _read_limited(response)
            finally:
                if response is not None:
                    close = getattr(response, "close", None)
                    if callable(close):
                        close()
        except TimeoutError:
            raise LLMTimeoutError(
                "chat completion request timed out"
            ) from None
        except HTTPError as exc:
            status = exc.code
            exc.close()
            raise LLMHTTPError(status) from None
        except URLError as exc:
            # Socket timeouts are caught inside urllib and re-raised as
            # URLError with the TimeoutError stored on reason.
            if isinstance(getattr(exc, "reason", None), TimeoutError):
                raise LLMTimeoutError(
                    "chat completion request timed out"
                ) from None
            raise LLMConnectionError(
                f"could not connect to {self._endpoint}"
            ) from None
        return _parse_response(raw)
