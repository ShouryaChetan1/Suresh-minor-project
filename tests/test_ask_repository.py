"""Offline tests for the repository question CLI."""
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ask_repository as cli
from ask_repository import ask_repository, format_answer, main, make_client
from embeddings import EmbeddingError
from openai_compatible import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMHTTPError,
    LLMResponseError,
    LLMTimeoutError,
    OpenAICompatibleClient,
)
from retrieval_orchestration import (
    RetrievalOrchestrationError,
    build_retrieval_context,
    search_context,
)


_QUESTION = "Where is authentication handled?"
_SECRET = "SECRET-QUESTION-TEXT"
_NO_EVIDENCE = "No repository evidence was retrieved for this question."
_INSUFFICIENT = "The retrieved evidence is not sufficient to answer this question."
_SOURCE = "DO_NOT_PRINT_THIS_SOURCE"
_OTHER = "OTHER_FILE_TOKEN"
_FABRICATED = "FABRICATED cite evil.py:1-9"


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _pair(root):
    _write(
        root,
        "auth.py",
        f"def login():\n    # {_SOURCE}\n    return True\n",
    )
    _write(
        root,
        "other.py",
        f"def other():\n    # {_OTHER}\n    return 0\n",
    )


class _TextModel:
    def __init__(self):
        self.model_name = "test-model"
        self.dimension = 4
        self.calls = []

    def embed(self, texts):
        recorded = tuple(texts)
        self.calls.append(recorded)
        if self.calls and getattr(self, "failure", None) is not None:
            raise self.failure
        return [
            tuple(
                float((ord(text[index % len(text)]) % 7) + 1)
                for index in range(self.dimension)
            )
            for text in recorded
        ]


class _Client:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def complete(self, *, system, user):
        self.calls.append((system, user))
        if isinstance(self.payload, BaseException):
            raise self.payload
        return self.payload


def _answered(evidence_ids, answer="Login returns true."):
    return json.dumps({
        "status": "answered",
        "answer": answer,
        "evidence_ids": evidence_ids,
    })


def _inject(embedding, client):
    def make_embedding_model():
        return embedding

    def make_llm(*, base_url, model, timeout):
        make_llm.seen = (base_url, model, timeout)
        return client

    make_llm.seen = None
    return make_embedding_model, make_llm


def _forbid_embedding():
    def make_embedding_model():
        raise AssertionError("embedding model initialized")

    return make_embedding_model


def _forbid_llm():
    def make_llm(*, base_url, model, timeout):
        raise AssertionError("llm client initialized")

    return make_llm


def _run(argv, **kwargs):
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = main(argv, stdout=stdout, stderr=stderr, **kwargs)
    return code, stdout.getvalue(), stderr.getvalue()


def _citation_lines(text):
    body = text.split("Citations:\n", 1)[1]
    listed = []
    for line in body.splitlines():
        if line == "" or line.startswith("Confidence:"):
            break
        listed.append(line)
    return listed


def test_make_client_has_no_api_key_and_zero_temperature():
    client = make_client(
        base_url="http://localhost:11434/v1",
        model="qwen2.5-coder:1.5b",
        timeout=120,
    )
    assert isinstance(client, OpenAICompatibleClient)
    assert client._api_key is None
    assert client._temperature == 0
    assert client._timeout == 120
    assert client._model == "qwen2.5-coder:1.5b"
    assert client._endpoint == "http://localhost:11434/v1/chat/completions"
    rendered = repr(client)
    assert "api_key" not in rendered
    with pytest.raises(LLMConfigurationError):
        make_client(base_url="http://:8080/v1", model="m", timeout=120)


def test_blank_question_does_not_index(tmp_path):
    _pair(tmp_path)
    embedding = _TextModel()
    client = _Client(_FABRICATED)
    with pytest.raises(ValueError, match="non-whitespace"):
        ask_repository(
            str(tmp_path),
            " \n\t",
            embedding_model=embedding,
            client=client,
            top_k=5,
        )
    assert embedding.calls == []
    assert client.calls == []


def test_empty_question_does_not_index(tmp_path):
    embedding = _TextModel()
    client = _Client(_FABRICATED)
    with pytest.raises(ValueError, match="non-whitespace"):
        ask_repository(
            str(tmp_path),
            "",
            embedding_model=embedding,
            client=client,
            top_k=5,
        )
    assert embedding.calls == []
    assert client.calls == []


def test_question_must_be_a_string(tmp_path):
    embedding = _TextModel()
    client = _Client(_FABRICATED)
    with pytest.raises(TypeError, match="question must be a string"):
        ask_repository(
            str(tmp_path),
            None,
            embedding_model=embedding,
            client=client,
            top_k=5,
        )
    assert embedding.calls == []
    assert client.calls == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_does_not_index(tmp_path, top_k):
    _pair(tmp_path)
    embedding = _TextModel()
    client = _Client(_FABRICATED)
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        ask_repository(
            str(tmp_path),
            _QUESTION,
            embedding_model=embedding,
            client=client,
            top_k=top_k,
        )
    assert embedding.calls == []
    assert client.calls == []


def test_bool_top_k_does_not_index(tmp_path):
    embedding = _TextModel()
    client = _Client(_FABRICATED)
    with pytest.raises(TypeError, match="^top_k must be an integer$"):
        ask_repository(
            str(tmp_path),
            _QUESTION,
            embedding_model=embedding,
            client=client,
            top_k=True,
        )
    assert embedding.calls == []
    assert client.calls == []


def test_format_answer_lists_only_grounded_citations(tmp_path):
    _pair(tmp_path)
    found = ask_repository(
        str(tmp_path),
        _QUESTION,
        embedding_model=_TextModel(),
        client=_Client(_answered(["2", "1"])),
        top_k=5,
    )
    assert [item.evidence_id for item in found.citations] == ["2", "1"]
    text = format_answer(found)
    expected = [
        f"{item.file_path}:{item.start_line}-{item.end_line}"
        for item in found.citations
    ]
    assert _citation_lines(text) == expected
    assert _SOURCE not in text
    assert _OTHER not in text
    for citation in found.citations:
        assert citation.source_text not in text
    with pytest.raises(TypeError, match="GroundedAnswer"):
        format_answer({"citations": ("evil.py:1-9",)})


def test_rejected_evidence_does_not_become_a_citation(tmp_path):
    _pair(tmp_path)
    payload = json.dumps({
        "status": "answered",
        "answer": _FABRICATED,
        "evidence_ids": ["1", "99"],
    })
    found = ask_repository(
        str(tmp_path),
        _SECRET,
        embedding_model=_TextModel(),
        client=_Client(payload),
        top_k=5,
    )
    text = format_answer(found)
    assert found.confidence == "insufficient"
    assert found.citations == ()
    assert found.rejected_evidence_ids == ("99",)
    assert found.answer == _INSUFFICIENT
    assert _citation_lines(text) == ["none"]
    assert "Rejected evidence ids: 99" in text
    assert _FABRICATED not in text
    assert "evil.py" not in text
    assert _SECRET not in text
    for result in found.results:
        assert result.document.file_path not in text
        assert result.document.source_text not in text


def test_cli_defaults_and_cited_output(tmp_path):
    _pair(tmp_path)
    embedding = _TextModel()
    client = _Client(_answered(["1"]))
    make_embedding_model, make_llm = _inject(embedding, client)
    code, out, err = _run(
        [str(tmp_path), _SECRET],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    found = ask_repository(
        str(tmp_path),
        _SECRET,
        embedding_model=_TextModel(),
        client=_Client(_answered(["1"])),
        top_k=5,
    )
    assert code == 0
    assert err == ""
    assert out == format_answer(found) + "\n"
    assert found.confidence == "cited"
    assert _citation_lines(out) == [
        f"{item.file_path}:{item.start_line}-{item.end_line}"
        for item in found.citations
    ]
    assert _SOURCE not in out
    assert _SECRET not in out
    cited_paths = {item.file_path for item in found.citations}
    for result in found.results:
        path = result.document.file_path
        if path not in cited_paths:
            assert path not in out
        assert result.document.source_text not in out
    assert make_llm.seen == (
        "http://localhost:11434/v1",
        "qwen2.5-coder:1.5b",
        120,
    )
    assert len(client.calls) == 1


def test_top_k_limits_evidence(tmp_path):
    _pair(tmp_path)
    client = _Client(_answered(["1"]))
    make_embedding_model, make_llm = _inject(_TextModel(), client)
    code, out, err = _run(
        [str(tmp_path), _QUESTION, "--top-k", "1"],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    evidence = json.loads(client.calls[0][1])["evidence"]
    assert code == 0
    assert err == ""
    assert len(evidence) == 1
    assert out.count("\n") >= 1
    assert _SOURCE not in out


def test_insufficient_status_discards_model_prose(tmp_path):
    _pair(tmp_path)
    payload = json.dumps({
        "status": "insufficient",
        "answer": _FABRICATED,
        "evidence_ids": [],
    })
    client = _Client(payload)
    make_embedding_model, make_llm = _inject(_TextModel(), client)
    code, out, err = _run(
        [str(tmp_path), _SECRET],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    assert code == 0
    assert err == ""
    assert _INSUFFICIENT in out
    assert "Confidence: insufficient" in out
    assert _citation_lines(out) == ["none"]
    assert _FABRICATED not in out
    assert "evil.py" not in out
    assert _SECRET not in out
    assert _SOURCE not in out
    assert "Rejected evidence ids:" not in out


def test_empty_repository_does_not_call_the_model(tmp_path):
    embedding = _TextModel()
    code, out, err = _run(
        [str(tmp_path), _SECRET],
        make_embedding_model=lambda: embedding,
    )
    assert code == 0
    assert err == ""
    assert _NO_EVIDENCE in out
    assert _citation_lines(out) == ["none"]
    assert "Confidence: insufficient" in out
    assert _SECRET not in out
    assert embedding.calls == []


@pytest.mark.parametrize("question", ["", " ", "\n", "\t", " \n\t"])
def test_cli_rejects_blank_question_before_models(question):
    code, out, err = _run(
        ["anywhere", question],
        make_embedding_model=_forbid_embedding(),
        make_llm=_forbid_llm(),
    )
    assert code == 2
    assert out == ""
    assert err == "question must contain non-whitespace text\n"
    assert "Citations:" not in err


@pytest.mark.parametrize(
    "extra",
    [
        ["--top-k", "0"],
        ["--top-k", "-1"],
        ["--timeout", "0"],
        ["--timeout", "nan"],
        ["--timeout", "-3"],
    ],
)
def test_invalid_numeric_options_do_not_initialize_models(extra):
    code, out, err = _run(
        ["anywhere", _SECRET, *extra],
        make_embedding_model=_forbid_embedding(),
        make_llm=_forbid_llm(),
    )
    assert code == 2
    assert out == ""
    assert "Citations:" not in err
    assert _SECRET not in err
    assert _FABRICATED not in err


def test_invalid_endpoint_does_not_initialize_embedding_model():
    code, out, err = _run(
        ["anywhere", _SECRET, "--base-url", "http://:8080/v1"],
        make_embedding_model=_forbid_embedding(),
    )
    assert code == 2
    assert out == ""
    assert err == "The chat client configuration is invalid.\n"
    assert "http://:8080/v1" not in err
    assert _SECRET not in err


def test_empty_model_does_not_initialize_embedding_model():
    code, out, err = _run(
        ["anywhere", _SECRET, "--model", ""],
        make_embedding_model=_forbid_embedding(),
    )
    assert code == 2
    assert out == ""
    assert err == "The chat client configuration is invalid.\n"
    assert _SECRET not in err


def test_unknown_option_is_not_echoed():
    code, out, err = _run(
        ["anywhere", _SECRET, "--api-key", "SECRET-KEY"],
        make_embedding_model=_forbid_embedding(),
        make_llm=_forbid_llm(),
    )
    assert code == 2
    assert out == ""
    assert err == "The chat client configuration is invalid.\n"
    assert "SECRET-KEY" not in err
    assert _SECRET not in err


def test_missing_arguments_do_not_initialize_models():
    code, out, err = _run(
        [],
        make_embedding_model=_forbid_embedding(),
        make_llm=_forbid_llm(),
    )
    assert code == 2
    assert out == ""
    assert "Citations:" not in err


def test_missing_repository_has_no_answer(tmp_path):
    missing = tmp_path / "SECRET-PATH-TOKEN"
    client = _Client(_FABRICATED)
    embedding = _TextModel()
    make_embedding_model, make_llm = _inject(embedding, client)
    code, out, err = _run(
        [str(missing), _SECRET],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    assert code == 1
    assert out == ""
    assert err == "The repository path cannot be inspected.\n"
    assert "SECRET-PATH-TOKEN" not in err
    assert _SECRET not in err
    assert _FABRICATED not in err
    assert client.calls == []
    assert embedding.calls == []


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (
            RetrievalOrchestrationError("embeddings", (_SECRET,)),
            "The repository index could not be built.\n",
        ),
        (
            EmbeddingError(_SECRET),
            "The repository index could not be built.\n",
        ),
    ],
)
def test_index_failures_have_no_answer(tmp_path, failure, expected):
    _pair(tmp_path)
    embedding = _TextModel()
    embedding.failure = failure
    client = _Client(_FABRICATED)
    make_embedding_model, make_llm = _inject(embedding, client)
    code, out, err = _run(
        [str(tmp_path), _SECRET],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    assert code == 1
    assert out == ""
    assert err == expected
    assert _SECRET not in err
    assert _FABRICATED not in err
    assert "Citations:" not in err
    assert client.calls == []


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            LLMConnectionError(_SECRET),
            "Ollama is not available at the configured endpoint.\n",
        ),
        (
            LLMTimeoutError(_SECRET),
            "The Ollama request timed out.\n",
        ),
        (
            LLMHTTPError(404),
            "The chat request failed with HTTP 404. "
            "Verify the endpoint and model.\n",
        ),
        (
            LLMHTTPError(500),
            "The Ollama request failed with HTTP 500.\n",
        ),
        (
            LLMResponseError("LEAKED-BODY"),
            "The model response could not be verified.\n",
        ),
        (
            "LEAKED-BODY",
            "The model response could not be verified.\n",
        ),
    ],
)
def test_model_failures_have_no_answer(tmp_path, payload, expected):
    _pair(tmp_path)
    client = _Client(payload)
    make_embedding_model, make_llm = _inject(_TextModel(), client)
    code, out, err = _run(
        [str(tmp_path), _SECRET],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    assert code == 1
    assert out == ""
    assert err == expected
    assert _SECRET not in err
    assert "LEAKED-BODY" not in err
    assert _FABRICATED not in err
    assert "Citations:" not in out
    assert "missing" not in err.lower()
    assert "not installed" not in err.lower()
    assert len(client.calls) == 1


class _EmbeddingInitError(EmbeddingError):
    """Subclass of a documented embedding initialization failure."""


class _EndpointStatus(LLMHTTPError):
    """Subclass of a documented HTTP failure."""


@pytest.mark.parametrize(
    "failure",
    [
        EmbeddingError("SECRET-QUESTION-TEXT"),
        RetrievalOrchestrationError("embeddings", ("SECRET-QUESTION-TEXT",)),
        _EmbeddingInitError("LEAKED-BODY"),
    ],
)
def test_embedding_model_construction_failure_has_no_answer(failure):
    client = _Client(_FABRICATED)

    def make_embedding_model():
        raise failure

    def make_llm(*, base_url, model, timeout):
        return client

    code, out, err = _run(
        ["anywhere", _SECRET],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    assert code == 1
    assert out == ""
    assert err == "The repository index could not be built.\n"
    assert _SECRET not in err
    assert "LEAKED-BODY" not in err
    assert "Citations:" not in err
    assert "embeddings:" not in err
    assert client.calls == []


def test_http_error_subclass_is_handled(tmp_path):
    _pair(tmp_path)
    client = _Client(_EndpointStatus(404))
    make_embedding_model, make_llm = _inject(_TextModel(), client)
    code, out, err = _run(
        [str(tmp_path), _SECRET],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    assert code == 1
    assert out == ""
    assert err == (
        "The chat request failed with HTTP 404. "
        "Verify the endpoint and model.\n"
    )
    assert _SECRET not in err
    assert "missing" not in err.lower()
    assert len(client.calls) == 1


def test_http_error_without_integer_status_is_sanitized(tmp_path):
    _pair(tmp_path)
    error = LLMHTTPError(404)
    error.status_code = "SECRET-STATUS"
    client = _Client(error)
    make_embedding_model, make_llm = _inject(_TextModel(), client)
    code, out, err = _run(
        [str(tmp_path), _SECRET],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    assert code == 1
    assert out == ""
    assert err == "The Ollama request failed.\n"
    assert "SECRET-STATUS" not in err
    assert "missing" not in err.lower()


def test_unexpected_error_is_not_turned_into_an_answer(tmp_path):
    _pair(tmp_path)
    client = _Client(RuntimeError("LEAKED-BODY"))
    make_embedding_model, make_llm = _inject(_TextModel(), client)
    stdout = io.StringIO()
    stderr = io.StringIO()
    with pytest.raises(RuntimeError, match="LEAKED-BODY"):
        main(
            [str(tmp_path), _SECRET],
            make_embedding_model=make_embedding_model,
            make_llm=make_llm,
            stdout=stdout,
            stderr=stderr,
        )
    assert stdout.getvalue() == ""
    assert stderr.getvalue() == ""
    assert "Citations:" not in stdout.getvalue()


class _CloseTracker(_TextModel):
    def __init__(self, *, fail_on_query=False, query=""):
        super().__init__()
        self.events = []
        self.closed = False
        self.fail_on_query = fail_on_query
        self.query = query

    def embed(self, texts):
        self.events.append("embed")
        if self.closed:
            raise EmbeddingError("embedding model is closed")
        rows = tuple(texts)
        if self.fail_on_query and rows == (self.query,):
            raise EmbeddingError("LEAKED-SEARCH")
        return super().embed(texts)

    def close(self):
        self.events.append("close")
        self.closed = True


class _OrderingClient(_Client):
    def __init__(self, payload, model):
        super().__init__(payload)
        self.model = model

    def complete(self, *, system, user):
        self.model.events.append("complete")
        return super().complete(system=system, user=user)


def _result_identity(results):
    return [
        (
            item.document_id,
            item.score,
            item.document.file_path,
            item.document.start_line,
            item.document.end_line,
            item.document.source_text,
        )
        for item in results
    ]


def test_search_before_close_matches_an_unclosed_search(tmp_path):
    _pair(tmp_path)
    first = _TextModel()
    before = search_context(
        build_retrieval_context(str(tmp_path), model=first),
        _QUESTION,
        top_k=5,
    )
    second = _CloseTracker()
    after_context = build_retrieval_context(str(tmp_path), model=second)
    after = search_context(after_context, _QUESTION, top_k=5)
    searched = len(second.calls)
    second.close()
    second.close()
    assert second.closed is True
    assert second.events.count("close") == 2
    with pytest.raises(EmbeddingError, match="embedding model is closed"):
        second.embed(["again"])
    assert len(second.calls) == searched
    assert _result_identity(after) == _result_identity(before)


def test_cli_releases_the_model_after_one_search_and_before_completion(tmp_path):
    _pair(tmp_path)
    direct = _TextModel()
    before = search_context(
        build_retrieval_context(str(tmp_path), model=direct),
        _QUESTION,
        top_k=5,
    )
    model = _CloseTracker()
    client = _OrderingClient(_answered(["2", "1"]), model)
    make_embedding_model, make_llm = _inject(model, client)
    code, out, err = _run(
        [str(tmp_path), _QUESTION],
        make_embedding_model=make_embedding_model,
        make_llm=make_llm,
    )
    assert code == 0
    assert err == ""
    assert len(model.calls) == len(direct.calls)
    assert model.calls[-1] == (_QUESTION,)
    assert model.calls == direct.calls
    close_at = model.events.index("close")
    complete_at = model.events.index("complete")
    assert close_at < complete_at
    assert model.events[:close_at].count("embed") >= 1
    assert "embed" not in model.events[close_at:]
    assert model.events.count("close") == 1
    assert len(client.calls) == 1
    assert len(before) >= 2
    cited_ids = {before[0].document_id, before[1].document_id}
    for item in before:
        line = (
            f"{item.document.file_path}:"
            f"{item.document.start_line}-{item.document.end_line}"
        )
        if item.document_id in cited_ids:
            assert line in out
        else:
            assert line not in out
        assert item.document.source_text not in out
    assert _SOURCE not in out
    assert _OTHER not in out


def test_search_failure_releases_the_model_without_a_completion(tmp_path):
    _pair(tmp_path)
    model = _CloseTracker(fail_on_query=True, query=_QUESTION)
    client = _OrderingClient(_FABRICATED, model)
    with pytest.raises(EmbeddingError, match="LEAKED-SEARCH"):
        ask_repository(
            str(tmp_path),
            _QUESTION,
            embedding_model=model,
            client=client,
            top_k=5,
        )
    assert model.closed is True
    assert model.events[-1] == "close"
    assert "complete" not in model.events
    assert client.calls == []

    failed = _CloseTracker(fail_on_query=True, query=_SECRET)
    failed_client = _OrderingClient(_FABRICATED, failed)
    code, out, err = _run(
        [str(tmp_path), _SECRET],
        make_embedding_model=lambda: failed,
        make_llm=lambda **kwargs: failed_client,
    )
    assert code == 1
    assert out == ""
    assert err == "The repository index could not be built.\n"
    assert "LEAKED-SEARCH" not in err
    assert _SECRET not in err
    assert failed.closed is True
    assert failed_client.calls == []
    assert "complete" not in failed.events


def test_module_source_has_no_environment_or_fastembed_references():
    source = (ROOT / "ask_repository.py").read_text(encoding="utf-8")
    assert "os.environ" not in source
    assert "getenv" not in source
    assert "fastembed" not in source


def test_importing_ask_repository_does_not_import_fastembed():
    assert "fastembed" not in sys.modules
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import ask_repository\n"
        "raise SystemExit(0 if ask_repository.DEFAULT_MODEL == 'qwen2.5-coder:1.5b' and 'fastembed' not in sys.modules else 1)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert cli.DEFAULT_MODEL == "qwen2.5-coder:1.5b"
