"""Answer one repository question with a local Ollama model.

The repository is indexed with the caller's embedding model and searched
once. That model is released before the OpenAI-compatible client sends
the chat request. No API key is used. Configuration is checked before
the embedding model is constructed.
"""
import argparse
import math
import sys

from Codepilot import RepositoryDiscoveryError
from embeddings import EmbeddingError
from grounded_answer import (
    AnswerGenerationError,
    GroundedAnswer,
    answer_from_results,
)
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


DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5-coder:1.5b"
DEFAULT_TIMEOUT = 120
DEFAULT_TOP_K = 5

_OPERATIONAL = (
    RepositoryDiscoveryError,
    RetrievalOrchestrationError,
    EmbeddingError,
    LLMConnectionError,
    LLMTimeoutError,
    LLMHTTPError,
    LLMResponseError,
    AnswerGenerationError,
)


def _require_question(question):
    if type(question) is not str:
        raise TypeError("question must be a string")
    if question.strip() == "":
        raise ValueError("question must contain non-whitespace text")


def _require_top_k(top_k):
    if type(top_k) is not int:
        raise TypeError("top_k must be an integer")
    if top_k < 1:
        raise ValueError(
            "top_k must be an integer greater than or equal to 1"
        )


def _require_timeout(timeout):
    if type(timeout) is not int and type(timeout) is not float:
        raise TypeError("timeout must be a number")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be greater than 0")


def _parse_timeout(text):
    if type(text) is not str:
        raise argparse.ArgumentTypeError("timeout must be a number")
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("timeout must be a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("timeout must be greater than 0")
    return value


def _parse_top_k(text):
    if type(text) is not str or not text.isascii() or not text.isdigit():
        raise argparse.ArgumentTypeError("top_k must be an integer")
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(
            "top_k must be an integer greater than or equal to 1"
        )
    return value


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="ask_repository.py",
        description="Answer one question from a local repository.",
    )
    parser.add_argument("repo_path")
    parser.add_argument("question")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--timeout",
        type=_parse_timeout,
        default=DEFAULT_TIMEOUT,
    )
    parser.add_argument("--top-k", type=_parse_top_k, default=DEFAULT_TOP_K)
    return parser


def _read_arguments(argv, stdout, stderr):
    parser = _build_parser()
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = stdout
    sys.stderr = stderr
    try:
        try:
            parsed, unknown = parser.parse_known_args(argv)
        except SystemExit as exc:
            code = exc.code
            if type(code) is not int:
                code = 2
            return code
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
    if unknown:
        stderr.write("The chat client configuration is invalid.\n")
        return 2
    return parsed


def make_client(*, base_url, model, timeout):
    """Return an Ollama client with no API key and temperature 0."""
    return OpenAICompatibleClient(
        base_url=base_url,
        model=model,
        api_key=None,
        timeout=timeout,
        temperature=0,
    )


def _release_embedding_model(model):
    """Release an embedding model that owns a ``close`` method."""
    close = getattr(model, "close", None)
    if callable(close):
        close()


def ask_repository(repo_path, question, *, embedding_model, client, top_k):
    """Index ``repo_path`` and return a verified answer.

    ``question`` and ``top_k`` are checked before the index is built.
    The repository is searched once. The embedding model is released
    after that search, including when the search raises, and before
    ``client.complete``.
    """
    _require_question(question)
    _require_top_k(top_k)
    try:
        context = build_retrieval_context(repo_path, model=embedding_model)
        results = search_context(context, question, top_k=top_k)
    finally:
        _release_embedding_model(embedding_model)
    return answer_from_results(results, question, llm=client)


def format_answer(found):
    """Return answer text, grounded citations, and confidence.

    Citation lines come from ``found.citations``. Search results are not
    listed. Source text is not included.
    """
    if type(found) is not GroundedAnswer:
        raise TypeError("found must be a GroundedAnswer")
    lines = [found.answer, "", "Citations:"]
    if found.citations:
        for citation in found.citations:
            lines.append(
                f"{citation.file_path}:{citation.start_line}-{citation.end_line}"
            )
    else:
        lines.append("none")
    lines.extend(["", f"Confidence: {found.confidence}"])
    if found.rejected_evidence_ids:
        rejected = ", ".join(found.rejected_evidence_ids)
        lines.append(f"Rejected evidence ids: {rejected}")
    return "\n".join(lines)


def _operational_message(exc):
    if isinstance(exc, RepositoryDiscoveryError):
        return "The repository path cannot be inspected."
    if isinstance(exc, (RetrievalOrchestrationError, EmbeddingError)):
        return "The repository index could not be built."
    if isinstance(exc, LLMConnectionError):
        return "Ollama is not available at the configured endpoint."
    if isinstance(exc, LLMTimeoutError):
        return "The Ollama request timed out."
    if isinstance(exc, LLMHTTPError):
        status = exc.status_code
        if type(status) is int and status == 404:
            return (
                "The chat request failed with HTTP 404. "
                "Verify the endpoint and model."
            )
        if type(status) is int:
            return f"The Ollama request failed with HTTP {status}."
        return "The Ollama request failed."
    if isinstance(exc, (LLMResponseError, AnswerGenerationError)):
        return "The model response could not be verified."
    raise RuntimeError("unmapped operational error")


def main(
    argv=None,
    *,
    make_embedding_model=None,
    make_llm=None,
    stdout=None,
    stderr=None,
):
    """Answer one question from the command line.

    ``make_embedding_model`` and ``make_llm`` inject test doubles. The
    embedding model is constructed only after the question, ``top_k``,
    timeout, and chat client configuration are valid. Construction is
    inside the operational handler. ``EmbeddingError``,
    ``RetrievalOrchestrationError``, their subclasses, and the other
    exceptions in ``_OPERATIONAL`` print a sanitized stderr line and
    return exit code 1.
    """
    if argv is None:
        argv = sys.argv[1:]
    if stdout is None:
        stdout = sys.stdout
    if stderr is None:
        stderr = sys.stderr
    if make_llm is None:
        make_llm = make_client
    parsed = _read_arguments(argv, stdout, stderr)
    if type(parsed) is int:
        return parsed
    try:
        _require_question(parsed.question)
        _require_top_k(parsed.top_k)
        _require_timeout(parsed.timeout)
    except (TypeError, ValueError) as exc:
        stderr.write(f"{exc}\n")
        return 2
    try:
        client = make_llm(
            base_url=parsed.base_url,
            model=parsed.model,
            timeout=parsed.timeout,
        )
    except (LLMConfigurationError, TypeError):
        stderr.write("The chat client configuration is invalid.\n")
        return 2
    try:
        if make_embedding_model is None:
            from embeddings import LocalEmbeddingModel

            embedding_model = LocalEmbeddingModel()
        else:
            embedding_model = make_embedding_model()
        found = ask_repository(
            parsed.repo_path,
            parsed.question,
            embedding_model=embedding_model,
            client=client,
            top_k=parsed.top_k,
        )
    except _OPERATIONAL as exc:
        stderr.write(_operational_message(exc) + "\n")
        return 1
    stdout.write(format_answer(found) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
