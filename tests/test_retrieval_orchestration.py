"""Retrieval orchestration from a repository path to ranked documents."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import retrieval_orchestration
from chunk_pipeline import build_chunk_report
from chunks import ChunkValidationError
from embeddings import EmbeddingError, embed_documents
from retrieval import build_retrieval_index, embedding_text
from Codepilot import inspect_repository
from retrieval_orchestration import (
    RetrievalOrchestrationError,
    build_retrieval_context,
    search_context,
)
from vector_search import VectorSearchError, search


FUNCTION = (
    "def process():\n"
    "    first = 1\n"
    "    second = 2\n"
    "    third = 3\n"
)


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class _TextModel:
    def __init__(self, dimension=4):
        self.model_name = "test-model"
        self.dimension = dimension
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


def _cited(root):
    _write(root, "cited.py", "def value():\n    return 1\n")


def test_repository_search_matches_manual_search_and_keeps_citations(tmp_path):
    _cited(tmp_path)
    model = _TextModel()
    context = build_retrieval_context(str(tmp_path), model=model)
    report = inspect_repository(str(tmp_path), retain_source=True)
    built = build_chunk_report(report)
    manual_model = _TextModel()
    documents = build_retrieval_index(built.index)
    embeddings = embed_documents(documents, model=manual_model)
    expected = search(documents, embeddings, "find value", model=manual_model, top_k=5)
    found = search_context(context, "find value", top_k=5)
    assert found == expected
    assert len(found) == 1
    result = found[0]
    cited = context.documents.documents[0]
    assert result.document is cited
    assert result.document_id == cited.document_id
    assert result.score == expected[0].score
    assert result.document.file_path == "cited.py"
    assert result.document.start_line == 1
    assert result.document.end_line == 2
    assert result.document.source_text == "def value():\n    return 1"
    assert cited.qualname == "value"
    assert context.root == report.root
    assert context.chunk_complete is True
    assert context.inspection_complete is True
    assert context.failures == ()
    assert context.schema_version == 1


def test_repeated_queries_embed_only_the_query(tmp_path):
    _cited(tmp_path)
    model = _TextModel()
    context = build_retrieval_context(str(tmp_path), model=model)
    document_texts = {
        embedding_text(document) for document in context.documents.documents
    }
    assert document_texts
    assert {text for call in model.calls for text in call} >= document_texts
    calls = len(model.calls)
    first = search_context(context, "find value", top_k=1)
    second = search_context(context, "find value", top_k=1)
    search_context(context, "other", top_k=1)
    assert first == second
    assert first[0].document is second[0].document
    assert first[0].document is context.documents.documents[0]
    assert model.calls[calls:] == [("find value",), ("find value",), ("other",)]
    for call in model.calls[calls:]:
        assert call[0] not in document_texts


def test_partial_repository_keeps_failures_and_searches_the_valid_file(tmp_path):
    _write(tmp_path, "good.py", "def value():\n    return 1\n")
    _write(tmp_path, "bad.py", "def (\n")
    _write(tmp_path, "notes.md", "# title\n")
    model = _TextModel()
    context = build_retrieval_context(str(tmp_path), model=model)
    report = inspect_repository(str(tmp_path), retain_source=True)
    built = build_chunk_report(report)
    assert context.failures == built.failures
    assert context.skipped == report.skipped
    assert context.inspection_complete is report.complete is False
    assert context.chunk_complete is False
    reasons = {Path(item.file_path).name: item.reason for item in context.failures}
    assert reasons["bad.py"] == "syntax_error"
    assert reasons["notes.md"] == "not_python"
    found = search_context(context, "value", top_k=5)
    assert [item.document.file_path for item in found] == ["good.py"]
    assert found[0].document is context.documents.documents[0]
    assert found[0].document.source_text == "def value():\n    return 1"


def test_empty_repository_does_not_embed(tmp_path):
    model = _TextModel()
    context = build_retrieval_context(str(tmp_path), model=model)
    report = inspect_repository(str(tmp_path), retain_source=True)
    assert context.root == report.root
    assert context.documents.documents == ()
    assert context.embeddings.records == ()
    assert context.embeddings.model_name == "test-model"
    assert context.embeddings.dimension == 4
    assert context.failures == ()
    assert context.skipped == ()
    assert context.chunk_complete is True
    assert context.inspection_complete is True
    assert context.truncated is False
    assert context.truncation_reason is None
    assert search_context(context, "query", top_k=3) == ()
    assert model.calls == []


def test_chunk_report_matches_build_chunk_report_when_split(tmp_path, monkeypatch):
    _write(tmp_path, "fn.py", FUNCTION)
    captured = []
    real_split = retrieval_orchestration.split_oversized_chunks

    def split(coverage, *, max_chunk_lines):
        produced = real_split(coverage, max_chunk_lines=max_chunk_lines)
        captured.append(produced)
        return produced

    monkeypatch.setattr(retrieval_orchestration, "split_oversized_chunks", split)
    model = _TextModel()
    context = build_retrieval_context(str(tmp_path), model=model, max_chunk_lines=1)
    report = inspect_repository(str(tmp_path), retain_source=True)
    narrowed = build_chunk_report(report, max_chunk_lines=1)
    wide = build_chunk_report(report, max_chunk_lines=100)
    assert captured[0] == narrowed
    assert [document.source_text for document in context.documents.documents] == [
        chunk.source_text for chunk in narrowed.index.chunks
    ]
    assert [document.document_id for document in context.documents.documents] == [
        chunk.chunk_id for chunk in narrowed.index.chunks
    ]
    assert [document.start_line for document in context.documents.documents] == [
        chunk.start_line for chunk in narrowed.index.chunks
    ]
    assert [document.end_line for document in context.documents.documents] == [
        chunk.end_line for chunk in narrowed.index.chunks
    ]
    assert context.failures == narrowed.failures
    assert len(narrowed.index.chunks) > len(wide.index.chunks)


def test_validation_failures_stop_the_following_stage(tmp_path, monkeypatch):
    _cited(tmp_path)
    model = _TextModel()

    def retrieval_built(chunk_index):
        raise AssertionError("build_retrieval_index was called")

    monkeypatch.setattr(
        retrieval_orchestration,
        "validate_chunk_report",
        lambda coverage, report: ("first", "second"),
    )
    monkeypatch.setattr(
        retrieval_orchestration,
        "build_retrieval_index",
        retrieval_built,
    )
    with pytest.raises(RetrievalOrchestrationError) as caught:
        build_retrieval_context(str(tmp_path), model=model)
    assert caught.value.stage == "chunks"
    assert caught.value.messages == ("first", "second")
    assert str(caught.value) == "chunks: first; second"
    assert isinstance(caught.value, ValueError)

    monkeypatch.undo()

    def embed_built(*args, **kwargs):
        raise AssertionError("embed_documents was called")

    monkeypatch.setattr(
        retrieval_orchestration,
        "validate_retrieval_index",
        lambda chunk_index, retrieval_index: ("retrieval drifted",),
    )
    monkeypatch.setattr(retrieval_orchestration, "embed_documents", embed_built)
    with pytest.raises(RetrievalOrchestrationError) as caught:
        build_retrieval_context(str(tmp_path), model=model)
    assert caught.value.stage == "retrieval"
    assert caught.value.messages == ("retrieval drifted",)
    assert str(caught.value) == "retrieval: retrieval drifted"

    monkeypatch.undo()
    monkeypatch.setattr(
        retrieval_orchestration,
        "validate_embedding_index",
        lambda documents, embeddings: ("embeddings drifted",),
    )
    with pytest.raises(RetrievalOrchestrationError) as caught:
        build_retrieval_context(str(tmp_path), model=model)
    assert caught.value.stage == "embeddings"
    assert caught.value.messages == ("embeddings drifted",)
    assert str(caught.value) == "embeddings: embeddings drifted"
    assert model.calls


def test_invalid_max_chunk_lines_does_not_inspect(tmp_path, monkeypatch):
    def inspected(*args, **kwargs):
        raise AssertionError("inspect_repository was called")

    monkeypatch.setattr(retrieval_orchestration, "inspect_repository", inspected)
    model = _TextModel()
    for value in (True, False, "100", 1.5, None):
        with pytest.raises(TypeError, match="max_chunk_lines must be an integer"):
            build_retrieval_context(str(tmp_path), model=model, max_chunk_lines=value)
    for value in (0, -1):
        with pytest.raises(
            ChunkValidationError,
            match="max_chunk_lines must be an integer greater than or equal to 1",
        ):
            build_retrieval_context(str(tmp_path), model=model, max_chunk_lines=value)


def test_invalid_batch_size_raises_from_embed_documents(tmp_path):
    _cited(tmp_path)
    model = _TextModel()
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        build_retrieval_context(str(tmp_path), model=model, batch_size=True)
    with pytest.raises(
        EmbeddingError,
        match="batch_size must be an integer greater than or equal to 1",
    ):
        build_retrieval_context(str(tmp_path), model=model, batch_size=0)
    assert model.calls == []


def test_invalid_top_k_matches_search(tmp_path):
    _cited(tmp_path)
    model = _TextModel()
    context = build_retrieval_context(str(tmp_path), model=model)
    calls = len(model.calls)
    for value in (True, False, 1.5, None):
        with pytest.raises(TypeError, match="top_k must be an integer"):
            search_context(context, "query", top_k=value)
    for value in (0, -1):
        with pytest.raises(
            VectorSearchError,
            match="top_k must be an integer greater than or equal to 1",
        ):
            search_context(context, "query", top_k=value)
    with pytest.raises(EmbeddingError, match="query text must be a non-empty string"):
        search_context(context, "", top_k=1)
    assert len(model.calls) == calls
    best = search_context(context, "query", top_k=1)
    oversized = search_context(context, "query", top_k=10)
    assert len(best) == 1
    assert len(oversized) == len(context.documents.documents)
    assert oversized[0].document_id == best[0].document_id
    assert oversized[0].document is best[0].document


def test_search_does_not_mutate_the_context(tmp_path):
    _cited(tmp_path)
    model = _TextModel()
    context = build_retrieval_context(str(tmp_path), model=model)
    documents = context.documents
    document_tuple = documents.documents
    embeddings = context.embeddings
    record_tuple = embeddings.records
    vector = record_tuple[0].vector
    text = document_tuple[0].source_text
    failures = context.failures
    search_context(context, "query", top_k=1)
    assert context.documents is documents
    assert context.embeddings is embeddings
    assert documents.documents is document_tuple
    assert embeddings.records is record_tuple
    assert record_tuple[0].vector is vector
    assert document_tuple[0].source_text == text
    assert context.failures is failures
    assert context.model is model
    with pytest.raises(AttributeError):
        context.documents = documents
    with pytest.raises(AttributeError):
        context.root = context.root
    with pytest.raises(TypeError):
        hash(context)


def test_changed_model_metadata_is_rejected(tmp_path):
    _cited(tmp_path)
    model = _TextModel()
    context = build_retrieval_context(str(tmp_path), model=model)
    calls = len(model.calls)
    model.model_name = "other-model"
    with pytest.raises(VectorSearchError) as caught:
        search_context(context, "find value", top_k=1)
    assert str(caught.value) == (
        "model_name 'other-model' does not match embedding index 'test-model'"
    )
    model.model_name = "test-model"
    model.dimension = 9
    with pytest.raises(VectorSearchError) as caught:
        search_context(context, "find value", top_k=1)
    assert str(caught.value) == (
        "model dimension 9 does not match embedding index dimension 4"
    )
    assert len(model.calls) == calls


def test_equal_contexts_use_model_metadata(tmp_path):
    _cited(tmp_path)
    first_model = _TextModel()
    second_model = _TextModel()
    first = build_retrieval_context(str(tmp_path), model=first_model)
    second = build_retrieval_context(str(tmp_path), model=second_model)
    assert first == second
    assert first.model is not second.model
    first_model.model_name = "other-model"
    assert first != second
    with pytest.raises(TypeError, match="context must be a RetrievalContext"):
        search_context(object(), "query", top_k=1)


def test_importing_retrieval_orchestration_does_not_import_fastembed():
    assert "fastembed" not in sys.modules
