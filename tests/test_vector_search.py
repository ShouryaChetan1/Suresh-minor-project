"""In-memory vector similarity search."""
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import embeddings
import vector_search
from chunks import Chunk, chunk_source_sha256
from embeddings import (
    DIMENSION,
    EmbeddingError,
    EmbeddingIndex,
    EmbeddingRecord,
    LocalEmbeddingModel,
    embed_documents,
)
from retrieval import RetrievalIndex, document_from_chunk, embedding_text
from vector_search import VectorSearchError, VectorSearchResult, search


def _document(source_text="return 1", **overrides):
    end_line = overrides.pop("end_line", len(source_text.split("\n")))
    fields = {
        "chunk_type": overrides.pop("chunk_type", "function"),
        "file_path": overrides.pop("file_path", "pkg/a.py"),
        "source_text": source_text,
        "source_sha256": chunk_source_sha256(source_text),
        "start_line": overrides.pop("start_line", 1),
        "end_line": end_line,
        "ordinal": overrides.pop("ordinal", 0),
        "file_node_id": overrides.pop("file_node_id", "file:pkg/a.py"),
    }
    fields.update(overrides)
    return document_from_chunk(Chunk(**fields))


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


class _RowModel:
    def __init__(self, rows, dimension=2):
        self.model_name = "test-model"
        self.dimension = dimension
        self.rows = rows
        self.calls = []

    def embed(self, texts):
        recorded = tuple(texts)
        self.calls.append(recorded)
        if isinstance(self.rows, dict):
            return [self.rows[text] for text in recorded]
        return self.rows


def _build(documents, vectors, queries):
    rows = {
        embedding_text(document): vector
        for document, vector in zip(documents, vectors, strict=True)
    }
    rows.update(queries)
    model = _RowModel(rows)
    index = RetrievalIndex(tuple(documents))
    built = embed_documents(index, model=model)
    return index, built, model


def _axis_documents():
    axis = _document(source_text="return 1")
    negative = _document(source_text="return 2", start_line=2, end_line=2, ordinal=1)
    oblique = _document(source_text="return 3", start_line=3, end_line=3, ordinal=2)
    source = "alpha\nbeta"
    best = _document(
        source_text=source,
        start_line=10,
        end_line=11,
        ordinal=0,
        file_path="pkg/cited.py",
        file_node_id="file:pkg/cited.py",
    )
    documents = (axis, negative, oblique, best)
    vectors = ((0.0, 1.0), (-1.0, 0.0), (3.0, 4.0), (1.0, 0.0))
    return documents, vectors


def _hash_message(document_id, stored, expected):
    return (
        f"{document_id}: text_sha256 is {stored!r}; expected {expected!r}"
    )


def test_same_document_id_with_a_new_source_is_rejected():
    original = _document(source_text="return 1")
    revised = _document(source_text="return 9")
    assert original.document_id == revised.document_id
    assert original.source_text != revised.source_text
    model = _TextModel()
    built = embed_documents(RetrievalIndex((original,)), model=model)
    stored = built.records[0].text_sha256
    expected = chunk_source_sha256(embedding_text(revised))
    assert stored != expected
    calls = len(model.calls)
    with pytest.raises(VectorSearchError) as caught:
        search(
            RetrievalIndex((revised,)),
            built,
            "query",
            model=model,
            top_k=1,
        )
    assert str(caught.value) == _hash_message(revised.document_id, stored, expected)
    assert len(model.calls) == calls


def test_source_sha256_does_not_satisfy_the_embedding_hash():
    document = _document(source_text="return 1", qualname="pkg.value", name="value")
    model = _TextModel()
    built = embed_documents(RetrievalIndex((document,)), model=model)
    record = built.records[0]
    assert document.source_sha256 != record.text_sha256
    forged = EmbeddingIndex(
        (
            EmbeddingRecord(
                document_id=record.document_id,
                vector=record.vector,
                model_name=record.model_name,
                dimension=record.dimension,
                normalized=True,
                text_sha256=document.source_sha256,
            ),
        ),
        model_name=built.model_name,
        dimension=built.dimension,
    )
    expected = chunk_source_sha256(embedding_text(document))
    calls = len(model.calls)
    with pytest.raises(VectorSearchError) as caught:
        search(RetrievalIndex((document,)), forged, "query", model=model, top_k=1)
    assert str(caught.value) == _hash_message(
        document.document_id,
        document.source_sha256,
        expected,
    )
    assert len(model.calls) == calls


def test_the_first_mismatched_hash_in_encounter_order_is_reported():
    first = _document(source_text="return 1")
    second = _document(source_text="return 2", start_line=2, end_line=2, ordinal=1)
    first_revised = _document(source_text="return 8")
    second_revised = _document(
        source_text="return 9",
        start_line=2,
        end_line=2,
        ordinal=1,
    )
    assert first.document_id == first_revised.document_id
    assert second.document_id == second_revised.document_id
    model = _TextModel()
    built = embed_documents(RetrievalIndex((first, second)), model=model)
    stored = built.records[0].text_sha256
    expected = chunk_source_sha256(embedding_text(first_revised))
    calls = len(model.calls)
    with pytest.raises(VectorSearchError) as caught:
        search(
            RetrievalIndex((first_revised, second_revised)),
            built,
            "query",
            model=model,
            top_k=2,
        )
    assert str(caught.value) == _hash_message(first.document_id, stored, expected)
    assert second.document_id not in str(caught.value)
    assert len(model.calls) == calls


def test_a_later_mismatch_does_not_return_the_earlier_document():
    first = _document(source_text="return 1")
    second = _document(source_text="return 2", start_line=2, end_line=2, ordinal=1)
    second_revised = _document(
        source_text="return 9",
        start_line=2,
        end_line=2,
        ordinal=1,
    )
    model = _TextModel()
    built = embed_documents(RetrievalIndex((first, second)), model=model)
    stored = built.records[1].text_sha256
    expected = chunk_source_sha256(embedding_text(second_revised))
    with pytest.raises(VectorSearchError) as caught:
        search(
            RetrievalIndex((first, second_revised)),
            built,
            "query",
            model=model,
            top_k=2,
        )
    assert str(caught.value) == _hash_message(second.document_id, stored, expected)


def test_valid_hashes_allow_search():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    for document, record in zip(index.documents, built.records, strict=True):
        assert record.document_id == document.document_id
        assert record.text_sha256 == chunk_source_sha256(embedding_text(document))
    results = search(index, built, "query", model=model, top_k=4)
    assert [item.document_id for item in results] == [
        documents[3].document_id,
        documents[2].document_id,
        documents[0].document_id,
        documents[1].document_id,
    ]
    assert model.calls[-1] == ("query",)


def test_known_cosine_similarity_values():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    results = search(index, built, "query", model=model, top_k=4)
    assert [item.score for item in results] == [1.0, 3.0 / 5.0, 0.0, -1.0]
    assert results[0].document_id == documents[3].document_id
    assert results[1].document_id == documents[2].document_id
    assert results[2].document_id == documents[0].document_id
    assert results[3].document_id == documents[1].document_id


def test_negative_scores_rank_by_algebraic_value():
    worse = _document(source_text="return 1")
    closer = _document(source_text="return 2", start_line=2, end_line=2, ordinal=1)
    documents = (worse, closer)
    index, built, model = _build(
        documents,
        ((-1.0, 0.0), (-3.0, -4.0)),
        {"query": (1.0, 0.0)},
    )
    results = search(index, built, "query", model=model, top_k=2)
    assert [item.score for item in results] == [-3.0 / 5.0, -1.0]
    assert [item.document_id for item in results] == [
        closer.document_id,
        worse.document_id,
    ]
    assert results[0].score < 0.0
    assert results[1].score < 0.0


def test_equal_scores_keep_encounter_order():
    first = _document(source_text="return 1")
    second = _document(source_text="return 2", start_line=2, end_line=2, ordinal=1)
    third = _document(source_text="return 3", start_line=3, end_line=3, ordinal=2)
    documents = (first, second, third)
    index, built, model = _build(
        documents,
        ((1.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
        {"tied": (1.0, 0.0), "later": (0.0, 1.0)},
    )
    tied = search(index, built, "tied", model=model, top_k=3)
    assert [item.document_id for item in tied] == [
        first.document_id,
        second.document_id,
        third.document_id,
    ]
    assert [item.score for item in tied] == [1.0, 1.0, 0.0]
    later = search(index, built, "later", model=model, top_k=3)
    assert [item.document_id for item in later] == [
        third.document_id,
        first.document_id,
        second.document_id,
    ]
    assert [item.score for item in later] == [1.0, 0.0, 0.0]
    trimmed = search(index, built, "later", model=model, top_k=2)
    assert [item.document_id for item in trimmed] == [
        third.document_id,
        first.document_id,
    ]


def test_top_k_rejects_bool_and_non_integers():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    calls = len(model.calls)
    for value in (True, False, 1.5, None, "1"):
        with pytest.raises(TypeError, match="top_k must be an integer"):
            search(index, built, "query", model=model, top_k=value)
    assert len(model.calls) == calls


def test_top_k_rejects_zero_and_negative():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    calls = len(model.calls)
    for value in (0, -1, -5):
        with pytest.raises(VectorSearchError) as caught:
            search(index, built, "query", model=model, top_k=value)
        assert str(caught.value) == (
            "top_k must be an integer greater than or equal to 1"
        )
    assert len(model.calls) == calls


def test_top_k_limits_results_and_accepts_oversized_values():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    ranked_ids = [
        documents[3].document_id,
        documents[2].document_id,
        documents[0].document_id,
        documents[1].document_id,
    ]
    assert [item.document_id for item in search(
        index, built, "query", model=model, top_k=1
    )] == ranked_ids[:1]
    assert [item.document_id for item in search(
        index, built, "query", model=model, top_k=2
    )] == ranked_ids[:2]
    assert [item.document_id for item in search(
        index, built, "query", model=model, top_k=4
    )] == ranked_ids
    oversized = search(index, built, "query", model=model, top_k=10)
    assert [item.document_id for item in oversized] == ranked_ids
    assert len(oversized) == 4


def test_empty_index_returns_no_results_without_embedding():
    model = _TextModel()
    index = RetrievalIndex(())
    built = embed_documents(index, model=model)
    assert built.records == ()
    assert search(index, built, "query", model=model, top_k=5) == ()
    assert model.calls == []
    with pytest.raises(EmbeddingError, match="query text must be a non-empty string"):
        search(index, built, "", model=model, top_k=1)
    with pytest.raises(TypeError, match="text must be a string"):
        search(index, built, None, model=model, top_k=1)
    assert model.calls == []

    other = _TextModel()
    other.model_name = "other-model"
    with pytest.raises(VectorSearchError) as caught:
        search(index, built, "query", model=other, top_k=1)
    assert str(caught.value) == (
        "model_name 'other-model' does not match embedding index 'test-model'"
    )
    assert other.calls == []


def test_model_name_and_dimension_mismatch_raise_before_embedding():
    document = _document()
    model = _TextModel(dimension=2)
    index = RetrievalIndex((document,))
    built = embed_documents(index, model=model)
    calls = len(model.calls)

    renamed = _TextModel(dimension=2)
    renamed.model_name = "other-model"
    with pytest.raises(VectorSearchError) as caught:
        search(index, built, "query", model=renamed, top_k=1)
    assert str(caught.value) == (
        "model_name 'other-model' does not match embedding index 'test-model'"
    )
    assert renamed.calls == []

    resized = _TextModel(dimension=2)
    resized.dimension = 9
    with pytest.raises(VectorSearchError) as caught:
        search(index, built, "query", model=resized, top_k=1)
    assert str(caught.value) == (
        "model dimension 9 does not match embedding index dimension 2"
    )
    assert resized.calls == []
    assert len(model.calls) == calls


def test_query_embedding_failures_propagate():
    document = _document()
    good = _RowModel({embedding_text(document): (1.0, 0.0)})
    index = RetrievalIndex((document,))
    built = embed_documents(index, model=good)

    class _Bad:
        def __init__(self, rows):
            self.model_name = "test-model"
            self.dimension = 2
            self.rows = rows
            self.calls = []

        def embed(self, texts):
            self.calls.append(tuple(texts))
            return self.rows

    with pytest.raises(EmbeddingError, match="non-finite"):
        search(index, built, "query", model=_Bad([(float("nan"), 1.0)]), top_k=1)
    with pytest.raises(EmbeddingError, match="zero magnitude"):
        search(index, built, "query", model=_Bad([(0.0, 0.0)]), top_k=1)
    with pytest.raises(EmbeddingError, match="wrong number of vectors"):
        search(index, built, "query", model=_Bad([]), top_k=1)
    with pytest.raises(EmbeddingError, match="real number"):
        search(index, built, "query", model=_Bad([(True, 1.0)]), top_k=1)
    with pytest.raises(EmbeddingError, match="query text must be a non-empty string"):
        search(index, built, "", model=good, top_k=1)
    with pytest.raises(TypeError, match="text must be a string"):
        search(index, built, None, model=good, top_k=1)
    assert good.calls == [(embedding_text(document),)]


def test_results_keep_the_original_documents():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    best = documents[3]
    results = search(index, built, "query", model=model, top_k=4)
    assert results[0].document is best
    assert results[0].document is index.documents[3]
    assert results[0].document_id == best.document_id
    assert results[0].document.file_path == "pkg/cited.py"
    assert results[0].document.start_line == 10
    assert results[0].document.end_line == 11
    assert results[0].document.source_text == "alpha\nbeta"
    assert results[1].document is documents[2]
    assert results[2].document is documents[0]
    assert results[3].document is documents[1]
    assert results[3].document.source_text == "return 2"


def test_search_does_not_mutate_either_index():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    document_tuple = index.documents
    record_tuple = built.records
    vector = record_tuple[0].vector
    text = document_tuple[0].source_text
    by_id = index.by_id
    search(index, built, "query", model=model, top_k=4)
    assert index.documents is document_tuple
    assert built.records is record_tuple
    assert record_tuple[0].vector is vector
    assert document_tuple[0].source_text == text
    assert index.by_id is by_id
    assert index.lookup_id(document_tuple[0].document_id) is document_tuple[0]
    assert built.lookup_id(record_tuple[3].document_id) is record_tuple[3]
    with pytest.raises(AttributeError):
        index.documents = ()
    with pytest.raises(AttributeError):
        built.records = ()


def test_repeated_searches_return_equal_results():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    calls = len(model.calls)
    first_pass = search(index, built, "query", model=model, top_k=3)
    second_pass = search(index, built, "query", model=model, top_k=3)
    assert first_pass == second_pass
    assert [item.score for item in first_pass] == [item.score for item in second_pass]
    assert [item.document_id for item in first_pass] == [
        item.document_id for item in second_pass
    ]
    assert first_pass[0].document is second_pass[0].document
    assert first_pass[0].document is documents[3]
    assert len(model.calls) == calls + 2
    assert model.calls[-2:] == [("query",), ("query",)]


def test_positional_mismatches_raise_before_embedding():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    calls = len(model.calls)
    swapped = EmbeddingIndex(
        (
            built.records[1],
            built.records[0],
            built.records[2],
            built.records[3],
        ),
        model_name=built.model_name,
        dimension=built.dimension,
    )
    with pytest.raises(VectorSearchError) as caught:
        search(index, swapped, "query", model=model, top_k=1)
    assert str(caught.value) == (
        "record at position 0 has document_id "
        f"{documents[1].document_id}; expected {documents[0].document_id}"
    )
    short = EmbeddingIndex(
        (built.records[0],),
        model_name=built.model_name,
        dimension=built.dimension,
    )
    with pytest.raises(VectorSearchError) as caught:
        search(index, short, "query", model=model, top_k=1)
    assert str(caught.value) == (
        "record count 1 does not match document count 4"
    )
    assert len(model.calls) == calls


def test_wrong_types_raise_type_error():
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    with pytest.raises(TypeError, match="documents must be a RetrievalIndex"):
        search(documents, built, "query", model=model, top_k=1)
    with pytest.raises(TypeError, match="embeddings must be an EmbeddingIndex"):
        search(index, built.records, "query", model=model, top_k=1)
    with pytest.raises(TypeError, match="model.model_name must be a non-empty string"):
        search(index, built, "query", model=object(), top_k=1)

    class _BoolDimension:
        model_name = "test-model"
        dimension = True

        def embed(self, texts):
            return [(1.0, 0.0)]

    with pytest.raises(
        TypeError,
        match="model.dimension must be an integer greater than or equal to 1",
    ):
        search(index, built, "query", model=_BoolDimension(), top_k=1)

    class _NoEmbed:
        model_name = "test-model"
        dimension = 2

    with pytest.raises(TypeError, match="model.embed must be callable"):
        search(index, built, "query", model=_NoEmbed(), top_k=1)


def test_checks_run_in_order():
    first = _document(source_text="return 1")
    second = _document(source_text="return 2", start_line=2, end_line=2, ordinal=1)
    revised = _document(source_text="return 9")
    model = _TextModel()
    index = RetrievalIndex((first, second))
    built = embed_documents(index, model=model)
    assert first.document_id == revised.document_id

    with pytest.raises(EmbeddingError, match="query text must be a non-empty string"):
        search(index, built, "", model=model, top_k=0)

    short = EmbeddingIndex(
        (built.records[0],),
        model_name=built.model_name,
        dimension=built.dimension,
    )
    with pytest.raises(
        VectorSearchError,
        match="top_k must be an integer greater than or equal to 1",
    ):
        search(index, short, "query", model=model, top_k=0)

    swapped = EmbeddingIndex(
        (built.records[1], built.records[0]),
        model_name=built.model_name,
        dimension=built.dimension,
    )
    renamed = _TextModel()
    renamed.model_name = "other-model"
    with pytest.raises(VectorSearchError, match="record at position 0"):
        search(index, swapped, "query", model=renamed, top_k=1)
    assert renamed.calls == []

    stale = RetrievalIndex((revised,))
    original = EmbeddingIndex(
        (built.records[0],),
        model_name=built.model_name,
        dimension=built.dimension,
    )
    with pytest.raises(VectorSearchError, match="model_name 'other-model'"):
        search(stale, original, "query", model=renamed, top_k=1)

    class _Boom:
        model_name = "test-model"
        dimension = 4

        def embed(self, texts):
            raise RuntimeError("should not embed")

    with pytest.raises(VectorSearchError, match="text_sha256"):
        search(stale, original, "query", model=_Boom(), top_k=1)


def test_whitespace_query_is_embedded_as_supplied():
    document = _document()
    index, built, model = _build((document,), ((1.0, 0.0),), {" ": (3.0, 4.0)})
    results = search(index, built, " ", model=model, top_k=1)
    assert model.calls[-1] == (" ",)
    assert results[0].score == 3.0 / 5.0
    assert results[0].document is document


def test_search_checks_hashes_itself(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("validate_embedding_index was called")

    monkeypatch.setattr(embeddings, "validate_embedding_index", fail)
    documents, vectors = _axis_documents()
    index, built, model = _build(documents, vectors, {"query": (1.0, 0.0)})
    results = search(index, built, "query", model=model, top_k=1)
    assert results[0].score == 1.0
    assert not hasattr(vector_search, "validate_embedding_index")


def test_importing_vector_search_does_not_import_fastembed():
    assert "fastembed" not in sys.modules


def test_injected_local_model_searches_without_fastembed():
    class _Embedder:
        def __init__(self):
            self.calls = []

        def embed(self, texts):
            self.calls.append(list(texts))
            return [[1.0, *([0.0] * (DIMENSION - 1))] for _ in texts]

    embedder = _Embedder()
    model = LocalEmbeddingModel(embedder=embedder)
    first = _document(source_text="return 1")
    second = _document(source_text="return 2", start_line=2, end_line=2, ordinal=1)
    index = RetrievalIndex((first, second))
    built = embed_documents(index, model=model)
    results = search(index, built, "query", model=model, top_k=1)
    assert results[0].document is first
    assert results[0].score == 1.0
    assert results[0].document_id == first.document_id
    assert embedder.calls[-1] == ["query"]
    assert "fastembed" not in sys.modules


def test_result_contract():
    document = _document()
    result = VectorSearchResult(
        document_id=document.document_id,
        score=1.0,
        document=document,
    )
    assert result.document is document
    with pytest.raises(FrozenInstanceError):
        result.score = 0.0
    with pytest.raises(TypeError, match="score must be a finite float"):
        VectorSearchResult(
            document_id=document.document_id,
            score=True,
            document=document,
        )
    with pytest.raises(TypeError, match="score must be a finite float"):
        VectorSearchResult(
            document_id=document.document_id,
            score=float("nan"),
            document=document,
        )
    with pytest.raises(TypeError, match="document_id must be a non-empty string"):
        VectorSearchResult(document_id="", score=1.0, document=document)
    with pytest.raises(TypeError, match="document must be a RetrievalDocument"):
        VectorSearchResult(document_id=document.document_id, score=1.0, document=object())
    with pytest.raises(
        VectorSearchError,
        match="document_id does not match document.document_id",
    ):
        VectorSearchResult(document_id="chunk:other", score=1.0, document=document)
