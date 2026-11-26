"""Embedding records projected from retrieval documents."""
import math
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import embeddings
from chunks import Chunk, chunk_source_sha256
from retrieval import RetrievalIndex, document_from_chunk, embedding_text
from embeddings import (
    DIMENSION,
    MODEL_NAME,
    EmbeddingError,
    EmbeddingIndex,
    EmbeddingRecord,
    LocalEmbeddingModel,
    embed_documents,
    embed_query,
    validate_embedding_index,
)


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
        rows = []
        for text in recorded:
            rows.append(tuple(
                float((ord(text[index % len(text)]) % 7) + 1)
                for index in range(self.dimension)
            ))
        return rows


class _RowModel:
    def __init__(self, rows, dimension=2):
        self.model_name = "test-model"
        self.dimension = dimension
        self.rows = rows
        self.calls = []

    def embed(self, texts):
        recorded = tuple(texts)
        self.calls.append(recorded)
        if callable(self.rows):
            return self.rows(recorded)
        if isinstance(self.rows, dict):
            return [self.rows[text] for text in recorded]
        return self.rows


def _pair():
    symbol = "function:pkg/a.py:value:1:2"
    first = _document(
        source_text="return 1",
        symbol_node_id=symbol,
        name="value",
        qualname="value",
    )
    second = _document(
        source_text="return 2",
        start_line=2,
        end_line=2,
        ordinal=1,
        symbol_node_id=symbol,
        name="value",
        qualname="value",
    )
    return first, second


def test_model_receives_embedding_text_and_leaves_source_unchanged():
    source = "return 1\r\nreturn 2"
    document = _document(source_text=source, qualname="pkg.value", name="value")
    model = _TextModel()
    embed_documents((document,), model=model)
    assert model.calls == [(embedding_text(document),)]
    assert "\r\n" in model.calls[0][0]
    assert document.source_text == source


def test_symbol_chunks_remain_separate_vectors_in_encounter_order():
    first, second = _pair()
    supplied = [first, second]
    model = _TextModel()
    built = embed_documents(RetrievalIndex(supplied), model=model)
    supplied.append(_document(file_path="pkg/b.py", file_node_id="file:pkg/b.py"))
    assert [record.document_id for record in built.records] == [
        first.document_id,
        second.document_id,
    ]
    assert first.document_id != second.document_id
    assert first.symbol_node_id == second.symbol_node_id
    assert model.calls == [(embedding_text(first), embedding_text(second))]
    assert built.schema_version == 1
    assert built.lookup_id(first.document_id) is built.records[0]
    assert built.lookup_id("missing") is None
    with pytest.raises(AttributeError):
        built.records = ()
    with pytest.raises(FrozenInstanceError):
        built.records[0].vector = ()


def test_the_same_text_produces_the_same_vector():
    document = _document(qualname="value", name="value")
    model = _TextModel()
    first = embed_documents((document,), model=model)
    second = embed_documents((document,), model=model)
    assert first == second
    assert first.records[0].vector == second.records[0].vector
    assert first.records[0].text_sha256 == chunk_source_sha256(embedding_text(document))


def test_normalization_is_shared_and_numerically_safe():
    model = _RowModel({
        "plain": (3.0, 4.0),
        "negative": (-3.0, 4.0),
        "huge": (1e200, 1e200),
    })

    def embed_known(text):
        return embed_query(text, model=model)

    assert embed_known("plain") == (3.0 / 5.0, 4.0 / 5.0)
    assert embed_known("negative") == (-3.0 / 5.0, 4.0 / 5.0)
    huge = embed_known("huge")
    assert huge[0] == pytest.approx(1.0 / math.sqrt(2.0))
    assert huge[1] == pytest.approx(huge[0])
    assert abs(math.hypot(*huge) - 1.0) <= 1e-5
    assert model.calls[0] == ("plain",)
    assert model.calls[2] == ("huge",)

    document = _document()
    text = embedding_text(document)
    shared = _RowModel({text: (3.0, 4.0)})
    query_vector = embed_query(text, model=shared)
    built = embed_documents((document,), model=shared)
    assert query_vector == built.records[0].vector
    assert len(query_vector) == shared.dimension == len(built.records[0].vector)
    assert shared.calls == [(text,), (text,)]
    assert abs(_norm(query_vector) - 1.0) <= 1e-5
    assert abs(_norm(built.records[0].vector) - 1.0) <= 1e-5


def _norm(vector):
    return math.hypot(*vector)


def test_whitespace_query_is_embedded_without_a_prefix():
    model = _RowModel({" ": (3.0, 4.0)})
    vector = embed_query(" ", model=model)
    assert model.calls == [(" ",)]
    assert vector == (3.0 / 5.0, 4.0 / 5.0)


def test_batch_size_preserves_order():
    first, second = _pair()
    third = _document(
        source_text="return 3",
        start_line=3,
        end_line=3,
        ordinal=2,
        qualname="third",
        name="third",
    )
    documents = (first, second, third)
    model = _TextModel()
    built = embed_documents(documents, model=model, batch_size=2)
    assert [len(call) for call in model.calls] == [2, 1]
    assert [text for call in model.calls for text in call] == [
        embedding_text(document) for document in documents
    ]
    assert [record.document_id for record in built.records] == [
        document.document_id for document in documents
    ]


def test_empty_documents_do_not_call_the_model():
    model = _TextModel()
    built = embed_documents(RetrievalIndex(()), model=model)
    assert built.records == ()
    assert built.model_name == model.model_name
    assert built.dimension == model.dimension
    assert model.calls == []
    assert validate_embedding_index(RetrievalIndex(()), built) == ()


def test_contract_failures_raise_embedding_error():
    document = _document()
    with pytest.raises(EmbeddingError, match="duplicate document id"):
        embed_documents((document, document), model=_TextModel())

    with pytest.raises(EmbeddingError, match="wrong number of vectors"):
        embed_documents((document, _pair()[1]), model=_RowModel([(1.0, 0.0)], dimension=2))

    with pytest.raises(EmbeddingError, match="zero magnitude"):
        embed_documents((document,), model=_RowModel([(0.0, 0.0)]))

    with pytest.raises(EmbeddingError, match="non-finite"):
        embed_documents((document,), model=_RowModel([(float("nan"), 1.0)]))
    with pytest.raises(EmbeddingError, match="non-finite"):
        embed_query("nan", model=_RowModel([(float("inf"), 1.0)]))

    with pytest.raises(EmbeddingError, match="vector dimension 1 does not match model dimension 2"):
        embed_documents((document,), model=_RowModel([(1.0,)], dimension=2))

    with pytest.raises(EmbeddingError, match="real number"):
        embed_query("bool", model=_RowModel([(True, 1.0)]))

    with pytest.raises(EmbeddingError, match="query text must be a non-empty string"):
        embed_query("", model=_TextModel())

    with pytest.raises(EmbeddingError, match="batch_size must be an integer greater than or equal to 1"):
        embed_documents((document,), model=_TextModel(), batch_size=0)

    first, second = _pair()

    class _FailSecond:
        model_name = "test-model"
        dimension = 2
        def __init__(self):
            self.calls = 0
        def embed(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("model failed")
            return [(1.0, 0.0) for _ in texts]

    with pytest.raises(RuntimeError, match="model failed"):
        embed_documents((first, second), model=_FailSecond(), batch_size=1)

    with pytest.raises(EmbeddingError, match="vector is not normalized"):
        EmbeddingRecord(
            document_id=document.document_id,
            vector=(3.0, 4.0),
            model_name="test-model",
            dimension=2,
            normalized=True,
            text_sha256=chunk_source_sha256("return 1"),
        )


def test_wrong_types_raise_type_error():
    document = _document()
    model = _TextModel()
    with pytest.raises(TypeError, match="documents must be a sequence of RetrievalDocument"):
        embed_documents(object(), model=model)
    with pytest.raises(TypeError, match="documents must be a sequence of RetrievalDocument"):
        embed_documents("nope", model=model)
    with pytest.raises(TypeError, match="documents element must be a RetrievalDocument"):
        embed_documents((object(),), model=model)
    with pytest.raises(TypeError, match="model.model_name must be a non-empty string"):
        embed_documents((), model=object())
    with pytest.raises(TypeError, match="text must be a string"):
        embed_query(None, model=model)
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        embed_documents((document,), model=model, batch_size=True)
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        embed_documents((document,), model=model, batch_size=1.5)
    with pytest.raises(TypeError, match="embeddings must be an EmbeddingIndex"):
        validate_embedding_index((document,), None)
    with pytest.raises(TypeError, match="texts must be a sequence of strings"):
        LocalEmbeddingModel(embedder=_TextModel()).embed("plain")
    with pytest.raises(TypeError, match="cache_dir must be a non-empty string"):
        LocalEmbeddingModel(embedder=_TextModel(), cache_dir="")


def test_validate_embedding_index_reports_stable_messages():
    first, second = _pair()
    documents = RetrievalIndex((first, second))
    model = _TextModel()
    built = embed_documents(documents, model=model)
    calls = len(model.calls)
    assert validate_embedding_index(documents, built) == ()
    assert len(model.calls) == calls

    dropped = type(built)(
        (built.records[0],),
        model_name=built.model_name,
        dimension=built.dimension,
    )
    assert validate_embedding_index(documents, dropped) == (
        "embeddings: record count 1 does not match document count 2",
        f"embeddings: by_id[{second.document_id}] does not match encounter order",
    )

    bad_hash = chunk_source_sha256("other")
    record = built.records[0]
    replaced = type(built)((
        EmbeddingRecord(
            document_id=record.document_id,
            vector=record.vector,
            model_name=record.model_name,
            dimension=record.dimension,
            normalized=True,
            text_sha256=bad_hash,
        ),
    ), model_name=built.model_name, dimension=built.dimension)
    assert validate_embedding_index((first,), replaced) == (
        f"{first.document_id}: text_sha256 is {bad_hash!r}; "
        f"expected {record.text_sha256!r}",
    )


def test_embed_documents_does_not_mutate_the_retrieval_index():
    first, second = _pair()
    index = RetrievalIndex((first, second))
    records = index.documents
    text = records[0].source_text
    embed_documents(index, model=_TextModel())
    assert index.documents is records
    assert records[0].source_text == text
    assert records[1].source_text == "return 2"


def test_local_embedding_model_uses_the_pinned_model():
    class _Embedder:
        def embed(self, texts):
            self.texts = list(texts)
            return [[1.5, 2.5] for _ in texts]

    embedder = _Embedder()
    model = LocalEmbeddingModel(embedder=embedder)
    assert MODEL_NAME == "jinaai/jina-embeddings-v2-base-code"
    assert DIMENSION == 768
    assert model.model_name == MODEL_NAME
    assert model.dimension == DIMENSION
    assert model.embed(["alpha"]) == ((1.5, 2.5),)
    assert embedder.texts == ["alpha"]
    embedder.embed = lambda texts: [[float("nan"), 1.0] for _ in texts]
    with pytest.raises(EmbeddingError, match="non-finite"):
        model.embed(["quiet"])
    embedder.embed = lambda texts: []
    with pytest.raises(EmbeddingError, match="wrong number of vectors"):
        model.embed(["quiet"])

    assert "100 lines is not guaranteed" in embeddings.__doc__
    assert "8192-token" in embeddings.__doc__
    assert "does not count tokens" in embeddings.__doc__
    assert "does not pin the downloaded model artifact" in embeddings.__doc__
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "fastembed==0.9.1" in requirements
    assert "does not pin the downloaded" in requirements


def test_close_releases_the_embedder_and_can_be_repeated():
    calls = []

    class _Embedder:
        def embed(self, texts):
            calls.append(list(texts))
            return [[1.0, 2.0] for _ in texts]

    embedder = _Embedder()
    model = LocalEmbeddingModel(embedder=embedder)
    assert model.embed(["keep"]) == ((1.0, 2.0),)
    model.close()
    model.close()
    assert model._embedder is None
    with pytest.raises(EmbeddingError, match="embedding model is closed"):
        model.embed(["again"])
    assert calls == [["keep"]]
    assert "fastembed" not in sys.modules


def test_importing_embeddings_does_not_import_fastembed():
    assert "fastembed" not in sys.modules


def test_embedding_index_is_unhashable():
    index = EmbeddingIndex(
        (),
        model_name="test-model",
        dimension=2,
    )
    with pytest.raises(TypeError):
        hash(index)


def test_normalization_handles_near_max_float_values():
    model = _RowModel({
        "huge": (1e308, 1e308),
    })
    vector = embed_query("huge", model=model)
    expected = 1.0 / math.sqrt(2.0)

    assert vector[0] == pytest.approx(expected)
    assert vector[1] == pytest.approx(expected)
    assert math.hypot(*vector) == pytest.approx(1.0)
