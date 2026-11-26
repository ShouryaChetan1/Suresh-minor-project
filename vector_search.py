"""In-memory cosine search over normalized embedding vectors.

``search`` reads a ``RetrievalIndex`` and an ``EmbeddingIndex``. The query
string is embedded with ``embed_query``. Documents are ranked by the dot
product of that unit vector and each stored unit vector. For these
vectors the dot product is the cosine similarity.

Document ids are not content-addressed. A source change can keep the
same id and leave a stale vector in the index. Before the query is
embedded, each record's ``text_sha256`` must equal the SHA-256 of
``embedding_text`` for the document at the same position. The first
mismatch raises ``VectorSearchError``. No results are returned.

Checks run in this order: index types, query text, ``top_k``, positional
ids, model shape, model name and dimension, then the empty-index return.
A non-empty index is hashed next. The query is embedded only after every
hash matches. Equal scores keep the earlier document.

The indexes are only read. Search runs in memory over the stored tuples.
"""
import math
from dataclasses import dataclass

from chunks import chunk_source_sha256
from embeddings import EmbeddingError, EmbeddingIndex, embed_query
from retrieval import RetrievalDocument, RetrievalIndex, embedding_text


class VectorSearchError(ValueError):
    """A search request violates its contract."""


@dataclass(frozen=True)
class VectorSearchResult:
    """One ranked document.

    ``document`` is the ``RetrievalDocument`` from the index. Citation
    fields are read from that object: ``file_path``, ``start_line``,
    ``end_line``, ``source_text``, and ``document_id``. ``score`` is the
    dot product of the normalized query and the document vector.
    """

    document_id: str
    score: float
    document: RetrievalDocument

    def __post_init__(self):
        if type(self.document_id) is not str or self.document_id == "":
            raise TypeError("document_id must be a non-empty string")
        if type(self.document) is not RetrievalDocument:
            raise TypeError("document must be a RetrievalDocument")
        if self.document.document_id != self.document_id:
            raise VectorSearchError(
                "document_id does not match document.document_id"
            )
        if type(self.score) is not float or not math.isfinite(self.score):
            raise TypeError("score must be a finite float")


def _require_top_k(top_k):
    if type(top_k) is not int:
        raise TypeError("top_k must be an integer")
    if top_k < 1:
        raise VectorSearchError(
            "top_k must be an integer greater than or equal to 1"
        )


def _require_model(model):
    name = getattr(model, "model_name", None)
    dimension = getattr(model, "dimension", None)
    embed = getattr(model, "embed", None)
    if type(name) is not str or name == "":
        raise TypeError("model.model_name must be a non-empty string")
    if type(dimension) is not int or dimension < 1:
        raise TypeError(
            "model.dimension must be an integer greater than or equal to 1"
        )
    if not callable(embed):
        raise TypeError("model.embed must be callable")


def _require_alignment(docs, records):
    if len(records) != len(docs):
        raise VectorSearchError(
            "record count "
            f"{len(records)} does not match document count {len(docs)}"
        )
    for index, (document, record) in enumerate(zip(docs, records, strict=True)):
        if document.document_id != record.document_id:
            raise VectorSearchError(
                f"record at position {index} has document_id "
                f"{record.document_id}; expected {document.document_id}"
            )


def _require_model_agreement(model, embeddings):
    if model.model_name != embeddings.model_name:
        raise VectorSearchError(
            f"model_name {model.model_name!r} does not match "
            f"embedding index {embeddings.model_name!r}"
        )
    if model.dimension != embeddings.dimension:
        raise VectorSearchError(
            f"model dimension {model.dimension} does not match "
            f"embedding index dimension {embeddings.dimension}"
        )


def _require_text_hashes(docs, records):
    """Reject a record whose hash is not the hash of ``embedding_text``."""
    for document, record in zip(docs, records, strict=True):
        expected = chunk_source_sha256(embedding_text(document))
        if record.text_sha256 != expected:
            raise VectorSearchError(
                f"{document.document_id}: text_sha256 is "
                f"{record.text_sha256!r}; expected {expected!r}"
            )


def _dot(left, right):
    total = 0.0
    for left_value, right_value in zip(left, right, strict=True):
        total += left_value * right_value
    return total


def search(documents, embeddings, query, *, model, top_k):
    """Return up to ``top_k`` documents, highest score first.

    ``documents`` and ``embeddings`` are read and left unchanged. The
    result tuple holds the original ``RetrievalDocument`` objects.
    """
    if type(documents) is not RetrievalIndex:
        raise TypeError("documents must be a RetrievalIndex")
    if type(embeddings) is not EmbeddingIndex:
        raise TypeError("embeddings must be an EmbeddingIndex")
    if type(query) is not str:
        raise TypeError("text must be a string")
    if query == "":
        raise EmbeddingError("query text must be a non-empty string")
    _require_top_k(top_k)
    docs = documents.documents
    records = embeddings.records
    _require_alignment(docs, records)
    _require_model(model)
    _require_model_agreement(model, embeddings)
    if not docs:
        return ()
    _require_text_hashes(docs, records)
    query_vector = embed_query(query, model=model)
    scored = []
    for encounter_index, (document, record) in enumerate(
        zip(docs, records, strict=True)
    ):
        if len(record.vector) != len(query_vector):
            raise VectorSearchError(
                f"{document.document_id}: vector dimension "
                f"{len(record.vector)} does not match query dimension "
                f"{len(query_vector)}"
            )
        score = _dot(record.vector, query_vector)
        if not math.isfinite(score):
            raise VectorSearchError(
                f"{document.document_id}: similarity score is not finite"
            )
        scored.append((score, encounter_index, document))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return tuple(
        VectorSearchResult(
            document_id=document.document_id,
            score=score,
            document=document,
        )
        for score, encounter_index, document in scored[:top_k]
    )
