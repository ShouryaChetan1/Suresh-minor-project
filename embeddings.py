"""Embeddings for retrieval documents.

Documents are embedded from ``embedding_text``. Queries are embedded as
the supplied string. Both paths use one model object, the same ``embed``
call, and the same L2 normalization. There is no query prefix and no
separate query model.

``MODEL_NAME`` is ``jinaai/jina-embeddings-v2-base-code``. Pinning
``fastembed==0.9.1`` does not pin the downloaded model artifact.
FastEmbed resolves the ONNX files when ``LocalEmbeddingModel`` is
constructed without an injected embedder.

A chunk of 100 lines is not guaranteed to fit in the model's 8192-token
window. This module does not count tokens and does not split text. Text
that exceeds the model window may be truncated by the model, and this
module does not detect that truncation.
"""
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from chunks import chunk_source_sha256
from retrieval import RetrievalDocument, RetrievalIndex, embedding_text



MODEL_NAME = "jinaai/jina-embeddings-v2-base-code"
DIMENSION = 768
_NORM_TOLERANCE = 1e-5
_DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "fastembed"


class EmbeddingError(ValueError):
    """An embedding record or index violates its contract."""


def _components(vector):
    if isinstance(vector, (str, bytes)) or isinstance(vector, Mapping):
        raise EmbeddingError("vector must be a sequence of real numbers")
    try:
        return tuple(vector)
    except TypeError:
        raise EmbeddingError(
            "vector must be a sequence of real numbers"
        ) from None


def _float_vector(vector):
    """Return Python floats, rejecting booleans and non-finite values."""
    floats = []
    for value in _components(vector):
        if type(value) is bool or isinstance(value, (str, bytes, bytearray)):
            raise EmbeddingError("vector value must be a real number")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise EmbeddingError("vector value must be a real number") from None
        if not math.isfinite(number):
            raise EmbeddingError("vector contains a non-finite value")
        floats.append(number)
    return tuple(floats)


def _l2_norm(values):
    """Return the Euclidean norm without overflowing a square.

    Each component is scaled by the largest magnitude seen so far, which
    is the same approach ``math.hypot`` uses for its arguments. A long
    vector stays in this loop so the scaling does not depend on unpacking.
    """
    scale = 0.0
    scaled_squares = 0.0
    for value in values:
        magnitude = math.fabs(value)
        if magnitude == 0.0:
            continue
        if not math.isfinite(magnitude):
            return magnitude
        if scale == 0.0:
            scale = magnitude
            scaled_squares = 1.0
            continue
        if magnitude > scale:
            ratio = scale / magnitude
            scaled_squares = scaled_squares * ratio * ratio + 1.0
            scale = magnitude
        else:
            ratio = magnitude / scale
            scaled_squares += ratio * ratio
    if scale == 0.0:
        return 0.0
    return scale * math.sqrt(scaled_squares)


def _normalize_vector(vector, dimension):
    """Return one L2-normalized tuple of Python floats.

    Documents and queries both use this function. The largest absolute
    component scales the vector before its norm is calculated.
    """
    floats = _float_vector(vector)
    if len(floats) != dimension:
        raise EmbeddingError(
            f"vector dimension {len(floats)} does not match "
            f"model dimension {dimension}"
        )
    scale = 0.0
    for value in floats:
        magnitude = math.fabs(value)
        if magnitude > scale:
            scale = magnitude
    if scale == 0.0:
        raise EmbeddingError("vector has zero magnitude")
    scaled = []
    for value in floats:
        component = value / scale
        if not math.isfinite(component):
            raise EmbeddingError("normalized vector contains a non-finite value")
        scaled.append(component)
    scaled_squares = 0.0
    for value in scaled:
        scaled_squares += value * value
    scaled_norm = math.sqrt(scaled_squares)
    if scaled_norm == 0.0 or not math.isfinite(scaled_norm):
        raise EmbeddingError("vector has zero magnitude")
    normalized = []
    for value in scaled:
        component = value / scaled_norm
        if not math.isfinite(component):
            raise EmbeddingError("normalized vector contains a non-finite value")
        normalized.append(component)
    unit_squares = 0.0
    for value in normalized:
        unit_squares += value * value
    unit_norm = math.sqrt(unit_squares)
    if not math.isfinite(unit_norm) or abs(unit_norm - 1.0) > _NORM_TOLERANCE:
        raise EmbeddingError("vector is not normalized")
    return tuple(normalized)


def _require_sha256(value):
    if type(value) is not str or len(value) != 64:
        raise EmbeddingError("text_sha256 must be a SHA-256 hex digest")
    if any(character not in "0123456789abcdef" for character in value):
        raise EmbeddingError("text_sha256 must be a SHA-256 hex digest")


def _require_unit(values):
    norm = _l2_norm(values)
    if norm == 0.0 or not math.isfinite(norm):
        raise EmbeddingError("vector has zero magnitude")
    if abs(norm - 1.0) > _NORM_TOLERANCE:
        raise EmbeddingError("vector is not normalized")


@dataclass(frozen=True)
class EmbeddingRecord:
    """One normalized vector for one retrieval document.

    ``text_sha256`` is the SHA-256 of the string that was embedded.
    ``vector`` is a unit-length tuple of finite Python floats.
    """

    document_id: str
    vector: tuple
    model_name: str
    dimension: int
    normalized: bool
    text_sha256: str

    def __post_init__(self):
        if type(self.document_id) is not str or self.document_id == "":
            raise TypeError("document_id must be a non-empty string")
        if type(self.model_name) is not str or self.model_name == "":
            raise TypeError("model_name must be a non-empty string")
        if type(self.dimension) is not int or self.dimension < 1:
            raise TypeError(
                "dimension must be an integer greater than or equal to 1"
            )
        if type(self.normalized) is not bool:
            raise TypeError("normalized must be a bool")
        if self.normalized is not True:
            raise EmbeddingError("vector must be normalized")
        _require_sha256(self.text_sha256)
        floats = _float_vector(self.vector)
        if len(floats) != self.dimension:
            raise EmbeddingError(
                f"vector dimension {len(floats)} does not match "
                f"model dimension {self.dimension}"
            )
        _require_unit(floats)
        object.__setattr__(self, "vector", floats)


class EmbeddingIndex:
    """Normalized vectors in encounter order, with id lookup.

    The input sequence is copied. ``by_id`` is a mapping proxy. A repeated
    document id raises ``EmbeddingError``. Every record uses this index's
    model name and dimension.
    """

    schema_version = 1
    __slots__ = ("model_name", "dimension", "records", "by_id", "_sealed")

    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError(f"cannot reassign {name}")
        object.__setattr__(self, name, value)

    def __init__(self, records, *, model_name, dimension):
        if type(model_name) is not str or model_name == "":
            raise TypeError("model_name must be a non-empty string")
        if type(dimension) is not int or dimension < 1:
            raise TypeError(
                "dimension must be an integer greater than or equal to 1"
            )
        items = _record_tuple(records)
        by_id = {}
        for record in items:
            if record.model_name != model_name:
                raise EmbeddingError(
                    f"record model_name does not match the index: {record.document_id}"
                )
            if record.dimension != dimension:
                raise EmbeddingError(
                    f"record dimension does not match the index: {record.document_id}"
                )
            if record.document_id in by_id:
                raise EmbeddingError(
                    f"duplicate document id: {record.document_id}"
                )
            by_id[record.document_id] = record
        self.model_name = model_name
        self.dimension = dimension
        self.records = items
        self.by_id = MappingProxyType(by_id)
        self._sealed = True

    def lookup_id(self, document_id):
        """Return the record for ``document_id``, or ``None``."""
        return self.by_id.get(document_id)

    def __eq__(self, other):
        if type(other) is not EmbeddingIndex:
            return NotImplemented
        return (
            self.model_name == other.model_name
            and self.dimension == other.dimension
            and self.records == other.records
        )

    __hash__ = None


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


def _require_batch_size(batch_size):
    if type(batch_size) is not int:
        raise TypeError("batch_size must be an integer")
    if batch_size < 1:
        raise EmbeddingError(
            "batch_size must be an integer greater than or equal to 1"
        )


def _documents(documents):
    if type(documents) is RetrievalIndex:
        return documents.documents
    if isinstance(documents, (str, bytes)) or isinstance(documents, Mapping):
        raise TypeError("documents must be a sequence of RetrievalDocument")
    try:
        items = tuple(documents)
    except TypeError:
        raise TypeError(
            "documents must be a sequence of RetrievalDocument"
        ) from None
    for item in items:
        if type(item) is not RetrievalDocument:
            raise TypeError("documents element must be a RetrievalDocument")
    return items


def _record_tuple(values):
    if isinstance(values, (str, bytes)) or isinstance(values, Mapping):
        raise TypeError("records must be a sequence of EmbeddingRecord")
    try:
        items = tuple(values)
    except TypeError:
        raise TypeError(
            "records must be a sequence of EmbeddingRecord"
        ) from None
    for item in items:
        if type(item) is not EmbeddingRecord:
            raise TypeError("records element must be an EmbeddingRecord")
    return items


def _model_vectors(model, texts):
    """Return one raw vector per text.

    Exceptions from ``model.embed`` propagate unchanged. A result that is
    not one vector per text raises ``EmbeddingError``.
    """
    raw = model.embed(texts)
    if isinstance(raw, (str, bytes)) or isinstance(raw, Mapping):
        raise EmbeddingError("embedding model returned the wrong number of vectors")
    try:
        vectors = tuple(raw)
    except TypeError:
        raise EmbeddingError(
            "embedding model returned the wrong number of vectors"
        ) from None
    if len(vectors) != len(texts):
        raise EmbeddingError(
            "embedding model returned the wrong number of vectors: "
            f"{len(vectors)} for {len(texts)} texts"
        )
    return vectors


def embed_documents(documents, *, model, batch_size=32):
    """Return one normalized vector per document, in encounter order.

    The embedded string is ``embedding_text(document)``. A chunk of 100
    lines is not guaranteed to fit in the model window. This function does
    not count tokens and does not split text. ``documents`` is not
    modified. The first failing batch raises, and no index is returned.
    """
    records = _documents(documents)
    _require_model(model)
    _require_batch_size(batch_size)
    seen = set()
    for document in records:
        if document.document_id in seen:
            raise EmbeddingError(f"duplicate document id: {document.document_id}")
        seen.add(document.document_id)
    if not records:
        return EmbeddingIndex(
            (),
            model_name=model.model_name,
            dimension=model.dimension,
        )
    produced = []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        texts = tuple(embedding_text(document) for document in batch)
        vectors = _model_vectors(model, texts)
        for document, text, vector in zip(batch, texts, vectors, strict=True):
            produced.append(EmbeddingRecord(
                document_id=document.document_id,
                vector=_normalize_vector(vector, model.dimension),
                model_name=model.model_name,
                dimension=model.dimension,
                normalized=True,
                text_sha256=chunk_source_sha256(text),
            ))
    return EmbeddingIndex(
        tuple(produced),
        model_name=model.model_name,
        dimension=model.dimension,
    )


def embed_query(text, *, model):
    """Return one normalized vector for a query string.

    The string is embedded as supplied, with no query prefix. The model
    object, ``embed`` path, dimension, and normalization match
    ``embed_documents``.
    """
    if type(text) is not str:
        raise TypeError("text must be a string")
    if text == "":
        raise EmbeddingError("query text must be a non-empty string")
    _require_model(model)
    vectors = _model_vectors(model, (text,))
    return _normalize_vector(vectors[0], model.dimension)


def validate_embedding_index(documents, embeddings):
    """Return deterministic messages for one embedding index.

    ``()`` means each record copies the document at the same position,
    ``text_sha256`` matches ``embedding_text``, and every vector is a
    finite unit vector of the index dimension. The arguments are only
    read. The model is not called. Wrong argument types raise
    ``TypeError``. Every other problem is a message.
    """
    records = _documents(documents)
    if type(embeddings) is not EmbeddingIndex:
        raise TypeError("embeddings must be an EmbeddingIndex")
    messages = []
    embedded = embeddings.records
    if len(embedded) != len(records):
        messages.append(
            "embeddings: record count "
            f"{len(embedded)} does not match document count {len(records)}"
        )
    for index, (document, record) in enumerate(zip(records, embedded)):
        if record.document_id != document.document_id:
            messages.append(
                f"embeddings: record at position {index} has document_id "
                f"{record.document_id}; expected {document.document_id}"
            )
            continue
        _append_field_messages(messages, document, record, embeddings)
    known_ids = {document.document_id for document in records}
    for record in embedded:
        if record.document_id not in known_ids:
            messages.append(
                f"embeddings: record {record.document_id} has no document"
            )
    for document in records:
        if embeddings.lookup_id(document.document_id) is None:
            messages.append(
                "embeddings: by_id["
                f"{document.document_id}] does not match encounter order"
            )
    return tuple(messages)


def _append_field_messages(messages, document, record, embeddings):
    expected_hash = chunk_source_sha256(embedding_text(document))
    if record.text_sha256 != expected_hash:
        messages.append(
            f"{document.document_id}: text_sha256 is {record.text_sha256!r}; "
            f"expected {expected_hash!r}"
        )
    if record.model_name != embeddings.model_name:
        messages.append(
            f"{document.document_id}: model_name is {record.model_name!r}; "
            f"expected {embeddings.model_name!r}"
        )
    if record.dimension != embeddings.dimension:
        messages.append(
            f"{document.document_id}: dimension is {record.dimension!r}; "
            f"expected {embeddings.dimension!r}"
        )
    if record.normalized is not True:
        messages.append(
            f"{document.document_id}: normalized is {record.normalized!r}; "
            "expected True"
        )
    if len(record.vector) != embeddings.dimension:
        messages.append(
            f"{document.document_id}: vector dimension is {len(record.vector)}; "
            f"expected {embeddings.dimension}"
        )
        return
    if any(not math.isfinite(component) for component in record.vector):
        messages.append(
            f"{document.document_id}: vector contains a non-finite value"
        )
        return
    norm = _l2_norm(record.vector)
    if norm == 0.0 or not math.isfinite(norm):
        messages.append(f"{document.document_id}: vector has zero magnitude")
        return
    if abs(norm - 1.0) > _NORM_TOLERANCE:
        messages.append(f"{document.document_id}: vector is not normalized")


class LocalEmbeddingModel:
    """The pinned local ONNX model.

    ``embedder`` injects a fake for tests. Omitting it imports FastEmbed
    and loads ``MODEL_NAME`` with the CPU execution provider. That load
    can download the ONNX artifact. The package pin does not select a
    specific artifact revision.

    ``embed`` returns one finite float vector per text and does not
    normalize. ``embed_documents`` and ``embed_query`` normalize.
    """

    def __init__(self, *, embedder=None, cache_dir=None):
        if cache_dir is not None and (type(cache_dir) is not str or cache_dir == ""):
            raise TypeError("cache_dir must be a non-empty string")
        if embedder is None:
            from fastembed import TextEmbedding
            if cache_dir is None:
                cache_dir = str(_DEFAULT_CACHE_DIR)
            embedder = TextEmbedding(
                MODEL_NAME,
                cache_dir=cache_dir,
                providers=["CPUExecutionProvider"],
            )
        self._embedder = embedder
        self.model_name = MODEL_NAME
        self.dimension = DIMENSION

    def close(self):
        """Release the owned embedder.

        A second call does nothing. ``embed`` after ``close`` raises
        ``EmbeddingError`` and does not construct another model.
        """
        self._embedder = None

    def embed(self, texts):
        """Return one finite float vector per text, in input order."""
        if self._embedder is None:
            raise EmbeddingError("embedding model is closed")
        if isinstance(texts, (str, bytes)) or isinstance(texts, Mapping):
            raise TypeError("texts must be a sequence of strings")
        try:
            rows = tuple(texts)
        except TypeError:
            raise TypeError("texts must be a sequence of strings") from None
        for text in rows:
            if type(text) is not str:
                raise TypeError("texts element must be a string")
        raw = self._embedder.embed(list(rows))
        if isinstance(raw, (str, bytes)) or isinstance(raw, Mapping):
            raise EmbeddingError(
                "embedding model returned the wrong number of vectors"
            )
        try:
            embedded = tuple(raw)
        except TypeError:
            raise EmbeddingError(
                "embedding model returned the wrong number of vectors"
            ) from None
        if len(embedded) != len(rows):
            raise EmbeddingError(
                "embedding model returned the wrong number of vectors: "
                f"{len(embedded)} for {len(rows)} texts"
            )
        return tuple(_float_vector(row) for row in embedded)
