"""Retrieval documents projected from chunk records.

One ``RetrievalDocument`` is one ``Chunk``. ``document_id`` is the chunk
id. ``source_text`` is copied unchanged. Graph links are the node ids and
parent chunk id already stored on the chunk. This module does not embed
text and does not read a repository graph.

Identity fields are checked with ``make_chunk_id``. A malformed identity
raises ``ChunkValidationError`` from that function, the same failure a
``Chunk`` raises. A document or index that breaks the retrieval contract
raises ``RetrievalValidationError``.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from chunks import Chunk, ChunkIndex, chunk_source_sha256, make_chunk_id


class RetrievalValidationError(ValueError):
    """A retrieval document or index violates its contract."""


def make_document_id(chunk_id):
    """Return the document id for one chunk id.

    The document id is the chunk id. The same chunk id always produces
    the same document id.
    """
    if type(chunk_id) is not str:
        raise TypeError("chunk_id must be a string")
    return chunk_id


def embedding_text(document):
    """Return the deterministic embedding input for one document.

    One header line is followed by ``source_text`` unchanged. A qualname
    is added to the header when the document has one.
    """
    if type(document) is not RetrievalDocument:
        raise TypeError("document must be a RetrievalDocument")
    header = (
        f"{document.chunk_type} {document.file_path}:"
        f"{document.start_line}-{document.end_line}"
    )
    if document.qualname is not None:
        header = f"{header} {document.qualname}"
    return f"{header}\n{document.source_text}"


@dataclass(frozen=True)
class RetrievalDocument:
    """One chunk prepared as a retrieval document.

    ``source_text`` is stored unchanged. ``source_sha256`` must be the
    SHA-256 hex digest of that exact UTF-8 text. ``document_id`` is
    ``chunk_id``, and ``chunk_id`` is the chunk identity rendered by
    ``make_chunk_id``. The line span counts ``source_text`` split on
    ``\\n``, without translating newlines.
    """

    document_id: str
    chunk_id: str
    chunk_type: str
    file_path: str
    source_text: str
    source_sha256: str
    start_line: int
    end_line: int
    ordinal: int
    file_node_id: str | None = None
    symbol_node_id: str | None = None
    parent_chunk_id: str | None = None
    name: str | None = None
    qualname: str | None = None
    module: str | None = None
    package: str | None = None

    def __post_init__(self):
        expected_id = make_chunk_id(
            self.chunk_type,
            self.file_path,
            self.start_line,
            self.end_line,
            self.ordinal,
        )
        if self.file_node_id is not None:
            if type(self.file_node_id) is not str or self.file_node_id == "":
                raise RetrievalValidationError(
                    "file_node_id must be a non-empty string"
                )
        if type(self.source_text) is not str:
            raise TypeError("source_text must be a string")
        if type(self.source_sha256) is not str:
            raise TypeError("source_sha256 must be a string")
        if self.source_sha256 != chunk_source_sha256(self.source_text):
            raise RetrievalValidationError(
                "source_sha256 does not match source_text"
            )
        for field_name in (
            "symbol_node_id",
            "parent_chunk_id",
            "name",
            "qualname",
            "module",
            "package",
        ):
            value = getattr(self, field_name)
            if value is not None and type(value) is not str:
                raise TypeError(f"{field_name} must be a string or None")
        if type(self.chunk_id) is not str:
            raise TypeError("chunk_id must be a string")
        if self.chunk_id != expected_id:
            raise RetrievalValidationError(
                "chunk_id does not match the identity fields"
            )
        if type(self.document_id) is not str:
            raise TypeError("document_id must be a string")
        if self.document_id != make_document_id(self.chunk_id):
            raise RetrievalValidationError(
                "document_id does not match chunk_id"
            )
        line_count = self.end_line - self.start_line + 1
        if len(self.source_text.split("\n")) != line_count:
            raise RetrievalValidationError(
                "source_text line count does not match start_line and end_line"
            )


_UNVISITED = 0
_VISITING = 1
_COMPLETED = 2


class RetrievalIndex:
    """Documents in encounter order, with file, id, and symbol lookups.

    The input sequence is copied. ``by_id``, ``by_file``, and ``by_symbol``
    are mapping proxies. A repeated document id raises
    ``RetrievalValidationError``. A parent id must name a document in this
    index, and parent links must not form a cycle. Documents whose
    ``symbol_node_id`` is ``None`` are omitted from ``by_symbol``.
    """

    schema_version = 1
    __slots__ = ("documents", "by_id", "by_file", "by_symbol", "_sealed")

    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError(f"cannot reassign {name}")
        object.__setattr__(self, name, value)

    def __init__(self, documents):
        records = _document_tuple(documents)
        by_id = {}
        by_file = {}
        by_symbol = {}
        for document in records:
            if document.document_id in by_id:
                raise RetrievalValidationError(
                    f"duplicate document id: {document.document_id}"
                )
            by_id[document.document_id] = document
            by_file.setdefault(document.file_path, []).append(document)
            if document.symbol_node_id is not None:
                by_symbol.setdefault(document.symbol_node_id, []).append(document)
        for document in records:
            parent = document.parent_chunk_id
            if parent is not None and parent not in by_id:
                raise RetrievalValidationError(
                    f"parent chunk id is not in the index: {parent}"
                )
            if parent == document.document_id:
                raise RetrievalValidationError("document cannot be its own parent")
        _reject_parent_cycles(by_id)
        self.documents = records
        self.by_id = MappingProxyType(by_id)
        self.by_file = MappingProxyType({
            file_path: tuple(group) for file_path, group in by_file.items()
        })
        self.by_symbol = MappingProxyType({
            symbol_node_id: tuple(group)
            for symbol_node_id, group in by_symbol.items()
        })
        self._sealed = True

    def lookup_id(self, document_id):
        """Return the document for ``document_id``, or ``None``."""
        return self.by_id.get(document_id)

    def lookup_file(self, file_path):
        """Return documents in ``file_path``, in encounter order.

        An unknown path returns ``()``.
        """
        return self.by_file.get(file_path, ())

    def lookup_symbol(self, symbol_node_id):
        """Return documents for ``symbol_node_id``, in encounter order.

        An unknown id returns ``()``. Documents with no symbol id are
        omitted, so ``None`` returns ``()``.
        """
        return self.by_symbol.get(symbol_node_id, ())

    def __eq__(self, other):
        if type(other) is not RetrievalIndex:
            return NotImplemented
        return self.documents == other.documents

    __hash__ = None


def document_from_chunk(chunk):
    """Return the retrieval document for one chunk.

    The chunk is not modified. ``document_id`` is ``chunk.chunk_id``.
    """
    if type(chunk) is not Chunk:
        raise TypeError("chunk must be a Chunk")
    return RetrievalDocument(
        document_id=make_document_id(chunk.chunk_id),
        chunk_id=chunk.chunk_id,
        chunk_type=chunk.chunk_type,
        file_path=chunk.file_path,
        source_text=chunk.source_text,
        source_sha256=chunk.source_sha256,
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        ordinal=chunk.ordinal,
        file_node_id=chunk.file_node_id,
        symbol_node_id=chunk.symbol_node_id,
        parent_chunk_id=chunk.parent_chunk_id,
        name=chunk.name,
        qualname=chunk.qualname,
        module=chunk.module,
        package=chunk.package,
    )


def build_retrieval_index(chunk_index):
    """Return one document per chunk, in encounter order.

    ``chunk_index`` is not modified. The first chunk that cannot become a
    document raises, and no index is returned.
    """
    if type(chunk_index) is not ChunkIndex:
        raise TypeError("chunk_index must be a ChunkIndex")
    documents = []
    for chunk in chunk_index.chunks:
        documents.append(document_from_chunk(chunk))
    return RetrievalIndex(tuple(documents))


def validate_retrieval_index(chunk_index, retrieval_index):
    """Return deterministic messages for one retrieval index.

    ``()`` means every document copies the chunk at the same position and
    the file and symbol lookups follow encounter order. The arguments are
    only read. Wrong argument types raise ``TypeError``. Every other
    problem is a message.
    """
    if type(chunk_index) is not ChunkIndex:
        raise TypeError("chunk_index must be a ChunkIndex")
    if type(retrieval_index) is not RetrievalIndex:
        raise TypeError("retrieval_index must be a RetrievalIndex")
    messages = []
    chunks = chunk_index.chunks
    documents = retrieval_index.documents
    if len(documents) != len(chunks):
        messages.append(
            "retrieval: document count "
            f"{len(documents)} does not match chunk count {len(chunks)}"
        )
    for index, (chunk, document) in enumerate(zip(chunks, documents)):
        if document.chunk_id != chunk.chunk_id:
            messages.append(
                f"retrieval: document at position {index} has chunk_id "
                f"{document.chunk_id}; expected {chunk.chunk_id}"
            )
            continue
        _append_field_messages(messages, chunk, document)
    known_ids = {chunk.chunk_id for chunk in chunks}
    for document in documents:
        if document.chunk_id not in known_ids:
            messages.append(
                f"retrieval: document {document.document_id} has no chunk"
            )
    _append_file_messages(messages, chunk_index, retrieval_index)
    _append_symbol_messages(messages, chunk_index, retrieval_index)
    return tuple(messages)


_COPIED_FIELDS = (
    "document_id",
    "chunk_id",
    "chunk_type",
    "file_path",
    "source_text",
    "source_sha256",
    "start_line",
    "end_line",
    "ordinal",
    "file_node_id",
    "symbol_node_id",
    "parent_chunk_id",
    "name",
    "qualname",
    "module",
    "package",
)


def _expected_value(chunk, field_name):
    if field_name == "document_id" or field_name == "chunk_id":
        return chunk.chunk_id
    return getattr(chunk, field_name)


def _append_field_messages(messages, chunk, document):
    for field_name in _COPIED_FIELDS:
        found = getattr(document, field_name)
        expected = _expected_value(chunk, field_name)
        if found != expected:
            messages.append(
                f"{chunk.chunk_id}: {field_name} is {found!r}; "
                f"expected {expected!r}"
            )


def _append_file_messages(messages, chunk_index, retrieval_index):
    seen = set()
    for chunk in chunk_index.chunks:
        file_path = chunk.file_path
        if file_path in seen:
            continue
        seen.add(file_path)
        expected = tuple(
            item.chunk_id for item in chunk_index.lookup_file(file_path)
        )
        actual = tuple(
            item.chunk_id for item in retrieval_index.lookup_file(file_path)
        )
        if actual != expected:
            messages.append(
                f"retrieval: by_file[{file_path}] does not match encounter order"
            )
    for file_path in retrieval_index.by_file:
        if file_path in seen:
            continue
        messages.append(
            f"retrieval: by_file[{file_path}] does not match encounter order"
        )


def _append_symbol_messages(messages, chunk_index, retrieval_index):
    seen = set()
    for chunk in chunk_index.chunks:
        symbol_node_id = chunk.symbol_node_id
        if symbol_node_id is None or symbol_node_id in seen:
            continue
        seen.add(symbol_node_id)
        expected = tuple(
            item.chunk_id
            for item in chunk_index.chunks
            if item.symbol_node_id == symbol_node_id
        )
        actual = tuple(
            item.chunk_id
            for item in retrieval_index.lookup_symbol(symbol_node_id)
        )
        if actual != expected:
            messages.append(
                "retrieval: by_symbol["
                f"{symbol_node_id}] does not match encounter order"
            )
    for symbol_node_id in retrieval_index.by_symbol:
        if symbol_node_id in seen:
            continue
        messages.append(
            "retrieval: by_symbol["
            f"{symbol_node_id}] does not match encounter order"
        )


def _document_tuple(values):
    if isinstance(values, (str, bytes)) or isinstance(values, Mapping):
        raise TypeError("documents must be a sequence of RetrievalDocument")
    try:
        items = tuple(values)
    except TypeError:
        raise TypeError(
            "documents must be a sequence of RetrievalDocument"
        ) from None
    for item in items:
        if type(item) is not RetrievalDocument:
            raise TypeError("documents element must be a RetrievalDocument")
    return items


def _reject_parent_cycles(by_id):
    """Reject parent cycles with one visit per document.

    A document is unvisited, visiting, or completed. Following a parent
    into a visiting document is a cycle. The reported id is the first
    document, in encounter order, whose parent chain reaches that cycle.
    """
    state = dict.fromkeys(by_id, _UNVISITED)
    for start_id in by_id:
        if state[start_id] != _UNVISITED:
            continue
        trail = []
        current_id = start_id
        while state[current_id] == _UNVISITED:
            state[current_id] = _VISITING
            trail.append(current_id)
            parent_id = by_id[current_id].parent_chunk_id
            if parent_id is None or state[parent_id] == _COMPLETED:
                break
            if state[parent_id] == _VISITING:
                raise RetrievalValidationError(
                    f"parent cycle includes document id: {start_id}"
                )
            current_id = parent_id
        for document_id in trail:
            state[document_id] = _COMPLETED
