"""Retrieval documents projected from chunks."""
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chunk_pipeline import build_chunk_report
from chunks import Chunk, ChunkIndex, chunk_source_sha256, make_chunk_id
from Codepilot import (
    build_repository_graph,
    build_symbol_index,
    inspect_repository,
)
from retrieval import (
    RetrievalDocument,
    RetrievalIndex,
    RetrievalValidationError,
    build_retrieval_index,
    document_from_chunk,
    embedding_text,
    make_document_id,
    validate_retrieval_index,
)


def _fields(**overrides):
    source_text = overrides.get("source_text", "return 1")
    fields = {
        "chunk_type": "function",
        "file_path": "pkg/a.py",
        "source_text": source_text,
        "start_line": 1,
        "end_line": len(source_text.split("\n")),
        "ordinal": 0,
        "file_node_id": "file:pkg/a.py",
    }
    fields.update(overrides)
    if "source_sha256" not in fields:
        fields["source_sha256"] = chunk_source_sha256(fields["source_text"])
    if "chunk_id" not in fields:
        fields["chunk_id"] = make_chunk_id(
            fields["chunk_type"],
            fields["file_path"],
            fields["start_line"],
            fields["end_line"],
            fields["ordinal"],
        )
    if "document_id" not in fields:
        fields["document_id"] = make_document_id(fields["chunk_id"])
    return fields


def _chunk(**overrides):
    fields = _fields(**overrides)
    fields.pop("document_id")
    fields.pop("chunk_id")
    return Chunk(**fields)


def _document(**overrides):
    return RetrievalDocument(**_fields(**overrides))


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_equal_chunks_produce_equal_documents_with_the_chunk_id():
    first = _chunk(name="value", qualname="pkg.value", module="pkg.a", package="pkg")
    second = _chunk(name="value", qualname="pkg.value", module="pkg.a", package="pkg")
    first_document = document_from_chunk(first)
    second_document = document_from_chunk(second)
    assert first_document == second_document
    assert first_document.document_id == first.chunk_id
    assert first_document.chunk_id == first.chunk_id
    assert make_document_id(first.chunk_id) == first.chunk_id
    assert make_document_id(first.chunk_id) == make_document_id(first.chunk_id)
    with pytest.raises(FrozenInstanceError):
        first_document.source_text = "changed"


def test_source_text_is_exact_and_digest_must_match():
    text = "def value():\r\n    return 1"
    chunk = _chunk(source_text=text, start_line=1, end_line=2)
    document = document_from_chunk(chunk)
    assert document.source_text == text
    assert "\r\n" in document.source_text
    assert document.source_sha256 == chunk_source_sha256(text)
    with pytest.raises(
        RetrievalValidationError,
        match="source_sha256 does not match source_text",
    ):
        _document(source_sha256="0" * 64)
    with pytest.raises(
        RetrievalValidationError,
        match="source_text line count does not match start_line and end_line",
    ):
        _document(source_text="return 1\nreturn 2", end_line=1)
    with pytest.raises(
        RetrievalValidationError,
        match="file_node_id must be a non-empty string",
    ):
        _document(file_node_id="")


def test_symbol_chunks_stay_separate_documents():
    symbol = "function:pkg/a.py:value:1:2"
    first = _chunk(
        source_text="return 1",
        ordinal=0,
        symbol_node_id=symbol,
        name="value",
        qualname="value",
    )
    second = _chunk(
        source_text="return 2",
        start_line=2,
        end_line=2,
        ordinal=1,
        symbol_node_id=symbol,
        name="value",
        qualname="value",
    )
    supplied = [document_from_chunk(first), document_from_chunk(second)]
    index = RetrievalIndex(supplied)
    supplied.append(document_from_chunk(_chunk(file_path="pkg/b.py", file_node_id="file:pkg/b.py")))
    assert index.documents == (supplied[0], supplied[1])
    assert index.documents[0].document_id != index.documents[1].document_id
    assert index.lookup_symbol(symbol) == index.documents
    assert index.lookup_file("pkg/a.py") == index.documents
    assert type(index.by_file["pkg/a.py"]) is tuple
    assert type(index.by_symbol[symbol]) is tuple
    assert isinstance(index.by_id, MappingProxyType)
    assert index.schema_version == 1
    with pytest.raises(AttributeError):
        index.documents = ()
        
        
def test_retrieval_index_is_unhashable():
    index = RetrievalIndex(())

    with pytest.raises(TypeError):
        hash(index)


def test_file_region_is_absent_from_by_symbol():
    region = _document(chunk_type="file_region", source_text="import pkg")
    function = _document(
        source_text="return 1",
        start_line=2,
        end_line=2,
        ordinal=1,
        symbol_node_id="function:pkg/a.py:value:2:2",
        name="value",
        qualname="value",
    )
    index = RetrievalIndex((region, function))
    assert index.lookup_file("pkg/a.py") == (region, function)
    assert index.lookup_symbol(function.symbol_node_id) == (function,)
    assert index.lookup_symbol(None) == ()
    assert region.symbol_node_id is None
    for group in index.by_symbol.values():
        assert region not in group


def test_class_body_parent_resolves_to_the_class_document():
    symbol = "class:pkg/a.py:Box:1:2"
    klass = _chunk(
        chunk_type="class",
        source_text="class Box:",
        name="Box",
        qualname="Box",
        symbol_node_id=symbol,
    )
    body = _chunk(
        chunk_type="class_body",
        source_text="    pass",
        start_line=2,
        end_line=2,
        ordinal=1,
        name="Box",
        qualname="Box",
        symbol_node_id=symbol,
        parent_chunk_id=klass.chunk_id,
    )
    index = build_retrieval_index(ChunkIndex((klass, body)))
    class_document, body_document = index.documents
    assert class_document.document_id != body_document.document_id
    assert class_document.symbol_node_id == body_document.symbol_node_id == symbol
    assert index.lookup_symbol(symbol) == (class_document, body_document)
    assert body_document.parent_chunk_id == klass.chunk_id
    assert index.lookup_id(body_document.parent_chunk_id) is class_document


def test_embedding_text_keeps_the_header_and_the_exact_source():
    named = _document(qualname="pkg.value", name="value")
    header = (
        f"{named.chunk_type} {named.file_path}:"
        f"{named.start_line}-{named.end_line} {named.qualname}"
    )
    assert embedding_text(named) == f"{header}\n{named.source_text}"
    assert named.source_text == "return 1"
    plain = _document(source_text="return 1\r\nreturn 2")
    plain_header = (
        f"{plain.chunk_type} {plain.file_path}:{plain.start_line}-{plain.end_line}"
    )
    assert embedding_text(plain) == f"{plain_header}\n{plain.source_text}"
    assert plain.source_text == "return 1\r\nreturn 2"


def test_module_and_package_are_copied_as_stored():
    copied = document_from_chunk(_chunk(module="pkg.a", package="pkg"))
    bare = document_from_chunk(_chunk())
    assert copied.module == "pkg.a"
    assert copied.package == "pkg"
    assert bare.module is None
    assert bare.package is None


def test_build_retrieval_index_preserves_the_chunk_index():
    first = _chunk(source_text="return 1", qualname="value", name="value")
    second = _chunk(
        source_text="return 2",
        start_line=2,
        end_line=2,
        ordinal=1,
        qualname="other",
        name="other",
    )
    index = ChunkIndex((first, second))
    records = index.chunks
    retrieval = build_retrieval_index(index)
    assert index.chunks is records
    assert records[0].source_text == "return 1"
    assert [document.source_text for document in retrieval.documents] == [
        "return 1",
        "return 2",
    ]
    assert [document.document_id for document in retrieval.documents] == [
        first.chunk_id,
        second.chunk_id,
    ]
    assert validate_retrieval_index(index, retrieval) == ()
    assert build_retrieval_index(index) == retrieval


def test_index_rejects_duplicate_ids_dangling_parents_and_cycles():
    document = _document()
    with pytest.raises(RetrievalValidationError) as duplicate:
        RetrievalIndex((document, document))
    assert str(duplicate.value) == f"duplicate document id: {document.document_id}"

    dangling = _document(parent_chunk_id="chunk:function:pkg/a.py:9:9:0")
    with pytest.raises(RetrievalValidationError) as missing:
        RetrievalIndex((dangling,))
    assert str(missing.value) == (
        "parent chunk id is not in the index: chunk:function:pkg/a.py:9:9:0"
    )

    ident = make_chunk_id("function", "pkg/a.py", 1, 1, 0)
    with pytest.raises(RetrievalValidationError) as itself:
        RetrievalIndex((_document(parent_chunk_id=ident),))
    assert str(itself.value) == "document cannot be its own parent"

    first_id = make_chunk_id("function", "pkg/a.py", 1, 1, 0)
    second_id = make_chunk_id("function", "pkg/a.py", 2, 2, 1)
    first = _document(parent_chunk_id=second_id)
    second = _document(
        source_text="return 2",
        start_line=2,
        end_line=2,
        ordinal=1,
        parent_chunk_id=first_id,
    )
    with pytest.raises(RetrievalValidationError) as cycle:
        RetrievalIndex((first, second))
    assert str(cycle.value) == f"parent cycle includes document id: {first_id}"


def test_validate_retrieval_index_reports_stable_messages():
    symbol = "function:pkg/a.py:value:1:2"
    first = _chunk(
        source_text="return 1",
        symbol_node_id=symbol,
        name="value",
        qualname="value",
    )
    second = _chunk(
        source_text="return 2",
        start_line=2,
        end_line=2,
        ordinal=1,
        symbol_node_id=symbol,
        name="value",
        qualname="value",
    )
    chunks = ChunkIndex((first, second))
    dropped = RetrievalIndex((document_from_chunk(first),))
    assert validate_retrieval_index(chunks, dropped) == (
        "retrieval: document count 1 does not match chunk count 2",
        "retrieval: by_file[pkg/a.py] does not match encounter order",
        f"retrieval: by_symbol[{symbol}] does not match encounter order",
    )

    changed = "return 9"
    replaced = RetrievalIndex((
        RetrievalDocument(
            document_id=first.chunk_id,
            chunk_id=first.chunk_id,
            chunk_type=first.chunk_type,
            file_path=first.file_path,
            source_text=changed,
            source_sha256=chunk_source_sha256(changed),
            start_line=first.start_line,
            end_line=first.end_line,
            ordinal=first.ordinal,
            file_node_id=first.file_node_id,
            symbol_node_id=first.symbol_node_id,
            name=first.name,
            qualname=first.qualname,
        ),
    ))
    assert validate_retrieval_index(ChunkIndex((first,)), replaced) == (
        f"{first.chunk_id}: source_text is {changed!r}; expected {first.source_text!r}",
        f"{first.chunk_id}: source_sha256 is {replaced.documents[0].source_sha256!r}; "
        f"expected {first.source_sha256!r}",
    )

    foreign = document_from_chunk(
        _chunk(file_path="pkg/b.py", file_node_id="file:pkg/b.py", source_text="return 8")
    )
    assert validate_retrieval_index(ChunkIndex((first,)), RetrievalIndex((foreign,))) == (
        "retrieval: document at position 0 has chunk_id "
        f"{foreign.chunk_id}; expected {first.chunk_id}",
        f"retrieval: document {foreign.document_id} has no chunk",
        "retrieval: by_file[pkg/a.py] does not match encounter order",
        "retrieval: by_file[pkg/b.py] does not match encounter order",
        f"retrieval: by_symbol[{symbol}] does not match encounter order",
    )


def test_wrong_argument_types_raise_type_error():
    with pytest.raises(TypeError, match="chunk must be a Chunk"):
        document_from_chunk(object())
    with pytest.raises(TypeError, match="chunk_index must be a ChunkIndex"):
        build_retrieval_index(())
    with pytest.raises(TypeError, match="chunk_index must be a ChunkIndex"):
        validate_retrieval_index(None, RetrievalIndex(()))
    with pytest.raises(TypeError, match="retrieval_index must be a RetrievalIndex"):
        validate_retrieval_index(ChunkIndex(()), None)
    with pytest.raises(TypeError, match="documents must be a sequence of RetrievalDocument"):
        RetrievalIndex("nope")
    with pytest.raises(TypeError, match="documents element must be a RetrievalDocument"):
        RetrievalIndex((object(),))
    with pytest.raises(TypeError, match="document must be a RetrievalDocument"):
        embedding_text(object())
    with pytest.raises(TypeError, match="chunk_id must be a string"):
        make_document_id(None)
    fields = _fields()
    fields["source_text"] = b"return 1"
    with pytest.raises(TypeError, match="source_text must be a string"):
        RetrievalDocument(**fields)
    with pytest.raises(TypeError, match="symbol_node_id must be a string or None"):
        _document(symbol_node_id=2)


def test_repository_documents_preserve_source_and_graph_ids(tmp_path):
    _write(
        tmp_path,
        "sample.py",
        "class Box:\n    def method(self):\n        return 1\n\ndef value():\n    return 2\n",
    )
    report = inspect_repository(str(tmp_path), retain_source=True)
    symbols = build_symbol_index(report.results)
    graph = build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )
    built = build_chunk_report(report)
    retrieval = build_retrieval_index(built.index)
    assert validate_retrieval_index(built.index, retrieval) == ()
    assert len(retrieval.documents) == len(built.index.chunks)
    for chunk, document in zip(built.index.chunks, retrieval.documents):
        assert document.source_text == chunk.source_text
        assert document.document_id == chunk.chunk_id
        assert document.file_node_id == chunk.file_node_id
        assert document.symbol_node_id == chunk.symbol_node_id
        assert document.parent_chunk_id == chunk.parent_chunk_id
        assert graph.get_node(document.file_node_id).node_type == "file"
        if document.symbol_node_id is None:
            for group in retrieval.by_symbol.values():
                assert document not in group
        else:
            assert graph.get_node(document.symbol_node_id) is not None
    kinds = {document.chunk_type for document in retrieval.documents}
    assert {"class", "method", "function"} <= kinds
    method = next(document for document in retrieval.documents if document.chunk_type == "method")
    klass = next(document for document in retrieval.documents if document.chunk_type == "class")
    function = next(
        document for document in retrieval.documents if document.chunk_type == "function"
    )
    assert method.parent_chunk_id == klass.document_id
    assert retrieval.lookup_id(method.parent_chunk_id) is klass
    assert function.symbol_node_id != method.symbol_node_id
