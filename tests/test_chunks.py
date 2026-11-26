"""Chunk records, indexes, and build reports."""
import sys
from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chunks import (
    Chunk,
    ChunkBuildFailure,
    ChunkBuildReport,
    ChunkIndex,
    ChunkValidationError,
    chunk_source_sha256,
    make_chunk_id,
)


def _digest(text):
    return chunk_source_sha256(text)


def _chunk(text="return 1", **overrides):
    fields = {
        "chunk_type": "definition",
        "file_path": "pkg/a.py",
        "file_node_id": "file:pkg/a.py",
        "source_text": text,
        "source_sha256": _digest(text),
        "start_line": 1,
        "end_line": 1,
        "ordinal": 0,
    }
    fields.update(overrides)
    if "source_text" in overrides and "source_sha256" not in overrides:
        fields["source_sha256"] = _digest(overrides["source_text"])
    return Chunk(**fields)


def test_chunk_is_frozen_and_id_is_deterministic():
    first = _chunk(name="value", qualname="pkg.value", module="pkg.a", package="pkg")
    second = _chunk(name="value", qualname="pkg.value", module="pkg.a", package="pkg")
    assert first == second
    assert first.chunk_id == second.chunk_id
    assert first.chunk_id == make_chunk_id("definition", "pkg/a.py", 1, 1, 0)
    assert first.source_text == "return 1"
    with pytest.raises(FrozenInstanceError):
        first.ordinal = 1
    with pytest.raises(FrozenInstanceError):
        first.source_text = "changed"


def test_source_text_is_not_normalized_and_digest_must_match():
    text = "def value():\r\n    return 1\r\n"
    chunk = _chunk(source_text=text)
    assert chunk.source_text == text
    assert "\r\n" in chunk.source_text
    assert chunk.source_sha256 == _digest(text)
    with pytest.raises(ChunkValidationError, match="source_sha256"):
        _chunk(source_sha256="0" * 64)


def test_invalid_line_ranges_and_identity_fields_are_rejected():
    with pytest.raises(ChunkValidationError, match="start_line"):
        _chunk(start_line=0)
    with pytest.raises(ChunkValidationError, match="end_line"):
        _chunk(start_line=3, end_line=2)
    with pytest.raises(ChunkValidationError, match="start_line"):
        _chunk(start_line=True)
    with pytest.raises(ChunkValidationError, match="ordinal"):
        _chunk(ordinal=-1)
    with pytest.raises(ChunkValidationError, match="file_path"):
        _chunk(file_path="/pkg/a.py")
    with pytest.raises(ChunkValidationError, match="file_path"):
        _chunk(file_path="pkg\\a.py")
    with pytest.raises(ChunkValidationError, match="chunk_type"):
        _chunk(chunk_type="kind:part")
    with pytest.raises(TypeError, match="name"):
        _chunk(name=1)
    with pytest.raises(TypeError, match="symbol_node_id"):
        _chunk(symbol_node_id=2)
    with pytest.raises(TypeError, match="source_text"):
        Chunk(
            chunk_type="definition",
            file_path="a.py",
            file_node_id="file:a.py",
            source_text=b"return 1",
            source_sha256=_digest("return 1"),
            start_line=1,
            end_line=1,
            ordinal=0,
        )


def test_optional_metadata_is_stored_when_valid():
    chunk = _chunk(
        symbol_node_id="function:pkg/a.py:value:1:1",
        parent_chunk_id="chunk:definition:pkg/a.py:1:4:0",
        name="value",
        qualname="pkg.value",
        module="pkg.a",
        package="pkg",
    )
    assert chunk.symbol_node_id == "function:pkg/a.py:value:1:1"
    assert chunk.module == "pkg.a"
    assert chunk.package == "pkg"
    assert chunk.parent_chunk_id == "chunk:definition:pkg/a.py:1:4:0"
    bare = _chunk()
    assert bare.symbol_node_id is None
    assert bare.parent_chunk_id is None
    assert bare.name is None
    assert bare.qualname is None
    assert bare.module is None
    assert bare.package is None


def test_repeated_identity_inputs_keep_the_same_id():
    arguments = ("gap", "pkg/a.py", 2, 4, 1)
    assert make_chunk_id(*arguments) == make_chunk_id(*arguments)
    scrambled = {
        "ordinal": 1,
        "end_line": 4,
        "start_line": 2,
        "file_path": "pkg/a.py",
        "chunk_type": "gap",
    }
    assert make_chunk_id(
        scrambled["chunk_type"],
        scrambled["file_path"],
        scrambled["start_line"],
        scrambled["end_line"],
        scrambled["ordinal"],
    ) == "chunk:gap:pkg/a.py:2:4:1"
    other = _chunk(ordinal=1, source_text="other")
    assert _chunk().chunk_id != other.chunk_id


def test_index_copies_input_preserves_order_and_rejects_duplicate_ids():
    first = _chunk(ordinal=0, source_text="first")
    second = _chunk(ordinal=1, start_line=2, end_line=2, source_text="second")
    other = _chunk(file_path="b.py", file_node_id="file:b.py", ordinal=0, source_text="other")
    supplied = [first, other, second]
    index = ChunkIndex(supplied)
    supplied.append(_chunk(ordinal=3, source_text="later"))
    supplied[0] = other
    assert index.chunks == (first, other, second)
    assert index.lookup_file("pkg/a.py") == (first, second)
    assert index.lookup_file("b.py") == (other,)
    assert index.lookup_file("missing.py") == ()
    assert index.lookup_id(first.chunk_id) is first
    assert index.lookup_id("missing") is None
    with pytest.raises(ChunkValidationError, match="duplicate chunk id"):
        ChunkIndex((first, first))


def test_index_is_deeply_immutable():
    chunk = _chunk()
    index = ChunkIndex((chunk,))
    assert isinstance(index.by_file, MappingProxyType)
    assert isinstance(index.by_id, MappingProxyType)
    assert isinstance(index.chunks, tuple)
    assert isinstance(index.lookup_file("pkg/a.py"), tuple)
    with pytest.raises(AttributeError):
        index.chunks = ()
    with pytest.raises(TypeError):
        index.by_file["pkg/a.py"] = ()
    with pytest.raises(TypeError):
        index.by_id[chunk.chunk_id] = chunk
    with pytest.raises(FrozenInstanceError):
        index.chunks[0].name = "changed"


def test_file_node_id_may_be_omitted():
    omitted = Chunk(
        chunk_type="definition",
        file_path="pkg/a.py",
        source_text="return 1",
        source_sha256=_digest("return 1"),
        start_line=1,
        end_line=1,
        ordinal=0,
    )
    assert omitted.file_node_id is None
    assert omitted.chunk_id == make_chunk_id("definition", "pkg/a.py", 1, 1, 0)
    linked = _chunk(file_node_id="file:pkg/a.py")
    assert linked.file_node_id == "file:pkg/a.py"
    assert linked.chunk_id == omitted.chunk_id
    with pytest.raises(ChunkValidationError, match="file_node_id"):
        _chunk(file_node_id="")
    with pytest.raises(ChunkValidationError, match="file_node_id"):
        _chunk(file_node_id=1)


def test_parent_chunk_must_belong_to_the_index():
    parent = _chunk(ordinal=0, source_text="parent")
    child = _chunk(
        ordinal=1,
        start_line=2,
        end_line=2,
        source_text="child",
        parent_chunk_id=parent.chunk_id,
    )
    index = ChunkIndex((child, parent))
    assert index.lookup_id(child.chunk_id).parent_chunk_id == parent.chunk_id
    missing = _chunk(parent_chunk_id="chunk:definition:pkg/a.py:9:9:0")
    with pytest.raises(ChunkValidationError, match="parent chunk id"):
        ChunkIndex((missing,))
    own_id = make_chunk_id("definition", "pkg/a.py", 1, 1, 0)
    cycle = _chunk(parent_chunk_id=own_id)
    with pytest.raises(ChunkValidationError, match="own parent"):
        ChunkIndex((cycle,))


def test_parent_hierarchy_is_kept_and_cycles_are_rejected():
    root = _chunk(ordinal=0, source_text="root")
    middle = _chunk(
        ordinal=1,
        start_line=2,
        end_line=2,
        source_text="middle",
        parent_chunk_id=root.chunk_id,
    )
    leaf = _chunk(
        ordinal=2,
        start_line=3,
        end_line=3,
        source_text="leaf",
        parent_chunk_id=middle.chunk_id,
    )
    index = ChunkIndex((leaf, middle, root))
    assert index.lookup_id(middle.chunk_id).parent_chunk_id == root.chunk_id
    assert index.lookup_id(leaf.chunk_id).parent_chunk_id == middle.chunk_id
    id_a = make_chunk_id("definition", "pkg/a.py", 1, 1, 0)
    id_b = make_chunk_id("definition", "pkg/a.py", 2, 2, 1)
    id_c = make_chunk_id("definition", "pkg/a.py", 3, 3, 2)
    first = _chunk(ordinal=0, source_text="a", parent_chunk_id=id_c)
    second = _chunk(
        ordinal=1,
        start_line=2,
        end_line=2,
        source_text="b",
        parent_chunk_id=id_a,
    )
    third = _chunk(
        ordinal=2,
        start_line=3,
        end_line=3,
        source_text="c",
        parent_chunk_id=id_b,
    )
    parents = (first.parent_chunk_id, second.parent_chunk_id, third.parent_chunk_id)
    with pytest.raises(ChunkValidationError, match="parent cycle"):
        ChunkIndex((first, second, third))
    assert (first.parent_chunk_id, second.parent_chunk_id, third.parent_chunk_id) == parents


def _linked(ordinal, parent_chunk_id=None):
    return _chunk(
        ordinal=ordinal,
        start_line=ordinal + 1,
        end_line=ordinal + 1,
        source_text=f"part-{ordinal}",
        parent_chunk_id=parent_chunk_id,
    )


def test_valid_hierarchy_two_node_cycle_and_longer_cycle():
    root = _linked(0)
    left = _linked(1, root.chunk_id)
    right = _linked(2, root.chunk_id)
    grandchild = _linked(3, left.chunk_id)
    index = ChunkIndex((grandchild, right, left, root))
    assert index.lookup_id(grandchild.chunk_id).parent_chunk_id == left.chunk_id
    assert index.lookup_id(left.chunk_id).parent_chunk_id == root.chunk_id
    assert index.lookup_id(right.chunk_id).parent_chunk_id == root.chunk_id
    assert index.lookup_id(root.chunk_id).parent_chunk_id is None

    id_a = make_chunk_id("definition", "pkg/a.py", 1, 1, 0)
    id_b = make_chunk_id("definition", "pkg/a.py", 2, 2, 1)
    pair_a = _linked(0, id_b)
    pair_b = _linked(1, id_a)
    pair_parents = (pair_a.parent_chunk_id, pair_b.parent_chunk_id)
    with pytest.raises(ChunkValidationError, match="parent cycle includes chunk id"):
        ChunkIndex((pair_a, pair_b))
    assert (pair_a.parent_chunk_id, pair_b.parent_chunk_id) == pair_parents

    cycle_ids = [
        make_chunk_id("definition", "pkg/a.py", index + 1, index + 1, index)
        for index in range(4)
    ]
    longer = [
        _linked(index, cycle_ids[(index - 1) % 4])
        for index in range(4)
    ]
    longer_parents = tuple(chunk.parent_chunk_id for chunk in longer)
    with pytest.raises(ChunkValidationError, match="parent cycle includes chunk id"):
        ChunkIndex(longer)
    assert tuple(chunk.parent_chunk_id for chunk in longer) == longer_parents


def test_build_report_keeps_failures_in_order_and_validates_them():
    chunk = _chunk()
    failures = [
        ChunkBuildFailure("bad.py", "syntax_error"),
        ChunkBuildFailure("notes.md", "not_python"),
    ]
    report = ChunkBuildReport(ChunkIndex((chunk,)), failures)
    failures.append(ChunkBuildFailure("later.py", "later"))
    assert report.failures == (
        ChunkBuildFailure("bad.py", "syntax_error"),
        ChunkBuildFailure("notes.md", "not_python"),
    )
    assert report.complete is False
    assert report.index.lookup_id(chunk.chunk_id) is chunk
    empty = ChunkBuildReport(ChunkIndex(()), ())
    assert empty.complete is True
    assert empty.failures == ()
    with pytest.raises(TypeError, match="reason"):
        ChunkBuildFailure("bad.py", "")
    with pytest.raises(TypeError, match="file_path"):
        ChunkBuildFailure("", "syntax_error")
    with pytest.raises(FrozenInstanceError):
        report.complete = True


def test_build_report_rejects_a_foreign_index_type():
    with pytest.raises(TypeError, match="ChunkIndex"):
        ChunkBuildReport((), ())
