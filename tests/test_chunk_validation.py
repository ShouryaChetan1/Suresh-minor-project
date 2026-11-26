"""Independent validation of a chunk report against coverage."""
import inspect
import sys
# import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chunks import (
    Chunk,
    ChunkBuildFailure,
    ChunkBuildReport,
    ChunkIndex,
    build_chunks,
    chunk_source_sha256,
    split_oversized_chunks,
    validate_chunk_report,
)
from chunk_pipeline import build_chunk_report
from coverage import CoverageIndex, FileCoverage, SourceRegion, UncoveredFile, build_coverage
from spans import normalized_source_lines
from Codepilot import (
    build_repository_graph,
    build_symbol_index,
    inspect_repository,
)


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _digest(text):
    return chunk_source_sha256(text)


def _region(path, start, end, text, **overrides):
    if type(start) is int and type(end) is int and end >= start:
        line_count = end - start + 1
    else:
        line_count = 1
    fields = {
        "region_id": f"cov:{path}:{start}:{end}",
        "file_path": path,
        "kind": "gap",
        "start_line": start,
        "end_line": end,
        "text": text,
        "line_count": line_count,
        "definition_key": None,
        "part_index": 0,
        "part_count": 1,
        "contains_header": False,
        "name": None,
        "qualname": None,
        "parent_qualname": None,
        "symbol_kind": None,
        "is_async": None,
        "nested": None,
        "indexed": None,
        "node_start_line": None,
        "node_end_line": None,
        "symbol_node_id": None,
        "gap_reason": "unclaimed",
    }
    fields.update(overrides)
    return SourceRegion(**fields)


def _chunk(path, text, start, end, ordinal, **overrides):
    fields = {
        "chunk_type": "file_region",
        "file_path": path,
        "source_text": text,
        "source_sha256": _digest(text),
        "start_line": start,
        "end_line": end,
        "ordinal": ordinal,
        "symbol_node_id": None,
    }
    fields.update(overrides)
    if "source_text" in overrides and "source_sha256" not in overrides:
        fields["source_sha256"] = _digest(overrides["source_text"])
    return Chunk(**fields)


def _file(path, source, regions, **overrides):
    fields = {
        "file_path": path,
        "source_sha256": _digest(source),
        "line_count": len(normalized_source_lines(source)),
        "regions": regions,
        "file_node_id": None,
        "covered": True,
    }
    fields.update(overrides)
    return FileCoverage(**fields)


def _coverage(files, uncovered=(), complete=True):
    return CoverageIndex(
        files=tuple(files),
        uncovered=tuple(uncovered),
        complete=complete,
        graph_linked=False,
    )


def _report(chunks, failures=()):
    return ChunkBuildReport(ChunkIndex(tuple(chunks)), tuple(failures))


def _accepted(path, source, **chunk_overrides):
    lines = normalized_source_lines(source)
    text = "\n".join(lines)
    region = _region(path, 1, len(lines), text)
    chunk = _chunk(path, text, 1, len(lines), 0, **chunk_overrides)
    return _file(path, source, (region,)), chunk


def _empty(path):
    return _file(path, "", (), line_count=0, source_sha256=_digest(""))


def _validate(files, chunks, failures=(), uncovered=(), complete=True):
    return validate_chunk_report(
        _coverage(files, uncovered, complete),
        _report(chunks, failures),
    )


def test_signature_reads_coverage_and_report():
    signature = inspect.signature(validate_chunk_report)
    assert tuple(signature.parameters) == ("coverage", "report")


def test_wrong_argument_types_raise():
    empty = _coverage(())
    report = _report(())
    with pytest.raises(TypeError, match="CoverageIndex"):
        validate_chunk_report(None, report)
    with pytest.raises(TypeError, match="CoverageIndex"):
        validate_chunk_report(object(), report)
    with pytest.raises(TypeError, match="ChunkBuildReport"):
        validate_chunk_report(empty, None)
    with pytest.raises(TypeError, match="ChunkBuildReport"):
        validate_chunk_report(empty, object())


def test_coverage_index_subclass_is_accepted_and_record_subclasses_are_rejected():
    class _Index(CoverageIndex):
        pass

    class _File(FileCoverage):
        pass

    class _Uncovered(UncoveredFile):
        pass

    empty = _Index(files=(), uncovered=(), complete=True, graph_linked=False)
    assert validate_chunk_report(empty, _report(())) == ()
    file_coverage, chunk = _accepted("a.py", "anchor = 1\n")
    foreign = _File(
        file_path="a.py",
        source_sha256=file_coverage.source_sha256,
        line_count=1,
        regions=file_coverage.regions,
        file_node_id=None,
        covered=True,
    )
    with pytest.raises(TypeError, match="FileCoverage"):
        _validate((foreign,), (chunk,))
    uncovered = _Uncovered("notes.md", "not_python")
    with pytest.raises(TypeError, match="UncoveredFile"):
        validate_chunk_report(_coverage((), (uncovered,)), _report(()))


def test_files_and_uncovered_must_be_sequences_of_records():
    report = _report(())
    for files in ("ab", {"a": 1}, iter(())):
        coverage = CoverageIndex(files, (), True, False)
        with pytest.raises(TypeError, match="coverage.files"):
            validate_chunk_report(coverage, report)
    for uncovered in ("ab", {"a": 1}, iter(())):
        coverage = CoverageIndex((), uncovered, True, False)
        with pytest.raises(TypeError, match="coverage.uncovered"):
            validate_chunk_report(coverage, report)


def test_generator_inputs_are_rejected_without_being_consumed():
    file_coverage, chunk = _accepted("a.py", "anchor = 1\n")

    def _files():
        yield file_coverage

    generated = _files()
    coverage = CoverageIndex(generated, (), True, False)
    with pytest.raises(TypeError, match="coverage.files"):
        validate_chunk_report(coverage, _report((chunk,)))
    assert tuple(generated) == (file_coverage,)


def test_builder_reports_validate_without_a_size_limit(tmp_path):
    nested = "def outer():\n    def inner():\n        return 1\n    return inner\n"
    compound = (
        "def process(items):\n"
        "    if items:\n"
        "        left = 1\n"
        "        left_b = 2\n"
        "    else:\n"
        "        other = 3\n"
        "    tail = 4\n"
    )
    comments = "# one\n# two\n# three\n"
    box = "class Box:\n    def method(self):\n        return 1\n"
    _write(tmp_path, "empty.py", "")
    _write(tmp_path, "newline.py", "\n")
    _write(tmp_path, "comments.py", comments)
    _write(tmp_path, "nested.py", nested)
    _write(tmp_path, "flow.py", compound)
    _write(tmp_path, "box.py", box)
    _write(tmp_path, "good.py", "def value():\n    return 1\n")
    _write(tmp_path, "bad.py", "def (\n")
    _write(tmp_path, "notes.md", "# title\n")
    report = inspect_repository(str(tmp_path), retain_source=True)
    symbols = build_symbol_index(report.results)
    graph = build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )
    coverage = build_coverage(report, graph)
    built = build_chunks(coverage)
    split = split_oversized_chunks(coverage, max_chunk_lines=1)
    piped = build_chunk_report(report, max_chunk_lines=1)
    files = coverage.files
    failures = split.failures
    chunks = split.index.chunks
    assert validate_chunk_report(coverage, built) == ()
    assert validate_chunk_report(coverage, split) == ()
    assert validate_chunk_report(coverage, piped) == ()
    assert coverage.files is files
    assert split.failures is failures
    assert split.index.chunks is chunks
    assert split.index.lookup_file("empty.py") == ()
    comment_chunks = split.index.lookup_file("comments.py")
    assert len(comment_chunks) == 1
    assert comment_chunks[0].end_line > comment_chunks[0].start_line
    nested_chunks = split.index.lookup_file("nested.py")
    assert any(chunk.symbol_node_id is None for chunk in nested_chunks)
    assert any(chunk.symbol_node_id is not None for chunk in nested_chunks)
    assert built.complete is False or split.complete is False


def test_validator_does_not_parse_source(monkeypatch):
    source = "def (\n"
    file_coverage, chunk = _accepted("bad.py", source)

    def _boom(text):
        raise AssertionError(text)

    monkeypatch.setattr("chunks.suite_statement_atoms", _boom)
    assert _validate((file_coverage,), (chunk,)) == ()


def test_empty_newline_metadata_and_complete_flags_are_accepted():
    empty = _empty("empty.py")
    newline, blank = _accepted("newline.py", "\n")
    marked, chunk = _accepted(
        "pkg/a.py",
        "anchor = 1\n",
        module="pkg.a",
        package="pkg",
        file_node_id="file:other",
    )
    bare, bare_chunk = _accepted("b.py", "value = 1")
    coverage = _coverage((empty, newline, marked, bare), complete=False)
    report = _report((blank, chunk, bare_chunk))
    assert report.complete is True
    assert coverage.complete is False
    assert validate_chunk_report(coverage, report) == ()
    assert blank.source_text == ""
    assert chunk.module == "pkg.a"
    assert chunk.package == "pkg"
    assert bare_chunk.module is None
    assert bare_chunk.package is None


def test_same_file_parents_and_interleaved_files_are_accepted():
    parent = _chunk("a.py", "a", 1, 1, 0)
    child = _chunk("a.py", "b", 2, 2, 1, parent_chunk_id=parent.chunk_id)
    other = _chunk("b.py", "c", 1, 1, 0)
    source_a = "a\nb\n"
    source_b = "c\n"
    file_a = _file("a.py", source_a, (
        _region("a.py", 1, 1, "a"),
        _region("a.py", 2, 2, "b"),
    ))
    file_b = _file("b.py", source_b, (_region("b.py", 1, 1, "c"),))
    assert _validate((file_a, file_b), (parent, other, child)) == ()


def test_reversed_region_list_is_not_mutated():
    first = _region("a.py", 2, 2, "b")
    second = _region("a.py", 1, 1, "a")
    regions = [first, second]
    file_coverage = _file("a.py", "a\nb\n", regions)
    other, other_chunk = _accepted("b.py", "c\n")
    files = [file_coverage, other]
    coverage = CoverageIndex(files, (), True, False)
    report = _report((
        _chunk("a.py", "a", 1, 1, 0),
        _chunk("a.py", "b", 2, 2, 1),
        other_chunk,
    ))
    chunks = report.index.chunks
    assert validate_chunk_report(coverage, report) == ()
    assert coverage.files is files
    assert file_coverage.regions is regions
    assert regions == [first, second]
    assert report.index.chunks is chunks


def test_oversized_chunk_is_accepted():
    lines = [f"value_{index} = {index}" for index in range(400)]
    source = "\n".join(lines) + "\n"
    text = "\n".join(lines)
    file_coverage = _file("tall.py", source, (_region("tall.py", 1, 400, text),))
    chunk = _chunk("tall.py", text, 1, 400, 0)
    assert chunk.end_line - chunk.start_line + 1 == 400
    assert _validate((file_coverage,), (chunk,)) == ()


def test_unindexed_definitions_may_share_a_null_symbol_id():
    outer = ("nested.py", "function", "outer", 1, 4)
    inner = ("nested.py", "function", "outer.<locals>.inner", 2, 3)
    regions = (
        _region(
            "nested.py", 1, 1, "def outer():",
            kind="chunk",
            definition_key=outer,
            symbol_node_id="function:outer",
            name="outer",
            qualname="outer",
            symbol_kind="function",
            contains_header=True,
            node_start_line=1,
            node_end_line=4,
        ),
        _region(
            "nested.py", 2, 3, "    def inner():\n        return 1",
            kind="chunk",
            definition_key=inner,
            symbol_node_id=None,
            name="inner",
            qualname="outer.<locals>.inner",
            symbol_kind="function",
            contains_header=True,
            node_start_line=2,
            node_end_line=3,
        ),
        _region(
            "nested.py", 4, 4, "    return inner",
            kind="chunk",
            definition_key=outer,
            symbol_node_id="function:outer",
            name="outer",
            qualname="outer",
            symbol_kind="function",
            contains_header=False,
            node_start_line=1,
            node_end_line=4,
        ),
    )
    source = "def outer():\n    def inner():\n        return 1\n    return inner\n"
    file_coverage = _file("nested.py", source, regions)
    chunks = (
        _chunk("nested.py", "def outer():", 1, 1, 0, chunk_type="function", symbol_node_id="function:outer", qualname="outer"),
        _chunk("nested.py", "    def inner():\n        return 1", 2, 3, 1, chunk_type="function", symbol_node_id=None, qualname="outer.<locals>.inner"),
        _chunk("nested.py", "    return inner", 4, 4, 2, chunk_type="function", symbol_node_id="function:outer", qualname="outer"),
    )
    assert _validate((file_coverage,), chunks) == ()


def test_failed_file_does_not_invalidate_a_later_file():
    failed = _file("bad.py", "def (", None, line_count="bad")
    good, chunk = _accepted("good.py", "anchor = 1\n")
    failures = (
        ChunkBuildFailure("notes.md", "not_python"),
        ChunkBuildFailure("bad.py", "coverage_incomplete"),
    )
    assert _validate(
        (failed, good),
        (chunk,),
        failures,
        (UncoveredFile("notes.md", "not_python"),),
        complete=False,
    ) == ()


def test_unusable_paths_are_global_and_the_next_file_is_validated():
    blank = FileCoverage("", _digest("x"), 1, (), None, True)
    uncovered = UncoveredFile("", "not_python")
    good, chunk = _accepted("good.py", "anchor = 1\n")
    assert _validate((blank, good), (chunk,), uncovered=(uncovered,)) == (
        "coverage.files[0]: file_path must be a non-empty string",
        "coverage.uncovered[0]: file_path must be a non-empty string",
        "report: uncovered file is not a failure: ",
    )


def test_duplicate_and_shared_paths_skip_only_the_ambiguous_file():
    first = _file("a.py", "a\n", None, line_count="bad")
    second = _file("a.py", "b\n", (), line_count=-1)
    good, chunk = _accepted("b.py", "kept = 1\n")
    parent = _chunk("b.py", "kept = 1", 1, 1, 0)
    child = _chunk("a.py", "a", 1, 1, 0, parent_chunk_id=parent.chunk_id)
    assert child.parent_chunk_id == parent.chunk_id
    assert _validate((first, second, good), (child, parent)) == (
        "report: duplicate coverage path: a.py",
        "a.py: parent chunk belongs to b.py",
    )
    both = _file("a.py", "a\n", (_region("a.py", 1, 1, "a"),))
    both_chunk = _chunk("a.py", "a", 1, 1, 0)
    assert _validate(
        (both, good),
        (both_chunk, chunk),
        (ChunkBuildFailure("a.py", "syntax_error"),),
        (UncoveredFile("a.py", "syntax_error"),),
    ) == ("report: path is both covered and uncovered: a.py",)


def test_duplicate_uncovered_path_is_global():
    good, chunk = _accepted("a.py", "anchor = 1\n")
    uncovered = (
        UncoveredFile("notes.md", "not_python"),
        UncoveredFile("notes.md", "not_python"),
    )
    failures = (
        ChunkBuildFailure("notes.md", "not_python"),
        ChunkBuildFailure("notes.md", "not_python"),
    )
    assert _validate((good,), (chunk,), failures, uncovered) == (
        "report: duplicate uncovered path: notes.md",
    )


def test_uncovered_prefix_and_ordered_failures():
    notes = UncoveredFile("notes.md", "not_python")
    bad = UncoveredFile("bad.py", "syntax_error")
    first, first_chunk = _accepted("a.py", "a = 1\n")
    middle = _file("b.py", "b = 1\n", (_region("b.py", 1, 1, "b = 1"),))
    last = _file("c.py", "c = 1\n", (_region("c.py", 1, 1, "c = 1"),))
    failures = (
        ChunkBuildFailure("notes.md", "not_python"),
        ChunkBuildFailure("bad.py", "syntax_error"),
        ChunkBuildFailure("b.py", "source_sha256_mismatch"),
        ChunkBuildFailure("c.py", "syntax_error"),
    )
    assert _validate(
        (first, middle, last),
        (first_chunk,),
        failures,
        (notes, bad),
    ) == ()
    reversed_failures = (
        ChunkBuildFailure("notes.md", "not_python"),
        ChunkBuildFailure("bad.py", "syntax_error"),
        ChunkBuildFailure("c.py", "syntax_error"),
        ChunkBuildFailure("b.py", "source_sha256_mismatch"),
    )
    assert _validate(
        (first, middle, last),
        (first_chunk,),
        reversed_failures,
        (notes, bad),
    ) == ("report: failure for b.py is out of coverage order",)


def test_uncovered_mismatch_does_not_hide_another_file():
    good, chunk = _accepted("good.py", "anchor = 1\n")
    failed, failed_chunk = _accepted("bad.py", "value = 1\n")
    assert _validate(
        (failed, good),
        (failed_chunk, chunk),
        (ChunkBuildFailure("ghost.py", "syntax_error"), ChunkBuildFailure("bad.py", "coverage_incomplete")),
        (UncoveredFile("notes.md", "not_python"),),
    ) == (
        "report: failure at position 0 is 'ghost.py' 'syntax_error'; "
        "expected uncovered 'notes.md' 'not_python'",
        "bad.py: failed file has accepted chunks",
    )


def test_missing_uncovered_failure_keeps_the_accepted_file():
    good, chunk = _accepted("good.py", "anchor = 1\n")
    assert _validate(
        (good,),
        (chunk,),
        uncovered=(UncoveredFile("notes.md", "not_python"),),
    ) == ("report: uncovered file is not a failure: notes.md",)


def test_tail_failures_that_are_duplicate_or_unknown():
    good, chunk = _accepted("a.py", "anchor = 1\n")
    other = _file("b.py", "b = 1\n", (_region("b.py", 1, 1, "b = 1"),))
    uncovered = (UncoveredFile("notes.md", "not_python"),)
    duplicate = (
        ChunkBuildFailure("notes.md", "not_python"),
        ChunkBuildFailure("b.py", "coverage_incomplete"),
        ChunkBuildFailure("b.py", "syntax_error"),
    )
    assert _validate((good, other), (chunk,), duplicate, uncovered) == (
        "report: duplicate failure path: b.py",
    )
    unknown = (
        ChunkBuildFailure("notes.md", "not_python"),
        ChunkBuildFailure("ghost.py", "syntax_error"),
    )
    assert _validate((good,), (chunk,), unknown, uncovered) == (
        "report: failure path is not covered: ghost.py",
    )


def test_orphan_chunks_do_not_receive_geometry_checks():
    good, chunk = _accepted("a.py", "anchor = 1\n")
    orphan = _chunk("ghost.py", "x", 1, 1, 5)
    assert _validate((good,), (chunk, orphan)) == (
        "report: chunks exist for a path that is not covered: ghost.py",
    )
    parent = chunk
    child = _chunk("ghost.py", "y", 1, 1, 0, parent_chunk_id=parent.chunk_id)
    assert _validate((good,), (parent, child)) == (
        "report: chunks exist for a path that is not covered: ghost.py",
        "ghost.py: parent chunk belongs to a.py",
    )


def test_failed_file_with_chunks_reports_atomicity_only():
    good, good_chunk = _accepted("good.py", "anchor = 1\n")
    bad_chunk = _chunk(
        "bad.py",
        "x",
        4,
        4,
        7,
        parent_chunk_id=good_chunk.chunk_id,
    )
    bad = _file("bad.py", "x\n", None, line_count=1)
    assert _validate(
        (bad, good),
        (bad_chunk, good_chunk),
        (ChunkBuildFailure("bad.py", "coverage_incomplete"),),
    ) == (
        "bad.py: failed file has accepted chunks",
        "bad.py: parent chunk belongs to good.py",
    )


def test_missing_chunks_ordinals_and_partition_keep_the_other_file():
    missing = _file("missing.py", "a\nb\n", (
        _region("missing.py", 1, 1, "a"),
        _region("missing.py", 2, 2, "b"),
    ))
    good, good_chunk = _accepted("good.py", "kept = 1\n")
    assert _validate((missing, good), (good_chunk,)) == (
        "missing.py: expected chunks covering lines 1-2",
    )
    ordinals = _file("ord.py", "a\nb\n", (
        _region("ord.py", 1, 1, "a"),
        _region("ord.py", 2, 2, "b"),
    ))
    assert _validate((ordinals, good), (
        _chunk("ord.py", "a", 1, 1, 1),
        _chunk("ord.py", "b", 2, 2, 2),
        good_chunk,
    )) == ("ord.py: chunk ordinal at position 0 is 1; expected 0",)
    gap = _file("gap.py", "a\nb\nc\n", (
        _region("gap.py", 1, 1, "a"),
        _region("gap.py", 2, 2, "b"),
        _region("gap.py", 3, 3, "c"),
    ))
    assert _validate((gap, good), (
        _chunk("gap.py", "a", 1, 1, 0),
        _chunk("gap.py", "c", 3, 3, 1),
        good_chunk,
    )) == (
        "gap.py: chunk lines 3-3 do not continue the partition; expected start line 2",
        "gap.py: reconstructed source does not match source_sha256",
    )
    overlap = _file("over.py", "a\nb\nc\n", (
        _region("over.py", 1, 2, "a\nb"),
        _region("over.py", 3, 3, "c"),
    ))
    assert _validate((overlap, good), (
        _chunk("over.py", "a\nb", 1, 2, 0),
        _chunk("over.py", "b\nc", 2, 3, 1),
        good_chunk,
    )) == (
        "over.py: chunk lines 2-3 do not continue the partition; expected start line 3",
        "over.py: reconstructed source does not match source_sha256",
        "over.py: chunk lines 2-3 is not contained in one coverage region",
    )
    ends = _file("ends.py", "a\n", (_region("ends.py", 1, 1, "a"),))
    assert _validate((ends, good), (
        _chunk("ends.py", "a\nb", 1, 2, 0),
        good_chunk,
    )) == (
        "ends.py: partition ends at line 2; expected line 1",
        "ends.py: reconstructed source does not match source_sha256",
        "ends.py: chunk lines 1-2 is not contained in one coverage region",
    )


def test_text_span_and_digest_mismatches():
    good, good_chunk = _accepted("good.py", "kept = 1\n")
    span = _file("span.py", "a\nb\n", (_region("span.py", 1, 2, "a\nb"),))
    assert _validate((span, good), (
        _chunk("span.py", "only", 1, 2, 0),
        good_chunk,
    )) == (
        "span.py: chunk lines 1-2 span 1 text lines; expected 2",
        "span.py: reconstructed source does not match source_sha256",
    )
    mismatch = _file(
        "hash.py",
        "a\n",
        (_region("hash.py", 1, 1, "a"),),
        source_sha256="0" * 64,
    )
    assert _validate((mismatch, good), (
        _chunk("hash.py", "a", 1, 1, 0),
        good_chunk,
    )) == ("hash.py: reconstructed source does not match source_sha256",)
    counted = _file(
        "count.py",
        "a\n",
        (_region("count.py", 1, 2, "a\n"),),
        line_count=2,
        source_sha256=_digest("a\n"),
    )
    assert _validate((counted, good), (
        _chunk("count.py", "a\n", 1, 2, 0),
        good_chunk,
    )) == ("count.py: reconstructed source has 1 line; coverage line_count is 2",)
    typed = _file(
        "typed.py",
        "a\n",
        (_region("typed.py", 1, 1, "a"),),
        source_sha256=None,
    )
    assert _validate((typed, good), (
        _chunk("typed.py", "a", 1, 1, 0),
        good_chunk,
    )) == ("typed.py: source_sha256 must be a string",)


def test_empty_file_digest_chunks_and_regions():
    good, chunk = _accepted("good.py", "kept = 1\n")
    newline_digest = _file("empty.py", "", (), line_count=0, source_sha256=_digest("\n"))
    assert _validate((newline_digest, good), (chunk,)) == (
        "empty.py: reconstructed source has 1 line; coverage line_count is 0",
    )
    extra = _chunk("empty.py", "", 1, 1, 0)
    present = _empty("empty.py")
    assert _validate((present, good), (extra, chunk)) == (
        "empty.py: empty file must not have chunks",
    )
    weird = _region("empty.py", True, True, "", line_count=1)
    populated = _file("empty.py", "", (weird,), line_count=0, source_sha256=_digest(""))
    assert _validate((populated, good), (chunk,)) == (
        "empty.py: empty file must not have coverage regions",
    )


def test_line_count_rejects_bool_and_does_not_stop_the_next_file():
    good, good_chunk = _accepted("good.py", "kept = 1\n")
    flagged = _file(
        "flag.py",
        "a\n",
        (_region("flag.py", 1, 1, "a"),),
        line_count=True,
    )
    assert _validate((good, flagged), (
        good_chunk,
        _chunk("flag.py", "a", 1, 1, 0),
    )) == ("flag.py: line_count must be a non-negative integer",)
    negative = _file(
        "neg.py",
        "a\n",
        (_region("neg.py", 1, 1, "a"),),
        line_count=-1,
    )
    assert _validate((negative,), (_chunk("neg.py", "a", 1, 1, 0),)) == (
        "neg.py: line_count must be a non-negative integer",
    )


def test_region_coordinates_are_checked_before_comparison():
    class _Boom:
        def __lt__(self, other):
            raise RuntimeError("compared")

        def __le__(self, other):
            raise RuntimeError("compared")

        def __gt__(self, other):
            raise RuntimeError("compared")

        def __ge__(self, other):
            raise RuntimeError("compared")

        def __eq__(self, other):
            raise RuntimeError("compared")

    good, good_chunk = _accepted("good.py", "kept = 1\n")
    flagged = _file("flag.py", "a\n", (
        _region("flag.py", True, True, "a"),
        _region("flag.py", 1, 1, "a"),
    ))
    assert _validate((good, flagged), (
        good_chunk,
        _chunk("flag.py", "a", 1, 1, 0),
    )) == (
        "flag.py: region[0] start_line must be an integer greater than or equal to 1",
        "flag.py: region[0] end_line must be an integer greater than or equal to start_line",
    )
    boom = _file("boom.py", "a\n", (
        _region("boom.py", _Boom(), _Boom(), "a"),
        _region("boom.py", 1, 1, "a"),
    ))
    assert _validate((boom, good), (
        _chunk("boom.py", "a", 1, 1, 0),
        good_chunk,
    )) == (
        "boom.py: region[0] start_line must be an integer greater than or equal to 1",
        "boom.py: region[0] end_line must be an integer greater than or equal to start_line",
    )
    zero = _file("zero.py", "a\n", (
        _region("zero.py", 0, 1, "a"),
        _region("zero.py", 1, 1, "a"),
    ))
    assert _validate((zero,), (_chunk("zero.py", "a", 1, 1, 0),)) == (
        "zero.py: region[0] start_line must be an integer greater than or equal to 1",
    )
    backwards = _file("back.py", "a\n", (
        _region("back.py", 4, 2, "a"),
        _region("back.py", 1, 1, "a"),
    ))
    assert _validate((backwards,), (_chunk("back.py", "a", 1, 1, 0),)) == (
        "back.py: region lines 4-2 end_line must be greater than or equal to start_line",
    )
    outside = _file("out.py", "a\nb\n", (
        _region("out.py", 1, 4, "a\nb"),
        _region("out.py", 1, 2, "a\nb"),
    ))
    assert _validate((outside,), (_chunk("out.py", "a\nb", 1, 2, 0),)) == (
        "out.py: region lines 1-4 are outside line_count 2",
    )


def test_malformed_region_sequences_do_not_stop_the_other_file():
    good, good_chunk = _accepted("good.py", "kept = 1\n")
    text = _file("text.py", "a\n", "ab")
    assert _validate((text, good), (
        _chunk("text.py", "a", 1, 1, 0),
        good_chunk,
    )) == ("text.py: regions must be a sequence of SourceRegion",)
    missing = _file("none.py", "a\n", None)
    assert _validate((missing,), (_chunk("none.py", "a", 1, 1, 0),)) == (
        "none.py: regions must be a sequence of SourceRegion",
    )
    mixed = _file("mixed.py", "a\n", (
        "nope",
        _region("mixed.py", 1, 1, "a"),
    ))
    assert _validate((mixed, good), (
        _chunk("mixed.py", "a", 1, 1, 0),
        good_chunk,
    )) == ("mixed.py: regions[0] must be a SourceRegion",)
    empty = _file("empty_regions.py", "a\n", ())
    assert _validate((empty, good), (
        _chunk("empty_regions.py", "a", 1, 1, 0),
        good_chunk,
    )) == ("empty_regions.py: expected coverage regions covering lines 1-1",)
    foreign = _file("own.py", "a\n", (_region("other.py", 1, 1, "a"),))
    assert _validate((foreign, good), (
        _chunk("own.py", "a", 1, 1, 0),
        good_chunk,
    )) == (
        "own.py: region lines 1-1 belong to other.py",
        "own.py: chunk lines 1-1 is not contained in one coverage region",
    )
    unknown = _file("kind.py", "a\n", (_region("kind.py", 1, 1, "a", kind="nope"),))
    assert _validate((unknown,), (_chunk("kind.py", "a", 1, 1, 0),)) == (
        'kind.py: region lines 1-1 kind must be "chunk" or "gap"',
        "kind.py: chunk lines 1-1 is not contained in one coverage region",
    )


def test_identical_region_intervals_are_reported_once():
    file_coverage = _file("same.py", "a\nb\n", (
        _region("same.py", 1, 2, "a\nb"),
        _region("same.py", 1, 2, "a\nb"),
    ))

    assert _validate(
        (file_coverage,),
        (_chunk("same.py", "a\nb", 1, 2, 0),),
    ) == (
        "same.py: region lines 1-2 overlap region lines 1-2",
        "same.py: chunk lines 1-2 is contained in more than one coverage region",
    )

def test_overlapping_regions_are_reported_without_raising():
    file_coverage = _file("over.py", "a\nb\n", (
        _region("over.py", 1, 2, "a\nb"),
        _region("over.py", 2, 2, "b"),
    ))
    assert _validate((file_coverage,), (_chunk("over.py", "a\nb", 1, 2, 0),)) == (
        "over.py: region lines 1-2 overlap region lines 2-2",
    )
    shared = _file("shared.py", "a\nb\nc\nd\n", (
        _region("shared.py", 1, 3, "a\nb\nc"),
        _region("shared.py", 3, 4, "c\nd"),
    ))
    assert _validate((shared,), (
        _chunk("shared.py", "a\nb", 1, 2, 0),
        _chunk("shared.py", "c", 3, 3, 1),
        _chunk("shared.py", "d", 4, 4, 2),
    )) == (
        "shared.py: region lines 1-3 overlap region lines 3-4",
        "shared.py: chunk lines 3-3 is contained in more than one coverage region",
    )


def test_symbol_identity_messages_leave_the_other_file_alone():
    good, good_chunk = _accepted("good.py", "kept = 1\n")
    key = ("split.py", "function", "value", 1, 2)
    regions = (
        _region(
            "split.py", 1, 1, "def value():",
            kind="chunk",
            definition_key=key,
            symbol_node_id="sym:a",
            symbol_kind="function",
            contains_header=True,
            node_start_line=1,
            node_end_line=2,
        ),
        _region(
            "split.py", 2, 2, "    return 1",
            kind="chunk",
            definition_key=key,
            symbol_node_id="sym:b",
            symbol_kind="function",
            contains_header=False,
            node_start_line=1,
            node_end_line=2,
        ),
    )
    file_coverage = _file(
        "split.py",
        "def value():\n    return 1\n",
        regions,
    )
    assert _validate((file_coverage, good), (
        _chunk("split.py", "def value():", 1, 1, 0, chunk_type="function", symbol_node_id="sym:a"),
        _chunk("split.py", "    return 1", 2, 2, 1, chunk_type="function", symbol_node_id="sym:b"),
        good_chunk,
    )) == (
        "split.py: symbol_node_id differs within one definition "
        "('split.py', 'function', 'value', 1, 2): 'sym:a' and 'sym:b'",
    )
    one = _file("one.py", "a\n", (
        _region(
            "one.py", 1, 1, "a",
            kind="chunk",
            definition_key=("one.py", "function", "value", 1, 1),
            symbol_node_id="sym:a",
            symbol_kind="function",
            contains_header=True,
            node_start_line=1,
            node_end_line=1,
        ),
    ))
    assert _validate((one, good), (
        _chunk("one.py", "a", 1, 1, 0, chunk_type="function", symbol_node_id="sym:other"),
        good_chunk,
    )) == ("one.py: chunk lines 1-1 symbol_node_id does not match its definition",)
    gap = _file("gap.py", "a\n", (_region("gap.py", 1, 1, "a"),))
    assert _validate((gap,), (
        _chunk("gap.py", "a", 1, 1, 0, symbol_node_id="sym:gap"),
    )) == ("gap.py: gap chunk lines 1-1 has a symbol_node_id",)
    missing_key = _file("key.py", "a\n", (
        _region("key.py", 1, 1, "a", kind="chunk", definition_key=None, symbol_node_id=None),
    ))
    assert _validate((missing_key,), (
        _chunk("key.py", "a", 1, 1, 0, symbol_node_id=None),
    )) == ("key.py: chunk region lines 1-1 is missing definition_key",)
    listed = _file("list.py", "a\n", (
        _region(
            "list.py", 1, 1, "a",
            kind="chunk",
            definition_key=["list.py", "function", "value", 1, 1],
            symbol_node_id=None,
        ),
    ))
    assert _validate((listed, good), (
        _chunk("list.py", "a", 1, 1, 0),
        good_chunk,
    )) == ("list.py: definition_key must be hashable",)


def test_paths_are_not_normalized():
    good, chunk = _accepted("Notes.py", "anchor = 1\n")
    assert _validate(
        (good,),
        (chunk,),
        uncovered=(UncoveredFile("notes.md", "not_python"),),
    ) == ("report: uncovered file is not a failure: notes.md",)
    assert _validate(
        (good,),
        (chunk,),
        (ChunkBuildFailure("Notes.MD", "not_python"),),
        (UncoveredFile("notes.md", "not_python"),),
    ) == (
        "report: failure at position 0 is 'Notes.MD' 'not_python'; "
        "expected uncovered 'notes.md' 'not_python'",
    )


def test_overlap_messages_follow_input_order_not_start_order():
    regions = [
        _region("order.py", 4, 6, "d\ne\nf"),
        _region("order.py", 3, 5, "c\nd\ne"),
        _region("order.py", 1, 4, "a\nb\nc\nd"),
    ]
    snapshot = list(regions)
    source = "a\nb\nc\nd\ne\nf\n"
    file_coverage = _file("order.py", source, regions)
    good, good_chunk = _accepted("good.py", "kept = 1\n")
    assert _validate((file_coverage, good), (
        _chunk("order.py", "a\nb", 1, 2, 0),
        _chunk("order.py", "c", 3, 3, 1),
        _chunk("order.py", "d", 4, 4, 2),
        _chunk("order.py", "e\nf", 5, 6, 3),
        good_chunk,
    )) == (
        "order.py: region lines 4-6 overlap region lines 3-5",
        "order.py: region lines 4-6 overlap region lines 1-4",
        "order.py: region lines 3-5 overlap region lines 1-4",
        "order.py: chunk lines 3-3 is contained in more than one coverage region",
        "order.py: chunk lines 4-4 is contained in more than one coverage region",
    )
    assert regions == snapshot
    assert file_coverage.regions is regions


def test_containment_messages_follow_chunk_order_when_regions_overlap():
    lines = [f"v{index}" for index in range(1, 11)]
    source = "\n".join(lines) + "\n"
    file_coverage = _file("multi.py", source, (
        _region("multi.py", 1, 10, "\n".join(lines)),
        _region("multi.py", 1, 3, "\n".join(lines[:3])),
        _region("multi.py", 8, 10, "\n".join(lines[7:])),
    ))
    assert _validate((file_coverage,), (
        _chunk("multi.py", "v8", 8, 8, 0),
        _chunk("multi.py", "v2", 2, 2, 1),
    )) == (
        "multi.py: chunk lines 8-8 do not continue the partition; expected start line 1",
        "multi.py: reconstructed source does not match source_sha256",
        "multi.py: region lines 1-10 overlap region lines 1-3",
        "multi.py: region lines 1-10 overlap region lines 8-10",
        "multi.py: chunk lines 8-8 is contained in more than one coverage region",
        "multi.py: chunk lines 2-2 is contained in more than one coverage region",
    )


def test_disjoint_pointer_finds_chunks_that_are_out_of_source_order():
    file_coverage = _file("jump.py", "a\nb\nc\n", (
        _region("jump.py", 1, 1, "a"),
        _region("jump.py", 2, 2, "b"),
        _region("jump.py", 3, 3, "c"),
    ))
    assert _validate((file_coverage,), (
        _chunk("jump.py", "c", 3, 3, 0),
        _chunk("jump.py", "a", 1, 1, 1),
        _chunk("jump.py", "b", 2, 2, 2),
    )) == (
        "jump.py: chunk lines 3-3 do not continue the partition; expected start line 1",
        "jump.py: reconstructed source does not match source_sha256",
    )


def test_thousands_of_disjoint_regions_validate_quickly():
    count = 4000
    lines = [f"v{index}={index}" for index in range(count)]
    source = "\n".join(lines) + "\n"
    regions = tuple(
        _region("wide.py", index + 1, index + 1, lines[index])
        for index in range(count)
    )
    chunks = tuple(
        _chunk("wide.py", lines[index], index + 1, index + 1, index)
        for index in range(count)
    )
    file_coverage = _file("wide.py", source, regions)
    good, good_chunk = _accepted("good.py", "kept = 1\n")
    coverage = _coverage((file_coverage, good))
    report = _report(chunks + (good_chunk,))
    assert validate_chunk_report(coverage, report) == ()
    assert regions[0].start_line == 1
    assert regions[-1].end_line == count
