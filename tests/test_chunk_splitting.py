"""Oversized chunks split on safe statement boundaries."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chunks import (
    ChunkBuildFailure,
    ChunkIndex,
    ChunkValidationError,
    build_chunks,
    chunk_source_sha256,
    make_chunk_id,
    split_oversized_chunks,
)
from coverage import CoverageIndex, FileCoverage, SourceRegion, UncoveredFile, build_coverage
from spans import normalized_source_lines, suite_statement_atoms
from Codepilot import (
    build_repository_graph,
    build_symbol_index,
    inspect_repository,
)


FUNCTION = (
    "def process():\n"
    "    first = 1\n"
    "    second = 2\n"
    "    third = 3\n"
)
DECORATED = (
    "@decorator\n"
    "def process():\n"
    "    first = 1\n"
    "    second = 2\n"
    "    third = 3\n"
)
METHOD = (
    "class Box:\n"
    "    @decorator\n"
    "    def method(self):\n"
    "        first = 1\n"
    "        second = 2\n"
)
CLASS_SPLIT = (
    "class Box:\n"
    "    first = 1\n"
    "    second = 2\n"
    "    third = 3\n"
    "\n"
    "    def method(self):\n"
    "        return 1\n"
)
CLASS_BODY = (
    "class Box:\n"
    "    def first(self):\n"
    "        return 1\n"
    "\n"
    "    alpha = 1\n"
    "    beta = 2\n"
    "    gamma = 3\n"
    "\n"
    "    def second(self):\n"
    "        return 2\n"
)
CLASS_AND_METHOD = (
    "class Box:\n"
    "    first = 1\n"
    "    second = 2\n"
    "    third = 3\n"
    "\n"
    "    def method(self):\n"
    "        alpha = 1\n"
    "        beta = 2\n"
    "        gamma = 3\n"
)
NESTED = (
    "def outer():\n"
    "    first = 1\n"
    "    second = 2\n"
    "    def inner():\n"
    "        left = 1\n"
    "        right = 2\n"
    "        return left\n"
    "    third = 3\n"
    "    fourth = 4\n"
)
NESTED_CLASS = (
    "def outer():\n"
    "    first = 1\n"
    "    second = 2\n"
    "    class Inner:\n"
    "        def method(self):\n"
    "            return 1\n"
    "    third = 3\n"
    "    fourth = 4\n"
)
GAP = (
    "import os\n"
    "import sys\n"
    "VALUE = 1\n"
    "OTHER = 2\n"
    "\n"
    "def anchor():\n"
    "    return 1\n"
)
COMPOUND = (
    "def process(items):\n"
    "    if items:\n"
    "        left = 1\n"
    "        right = 2\n"
    "    else:\n"
    "        other = 3\n"
    "    tail = 4\n"
    "    done = 5\n"
)
UNSAFE = (
    "def outer():\n"
    "    if cond:\n"
    "        a = 1\n"
    "        b = 2\n"
    "        c = 3\n"
    "        d = 4\n"
    "        e = 5\n"
    "        def inner():\n"
    "            return 1\n"
    "        f = 6\n"
)
INDIVISIBLE = (
    "def process():\n"
    "    value = (\n"
    "        1,\n"
    "        2,\n"
    "        3,\n"
    "        4,\n"
    "    )\n"
)
MULTILINE = (
    "def process():\n"
    "    value = (\n"
    "        1,\n"
    "        2,\n"
    "        3,\n"
    "    )\n"
    "    other = 4\n"
)
SAME_LINE = (
    "def process():\n"
    "    a(); b()\n"
    "    c()\n"
)
COMMENTS = (
    "def process():\n"
    "    first = 1\n"
    "\n"
    "    # kept with second\n"
    "    second = 2\n"
    "# done\n"
)
ORDINAL = (
    "import a\n"
    "import b\n"
    "\n"
    "class Box:\n"
    "    def method(self):\n"
    "        return 1\n"
)
SMALL = "anchor = 1\n"


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _coverage(tmp_path, **files):
    for name, text in files.items():
        _write(tmp_path, name, text)
    report = inspect_repository(str(tmp_path), retain_source=True)
    symbols = build_symbol_index(report.results)
    graph = build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )
    return report, build_coverage(report, graph)


def _chunks(coverage, name, max_chunk_lines):
    report = split_oversized_chunks(coverage, max_chunk_lines=max_chunk_lines)
    return report, report.index.lookup_file(name)


def _covered(coverage, name):
    matches = [item for item in coverage.files if item.file_path == name]
    assert len(matches) == 1
    return matches[0]


def _assert_file(source, chunks):
    lines = normalized_source_lines(source)
    if source == "":
        assert chunks == ()
        return
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    rebuilt = "\n".join(chunk.source_text for chunk in chunks)
    if source.endswith("\n"):
        rebuilt += "\n"
    assert rebuilt == source
    assert chunk_source_sha256(rebuilt) == chunk_source_sha256(source)
    cursor = 1
    seen = set()
    for chunk in chunks:
        assert chunk.start_line == cursor
        assert chunk.end_line >= chunk.start_line
        assert chunk.source_text == "\n".join(lines[chunk.start_line - 1:chunk.end_line])
        assert chunk.source_sha256 == chunk_source_sha256(chunk.source_text)
        assert chunk.chunk_id == make_chunk_id(
            chunk.chunk_type,
            chunk.file_path,
            chunk.start_line,
            chunk.end_line,
            chunk.ordinal,
        )
        assert chunk.chunk_id not in seen
        seen.add(chunk.chunk_id)
        assert chunk.module is None
        assert chunk.package is None
        cursor = chunk.end_line + 1
    assert cursor == len(lines) + 1
    for chunk in chunks:
        if chunk.parent_chunk_id is None:
            continue
        assert chunk.parent_chunk_id in seen
        assert chunk.parent_chunk_id != chunk.chunk_id


def _region(path, text, **overrides):
    end = len(text.split("\n"))
    fields = {
        "region_id": f"cov:{path}:1:{end}",
        "file_path": path,
        "kind": "gap",
        "start_line": 1,
        "end_line": end,
        "text": text,
        "line_count": end,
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


def _hand_file(path, text, digest, *, regions=None):
    if regions is None:
        regions = (_region(path, text),)
    return FileCoverage(
        file_path=path,
        source_sha256=digest,
        line_count=regions[0].end_line if len(regions) == 1 else regions[-1].end_line,
        regions=tuple(regions),
        file_node_id=None,
        covered=True,
    )


def test_function_splits_between_statements(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"fn.py": FUNCTION, "small.py": SMALL})
    original = build_chunks(coverage)
    report, chunks = _chunks(coverage, "fn.py", 1)
    _assert_file(FUNCTION, chunks)
    assert [chunk.source_text for chunk in chunks] == [
        "def process():\n    first = 1",
        "    second = 2",
        "    third = 3",
    ]
    assert [chunk.chunk_type for chunk in chunks] == ["function", "function", "function"]
    assert chunks[0].parent_chunk_id is None
    assert chunks[1].parent_chunk_id == chunks[0].chunk_id
    assert chunks[2].parent_chunk_id == chunks[0].chunk_id
    assert chunks[2].parent_chunk_id != chunks[1].chunk_id
    assert chunks[0].symbol_node_id == chunks[1].symbol_node_id == chunks[2].symbol_node_id
    assert chunks[0].file_node_id == _covered(coverage, "fn.py").file_node_id
    assert report.index.lookup_file("small.py") == original.index.lookup_file("small.py")
    fitted, fitted_chunks = _chunks(coverage, "fn.py", 4)
    assert fitted_chunks == original.index.lookup_file("fn.py")
    assert fitted.index.lookup_file("fn.py")[0].end_line - fitted.index.lookup_file("fn.py")[0].start_line + 1 == 4


def test_unsafe_compound_fragment_stays_intact(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"unsafe.py": UNSAFE})
    original = build_chunks(coverage)
    report, chunks = _chunks(coverage, "unsafe.py", 1)
    assert chunks == original.index.lookup_file("unsafe.py")
    assert report.complete is True
    outer = chunks[0]
    assert outer.end_line - outer.start_line + 1 > 1
    assert "if cond:" in outer.source_text
    assert "a = 1" in outer.source_text
    assert "e = 5" in outer.source_text
    assert "def inner" not in outer.source_text
    assert "f = 6" not in outer.source_text
    _assert_file(UNSAFE, chunks)


def test_indivisible_statement_stays_oversized(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"wide.py": INDIVISIBLE})
    original = build_chunks(coverage)
    _report, chunks = _chunks(coverage, "wide.py", 2)
    assert chunks == original.index.lookup_file("wide.py")
    assert len(chunks) == 1
    assert chunks[0].end_line - chunks[0].start_line + 1 > 2
    assert "1," in chunks[0].source_text
    assert "4," in chunks[0].source_text
    _assert_file(INDIVISIBLE, chunks)


def test_multiline_statement_is_not_sliced(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"multi.py": MULTILINE})
    _report, chunks = _chunks(coverage, "multi.py", 2)
    _assert_file(MULTILINE, chunks)
    assert len(chunks) == 2
    assert chunks[0].end_line - chunks[0].start_line + 1 > 2
    assert "value = (" in chunks[0].source_text
    assert "3," in chunks[0].source_text
    assert chunks[0].source_text.endswith(")")
    assert "other = 4" not in chunks[0].source_text
    assert chunks[1].source_text == "    other = 4"
    assert chunks[1].parent_chunk_id == chunks[0].chunk_id


def test_same_line_statements_stay_together(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"same.py": SAME_LINE})
    _report, chunks = _chunks(coverage, "same.py", 1)
    _assert_file(SAME_LINE, chunks)
    assert [chunk.source_text for chunk in chunks] == [
        "def process():\n    a(); b()",
        "    c()",
    ]
    assert all(
        line.strip() != "a();" and line.strip() != "b()"
        for chunk in chunks
        for line in chunk.source_text.split("\n")
    )


def test_decorated_function_keeps_decorators_on_the_header(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"decorated.py": DECORATED})
    _report, chunks = _chunks(coverage, "decorated.py", 2)
    _assert_file(DECORATED, chunks)
    assert [chunk.source_text for chunk in chunks] == [
        "@decorator\ndef process():\n    first = 1",
        "    second = 2\n    third = 3",
    ]
    assert chunks[0].parent_chunk_id is None
    assert chunks[1].parent_chunk_id == chunks[0].chunk_id
    assert "@decorator" not in chunks[1].source_text
    assert chunks[0].symbol_node_id == chunks[1].symbol_node_id


def test_decorated_method_keeps_decorator_and_class_parent(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"method.py": METHOD})
    _report, chunks = _chunks(coverage, "method.py", 2)
    _assert_file(METHOD, chunks)
    box = [chunk for chunk in chunks if chunk.chunk_type == "class"]
    methods = [chunk for chunk in chunks if chunk.chunk_type == "method"]
    assert len(box) == 1
    assert [chunk.source_text for chunk in methods] == [
        "    @decorator\n    def method(self):\n        first = 1",
        "        second = 2",
    ]
    assert box[0].parent_chunk_id is None
    assert methods[0].parent_chunk_id == box[0].chunk_id
    assert methods[1].parent_chunk_id == methods[0].chunk_id
    assert methods[1].parent_chunk_id != box[0].chunk_id
    assert "@decorator" not in methods[1].source_text
    assert methods[0].symbol_node_id == methods[1].symbol_node_id
    assert methods[0].symbol_node_id != box[0].symbol_node_id
    assert methods[0].file_node_id == box[0].file_node_id == _covered(coverage, "method.py").file_node_id


def test_class_header_splits_into_class_and_class_body(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"class_split.py": CLASS_SPLIT})
    original = build_chunks(coverage).index.lookup_file("class_split.py")
    _report, chunks = _chunks(coverage, "class_split.py", 1)
    _assert_file(CLASS_SPLIT, chunks)
    assert [chunk.chunk_type for chunk in chunks] == [
        "class",
        "class_body",
        "class_body",
        "method",
    ]
    assert [chunk.source_text for chunk in chunks] == [
        "class Box:\n    first = 1",
        "    second = 2",
        "    third = 3",
        "\n    def method(self):\n        return 1",
    ]
    header = chunks[0]
    assert header.parent_chunk_id is None
    assert chunks[1].parent_chunk_id == header.chunk_id
    assert chunks[2].parent_chunk_id == header.chunk_id
    assert chunks[2].parent_chunk_id != chunks[1].chunk_id
    assert chunks[3].parent_chunk_id == header.chunk_id
    assert chunks[3].parent_chunk_id != chunks[1].chunk_id
    assert {chunk.symbol_node_id for chunk in chunks[:3]} == {original[0].symbol_node_id}
    assert chunks[1].qualname == chunks[2].qualname == header.qualname == "Box"
    assert header.chunk_id != original[0].chunk_id


def test_class_body_pieces_parent_to_the_class_header(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"body.py": CLASS_BODY})
    _report, chunks = _chunks(coverage, "body.py", 2)
    _assert_file(CLASS_BODY, chunks)
    header = [chunk for chunk in chunks if chunk.chunk_type == "class"]
    bodies = [chunk for chunk in chunks if chunk.chunk_type == "class_body"]
    methods = [chunk for chunk in chunks if chunk.chunk_type == "method"]
    assert len(header) == 1
    assert [chunk.source_text for chunk in bodies] == [
        "\n    alpha = 1",
        "    beta = 2\n    gamma = 3",
    ]
    assert header[0].parent_chunk_id is None
    assert [chunk.parent_chunk_id for chunk in bodies] == [header[0].chunk_id, header[0].chunk_id]
    assert bodies[1].parent_chunk_id != bodies[0].chunk_id
    assert [chunk.parent_chunk_id for chunk in methods] == [header[0].chunk_id, header[0].chunk_id]
    assert all("def first" not in chunk.source_text and "def second" not in chunk.source_text for chunk in bodies)
    assert bodies[0].symbol_node_id == header[0].symbol_node_id
    assert "alpha = 1" in bodies[0].source_text
    assert "beta = 2" not in bodies[0].source_text


def test_class_and_method_split_in_the_same_file(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"both.py": CLASS_AND_METHOD})
    _report, chunks = _chunks(coverage, "both.py", 1)
    _assert_file(CLASS_AND_METHOD, chunks)
    assert [chunk.source_text for chunk in chunks] == [
        "class Box:\n    first = 1",
        "    second = 2",
        "    third = 3",
        "\n    def method(self):\n        alpha = 1",
        "        beta = 2",
        "        gamma = 3",
    ]
    headers = [
        chunk for chunk in chunks
        if chunk.chunk_type == "class" and chunk.source_text.startswith("class Box:")
    ]
    assert len(headers) == 1
    header = headers[0]
    assert header.parent_chunk_id is None
    bodies = [chunk for chunk in chunks if chunk.chunk_type == "class_body"]
    methods = [chunk for chunk in chunks if chunk.chunk_type == "method"]
    assert len(bodies) >= 1
    assert len(methods) >= 3
    assert [chunk.parent_chunk_id for chunk in bodies] == [header.chunk_id] * len(bodies)
    assert methods[0].parent_chunk_id == header.chunk_id
    assert [chunk.parent_chunk_id for chunk in methods[1:]] == [methods[0].chunk_id] * (len(methods) - 1)
    for previous, continuation in zip(methods[1:], methods[2:]):
        assert continuation.parent_chunk_id != previous.chunk_id
    assert len({chunk.symbol_node_id for chunk in methods}) == 1
    assert methods[0].symbol_node_id is not None
    assert len({chunk.symbol_node_id for chunk in [header, *bodies]}) == 1
    assert header.symbol_node_id is not None
    assert header.symbol_node_id != methods[0].symbol_node_id
    assert {chunk.qualname for chunk in [header, *bodies]} == {"Box"}
    assert {chunk.qualname for chunk in methods} == {"Box.method"}


def test_nested_functions_split_without_duplicating_text(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"nested.py": NESTED})
    _report, chunks = _chunks(coverage, "nested.py", 1)
    _assert_file(NESTED, chunks)
    assert [chunk.source_text for chunk in chunks] == [
        "def outer():\n    first = 1",
        "    second = 2",
        "    def inner():\n        left = 1",
        "        right = 2",
        "        return left",
        "    third = 3",
        "    fourth = 4",
    ]
    outer = [chunk for chunk in chunks if chunk.qualname == "outer"]
    inner = [chunk for chunk in chunks if chunk.qualname == "outer.<locals>.inner"]
    assert [chunk.parent_chunk_id for chunk in outer[1:]] == [outer[0].chunk_id, outer[0].chunk_id, outer[0].chunk_id]
    assert outer[0].parent_chunk_id is None
    assert inner[0].parent_chunk_id == outer[0].chunk_id
    assert [chunk.parent_chunk_id for chunk in inner[1:]] == [inner[0].chunk_id, inner[0].chunk_id]
    assert all(chunk.symbol_node_id == outer[0].symbol_node_id for chunk in outer)
    assert all(chunk.symbol_node_id is None for chunk in inner)
    assert all("def inner" not in chunk.source_text and "left = 1" not in chunk.source_text for chunk in outer)
    assert all("first = 1" not in chunk.source_text and "third = 3" not in chunk.source_text for chunk in inner)


def test_nested_class_parents_stay_with_headers(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"nested_class.py": NESTED_CLASS})
    _report, chunks = _chunks(coverage, "nested_class.py", 1)
    _assert_file(NESTED_CLASS, chunks)
    outer = [chunk for chunk in chunks if chunk.qualname == "outer"]
    inner = [chunk for chunk in chunks if chunk.chunk_type == "class"]
    method = [chunk for chunk in chunks if chunk.chunk_type == "method"]
    assert len(inner) == 1
    assert len(method) == 1
    assert inner[0].parent_chunk_id == outer[0].chunk_id
    assert inner[0].parent_chunk_id != outer[1].chunk_id
    assert method[0].parent_chunk_id == inner[0].chunk_id
    assert method[0].parent_chunk_id != outer[0].chunk_id
    assert [chunk.parent_chunk_id for chunk in outer[1:]] == [outer[0].chunk_id] * (len(outer) - 1)
    assert "class Inner" not in outer[0].source_text
    assert "return 1" not in inner[0].source_text
    assert all(chunk.symbol_node_id is None for chunk in inner + method)
    assert outer[0].symbol_node_id is not None


def test_module_file_regions_split_without_parents(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"gap.py": GAP})
    _report, chunks = _chunks(coverage, "gap.py", 2)
    _assert_file(GAP, chunks)
    regions = [chunk for chunk in chunks if chunk.chunk_type == "file_region"]
    functions = [chunk for chunk in chunks if chunk.chunk_type == "function"]
    assert [chunk.source_text for chunk in regions] == [
        "import os\nimport sys",
        "VALUE = 1\nOTHER = 2",
    ]
    assert all(
        chunk.parent_chunk_id is None
        and chunk.symbol_node_id is None
        and chunk.qualname is None
        and chunk.name is None
        for chunk in regions
    )
    assert len(functions) == 1
    assert functions[0].parent_chunk_id is None
    assert functions[0].end_line - functions[0].start_line + 1 > 2
    assert functions[0].source_text.startswith("\ndef anchor()")
    assert "import os" not in functions[0].source_text


def test_compound_statement_stays_in_one_piece(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"flow.py": COMPOUND})
    _report, chunks = _chunks(coverage, "flow.py", 2)
    _assert_file(COMPOUND, chunks)
    assert len(chunks) == 2
    assert chunks[0].end_line - chunks[0].start_line + 1 > 2
    assert "if items:" in chunks[0].source_text
    assert "left = 1" in chunks[0].source_text
    assert "else:" in chunks[0].source_text
    assert "other = 3" in chunks[0].source_text
    assert "tail = 4" not in chunks[0].source_text
    assert chunks[1].source_text == "    tail = 4\n    done = 5"
    assert chunks[1].parent_chunk_id == chunks[0].chunk_id


def test_comments_and_blank_lines_keep_their_statement(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"comments.py": COMMENTS})
    _report, chunks = _chunks(coverage, "comments.py", 3)
    _assert_file(COMMENTS, chunks)
    assert [chunk.source_text for chunk in chunks] == [
        "def process():\n    first = 1",
        "\n    # kept with second\n    second = 2\n# done",
    ]
    assert "# kept with second" not in chunks[0].source_text
    assert "# done" not in chunks[0].source_text
    assert chunks[1].parent_chunk_id == chunks[0].chunk_id


def test_empty_newline_and_comment_only_files(tmp_path):
    comment = "# one\n# two\n# three\n"
    _report, coverage = _coverage(
        tmp_path,
        **{"empty.py": "", "newline.py": "\n", "comments.py": comment, "fn.py": FUNCTION},
    )
    original = build_chunks(coverage)
    split = split_oversized_chunks(coverage, max_chunk_lines=2)
    assert split.index.lookup_file("empty.py") == ()
    assert split.index.lookup_file("newline.py") == original.index.lookup_file("newline.py")
    assert split.index.lookup_file("comments.py") == original.index.lookup_file("comments.py")
    comments = split.index.lookup_file("comments.py")
    assert len(comments) == 1
    assert comments[0].chunk_type == "file_region"
    assert comments[0].end_line - comments[0].start_line + 1 > 2
    assert comments[0].parent_chunk_id is None
    _assert_file("", ())
    _assert_file("\n", split.index.lookup_file("newline.py"))
    _assert_file(comment, comments)
    assert split.index.lookup_file("newline.py")[0].source_text == ""
    assert len(split.index.lookup_file("fn.py")) > 1


def test_budget_that_fits_matches_build_chunks(tmp_path):
    _write(tmp_path, "fn.py", FUNCTION)
    _write(tmp_path, "empty.py", "")
    _write(tmp_path, "newline.py", "\n")
    _write(tmp_path, "notes.md", "# title\n")
    _write(tmp_path, "bad.py", "def (\n")
    report = inspect_repository(str(tmp_path), retain_source=True)
    symbols = build_symbol_index(report.results)
    graph = build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )
    coverage = build_coverage(report, graph)
    files = coverage.files
    split = split_oversized_chunks(coverage, max_chunk_lines=10000)
    assert split == build_chunks(coverage)
    assert coverage.files is files


def test_omitted_budget_matches_max_chunk_lines_100(tmp_path):
    body = "\n".join(f"    value_{index} = {index}" for index in range(120))
    source = f"def process():\n{body}\n"
    _report, coverage = _coverage(tmp_path, **{"tall.py": source, "small.py": SMALL})
    omitted = split_oversized_chunks(coverage)
    explicit = split_oversized_chunks(coverage, max_chunk_lines=100)
    assert omitted == explicit
    chunks = omitted.index.lookup_file("tall.py")
    assert len(chunks) > 1
    assert chunks != split_oversized_chunks(coverage, max_chunk_lines=101).index.lookup_file("tall.py")
    _assert_file(source, chunks)
    _assert_file(SMALL, omitted.index.lookup_file("small.py"))


def test_missing_and_invalid_source_digest_isolate_the_file():
    good = _hand_file("good.py", "anchor = 1", chunk_source_sha256("anchor = 1"))
    missing = _hand_file("missing.py", "value = 1", None)
    invalid = _hand_file("invalid.py", "value = 2", "0" * 64)
    typed = _hand_file("typed.py", "value = 3", 5)
    coverage = CoverageIndex(
        files=(missing, good, invalid, typed),
        uncovered=(UncoveredFile("notes.md", "not_python"),),
        complete=False,
        graph_linked=False,
    )
    built = build_chunks(coverage)
    split = split_oversized_chunks(coverage, max_chunk_lines=1)
    assert built.index.lookup_file("missing.py")
    assert built.index.lookup_file("invalid.py")
    assert split.failures == (
        ChunkBuildFailure("notes.md", "not_python"),
        ChunkBuildFailure("missing.py", "missing_source_sha256"),
        ChunkBuildFailure("invalid.py", "source_sha256_mismatch"),
        ChunkBuildFailure("typed.py", "missing_source_sha256"),
    )
    assert [chunk.file_path for chunk in split.index.chunks] == ["good.py"]
    assert split.index.lookup_file("good.py")[0].source_text == "anchor = 1"
    assert split.complete is False


def test_incorrect_reconstructed_source_drops_the_file():
    bad = _hand_file("bad.py", "a\n", chunk_source_sha256("a\n"))
    good = _hand_file("good.py", "anchor = 1", chunk_source_sha256("anchor = 1"))
    coverage = CoverageIndex(
        files=(bad, good),
        uncovered=(),
        complete=True,
        graph_linked=False,
    )
    assert build_chunks(coverage).index.lookup_file("bad.py")
    split = split_oversized_chunks(coverage, max_chunk_lines=2)
    assert split.failures == (ChunkBuildFailure("bad.py", "coverage_incomplete"),)
    assert split.index.lookup_file("bad.py") == ()
    assert split.index.lookup_file("good.py")[0].source_text == "anchor = 1"


def test_syntax_error_in_rebuilt_source_drops_the_file():
    bad = _hand_file("bad.py", "def (", chunk_source_sha256("def ("))
    good = _hand_file("good.py", "anchor = 1", chunk_source_sha256("anchor = 1"))
    coverage = CoverageIndex(
        files=(good, bad),
        uncovered=(),
        complete=True,
        graph_linked=False,
    )
    split = split_oversized_chunks(coverage, max_chunk_lines=1)
    assert split.failures == (ChunkBuildFailure("bad.py", "syntax_error"),)
    assert split.index.lookup_file("bad.py") == ()
    assert len(split.index.lookup_file("good.py")) == 1


def test_invalid_max_chunk_lines_are_rejected_before_coverage():
    empty = CoverageIndex(files=(), uncovered=(), complete=True, graph_linked=False)
    accepted = split_oversized_chunks(empty, max_chunk_lines=1)
    assert accepted.complete is True
    assert accepted.index.chunks == ()
    with pytest.raises(ChunkValidationError, match="max_chunk_lines"):
        split_oversized_chunks(None, max_chunk_lines=0)
    with pytest.raises(ChunkValidationError, match="max_chunk_lines"):
        split_oversized_chunks(None, max_chunk_lines=-3)
    for value in (True, False, "1", 1.5, None):
        with pytest.raises(TypeError, match="max_chunk_lines"):
            split_oversized_chunks(None, max_chunk_lines=value)


def test_parent_ids_follow_recalculated_ordinals(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"ordinal.py": ORDINAL})
    original = build_chunks(coverage).index.lookup_file("ordinal.py")
    _report, chunks = _chunks(coverage, "ordinal.py", 1)
    _assert_file(ORDINAL, chunks)
    assert [chunk.chunk_type for chunk in chunks] == [
        "file_region",
        "file_region",
        "class",
        "method",
    ]
    assert [chunk.source_text for chunk in chunks] == [
        "import a",
        "import b",
        "\nclass Box:",
        "    def method(self):\n        return 1",
    ]
    assert chunks[0].parent_chunk_id is None
    assert chunks[1].parent_chunk_id is None
    box = chunks[2]
    method = chunks[3]
    original_box = [chunk for chunk in original if chunk.chunk_type == "class"][0]
    original_method = [chunk for chunk in original if chunk.chunk_type == "method"][0]
    assert box.start_line == original_box.start_line
    assert box.end_line == original_box.end_line
    assert box.ordinal == original_box.ordinal + 1
    assert method.parent_chunk_id == box.chunk_id
    assert method.parent_chunk_id != original_box.chunk_id
    assert method.chunk_id != original_method.chunk_id
    assert method.ordinal == original_method.ordinal + 1
    assert box.symbol_node_id == original_box.symbol_node_id
    assert method.symbol_node_id == original_method.symbol_node_id


def test_duplicate_chunk_ids_are_rejected(tmp_path):
    _report, coverage = _coverage(tmp_path, **{"fn.py": FUNCTION, "gap.py": GAP})
    split = split_oversized_chunks(coverage, max_chunk_lines=1)
    chunks = split.index.chunks
    assert chunks
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    with pytest.raises(ChunkValidationError, match="duplicate chunk id"):
        ChunkIndex((chunks[0], chunks[0]))


def test_split_is_deterministic(tmp_path):
    _report, coverage = _coverage(
        tmp_path,
        **{
            "fn.py": FUNCTION,
            "nested.py": NESTED,
            "body.py": CLASS_BODY,
            "gap.py": GAP,
            "empty.py": "",
        },
    )
    files = coverage.files
    first = split_oversized_chunks(coverage, max_chunk_lines=1)
    second = split_oversized_chunks(coverage, max_chunk_lines=1)
    assert first == second
    assert coverage.files is files
    assert [chunk.chunk_id for chunk in first.index.chunks] == [
        chunk.chunk_id for chunk in second.index.chunks
    ]
    assert [chunk.parent_chunk_id for chunk in first.index.chunks] == [
        chunk.parent_chunk_id for chunk in second.index.chunks
    ]


def test_failure_isolation_keeps_later_files(monkeypatch):
    good = _hand_file("good.py", "anchor = 1", chunk_source_sha256("anchor = 1"))
    bad_hash = _hand_file("bad_hash.py", "value = 1", "0" * 64)
    bad_lines = _hand_file("bad_lines.py", "a\n", chunk_source_sha256("a\n"))
    bad_syntax = _hand_file("bad_syntax.py", "def (", chunk_source_sha256("def ("))
    broken = _hand_file(
        "broken.py",
        "z = 1",
        chunk_source_sha256("z = 1"),
        regions=(_region("broken.py", "z = 1", kind="nope"),),
    )
    later = _hand_file("later.py", "kept = 1", chunk_source_sha256("kept = 1"))
    coverage = CoverageIndex(
        files=(bad_hash, good, broken, bad_lines, bad_syntax, later),
        uncovered=(
            UncoveredFile("notes.md", "not_python"),
            UncoveredFile("skip.py", "syntax_error"),
        ),
        complete=False,
        graph_linked=False,
    )
    calls = []
    real = suite_statement_atoms

    def _wrapped(source):
        calls.append(source)
        return real(source)

    monkeypatch.setattr("chunks.suite_statement_atoms", _wrapped)
    split = split_oversized_chunks(coverage, max_chunk_lines=1)
    assert split.failures == (
        ChunkBuildFailure("notes.md", "not_python"),
        ChunkBuildFailure("skip.py", "syntax_error"),
        ChunkBuildFailure("broken.py", "unknown_region_kind"),
        ChunkBuildFailure("bad_hash.py", "source_sha256_mismatch"),
        ChunkBuildFailure("bad_lines.py", "coverage_incomplete"),
        ChunkBuildFailure("bad_syntax.py", "syntax_error"),
    )
    assert [chunk.file_path for chunk in split.index.chunks] == ["good.py", "later.py"]
    assert calls == ["anchor = 1", "def (", "kept = 1"]
    assert split.complete is False


def test_split_chunks_rebuild_the_normalized_source(tmp_path):
    sources = {
        "fn.py": FUNCTION,
        "decorated.py": DECORATED,
        "body.py": CLASS_BODY,
        "nested.py": NESTED,
        "gap.py": GAP,
        "flow.py": COMPOUND,
        "comments.py": COMMENTS,
    }
    report, coverage = _coverage(tmp_path, **sources)
    split = split_oversized_chunks(coverage, max_chunk_lines=1)
    assert split.complete is True
    assert split.failures == ()
    for name, source in sources.items():
        chunks = split.index.lookup_file(name)
        _assert_file(source, chunks)
        assert chunk_source_sha256(source) == _covered(coverage, name).source_sha256
        assert len(chunks) > 1
    assert list(report.sources) == [
        sources[item.file_path] for item in coverage.files
    ]


def test_atoms_are_parsed_once_per_accepted_file(tmp_path, monkeypatch):
    report, coverage = _coverage(
        tmp_path,
        **{"empty.py": "", "newline.py": "\n", "fn.py": FUNCTION},
    )
    calls = []
    real = suite_statement_atoms

    def _wrapped(source):
        calls.append(source)
        return real(source)

    monkeypatch.setattr("chunks.suite_statement_atoms", _wrapped)
    split_oversized_chunks(coverage, max_chunk_lines=1)
    assert calls == list(report.sources)
    assert len(calls) == len(coverage.files)
