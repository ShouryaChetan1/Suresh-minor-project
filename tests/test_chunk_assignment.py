"""Semantic assignment of coverage regions to chunks."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chunks import (
    ChunkBuildFailure,
    build_chunks,
    chunk_source_sha256,
    make_chunk_id,
)
from coverage import (
    CoverageIndex,
    FileCoverage,
    SourceRegion,
    UncoveredFile,
    build_coverage,
)
from Codepilot import (
    build_repository_graph,
    build_symbol_index,
    inspect_repository,
)


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _report(root):
    return inspect_repository(str(root), retain_source=True)


def _graph(report):
    symbols = build_symbol_index(report.results)
    return build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )


def _covered(index, name):
    matches = [item for item in index.files if item.file_path == name]
    assert len(matches) == 1
    return matches[0]


def _expected_type(region):
    if region.kind == "gap":
        return "file_region"
    if region.symbol_kind == "function":
        return "function"
    if region.symbol_kind == "method":
        return "method"
    if region.contains_header:
        return "class"
    return "class_body"


def _assert_projected(source, file_coverage, chunks):
    assert tuple(chunk.ordinal for chunk in chunks) == tuple(range(len(chunks)))
    assert len(chunks) == len(file_coverage.regions)
    for region, chunk in zip(file_coverage.regions, chunks):
        assert chunk.chunk_type == _expected_type(region)
        assert chunk.file_path == region.file_path
        assert chunk.source_text == region.text
        assert chunk.source_sha256 == chunk_source_sha256(region.text)
        assert (chunk.start_line, chunk.end_line) == (region.start_line, region.end_line)
        assert chunk.file_node_id == file_coverage.file_node_id
        assert chunk.symbol_node_id == region.symbol_node_id
        assert chunk.name == region.name
        assert chunk.qualname == region.qualname
        assert chunk.module is None
        assert chunk.package is None
        assert chunk.chunk_id == make_chunk_id(
            chunk.chunk_type,
            chunk.file_path,
            chunk.start_line,
            chunk.end_line,
            chunk.ordinal,
        )
    if source == "":
        assert chunks == ()
        return
    rebuilt = "\n".join(chunk.source_text for chunk in chunks)
    if source.endswith("\n"):
        rebuilt += "\n"
    assert rebuilt == source


def _region(**overrides):
    fields = {
        "region_id": "cov:hand.py:1:1",
        "file_path": "hand.py",
        "kind": "chunk",
        "start_line": 1,
        "end_line": 1,
        "text": "x = 1",
        "line_count": 1,
        "definition_key": ("hand.py", "function", "value", 1, 1),
        "part_index": 0,
        "part_count": 1,
        "contains_header": True,
        "name": "value",
        "qualname": "value",
        "parent_qualname": None,
        "symbol_kind": "function",
        "is_async": False,
        "nested": False,
        "indexed": True,
        "node_start_line": 1,
        "node_end_line": 1,
        "symbol_node_id": None,
        "gap_reason": None,
    }
    fields.update(overrides)
    return SourceRegion(**fields)


def _file(path, regions, line_count, file_node_id=None):
    return FileCoverage(
        file_path=path,
        source_sha256="0" * 64,
        line_count=line_count,
        regions=tuple(regions),
        file_node_id=file_node_id,
        covered=True,
    )


def _index(files, uncovered=()):
    return CoverageIndex(
        files=tuple(files),
        uncovered=tuple(uncovered),
        complete=not uncovered,
        graph_linked=False,
    )


def test_linked_function_projects_one_chunk(tmp_path):
    source = "def value():\n    return 1\n"
    _write(tmp_path, "value.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    before_nodes = tuple(graph.nodes)
    before_edges = tuple(graph.edges)
    coverage = build_coverage(report, graph)
    built = build_chunks(coverage)
    covered = _covered(coverage, "value.py")
    chunks = built.index.lookup_file("value.py")
    _assert_projected(source, covered, chunks)
    chunk = chunks[0]
    assert chunk.chunk_type == "function"
    assert chunk.ordinal == 0
    assert chunk.parent_chunk_id is None
    assert chunk.file_node_id == "file:value.py"
    assert chunk.symbol_node_id == "function:value.py:value:1:2"
    assert chunk.source_text == "def value():\n    return 1"
    assert chunk.module is None
    assert chunk.package is None
    assert built.complete is True
    assert built.failures == ()
    assert tuple(graph.nodes) == before_nodes
    assert tuple(graph.edges) == before_edges
    assert graph.get_node(chunk.symbol_node_id).node_type == "function"


def test_graph_none_copies_null_ids_and_keeps_parents(tmp_path):
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner\n"
    )
    _write(tmp_path, "nested.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    linked = build_chunks(build_coverage(report, graph))
    plain_coverage = build_coverage(report)
    assert plain_coverage.graph_linked is False
    plain = build_chunks(plain_coverage)
    assert [chunk.chunk_id for chunk in plain.index.chunks] == [
        chunk.chunk_id for chunk in linked.index.chunks
    ]
    assert [chunk.parent_chunk_id for chunk in plain.index.chunks] == [
        chunk.parent_chunk_id for chunk in linked.index.chunks
    ]
    assert all(
        chunk.file_node_id is None and chunk.symbol_node_id is None
        for chunk in plain.index.chunks
    )
    inner = [
        chunk for chunk in plain.index.lookup_file("nested.py")
        if chunk.qualname == "outer.<locals>.inner"
    ]
    assert len(inner) == 1
    assert inner[0].parent_chunk_id is not None
    assert inner[0].chunk_type == "function"
    _assert_projected(source, plain_coverage.files[0], plain.index.lookup_file("nested.py"))


def test_class_method_parents_to_the_class_header(tmp_path):
    source = (
        "class Box:\n"
        "    value = 1\n"
        "\n"
        "    def method(self):\n"
        "        return value\n"
    )
    _write(tmp_path, "box.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    before_nodes = tuple(node.node_id for node in graph.nodes)
    before_edges = tuple(graph.edges)
    coverage = build_coverage(report, graph)
    built = build_chunks(coverage)
    covered = _covered(coverage, "box.py")
    chunks = built.index.lookup_file("box.py")
    _assert_projected(source, covered, chunks)
    box = [chunk for chunk in chunks if chunk.chunk_type == "class"]
    method = [chunk for chunk in chunks if chunk.chunk_type == "method"]
    assert len(box) == 1
    assert len(method) == 1
    assert box[0].parent_chunk_id is None
    assert method[0].parent_chunk_id == box[0].chunk_id
    assert box[0].symbol_node_id != method[0].symbol_node_id
    assert "value = 1" in box[0].source_text
    assert "value = 1" not in method[0].source_text
    assert graph.get_node(box[0].symbol_node_id).node_type == "class"
    assert graph.get_node(method[0].symbol_node_id).node_type == "method"
    assert tuple(node.node_id for node in graph.nodes) == before_nodes
    assert tuple(graph.edges) == before_edges


def test_class_body_shares_the_class_symbol_and_parents_to_its_header(tmp_path):
    source = (
        "class Box:\n"
        "    def first(self):\n"
        "        return 1\n"
        "\n"
        "    value = 2\n"
        "\n"
        "    def second(self):\n"
        "        return value\n"
    )
    _write(tmp_path, "body.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    coverage = build_coverage(report, graph)
    built = build_chunks(coverage)
    covered = _covered(coverage, "body.py")
    chunks = built.index.lookup_file("body.py")
    _assert_projected(source, covered, chunks)
    header = [chunk for chunk in chunks if chunk.chunk_type == "class"]
    body = [chunk for chunk in chunks if chunk.chunk_type == "class_body"]
    methods = [chunk for chunk in chunks if chunk.chunk_type == "method"]
    assert len(header) == 1
    assert len(body) == 1
    assert len(methods) == 2
    assert "value = 2" in body[0].source_text
    assert "def first" not in body[0].source_text
    assert body[0].symbol_node_id == header[0].symbol_node_id
    assert body[0].qualname == header[0].qualname == "Box"
    assert body[0].parent_chunk_id == header[0].chunk_id
    assert [method.parent_chunk_id for method in methods] == [header[0].chunk_id, header[0].chunk_id]
    assert body[0].chunk_id != header[0].chunk_id
    assert header[0].symbol_node_id == "class:body.py:Box:1:8"


def test_split_function_and_nested_definition_share_or_omit_symbol_ids(tmp_path):
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner\n"
    )
    _write(tmp_path, "nested.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    before = tuple(node.node_id for node in graph.nodes)
    coverage = build_coverage(report, graph)
    built = build_chunks(coverage)
    covered = _covered(coverage, "nested.py")
    chunks = built.index.lookup_file("nested.py")
    _assert_projected(source, covered, chunks)
    assert [chunk.ordinal for chunk in chunks] == [0, 1, 2]
    outer = [chunk for chunk in chunks if chunk.qualname == "outer"]
    inner = [chunk for chunk in chunks if chunk.qualname == "outer.<locals>.inner"]
    assert [(chunk.start_line, chunk.end_line) for chunk in outer] == [(1, 1), (4, 4)]
    assert [(chunk.start_line, chunk.end_line) for chunk in inner] == [(2, 3)]
    assert outer[0].symbol_node_id == outer[1].symbol_node_id
    assert outer[0].symbol_node_id == "function:nested.py:outer:1:4"
    assert outer[0].chunk_id != outer[1].chunk_id
    assert inner[0].symbol_node_id is None
    assert inner[0].name == "inner"
    assert inner[0].file_node_id == "file:nested.py"
    assert inner[0].parent_chunk_id == outer[0].chunk_id
    assert outer[1].parent_chunk_id == outer[0].chunk_id
    assert outer[0].parent_chunk_id is None
    assert outer[1].ordinal == 2
    assert tuple(node.node_id for node in graph.nodes) == before


def test_duplicate_qualnames_resolve_by_node_span(tmp_path):
    source = (
        "def foo():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner\n"
        "\n"
        "def foo():\n"
        "    def inner():\n"
        "        return 2\n"
        "    return inner\n"
    )
    _write(tmp_path, "dup.py", source)
    report = _report(tmp_path)
    coverage = build_coverage(report, _graph(report))
    covered = _covered(coverage, "dup.py")
    built = build_chunks(coverage)
    chunks = built.index.lookup_file("dup.py")
    _assert_projected(source, covered, chunks)
    inners = [
        region for region in covered.regions
        if region.qualname == "foo.<locals>.inner"
    ]
    assert len(inners) == 2
    parents = []
    for region in inners:
        holders = [
            other for other in covered.regions
            if other.contains_header
            and other.qualname == region.parent_qualname
            and other.node_start_line <= region.node_start_line
            and region.node_end_line <= other.node_end_line
        ]
        assert len(holders) == 1
        holder = holders[0]
        parent = built.index.lookup_id(make_chunk_id(
            "function",
            "dup.py",
            holder.start_line,
            holder.end_line,
            covered.regions.index(holder),
        ))
        child = built.index.lookup_id(make_chunk_id(
            "function",
            "dup.py",
            region.start_line,
            region.end_line,
            covered.regions.index(region),
        ))
        assert child.parent_chunk_id == parent.chunk_id
        assert child.symbol_node_id is None
        parents.append(parent.chunk_id)
    assert parents[0] != parents[1]
    assert built.complete is True


def test_nested_class_and_method_keep_null_symbol_ids(tmp_path):
    source = (
        "class Outer:\n"
        "    class Inner:\n"
        "        def method(self):\n"
        "            return 1\n"
    )
    _write(tmp_path, "nested_class.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    before = tuple(node.node_id for node in graph.nodes)
    coverage = build_coverage(report, graph)
    built = build_chunks(coverage)
    covered = _covered(coverage, "nested_class.py")
    chunks = built.index.lookup_file("nested_class.py")
    _assert_projected(source, covered, chunks)
    by_qualname = {chunk.qualname: chunk for chunk in chunks}
    outer = by_qualname["Outer"]
    inner = by_qualname["Outer.Inner"]
    method = by_qualname["Outer.Inner.method"]
    assert outer.chunk_type == "class"
    assert inner.chunk_type == "class"
    assert method.chunk_type == "method"
    assert outer.symbol_node_id == "class:nested_class.py:Outer:1:4"
    assert inner.symbol_node_id is None
    assert method.symbol_node_id is None
    assert inner.parent_chunk_id == outer.chunk_id
    assert method.parent_chunk_id == inner.chunk_id
    assert outer.parent_chunk_id is None
    assert inner.file_node_id == outer.file_node_id == "file:nested_class.py"
    assert all(node.qualname != "Outer.Inner" for node in graph.nodes)
    assert tuple(node.node_id for node in graph.nodes) == before


def test_import_is_a_file_region_and_decorators_stay_on_the_definition(tmp_path):
    source = (
        "import os\n"
        "\n"
        "@decorator\n"
        "def process():\n"
        "    return os\n"
    )
    _write(tmp_path, "decorated.py", source)
    coverage = build_coverage(_report(tmp_path))
    covered = _covered(coverage, "decorated.py")
    built = build_chunks(coverage)
    chunks = built.index.lookup_file("decorated.py")
    _assert_projected(source, covered, chunks)
    regions = [chunk for chunk in chunks if chunk.chunk_type == "file_region"]
    functions = [chunk for chunk in chunks if chunk.chunk_type == "function"]
    assert len(regions) == 1
    assert len(functions) == 1
    assert regions[0].source_text == "import os"
    assert regions[0].symbol_node_id is None
    assert regions[0].parent_chunk_id is None
    assert regions[0].name is None
    assert regions[0].qualname is None
    assert "@decorator" in functions[0].source_text
    assert "@decorator" not in regions[0].source_text
    assert functions[0].parent_chunk_id is None
    assert [chunk.ordinal for chunk in chunks] == [0, 1]


def test_empty_and_newline_only_files(tmp_path):
    _write(tmp_path, "empty.py", "")
    _write(tmp_path, "newline.py", "\n")
    coverage = build_coverage(_report(tmp_path))
    built = build_chunks(coverage)
    empty = _covered(coverage, "empty.py")
    newline = _covered(coverage, "newline.py")
    _assert_projected("", empty, built.index.lookup_file("empty.py"))
    _assert_projected("\n", newline, built.index.lookup_file("newline.py"))
    assert built.index.lookup_file("empty.py") == ()
    blank = built.index.lookup_file("newline.py")
    assert len(blank) == 1
    assert blank[0].chunk_type == "file_region"
    assert blank[0].source_text == ""
    assert blank[0].source_sha256 == chunk_source_sha256("")
    assert (blank[0].start_line, blank[0].end_line, blank[0].ordinal) == (1, 1, 0)
    assert blank[0].parent_chunk_id is None
    assert blank[0].symbol_node_id is None
    assert built.failures == ()
    assert built.complete is True


def test_uncovered_files_are_copied_in_order_and_have_no_chunks(tmp_path):
    _write(tmp_path, "good.py", "def value():\n    return 1\n")
    _write(tmp_path, "bad.py", "def (\n")
    _write(tmp_path, "notes.md", "# title\n")
    report = _report(tmp_path)
    coverage = build_coverage(report)
    built = build_chunks(coverage)
    assert built.failures == tuple(
        ChunkBuildFailure(item.file_path, item.reason)
        for item in coverage.uncovered
    )
    reasons = {Path(item.file_path).name: item.reason for item in built.failures}
    assert reasons["bad.py"] == "syntax_error"
    assert reasons["notes.md"] == "not_python"
    assert built.complete is False
    names = {chunk.file_path for chunk in built.index.chunks}
    assert names == {"good.py"}
    _assert_projected(
        "def value():\n    return 1\n",
        _covered(coverage, "good.py"),
        built.index.lookup_file("good.py"),
    )


def test_failed_file_emits_no_chunks_and_later_files_continue():
    uncovered = (
        UncoveredFile("bad.py", "syntax_error"),
        UncoveredFile("notes.md", "not_python"),
    )
    first = _file("a.py", (_region(
        region_id="cov:a.py:1:1",
        file_path="a.py",
        text="def a():",
        definition_key=("a.py", "function", "a", 1, 1),
        name="a",
        qualname="a",
    ),), 1)
    broken = _file("mid.py", (
        _region(
            region_id="cov:mid.py:1:1",
            file_path="mid.py",
            text="def mid():",
            definition_key=("mid.py", "function", "mid", 1, 2),
            name="mid",
            qualname="mid",
            node_end_line=2,
        ),
        _region(
            region_id="cov:mid.py:2:2",
            file_path="mid.py",
            kind="nope",
            start_line=2,
            end_line=2,
            text="    return 1",
            definition_key=("mid.py", "function", "mid", 1, 2),
            part_index=1,
            part_count=2,
            contains_header=False,
            node_end_line=2,
        ),
    ), 2)
    last = _file("z.py", (_region(
        region_id="cov:z.py:1:1",
        file_path="z.py",
        text="def z():",
        definition_key=("z.py", "function", "z", 1, 1),
        name="z",
        qualname="z",
    ),), 1)
    coverage = _index((first, broken, last), uncovered)
    built = build_chunks(coverage)
    assert built.failures == (
        ChunkBuildFailure("bad.py", "syntax_error"),
        ChunkBuildFailure("notes.md", "not_python"),
        ChunkBuildFailure("mid.py", "unknown_region_kind"),
    )
    assert built.complete is False
    assert built.index.lookup_file("mid.py") == ()
    assert [chunk.file_path for chunk in built.index.chunks] == ["a.py", "z.py"]
    assert built.index.lookup_file("a.py")[0].source_text == "def a():"
    assert built.index.lookup_file("z.py")[0].qualname == "z"


def test_assignment_is_deterministic(tmp_path):
    _write(tmp_path, "empty.py", "")
    _write(tmp_path, "nested.py", "def outer():\n    def inner():\n        return 1\n    return inner\n")
    _write(tmp_path, "box.py", "class Box:\n    def method(self):\n        return 1\n")
    report = _report(tmp_path)
    coverage = build_coverage(report, _graph(report))
    files = coverage.files
    first = build_chunks(coverage)
    second = build_chunks(coverage)
    assert first == second
    assert coverage.files is files
    assert [chunk.chunk_id for chunk in first.index.chunks] == [
        chunk.chunk_id for chunk in second.index.chunks
    ]
    assert first.index.chunks == tuple(
        chunk
        for file_coverage in coverage.files
        for chunk in first.index.lookup_file(file_coverage.file_path)
    )


def test_ambiguous_parent_is_not_guessed():
    child_key = ("dup.py", "function", "foo.<locals>.inner", 3, 4)
    first_key = ("dup.py", "function", "foo", 1, 4)
    second_key = ("dup.py", "function", "foo", 1, 4, "second")
    regions = (
        _region(
            region_id="cov:dup.py:1:1",
            file_path="dup.py",
            text="a",
            definition_key=first_key,
            name="foo",
            qualname="foo",
            node_end_line=4,
            symbol_node_id="function:dup.py:foo:1:4",
        ),
        _region(
            region_id="cov:dup.py:2:2",
            file_path="dup.py",
            start_line=2,
            end_line=2,
            text="b",
            definition_key=second_key,
            name="foo",
            qualname="foo",
            node_start_line=1,
            node_end_line=4,
            symbol_node_id="function:dup.py:foo:1:4~2",
        ),
        _region(
            region_id="cov:dup.py:3:4",
            file_path="dup.py",
            start_line=3,
            end_line=4,
            text="c\nd",
            line_count=2,
            definition_key=child_key,
            name="inner",
            qualname="foo.<locals>.inner",
            parent_qualname="foo",
            node_start_line=3,
            node_end_line=4,
            symbol_node_id=None,
        ),
    )
    neighbor = _file("ok.py", (_region(
        region_id="cov:ok.py:1:1",
        file_path="ok.py",
        text="def ok():",
        definition_key=("ok.py", "function", "ok", 1, 1),
        name="ok",
        qualname="ok",
    ),), 1)
    built = build_chunks(_index((_file("dup.py", regions, 4), neighbor)))
    assert built.failures == (ChunkBuildFailure("dup.py", "ambiguous_parent_chunk"),)
    assert built.index.lookup_file("dup.py") == ()
    assert built.index.lookup_file("ok.py")[0].qualname == "ok"


def test_unresolved_parent_rejects_the_file():
    orphan = _file("orphan.py", (_region(
        region_id="cov:orphan.py:1:1",
        file_path="orphan.py",
        text="def inner():",
        definition_key=("orphan.py", "function", "outer.<locals>.inner", 1, 1),
        name="inner",
        qualname="outer.<locals>.inner",
        parent_qualname="outer",
    ),), 1)
    neighbor = _file("ok.py", (_region(
        region_id="cov:ok.py:1:1",
        file_path="ok.py",
        text="def ok():",
        definition_key=("ok.py", "function", "ok", 1, 1),
        name="ok",
        qualname="ok",
    ),), 1)
    built = build_chunks(_index((orphan, neighbor)))
    assert built.failures == (ChunkBuildFailure("orphan.py", "parent_chunk_unresolved"),)
    assert built.index.lookup_file("orphan.py") == ()
    assert [chunk.file_path for chunk in built.index.chunks] == ["ok.py"]


def test_inconsistent_symbol_node_rejects_the_whole_file():
    key = ("split.py", "function", "value", 1, 2)
    regions = (
        _region(
            region_id="cov:split.py:1:1",
            file_path="split.py",
            text="def value():",
            definition_key=key,
            node_end_line=2,
            symbol_node_id="function:split.py:value:1:2",
        ),
        _region(
            region_id="cov:split.py:2:2",
            file_path="split.py",
            start_line=2,
            end_line=2,
            text="    return 1",
            definition_key=key,
            part_index=1,
            part_count=2,
            contains_header=False,
            node_end_line=2,
            symbol_node_id="function:split.py:value:1:2~2",
        ),
    )
    neighbor = _file("ok.py", (_region(
        region_id="cov:ok.py:1:1",
        file_path="ok.py",
        text="def ok():",
        definition_key=("ok.py", "function", "ok", 1, 1),
        name="ok",
        qualname="ok",
    ),), 1)
    built = build_chunks(_index((_file("split.py", regions, 2), neighbor)))
    assert built.failures == (ChunkBuildFailure("split.py", "inconsistent_symbol_node"),)
    assert built.index.lookup_file("split.py") == ()
    assert built.index.lookup_file("ok.py")[0].source_text == "def ok():"


def test_build_chunks_requires_a_coverage_index():
    with pytest.raises(TypeError, match="CoverageIndex"):
        build_chunks(None)
    with pytest.raises(TypeError, match="CoverageIndex"):
        build_chunks(object())


def test_index_subclass_is_accepted_and_record_subclasses_are_rejected():
    class _Index(CoverageIndex):
        pass

    class _File(FileCoverage):
        pass

    class _Region(SourceRegion):
        pass

    class _Uncovered(UncoveredFile):
        pass

    empty = _Index(files=(), uncovered=(), complete=True, graph_linked=False)
    built = build_chunks(empty)
    assert built.complete is True
    assert built.index.chunks == ()
    assert built.failures == ()

    subclass_file = _File(
        file_path="sub.py",
        source_sha256="0" * 64,
        line_count=0,
        regions=(),
        file_node_id=None,
        covered=True,
    )
    with pytest.raises(TypeError, match="FileCoverage"):
        build_chunks(_index((subclass_file,)))

    borrowed = _region(
        region_id="cov:bad.py:1:1",
        file_path="bad.py",
        text="x = 1",
        definition_key=("bad.py", "function", "value", 1, 1),
    )
    foreign = _Region(**{
        name: getattr(borrowed, name)
        for name in borrowed.__dataclass_fields__
    })
    neighbor = _file("ok.py", (_region(
        region_id="cov:ok.py:1:1",
        file_path="ok.py",
        text="def ok():",
        definition_key=("ok.py", "function", "ok", 1, 1),
        name="ok",
        qualname="ok",
    ),), 1)
    built = build_chunks(_index((_file("bad.py", (foreign,), 1), neighbor)))
    assert built.failures == (ChunkBuildFailure("bad.py", "coverage_incomplete"),)
    assert built.index.lookup_file("bad.py") == ()
    assert built.index.lookup_file("ok.py")[0].qualname == "ok"

    with pytest.raises(TypeError, match="UncoveredFile"):
        build_chunks(_index((), (_Uncovered("skip.py", "syntax_error"),)))
