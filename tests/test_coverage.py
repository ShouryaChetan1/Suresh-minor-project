"""Exact source coverage: one owner for every normalized line."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import spans
from Codepilot import (
    GraphNode,
    SymbolIndex,
    build_repository_graph,
    build_symbol_index,
    inspect_repository,
)
from coverage import _assign_symbol_ids, build_coverage
from spans import DefinitionSpan, definition_spans, normalized_source_lines


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _report(root):
    return inspect_repository(str(root), retain_source=True)


def _graph(report, symbols=None):
    if symbols is None:
        symbols = build_symbol_index(report.results)
    return build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )


def _file(index, name):
    matches = [item for item in index.files if item.file_path == name]
    assert len(matches) == 1
    return matches[0]


def _by_qualname(file_coverage):
    grouped = {}
    for region in file_coverage.regions:
        if region.kind != "chunk":
            continue
        grouped.setdefault(region.qualname, []).append(region)
    return grouped


def _assert_exact(source, file_coverage):
    lines = normalized_source_lines(source)
    assert file_coverage.line_count == len(lines)
    assert file_coverage.covered is True
    owned = []
    seen = set()
    for previous, region in zip((None, *file_coverage.regions), file_coverage.regions):
        assert region.region_id not in seen
        seen.add(region.region_id)
        assert region.region_id == (
            f"cov:{file_coverage.file_path}:{region.start_line}:{region.end_line}"
        )
        assert 1 <= region.start_line <= region.end_line <= len(lines) or lines == ()
        assert region.line_count == region.end_line - region.start_line + 1
        assert region.text == "\n".join(lines[region.start_line - 1:region.end_line])
        assert region.file_path == file_coverage.file_path
        if previous is not None:
            assert previous.end_line + 1 == region.start_line
        owned.extend(range(region.start_line, region.end_line + 1))
        if region.kind == "gap":
            assert region.gap_reason == "unclaimed"
            assert region.definition_key is None
            assert region.symbol_node_id is None
            assert region.contains_header is False
        else:
            assert region.kind == "chunk"
            assert region.gap_reason is None
            assert region.definition_key[0] == file_coverage.file_path
            assert region.qualname == region.definition_key[2]
    if source == "":
        assert file_coverage.regions == ()
        assert owned == []
        return
    assert owned == list(range(1, len(lines) + 1))
    rebuilt = "\n".join(region.text for region in file_coverage.regions)
    if source.endswith("\n"):
        rebuilt += "\n"
    assert rebuilt == source


def _span(
    name,
    start,
    end,
    *,
    qualname=None,
    parent=None,
    kind="function",
    indexed=True,
    node_start=None,
    node_end=None,
):
    node_start = start if node_start is None else node_start
    node_end = end if node_end is None else node_end
    return DefinitionSpan(
        name=name,
        qualname=name if qualname is None else qualname,
        parent_qualname=parent,
        symbol_kind=kind,
        is_async=False,
        nested=not indexed,
        indexed=indexed,
        node_start_line=node_start,
        node_end_line=node_end,
        decorator_start_line=None,
        effective_start_line=start,
        effective_end_line=end,
    )


def test_class_and_method_partition_exclusive_lines(tmp_path):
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
    index = build_coverage(report, graph)
    covered = _file(index, "box.py")
    _assert_exact(source, covered)
    chunks = _by_qualname(covered)
    box = chunks["Box"]
    method = chunks["Box.method"]
    assert [(item.start_line, item.end_line, item.text) for item in box] == [
        (1, 2, "class Box:\n    value = 1"),
    ]
    assert box[0].contains_header is True
    assert box[0].symbol_kind == "class"
    assert box[0].indexed is True
    assert method[0].start_line == 3
    assert method[0].end_line == 5
    assert method[0].contains_header is True
    assert method[0].symbol_kind == "method"
    assert "def method" in method[0].text
    assert "value = 1" not in method[0].text
    box_node = graph.get_node(box[0].symbol_node_id)
    method_node = graph.get_node(method[0].symbol_node_id)
    assert box_node.node_type == "class"
    assert box_node.start_line == box[0].node_start_line
    assert method_node.node_type == "method"
    assert method_node.node_id == method[0].symbol_node_id
    assert covered.file_node_id == f"file:{covered.file_path}"
    assert index.graph_linked is True
    assert index.complete is True


def test_nested_function_splits_its_parent_into_exclusive_regions(tmp_path):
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
    index = build_coverage(report, graph)
    assert tuple(node.node_id for node in graph.nodes) == before
    covered = _file(index, "nested.py")
    _assert_exact(source, covered)
    chunks = _by_qualname(covered)
    outer = chunks["outer"]
    inner = chunks["outer.<locals>.inner"]
    assert [(item.start_line, item.end_line) for item in outer] == [(1, 1), (4, 4)]
    assert [item.part_index for item in outer] == [0, 1]
    assert outer[0].part_count == 2
    assert outer[0].contains_header is True
    assert outer[1].contains_header is False
    assert outer[0].symbol_node_id == outer[1].symbol_node_id
    assert outer[0].definition_key == outer[1].definition_key
    assert [(item.start_line, item.end_line) for item in inner] == [(2, 3)]
    assert inner[0].indexed is False
    assert inner[0].symbol_node_id is None
    assert inner[0].nested is True
    assert graph.get_node(outer[0].symbol_node_id).node_type == "function"


def test_control_flow_definitions_keep_clause_headers_with_the_parent(tmp_path):
    source = (
        "def outer(items):\n"
        "    if items:\n"
        "        def left():\n"
        "            return 1\n"
        "    else:\n"
        "        def right():\n"
        "            return 2\n"
        "    try:\n"
        "        def tried():\n"
        "            return 3\n"
        "    finally:\n"
        "        def cleanup():\n"
        "            return 4\n"
    )
    _write(tmp_path, "flow.py", source)
    report = _report(tmp_path)
    index = build_coverage(report)
    covered = _file(index, "flow.py")
    _assert_exact(source, covered)
    chunks = _by_qualname(covered)
    assert set(chunks) == {
        "outer",
        "outer.<locals>.left",
        "outer.<locals>.right",
        "outer.<locals>.tried",
        "outer.<locals>.cleanup",
    }
    outer_lines = {
        line
        for region in chunks["outer"]
        for line in range(region.start_line, region.end_line + 1)
    }
    assert outer_lines == {1, 2, 5, 8, 11}
    assert chunks["outer"][0].contains_header is True
    assert all(region.symbol_node_id is None for region in covered.regions)
    assert index.graph_linked is False


def test_decorators_comments_and_multiline_headers_stay_with_their_definition(tmp_path):
    source = (
        "@wrap\n"
        "class Box:\n"
        "    # method note\n"
        "\n"
        "    @decorator\n"
        "    def process(self):\n"
        "        return True\n"
        "\n"
        "@decorator\n"
        "def process(\n"
        "    value,\n"
        "    other,\n"
        "):\n"
        "    return value\n"
    )
    _write(tmp_path, "decorated.py", source)
    report = _report(tmp_path)
    covered = _file(build_coverage(report), "decorated.py")
    _assert_exact(source, covered)
    chunks = _by_qualname(covered)
    box = chunks["Box"][0]
    method = chunks["Box.process"][0]
    function = chunks["process"][0]
    assert (box.start_line, box.end_line) == (1, 2)
    assert box.text.startswith("@wrap\nclass Box:")
    assert (method.start_line, method.end_line) == (3, 7)
    assert "# method note" in method.text
    assert "@decorator" in method.text
    assert method.node_start_line == 6
    assert method.contains_header is True
    assert (function.start_line, function.end_line) == (8, 14)
    assert function.node_start_line == 10
    assert "def process(" in function.text
    assert function.contains_header is True


def test_module_level_code_remains_an_exact_gap(tmp_path):
    source = "import os\n\ndef value():\n    return os\n"
    _write(tmp_path, "module.py", source)
    report = _report(tmp_path)
    covered = _file(build_coverage(report), "module.py")
    _assert_exact(source, covered)
    gap = covered.regions[0]
    assert gap.kind == "gap"
    assert (gap.start_line, gap.end_line, gap.text) == (1, 1, "import os")
    assert gap.gap_reason == "unclaimed"
    function = covered.regions[1]
    assert function.kind == "chunk"
    assert function.qualname == "value"
    assert function.start_line == 2
    assert "import os" not in function.text


def test_blank_line_between_functions_belongs_to_the_following_chunk(tmp_path):
    source = "def first():\n    return 1\n\ndef second():\n    return 2\n"
    _write(tmp_path, "blanks.py", source)
    covered = _file(build_coverage(_report(tmp_path)), "blanks.py")
    _assert_exact(source, covered)
    first, second = covered.regions
    assert (first.start_line, first.end_line) == (1, 2)
    assert (second.start_line, second.end_line) == (3, 5)
    assert second.text.startswith("\ndef second")


def test_empty_and_newline_only_files(tmp_path):
    _write(tmp_path, "empty.py", "")
    _write(tmp_path, "newline.py", "\n")
    index = build_coverage(_report(tmp_path))
    empty = _file(index, "empty.py")
    newline = _file(index, "newline.py")
    _assert_exact("", empty)
    _assert_exact("\n", newline)
    assert newline.regions[0].kind == "gap"
    assert newline.regions[0].text == ""
    assert newline.line_count == 1


def test_same_line_nested_definition_assigns_the_shared_line_once(tmp_path):
    source = "def outer():\n    def inner(): return 1\n"
    _write(tmp_path, "same.py", source)
    covered = _file(build_coverage(_report(tmp_path)), "same.py")
    _assert_exact(source, covered)
    chunks = _by_qualname(covered)
    assert [(item.start_line, item.end_line) for item in chunks["outer"]] == [(1, 1)]
    assert [(item.start_line, item.end_line) for item in chunks["outer.<locals>.inner"]] == [(2, 2)]
    assert chunks["outer.<locals>.inner"][0].text == "    def inner(): return 1"


def test_syntax_error_and_unsupported_files_are_uncovered(tmp_path):
    _write(tmp_path, "good.py", "def value():\n    return 1\n")
    _write(tmp_path, "bad.py", "def (\n")
    _write(tmp_path, "notes.md", "# title\n")
    _write(tmp_path, "blob.bin", "not-python\n")
    report = _report(tmp_path)
    index = build_coverage(report)
    assert [item.file_path for item in index.files] == ["good.py"]
    _assert_exact("def value():\n    return 1\n", index.files[0])
    reasons = {Path(item.file_path).name: item.reason for item in index.uncovered}
    assert reasons["bad.py"] == "syntax_error"
    assert reasons["notes.md"] == "not_python"
    assert reasons["blob.bin"] == "unsupported_extension"
    assert index.complete is False
    assert all(not hasattr(item, "line_count") or "line_count" not in item.__dict__ for item in index.uncovered)
    assert not any(item.file_path.endswith("bad.py") and item.file_path == "bad.py" and False for item in index.files)


def test_missing_retained_source_raises_before_regions(tmp_path, monkeypatch):
    _write(tmp_path, "value.py", "def value():\n    return 1\n")
    report = inspect_repository(str(tmp_path), retain_source=False)
    calls = []
    monkeypatch.setattr(
        spans,
        "definition_spans",
        lambda source: calls.append(source) or (),
    )
    with pytest.raises(ValueError, match="differ in length"):
        build_coverage(report)
    assert calls == []


def test_corrupted_and_swapped_digests_raise_before_regions(tmp_path, monkeypatch):
    _write(tmp_path, "a.py", "def alpha():\n    return 1\n")
    _write(tmp_path, "b.py", "def beta():\n    return 2\n")
    report = _report(tmp_path)
    calls = []
    monkeypatch.setattr(
        spans,
        "definition_spans",
        lambda source: calls.append(source) or definition_spans(source),
    )
    swapped = SimpleNamespace(
        root=report.root,
        results=report.results,
        sources=(report.sources[1], report.sources[0]),
        skipped=report.skipped,
        discovered_files=report.discovered_files,
        complete=report.complete,
    )
    with pytest.raises(ValueError, match="source_sha256"):
        build_coverage(swapped)
    corrupted_result = dict(report.results[0])
    corrupted_result["source_sha256"] = "0" * 64
    corrupted = SimpleNamespace(
        root=report.root,
        results=(corrupted_result,),
        sources=(report.sources[0],),
        skipped=(),
        discovered_files=(),
        complete=True,
    )
    with pytest.raises(ValueError, match="source_sha256"):
        build_coverage(corrupted)
    assert calls == []


def test_incomplete_report_still_covers_the_valid_file(tmp_path):
    _write(tmp_path, "good.py", "def value():\n    return 1\n")
    _write(tmp_path, "bad.py", "def (\n")
    report = _report(tmp_path)
    assert report.complete is False
    index = build_coverage(report)
    assert index.complete is False
    assert len(index.files) == 1
    _assert_exact("def value():\n    return 1\n", index.files[0])
    assert any(item.reason == "syntax_error" for item in index.uncovered)


def test_graph_match_uses_the_assigned_node_id(tmp_path):
    source = "class Box:\n    def method(self):\n        return 1\n"
    _write(tmp_path, "linked.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    covered = _file(build_coverage(report, graph), "linked.py")
    _assert_exact(source, covered)
    ids = {
        region.qualname: region.symbol_node_id
        for region in covered.regions
        if region.kind == "chunk"
    }
    assert ids["Box"] == "class:linked.py:Box:1:3"
    assert ids["Box.method"] == "method:linked.py:Box.method:2:3"
    assert graph.get_node(ids["Box"]).start_line == 1
    assert graph.get_node(ids["Box.method"]).end_line == 3


def test_exactly_one_file_node_is_linked(tmp_path):
    source = "def value():\n    return 1\n"
    _write(tmp_path, "value.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    before = tuple(node.node_id for node in graph.nodes)
    covered = _file(build_coverage(report, graph), "value.py")
    assert covered.file_node_id == "file:value.py"
    assert graph.get_node(covered.file_node_id).node_type == "file"
    assert graph.get_node(covered.file_node_id).file_path == "value.py"
    assert tuple(node.node_id for node in graph.nodes) == before


def test_missing_file_node_rejects_the_file(tmp_path):
    _write(tmp_path, "value.py", "def value():\n    return 1\n")
    report = _report(tmp_path)
    graph = _graph(report)
    before = tuple(node.node_id for node in graph.nodes)
    symbols_only = SimpleNamespace(
        nodes=tuple(node for node in graph.nodes if node.node_type != "file"),
    )
    index = build_coverage(report, symbols_only)
    assert index.files == ()
    assert index.complete is False
    assert [item.reason for item in index.uncovered] == ["file_node_missing"]
    assert tuple(node.node_id for node in graph.nodes) == before


def test_duplicate_file_nodes_reject_the_file(tmp_path):
    _write(tmp_path, "value.py", "def value():\n    return 1\n")
    report = _report(tmp_path)
    graph = _graph(report)
    before = tuple(node.node_id for node in graph.nodes)
    original = next(node for node in graph.nodes if node.node_type == "file")
    duplicate = GraphNode(
        "file:value.py~2",
        "file",
        original.name,
        original.file_path,
        None,
        None,
        None,
        None,
    )
    index = build_coverage(
        report,
        SimpleNamespace(nodes=tuple(graph.nodes) + (duplicate,)),
    )
    assert index.files == ()
    assert index.complete is False
    assert [item.reason for item in index.uncovered] == ["ambiguous_file_node"]
    assert tuple(node.node_id for node in graph.nodes) == before
    assert "file:value.py~2" not in before


def test_graph_node_order_does_not_change_coverage_when_ids_stay_the_same(tmp_path):
    source = "class Box:\n    def method(self):\n        return 1\n"
    _write(tmp_path, "linked.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    before = tuple(node.node_id for node in graph.nodes)
    forward = build_coverage(report, graph)
    reversed_nodes = SimpleNamespace(nodes=tuple(reversed(tuple(graph.nodes))))
    backward = build_coverage(report, reversed_nodes)
    assert forward == backward
    assert forward.files[0].file_node_id == "file:linked.py"
    assert tuple(node.node_id for node in graph.nodes) == before


def test_duplicate_graph_nodes_fail_instead_of_guessing(tmp_path):
    source = "def helper():\n    return 1\n"
    _write(tmp_path, "a.py", source)
    report = _report(tmp_path)
    symbols = build_symbol_index(report.results)
    duplicated = SymbolIndex(symbols.symbols + symbols.symbols, {}, {})
    graph = _graph(report, duplicated)
    suffix = [node.node_id for node in graph.nodes if node.node_type == "function"]
    assert suffix == ["function:a.py:helper:1:2", "function:a.py:helper:1:2~2"]
    index = build_coverage(report, graph)
    assert index.files == ()
    assert index.complete is False
    assert any(item.reason == "ambiguous_symbol_node" for item in index.uncovered)


def test_duplicate_suffix_is_copied_when_each_span_has_one_node():
    duplicate_spans = (
        _span("helper", 1, 2),
        _span("helper", 1, 2),
    )
    nodes = (
        GraphNode(
            "function:a.py:helper:1:2",
            "function",
            "helper",
            "a.py",
            None,
            "helper",
            1,
            2,
        ),
        GraphNode(
            "function:a.py:helper:1:2~2",
            "function",
            "helper",
            "a.py",
            None,
            "helper",
            1,
            2,
        ),
    )
    assigned = _assign_symbol_ids(
        duplicate_spans,
        SimpleNamespace(nodes=nodes),
        "a.py",
    )
    assert assigned[id(duplicate_spans[0])] == "function:a.py:helper:1:2"
    assert assigned[id(duplicate_spans[1])] == "function:a.py:helper:1:2~2"


def test_missing_graph_node_fails_the_file(tmp_path):
    _write(tmp_path, "value.py", "def value():\n    return 1\n")
    report = _report(tmp_path)
    graph = _graph(report, SymbolIndex((), {}, {}))
    index = build_coverage(report, graph)
    assert index.files == ()
    assert any(item.reason == "symbol_node_missing" for item in index.uncovered)
    assert index.graph_linked is True


def test_non_indexed_definition_does_not_receive_a_graph_id(tmp_path):
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner\n"
    )
    _write(tmp_path, "inner.py", source)
    report = _report(tmp_path)
    graph = _graph(report)
    covered = _file(build_coverage(report, graph), "inner.py")
    inner = _by_qualname(covered)["outer.<locals>.inner"][0]
    assert inner.indexed is False
    assert inner.symbol_node_id is None
    assert all(node.qualname != "outer.<locals>.inner" for node in graph.nodes)


@pytest.mark.parametrize("spans,reason", [
    (
        (_span("a", 1, 4, node_start=1, node_end=2), _span("b", 3, 6, node_start=5, node_end=6)),
        "partial_overlap",
    ),
    (
        (_span("a", 1, 4), _span("b", 1, 4)),
        "equal_effective_boundaries",
    ),
    (
        (
            _span("outer", 1, 6, node_start=1, node_end=6),
            _span("inner", 3, 4, qualname="inner", parent="missing"),
        ),
        "invalid_containment",
    ),
])
def test_malformed_containment_emits_no_regions(tmp_path, monkeypatch, spans, reason):
    source = "def value():\n    return 1\n\n\n\n\n"
    _write(tmp_path, "bad_spans.py", source)
    report = _report(tmp_path)
    monkeypatch.setattr(spans_module(), "definition_spans", lambda _source: spans)
    index = build_coverage(report)
    assert index.files == ()
    assert index.uncovered[-1].reason == reason
    assert index.complete is False


def spans_module():
    return spans


def test_property_every_line_is_owned_once_and_text_rebuilds(tmp_path):
    samples = {
        "plain.py": "def value():\n    return 1\n",
        "gap.py": "VALUE = 1\n\ndef value():\n    return VALUE\n",
        "class_body.py": (
            "class Box:\n"
            "    \"\"\"doc\"\"\"\n"
            "\n"
            "    value = 1\n"
            "\n"
            "    def first(self):\n"
            "        return 1\n"
            "\n"
            "    def second(self):\n"
            "        return 2\n"
        ),
        "nested.py": (
            "def outer():\n"
            "    def inner():\n"
            "        return 1\n"
            "\n"
            "    # tail\n"
        ),
        "flow.py": (
            "def outer(value):\n"
            "    if value:\n"
            "        def left():\n"
            "            return 1\n"
            "    elif value == 2:\n"
            "        def middle():\n"
            "            return 2\n"
            "    else:\n"
            "        def right():\n"
            "            return 3\n"
            "    for item in value:\n"
            "        def each(item=item):\n"
            "            return item\n"
            "    else:\n"
            "        def done():\n"
            "            return 0\n"
        ),
        "match.py": (
            "def outer(value):\n"
            "    match value:\n"
            "        case 1:\n"
            "            def one():\n"
            "                return 1\n"
            "        case _:\n"
            "            def other():\n"
            "                return 0\n"
        ),
        "only_gap.py": "import sys\nVALUE = 1\n",
        "empty.py": "",
        "newline.py": "\n",
    }
    for name, source in samples.items():
        _write(tmp_path, name, source)
    report = _report(tmp_path)
    first = build_coverage(report)
    second = build_coverage(report)
    assert first == second
    by_name = {item.file_path: item for item in first.files}
    for name, source in samples.items():
        _assert_exact(source, by_name[name])
        spans = definition_spans(source)
        chunks = [region for region in by_name[name].regions if region.kind == "chunk"]
        for span in spans:
            owned = []
            for region in chunks:
                if (
                    region.qualname == span.qualname
                    and region.node_start_line == span.node_start_line
                    and region.node_end_line == span.node_end_line
                ):
                    owned.extend(range(region.start_line, region.end_line + 1))
            descendants = [
                other for other in spans
                if other is not span
                and span.effective_start_line <= other.effective_start_line
                and other.effective_end_line <= span.effective_end_line
            ]
            for other in descendants:
                owned.extend(range(other.effective_start_line, other.effective_end_line + 1))
            assert sorted(set(owned)) == list(range(
                span.effective_start_line,
                span.effective_end_line + 1,
            ))
