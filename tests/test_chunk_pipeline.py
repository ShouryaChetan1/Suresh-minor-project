"""Repository inspection to chunk report."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chunk_pipeline
from chunk_pipeline import build_chunk_report
from chunks import ChunkValidationError, split_oversized_chunks
from coverage import build_coverage
from Codepilot import (
    build_repository_graph,
    build_symbol_index,
    inspect_repository,
)


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _report(root, *, retain_source=True):
    return inspect_repository(str(root), retain_source=retain_source)


def _manual(report, max_chunk_lines=100):
    symbols = build_symbol_index(report.results)
    graph = build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )
    coverage = build_coverage(report, graph)
    report_chunks = split_oversized_chunks(
        coverage,
        max_chunk_lines=max_chunk_lines,
    )
    return coverage, report_chunks


def test_normal_python_repository(tmp_path):
    _write(tmp_path, "value.py", "def value():\n    return 1\n")
    report = _report(tmp_path)
    built = build_chunk_report(report)
    chunks = built.index.lookup_file("value.py")
    assert built.complete is True
    assert built.failures == ()
    assert [chunk.chunk_type for chunk in chunks] == ["function"]
    assert chunks[0].source_text == "def value():\n    return 1"
    assert chunks[0].qualname == "value"


def test_syntax_error_file_is_a_failure_and_valid_file_is_chunked(tmp_path):
    _write(tmp_path, "good.py", "def value():\n    return 1\n")
    _write(tmp_path, "bad.py", "def (\n")
    report = _report(tmp_path)
    built = build_chunk_report(report)
    reasons = {Path(item.file_path).name: item.reason for item in built.failures}
    assert reasons["bad.py"] == "syntax_error"
    assert built.index.lookup_file("bad.py") == ()
    assert built.index.lookup_file("good.py")[0].qualname == "value"
    assert built.complete is False


def test_markdown_file_is_uncovered_and_python_is_chunked(tmp_path):
    _write(tmp_path, "good.py", "def value():\n    return 1\n")
    _write(tmp_path, "notes.md", "# title\n")
    report = _report(tmp_path)
    built = build_chunk_report(report)
    reasons = {Path(item.file_path).name: item.reason for item in built.failures}
    assert reasons["notes.md"] == "not_python"
    assert built.index.lookup_file("good.py")[0].source_text == "def value():\n    return 1"
    assert built.complete is False


def test_graph_file_and_symbol_ids_are_preserved(tmp_path):
    _write(tmp_path, "ids.py", "class Box:\n    def method(self):\n        return 1\n")
    report = _report(tmp_path)
    symbols = build_symbol_index(report.results)
    graph = build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )
    built = build_chunk_report(report)
    chunks = built.index.lookup_file("ids.py")
    assert chunks
    assert {chunk.file_node_id for chunk in chunks} == {"file:ids.py"}
    assert graph.get_node("file:ids.py").node_type == "file"
    classes = [chunk for chunk in chunks if chunk.chunk_type == "class"]
    methods = [chunk for chunk in chunks if chunk.chunk_type == "method"]
    assert len(classes) == 1
    assert len(methods) == 1
    assert graph.get_node(classes[0].symbol_node_id).node_type == "class"
    assert graph.get_node(methods[0].symbol_node_id).node_type == "method"
    assert classes[0].symbol_node_id != methods[0].symbol_node_id


def test_retain_source_false_with_python_files_is_rejected(tmp_path):
    _write(tmp_path, "value.py", "def value():\n    return 1\n")
    report = _report(tmp_path, retain_source=False)
    with pytest.raises(ValueError, match="retained sources and results differ in length"):
        build_chunk_report(report)


def test_empty_repository_without_retained_source_follows_the_builders(tmp_path):
    report = _report(tmp_path, retain_source=False)
    built = build_chunk_report(report)
    coverage, manual = _manual(report)
    assert built == manual
    assert coverage.complete is True
    assert built.complete is True
    assert built.index.chunks == ()
    assert built.failures == ()


def test_integration_matches_the_manual_builder_sequence(tmp_path):
    _write(tmp_path, "value.py", "def value():\n    return 1\n")
    _write(tmp_path, "notes.md", "# title\n")
    report = _report(tmp_path)
    results = copy.deepcopy(report.results)
    sources = report.sources
    built = build_chunk_report(report)
    _coverage, manual = _manual(report)
    assert built == manual
    narrowed = build_chunk_report(report, max_chunk_lines=1)
    _coverage, manual_narrow = _manual(report, max_chunk_lines=1)
    assert narrowed == manual_narrow
    assert report.results == results
    assert report.sources is sources


def test_chunk_complete_differs_from_coverage_complete_for_markdown(tmp_path):
    _write(tmp_path, "good.py", "def value():\n    return 1\n")
    _write(tmp_path, "notes.md", "# title\n")
    report = _report(tmp_path)
    assert report.complete is True
    built = build_chunk_report(report)
    coverage, manual = _manual(report)
    assert built == manual
    assert coverage.complete is True
    assert built.complete is False
    assert any(item.reason == "not_python" for item in built.failures)


def test_invalid_budget_is_rejected_before_builders(tmp_path, monkeypatch):
    _write(tmp_path, "value.py", "x = 1\n")
    report = _report(tmp_path)
    calls = []
    monkeypatch.setattr(
        chunk_pipeline,
        "build_symbol_index",
        lambda results: calls.append(results),
    )
    with pytest.raises(ChunkValidationError, match="max_chunk_lines"):
        build_chunk_report(report, max_chunk_lines=0)
    with pytest.raises(ChunkValidationError, match="max_chunk_lines"):
        build_chunk_report(None, max_chunk_lines=-3)
    for value in (True, False, "100", 1.5, None):
        with pytest.raises(TypeError, match="max_chunk_lines"):
            build_chunk_report(report, max_chunk_lines=value)
    assert calls == []


def test_report_must_be_a_repository_report(monkeypatch):
    calls = []
    monkeypatch.setattr(
        chunk_pipeline,
        "build_symbol_index",
        lambda results: calls.append(results),
    )
    with pytest.raises(TypeError, match="RepositoryReport"):
        build_chunk_report(None)
    with pytest.raises(TypeError, match="RepositoryReport"):
        build_chunk_report(object())
    assert calls == []


def test_builders_are_invoked_in_order(tmp_path, monkeypatch):
    _write(tmp_path, "value.py", "def value():\n    return 1\n")
    report = _report(tmp_path)
    calls = []
    real_symbols = chunk_pipeline.build_symbol_index
    real_graph = chunk_pipeline.build_repository_graph
    real_coverage = chunk_pipeline.build_coverage
    real_split = chunk_pipeline.split_oversized_chunks

    def symbols(results):
        produced = real_symbols(results)
        calls.append(("symbol", results, produced))
        return produced

    def graph(results, symbol_index, *, repository_root):
        produced = real_graph(results, symbol_index, repository_root=repository_root)
        calls.append(("graph", results, symbol_index, repository_root, produced))
        return produced

    def coverage(supplied, supplied_graph):
        produced = real_coverage(supplied, supplied_graph)
        calls.append(("coverage", supplied, supplied_graph, produced))
        return produced

    def split(coverage_index, *, max_chunk_lines):
        calls.append(("split", coverage_index, max_chunk_lines))
        return real_split(coverage_index, max_chunk_lines=max_chunk_lines)

    monkeypatch.setattr(chunk_pipeline, "build_symbol_index", symbols)
    monkeypatch.setattr(chunk_pipeline, "build_repository_graph", graph)
    monkeypatch.setattr(chunk_pipeline, "build_coverage", coverage)
    monkeypatch.setattr(chunk_pipeline, "split_oversized_chunks", split)
    built = build_chunk_report(report, max_chunk_lines=7)
    assert [name for name, *_rest in calls] == ["symbol", "graph", "coverage", "split"]
    assert calls[0][1] is report.results
    assert calls[1][1] is report.results
    assert calls[1][2] is calls[0][2]
    assert calls[1][3] == report.root
    assert calls[2][1] is report
    assert calls[2][2] is calls[1][4]
    assert calls[3][1] is calls[2][3]
    assert calls[3][2] == 7
    assert built == _manual(report, max_chunk_lines=7)[1]
