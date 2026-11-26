"""Repository dependency graph: records, construction, and integrity."""
import copy
import hashlib
import json
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import (
    AnalysisResults,
    CallResolutionIndex,
    EvidenceReference,
    ExternalDependency,
    GraphConstructionError,
    GraphEdge,
    GraphMetadata,
    GraphNode,
    GraphStatistics,
    GraphValidationProblem,
    GraphWarning,
    ImportBindingIndex,
    ModuleIndex,
    RelationshipCandidate,
    SymbolIndex,
    UnresolvedRelationship,
    AmbiguousRelationship,
    analyze_repository,
    _as_record_tuple,
    _freeze,
    _plain,
    build_call_resolution_index,
    build_import_binding_index,
    build_module_index,
    build_repository_graph,
    build_symbol_index,
)


def _write(root, files):
    for relative, source in files.items():
        path = root.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _prepare(root, files):
    _write(root, files)
    results = analyze_repository(str(root))
    symbols = build_symbol_index(results)
    modules = build_module_index(results, results.root)
    bindings = build_import_binding_index(results, modules, symbols)
    calls = build_call_resolution_index(results, symbols, modules, bindings)
    return results, symbols, modules, bindings, calls


def _graph(root, files, **kwargs):
    results, symbols, modules, bindings, calls = _prepare(root, files)
    return build_repository_graph(
        results,
        symbols,
        modules,
        bindings,
        calls,
        repository_root=results.root,
        **kwargs,
    ), results


def _one(graph, node_type, **equals):
    found = [
        node for node in graph.nodes
        if node.node_type == node_type and all(
            getattr(node, key) == value for key, value in equals.items()
        )
    ]
    assert len(found) == 1, [(node.node_id, node.file_path, node.qualname) for node in graph.nodes]
    return found[0]


def _by_suffix(graph, node_type, suffix, **equals):
    found = [
        node for node in graph.nodes
        if node.node_type == node_type
        and (node.file_path or "").endswith(suffix)
        and all(getattr(node, key) == value for key, value in equals.items())
    ]
    assert len(found) == 1, [(node.node_id, node.file_path) for node in graph.nodes if node.node_type == node_type]
    return found[0]


def _edges(graph, relationship, source=None, target=None):
    return [
        edge for edge in graph.edges
        if edge.relationship == relationship
        and (source is None or edge.source_node_id == source.node_id)
        and (target is None or edge.target_node_id == target.node_id)
    ]


_IMPORT_METADATA_KEYS = (
    "binding_kind",
    "imported_module",
    "bound_module",
    "local_name",
    "imported_file",
    "statement_symbol",
    "level",
)


def _import_metadata(record):
    return {key: record.metadata[key] for key in _IMPORT_METADATA_KEYS}


def _metadata(**overrides):
    payload = {
        "repository_root": "root",
        "validation_mode": "best_effort",
        "analysis_complete": True,
        "repository_complete": True,
        "truncated": False,
        "indexes": {
            "symbol_index": True,
            "module_index": True,
            "import_binding_index": True,
            "call_resolution_index": True,
        },
    }
    payload.update(overrides)
    return GraphMetadata(**payload)


def _statistics_for(nodes, edges, ambiguous=(), unresolved=(), external=(), warnings=(), builtin=()):
    graph = type("View", (), {})()
    graph.nodes = tuple(nodes)
    graph.edges = tuple(edges)
    graph.ambiguous = tuple(ambiguous)
    graph.unresolved = tuple(unresolved)
    graph.external = tuple(external)
    graph.warnings = tuple(warnings)
    graph.metadata = type("Meta", (), {"builtin_calls": tuple(builtin)})()
    from Codepilot import _statistics_from_graph
    return _statistics_from_graph(graph)


_SYMBOL = {
    "name": "helper",
    "kind": "function",
    "qualname": "helper",
    "file_path": "a.py",
    "start_line": 1,
    "end_line": 2,
    "parameters": [],
    "calls": [],
    "is_async": False,
}


def test_node_types_and_structural_relationships(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/auth.py": (
            "def helper():\n"
            "    return Service()\n"
            "\n"
            "class Service:\n"
            "    def run(self):\n"
            "        helper()\n"
            "        self.save()\n"
            "    def save(self):\n"
            "        return 1\n"
        ),
    })
    package_file = _by_suffix(graph, "file", "pkg/__init__.py")
    auth_file = _by_suffix(graph, "file", "pkg/auth.py")
    package = _one(graph, "module", qualname="pkg")
    module = _one(graph, "module", qualname="pkg.auth")
    helper = _one(graph, "function", qualname="helper")
    service = _one(graph, "class", qualname="Service")
    run = _one(graph, "method", qualname="Service.run")
    save = _one(graph, "method", qualname="Service.save")

    assert package.metadata["classification"] == "package"
    assert module.metadata["classification"] == "module"
    assert helper.metadata["is_async"] is False
    assert helper.file_path == "pkg/auth.py"
    assert "\\" not in helper.file_path
    assert run.metadata["parameters"] == ("self",)
    assert _edges(graph, "CONTAINS", package_file, package)
    assert _edges(graph, "CONTAINS", auth_file, module)
    assert _edges(graph, "CONTAINS_MODULE", package, module)
    assert _edges(graph, "OWNS", auth_file, helper)
    assert _edges(graph, "OWNS", auth_file, service)
    assert _edges(graph, "DEFINES", module, helper)
    assert _edges(graph, "CONTAINS_CLASS", module, service)
    assert _edges(graph, "HAS_METHOD", service, run)
    assert _edges(graph, "HAS_METHOD", service, save)
    assert _edges(graph, "CALLS", helper, service)
    assert _edges(graph, "CALLS", run, helper)
    assert _edges(graph, "CALLS_METHOD", run, save)
    assert graph.validate() == ()
    assert graph.metadata.analysis_complete is True
    assert graph.metadata.repository_complete is True
    assert graph.metadata.truncated is False


def test_namespace_packages_are_module_nodes(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/sub/auth.py": "def helper():\n    return 1\n",
    })
    outer = _one(graph, "module", qualname="pkg")
    inner = _one(graph, "module", qualname="pkg.sub")
    module = _one(graph, "module", qualname="pkg.sub.auth")
    assert outer.file_path is None
    assert inner.file_path is None
    assert outer.metadata["classification"] == "namespace"
    assert inner.metadata["classification"] == "namespace"
    assert outer.metadata["status"] == "inferred"
    assert module.file_path == "pkg/sub/auth.py"
    assert _edges(graph, "CONTAINS_MODULE", outer, inner)
    assert _edges(graph, "CONTAINS_MODULE", inner, module)
    assert _edges(graph, "CONTAINS_MODULE", outer, module) == []
    auth_file = _by_suffix(graph, "file", "pkg/sub/auth.py")
    assert _edges(graph, "CONTAINS", auth_file, outer) == []
    assert _edges(graph, "CONTAINS", auth_file, module)
    for edge in _edges(graph, "CONTAINS_MODULE", outer, inner):
        assert edge.evidence
        assert all(item.source == "module_index" for item in edge.evidence)
        assert all(item.occurrence >= 0 for item in edge.evidence)
        assert {item.locator["module"] for item in edge.evidence} == {"pkg.sub.auth"}
        assert {item.locator["inferred_child"] for item in edge.evidence} == {"pkg.sub"}


def test_internal_import_and_call_edges_keep_every_occurrence(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/auth.py": "def helper():\n    return 1\n",
        "app.py": (
            "from pkg.auth import helper\n"
            "from pkg.auth import helper\n"
            "\n"
            "def main():\n"
            "    helper()\n"
            "    helper()\n"
        ),
    })
    app = _by_suffix(graph, "file", "app.py")
    helper = _one(graph, "function", qualname="helper")
    module = _one(graph, "module", qualname="pkg.auth")
    main = _one(graph, "function", qualname="main")
    imports = _edges(graph, "IMPORTS", app, module)
    binds = _edges(graph, "BINDS", app, helper)
    calls = _edges(graph, "CALLS", main, helper)
    assert len(imports) == 1
    assert len(binds) == 1
    assert _edges(graph, "IMPORTS", app, helper) == []
    assert _edges(graph, "BINDS", app, module) == []
    assert len(calls) == 1
    assert [item.line for item in imports[0].evidence] == [1, 2]
    assert [item.line for item in binds[0].evidence] == [1, 2]
    assert [item.source for item in imports[0].evidence] == [
        "import_binding_index",
        "import_binding_index",
    ]
    assert [item.occurrence for item in calls[0].evidence] == [0, 1]
    assert [item.line for item in calls[0].evidence] == [5, 6]
    assert [item.locator["call_column"] for item in calls[0].evidence] == [4, 4]
    assert {item.locator["call_expression"] for item in calls[0].evidence} == {"helper"}
    assert calls[0].metadata["call_name"] == "helper"
    outgoing = graph.get_outgoing(main.node_id)
    incoming = graph.get_incoming(helper.node_id)
    assert calls[0] in outgoing
    assert calls[0] in incoming
    assert outgoing[0] is graph.get_edge(outgoing[0].edge_id)
    shared = [
        edge for edge in incoming
        if edge.edge_id == calls[0].edge_id
    ][0]
    assert shared is calls[0]


def test_repeated_calls_keep_distinct_sites_on_one_edge(tmp_path):
    graph, _results = _graph(tmp_path, {
        "mod.py": (
            "def authenticate():\n"
            "    return 1\n"
            "def validate():\n"
            "    return 1\n"
            "def caller():\n"
            "    authenticate()\n"
            "    validate()\n"
            "    authenticate()\n"
        ),
    })
    caller = _one(graph, "function", qualname="caller")
    authenticate = _one(graph, "function", qualname="authenticate")
    validate = _one(graph, "function", qualname="validate")
    calls = _edges(graph, "CALLS", caller, authenticate)
    checks = _edges(graph, "CALLS", caller, validate)
    assert len(calls) == 1
    assert len(checks) == 1
    assert calls[0].edge_id == f"CALLS::{caller.node_id}=>{authenticate.node_id}"
    assert checks[0].edge_id == f"CALLS::{caller.node_id}=>{validate.node_id}"
    assert [item.occurrence for item in calls[0].evidence] == [0, 2]
    assert [item.line for item in calls[0].evidence] == [6, 8]
    assert [item.locator["call_column"] for item in calls[0].evidence] == [4, 4]
    assert [item.occurrence for item in checks[0].evidence] == [1]
    assert checks[0].evidence[0].line == 7
    assert checks[0].evidence[0].locator["call_column"] == 4
    assert calls[0].metadata["call_name"] == "authenticate"
    assert calls[0].metadata["call_type"] == "bare"
    assert calls[0].metadata["binding_kind"] == "module_level"
    assert set(calls[0].metadata) == {"binding_kind", "call_name", "call_type"}
    assert set(checks[0].metadata) == {"binding_kind", "call_name", "call_type"}
    assert graph.validate() == ()


def test_synthetic_resolved_call_without_locations_still_builds(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text(
        "def helper():\n    return 1\ndef main():\n    return 1\n",
        encoding="utf-8",
    )
    results = analyze_repository(str(tmp_path))
    symbols = build_symbol_index(results)
    helper = next(item for item in symbols.symbols if item["qualname"] == "helper")
    main = next(item for item in symbols.symbols if item["qualname"] == "main")
    record = {
        "status": "resolved",
        "caller_file": main["file_path"],
        "caller_name": main["name"],
        "caller_qualname": main["qualname"],
        "caller_kind": main["kind"],
        "caller_start_line": main["start_line"],
        "caller_end_line": main["end_line"],
        "call_name": "helper",
        "call_expression": "helper",
        "call_type": "bare",
        "reason": None,
        "binding_kind": "module_level",
        "target_file": helper["file_path"],
        "target_name": helper["name"],
        "target_qualname": helper["qualname"],
        "target_kind": helper["kind"],
        "candidates": [{
            "file_path": helper["file_path"],
            "module": None,
            "name": helper["name"],
            "qualname": helper["qualname"],
            "kind": helper["kind"],
            "start_line": helper["start_line"],
            "end_line": helper["end_line"],
        }],
    }
    graph = build_repository_graph(
        results,
        symbols,
        build_module_index(results, results.root),
        ImportBindingIndex([], {}, {}),
        CallResolutionIndex((record,), {}, {}),
        repository_root=results.root,
    )
    caller = _one(graph, "function", qualname="main")
    target = _one(graph, "function", qualname="helper")
    calls = _edges(graph, "CALLS", caller, target)
    assert len(calls) == 1
    assert calls[0].evidence[0].line is None
    assert calls[0].evidence[0].locator["call_column"] is None
    assert calls[0].metadata["call_name"] == "helper"
    assert calls[0].edge_id == f"CALLS::{caller.node_id}=>{target.node_id}"


def test_duplicate_definitions_stay_separate(tmp_path):
    graph, _results = _graph(tmp_path, {
        "mod.py": (
            "def foo():\n"
            "    return 1\n"
            "def foo():\n"
            "    return 2\n"
            "def main():\n"
            "    foo()\n"
        ),
    })
    foos = [
        node for node in graph.nodes
        if node.node_type == "function" and node.qualname == "foo"
    ]
    assert len(foos) == 2
    assert foos[0].start_line != foos[1].start_line
    assert all("~" not in node.node_id for node in foos)
    assert _edges(graph, "CALLS") == []
    ambiguous = [item for item in graph.ambiguous if item.metadata["call_name"] == "foo"]
    assert len(ambiguous) == 1
    assert len({candidate.node_id for candidate in ambiguous[0].candidates}) >= 2
    assert ambiguous[0].evidence[0].line == 6
    assert ambiguous[0].evidence[0].locator["call_column"] == 4
    assert graph.metadata.analysis_complete is True


def test_duplicate_caller_keeps_resolved_callee(tmp_path):
    graph, _results = _graph(tmp_path, {
        "mod.py": (
            "def foo():\n"
            "    helper()\n"
            "def foo():\n"
            "    return 1\n"
            "def helper():\n"
            "    return 1\n"
        ),
    })
    foos = [
        node for node in graph.nodes
        if node.node_type == "function" and node.qualname == "foo"
    ]
    caller = next(node for node in foos if node.start_line == 1)
    other = next(node for node in foos if node.start_line != 1)
    helper = _one(graph, "function", qualname="helper")
    calls = _edges(graph, "CALLS", caller, helper)
    assert len(calls) == 1
    assert calls[0].metadata["call_name"] == "helper"
    assert calls[0].metadata["binding_kind"] == "module_level"
    assert _edges(graph, "CALLS", other, helper) == []
    assert graph.ambiguous == ()
    assert graph.unresolved == ()
    outgoing = graph.get_outgoing(caller.node_id)
    assert calls[0] in outgoing
    assert calls[0] in graph.get_incoming(helper.node_id)
    assert all(edge.relationship != "CALLS" for edge in graph.get_outgoing(other.node_id))
    assert graph.metadata.analysis_complete is True
    assert graph.validate() == ()


def test_duplicate_caller_keeps_unresolved_call_on_its_source(tmp_path):
    graph, _results = _graph(tmp_path, {
        "mod.py": (
            "def foo(helper):\n"
            "    helper()\n"
            "def foo():\n"
            "    return 1\n"
            "def helper():\n"
            "    return 1\n"
        ),
    })
    foos = [
        node for node in graph.nodes
        if node.node_type == "function" and node.qualname == "foo"
    ]
    caller = next(node for node in foos if node.start_line == 1)
    other = next(node for node in foos if node.start_line != 1)
    helper = _one(graph, "function", qualname="helper")
    unresolved = [
        item for item in graph.unresolved if item.reason == "local_shadowing"
    ]
    assert len(unresolved) == 1
    assert unresolved[0].relationship == "CALLS"
    assert unresolved[0].source_node_id == caller.node_id
    assert unresolved[0].metadata["status"] == "unresolved"
    assert unresolved[0].metadata["call_name"] == "helper"
    assert unresolved[0].metadata["caller_node_ids"] == (caller.node_id,)
    assert other.node_id not in unresolved[0].metadata["caller_node_ids"]
    assert _edges(graph, "CALLS", target=helper) == []
    assert graph.ambiguous == ()
    assert graph.metadata.analysis_complete is True
    assert graph.validate() == ()


def test_method_outside_one_class_span_stays_unresolved(tmp_path):
    path = tmp_path / "a.py"
    path.write_text("class Service:\n    pass\n", encoding="utf-8")
    results = analyze_repository(str(tmp_path))
    symbols = build_symbol_index(results)
    method = {
        "name": "run",
        "kind": "method",
        "qualname": "Service.run",
        "file_path": symbols.symbols[0]["file_path"],
        "start_line": 50,
        "end_line": 52,
        "parameters": ["self"],
        "calls": [],
        "is_async": False,
    }
    graph = build_repository_graph(
        results,
        SymbolIndex(tuple(list(symbols.symbols) + [method]), {}, {}),
        build_module_index(results, results.root),
        ImportBindingIndex([], {}, {}),
        CallResolutionIndex([], {}, {}),
        repository_root=results.root,
    )
    method_node = _one(graph, "method", qualname="Service.run")
    service = _one(graph, "class", qualname="Service")
    assert _edges(graph, "HAS_METHOD") == []
    assert _edges(graph, "HAS_METHOD", service, method_node) == []
    assert graph.ambiguous == ()
    unresolved = [
        item for item in graph.unresolved if item.relationship == "HAS_METHOD"
    ]
    assert len(unresolved) == 1
    assert unresolved[0].reason == "owner_span_mismatch"
    assert unresolved[0].metadata["method_node_id"] == method_node.node_id
    assert service.node_id not in {
        candidate.node_id
        for item in graph.ambiguous
        for candidate in item.candidates
    }
    warning = next(item for item in graph.warnings if item.code == "missing_method_owner")
    assert warning.severity == "error"
    assert warning.provenance["source"] == "symbol_index"
    assert warning.provenance["record_kind"] == "symbol"
    assert graph.metadata.analysis_complete is False
    assert graph.validate() == ()


def test_method_outside_several_class_spans_does_not_reuse_rejected_classes(tmp_path):
    path = tmp_path / "a.py"
    path.write_text(
        "class Service:\n"
        "    def run(self):\n"
        "        return 1\n"
        "class Service:\n"
        "    pass\n",
        encoding="utf-8",
    )
    results = analyze_repository(str(tmp_path))
    symbols = build_symbol_index(results)
    method = {
        "name": "other",
        "kind": "method",
        "qualname": "Service.other",
        "file_path": symbols.symbols[0]["file_path"],
        "start_line": 40,
        "end_line": 41,
        "parameters": ["self"],
        "calls": [],
        "is_async": False,
    }
    graph = build_repository_graph(
        results,
        SymbolIndex(tuple(list(symbols.symbols) + [method]), {}, {}),
        build_module_index(results, results.root),
        ImportBindingIndex([], {}, {}),
        CallResolutionIndex([], {}, {}),
        repository_root=results.root,
    )
    classes = [
        node for node in graph.nodes
        if node.node_type == "class" and node.qualname == "Service"
    ]
    assert len(classes) == 2
    run = _one(graph, "method", qualname="Service.run")
    other = _one(graph, "method", qualname="Service.other")
    owner = next(node for node in classes if node.start_line == 1)
    assert _edges(graph, "HAS_METHOD", owner, run)
    assert _edges(graph, "HAS_METHOD", target=other) == []
    assert [
        item for item in graph.ambiguous if item.relationship == "HAS_METHOD"
    ] == []
    unresolved = [
        item for item in graph.unresolved
        if item.relationship == "HAS_METHOD" and item.reason == "owner_span_mismatch"
    ]
    assert len(unresolved) == 1
    assert unresolved[0].metadata["method_node_id"] == other.node_id
    assert graph.metadata.analysis_complete is False
    assert any(item.code == "missing_method_owner" for item in graph.warnings)
    assert graph.validate() == ()


def _analyzed_file(tmp_path, source):
    path = tmp_path / "a.py"
    path.write_text(source, encoding="utf-8")
    results = analyze_repository(str(tmp_path))
    return results, build_symbol_index(results)


def _graph_from_symbols(results, symbols):
    return build_repository_graph(
        results,
        SymbolIndex(tuple(symbols), {}, {}),
        build_module_index(results, results.root),
        ImportBindingIndex([], {}, {}),
        CallResolutionIndex([], {}, {}),
        repository_root=results.root,
    )


def _indexed_symbol(file_path, kind, name, qualname, start_line, end_line, parameters=()):
    return {
        "name": name,
        "kind": kind,
        "qualname": qualname,
        "file_path": file_path,
        "start_line": start_line,
        "end_line": end_line,
        "parameters": list(parameters),
        "calls": [],
        "is_async": False,
    }


def test_method_fully_contained_in_its_class_span_is_owned(tmp_path):
    results, symbols = _analyzed_file(
        tmp_path,
        "class Service:\n    def run(self):\n        return 1\n",
    )
    service_symbol = next(symbol for symbol in symbols.symbols if symbol["qualname"] == "Service")
    same_span = _indexed_symbol(
        service_symbol["file_path"],
        "method",
        "open",
        "Service.open",
        service_symbol["start_line"],
        service_symbol["end_line"],
        ["self"],
    )
    graph = _graph_from_symbols(results, list(symbols.symbols) + [same_span])
    service = _one(graph, "class", qualname="Service")
    run = _one(graph, "method", qualname="Service.run")
    opened = _one(graph, "method", qualname="Service.open")
    assert service.start_line <= run.start_line
    assert run.end_line <= service.end_line
    assert opened.start_line == service.start_line
    assert opened.end_line == service.end_line
    assert _edges(graph, "HAS_METHOD", service, run)
    assert _edges(graph, "HAS_METHOD", service, opened)
    assert [item for item in graph.unresolved if item.relationship == "HAS_METHOD"] == []
    assert [item for item in graph.ambiguous if item.relationship == "HAS_METHOD"] == []
    assert not any(item.code == "missing_method_owner" for item in graph.warnings)
    assert graph.metadata.analysis_complete is True
    assert graph.validate() == ()


def test_method_extending_past_its_class_span_stays_unresolved(tmp_path):
    results, symbols = _analyzed_file(tmp_path, "class Service:\n    value = 1\n")
    service_symbol = next(symbol for symbol in symbols.symbols if symbol["qualname"] == "Service")
    method = _indexed_symbol(
        service_symbol["file_path"],
        "method",
        "run",
        "Service.run",
        service_symbol["start_line"] + 1,
        service_symbol["end_line"] + 1,
        ["self"],
    )
    assert service_symbol["start_line"] <= method["start_line"] <= service_symbol["end_line"]
    assert method["end_line"] > service_symbol["end_line"]
    graph = _graph_from_symbols(results, list(symbols.symbols) + [method])
    method_node = _one(graph, "method", qualname="Service.run")
    service = _one(graph, "class", qualname="Service")
    assert service.start_line <= method_node.start_line <= service.end_line
    assert method_node.end_line > service.end_line
    assert _edges(graph, "HAS_METHOD") == []
    assert _edges(graph, "HAS_METHOD", service, method_node) == []
    assert [item for item in graph.ambiguous if item.relationship == "HAS_METHOD"] == []
    unresolved = [
        item for item in graph.unresolved if item.relationship == "HAS_METHOD"
    ]
    assert len(unresolved) == 1
    assert unresolved[0].reason == "owner_span_mismatch"
    assert unresolved[0].metadata["method_node_id"] == method_node.node_id
    warning = next(item for item in graph.warnings if item.code == "missing_method_owner")
    assert warning.severity == "error"
    assert warning.provenance["source"] == "symbol_index"
    assert warning.provenance["record_kind"] == "symbol"
    assert graph.metadata.analysis_complete is False
    assert graph.validate() == ()


def test_method_fully_contained_by_several_class_spans_stays_ambiguous(tmp_path):
    results, symbols = _analyzed_file(tmp_path, "def marker():\n    return 1\n")
    file_path = symbols.symbols[0]["file_path"]
    wide = _indexed_symbol(file_path, "class", "Service", "Service", 1, 20)
    narrow = _indexed_symbol(file_path, "class", "Service", "Service", 4, 12)
    method = _indexed_symbol(file_path, "method", "run", "Service.run", 5, 8, ["self"])
    graph = _graph_from_symbols(results, list(symbols.symbols) + [wide, narrow, method])
    classes = [
        node for node in graph.nodes
        if node.node_type == "class" and node.qualname == "Service"
    ]
    assert len(classes) == 2
    run = _one(graph, "method", qualname="Service.run")
    assert all(
        owner.start_line <= run.start_line and run.end_line <= owner.end_line
        for owner in classes
    )
    assert _edges(graph, "HAS_METHOD") == []
    assert [item for item in graph.unresolved if item.relationship == "HAS_METHOD"] == []
    ambiguous = [
        item for item in graph.ambiguous if item.relationship == "HAS_METHOD"
    ]
    assert len(ambiguous) == 1
    assert ambiguous[0].reason == "ambiguous_class"
    assert {candidate.node_id for candidate in ambiguous[0].candidates} == {
        node.node_id for node in classes
    }
    assert not any(item.code == "missing_method_owner" for item in graph.warnings)
    assert graph.metadata.analysis_complete is True
    assert graph.validate() == ()


def test_partial_class_span_does_not_share_a_fully_containing_owner(tmp_path):
    results, symbols = _analyzed_file(tmp_path, "def marker():\n    return 1\n")
    file_path = symbols.symbols[0]["file_path"]
    contained = _indexed_symbol(file_path, "class", "Service", "Service", 1, 20)
    partial = _indexed_symbol(file_path, "class", "Service", "Service", 1, 6)
    method = _indexed_symbol(file_path, "method", "run", "Service.run", 5, 10, ["self"])
    graph = _graph_from_symbols(results, list(symbols.symbols) + [contained, partial, method])
    run = _one(graph, "method", qualname="Service.run")
    owner = _one(graph, "class", qualname="Service", end_line=20)
    partial_owner = _one(graph, "class", qualname="Service", end_line=6)
    assert owner.start_line <= run.start_line and run.end_line <= owner.end_line
    assert partial_owner.start_line <= run.start_line <= partial_owner.end_line
    assert run.end_line > partial_owner.end_line
    assert _edges(graph, "HAS_METHOD", owner, run)
    assert _edges(graph, "HAS_METHOD", partial_owner, run) == []
    assert [item for item in graph.ambiguous if item.relationship == "HAS_METHOD"] == []
    assert [item for item in graph.unresolved if item.relationship == "HAS_METHOD"] == []
    assert not any(item.code == "missing_method_owner" for item in graph.warnings)
    assert graph.metadata.analysis_complete is True
    assert graph.validate() == ()


def test_identical_symbol_ids_get_occurrence_suffixes(tmp_path):
    path = tmp_path / "a.py"
    path.write_text("x = 1\n", encoding="utf-8")
    symbol = dict(_SYMBOL, file_path=str(path))
    duplicate = dict(symbol)
    results = [{"file_path": str(path)}]
    graph = build_repository_graph(
        results,
        SymbolIndex((symbol, duplicate), {}, {}),
        build_module_index(results, str(tmp_path)),
        repository_root=str(tmp_path),
    )
    functions = [node for node in graph.nodes if node.node_type == "function"]
    assert [node.node_id for node in functions] == [
        "function:a.py:helper:1:2",
        "function:a.py:helper:1:2~2",
    ]
    assert graph.validate() == ()


def test_ambiguous_module_mappings_are_not_merged(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg.py": "VALUE = 1\n",
        "pkg/__init__.py": "",
        "pkg/sub.py": "VALUE = 2\n",
    })
    modules = [node for node in graph.nodes if node.module == "pkg"]
    assert len(modules) == 2
    assert {node.file_path for node in modules} == {"pkg.py", "pkg/__init__.py"}
    assert all(node.node_id.startswith("module:pkg#") for node in modules)
    package = _one(graph, "module", file_path="pkg/__init__.py")
    module_file = _one(graph, "module", file_path="pkg.py")
    child = _one(graph, "module", qualname="pkg.sub")
    assert _edges(graph, "CONTAINS_MODULE", package, child)
    assert _edges(graph, "CONTAINS_MODULE", module_file, child) == []
    assert _edges(graph, "IMPORTS") == []


def test_ambiguous_symbol_import_keeps_the_module_edge(tmp_path):
    graph, _results = _graph(tmp_path, {
        "lib.py": "def helper():\n    return 1\ndef helper():\n    return 2\n",
        "app.py": "from lib import helper\n",
    })
    app = _by_suffix(graph, "file", "app.py")
    module = _one(graph, "module", qualname="lib")
    imports = _edges(graph, "IMPORTS", app, module)
    assert len(imports) == 1
    assert imports[0].metadata["imported_module"] == "lib"
    assert imports[0].metadata["binding_kind"] is None
    assert imports[0].evidence[0].locator["reason"] == "ambiguous_symbol"
    assert imports[0].evidence[0].source == "import_binding_index"
    assert _edges(graph, "BINDS") == []
    ambiguous = [item for item in graph.ambiguous if item.relationship == "BINDS"]
    assert len(ambiguous) == 1
    assert ambiguous[0].reason == "ambiguous_symbol"
    assert ambiguous[0].metadata["imported_module"] == "lib"
    assert ambiguous[0].metadata["binding_kind"] is None
    assert ambiguous[0].evidence[0].locator["reason"] == "ambiguous_symbol"
    assert len(ambiguous[0].candidates) == 2
    assert len({candidate.node_id for candidate in ambiguous[0].candidates}) == 2
    assert {candidate.candidate_type for candidate in ambiguous[0].candidates} == {"function"}
    assert [item for item in graph.ambiguous if item.relationship == "IMPORTS"] == []
    assert graph.metadata.analysis_complete is True
    assert graph.validate() == ()


def test_mixed_module_and_symbol_candidates_stay_separate(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "def auth():\n    return 1\n",
        "pkg/auth.py": "VALUE = 1\n",
        "app.py": "from pkg import auth\n",
    })
    app = _by_suffix(graph, "file", "app.py")
    package = _one(graph, "module", qualname="pkg")
    submodule = _one(graph, "module", qualname="pkg.auth")
    function = _one(graph, "function", qualname="auth")
    imports = _edges(graph, "IMPORTS", app, package)
    assert len(imports) == 1
    assert imports[0].metadata["imported_module"] == "pkg"
    assert imports[0].evidence
    assert _edges(graph, "IMPORTS", app, submodule) == []
    assert _edges(graph, "BINDS") == []
    module_choices = [
        item for item in graph.ambiguous if item.relationship == "IMPORTS"
    ]
    symbol_choices = [
        item for item in graph.ambiguous if item.relationship == "BINDS"
    ]
    assert len(module_choices) == 1
    assert len(symbol_choices) == 1
    assert module_choices[0].reason == "ambiguous_submodule_or_symbol"
    assert symbol_choices[0].reason == "ambiguous_submodule_or_symbol"
    assert module_choices[0].metadata["imported_module"] == "pkg"
    assert symbol_choices[0].metadata["imported_module"] == "pkg"
    assert module_choices[0].metadata["binding_kind"] is None
    assert symbol_choices[0].metadata["binding_kind"] is None
    assert [candidate.node_id for candidate in module_choices[0].candidates] == [
        submodule.node_id
    ]
    assert [candidate.node_id for candidate in symbol_choices[0].candidates] == [
        function.node_id
    ]
    assert module_choices[0].evidence[0].source == "import_binding_index"
    assert symbol_choices[0].evidence[0].source == "import_binding_index"
    shared = {
        "binding_kind": None,
        "imported_module": "pkg",
        "bound_module": None,
        "local_name": "auth",
        "imported_file": "pkg/__init__.py",
        "statement_symbol": "auth",
        "level": 0,
    }
    assert _import_metadata(imports[0]) == shared
    assert _import_metadata(module_choices[0]) == shared
    assert _import_metadata(symbol_choices[0]) == shared
    assert graph.metadata.analysis_complete is True
    assert graph.validate() == ()


def test_unresolved_reasons_are_preserved_and_not_edges(tmp_path):
    graph, _results = _graph(tmp_path, {
        "mod.py": (
            "def helper():\n"
            "    return 1\n"
            "def main(helper, user):\n"
            "    helper()\n"
            "    user.save()\n"
            "class Service:\n"
            "    def run(self):\n"
            "        self.missing()\n"
        ),
    })
    reasons = {item.reason for item in graph.unresolved}
    assert "local_shadowing" in reasons
    assert "unknown_receiver" in reasons
    assert "inheritance_not_supported" in reasons
    helper = _one(graph, "function", qualname="helper")
    assert _edges(graph, "CALLS", target=helper) == []
    assert _edges(graph, "CALLS") == []
    assert _edges(graph, "CALLS_METHOD") == []
    by_name = {item.metadata["call_name"]: item for item in graph.unresolved}
    assert by_name["helper"].relationship == "CALLS"
    assert by_name["helper"].reason == "local_shadowing"
    user_save = by_name["user.save"]
    assert user_save.relationship == "CALLS"
    assert user_save.reason == "unknown_receiver"
    assert user_save.metadata["call_type"] is None
    assert user_save.metadata["call_name"] == "user.save"
    missing = by_name["self.missing"]
    assert missing.relationship == "CALLS_METHOD"
    assert missing.reason == "inheritance_not_supported"
    shadowed = [
        item for item in graph.unresolved if item.reason == "local_shadowing"
    ][0]
    assert shadowed.evidence[0].source == "call_resolution_index"
    assert shadowed.evidence[0].line == 4
    assert shadowed.evidence[0].locator["call_column"] == 4
    assert shadowed.evidence[0].locator["call_expression"] == "helper"


def test_unclassified_dotted_calls_keep_call_relationship(tmp_path):
    graph, _results = _graph(tmp_path, {
        "app.py": (
            "import requests\n"
            "import database\n"
            "class database:\n"
            "    def get_user(self):\n"
            "        return 1\n"
            "class Child(Base):\n"
            "    def run(self):\n"
            "        self.missing()\n"
            "        self.profile.save()\n"
            "class User:\n"
            "    def save(self):\n"
            "        return 1\n"
            "def caller(receiver):\n"
            "    receiver.save()\n"
            "    unknown.save()\n"
            "    len.bit_count()\n"
            "    super.flush()\n"
            "    requests.get()\n"
            "    database.get_user()\n"
        ),
        "database.py": "def get_user():\n    return 2\n",
    })
    unresolved = {
        item.metadata["call_name"]: item
        for item in graph.unresolved
        if item.relationship_id.startswith("unresolved:call:")
    }
    for name in ("receiver.save", "unknown.save", "len.bit_count"):
        record = unresolved[name]
        assert record.relationship == "CALLS"
        assert record.reason == "unknown_receiver"
        assert record.metadata["call_type"] is None
        assert record.metadata["call_name"] == name
    super_flush = unresolved["super.flush"]
    assert super_flush.relationship == "CALLS"
    assert super_flush.reason == "unsupported_call_pattern"
    assert super_flush.metadata["call_type"] is None
    requests_get = unresolved["requests.get"]
    assert requests_get.relationship == "CALLS"
    assert requests_get.reason == "name_not_found"
    assert requests_get.metadata["call_type"] is None
    assert all(item.name != "requests.get" for item in graph.external)
    missing = unresolved["self.missing"]
    assert missing.relationship == "CALLS_METHOD"
    assert missing.reason == "inheritance_not_supported"
    profile = unresolved["self.profile.save"]
    assert profile.relationship == "CALLS_METHOD"
    assert profile.reason == "unsupported_call_pattern"
    assert profile.metadata["call_type"] == "object_instance"
    ambiguous = [
        item for item in graph.ambiguous
        if item.metadata.get("call_name") == "database.get_user"
    ]
    assert len(ambiguous) == 1
    assert ambiguous[0].relationship == "CALLS"
    assert ambiguous[0].reason == "ambiguous_binding"
    assert ambiguous[0].metadata["call_type"] is None
    assert [candidate.candidate_type for candidate in ambiguous[0].candidates] == [
        "method",
        "function",
    ]
    assert _edges(graph, "CALLS") == []
    assert _edges(graph, "CALLS_METHOD") == []


def test_non_dotted_missing_call_type_stays_unlabeled(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text("def helper():\n    return 1\n", encoding="utf-8")
    results = analyze_repository(str(tmp_path))
    symbols = build_symbol_index(results)
    caller = symbols.symbols[0]
    records = []
    for call_name in ("helper", ""):
        records.append({
            "status": "unresolved",
            "caller_file": caller["file_path"],
            "caller_name": caller["name"],
            "caller_qualname": caller["qualname"],
            "caller_kind": caller["kind"],
            "caller_start_line": caller["start_line"],
            "caller_end_line": caller["end_line"],
            "call_name": call_name,
            "call_expression": call_name,
            "call_type": None,
            "reason": "name_not_found",
            "binding_kind": None,
            "target_file": None,
            "target_name": None,
            "target_qualname": None,
            "target_kind": None,
            "candidates": [],
        })
    graph = build_repository_graph(
        results,
        symbols,
        build_module_index(results, results.root),
        ImportBindingIndex([], {}, {}),
        CallResolutionIndex(tuple(records), {}, {}),
        repository_root=results.root,
    )
    unresolved = [
        item for item in graph.unresolved
        if item.relationship_id.startswith("unresolved:call:")
    ]
    assert [item.metadata["call_name"] for item in unresolved] == ["helper", ""]
    assert [item.relationship for item in unresolved] == [None, None]
    assert [item.evidence[0].line for item in unresolved] == [None, None]
    assert [item.evidence[0].locator["call_column"] for item in unresolved] == [None, None]
    assert _edges(graph, "CALLS") == []


def test_external_dependencies_are_not_all_stdlib(tmp_path):
    graph, _results = _graph(tmp_path, {
        "app.py": (
            "import os\n"
            "import not_a_stdlib_module_zz\n"
            "def main():\n"
            "    os.getcwd()\n"
            "    len(1)\n"
        ),
    })
    assert _edges(graph, "IMPORTS") == []
    assert _edges(graph, "CALLS") == []
    imports = [
        item for item in graph.external
        if item.metadata["origin"] == "import"
    ]
    by_name = {item.name: item for item in imports}
    assert by_name["os"].is_stdlib is True
    assert by_name["os"].alias is None
    assert by_name["os"].source_file == "app.py"
    assert by_name["os"].line == 1
    assert "not_a_stdlib_module_zz" not in by_name
    unresolved = [
        item for item in graph.unresolved
        if item.metadata.get("imported_module") == "not_a_stdlib_module_zz"
        or item.evidence[0].locator.get("statement_module") == "not_a_stdlib_module_zz"
    ]
    assert unresolved
    assert unresolved[0].reason == "not_in_repository"
    calls = [
        item for item in graph.external
        if item.metadata["origin"] == "call"
    ]
    assert [item.name for item in calls] == ["os.getcwd"]
    assert calls[0].is_stdlib is False
    assert calls[0].line is None
    assert calls[0].evidence[0].line == 4
    assert calls[0].evidence[0].locator["call_column"] == 4
    assert graph.statistics.builtin_call_count == 1
    assert graph.metadata.builtin_calls[0].locator["call_name"] == "len"
    assert graph.metadata.builtin_calls[0].line == 5
    assert graph.metadata.builtin_calls[0].locator["call_column"] == 4
    assert graph.statistics.stdlib_external_count == 1


def test_synthetic_external_without_stdlib_evidence(tmp_path):
    path = str(tmp_path / "app.py")
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    binding = {
        "status": "external",
        "importer_file": path,
        "lineno": 4,
        "import_type": "from",
        "statement_module": "requests",
        "statement_symbol": "get",
        "statement_alias": "fetch",
        "binding_kind": None,
        "reason": None,
        "evidence": None,
        "imported_module": "requests",
        "candidates": [],
    }
    results = [{"file_path": path}]
    graph = build_repository_graph(
        results,
        module_index=ModuleIndex((), {}),
        import_binding_index=ImportBindingIndex((binding,), {}, {}),
        repository_root=str(tmp_path),
    )
    assert len(graph.external) == 1
    item = graph.external[0]
    assert item.name == "requests"
    assert item.imported_symbol == "get"
    assert item.alias == "fetch"
    assert item.line == 4
    assert item.is_stdlib is False
    assert _edges(graph, "IMPORTS") == []


def test_star_import_stays_unresolved_without_marking_analysis_incomplete(tmp_path):
    graph, _results = _graph(tmp_path, {
        "lib.py": "def helper():\n    return 1\n",
        "app.py": "from lib import *\n",
    })
    assert _edges(graph, "IMPORTS") == []
    star = [item for item in graph.unresolved if item.reason == "star_import"]
    assert len(star) == 1
    assert star[0].metadata["status"] == "unsupported"
    assert graph.metadata.analysis_complete is True


def test_missing_optional_indexes_warn_in_strict_mode(tmp_path):
    path = tmp_path / "a.py"
    path.write_text("x = 1\n", encoding="utf-8")
    results = analyze_repository(str(tmp_path))
    graph = build_repository_graph(
        results,
        repository_root=results.root,
        validation_mode="strict",
    )
    assert [warning.code for warning in graph.warnings] == [
        "missing_index",
        "missing_index",
        "missing_index",
        "missing_index",
    ]
    assert graph.metadata.analysis_complete is False
    assert graph.metadata.repository_complete is True
    assert graph.metadata.indexes["symbol_index"] is False
    assert any(node.node_type == "file" for node in graph.nodes)
    assert graph.edges == ()


def test_strict_mode_rejects_malformed_records(tmp_path):
    with pytest.raises(GraphConstructionError, match="qualname"):
        build_repository_graph(
            [{"file_path": "a.py"}],
            SymbolIndex(({"name": "helper", "kind": "function"},), {}, {}),
            repository_root=str(tmp_path),
            validation_mode="strict",
        )


def test_best_effort_skips_malformed_records_and_continues(tmp_path):
    path = str(tmp_path / "a.py")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    good = dict(_SYMBOL, file_path=path, name="kept", qualname="kept")
    bad = {"name": "broken", "kind": "function"}
    before = copy.deepcopy(good)
    graph = build_repository_graph(
        [{"file_path": path}],
        SymbolIndex((bad, good), {}, {}),
        build_module_index([{"file_path": path}], str(tmp_path)),
        repository_root=str(tmp_path),
        validation_mode="best_effort",
    )
    assert good == before
    names = [node.qualname for node in graph.nodes if node.node_type == "function"]
    assert names == ["kept"]
    assert any(warning.code == "malformed_record" for warning in graph.warnings)
    assert graph.metadata.analysis_complete is False
    assert graph.validate() == ()


def test_completeness_flags_stay_independent(tmp_path):
    results, symbols, modules, bindings, calls = _prepare(tmp_path, {
        "mod.py": "def helper():\n    return 1\n",
    })
    wrapped = AnalysisResults(
        list(results),
        root=results.root,
        complete=False,
        truncated=True,
        truncation_reason="max_files",
    )
    graph = build_repository_graph(
        wrapped,
        symbols,
        modules,
        bindings,
        calls,
        repository_root=results.root,
    )
    assert graph.metadata.analysis_complete is True
    assert graph.metadata.repository_complete is False
    assert graph.metadata.truncated is True
    assert graph.validate() == ()


def test_construction_is_deterministic_and_json_serializable(tmp_path):
    files = {
        "pkg/auth.py": (
            "def helper():\n"
            "    return 1\n"
            "class Service:\n"
            "    def run(self):\n"
            "        helper()\n"
        ),
    }
    results, symbols, modules, bindings, calls = _prepare(tmp_path, files)

    def build():
        return build_repository_graph(
            results,
            symbols,
            modules,
            bindings,
            calls,
            repository_root=results.root,
        )

    first = build()
    second = build()
    assert first.to_dict() == second.to_dict()
    encoded = json.dumps(first.to_dict())
    decoded = json.loads(encoded)
    assert str(tmp_path) not in encoded
    assert "repository_root" not in decoded["metadata"]
    assert decoded["metadata"]["schema_version"] == 1
    assert decoded["metadata"]["builder_version"] == first.metadata.builder_version
    assert first.metadata.repository_root == results.root
    assert [node["node_id"] for node in decoded["nodes"]] == [
        node.node_id for node in first.nodes
    ]
    assert decoded["statistics"]["node_count"] == len(first.nodes)
    assert decoded["statistics"]["edge_count"] == len(first.edges)


def test_path_normalization_preserves_case_and_file_fingerprint(tmp_path):
    folder = tmp_path / "Pkg"
    folder.mkdir()
    path = folder / "Auth.py"
    source = "def run():\n    return 1\n"
    path.write_text(source, encoding="utf-8")
    graph = build_repository_graph(
        [{"file_path": str(path)}],
        repository_root=str(tmp_path),
    )
    node = _one(graph, "file")
    assert node.file_path == "Pkg/Auth.py"
    assert node.name == "Auth.py"
    assert "\\" not in node.file_path
    assert node.metadata["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert node.metadata["size"] == path.stat().st_size
    assert node.metadata["modified_at"] == path.stat().st_mtime_ns
    with pytest.raises(TypeError):
        node.metadata["sha256"] = "changed"


def test_missing_file_metadata_is_not_invented(tmp_path):
    graph = build_repository_graph(
        [{"file_path": "missing.py"}],
        repository_root=str(tmp_path),
    )
    node = _one(graph, "file")
    assert node.file_path == "missing.py"
    assert node.metadata["sha256"] is None
    assert node.metadata["size"] is None
    assert node.metadata["modified_at"] is None


def test_indexes_are_not_mutated(tmp_path):
    results, symbols, modules, bindings, calls = _prepare(tmp_path, {
        "mod.py": "def helper():\n    return len(1)\n",
    })
    symbol_before = copy.deepcopy(list(symbols.symbols))
    call_list = symbols.symbols[0]["calls"]
    binding_before = copy.deepcopy(list(bindings.bindings))
    build_repository_graph(
        results,
        symbols,
        modules,
        bindings,
        calls,
        repository_root=results.root,
    )
    assert list(symbols.symbols) == symbol_before
    assert symbols.symbols[0]["calls"] is call_list
    assert list(bindings.bindings) == binding_before


def test_lookups_are_predictable(tmp_path):
    graph, _results = _graph(tmp_path, {
        "mod.py": "def helper():\n    return 1\n",
    })
    assert graph.get_node("missing") is None
    assert graph.get_edge("missing") is None
    assert graph.get_outgoing("missing") == ()
    assert graph.get_incoming("missing") == ()
    helper = _one(graph, "function", qualname="helper")
    assert graph.get_node(helper.node_id) is graph.nodes_by_id[helper.node_id]
    assert graph.get_edge(graph.edges[0].edge_id) is graph.edges_by_id[graph.edges[0].edge_id]
    assert isinstance(graph.nodes_by_id, MappingProxyType)
    assert isinstance(graph.edges_by_id, MappingProxyType)
    assert isinstance(graph.nodes, tuple)
    assert isinstance(graph.edges, tuple)
    assert isinstance(graph.get_outgoing(helper.node_id), tuple)


def test_repository_root_and_validation_mode_are_required(tmp_path):
    with pytest.raises(TypeError):
        build_repository_graph([])
    with pytest.raises(GraphConstructionError):
        build_repository_graph([], repository_root="")
    with pytest.raises(GraphConstructionError):
        build_repository_graph(
            [],
            repository_root=str(tmp_path),
            validation_mode="loose",
        )


def _sample_nodes():
    source = GraphNode(
        "function:a.py:main:1:3",
        "function",
        "main",
        "a.py",
        "a",
        "main",
        1,
        3,
        {},
    )
    target = GraphNode(
        "function:b.py:helper:1:2",
        "function",
        "helper",
        "b.py",
        "b",
        "helper",
        1,
        2,
        {},
    )
    return source, target


def _sample_edge(source, target, edge_id=None, relationship="CALLS"):
    return GraphEdge(
        edge_id or f"{relationship}::{source.node_id}=>{target.node_id}",
        source.node_id,
        relationship,
        target.node_id,
        evidence=(EvidenceReference(
            source="call_resolution_index",
            record_kind="call",
            occurrence=0,
            locator={"call_name": "helper"},
            line=None,
        ),),
    )


def test_import_edges_follow_the_binding_target(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/auth.py": "def helper():\n    return 1\n",
        "aliased.py": "import pkg.auth as auth\n",
        "plain.py": "import pkg.auth\n",
    })
    auth = _one(graph, "module", qualname="pkg.auth")
    package = _one(graph, "module", qualname="pkg")
    aliased = _by_suffix(graph, "file", "aliased.py")
    plain = _by_suffix(graph, "file", "plain.py")
    assert _edges(graph, "IMPORTS", aliased, auth)
    assert _edges(graph, "IMPORTS", aliased, package) == []
    assert _edges(graph, "BINDS", aliased) == []
    assert _edges(graph, "IMPORTS", plain, package)
    assert _edges(graph, "IMPORTS", plain, auth) == []
    assert _edges(graph, "BINDS", plain) == []
    assert _import_metadata(_edges(graph, "IMPORTS", aliased, auth)[0]) == {
        "binding_kind": "imported_module",
        "imported_module": "pkg.auth",
        "bound_module": "pkg.auth",
        "local_name": "auth",
        "imported_file": "pkg/auth.py",
        "statement_symbol": None,
        "level": 0,
    }
    assert _import_metadata(_edges(graph, "IMPORTS", plain, package)[0]) == {
        "binding_kind": "imported_module",
        "imported_module": "pkg.auth",
        "bound_module": "pkg",
        "local_name": "pkg",
        "imported_file": "pkg/auth.py",
        "statement_symbol": None,
        "level": 0,
    }


def test_from_import_submodule_records_the_bound_module(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/auth.py": "VALUE = 1\n",
        "app.py": "from pkg import auth\n",
    })
    app = _by_suffix(graph, "file", "app.py")
    package = _one(graph, "module", qualname="pkg")
    auth = _one(graph, "module", qualname="pkg.auth")
    imports = _edges(graph, "IMPORTS", app, auth)
    assert len(imports) == 1
    assert _edges(graph, "IMPORTS", app, package) == []
    assert _edges(graph, "BINDS") == []
    assert _import_metadata(imports[0]) == {
        "binding_kind": "imported_module",
        "imported_module": "pkg",
        "bound_module": "pkg.auth",
        "local_name": "auth",
        "imported_file": "pkg/__init__.py",
        "statement_symbol": "auth",
        "level": 0,
    }
    assert graph.validate() == ()


def test_from_import_symbol_shares_metadata_on_both_edges(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "def auth():\n    return 1\n",
        "app.py": "from pkg import auth\n",
    })
    app = _by_suffix(graph, "file", "app.py")
    package = _one(graph, "module", qualname="pkg")
    function = _one(graph, "function", qualname="auth")
    imports = _edges(graph, "IMPORTS", app, package)
    binds = _edges(graph, "BINDS", app, function)
    assert len(imports) == 1
    assert len(binds) == 1
    expected = {
        "binding_kind": "imported_symbol",
        "imported_module": "pkg",
        "bound_module": None,
        "local_name": "auth",
        "imported_file": "pkg/__init__.py",
        "statement_symbol": "auth",
        "level": 0,
    }
    assert _import_metadata(imports[0]) == expected
    assert _import_metadata(binds[0]) == expected
    assert graph.validate() == ()


def test_dotted_from_import_keeps_the_symbol_and_module(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/auth.py": "def login():\n    return 1\n",
        "app.py": "from pkg.auth import login\n",
    })
    app = _by_suffix(graph, "file", "app.py")
    auth = _one(graph, "module", qualname="pkg.auth")
    login = _one(graph, "function", qualname="login")
    imports = _edges(graph, "IMPORTS", app, auth)
    binds = _edges(graph, "BINDS", app, login)
    assert len(imports) == 1
    assert len(binds) == 1
    expected = {
        "binding_kind": "imported_symbol",
        "imported_module": "pkg.auth",
        "bound_module": None,
        "local_name": "login",
        "imported_file": "pkg/auth.py",
        "statement_symbol": "login",
        "level": 0,
    }
    assert _import_metadata(imports[0]) == expected
    assert _import_metadata(binds[0]) == expected
    assert graph.validate() == ()


def test_relative_dotted_import_keeps_the_absolute_module_and_level(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/app.py": "from .services.auth import login\n",
        "pkg/services/auth.py": "def login():\n    return 1\n",
    })
    app = _by_suffix(graph, "file", "pkg/app.py")
    auth = _one(graph, "module", qualname="pkg.services.auth")
    login = _one(graph, "function", qualname="login")
    imports = _edges(graph, "IMPORTS", app, auth)
    binds = _edges(graph, "BINDS", app, login)
    assert len(imports) == 1
    assert len(binds) == 1
    expected = {
        "binding_kind": "imported_symbol",
        "imported_module": "pkg.services.auth",
        "bound_module": None,
        "local_name": "login",
        "imported_file": "pkg/services/auth.py",
        "statement_symbol": "login",
        "level": 1,
    }
    assert _import_metadata(imports[0]) == expected
    assert _import_metadata(binds[0]) == expected
    assert imports[0].evidence[0].locator["statement_module"] == "services.auth"
    assert graph.validate() == ()


def test_unresolved_relative_dotted_import_keeps_level_without_an_edge(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/app.py": "from .services.missing import login\n",
    })
    unresolved = [
        item for item in graph.unresolved
        if item.relationship_id.startswith("unresolved:IMPORTS:")
    ]
    assert len(unresolved) == 1
    assert unresolved[0].relationship == "IMPORTS"
    assert unresolved[0].reason == "submodule_not_found"
    assert _import_metadata(unresolved[0]) == {
        "binding_kind": None,
        "imported_module": "pkg.services.missing",
        "bound_module": None,
        "local_name": "login",
        "imported_file": None,
        "statement_symbol": "login",
        "level": 1,
    }
    assert unresolved[0].metadata["status"] == "unresolved"
    assert unresolved[0].evidence[0].locator["statement_module"] == "services.missing"
    assert _edges(graph, "IMPORTS") == []
    assert _edges(graph, "BINDS") == []
    assert graph.validate() == ()


def test_merged_import_edge_preserves_all_evidence(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/auth.py": "def login():\n    return 1\n",
        "pkg/other.py": "def fetch():\n    return 2\n",
        "app.py": (
            "import pkg.auth\n"
            "import pkg.other\n"
        ),
    })
    app = _by_suffix(graph, "file", "app.py")
    package = _one(graph, "module", qualname="pkg")
    auth = _one(graph, "module", qualname="pkg.auth")
    other = _one(graph, "module", qualname="pkg.other")
    imports = _edges(graph, "IMPORTS", app, package)
    assert len(imports) == 1
    edge = imports[0]
    assert len(edge.evidence) == 2
    assert [item.locator["statement_module"] for item in edge.evidence] == [
        "pkg.auth",
        "pkg.other",
    ]
    assert [item.line for item in edge.evidence] == [1, 2]
    assert edge.metadata["imported_module"] == "pkg.auth"
    assert edge.metadata["bound_module"] == "pkg"
    assert edge.metadata["local_name"] == "pkg"
    assert edge.metadata["imported_file"] == "pkg/auth.py"
    assert edge.metadata["level"] == 0
    assert _edges(graph, "IMPORTS", app, auth) == []
    assert _edges(graph, "IMPORTS", app, other) == []
    assert graph.validate() == ()


def _make_graph(nodes, edges, incoming, outgoing, ambiguous=(), unresolved=(), external=(), warnings=(), statistics=None, metadata=None):
    metadata = metadata or _metadata()
    if statistics is None:
        statistics = _statistics_for(
            nodes,
            edges,
            ambiguous=ambiguous,
            unresolved=unresolved,
            external=external,
            warnings=warnings,
            builtin=metadata.builtin_calls,
        )
    from Codepilot import RepositoryGraph
    return RepositoryGraph(
        nodes,
        edges,
        incoming,
        outgoing,
        ambiguous,
        unresolved,
        external,
        warnings,
        metadata,
        statistics,
    )


def test_validate_reports_missing_endpoints():
    source, target = _sample_nodes()
    edge = _sample_edge(source, target)
    graph = _make_graph((source,), (edge,), {}, {source.node_id: (edge,)})
    assert any(item.code == "missing_edge_endpoint" for item in graph.validate())


def test_validate_reports_duplicate_node_and_edge_ids():
    source, target = _sample_nodes()
    duplicate = GraphNode(
        source.node_id,
        "function",
        "main",
        "a.py",
        "a",
        "main",
        4,
        5,
        {},
    )
    edge = _sample_edge(source, target)
    copied = _sample_edge(source, target)
    graph = _make_graph(
        (source, duplicate, target),
        (edge, copied),
        {target.node_id: (edge,)},
        {source.node_id: (edge,)},
    )
    codes = [item.code for item in graph.validate()]
    assert "duplicate_node_id" in codes
    assert "duplicate_edge_id" in codes
    assert graph.get_node(source.node_id) is source


def test_validate_reports_duplicate_logical_edges():
    source, target = _sample_nodes()
    first = _sample_edge(source, target, edge_id="edge-1")
    second = _sample_edge(source, target, edge_id="edge-2")
    graph = _make_graph(
        (source, target),
        (first, second),
        {target.node_id: (first, second)},
        {source.node_id: (first, second)},
    )
    assert any(item.code == "duplicate_logical_edge" for item in graph.validate())


def test_validate_reports_index_mismatches_and_identity():
    source, target = _sample_nodes()
    edge = _sample_edge(source, target)
    other = _sample_edge(source, target)
    missing_in = _make_graph(
        (source, target),
        (edge,),
        {},
        {source.node_id: (edge,)},
    )
    missing_out = _make_graph(
        (source, target),
        (edge,),
        {target.node_id: (edge,)},
        {},
    )
    copied = _make_graph(
        (source, target),
        (edge,),
        {target.node_id: (other,)},
        {source.node_id: (edge,)},
    )
    assert any(item.code == "incoming_mismatch" for item in missing_in.validate())
    assert any(item.code == "outgoing_mismatch" for item in missing_out.validate())
    assert any(item.code == "index_identity" for item in copied.validate())
    assert copied.get_incoming(target.node_id)[0] is other


def test_validate_reports_ambiguous_candidates_and_evidence_schema():
    source, _target = _sample_nodes()
    ambiguous = AmbiguousRelationship(
        "ambiguous:IMPORTS:0",
        "IMPORTS",
        source.node_id,
        (RelationshipCandidate("function:a.py:main:1:3", "function", {"qualname": "main"}),),
        "ambiguous_symbol",
        evidence=(EvidenceReference(
            "import_binding_index",
            "binding",
            0,
            {"statement_module": "lib"},
        ),),
    )
    bad_evidence = GraphEdge(
        "CALLS::a=>b",
        source.node_id,
        "CALLS",
        source.node_id,
        evidence=(EvidenceReference(
            "memory",
            "symbol",
            -1,
            {"file_path": "a.py"},
        ),),
    )
    graph = _make_graph(
        (source,),
        (bad_evidence,),
        {source.node_id: (bad_evidence,)},
        {source.node_id: (bad_evidence,)},
        ambiguous=(ambiguous,),
    )
    codes = [item.code for item in graph.validate()]
    assert "ambiguous_candidates" in codes
    assert "evidence_schema" in codes


def _binding_evidence(occurrence=0):
    return EvidenceReference(
        "import_binding_index",
        "binding",
        occurrence,
        {"statement_module": "pkg", "symbol": "auth"},
        line=1,
    )


def _split_ambiguous(relationship, candidates, relationship_id, source_node_id="file:app.py", evidence=None):
    return AmbiguousRelationship(
        relationship_id,
        relationship,
        source_node_id,
        candidates,
        "ambiguous_submodule_or_symbol",
        evidence=(evidence if evidence is not None else _binding_evidence(),),
    )


def _module_candidate(node_id="module:pkg.auth"):
    return RelationshipCandidate(
        node_id,
        "module",
        {"module": node_id.split(":", 1)[1], "kind": "module"},
    )


def _symbol_candidate(node_id="function:pkg/__init__.py:auth:1:2"):
    return RelationshipCandidate(
        node_id,
        "function",
        {"qualname": "auth", "kind": "function"},
    )


def _graph_with_ambiguous(*records):
    source, _target = _sample_nodes()
    return _make_graph((source,), (), {}, {}, ambiguous=records)


def _validation_codes(graph):
    return [item.code for item in graph.validate()]


def test_validate_rejects_two_binds_records_sharing_evidence():
    graph = _graph_with_ambiguous(
        _split_ambiguous(
            "BINDS",
            (_symbol_candidate(),),
            "ambiguous:BINDS:0",
        ),
        _split_ambiguous(
            "BINDS",
            (_symbol_candidate("function:pkg/auth.py:auth:1:2"),),
            "ambiguous:BINDS:1",
        ),
    )
    assert _validation_codes(graph) == [
        "ambiguous_candidates",
        "ambiguous_candidates",
    ]


def test_validate_rejects_two_imports_records_sharing_evidence():
    graph = _graph_with_ambiguous(
        _split_ambiguous(
            "IMPORTS",
            (_module_candidate(),),
            "ambiguous:IMPORTS:0",
        ),
        _split_ambiguous(
            "IMPORTS",
            (_module_candidate("module:pkg.other"),),
            "ambiguous:IMPORTS:1",
        ),
    )
    assert _validation_codes(graph) == [
        "ambiguous_candidates",
        "ambiguous_candidates",
    ]


def test_validate_rejects_split_import_with_different_sources():
    graph = _graph_with_ambiguous(
        _split_ambiguous(
            "IMPORTS",
            (_module_candidate(),),
            "ambiguous:IMPORTS:0",
            source_node_id="file:app.py",
        ),
        _split_ambiguous(
            "BINDS",
            (_symbol_candidate(),),
            "ambiguous:BINDS:0",
            source_node_id="file:other.py",
        ),
    )
    assert _validation_codes(graph) == [
        "ambiguous_candidates",
        "ambiguous_candidates",
    ]


def test_validate_rejects_split_import_with_different_evidence_occurrences():
    graph = _graph_with_ambiguous(
        _split_ambiguous(
            "IMPORTS",
            (_module_candidate(),),
            "ambiguous:IMPORTS:0",
            evidence=_binding_evidence(0),
        ),
        _split_ambiguous(
            "BINDS",
            (_symbol_candidate(),),
            "ambiguous:BINDS:1",
            evidence=_binding_evidence(1),
        ),
    )
    assert _validation_codes(graph) == [
        "ambiguous_candidates",
        "ambiguous_candidates",
    ]


def test_validate_rejects_split_import_with_duplicate_candidate_identities():
    module = _module_candidate()
    graph = _graph_with_ambiguous(
        _split_ambiguous(
            "IMPORTS",
            (module, module),
            "ambiguous:IMPORTS:0",
        ),
        _split_ambiguous(
            "BINDS",
            (_symbol_candidate(),),
            "ambiguous:BINDS:0",
        ),
    )
    assert _validation_codes(graph) == [
        "ambiguous_candidates",
        "ambiguous_candidates",
    ]


def test_validate_accepts_split_imports_and_binds_pair():
    graph = _graph_with_ambiguous(
        _split_ambiguous(
            "IMPORTS",
            (_module_candidate(),),
            "ambiguous:IMPORTS:0",
        ),
        _split_ambiguous(
            "BINDS",
            (_symbol_candidate(),),
            "ambiguous:BINDS:0",
        ),
    )
    assert graph.validate() == ()


def test_candidate_locator_rejects_non_mapping_and_nested_values():
    with pytest.raises(TypeError, match="candidate locator must be a mapping"):
        RelationshipCandidate("function:a.py:main:1:3", "function", "pkg.auth")
    with pytest.raises(TypeError, match="JSON scalars"):
        RelationshipCandidate(
            "function:a.py:main:1:3",
            "function",
            {"names": ["main", "other"]},
        )
    valid = RelationshipCandidate(
        "function:a.py:main:1:3",
        "function",
        {"qualname": "main", "start_line": 1, "file_path": None},
    )
    assert valid.to_dict()["locator"] == {
        "qualname": "main",
        "start_line": 1,
        "file_path": None,
    }


def test_validate_reports_malformed_candidate_locators():
    source, _target = _sample_nodes()
    non_mapping = RelationshipCandidate("n1", "function", {"qualname": "main"})
    nested = RelationshipCandidate("n2", "function", {"qualname": "helper"})
    object.__setattr__(non_mapping, "locator", "pkg.auth")
    object.__setattr__(nested, "locator", {"names": ["main", "other"]})
    ambiguous = AmbiguousRelationship(
        "ambiguous:IMPORTS:0",
        "IMPORTS",
        source.node_id,
        (non_mapping, nested),
        "ambiguous_symbol",
        evidence=(EvidenceReference(
            "import_binding_index",
            "binding",
            0,
            {"statement_module": "lib"},
        ),),
    )
    graph = _make_graph(
        (source,),
        (),
        {},
        {},
        ambiguous=(ambiguous,),
    )
    problems = graph.validate()
    locator_problems = [item for item in problems if item.code == "candidate_locator"]
    assert len(locator_problems) == 2
    assert all(isinstance(item, GraphValidationProblem) for item in locator_problems)


def test_validate_reports_statistics_mismatch():
    source, target = _sample_nodes()
    edge = _sample_edge(source, target)
    graph = _make_graph(
        (source, target),
        (edge,),
        {target.node_id: (edge,)},
        {source.node_id: (edge,)},
        statistics=GraphStatistics(
            node_count=0,
            edge_count=0,
            nodes_by_type={"file": 0},
            edges_by_relationship={"CALLS": 0},
            ambiguous_count=0,
            unresolved_count=0,
            external_count=0,
            warning_count=0,
            stdlib_external_count=0,
            builtin_call_count=0,
        ),
    )
    assert any(item.code == "statistics_mismatch" for item in graph.validate())
    assert graph.statistics.node_count == 0


def test_relative_backslash_paths_become_posix(tmp_path):
    graph = build_repository_graph(
        [{"file_path": "pkg\\auth.py"}],
        repository_root=str(tmp_path),
    )
    assert _one(graph, "file").file_path == "pkg/auth.py"


def test_call_resolution_index_can_be_omitted_without_dropping_symbols(tmp_path):
    results, symbols, modules, bindings, _calls = _prepare(tmp_path, {
        "mod.py": "def helper():\n    return missing()\n",
    })
    graph = build_repository_graph(
        results,
        symbols,
        modules,
        bindings,
        repository_root=results.root,
        validation_mode="strict",
    )
    assert _one(graph, "function", qualname="helper")
    assert graph.unresolved == ()
    warning = next(item for item in graph.warnings if item.code == "missing_index")
    assert warning.severity == "warning"
    assert dict(warning.provenance) == {
        "source": "call_resolution_index",
        "record_kind": None,
        "occurrence": None,
    }
    assert graph.metadata.analysis_complete is False


class _StatView:
    def __init__(self, base, **overrides):
        self._base = base
        self._overrides = overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._base, name)


def _empty_indexes():
    return (
        SymbolIndex([], {}, {}),
        ModuleIndex([], {}),
        ImportBindingIndex([], {}, {}),
        CallResolutionIndex([], {}, {}),
    )


def test_public_graph_attributes_cannot_be_reassigned(tmp_path):
    graph, _results = _graph(tmp_path, {"a.py": "x = 1\n"})
    for name in (
        "nodes",
        "edges",
        "incoming",
        "outgoing",
        "ambiguous",
        "unresolved",
        "external",
        "warnings",
        "metadata",
        "statistics",
        "nodes_by_id",
        "edges_by_id",
    ):
        with pytest.raises(AttributeError):
            setattr(graph, name, ())
    with pytest.raises(TypeError):
        graph.nodes[0] = None
    with pytest.raises(TypeError):
        graph.edges[0] = None
    with pytest.raises(TypeError):
        graph.incoming["missing"] = ()
    with pytest.raises(TypeError):
        graph.outgoing["missing"] = ()
    with pytest.raises(TypeError):
        graph.nodes_by_id["missing"] = None
    with pytest.raises(TypeError):
        graph.edges_by_id["missing"] = None


def test_fingerprint_rejects_descriptor_identity_mismatch(tmp_path, monkeypatch):
    path = tmp_path / "a.py"
    path.write_text("value = 1\n", encoding="utf-8")
    real_fstat = os.fstat

    def fake_fstat(descriptor):
        info = real_fstat(descriptor)
        return _StatView(info, st_ino=info.st_ino + 1)

    monkeypatch.setattr(os, "fstat", fake_fstat)
    symbols, modules, bindings, calls = _empty_indexes()
    graph = build_repository_graph(
        [{"file_path": str(path)}],
        symbols,
        modules,
        bindings,
        calls,
        repository_root=str(tmp_path),
    )
    node = _one(graph, "file")
    assert node.metadata["sha256"] is None
    assert node.metadata["size"] is None
    assert node.metadata["modified_at"] is None


def test_fingerprint_rejects_symlink(tmp_path, monkeypatch):
    path = tmp_path / "a.py"
    path.write_text("value = 1\n", encoding="utf-8")
    real_lstat = os.lstat
    real_open = os.open
    opened = []

    def fake_lstat(target):
        info = real_lstat(target)
        if os.path.normcase(os.path.abspath(os.fspath(target))) == os.path.normcase(os.path.abspath(path)):
            return _StatView(info, st_mode=stat.S_IFLNK | 0o777)
        return info

    def fake_open(target, *args, **kwargs):
        opened.append(os.fspath(target))
        return real_open(target, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", fake_lstat)
    monkeypatch.setattr(os, "open", fake_open)
    symbols, modules, bindings, calls = _empty_indexes()
    graph = build_repository_graph(
        [{"file_path": str(path)}],
        symbols,
        modules,
        bindings,
        calls,
        repository_root=str(tmp_path),
    )
    node = _one(graph, "file")
    assert node.metadata["sha256"] is None
    assert node.metadata["size"] is None
    assert node.metadata["modified_at"] is None
    assert opened == []


def test_fingerprint_rejects_change_during_read(tmp_path, monkeypatch):
    path = tmp_path / "a.py"
    path.write_text("value = 1\n", encoding="utf-8")
    real_fstat = os.fstat
    seen = {"count": 0}

    def fake_fstat(descriptor):
        info = real_fstat(descriptor)
        seen["count"] += 1
        if seen["count"] >= 2:
            return _StatView(info, st_mtime_ns=info.st_mtime_ns + 1)
        return info

    monkeypatch.setattr(os, "fstat", fake_fstat)
    symbols, modules, bindings, calls = _empty_indexes()
    graph = build_repository_graph(
        [{"file_path": str(path)}],
        symbols,
        modules,
        bindings,
        calls,
        repository_root=str(tmp_path),
    )
    node = _one(graph, "file")
    assert node.metadata["sha256"] is None
    assert node.metadata["size"] is None
    assert node.metadata["modified_at"] is None


def test_unimportable_file_keeps_direct_symbol_ownership(tmp_path):
    graph, _results = _graph(tmp_path, {
        "bad-name.py": "def helper():\n    return 1\n",
    })
    source = _by_suffix(graph, "file", "bad-name.py")
    helper = _one(graph, "function", qualname="helper")
    assert _edges(graph, "OWNS", source, helper)
    assert _edges(graph, "DEFINES") == []
    assert graph.metadata.analysis_complete is True


def test_multiple_module_records_keep_file_ownership_and_ambiguous_defines(tmp_path):
    shared = tmp_path / "shared.py"
    shared.write_text("def helper():\n    return 1\n", encoding="utf-8")
    results = analyze_repository(str(tmp_path))
    symbols = build_symbol_index(results)
    path = str(shared)
    alpha = {
        "file_path": path,
        "module": "alpha",
        "package": "",
        "kind": "module",
        "status": "unique",
        "reason": None,
    }
    beta = {
        "file_path": path,
        "module": "beta",
        "package": "",
        "kind": "module",
        "status": "unique",
        "reason": None,
    }
    graph = build_repository_graph(
        results,
        symbols,
        ModuleIndex([alpha, beta], {"alpha": [alpha], "beta": [beta]}),
        ImportBindingIndex([], {}, {}),
        CallResolutionIndex([], {}, {}),
        repository_root=results.root,
    )
    source = _by_suffix(graph, "file", "shared.py")
    helper = _one(graph, "function", qualname="helper")
    assert _edges(graph, "OWNS", source, helper)
    assert _edges(graph, "DEFINES") == []
    ambiguous = [
        item for item in graph.ambiguous if item.relationship == "DEFINES"
    ]
    assert len(ambiguous) == 1
    assert len(ambiguous[0].candidates) == 2
    assert graph.metadata.analysis_complete is True


def test_missing_file_node_warns_and_marks_analysis_incomplete(tmp_path):
    symbol = {
        "name": "helper",
        "kind": "function",
        "qualname": "helper",
        "file_path": str(tmp_path / "a.py"),
        "start_line": 1,
        "end_line": 1,
    }
    graph = build_repository_graph(
        [],
        SymbolIndex([symbol], {"helper": [symbol]}, {"helper": [symbol]}),
        ModuleIndex([], {}),
        ImportBindingIndex([], {}, {}),
        CallResolutionIndex([], {}, {}),
        repository_root=str(tmp_path),
    )
    assert _edges(graph, "OWNS") == []
    warning = next(item for item in graph.warnings if item.code == "missing_ownership")
    assert warning.severity == "error"
    assert warning.provenance["source"] == "symbol_index"
    assert warning.provenance["record_kind"] == "symbol"
    assert warning.provenance["occurrence"] == 0
    assert graph.metadata.analysis_complete is False


def test_outside_root_record_is_incomplete_and_strict_rejects_it(tmp_path):
    outside = str(tmp_path.parent / "graph-outside-record.py")
    symbols, modules, bindings, calls = _empty_indexes()
    graph = build_repository_graph(
        [{"file_path": outside}],
        symbols,
        modules,
        bindings,
        calls,
        repository_root=str(tmp_path),
    )
    assert graph.nodes == ()
    warning = graph.warnings[0]
    assert warning.code == "path_outside_root"
    assert warning.severity == "error"
    assert dict(warning.provenance) == {
        "source": "analysis_results",
        "record_kind": "file",
        "occurrence": 0,
    }
    assert graph.metadata.analysis_complete is False
    with pytest.raises(GraphConstructionError, match="outside the repository root"):
        build_repository_graph(
            [{"file_path": outside}],
            symbols,
            modules,
            bindings,
            calls,
            repository_root=str(tmp_path),
            validation_mode="strict",
        )


class _DictPayload:
    def __init__(self):
        self.values = {"n": 1}

    def to_dict(self):
        return dict(self.values)


def test_custom_to_dict_object_cannot_bypass_freeze():
    payload = _DictPayload()
    with pytest.raises(TypeError, match="unsupported graph value"):
        _freeze(payload)
    with pytest.raises(TypeError, match="unsupported graph value"):
        GraphNode(
            "file:a.py",
            "file",
            "a.py",
            "a.py",
            None,
            None,
            None,
            None,
            {"payload": payload},
        )
    payload.values["n"] = 2
    assert payload.to_dict() == {"n": 2}


def test_unsupported_mutable_objects_are_rejected():
    with pytest.raises(TypeError, match="unsupported graph value"):
        _freeze(object())
    with pytest.raises(TypeError, match="unsupported graph value"):
        _freeze(bytearray(b"abc"))
    with pytest.raises(TypeError, match="unsupported graph value"):
        GraphEdge(
            "CALLS::a=>b",
            "a",
            "CALLS",
            "b",
            evidence=(),
            metadata={"raw": bytearray(b"abc")},
        )


def test_graph_edge_rejects_invalid_evidence_elements():
    valid = EvidenceReference(
        "symbol_index",
        "symbol",
        0,
        {"file_path": "a.py"},
    )
    with pytest.raises(TypeError, match="EvidenceReference"):
        GraphEdge("CALLS::a=>b", "a", "CALLS", "b", evidence=({"line": 1},))
    with pytest.raises(TypeError, match="EvidenceReference"):
        GraphEdge("CALLS::a=>b", "a", "CALLS", "b", evidence=["not-evidence"])
    with pytest.raises(TypeError, match="EvidenceReference"):
        UnresolvedRelationship(
            "unresolved:call:0",
            "CALLS",
            "unknown_name",
            "a",
            evidence=({"line": 1},),
        )
    with pytest.raises(TypeError, match="EvidenceReference"):
        ExternalDependency(
            "external:os",
            "os",
            None,
            None,
            "a.py",
            1,
            False,
            evidence=("os",),
        )
    edge = GraphEdge(
        "CALLS::a=>b",
        "a",
        "CALLS",
        "b",
        evidence=(valid,),
    )
    assert edge.evidence == (valid,)
    assert isinstance(edge.evidence, tuple)


def test_evidence_locator_is_immutable():
    locator = {
        "file_path": "a.py",
        "names": ["helper"],
        "nested": {"kind": "function"},
    }
    evidence = EvidenceReference(
        "symbol_index",
        "symbol",
        0,
        locator,
        1,
    )
    locator["file_path"] = "changed.py"
    locator["names"].append("other")
    locator["nested"]["kind"] = "class"
    assert evidence.locator["file_path"] == "a.py"
    assert evidence.locator["names"] == ("helper",)
    assert evidence.locator["nested"]["kind"] == "function"
    with pytest.raises(TypeError):
        evidence.locator["file_path"] = "b.py"
    with pytest.raises(TypeError):
        evidence.locator["names"][0] = "other"
    with pytest.raises(TypeError):
        evidence.locator["nested"]["kind"] = "class"


def test_original_containers_do_not_mutate_graph_records():
    node_metadata = {"tags": ["kept"], "info": {"size": 1}, "flags": {"a", "b"}}
    node = GraphNode(
        "file:a.py",
        "file",
        "a.py",
        "a.py",
        None,
        None,
        None,
        None,
        node_metadata,
    )
    edge_metadata = {"binding_kind": "import", "aliases": ["auth"]}
    edge = GraphEdge(
        "IMPORTS::a=>b",
        "file:a.py",
        "IMPORTS",
        "module:b",
        evidence=(),
        metadata=edge_metadata,
    )
    context = {"index": 0, "record_kind": "file", "notes": ["outside"]}
    provenance = {
        "source": "analysis_results",
        "record_kind": "file",
        "occurrence": 0,
    }
    warning = GraphWarning(
        "warning:path_outside_root:1",
        "path_outside_root",
        "error",
        "outside",
        provenance,
        context,
    )
    indexes = {"symbol_index": True, "detail": {"present": True}}
    builtin = EvidenceReference(
        "call_resolution_index",
        "call",
        0,
        {"call_expression": "len"},
    )
    calls = [builtin]
    metadata = GraphMetadata(
        repository_root="root",
        validation_mode="best_effort",
        analysis_complete=True,
        repository_complete=True,
        truncated=False,
        indexes=indexes,
        builtin_calls=calls,
    )
    node_metadata["tags"].append("added")
    node_metadata["info"]["size"] = 9
    node_metadata["flags"].add("c")
    edge_metadata["aliases"].append("pkg")
    context["notes"].append("changed")
    provenance["occurrence"] = 4
    indexes["detail"]["present"] = False
    calls.append(builtin)
    assert node.metadata["tags"] == ("kept",)
    assert node.metadata["info"]["size"] == 1
    assert node.metadata["flags"] == frozenset({"a", "b"})
    assert edge.metadata["aliases"] == ("auth",)
    assert warning.context["notes"] == ("outside",)
    assert warning.provenance["occurrence"] == 0
    assert metadata.indexes["detail"]["present"] is True
    assert metadata.builtin_calls == (builtin,)
    with pytest.raises(TypeError):
        node.metadata["info"]["size"] = 3
    with pytest.raises(TypeError):
        edge.metadata["aliases"][0] = "pkg"
    with pytest.raises(TypeError):
        warning.context["notes"] = ()
    with pytest.raises(TypeError):
        metadata.indexes["detail"]["present"] = False
    with pytest.raises(TypeError):
        metadata.builtin_calls[0] = None
    encoded = json.dumps(node.to_dict(), sort_keys=True)
    assert json.loads(encoded)["metadata"]["flags"] == ["a", "b"]
    assert node.to_dict() == node.to_dict()


def test_built_graph_nested_records_stay_immutable_and_serializable(tmp_path):
    graph, _results = _graph(tmp_path, {
        "pkg/auth.py": "def helper():\n    return 1\n",
        "app.py": "from pkg.auth import helper\nhelper()\n",
    })
    file_node = _by_suffix(graph, "file", "app.py")
    edge = graph.edges[0]
    evidence = edge.evidence[0]
    with pytest.raises(TypeError):
        file_node.metadata["sha256"] = "tampered"
    with pytest.raises(TypeError):
        edge.metadata["added"] = True
    with pytest.raises(TypeError):
        evidence.locator["file_path"] = "tampered.py"
    with pytest.raises(AttributeError):
        graph.nodes = ()
    first = json.dumps(graph.to_dict(), sort_keys=True)
    second = json.dumps(graph.to_dict(), sort_keys=True)
    assert first == second
    assert graph.to_dict()["metadata"]["schema_version"] == 1


@dataclass(frozen=True)
class _MutableMetadata(GraphMetadata):
    extra: object = None

    def __post_init__(self):
        super().__post_init__()
        extra = [] if self.extra is None else self.extra
        object.__setattr__(self, "extra", extra)


@dataclass(frozen=True)
class _MutableStatistics(GraphStatistics):
    extra: object = None

    def __post_init__(self):
        super().__post_init__()
        extra = [] if self.extra is None else self.extra
        object.__setattr__(self, "extra", extra)


@dataclass(frozen=True)
class _MutableEvidence(EvidenceReference):
    extra: object = None

    def __post_init__(self):
        super().__post_init__()
        extra = [] if self.extra is None else self.extra
        object.__setattr__(self, "extra", extra)

    def to_dict(self):
        return {"bypassed": True, "extra": list(self.extra)}


def test_graph_record_subclasses_are_rejected():
    record = _MutableEvidence(
        "symbol_index",
        "symbol",
        0,
        {"file_path": "a.py"},
        extra=["kept"],
    )
    record.extra.append("changed")
    assert record.extra == ["kept", "changed"]
    with pytest.raises(TypeError, match="unsupported graph value"):
        _freeze(record)
    with pytest.raises(TypeError, match="EvidenceReference"):
        GraphEdge("CALLS::a=>b", "a", "CALLS", "b", evidence=(record,))
    with pytest.raises(TypeError, match="EvidenceReference"):
        _as_record_tuple((record,), EvidenceReference, "evidence")
    with pytest.raises(TypeError, match="unsupported graph value"):
        _plain(record)
    assert record.to_dict() == {"bypassed": True, "extra": ["kept", "changed"]}
    with pytest.raises(TypeError, match="unsupported graph value"):
        _plain(_MutableText("symbol_index"))

    evidence = EvidenceReference(
        "symbol_index",
        "symbol",
        0,
        {"file_path": "a.py"},
        None,
    )
    node = GraphNode(
        "file:a.py",
        "file",
        None,
        "a.py",
        None,
        None,
        None,
        None,
        {},
    )
    edge = GraphEdge(
        "IMPORTS::a=>b",
        "file:a.py",
        "IMPORTS",
        "module:b",
        evidence=(evidence,),
    )
    candidate = RelationshipCandidate(None, "module", {"module": "pkg"})
    ambiguous = AmbiguousRelationship(
        "ambiguous:IMPORTS:0",
        None,
        None,
        (candidate,),
        None,
    )
    unresolved = UnresolvedRelationship(
        "unresolved:call:0",
        "CALLS",
        "unknown_name",
        None,
    )
    external = ExternalDependency(
        "external:os",
        "os",
        None,
        None,
        None,
        None,
        False,
    )
    warning = GraphWarning(
        "warning:missing_index:1",
        "missing_index",
        "warning",
        "missing",
    )
    metadata = _metadata()
    statistics = GraphStatistics(
        0,
        0,
        {"file": 0},
        {"CALLS": 0},
        0,
        0,
        0,
        0,
        0,
        0,
    )
    problem = GraphValidationProblem("missing_edge_endpoint", "missing")
    for item in (
        evidence,
        node,
        edge,
        candidate,
        ambiguous,
        unresolved,
        external,
        warning,
        metadata,
        statistics,
        problem,
    ):
        assert _freeze(item) is item
        encoded = json.dumps(_plain(item), sort_keys=True)
        assert encoded == json.dumps(json.loads(encoded), sort_keys=True)

    class _MutableAdjacencyKey:
        def __init__(self):
            self.payload = []

        def __hash__(self):
            return 1

        def __eq__(self, other):
            return isinstance(other, _MutableAdjacencyKey)

    with pytest.raises(TypeError, match="unsupported mapping key"):
        _make_graph((node,), (edge,), {_MutableAdjacencyKey(): (edge,)}, {})
    with pytest.raises(TypeError, match="unsupported mapping key"):
        _make_graph((node,), (edge,), {1: (edge,)}, {})
    with pytest.raises(TypeError, match="unsupported mapping key"):
        _make_graph((node,), (edge,), {_MutableText(node.node_id): (edge,)}, {})

    bad_metadata = _MutableMetadata(
        repository_root="root",
        validation_mode="best_effort",
        analysis_complete=True,
        repository_complete=True,
        truncated=False,
        indexes={
            "symbol_index": True,
            "module_index": True,
            "import_binding_index": True,
            "call_resolution_index": True,
        },
        extra=["kept"],
    )
    bad_statistics = _MutableStatistics(
        1,
        1,
        {"file": 1},
        {"IMPORTS": 1},
        0,
        0,
        0,
        0,
        0,
        0,
        extra=["kept"],
    )
    bad_metadata.extra.append("changed")
    bad_statistics.extra.append("changed")
    with pytest.raises(TypeError, match="GraphMetadata"):
        _make_graph((node,), (edge,), {}, {node.node_id: (edge,)}, metadata=bad_metadata)
    with pytest.raises(TypeError, match="GraphStatistics"):
        _make_graph(
            (node,),
            (edge,),
            {},
            {node.node_id: (edge,)},
            statistics=bad_statistics,
        )


class _MutableKey:
    def __init__(self):
        self.payload = {"n": 1}

    def __hash__(self):
        return 1

    def __eq__(self, other):
        return isinstance(other, _MutableKey)


class _MutableText(str):
    def __new__(cls, text):
        return str.__new__(cls, text)

    def __init__(self, text):
        self.extra = []


def test_mapping_keys_must_be_strings():
    key = _MutableKey()
    with pytest.raises(TypeError, match="unsupported mapping key: _MutableKey"):
        _freeze({key: "value"})
    key.payload["n"] = 2
    for bad_key in (1, True, None, ("a",), b"a"):
        with pytest.raises(TypeError, match="unsupported mapping key"):
            _freeze({bad_key: "value"})
    frozen = _freeze({
        "name": "auth",
        "present": True,
        "size": 2,
        "sha256": None,
        "nested": {"kind": "module"},
    })
    plain = _plain(frozen)
    assert list(plain) == ["name", "present", "size", "sha256", "nested"]
    encoded = json.dumps(plain, sort_keys=True)
    assert json.loads(encoded) == {
        "name": "auth",
        "nested": {"kind": "module"},
        "present": True,
        "sha256": None,
        "size": 2,
    }
    assert encoded == json.dumps(_plain(frozen), sort_keys=True)


def test_scalar_fields_reject_mutable_values():
    locator = {"file_path": "a.py"}
    with pytest.raises(TypeError, match="source must be a string"):
        EvidenceReference(_MutableText("symbol_index"), "symbol", 0, locator)
    with pytest.raises(TypeError, match="record_kind must be a string"):
        EvidenceReference("symbol_index", bytearray(b"symbol"), 0, locator)
    with pytest.raises(TypeError, match="code must be a string"):
        GraphValidationProblem(["missing"], "broken")
    with pytest.raises(TypeError, match="message must be a string"):
        GraphValidationProblem("missing", {"text": "broken"})
    with pytest.raises(TypeError, match="node_id must be a string"):
        GraphNode(bytearray(b"id"), "file", None, None, None, None, None, None)
    with pytest.raises(TypeError, match="relationship must be a string"):
        GraphEdge("e", "a", ["CALLS"], "b")
    with pytest.raises(TypeError, match="candidate_type must be a string"):
        RelationshipCandidate("n", {"kind": "function"}, {})
    with pytest.raises(TypeError, match="reason must be a string or None"):
        AmbiguousRelationship("id", "IMPORTS", "a", (), bytearray(b"why"))
    with pytest.raises(TypeError, match="reason must be a string or None"):
        UnresolvedRelationship("id", "CALLS", [], "a")
    with pytest.raises(TypeError, match="is_stdlib must be a boolean"):
        ExternalDependency("id", "os", None, None, "a.py", 1, "yes")
    with pytest.raises(TypeError, match="severity must be a string"):
        GraphWarning("id", "code", {"level": 1}, "message")
    with pytest.raises(TypeError, match="analysis_complete must be a boolean"):
        GraphMetadata("root", "best_effort", [], True, False, {})
    with pytest.raises(TypeError, match="node_count must be an integer"):
        GraphStatistics(
            bytearray(b"1"),
            0,
            {},
            {},
            0,
            0,
            0,
            0,
            0,
            0,
        )
    evidence = EvidenceReference("symbol_index", "symbol", 0, locator, None)
    problem = GraphValidationProblem("missing_edge_endpoint", "missing")
    node = GraphNode(
        "file:a.py", "file", None, None, None, None, None, None, {}
    )
    assert evidence.line is None
    assert evidence.source == "symbol_index"
    assert node.name is None
    payloads = [
        evidence.to_dict(),
        problem.to_dict(),
        node.to_dict(),
        _metadata().to_dict(),
    ]
    for payload in payloads:
        encoded = json.dumps(payload, sort_keys=True)
        assert encoded == json.dumps(json.loads(encoded), sort_keys=True)
