"""Module-to-file mapping: package names, path identity, ambiguity."""
import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import ModuleIndex, build_module_index, module_facts_for_path


_FIELDS = (
    "file_path",
    "module",
    "package",
    "kind",
    "status",
    "reason",
)


def _result(file_path, **extra):
    result = {"file_path": file_path}
    result.update(extra)
    return result


def _index(root, paths):
    return build_module_index([_result(path) for path in paths], root)


def _assert_record(record, expected):
    assert tuple(record) == _FIELDS
    assert record == expected


def test_top_level_module_has_an_empty_package(tmp_path):
    path = str(tmp_path / "auth.py")
    index = _index(str(tmp_path), [path])
    assert isinstance(index, ModuleIndex)
    _assert_record(index.modules[0], {
        "file_path": path,
        "module": "auth",
        "package": "",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })
    assert module_facts_for_path(str(tmp_path), path) == index.modules[0]
    assert index.lookup_module("auth") == (index.modules[0],)


def test_nested_module_uses_directory_segments_as_packages(tmp_path):
    path = str(tmp_path / "pkg" / "auth.py")
    record = _index(str(tmp_path), [path]).modules[0]
    _assert_record(record, {
        "file_path": path,
        "module": "pkg.auth",
        "package": "pkg",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })


def test_deeper_module_keeps_the_parent_package(tmp_path):
    path = str(tmp_path / "pkg" / "sub" / "service.py")
    record = _index(str(tmp_path), [path]).modules[0]
    _assert_record(record, {
        "file_path": path,
        "module": "pkg.sub.service",
        "package": "pkg.sub",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })


def test_nested_init_is_the_package_module(tmp_path):
    path = str(tmp_path / "pkg" / "__init__.py")
    record = _index(str(tmp_path), [path]).modules[0]
    _assert_record(record, {
        "file_path": path,
        "module": "pkg",
        "package": "pkg",
        "kind": "package",
        "status": "unique",
        "reason": None,
    })
    assert record["package"] == "pkg"
    assert record["package"] != ""


def test_deeper_init_is_that_package(tmp_path):
    path = str(tmp_path / "pkg" / "sub" / "__init__.py")
    record = _index(str(tmp_path), [path]).modules[0]
    _assert_record(record, {
        "file_path": path,
        "module": "pkg.sub",
        "package": "pkg.sub",
        "kind": "package",
        "status": "unique",
        "reason": None,
    })


def test_namespace_package_has_no_file_of_its_own(tmp_path):
    path = str(tmp_path / "pkg" / "sub" / "service.py")
    index = _index(str(tmp_path), [path])
    _assert_record(index.modules[0], {
        "file_path": path,
        "module": "pkg.sub.service",
        "package": "pkg.sub",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })
    assert index.lookup_module("pkg") == ()
    assert index.lookup_module("pkg.sub") == ()


def test_root_init_is_unimportable_and_does_not_parent_siblings(tmp_path):
    root_init = str(tmp_path / "__init__.py")
    auth = str(tmp_path / "auth.py")
    index = build_module_index(
        [_result(root_init), _result(auth)],
        str(tmp_path),
    )
    _assert_record(index.modules[0], {
        "file_path": root_init,
        "module": None,
        "package": None,
        "kind": None,
        "status": "unimportable",
        "reason": "repository_root_init",
    })
    _assert_record(index.modules[1], {
        "file_path": auth,
        "module": "auth",
        "package": "",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })
    assert index.lookup_module("auth") == (index.modules[1],)


def test_module_and_package_with_the_same_name_are_ambiguous(tmp_path):
    module_path = str(tmp_path / "pkg.py")
    package_path = str(tmp_path / "pkg" / "__init__.py")
    index = build_module_index(
        [_result(module_path), _result(package_path)],
        str(tmp_path),
    )
    found = index.lookup_module("pkg")
    assert [record["kind"] for record in found] == ["module", "package"]
    assert [record["file_path"] for record in found] == [module_path, package_path]
    assert [record["status"] for record in found] == ["ambiguous", "ambiguous"]
    assert found[0]["module"] == "pkg"
    assert found[1]["module"] == "pkg"
    assert found[1]["package"] == "pkg"
    assert found[0] is index.modules[0]
    assert found[1] is index.modules[1]
    assert "selected" not in found[0]
    assert "selected" not in found[1]


def test_unrelated_module_stays_unique_beside_an_ambiguous_name(tmp_path):
    module_path = str(tmp_path / "pkg.py")
    package_path = str(tmp_path / "pkg" / "__init__.py")
    other_path = str(tmp_path / "other.py")
    index = build_module_index(
        [_result(module_path), _result(package_path), _result(other_path)],
        str(tmp_path),
    )
    assert [record["status"] for record in index.lookup_module("pkg")] == [
        "ambiguous",
        "ambiguous",
    ]
    other = index.lookup_module("other")
    assert len(other) == 1
    _assert_record(other[0], {
        "file_path": other_path,
        "module": "other",
        "package": "",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })


def test_hyphenated_directory_is_not_renamed(tmp_path):
    path = str(tmp_path / "my-pkg" / "auth.py")
    index = _index(str(tmp_path), [path])
    _assert_record(index.modules[0], {
        "file_path": path,
        "module": None,
        "package": None,
        "kind": None,
        "status": "unimportable",
        "reason": "invalid_identifier",
    })
    assert index.lookup_module("my_pkg.auth") == ()
    assert index.lookup_module("my-pkg.auth") == ()


def test_keyword_component_is_unimportable(tmp_path):
    path = str(tmp_path / "pkg" / "if.py")
    index = _index(str(tmp_path), [path])
    _assert_record(index.modules[0], {
        "file_path": path,
        "module": None,
        "package": None,
        "kind": None,
        "status": "unimportable",
        "reason": "invalid_identifier",
    })
    assert index.lookup_module("pkg.if") == ()


def test_module_name_casing_comes_from_the_file_path(tmp_path):
    widget = str(tmp_path / "Widget.PY")
    database = str(tmp_path / "pkg" / "Database.py")
    index = build_module_index(
        [_result(widget), _result(database)],
        str(tmp_path),
    )
    _assert_record(index.modules[0], {
        "file_path": widget,
        "module": "Widget",
        "package": "",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })
    _assert_record(index.modules[1], {
        "file_path": database,
        "module": "pkg.Database",
        "package": "pkg",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })
    assert index.lookup_module("pkg.database") == ()
    assert index.lookup_module("widget") == ()
    assert index.lookup_module("pkg.Database") == (index.modules[1],)


def test_path_outside_the_root_is_unscoped(tmp_path):
    root = tmp_path / "repo"
    outside = str(tmp_path / "auth.py")
    prefixed_sibling = str(tmp_path / "repo2" / "auth.py")
    index = build_module_index(
        [_result(outside), _result(prefixed_sibling)],
        str(root),
    )
    for record, path in zip(index.modules, (outside, prefixed_sibling)):
        _assert_record(record, {
            "file_path": path,
            "module": None,
            "package": None,
            "kind": None,
            "status": "unscoped",
            "reason": "outside_root",
        })
    assert index.lookup_module("auth") == ()
    assert index.by_module == {}


def test_relative_path_does_not_use_the_working_directory(tmp_path):
    previous = os.getcwd()
    try:
        os.chdir(tmp_path)
        index = build_module_index([_result("auth.py")], str(tmp_path))
    finally:
        os.chdir(previous)
    _assert_record(index.modules[0], {
        "file_path": "auth.py",
        "module": None,
        "package": None,
        "kind": None,
        "status": "unscoped",
        "reason": "outside_root",
    })
    assert index.lookup_module("auth") == ()


def test_non_normalized_path_keeps_its_original_string(tmp_path):
    root = tmp_path / "root"
    original = str(root / "pkg" / ".." / "pkg" / "auth.py")
    assert ".." in original
    index = _index(str(root), [original])
    _assert_record(index.modules[0], {
        "file_path": original,
        "module": "pkg.auth",
        "package": "pkg",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })

    forward = str(root).replace("\\", "/") + "/pkg/auth.py"
    forward_index = _index(str(root), [forward])
    _assert_record(forward_index.modules[0], {
        "file_path": forward,
        "module": "pkg.auth",
        "package": "pkg",
        "kind": "module",
        "status": "unique",
        "reason": None,
    })
    assert forward_index.modules[0]["file_path"] == forward


def test_empty_results_produce_an_empty_index(tmp_path):
    index = build_module_index([], str(tmp_path))
    assert isinstance(index, ModuleIndex)
    assert isinstance(index.modules, tuple)
    assert index.modules == ()
    assert index.by_module == {}
    assert index.lookup_module("auth") == ()


def test_result_order_is_preserved(tmp_path):
    second = str(tmp_path / "b.py")
    first = str(tmp_path / "a.py")
    index = build_module_index(
        [_result(second), _result(first)],
        str(tmp_path),
    )
    assert [record["module"] for record in index.modules] == ["b", "a"]
    assert [record["file_path"] for record in index.modules] == [second, first]


def test_symbol_and_import_payloads_are_not_read_or_modified(tmp_path):
    path = str(tmp_path / "auth.py")
    symbol = {
        "name": "run",
        "kind": "function",
        "qualname": "run",
        "file_path": path,
        "start_line": 1,
        "end_line": 2,
        "parameters": ["value"],
        "calls": ["helper"],
        "is_async": False,
    }
    imports = [{
        "import_type": "from",
        "module": "database",
        "symbol": "get_user",
        "alias": None,
        "level": 0,
        "lineno": 1,
        "file_path": path,
    }]
    symbol_before = copy.deepcopy(symbol)
    imports_before = copy.deepcopy(imports)
    rich = _result(
        path,
        code_structure={"symbols": [symbol], "imports": imports},
    )
    rich_index = build_module_index([rich], str(tmp_path))
    plain_index = build_module_index([_result(path)], str(tmp_path))

    assert rich_index.modules[0] == plain_index.modules[0]
    assert symbol == symbol_before
    assert imports == imports_before
    assert rich["code_structure"]["symbols"][0] is symbol
    assert rich["code_structure"]["imports"] is imports
    assert rich_index.modules[0]["module"] == "auth"
    assert "calls" not in rich_index.modules[0]
    assert "imports" not in rich_index.modules[0]


def test_repeated_rows_for_one_path_are_not_ambiguous(tmp_path):
    path = str(tmp_path / "pkg.py")
    index = build_module_index(
        [_result(path), _result(path)],
        str(tmp_path),
    )
    assert len(index.modules) == 2
    assert index.modules[0] is not index.modules[1]
    assert [record["file_path"] for record in index.modules] == [path, path]
    assert [record["module"] for record in index.modules] == ["pkg", "pkg"]
    assert [record["status"] for record in index.modules] == ["unique", "unique"]
    assert index.lookup_module("pkg") == (index.modules[0], index.modules[1])

    direct = str(tmp_path / "same.py")
    dotted = str(tmp_path / "nested" / ".." / "same.py")
    spelled = build_module_index(
        [_result(direct), _result(dotted)],
        str(tmp_path),
    )
    assert [record["file_path"] for record in spelled.modules] == [direct, dotted]
    assert direct != dotted
    assert [record["module"] for record in spelled.modules] == ["same", "same"]
    assert [record["status"] for record in spelled.modules] == ["unique", "unique"]


def test_missing_lookup_returns_an_empty_tuple(tmp_path):
    path = str(tmp_path / "auth.py")
    index = _index(str(tmp_path), [path])
    missing = index.lookup_module("missing")
    assert missing == ()
    assert isinstance(missing, tuple)
    assert isinstance(index.lookup_module("auth"), tuple)


def test_containment_follows_platform_case_rules(tmp_path):
    root = tmp_path / "Repo"
    file_path = str(tmp_path / "repo" / "Auth.py")
    record = _index(str(root), [file_path]).modules[0]
    if os.name == "nt":
        _assert_record(record, {
            "file_path": file_path,
            "module": "Auth",
            "package": "",
            "kind": "module",
            "status": "unique",
            "reason": None,
        })
    else:
        _assert_record(record, {
            "file_path": file_path,
            "module": None,
            "package": None,
            "kind": None,
            "status": "unscoped",
            "reason": "outside_root",
        })
