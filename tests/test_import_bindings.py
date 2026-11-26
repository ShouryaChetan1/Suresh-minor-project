"""Import binding resolution: modules, symbols, ambiguity, and packages."""
import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import (
    ImportBindingIndex,
    ModuleIndex,
    SymbolIndex,
    analyze_repository,
    build_import_binding_index,
    build_module_index,
    build_symbol_index,
    resolve_relative_module,
)


_FIELDS = (
    "importer_file",
    "importer_module",
    "importer_package",
    "lineno",
    "import_type",
    "statement_module",
    "statement_symbol",
    "statement_alias",
    "level",
    "local_name",
    "imported_module",
    "imported_file",
    "bound_module",
    "attribute_path",
    "binding_kind",
    "status",
    "reason",
    "evidence",
    "target_file",
    "target_symbol",
    "target_qualname",
    "target_kind",
    "candidates",
)

_CANDIDATE_FIELDS = (
    "candidate_kind",
    "module",
    "file_path",
    "kind",
    "name",
    "qualname",
    "start_line",
    "end_line",
)


def _write(root, files):
    for relative, source in files.items():
        path = root.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _load(root):
    results = analyze_repository(str(root))
    modules = build_module_index(results, results.root)
    symbols = build_symbol_index(results)
    return results, modules, symbols


def _bind(results, modules, symbols):
    return build_import_binding_index(results, modules, symbols)


def _prepare(root, files):
    _write(root, files)
    results, modules, symbols = _load(root)
    return results, modules, symbols, _bind(results, modules, symbols)


def _named(index, filename):
    return [
        binding for binding in index.bindings
        if Path(binding["importer_file"]).name == filename
    ]


def _assert_schema(binding):
    assert tuple(binding) == _FIELDS
    assert isinstance(binding["attribute_path"], list)
    assert isinstance(binding["candidates"], list)
    for candidate in binding["candidates"]:
        assert tuple(candidate) == _CANDIDATE_FIELDS


def _assert_values(binding, expected):
    _assert_schema(binding)
    for key, value in expected.items():
        assert binding[key] == value, key


def test_plain_import_binds_the_module(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import database\n",
        "database.py": "def get_user():\n    return 1\n",
    })
    binding = _named(index, "app.py")[0]
    database = modules.lookup_module("database")[0]
    _assert_values(binding, {
        "local_name": "database",
        "imported_module": "database",
        "imported_file": database["file_path"],
        "bound_module": "database",
        "attribute_path": [],
        "binding_kind": "imported_module",
        "status": "resolved",
        "reason": None,
        "evidence": "unique_module",
        "target_file": database["file_path"],
        "target_symbol": None,
        "target_kind": "module",
        "statement_alias": None,
    })
    assert binding["candidates"] == [{
        "candidate_kind": "module",
        "module": "database",
        "file_path": database["file_path"],
        "kind": "module",
        "name": None,
        "qualname": None,
        "start_line": None,
        "end_line": None,
    }]
    assert binding["candidates"][0] is not database


def test_dotted_import_binds_the_parent_and_records_attribute_path(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import database.utils\n",
        "database/__init__.py": "",
        "database/utils.py": "def helper():\n    return 1\n",
    })
    binding = _named(index, "app.py")[0]
    package = modules.lookup_module("database")[0]
    utils = modules.lookup_module("database.utils")[0]
    _assert_values(binding, {
        "local_name": "database",
        "imported_module": "database.utils",
        "imported_file": utils["file_path"],
        "bound_module": "database",
        "attribute_path": ["utils"],
        "binding_kind": "imported_module",
        "status": "resolved",
        "evidence": "unique_module",
        "target_file": package["file_path"],
        "target_kind": "package",
        "target_symbol": None,
    })
    assert index.lookup_local_name(binding["importer_file"], "utils") == ()
    assert index.lookup_local_name(binding["importer_file"], "database") == (binding,)


def test_aliased_dotted_import_binds_the_final_module(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import database.utils as utils\n",
        "database/__init__.py": "",
        "database/utils.py": "VALUE = 1\n",
    })
    binding = _named(index, "app.py")[0]
    utils = modules.lookup_module("database.utils")[0]
    _assert_values(binding, {
        "local_name": "utils",
        "bound_module": "database.utils",
        "attribute_path": [],
        "imported_module": "database.utils",
        "imported_file": utils["file_path"],
        "target_file": utils["file_path"],
        "target_kind": "module",
        "binding_kind": "imported_module",
        "status": "resolved",
        "evidence": "unique_module",
    })
    assert index.lookup_local_name(binding["importer_file"], "database") == ()


def test_aliased_import_does_not_bind_the_original_name(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import database as db\n",
        "database.py": "VALUE = 1\n",
    })
    binding = _named(index, "app.py")[0]
    database = modules.lookup_module("database")[0]
    _assert_values(binding, {
        "local_name": "db",
        "bound_module": "database",
        "imported_module": "database",
        "target_file": database["file_path"],
        "target_kind": "module",
        "binding_kind": "imported_module",
        "status": "resolved",
        "attribute_path": [],
    })
    assert index.lookup_local_name(binding["importer_file"], "database") == ()
    assert index.lookup_local_name(binding["importer_file"], "db") == (binding,)


def test_from_import_resolves_symbol_only_in_target_file(tmp_path):
    _results, modules, symbols, index = _prepare(tmp_path, {
        "app.py": "from database import get_user\n",
        "database.py": "def get_user():\n    return 'db'\n",
        "other.py": "def get_user():\n    return 'other'\n",
    })
    binding = _named(index, "app.py")[0]
    database = modules.lookup_module("database")[0]
    defined = symbols.lookup_name("get_user")
    target = next(item for item in defined if item["file_path"] == database["file_path"])
    _assert_values(binding, {
        "binding_kind": "imported_symbol",
        "bound_module": None,
        "local_name": "get_user",
        "imported_module": "database",
        "status": "resolved",
        "evidence": "unique_symbol_in_target_file",
        "target_symbol": "get_user",
        "target_qualname": "get_user",
        "target_kind": "function",
        "target_file": database["file_path"],
    })
    assert binding["candidates"] == [{
        "candidate_kind": "symbol",
        "module": "database",
        "file_path": database["file_path"],
        "kind": "function",
        "name": "get_user",
        "qualname": "get_user",
        "start_line": target["start_line"],
        "end_line": target["end_line"],
    }]
    assert all(item["file_path"] == database["file_path"] for item in binding["candidates"])
    assert binding["candidates"][0] is not target


def test_from_import_alias_keeps_the_defined_symbol_name(tmp_path):
    _results, _modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "from database import get_user as fetch_user\n",
        "database.py": "def get_user():\n    return 1\n",
    })
    binding = _named(index, "app.py")[0]
    _assert_values(binding, {
        "local_name": "fetch_user",
        "target_symbol": "get_user",
        "target_qualname": "get_user",
        "binding_kind": "imported_symbol",
        "status": "resolved",
    })
    assert binding["candidates"][0]["name"] == "get_user"
    assert index.lookup_local_name(binding["importer_file"], "get_user") == ()
    assert index.lookup_local_name(binding["importer_file"], "fetch_user") == (binding,)


def test_relative_from_import_uses_importer_package(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "database.py": "def get_user():\n    return 'root'\n",
        "pkg/database.py": "def get_user():\n    return 'pkg'\n",
        "pkg/auth.py": "from .database import get_user\n",
    })
    binding = _named(index, "auth.py")[0]
    assert resolve_relative_module("pkg", "database", 1) == ("pkg.database", None)
    package_file = modules.lookup_module("pkg.database")[0]
    root_file = modules.lookup_module("database")[0]
    importer = next(
        record for record in modules.modules
        if record["file_path"] == binding["importer_file"]
    )
    _assert_values(binding, {
        "importer_package": "pkg",
        "statement_module": "database",
        "level": 1,
        "imported_module": "pkg.database",
        "local_name": "get_user",
        "status": "resolved",
        "binding_kind": "imported_symbol",
        "target_file": package_file["file_path"],
        "target_symbol": "get_user",
    })
    assert binding["importer_package"] == importer["package"]
    assert binding["target_file"] != root_file["file_path"]
    assert len(binding["candidates"]) == 1


def test_parent_relative_import_uses_package_parts(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "pkg/sub/service.py": "from ..services.auth import authenticate\n",
        "pkg/services/auth.py": "def authenticate():\n    return True\n",
    })
    binding = _named(index, "service.py")[0]
    assert resolve_relative_module("pkg.sub", "services.auth", 2) == (
        "pkg.services.auth",
        None,
    )
    target = modules.lookup_module("pkg.services.auth")[0]
    _assert_values(binding, {
        "importer_package": "pkg.sub",
        "imported_module": "pkg.services.auth",
        "status": "resolved",
        "binding_kind": "imported_symbol",
        "target_file": target["file_path"],
        "target_symbol": "authenticate",
        "target_qualname": "authenticate",
    })
    assert binding["candidates"][0]["name"] == "authenticate"


def test_from_dot_import_resolves_a_unique_submodule(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "pkg/sub/service.py": "from . import helpers\n",
        "pkg/sub/helpers.py": "VALUE = 1\n",
    })
    binding = _named(index, "service.py")[0]
    helpers = modules.lookup_module("pkg.sub.helpers")[0]
    assert modules.lookup_module("pkg.sub") == ()
    _assert_values(binding, {
        "imported_module": "pkg.sub",
        "imported_file": None,
        "local_name": "helpers",
        "bound_module": "pkg.sub.helpers",
        "binding_kind": "imported_module",
        "attribute_path": [],
        "status": "resolved",
        "evidence": "unique_submodule",
        "target_file": helpers["file_path"],
        "target_kind": "module",
        "target_symbol": None,
    })
    assert binding["candidates"][0]["name"] is None
    assert binding["candidates"][0]["module"] == "pkg.sub.helpers"


def test_from_import_is_ambiguous_when_submodule_and_symbol_both_exist(tmp_path):
    _results, _modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "from package import helpers\n",
        "package/__init__.py": "def helpers():\n    return 'symbol'\n",
        "package/helpers.py": "def other():\n    return 'module'\n",
    })
    binding = _named(index, "app.py")[0]
    _assert_values(binding, {
        "status": "ambiguous",
        "reason": "ambiguous_submodule_or_symbol",
        "target_file": None,
        "target_symbol": None,
        "target_qualname": None,
        "target_kind": None,
        "bound_module": None,
        "binding_kind": None,
    })
    assert [item["candidate_kind"] for item in binding["candidates"]] == [
        "module",
        "symbol",
    ]
    assert binding["candidates"][0]["name"] is None
    assert binding["candidates"][0]["module"] == "package.helpers"
    assert binding["candidates"][1]["name"] == "helpers"
    assert binding["candidates"][1]["qualname"] == "helpers"
    assert Path(binding["candidates"][1]["file_path"]).name == "__init__.py"


def test_from_import_resolves_symbol_defined_in_package_init(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "from package import helpers\n",
        "package/__init__.py": "def helpers():\n    return 1\n",
    })
    binding = _named(index, "app.py")[0]
    package = modules.lookup_module("package")[0]
    _assert_values(binding, {
        "status": "resolved",
        "binding_kind": "imported_symbol",
        "target_file": package["file_path"],
        "target_symbol": "helpers",
        "target_kind": "function",
        "evidence": "unique_symbol_in_target_file",
    })
    assert binding["candidates"][0]["name"] == "helpers"
    assert modules.lookup_module("package.helpers") == ()


def test_star_import_is_unsupported(tmp_path):
    _results, _modules, symbols, index = _prepare(tmp_path, {
        "app.py": "from package import *\n",
        "package/__init__.py": "def public():\n    return 1\n",
    })
    binding = _named(index, "app.py")[0]
    _assert_values(binding, {
        "status": "unsupported",
        "reason": "star_import",
        "local_name": None,
        "candidates": [],
        "binding_kind": None,
        "target_symbol": None,
    })
    assert symbols.lookup_name("public")
    assert index.lookup_local_name(binding["importer_file"], "public") == ()


def test_stdlib_imports_are_external(tmp_path):
    _results, _modules, symbols, index = _prepare(tmp_path, {
        "app.py": "import os\nfrom typing import Optional\n",
    })
    plain, imported = _named(index, "app.py")
    assert "os" in sys.stdlib_module_names
    assert "typing" in sys.stdlib_module_names
    _assert_values(plain, {
        "local_name": "os",
        "imported_module": "os",
        "status": "external",
        "reason": None,
        "evidence": "stdlib_module_names",
        "binding_kind": None,
        "bound_module": None,
        "target_file": None,
        "candidates": [],
    })
    _assert_values(imported, {
        "local_name": "Optional",
        "imported_module": "typing",
        "statement_symbol": "Optional",
        "status": "external",
        "evidence": "stdlib_module_names",
        "binding_kind": None,
        "target_file": None,
        "candidates": [],
    })
    assert symbols.lookup_name("Optional") == ()


def test_missing_project_module_is_not_external(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import database\n",
    })
    binding = _named(index, "app.py")[0]
    assert modules.lookup_module("database") == ()
    _assert_values(binding, {
        "status": "unresolved",
        "reason": "not_in_repository",
        "evidence": None,
        "imported_module": "database",
        "candidates": [],
        "target_file": None,
    })
    assert binding["status"] != "external"


def test_plain_dotted_import_does_not_accept_a_symbol(tmp_path):
    _results, _modules, symbols, index = _prepare(tmp_path, {
        "app.py": "import pkg.missing\n",
        "pkg/__init__.py": "def missing():\n    return 1\n",
    })
    binding = _named(index, "app.py")[0]
    _assert_values(binding, {
        "status": "unresolved",
        "reason": "submodule_not_found",
        "imported_module": "pkg.missing",
        "attribute_path": ["missing"],
        "candidates": [],
        "binding_kind": None,
        "target_file": None,
    })
    assert symbols.lookup_name("missing")
    assert symbols.lookup_name("missing")[0]["file_path"] not in {
        item["file_path"] for item in binding["candidates"]
    }


def test_ambiguous_module_does_not_select_a_symbol(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "from database import get_user\n",
        "database.py": "def get_user():\n    return 'module'\n",
        "database/__init__.py": "VALUE = 1\n",
    })
    binding = _named(index, "app.py")[0]
    files = [record["file_path"] for record in modules.lookup_module("database")]
    _assert_values(binding, {
        "status": "ambiguous",
        "reason": "ambiguous_module",
        "target_file": None,
        "target_symbol": None,
        "bound_module": None,
        "binding_kind": None,
    })
    assert [item["file_path"] for item in binding["candidates"]] == files
    assert [item["candidate_kind"] for item in binding["candidates"]] == ["module", "module"]
    assert all(item["name"] is None for item in binding["candidates"])
    assert len(files) == 2


def test_duplicate_symbols_in_one_file_are_ambiguous(tmp_path):
    _results, _modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "from database import get_user\n",
        "database.py": "def get_user():\n    return 1\n\ndef get_user():\n    return 2\n",
    })
    binding = _named(index, "app.py")[0]
    _assert_values(binding, {
        "status": "ambiguous",
        "reason": "ambiguous_symbol",
        "target_file": None,
        "target_symbol": None,
        "target_qualname": None,
        "target_kind": None,
    })
    assert [item["name"] for item in binding["candidates"]] == ["get_user", "get_user"]
    assert [item["qualname"] for item in binding["candidates"]] == ["get_user", "get_user"]
    assert [item["start_line"] for item in binding["candidates"]] == [1, 4]
    assert binding["candidates"][0]["start_line"] != binding["candidates"][1]["start_line"]


def test_namespace_package_has_no_invented_file(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import database\nfrom database import get_user\n",
        "database/utils.py": "VALUE = 1\n",
    })
    imported, named = _named(index, "app.py")
    assert modules.lookup_module("database") == ()
    assert not (tmp_path / "database" / "__init__.py").exists()
    _assert_values(imported, {
        "status": "resolved",
        "target_file": None,
        "target_kind": "namespace",
        "bound_module": "database",
        "imported_module": "database",
        "imported_file": None,
        "evidence": "namespace_package_inferred_from_child",
        "binding_kind": "imported_module",
    })
    assert imported["candidates"] == [{
        "candidate_kind": "module",
        "module": "database",
        "file_path": None,
        "kind": "namespace",
        "name": None,
        "qualname": None,
        "start_line": None,
        "end_line": None,
    }]
    _assert_values(named, {
        "status": "unresolved",
        "reason": "name_not_found",
        "candidates": [],
        "target_file": None,
        "binding_kind": None,
    })


def test_root_module_relative_import_has_no_parent_package(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "auth.py": "from .database import get_user\n",
        "database.py": "def get_user():\n    return 1\n",
    })
    binding = _named(index, "auth.py")[0]
    assert resolve_relative_module("", "database", 1) == (None, "no_parent_package")
    importer = next(
        record for record in modules.modules
        if record["file_path"] == binding["importer_file"]
    )
    assert importer["package"] == ""
    _assert_values(binding, {
        "importer_package": "",
        "status": "unresolved",
        "reason": "no_parent_package",
        "imported_module": None,
        "candidates": [],
        "target_file": None,
        "target_symbol": None,
    })


def test_package_init_relative_level_past_the_package_is_beyond(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "database.py": "def get_user():\n    return 'root'\n",
        "pkg/database.py": "def get_user():\n    return 'pkg'\n",
        "pkg/__init__.py": "from ..database import get_user\nfrom .database import get_user\n",
    })
    beyond, resolved = _named(index, "__init__.py")
    assert resolve_relative_module("pkg", "database", 2) == (None, "beyond_package")
    assert resolve_relative_module("pkg", "database", 1) == ("pkg.database", None)
    package_file = modules.lookup_module("pkg.database")[0]
    _assert_values(beyond, {
        "importer_package": "pkg",
        "level": 2,
        "status": "unresolved",
        "reason": "beyond_package",
        "imported_module": None,
        "candidates": [],
        "target_file": None,
    })
    _assert_values(resolved, {
        "level": 1,
        "imported_module": "pkg.database",
        "status": "resolved",
        "target_file": package_file["file_path"],
        "target_symbol": "get_user",
        "binding_kind": "imported_symbol",
    })


def test_methods_and_other_files_are_not_symbol_candidates(tmp_path):
    _results, _modules, symbols, index = _prepare(tmp_path, {
        "app.py": "from database import get_user\n",
        "database.py": "class Service:\n    def get_user(self):\n        return 1\n",
        "other.py": "def get_user():\n    return 2\n",
    })
    binding = _named(index, "app.py")[0]
    method = symbols.lookup_qualname("Service.get_user")[0]
    other = symbols.lookup_qualname("get_user")[0]
    _assert_values(binding, {
        "status": "unresolved",
        "reason": "name_not_found",
        "candidates": [],
        "target_file": None,
        "target_symbol": None,
    })
    assert method["qualname"] != method["name"]
    assert other["file_path"] != binding["imported_file"]


def test_duplicate_local_names_stay_in_encounter_order(tmp_path):
    _write(tmp_path, {
        "app.py": (
            "import database\n"
            "import other as database\n"
            "\n"
            "def run():\n"
            "    helper()\n"
            "\n"
            "def load():\n"
            "    import json\n"
        ),
        "database.py": "VALUE = 1\n",
        "other.py": "VALUE = 2\n",
    })
    results, modules, symbols = _load(tmp_path)
    app = next(result for result in results if Path(result["file_path"]).name == "app.py")
    imports_before = copy.deepcopy(app["code_structure"]["imports"])
    run = next(
        symbol for symbol in app["code_structure"]["symbols"]
        if symbol["name"] == "run"
    )
    calls = run["calls"]
    calls_before = list(calls)
    module_before = copy.deepcopy(modules.lookup_module("database")[0])
    index = _bind(results, modules, symbols)

    assert app["code_structure"]["imports"] == imports_before
    assert run["calls"] is calls
    assert run["calls"] == calls_before
    assert modules.lookup_module("database")[0] == module_before
    found = _named(index, "app.py")
    assert [item["statement_module"] for item in found] == ["database", "other"]
    assert [item["local_name"] for item in found] == ["database", "database"]
    assert index.lookup_local_name(found[0]["importer_file"], "database") == tuple(found)
    assert found[0] is index.bindings[0]
    assert found[1] is index.bindings[1]
    assert "selected" not in found[0]
    assert index.lookup_local_name(found[0]["importer_file"], "json") == ()
    assert all(item["status"] == "resolved" for item in found)
    assert symbols.lookup_name("run")[0]["calls"] == ["helper"]


def test_dotted_import_through_regular_packages(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import a.b.c\n",
        "a/__init__.py": "",
        "a/b/__init__.py": "",
        "a/b/c.py": "VALUE = 1\n",
    })
    binding = _named(index, "app.py")[0]
    package = modules.lookup_module("a")[0]
    final = modules.lookup_module("a.b.c")[0]
    _assert_values(binding, {
        "status": "resolved",
        "evidence": "unique_module",
        "local_name": "a",
        "bound_module": "a",
        "attribute_path": ["b", "c"],
        "imported_module": "a.b.c",
        "imported_file": final["file_path"],
        "target_file": package["file_path"],
        "target_kind": "package",
        "binding_kind": "imported_module",
    })


def test_dotted_import_through_namespace_parents(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import a.b.c\n",
        "a/b/c.py": "VALUE = 1\n",
    })
    binding = _named(index, "app.py")[0]
    final = modules.lookup_module("a.b.c")[0]
    assert modules.lookup_module("a") == ()
    assert modules.lookup_module("a.b") == ()
    _assert_values(binding, {
        "status": "resolved",
        "evidence": "namespace_package_inferred_from_child",
        "target_file": None,
        "target_kind": "namespace",
        "bound_module": "a",
        "imported_module": "a.b.c",
        "imported_file": final["file_path"],
        "attribute_path": ["b", "c"],
        "local_name": "a",
    })
    assert binding["candidates"][0]["kind"] == "namespace"
    assert binding["candidates"][0]["module"] == "a"
    assert binding["candidates"][0]["file_path"] is None


def test_dotted_import_stops_at_a_normal_module_without_a_submodule(tmp_path):
    _results, _modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import a.b.c\n",
        "a.py": "VALUE = 1\n",
    })
    binding = _named(index, "app.py")[0]
    _assert_values(binding, {
        "status": "unresolved",
        "reason": "submodule_not_found",
        "candidates": [],
        "imported_module": "a.b.c",
        "attribute_path": ["b", "c"],
        "bound_module": None,
        "target_file": None,
    })


def test_regular_module_is_not_a_namespace_when_descendants_exist(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import a\nimport a.b.c\n",
        "a.py": "VALUE = 1\n",
        "a/b/c.py": "VALUE = 2\n",
    })
    plain, dotted = _named(index, "app.py")
    module_a = modules.lookup_module("a")[0]
    assert module_a["kind"] == "module"
    assert module_a["status"] == "unique"
    _assert_values(plain, {
        "status": "resolved",
        "evidence": "unique_module",
        "target_kind": "module",
        "target_file": module_a["file_path"],
        "bound_module": "a",
        "imported_module": "a",
    })
    assert plain["target_kind"] != "namespace"
    _assert_values(dotted, {
        "status": "unresolved",
        "reason": "submodule_not_found",
        "candidates": [],
        "imported_module": "a.b.c",
    })
    assert modules.lookup_module("a.b.c")[0]["file_path"] != plain["target_file"]


def test_dotted_import_stops_at_an_ambiguous_parent(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import a.b.c\n",
        "a.py": "VALUE = 1\n",
        "a/__init__.py": "",
        "a/b/c.py": "VALUE = 2\n",
    })
    binding = _named(index, "app.py")[0]
    exact = modules.lookup_module("a")
    _assert_values(binding, {
        "status": "ambiguous",
        "reason": "ambiguous_module",
        "target_file": None,
        "bound_module": None,
    })
    assert [item["file_path"] for item in binding["candidates"]] == [
        record["file_path"] for record in exact
    ]
    assert {item["module"] for item in binding["candidates"]} == {"a"}
    final = modules.lookup_module("a.b.c")[0]["file_path"]
    assert final not in {item["file_path"] for item in binding["candidates"]}


def test_dotted_import_stops_at_a_missing_intermediate(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import a.b.c\n",
        "a/__init__.py": "",
    })
    binding = _named(index, "app.py")[0]
    assert modules.lookup_module("a.b") == ()
    assert modules.lookup_module("a.b.c") == ()
    _assert_values(binding, {
        "status": "unresolved",
        "reason": "submodule_not_found",
        "candidates": [],
        "imported_module": "a.b.c",
        "bound_module": None,
        "target_file": None,
    })


def test_dotted_import_allows_a_namespace_intermediate(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import a.b.c\n",
        "a/__init__.py": "",
        "a/b/c.py": "VALUE = 1\n",
    })
    binding = _named(index, "app.py")[0]
    package = modules.lookup_module("a")[0]
    final = modules.lookup_module("a.b.c")[0]
    assert modules.lookup_module("a.b") == ()
    _assert_values(binding, {
        "status": "resolved",
        "evidence": "namespace_package_inferred_from_child",
        "target_file": package["file_path"],
        "target_kind": "package",
        "imported_file": final["file_path"],
        "imported_module": "a.b.c",
        "attribute_path": ["b", "c"],
        "bound_module": "a",
        "local_name": "a",
    })


def test_dotted_import_reports_an_ambiguous_final_module(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import a.b.c\n",
        "a/__init__.py": "",
        "a/b/__init__.py": "",
        "a/b/c.py": "VALUE = 1\n",
        "a/b/c/__init__.py": "",
    })
    binding = _named(index, "app.py")[0]
    final = modules.lookup_module("a.b.c")
    _assert_values(binding, {
        "status": "ambiguous",
        "reason": "ambiguous_module",
        "target_file": None,
        "bound_module": None,
        "attribute_path": ["b", "c"],
    })
    assert [item["file_path"] for item in binding["candidates"]] == [
        record["file_path"] for record in final
    ]
    assert {item["module"] for item in binding["candidates"]} == {"a.b.c"}
    parent_files = {
        modules.lookup_module("a")[0]["file_path"],
        modules.lookup_module("a.b")[0]["file_path"],
    }
    assert parent_files.isdisjoint({item["file_path"] for item in binding["candidates"]})


def test_symbol_inside_module_does_not_satisfy_dotted_import(tmp_path):
    _results, _modules, symbols, index = _prepare(tmp_path, {
        "app.py": "import a.b\n",
        "a.py": "def b():\n    return 1\n",
    })
    binding = _named(index, "app.py")[0]
    _assert_values(binding, {
        "status": "unresolved",
        "reason": "submodule_not_found",
        "candidates": [],
        "imported_module": "a.b",
        "attribute_path": ["b"],
        "binding_kind": None,
    })
    assert symbols.lookup_name("b")
    assert symbols.lookup_name("b")[0]["name"] == "b"


def test_missing_importer_record_affects_only_relative_imports(tmp_path):
    _write(tmp_path, {
        "database.py": "def get_user():\n    return 1\n",
        "pkg/database.py": "def get_user():\n    return 'pkg'\n",
        "pkg/auth.py": "import database\nfrom .database import get_user\n",
    })
    results, modules, symbols = _load(tmp_path)
    kept = tuple(
        record for record in modules.modules
        if Path(record["file_path"]).name != "auth.py"
    )
    by_module = {}
    for record in kept:
        if record["module"] is not None:
            by_module.setdefault(record["module"], []).append(record)
    partial = ModuleIndex(kept, by_module)
    index = _bind(results, partial, symbols)
    absolute, relative = _named(index, "auth.py")
    database = partial.lookup_module("database")[0]
    _assert_values(absolute, {
        "importer_module": None,
        "importer_package": None,
        "status": "resolved",
        "imported_module": "database",
        "target_file": database["file_path"],
        "binding_kind": "imported_module",
    })
    _assert_values(relative, {
        "status": "unresolved",
        "reason": "importer_package_unknown",
        "imported_module": None,
        "candidates": [],
        "target_file": None,
    })
    assert resolve_relative_module(None, "database", 1) == (
        None,
        "importer_package_unknown",
    )


def test_repeated_importer_records_with_identical_metadata_are_usable(tmp_path):
    _write(tmp_path, {
        "database.py": "def get_user():\n    return 'root'\n",
        "pkg/database.py": "def get_user():\n    return 'pkg'\n",
        "pkg/auth.py": "import database\nfrom .database import get_user\n",
    })
    results, _modules, symbols = _load(tmp_path)
    auth = [result for result in results if Path(result["file_path"]).name == "auth.py"]
    others = [result for result in results if Path(result["file_path"]).name != "auth.py"]
    modules = build_module_index(others + auth + auth, results.root)
    auth_records = [
        record for record in modules.modules
        if Path(record["file_path"]).name == "auth.py"
    ]
    assert len(auth_records) == 2
    assert auth_records[0]["package"] == auth_records[1]["package"] == "pkg"
    assert auth_records[0]["status"] == "unique"
    index = _bind(results, modules, symbols)
    absolute, relative = _named(index, "auth.py")
    _assert_values(absolute, {
        "importer_package": "pkg",
        "status": "resolved",
        "imported_module": "database",
        "binding_kind": "imported_module",
    })
    _assert_values(relative, {
        "importer_package": "pkg",
        "status": "resolved",
        "imported_module": "pkg.database",
        "binding_kind": "imported_symbol",
        "target_symbol": "get_user",
    })


def test_conflicting_importer_metadata_blocks_relative_imports_only(tmp_path):
    importer = str(tmp_path / "pkg" / "auth.py")
    database = str(tmp_path / "database.py")
    first = {
        "file_path": importer,
        "module": "pkg.auth",
        "package": "pkg",
        "kind": "module",
        "status": "unique",
        "reason": None,
    }
    second = {
        "file_path": importer,
        "module": "other.auth",
        "package": "other",
        "kind": "module",
        "status": "unique",
        "reason": None,
    }
    database_record = {
        "file_path": database,
        "module": "database",
        "package": "",
        "kind": "module",
        "status": "unique",
        "reason": None,
    }
    modules = ModuleIndex(
        (first, second, database_record),
        {"database": [database_record]},
    )
    symbols = SymbolIndex((), {}, {})
    results = [{
        "file_path": importer,
        "code_structure": {
            "imports": [
                {
                    "import_type": "import",
                    "module": "database",
                    "symbol": None,
                    "alias": None,
                    "level": 0,
                    "lineno": 1,
                    "file_path": importer,
                },
                {
                    "import_type": "from",
                    "module": "database",
                    "symbol": "get_user",
                    "alias": None,
                    "level": 1,
                    "lineno": 2,
                    "file_path": importer,
                },
            ],
        },
    }]
    index = _bind(results, modules, symbols)
    assert isinstance(index, ImportBindingIndex)
    absolute, relative = index.bindings
    _assert_values(absolute, {
        "importer_module": None,
        "importer_package": None,
        "status": "resolved",
        "imported_module": "database",
        "target_file": database,
        "target_kind": "module",
        "binding_kind": "imported_module",
    })
    _assert_values(relative, {
        "status": "unresolved",
        "reason": "importer_package_conflict",
        "imported_module": None,
        "candidates": [],
        "target_file": None,
        "importer_module": None,
        "importer_package": None,
    })


def test_repository_module_shadows_the_standard_library(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "from typing import Optional\n",
        "typing.py": "def List():\n    return []\n",
    })
    binding = _named(index, "app.py")[0]
    typing_file = modules.lookup_module("typing")[0]
    _assert_values(binding, {
        "status": "unresolved",
        "reason": "name_not_found",
        "imported_module": "typing",
        "imported_file": typing_file["file_path"],
        "evidence": None,
        "candidates": [],
        "target_file": None,
        "binding_kind": None,
    })
    assert binding["status"] != "external"
    assert binding["evidence"] != "stdlib_module_names"


def test_third_party_import_is_not_external(tmp_path):
    _results, modules, _symbols, index = _prepare(tmp_path, {
        "app.py": "import requests\n",
    })
    binding = _named(index, "app.py")[0]
    assert modules.lookup_module("requests") == ()
    assert "requests" not in sys.stdlib_module_names
    _assert_values(binding, {
        "status": "unresolved",
        "reason": "not_in_repository",
        "imported_module": "requests",
        "evidence": None,
        "candidates": [],
        "binding_kind": None,
        "target_file": None,
    })
    assert binding["status"] != "external"
