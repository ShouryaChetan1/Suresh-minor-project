"""Call resolution: same-file definitions, imports, and direct methods."""
import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import (
    ImportBindingIndex,
    ModuleIndex,
    SymbolIndex,
    analyze_repository,
    build_call_resolution_index,
    build_import_binding_index,
    build_module_index,
    build_symbol_index,
)


_FIELDS = (
    "caller_file",
    "caller_name",
    "caller_qualname",
    "caller_kind",
    "caller_start_line",
    "caller_end_line",
    "call_name",
    "call_expression",
    "call_line",
    "call_column",
    "call_type",
    "status",
    "reason",
    "binding_kind",
    "target_file",
    "target_name",
    "target_qualname",
    "target_kind",
    "candidates",
)

_CANDIDATE_FIELDS = (
    "file_path",
    "module",
    "name",
    "qualname",
    "kind",
    "start_line",
    "end_line",
)


def _write(root, files):
    for relative, source in files.items():
        path = root.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _prepare(root, files):
    _write(root, files)
    results = analyze_repository(str(root))
    modules = build_module_index(results, results.root)
    symbols = build_symbol_index(results)
    bindings = build_import_binding_index(results, modules, symbols)
    calls = build_call_resolution_index(results, symbols, modules, bindings)
    return results, modules, symbols, bindings, calls


def _symbols(symbols, filename, qualname):
    return [
        symbol for symbol in symbols.symbols
        if Path(symbol["file_path"]).name == filename
        and symbol["qualname"] == qualname
    ]


def _symbol(symbols, filename, qualname):
    matches = _symbols(symbols, filename, qualname)
    assert len(matches) == 1
    return matches[0]


def _in_file(index, filename):
    return [
        record for record in index.calls
        if Path(record["caller_file"]).name == filename
    ]


def _one(records, call_name, caller_qualname=None):
    matches = [
        record for record in records
        if record["call_name"] == call_name
        and (caller_qualname is None or record["caller_qualname"] == caller_qualname)
    ]
    assert len(matches) == 1, (call_name, caller_qualname, matches)
    return matches[0]


def _assert_record(record):
    assert tuple(record) == _FIELDS
    assert isinstance(record["candidates"], list)
    for candidate in record["candidates"]:
        assert tuple(candidate) == _CANDIDATE_FIELDS


def _assert_resolved(record, symbol, binding_kind):
    _assert_record(record)
    assert record["status"] == "resolved"
    assert record["reason"] is None
    assert record["binding_kind"] == binding_kind
    assert record["target_file"] == symbol["file_path"]
    assert record["target_name"] == symbol["name"]
    assert record["target_qualname"] == symbol["qualname"]
    assert record["target_kind"] == symbol["kind"]
    assert len(record["candidates"]) == 1
    candidate = record["candidates"][0]
    assert candidate["file_path"] == symbol["file_path"]
    assert candidate["name"] == symbol["name"]
    assert candidate["qualname"] == symbol["qualname"]
    assert candidate["kind"] == symbol["kind"]
    assert candidate["start_line"] == symbol["start_line"]
    assert candidate["end_line"] == symbol["end_line"]
    assert candidate is not symbol


def _assert_open(record, status, reason):
    _assert_record(record)
    assert record["status"] == status
    assert record["reason"] == reason
    assert record["binding_kind"] is None
    assert record["target_file"] is None
    assert record["target_name"] is None
    assert record["target_qualname"] is None
    assert record["target_kind"] is None


def test_preserves_every_call_in_encounter_order(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def get_user():\n"
            "    return 1\n"
            "def run():\n"
            "    get_user()\n"
            "    missing()\n"
            "    get_user()\n"
        ),
    })
    records = _in_file(index, "app.py")
    assert [record["call_name"] for record in records] == [
        "get_user",
        "missing",
        "get_user",
    ]
    assert records[0] is not records[2]
    target = _symbol(symbols, "app.py", "get_user")
    _assert_resolved(records[0], target, "module_level")
    _assert_resolved(records[2], target, "module_level")
    _assert_open(records[1], "unresolved", "name_not_found")
    assert records[0]["call_expression"] == "get_user"
    assert [(record["call_line"], record["call_column"]) for record in records] == [
        (4, 4),
        (5, 4),
        (6, 4),
    ]
    assert records[0]["call_type"] == "bare"
    assert records[0]["caller_name"] == "run"
    assert records[0]["caller_qualname"] == "run"
    assert records[0]["caller_kind"] == "function"


def test_unique_same_file_function_ignores_other_files_and_methods(tmp_path):
    _results, modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "class User:\n"
            "    def save(self):\n"
            "        return 1\n"
            "def run():\n"
            "    save()\n"
            "    get_user()\n"
        ),
        "database.py": "def get_user():\n    return 1\n",
    })
    records = _in_file(index, "app.py")
    assert [record["call_name"] for record in records] == ["save", "get_user"]
    _assert_open(records[0], "unresolved", "name_not_found")
    _assert_open(records[1], "unresolved", "name_not_found")
    defined = _symbol(symbols, "app.py", "run")
    assert index.lookup_file(defined["file_path"]) == tuple(records)
    assert index.lookup_caller(defined["file_path"], "run") == tuple(records)
    assert index.lookup_file("missing.py") == ()
    assert index.lookup_caller(defined["file_path"], "missing") == ()
    assert isinstance(index.lookup_file(defined["file_path"]), tuple)
    assert modules.lookup_module("database")


def test_parameter_shadows_same_file_function_and_builtin(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def get_user():\n"
            "    return 1\n"
            "def run(get_user, print):\n"
            "    get_user()\n"
            "    print()\n"
        ),
    })
    records = _in_file(index, "app.py")
    assert [record["call_name"] for record in records] == ["get_user", "print"]
    _assert_open(records[0], "unresolved", "local_shadowing")
    _assert_open(records[1], "unresolved", "local_shadowing")
    assert records[0]["candidates"] == []


def test_imported_function_and_alias_do_not_define_the_original_name(tmp_path):
    _results, modules, symbols, bindings, index = _prepare(tmp_path, {
        "app.py": (
            "from database import get_user as fetch_user\n"
            "def run():\n"
            "    fetch_user()\n"
            "    get_user()\n"
        ),
        "database.py": "def get_user():\n    return 1\n",
    })
    records = _in_file(index, "app.py")
    target = _symbol(symbols, "database.py", "get_user")
    resolved = _one(records, "fetch_user")
    _assert_resolved(resolved, target, "imported_symbol")
    assert resolved["candidates"][0]["module"] == "database"
    _assert_open(_one(records, "get_user"), "unresolved", "name_not_found")
    binding = bindings.lookup_local_name(resolved["caller_file"], "fetch_user")[0]
    assert resolved["candidates"][0] is not binding["candidates"][0]
    assert modules.lookup_module("database")[0]["file_path"] == target["file_path"]


def test_relative_import_resolves_the_package_function(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/app.py": (
            "from .database import get_user\n"
            "def run():\n"
            "    get_user()\n"
        ),
        "pkg/database.py": "def get_user():\n    return 1\n",
    })
    target = _symbol(symbols, "database.py", "get_user")
    record = _one(_in_file(index, "app.py"), "get_user")
    _assert_resolved(record, target, "imported_symbol")
    assert record["candidates"][0]["module"] == "pkg.database"


def test_duplicate_target_symbols_stay_ambiguous(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "from database import get_user\n"
            "def run():\n"
            "    get_user()\n"
        ),
        "database.py": (
            "def get_user():\n"
            "    return 1\n"
            "def get_user():\n"
            "    return 2\n"
        ),
    })
    definitions = _symbols(symbols, "database.py", "get_user")
    record = _one(_in_file(index, "app.py"), "get_user")
    _assert_open(record, "ambiguous", "ambiguous_binding")
    assert [candidate["start_line"] for candidate in record["candidates"]] == [
        symbol["start_line"] for symbol in definitions
    ]
    assert [candidate["file_path"] for candidate in record["candidates"]] == [
        symbol["file_path"] for symbol in definitions
    ]


def test_duplicate_imports_keep_every_target_in_encounter_order(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "from database import get_user\n"
            "from other import get_user\n"
            "def run():\n"
            "    get_user()\n"
        ),
        "database.py": "def get_user():\n    return 1\n",
        "other.py": "def get_user():\n    return 2\n",
    })
    record = _one(_in_file(index, "app.py"), "get_user")
    _assert_open(record, "ambiguous", "ambiguous_binding")
    assert [candidate["module"] for candidate in record["candidates"]] == [
        "database",
        "other",
    ]
    assert record["candidates"][0]["file_path"] == _symbol(
        symbols, "database.py", "get_user"
    )["file_path"]
    assert record["candidates"][1]["file_path"] == _symbol(
        symbols, "other.py", "get_user"
    )["file_path"]


def test_repeated_import_of_the_same_function_is_one_target(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "from database import get_user\n"
            "from database import get_user\n"
            "def run():\n"
            "    get_user()\n"
        ),
        "database.py": "def get_user():\n    return 1\n",
    })
    record = _one(_in_file(index, "app.py"), "get_user")
    _assert_resolved(record, _symbol(symbols, "database.py", "get_user"), "imported_symbol")


def test_module_qualified_call_uses_the_imported_module(tmp_path):
    """call_expression keeps the callee string, not the source call."""
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import database\n"
            "def run():\n"
            "    database.get_user(1)\n"
        ),
        "database.py": "def get_user():\n    return 1\n",
        "other.py": "def get_user():\n    return 9\n",
    })
    record = _one(_in_file(index, "app.py"), "database.get_user")
    _assert_resolved(record, _symbol(symbols, "database.py", "get_user"), "imported_module")
    assert record["call_type"] == "module_qualified"
    assert record["call_name"] == "database.get_user"
    assert record["call_expression"] == "database.get_user"
    assert record["candidates"][0]["module"] == "database"


def test_module_alias_and_dotted_alias_resolve(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import database as db\n"
            "import services.auth as auth\n"
            "def run():\n"
            "    db.get_user()\n"
            "    auth.authenticate()\n"
        ),
        "database.py": "def get_user():\n    return 1\n",
        "services/__init__.py": "",
        "services/auth.py": "def authenticate():\n    return 1\n",
    })
    records = _in_file(index, "app.py")
    _assert_resolved(
        _one(records, "db.get_user"),
        _symbol(symbols, "database.py", "get_user"),
        "imported_module",
    )
    _assert_resolved(
        _one(records, "auth.authenticate"),
        _symbol(symbols, "auth.py", "authenticate"),
        "imported_module",
    )


def test_dotted_import_walks_to_the_submodule_function(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import database.utils\n"
            "import services.auth\n"
            "def run():\n"
            "    database.utils.helper()\n"
            "    database.utils()\n"
            "    services.auth.authenticate()\n"
        ),
        "database/__init__.py": "",
        "database/utils.py": "def helper():\n    return 1\n",
        "services/__init__.py": "",
        "services/auth.py": "def authenticate():\n    return 1\n",
    })
    records = _in_file(index, "app.py")
    _assert_resolved(
        _one(records, "database.utils.helper"),
        _symbol(symbols, "utils.py", "helper"),
        "imported_module",
    )
    _assert_open(_one(records, "database.utils"), "unresolved", "unsupported_call_pattern")
    _assert_resolved(
        _one(records, "services.auth.authenticate"),
        _symbol(symbols, "auth.py", "authenticate"),
        "imported_module",
    )
    assert _one(records, "database.utils.helper")["candidates"][0]["module"] == "database.utils"


def test_import_package_submodule_calls_its_function(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import package.submodule\n"
            "def run():\n"
            "    package.submodule.function()\n"
        ),
        "package/__init__.py": "",
        "package/submodule.py": "def function():\n    return 1\n",
    })
    record = _one(_in_file(index, "app.py"), "package.submodule.function")
    _assert_resolved(
        record,
        _symbol(symbols, "submodule.py", "function"),
        "imported_module",
    )
    assert record["call_type"] == "module_qualified"
    assert record["call_expression"] == "package.submodule.function"
    assert record["candidates"][0]["module"] == "package.submodule"


def test_namespace_package_traversal_without_init(tmp_path):
    _results, modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import services.auth\n"
            "def run():\n"
            "    services.auth.authenticate()\n"
        ),
        "services/auth.py": "def authenticate():\n    return 1\n",
    })
    assert modules.lookup_module("services") == ()
    record = _one(_in_file(index, "app.py"), "services.auth.authenticate")
    _assert_resolved(
        record,
        _symbol(symbols, "auth.py", "authenticate"),
        "imported_module",
    )
    assert record["call_type"] == "module_qualified"
    assert record["candidates"][0]["module"] == "services.auth"


def test_ambiguous_intermediate_module_does_not_select_a_path(tmp_path):
    _results, modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import services\n"
            "def run():\n"
            "    services.auth.authenticate()\n"
        ),
        "services/__init__.py": "",
        "services/auth.py": "def authenticate():\n    return 1\n",
        "services/auth/__init__.py": "def authenticate():\n    return 2\n",
    })
    module_records = modules.lookup_module("services.auth")
    record = _one(_in_file(index, "app.py"), "services.auth.authenticate")
    _assert_open(record, "ambiguous", "ambiguous_binding")
    assert record["call_type"] == "module_qualified"
    assert [candidate["file_path"] for candidate in record["candidates"]] == [
        module["file_path"] for module in module_records
    ]
    assert [candidate["kind"] for candidate in record["candidates"]] == [
        module["kind"] for module in module_records
    ]
    assert all(candidate["name"] is None for candidate in record["candidates"])


def test_call_type_requires_positive_receiver_evidence(tmp_path):
    """Classification does not infer an instance from missing evidence.

    Status and target fields stay on the resolution result. A parameter
    or an unknown receiver has no call category.
    """
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import database\n"
            "import os\n"
            "class User:\n"
            "    def save(self):\n"
            "        return 1\n"
            "    def run(self):\n"
            "        self.save()\n"
            "    def load(cls):\n"
            "        cls.save()\n"
            "def get_user():\n"
            "    return 1\n"
            "def caller(receiver):\n"
            "    get_user()\n"
            "    receiver.save()\n"
            "    unknown.save()\n"
            "    database.get_user()\n"
            "    os.getcwd()\n"
            "    User.save()\n"
            "    super.flush()\n"
            "    len.bit_count()\n"
        ),
        "database.py": "def get_user():\n    return 2\n",
    })
    records = _in_file(index, "app.py")
    method = _symbol(symbols, "app.py", "User.save")
    function = _symbol(symbols, "database.py", "get_user")
    self_save = _one(records, "self.save", "User.run")
    cls_save = _one(records, "cls.save", "User.load")
    user_save = _one(records, "User.save", "caller")
    _assert_resolved(self_save, method, "direct_method")
    _assert_resolved(cls_save, method, "direct_method")
    _assert_resolved(user_save, method, "class_method")
    assert self_save["call_type"] == "object_instance"
    assert cls_save["call_type"] == "object_instance"
    assert user_save["call_type"] == "object_instance"
    bare = _one(records, "get_user", "caller")
    _assert_resolved(bare, _symbol(symbols, "app.py", "get_user"), "module_level")
    assert bare["call_type"] == "bare"
    module_call = _one(records, "database.get_user")
    _assert_resolved(module_call, function, "imported_module")
    assert module_call["call_type"] == "module_qualified"
    external = _one(records, "os.getcwd")
    _assert_record(external)
    assert external["status"] == "external"
    assert external["reason"] == "external_dependency"
    assert external["target_file"] is None
    assert external["call_type"] == "module_qualified"
    parameter = _one(records, "receiver.save")
    _assert_open(parameter, "unresolved", "unknown_receiver")
    assert parameter["call_type"] is None
    unknown = _one(records, "unknown.save")
    _assert_open(unknown, "unresolved", "unknown_receiver")
    assert unknown["call_type"] is None
    super_flush = _one(records, "super.flush")
    _assert_open(super_flush, "unresolved", "unsupported_call_pattern")
    assert super_flush["call_type"] is None
    builtin_attribute = _one(records, "len.bit_count")
    _assert_open(builtin_attribute, "unresolved", "unknown_receiver")
    assert builtin_attribute["call_type"] is None


def test_call_type_is_empty_without_one_receiver_category(tmp_path):
    """A dotted call stays unclassified when the receiver evidence conflicts."""
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import database\n"
            "import requests\n"
            "from os import path\n"
            "class database:\n"
            "    def get_user(self):\n"
            "        return 1\n"
            "def run():\n"
            "    database.get_user()\n"
            "    len.bit_count()\n"
            "    requests.get()\n"
            "    path.join()\n"
        ),
        "database.py": "def get_user():\n    return 2\n",
    })
    records = _in_file(index, "app.py")
    for name in ("database.get_user", "len.bit_count", "requests.get", "path.join"):
        record = _one(records, name)
        assert record["call_type"] is None, name
    mixed = _one(records, "database.get_user")
    _assert_open(mixed, "ambiguous", "ambiguous_binding")
    assert any(candidate["kind"] == "method" for candidate in mixed["candidates"])
    assert any(candidate["kind"] == "function" for candidate in mixed["candidates"])


def test_package_init_function_is_a_module_attribute(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import services\n"
            "def run():\n"
            "    services.authenticate()\n"
        ),
        "services/__init__.py": "def authenticate():\n    return 1\n",
    })
    record = _one(_in_file(index, "app.py"), "services.authenticate")
    _assert_resolved(
        record,
        _symbol(symbols, "__init__.py", "authenticate"),
        "imported_module",
    )
    assert record["candidates"][0]["module"] == "services"


def test_relative_module_attribute_uses_the_package(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/app.py": (
            "from . import database\n"
            "def run():\n"
            "    database.get_user()\n"
        ),
        "pkg/database.py": "def get_user():\n    return 1\n",
    })
    record = _one(_in_file(index, "app.py"), "database.get_user")
    _assert_resolved(record, _symbol(symbols, "database.py", "get_user"), "imported_module")
    assert record["candidates"][0]["module"] == "pkg.database"


def test_module_attribute_does_not_use_a_method_or_another_file(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import database\n"
            "def get_user():\n"
            "    return 1\n"
            "def run():\n"
            "    database.get_user()\n"
        ),
        "database.py": (
            "class User:\n"
            "    def get_user(self):\n"
            "        return 1\n"
        ),
        "other.py": "def get_user():\n    return 9\n",
    })
    record = _one(_in_file(index, "app.py"), "database.get_user", "run")
    _assert_open(record, "unresolved", "name_not_found")
    assert record["candidates"] == []


def test_ambiguous_functions_in_the_imported_module_stay_ambiguous(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import database\n"
            "def run():\n"
            "    database.get_user()\n"
        ),
        "database.py": (
            "def get_user():\n"
            "    return 1\n"
            "def get_user():\n"
            "    return 2\n"
        ),
    })
    definitions = _symbols(symbols, "database.py", "get_user")
    record = _one(_in_file(index, "app.py"), "database.get_user")
    _assert_open(record, "ambiguous", "ambiguous_binding")
    assert [candidate["start_line"] for candidate in record["candidates"]] == [
        symbol["start_line"] for symbol in definitions
    ]


def test_direct_self_and_cls_methods(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "class Auth:\n"
            "    def validate(self):\n"
            "        return 1\n"
            "    def login(self):\n"
            "        self.validate()\n"
            "    def load(cls):\n"
            "        cls.validate()\n"
        ),
    })
    target = _symbol(symbols, "app.py", "Auth.validate")
    records = _in_file(index, "app.py")
    login = _one(records, "self.validate", "Auth.login")
    load = _one(records, "cls.validate", "Auth.load")
    _assert_resolved(login, target, "direct_method")
    _assert_resolved(load, target, "direct_method")
    assert login["caller_kind"] == "method"
    assert login["caller_name"] == "login"
    assert login["call_type"] == "object_instance"
    assert load["call_type"] == "object_instance"
    assert login["candidates"][0]["module"] == "app"
    assert index.lookup_caller(login["caller_file"], "Auth.login") == (login,)
    assert index.lookup_caller(load["caller_file"], "Auth.load") == (load,)


def test_missing_direct_method_does_not_use_a_base(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "class Base:\n"
            "    def save(self):\n"
            "        return 1\n"
            "class Child(Base):\n"
            "    def run(self):\n"
            "        self.save()\n"
        ),
    })
    record = _one(_in_file(index, "app.py"), "self.save", "Child.run")
    _assert_open(record, "unresolved", "inheritance_not_supported")
    assert record["candidates"] == []
    assert _symbol(symbols, "app.py", "Base.save")["name"] == "save"


def test_same_file_class_method_is_unique_to_that_class(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "class User:\n"
            "    def save(self):\n"
            "        return 1\n"
            "class Other:\n"
            "    def save(self):\n"
            "        return 2\n"
            "def run():\n"
            "    User.save()\n"
            "    User()\n"
        ),
    })
    records = _in_file(index, "app.py")
    class_method = _one(records, "User.save")
    _assert_resolved(
        class_method,
        _symbol(symbols, "app.py", "User.save"),
        "class_method",
    )
    assert class_method["call_type"] == "object_instance"
    _assert_resolved(
        _one(records, "User"),
        _symbol(symbols, "app.py", "User"),
        "module_level",
    )
    assert _one(records, "User.save")["candidates"][0]["qualname"] == "User.save"


def test_imported_class_alias_resolves_the_class_and_direct_method(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "from services import UserService as Service\n"
            "def run():\n"
            "    Service()\n"
            "    Service.save()\n"
        ),
        "services.py": (
            "class UserService:\n"
            "    def save(self):\n"
            "        return 1\n"
        ),
    })
    records = _in_file(index, "app.py")
    _assert_resolved(
        _one(records, "Service"),
        _symbol(symbols, "services.py", "UserService"),
        "imported_symbol",
    )
    _assert_resolved(
        _one(records, "Service.save"),
        _symbol(symbols, "services.py", "UserService.save"),
        "class_method",
    )


def test_unknown_object_and_function_attributes_stay_unresolved(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "class User:\n"
            "    def save(self):\n"
            "        return 1\n"
            "def helper():\n"
            "    return 1\n"
            "def run(self):\n"
            "    user = User()\n"
            "    user.save()\n"
            "    helper.again()\n"
            "    self.save()\n"
        ),
    })
    records = _in_file(index, "app.py")
    _assert_resolved(
        _one(records, "User", "run"),
        _symbol(symbols, "app.py", "User"),
        "module_level",
    )
    user_save = _one(records, "user.save")
    _assert_open(user_save, "unresolved", "unknown_receiver")
    assert user_save["call_type"] is None
    helper_again = _one(records, "helper.again")
    _assert_open(helper_again, "unresolved", "unknown_receiver")
    assert helper_again["call_type"] is None
    self_save = _one(records, "self.save")
    _assert_open(self_save, "unresolved", "unknown_receiver")
    assert self_save["call_type"] is None
    assert user_save["candidates"] == []


def test_nested_self_attribute_is_unsupported(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "class User:\n"
            "    def run(self):\n"
            "        self.profile.save()\n"
        ),
    })
    record = _one(_in_file(index, "app.py"), "self.profile.save")
    _assert_open(record, "unresolved", "unsupported_call_pattern")
    assert record["call_type"] == "object_instance"


def test_parser_drops_super_call_before_resolution(tmp_path):
    """super().flush() is not a resolver input.

    The parser keeps a callee that is a name or an attribute chain. It
    drops a callee rooted in a call, so super().flush() adds no call
    string and no resolution record. super.flush() is a different
    captured attribute. The resolver sees that string only.
    """
    results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def dropped():\n"
            "    super().flush()\n"
            "    marker()\n"
            "def captured():\n"
            "    super()\n"
            "    super.flush()\n"
        ),
    })
    dropped = [
        symbol
        for result in results
        if Path(result["file_path"]).name == "app.py"
        for symbol in result["code_structure"]["symbols"]
        if symbol["qualname"] == "dropped"
    ]
    assert len(dropped) == 1
    assert dropped[0]["calls"] == ["marker"]
    assert dropped[0]["call_sites"] == [{"line": 3, "column": 4}]
    dropped_records = index.lookup_caller(dropped[0]["file_path"], "dropped")
    assert [record["call_name"] for record in dropped_records] == ["marker"]
    captured = _in_file(index, "app.py")
    bare_super = _one(captured, "super", "captured")
    _assert_record(bare_super)
    assert bare_super["status"] == "builtin"
    assert bare_super["call_type"] == "bare"
    assert bare_super["call_expression"] == "super"
    attribute = _one(captured, "super.flush", "captured")
    _assert_open(attribute, "unresolved", "unsupported_call_pattern")
    assert attribute["call_type"] is None
    assert attribute["call_expression"] == "super.flush"


def test_builtins_are_classified_until_a_local_function_shadows_them(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def print():\n"
            "    return 1\n"
            "def run():\n"
            "    print()\n"
            "    len()\n"
            "    ValueError()\n"
        ),
    })
    records = _in_file(index, "app.py")
    _assert_resolved(
        _one(records, "print"),
        _symbol(symbols, "app.py", "print"),
        "module_level",
    )
    for name in ("len", "ValueError"):
        record = _one(records, name)
        _assert_record(record)
        assert record["status"] == "builtin"
        assert record["reason"] is None
        assert record["binding_kind"] == "builtin"
        assert record["target_name"] is None
        assert record["candidates"] == []


def test_local_function_and_external_import_are_not_collapsed(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import os\n"
            "def os():\n"
            "    return 1\n"
            "def run():\n"
            "    os()\n"
        ),
    })
    record = _one(_in_file(index, "app.py"), "os", "run")
    _assert_open(record, "ambiguous", "ambiguous_binding")
    assert len(record["candidates"]) == 1
    assert record["candidates"][0]["qualname"] == "os"
    assert record["candidates"][0]["file_path"] == _symbol(
        symbols, "app.py", "os"
    )["file_path"]


def test_stdlib_calls_are_external_and_third_party_calls_are_not(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import os\n"
            "from os import getcwd\n"
            "import requests\n"
            "from requests import get\n"
            "def run():\n"
            "    os.getcwd()\n"
            "    getcwd()\n"
            "    requests.get()\n"
            "    get()\n"
        ),
    })
    records = _in_file(index, "app.py")
    for name in ("os.getcwd", "getcwd"):
        record = _one(records, name)
        _assert_record(record)
        assert record["status"] == "external"
        assert record["reason"] == "external_dependency"
        assert record["binding_kind"] == "external"
        assert record["target_file"] is None
        assert record["candidates"] == []
    assert _one(records, "os.getcwd")["call_type"] == "module_qualified"
    assert _one(records, "getcwd")["call_type"] == "bare"
    requests_get = _one(records, "requests.get")
    _assert_open(requests_get, "unresolved", "name_not_found")
    assert requests_get["call_type"] is None
    imported_get = _one(records, "get")
    _assert_open(imported_get, "unresolved", "name_not_found")
    assert imported_get["call_type"] == "bare"


def test_star_import_is_not_expanded(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "from database import *\n"
            "def run():\n"
            "    get_user()\n"
        ),
        "database.py": "def get_user():\n    return 1\n",
    })
    record = _one(_in_file(index, "app.py"), "get_user")
    _assert_open(record, "unresolved", "name_not_found")


def test_calling_a_module_object_is_unsupported(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import database\n"
            "def run():\n"
            "    database()\n"
        ),
        "database.py": "def get_user():\n    return 1\n",
    })
    record = _one(_in_file(index, "app.py"), "database")
    _assert_open(record, "unresolved", "unsupported_call_pattern")


def test_same_file_function_and_import_are_both_candidates(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def get_user():\n"
            "    return 1\n"
            "from database import get_user\n"
            "def run():\n"
            "    get_user()\n"
        ),
        "database.py": "def get_user():\n    return 2\n",
    })
    record = _one(_in_file(index, "app.py"), "get_user", "run")
    _assert_open(record, "ambiguous", "ambiguous_binding")
    assert [candidate["file_path"] for candidate in record["candidates"]] == [
        _symbol(symbols, "app.py", "get_user")["file_path"],
        _symbol(symbols, "database.py", "get_user")["file_path"],
    ]


def test_package_symbol_and_submodule_stay_ambiguous(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "import database\n"
            "def run():\n"
            "    database.utils()\n"
        ),
        "database/__init__.py": "def utils():\n    return 1\n",
        "database/utils.py": "def helper():\n    return 2\n",
    })
    record = _one(_in_file(index, "app.py"), "database.utils")
    _assert_open(record, "ambiguous", "ambiguous_binding")
    assert [candidate["kind"] for candidate in record["candidates"]] == [
        "function",
        "module",
    ]
    assert record["candidates"][0]["qualname"] == "utils"
    assert record["candidates"][0]["file_path"] == _symbol(
        symbols, "__init__.py", "utils"
    )["file_path"]
    assert record["candidates"][1]["module"] == "database.utils"
    assert record["candidates"][1]["name"] is None


def test_duplicate_direct_methods_stay_ambiguous(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "class User:\n"
            "    def save(self):\n"
            "        return 1\n"
            "    def save(self):\n"
            "        return 2\n"
            "    def run(self):\n"
            "        self.save()\n"
        ),
    })
    definitions = _symbols(symbols, "app.py", "User.save")
    record = _one(_in_file(index, "app.py"), "self.save")
    _assert_open(record, "ambiguous", "ambiguous_binding")
    assert [candidate["start_line"] for candidate in record["candidates"]] == [
        symbol["start_line"] for symbol in definitions
    ]


def test_same_file_duplicate_functions_do_not_select_a_winner(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def get_user():\n"
            "    return 1\n"
            "def get_user():\n"
            "    return 2\n"
            "def run():\n"
            "    get_user()\n"
        ),
    })
    definitions = _symbols(symbols, "app.py", "get_user")
    record = _one(_in_file(index, "app.py"), "get_user", "run")
    _assert_open(record, "ambiguous", "ambiguous_binding")
    assert [candidate["start_line"] for candidate in record["candidates"]] == [
        symbol["start_line"] for symbol in definitions
    ]


def test_nested_function_call_is_not_attributed_to_the_parent(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def get_user():\n"
            "    return 1\n"
            "def run():\n"
            "    def inner():\n"
            "        get_user()\n"
            "    inner()\n"
        ),
    })
    records = _in_file(index, "app.py")
    assert [record["call_name"] for record in records] == ["inner"]
    _assert_open(records[0], "unresolved", "name_not_found")


def test_module_level_call_is_not_invented(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "get_user()\n"
            "def get_user():\n"
            "    return 1\n"
        ),
    })
    assert index.calls == ()


def test_resolution_does_not_mutate_existing_indexes(tmp_path):
    results, modules, symbols, bindings, index = _prepare(tmp_path, {
        "app.py": (
            "from database import get_user\n"
            "def run():\n"
            "    get_user()\n"
        ),
        "database.py": "def get_user():\n    return 1\n",
    })
    before_results = copy.deepcopy([
        {
            "symbols": result["code_structure"]["symbols"],
            "imports": result["code_structure"]["imports"],
        }
        for result in results
    ])
    before_symbols = copy.deepcopy(list(symbols.symbols))
    before_modules = copy.deepcopy(list(modules.modules))
    before_bindings = copy.deepcopy(list(bindings.bindings))
    again = build_call_resolution_index(results, symbols, modules, bindings)
    assert [
        {
            "symbols": result["code_structure"]["symbols"],
            "imports": result["code_structure"]["imports"],
        }
        for result in results
    ] == before_results
    assert list(symbols.symbols) == before_symbols
    assert list(modules.modules) == before_modules
    assert list(bindings.bindings) == before_bindings
    assert again.calls == index.calls
    record = _one(_in_file(index, "app.py"), "get_user")
    binding_candidate = bindings.bindings[0]["candidates"][0]
    assert record["candidates"][0] is not binding_candidate
    record["candidates"][0]["name"] = "changed"
    assert binding_candidate["name"] == "get_user"
    assert record["target_name"] == "get_user"


def test_lookups_follow_caller_identity_and_are_deterministic(tmp_path):
    _results, _modules, symbols, modules_bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def alpha():\n"
            "    return 1\n"
            "def beta():\n"
            "    return 2\n"
            "def first():\n"
            "    alpha()\n"
            "def second():\n"
            "    beta()\n"
            "    alpha()\n"
        ),
    })
    results, modules, symbol_index, bindings, _calls = _prepare(tmp_path, {
        "app.py": (
            "def alpha():\n"
            "    return 1\n"
            "def beta():\n"
            "    return 2\n"
            "def first():\n"
            "    alpha()\n"
            "def second():\n"
            "    beta()\n"
            "    alpha()\n"
        ),
    })
    rebuilt = build_call_resolution_index(results, symbol_index, modules, bindings)
    caller = _symbol(symbols, "app.py", "second")
    found = index.lookup_caller(caller["file_path"], "second")
    assert isinstance(found, tuple)
    assert [record["call_name"] for record in found] == ["beta", "alpha"]
    assert [record["caller_qualname"] for record in found] == ["second", "second"]
    file_records = index.lookup_file(caller["file_path"])
    assert [record["caller_qualname"] for record in file_records] == [
        "first",
        "second",
        "second",
    ]
    assert file_records[0] is index.calls[0]
    assert rebuilt.calls == index.calls
    assert modules_bindings.lookup_file(caller["file_path"]) == ()


def test_duplicate_caller_resolved_callee_keeps_that_source_span(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "mod.py": (
            "def foo():\n"
            "    helper()\n"
            "def foo():\n"
            "    return 1\n"
            "def helper():\n"
            "    return 1\n"
        ),
    })
    foos = _symbols(symbols, "mod.py", "foo")
    record = _one(_in_file(index, "mod.py"), "helper")
    _assert_resolved(record, _symbol(symbols, "mod.py", "helper"), "module_level")
    assert record["caller_qualname"] == "foo"
    assert record["caller_start_line"] == foos[0]["start_line"]
    assert record["caller_end_line"] == foos[0]["end_line"]
    assert record["caller_start_line"] != foos[1]["start_line"]
    assert record["status"] == "resolved"
    assert record["reason"] is None


def test_duplicate_caller_unresolved_call_keeps_its_source_span(tmp_path):
    _results, _modules, symbols, _bindings, index = _prepare(tmp_path, {
        "mod.py": (
            "def foo(helper):\n"
            "    helper()\n"
            "def foo():\n"
            "    return 1\n"
            "def helper():\n"
            "    return 1\n"
        ),
    })
    foos = _symbols(symbols, "mod.py", "foo")
    record = _one(_in_file(index, "mod.py"), "helper")
    _assert_open(record, "unresolved", "local_shadowing")
    assert record["caller_qualname"] == "foo"
    assert record["caller_start_line"] == foos[0]["start_line"]
    assert record["caller_end_line"] == foos[0]["end_line"]
    assert (record["caller_start_line"], record["caller_end_line"]) != (
        foos[1]["start_line"],
        foos[1]["end_line"],
    )


def _locations(records):
    return [(record["call_line"], record["call_column"]) for record in records]


def test_separate_lines_keep_distinct_resolution_sites(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def caller():\n"
            "    authenticate()\n"
            "    validate()\n"
            "    authenticate()\n"
        ),
    })
    records = _in_file(index, "app.py")
    assert [record["call_name"] for record in records] == [
        "authenticate",
        "validate",
        "authenticate",
    ]
    assert records[0] is not records[2]
    assert _locations(records) == [(2, 4), (3, 4), (4, 4)]


def test_same_line_calls_keep_distinct_resolution_columns(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def caller():\n"
            "    authenticate(); validate(); authenticate()\n"
        ),
    })
    records = _in_file(index, "app.py")
    assert [record["call_name"] for record in records] == [
        "authenticate",
        "validate",
        "authenticate",
    ]
    assert _locations(records) == [(2, 4), (2, 20), (2, 32)]


def test_nested_calls_keep_callee_then_argument_sites(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def caller():\n"
            "    authenticate(validate())\n"
        ),
    })
    records = _in_file(index, "app.py")
    assert [record["call_name"] for record in records] == ["authenticate", "validate"]
    assert _locations(records) == [(2, 4), (2, 17)]


def test_identical_calls_on_one_line_keep_distinct_resolution_columns(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": (
            "def caller():\n"
            "    authenticate(); authenticate()\n"
        ),
    })
    records = _in_file(index, "app.py")
    assert [record["call_name"] for record in records] == ["authenticate", "authenticate"]
    assert records[0] is not records[1]
    assert _locations(records) == [(2, 4), (2, 20)]


def test_resolution_keeps_the_utf8_byte_offset(tmp_path):
    _results, _modules, _symbols, _bindings, index = _prepare(tmp_path, {
        "app.py": "def caller():\n    \"é\"; authenticate()\n",
    })
    record = _one(_in_file(index, "app.py"), "authenticate")
    _assert_open(record, "unresolved", "name_not_found")
    assert record["call_line"] == 2
    assert record["call_column"] == 10


def _synthetic_calls(calls, call_sites=None, include_sites=True):
    symbol = {
        "name": "caller",
        "kind": "function",
        "qualname": "caller",
        "file_path": "app.py",
        "start_line": 1,
        "end_line": 4,
        "parameters": [],
        "calls": calls,
        "is_async": False,
    }
    if include_sites:
        symbol["call_sites"] = call_sites
    index = build_call_resolution_index(
        [{"file_path": "app.py", "code_structure": {"symbols": [symbol]}}],
        SymbolIndex((), {}, {}),
        ModuleIndex((), {}),
        ImportBindingIndex((), {}, {}),
    )
    return symbol, index


def test_missing_call_sites_leave_resolution_locations_unknown():
    symbol, index = _synthetic_calls(
        ["authenticate", "validate"],
        include_sites=False,
    )
    assert "call_sites" not in symbol
    records = index.calls
    assert [record["call_name"] for record in records] == ["authenticate", "validate"]
    assert _locations(records) == [(None, None), (None, None)]
    assert [record["status"] for record in records] == ["unresolved", "unresolved"]


def test_mismatched_call_sites_do_not_shift_resolution_locations():
    sites = [{"line": 9, "column": 1}]
    _symbol, index = _synthetic_calls(
        ["authenticate", "validate", "authenticate"],
        sites,
    )
    records = index.calls
    assert [record["call_name"] for record in records] == [
        "authenticate",
        "validate",
        "authenticate",
    ]
    assert _locations(records) == [(None, None), (None, None), (None, None)]
    assert sites == [{"line": 9, "column": 1}]


def test_invalid_call_site_clears_only_that_resolution_record():
    sites = [
        {"line": 2, "column": 4},
        {"line": "bad", "column": 8},
        "not-a-site",
    ]
    symbol, index = _synthetic_calls(
        ["authenticate", "validate", "authenticate"],
        sites,
    )
    records = index.calls
    assert [record["call_name"] for record in records] == [
        "authenticate",
        "validate",
        "authenticate",
    ]
    assert _locations(records) == [(2, 4), (None, None), (None, None)]
    assert symbol["call_sites"][0]["line"] == 2
    assert symbol["call_sites"][1] == {"line": "bad", "column": 8}
    assert symbol["call_sites"][2] == "not-a-site"
