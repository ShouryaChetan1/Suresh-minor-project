import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import (
    analyze_file,
    analyze_repository,
    build_definition_index,
    parse_code,
)


def _symbols(source):
    return parse_code(source)["symbols"]


def _named(symbols, name):
    return [symbol for symbol in symbols if symbol["name"] == name]


def _expected_span(source, predicate):
    for node in ast.parse(source).body:
        if predicate(node):
            return node.lineno, node.end_lineno
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if predicate(child):
                    return child.lineno, child.end_lineno
    raise AssertionError("no matching AST node for expected line span")


@pytest.fixture
def auth_source():
    return (
        "class AuthService:\n"
        "    def authenticate(self, username, password):\n"
        "        user = get_user(username)\n"
        "        verify_password(password, user.password)\n"
        "\n"
        "    def logout(self, username):\n"
        "        delete_session(username)\n"
    )


def test_multiple_top_level_functions_are_preserved():
    source = (
        "def foo():\n"
        "    pass\n"
        "\n"
        "def bar():\n"
        "    pass\n"
    )
    symbols = _symbols(source)
    functions = [s for s in symbols if s["kind"] == "function"]
    assert [s["name"] for s in functions] == ["foo", "bar"]
    assert [s["qualname"] for s in functions] == ["foo", "bar"]


def test_duplicate_function_names_in_one_file_are_preserved():
    source = (
        "def foo():\n"
        "    first()\n"
        "\n"
        "def foo():\n"
        "    second()\n"
    )
    symbols = _named(_symbols(source), "foo")
    assert len(symbols) == 2
    assert symbols[0]["kind"] == "function"
    assert symbols[1]["kind"] == "function"
    assert symbols[0]["start_line"] != symbols[1]["start_line"]
    assert symbols[0]["calls"] == ["first"]
    assert symbols[1]["calls"] == ["second"]


def test_classes_and_methods_have_correct_qualified_names(auth_source):
    symbols = _symbols(auth_source)
    by_name = {s["qualname"]: s for s in symbols}

    assert by_name["AuthService"]["kind"] == "class"
    assert by_name["AuthService"]["name"] == "AuthService"
    assert by_name["AuthService"]["parameters"] == []
    assert by_name["AuthService"]["calls"] == []

    authenticate = by_name["AuthService.authenticate"]
    assert authenticate["kind"] == "method"
    assert authenticate["name"] == "authenticate"
    assert authenticate["parameters"] == ["self", "username", "password"]
    assert authenticate["calls"] == ["get_user", "verify_password"]

    logout = by_name["AuthService.logout"]
    assert logout["kind"] == "method"
    assert logout["qualname"] == "AuthService.logout"
    assert logout["parameters"] == ["self", "username"]
    assert logout["calls"] == ["delete_session"]


def test_async_functions_and_async_methods_are_identified():
    source = (
        "async def fetch_user(user_id):\n"
        "    return await load(user_id)\n"
        "\n"
        "class Store:\n"
        "    async def save(self, item):\n"
        "        persist(item)\n"
        "\n"
        "def sync_fn():\n"
        "    pass\n"
    )
    symbols = _symbols(source)
    by_qualname = {s["qualname"]: s for s in symbols}

    assert by_qualname["fetch_user"]["kind"] == "function"
    assert by_qualname["fetch_user"]["is_async"] is True

    assert by_qualname["Store.save"]["kind"] == "method"
    assert by_qualname["Store.save"]["is_async"] is True

    assert by_qualname["Store"]["is_async"] is False
    assert by_qualname["sync_fn"]["is_async"] is False


def test_recursive_attribute_calls_are_extracted():
    source = (
        "def persist(user):\n"
        "    user.save()\n"
        "    mod.api.client.connect()\n"
    )
    persist = _named(_symbols(source), "persist")[0]
    assert persist["calls"] == ["user.save", "mod.api.client.connect"]


def test_unsupported_call_expressions_are_skipped():
    source = (
        "def mixed():\n"
        "    keep_me()\n"
        "    items[0].save()\n"
        "    get_client().connect()\n"
        "    factory()()\n"
    )
    mixed = _named(_symbols(source), "mixed")[0]
    assert mixed["calls"] == ["keep_me"]
    assert mixed["call_sites"] == [{"line": 2, "column": 4}]


def test_nested_function_calls_are_not_attributed_to_parent():
    source = (
        "def parent():\n"
        "    outer_call()\n"
        "    def nested():\n"
        "        nested_call()\n"
        "    nested()\n"
    )
    symbols = _symbols(source)
    parent = _named(symbols, "parent")[0]
    assert parent["calls"] == ["outer_call", "nested"]
    assert parent["call_sites"] == [
        {"line": 2, "column": 4},
        {"line": 5, "column": 4},
    ]
    assert "nested_call" not in parent["calls"]
    assert _named(symbols, "nested") == []


def test_calls_inside_if_for_while_and_try_blocks_are_retained():
    source = (
        "def workflow(items):\n"
        "    if items:\n"
        "        on_if()\n"
        "    for item in items:\n"
        "        on_for()\n"
        "    while items:\n"
        "        on_while()\n"
        "        break\n"
        "    try:\n"
        "        on_try()\n"
        "    except Exception:\n"
        "        on_except()\n"
    )
    workflow = _named(_symbols(source), "workflow")[0]
    assert workflow["calls"] == [
        "on_if",
        "on_for",
        "on_while",
        "on_try",
        "on_except",
    ]


def test_decorator_and_default_argument_calls_are_excluded():
    source = (
        "@logged()\n"
        "@app.route('/login')\n"
        "def handler(user=load_user()):\n"
        "    render(user)\n"
    )
    handler = _named(_symbols(source), "handler")[0]
    assert handler["calls"] == ["render"]
    assert handler["call_sites"] == [{"line": 4, "column": 4}]
    assert "logged" not in handler["calls"]
    assert "app.route" not in handler["calls"]
    assert "load_user" not in handler["calls"]


def test_start_and_end_line_numbers_match_ast(auth_source):
    symbols = {s["qualname"]: s for s in _symbols(auth_source)}

    class_start, class_end = _expected_span(
        auth_source, lambda node: isinstance(node, ast.ClassDef) and node.name == "AuthService"
    )
    auth_start, auth_end = _expected_span(
        auth_source, lambda node: isinstance(node, ast.FunctionDef) and node.name == "authenticate"
    )
    logout_start, logout_end = _expected_span(
        auth_source, lambda node: isinstance(node, ast.FunctionDef) and node.name == "logout"
    )

    assert symbols["AuthService"]["start_line"] == class_start
    assert symbols["AuthService"]["end_line"] == class_end
    assert symbols["AuthService.authenticate"]["start_line"] == auth_start
    assert symbols["AuthService.authenticate"]["end_line"] == auth_end
    assert symbols["AuthService.logout"]["start_line"] == logout_start
    assert symbols["AuthService.logout"]["end_line"] == logout_end


def test_definition_index_uses_actual_symbol_names(tmp_path):
    (tmp_path / "mod.py").write_text(
        "def get_user(name):\n"
        "    return name\n"
        "\n"
        "class AuthService:\n"
        "    def authenticate(self):\n"
        "        pass\n",
        encoding="utf-8",
    )
    results = analyze_repository(str(tmp_path))
    index = build_definition_index(results)

    assert "Functions" not in index
    assert set(index) == {"get_user", "AuthService", "authenticate"}
    assert index["get_user"][0]["kind"] == "function"
    assert index["get_user"][0]["qualname"] == "get_user"


def test_duplicate_definitions_across_files_are_preserved(tmp_path):
    (tmp_path / "alpha.py").write_text("def shared():\n    return 1\n", encoding="utf-8")
    (tmp_path / "beta.py").write_text("def shared():\n    return 2\n", encoding="utf-8")

    index = build_definition_index(analyze_repository(str(tmp_path)))
    entries = index["shared"]
    assert len(entries) == 2
    paths = {Path(entry["file_path"]).name for entry in entries}
    assert paths == {"alpha.py", "beta.py"}
    assert all(entry["kind"] == "function" for entry in entries)


def test_methods_are_included_in_the_definition_index(tmp_path):
    (tmp_path / "auth.py").write_text(
        "class AuthService:\n"
        "    def authenticate(self):\n"
        "        pass\n"
        "    def logout(self):\n"
        "        pass\n",
        encoding="utf-8",
    )
    index = build_definition_index(analyze_repository(str(tmp_path)))

    assert index["authenticate"][0]["kind"] == "method"
    assert index["authenticate"][0]["qualname"] == "AuthService.authenticate"
    assert index["logout"][0]["kind"] == "method"
    assert index["logout"][0]["qualname"] == "AuthService.logout"
    assert index["AuthService"][0]["kind"] == "class"


def test_syntax_error_in_one_file_does_not_stop_analysis_of_others(tmp_path):
    (tmp_path / "good.py").write_text("def ok():\n    return True\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("def (\n", encoding="utf-8")

    results = analyze_repository(str(tmp_path))
    assert len(results) == 1
    assert Path(results[0]["file_path"]).name == "good.py"
    names = [s["name"] for s in results[0]["code_structure"]["symbols"]]
    assert names == ["ok"]


def test_empty_python_files_are_handled(tmp_path):
    empty = tmp_path / "empty.py"
    empty.write_text("", encoding="utf-8")

    analyzed = analyze_file(str(empty))
    assert analyzed is not None
    assert analyzed["file_path"] == str(empty)
    assert analyzed["code_structure"]["symbols"] == []

    results = analyze_repository(str(tmp_path))
    assert len(results) == 1
    assert results[0]["code_structure"]["symbols"] == []
    assert build_definition_index(results) == {}


def _caller_sites(source):
    caller = _named(_symbols(source), "caller")[0]
    assert isinstance(caller["calls"], list)
    assert all(isinstance(name, str) for name in caller["calls"])
    return caller["calls"], caller["call_sites"]


def test_calls_on_separate_lines_keep_distinct_sites():
    calls, sites = _caller_sites(
        "def caller():\n"
        "    authenticate()\n"
        "    validate()\n"
        "    authenticate()\n"
    )
    assert calls == ["authenticate", "validate", "authenticate"]
    assert sites == [
        {"line": 2, "column": 4},
        {"line": 3, "column": 4},
        {"line": 4, "column": 4},
    ]
    assert sites[0] is not sites[2]


def test_calls_on_one_line_keep_distinct_columns():
    calls, sites = _caller_sites(
        "def caller():\n"
        "    authenticate(); validate(); authenticate()\n"
    )
    assert calls == ["authenticate", "validate", "authenticate"]
    assert sites == [
        {"line": 2, "column": 4},
        {"line": 2, "column": 20},
        {"line": 2, "column": 32},
    ]


def test_nested_call_sites_follow_callee_then_argument():
    calls, sites = _caller_sites(
        "def caller():\n"
        "    authenticate(validate())\n"
    )
    assert calls == ["authenticate", "validate"]
    assert sites == [
        {"line": 2, "column": 4},
        {"line": 2, "column": 17},
    ]


def test_identical_calls_on_one_line_keep_distinct_columns():
    calls, sites = _caller_sites(
        "def caller():\n"
        "    authenticate(); authenticate()\n"
    )
    assert calls == ["authenticate", "authenticate"]
    assert sites == [
        {"line": 2, "column": 4},
        {"line": 2, "column": 20},
    ]


def test_call_column_preserves_the_utf8_byte_offset():
    calls, sites = _caller_sites(
        "def caller():\n"
        "    \"é\"; authenticate()\n"
    )
    assert calls == ["authenticate"]
    assert sites == [{"line": 2, "column": 10}]


def test_importing_codepilot_produces_no_output_and_does_not_analyze_a_repository():
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) if not existing else str(ROOT) + os.pathsep + existing

    completed = subprocess.run(
        [sys.executable, "-c", "import Codepilot"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == ""
    assert completed.stderr == ""
