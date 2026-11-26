"""Repository symbol index: name lookup, qualified-name lookup, duplicates."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Codepilot import (
    SymbolIndex,
    build_definition_index,
    build_symbol_index,
    parse_code,
)


_SYMBOL_FIELDS = (
    "name",
    "kind",
    "qualname",
    "file_path",
    "start_line",
    "end_line",
    "parameters",
    "calls",
    "call_sites",
    "is_async",
)


def _symbol(**overrides):
    record = {
        "name": "widget",
        "kind": "function",
        "qualname": "widget",
        "file_path": "mod.py",
        "start_line": 1,
        "end_line": 2,
        "parameters": ["value"],
        "calls": ["helper"],
        "is_async": False,
    }
    record.update(overrides)
    return record


def _file(path, symbols):
    return {
        "file_path": path,
        "code_structure": {"symbols": symbols},
    }


def _ordered_results():
    """file a defines foo then bar; file b defines foo again."""
    foo_a = _symbol(
        name="foo",
        qualname="foo",
        file_path="a.py",
        start_line=1,
        end_line=2,
        parameters=[],
        calls=["first"],
    )
    bar = _symbol(
        name="bar",
        qualname="bar",
        file_path="a.py",
        start_line=4,
        end_line=5,
        parameters=["item"],
        calls=["from_bar"],
    )
    foo_b = _symbol(
        name="foo",
        qualname="foo",
        file_path="b.py",
        start_line=1,
        end_line=3,
        parameters=["flag"],
        calls=["second"],
    )
    return [
        _file("a.py", [foo_a, bar]),
        _file("b.py", [foo_b]),
    ]


def test_empty_input_produces_an_empty_index():
    assert build_definition_index([]) == {}
    assert build_definition_index([_file("empty.py", [])]) == {}

    index = build_symbol_index([])
    assert isinstance(index, SymbolIndex)
    assert index.symbols == ()
    assert index.by_name == {}
    assert index.by_qualname == {}
    assert index.lookup_name("widget") == ()
    assert index.lookup_qualname("widget") == ()

    empty_file = build_symbol_index([_file("empty.py", [])])
    assert empty_file.symbols == ()
    assert empty_file.by_name == {}
    assert empty_file.by_qualname == {}


def test_build_definition_index_returns_a_plain_dict():
    results = _ordered_results()
    index = build_definition_index(results)
    assert type(index) is dict
    assert not isinstance(index, SymbolIndex)
    assert set(index) == {"foo", "bar"}
    assert "foo.foo" not in index


def test_all_symbol_fields_are_preserved():
    symbol = _symbol(
        name="authenticate",
        kind="method",
        qualname="AuthService.authenticate",
        file_path="auth.py",
        start_line=2,
        end_line=6,
        parameters=["self", "username", "password"],
        calls=["get_user", "verify_password"],
        is_async=False,
    )
    index = build_symbol_index([_file("auth.py", [symbol])])
    record = index.symbols[0]

    assert set(record) == set(_SYMBOL_FIELDS)
    assert record["name"] == "authenticate"
    assert record["kind"] == "method"
    assert record["qualname"] == "AuthService.authenticate"
    assert record["file_path"] == "auth.py"
    assert record["start_line"] == 2
    assert record["end_line"] == 6
    assert record["parameters"] == ["self", "username", "password"]
    assert record["calls"] == ["get_user", "verify_password"]
    assert record["is_async"] is False
    assert record is index.by_name["authenticate"][0]
    assert record is index.by_qualname["AuthService.authenticate"][0]


def test_duplicate_bare_names_across_files_are_preserved():
    alpha = _symbol(name="shared", qualname="shared", file_path="alpha.py", calls=["one"])
    beta = _symbol(
        name="shared",
        qualname="shared",
        file_path="beta.py",
        start_line=8,
        end_line=9,
        calls=["two"],
    )
    results = [_file("alpha.py", [alpha]), _file("beta.py", [beta])]

    definitions = build_definition_index(results)
    assert [entry["file_path"] for entry in definitions["shared"]] == ["alpha.py", "beta.py"]
    assert [entry["calls"] for entry in definitions["shared"]] == [["one"], ["two"]]

    index = build_symbol_index(results)
    found = index.lookup_name("shared")
    assert [entry["file_path"] for entry in found] == ["alpha.py", "beta.py"]
    assert found[0] is not found[1]


def test_duplicate_qualified_names_across_files_are_preserved():
    first = _symbol(
        name="authenticate",
        kind="method",
        qualname="AuthService.authenticate",
        file_path="alpha.py",
        start_line=2,
        end_line=4,
        parameters=["self"],
        calls=["alpha_check"],
    )
    second = _symbol(
        name="authenticate",
        kind="method",
        qualname="AuthService.authenticate",
        file_path="beta.py",
        start_line=10,
        end_line=12,
        parameters=["self", "token"],
        calls=["beta_check"],
    )
    results = [_file("alpha.py", [first]), _file("beta.py", [second])]
    index = build_symbol_index(results)

    found = index.lookup_qualname("AuthService.authenticate")
    assert len(found) == 2
    assert [entry["file_path"] for entry in found] == ["alpha.py", "beta.py"]
    assert [entry["parameters"] for entry in found] == [["self"], ["self", "token"]]
    assert [entry["calls"] for entry in found] == [["alpha_check"], ["beta_check"]]
    assert found[0] is not found[1]
    assert len(index.by_qualname["AuthService.authenticate"]) == 2


def test_duplicate_function_names_within_one_file_are_preserved():
    first = _symbol(
        name="foo",
        qualname="foo",
        file_path="mod.py",
        start_line=1,
        end_line=2,
        parameters=[],
        calls=["first"],
    )
    second = _symbol(
        name="foo",
        qualname="foo",
        file_path="mod.py",
        start_line=4,
        end_line=5,
        parameters=[],
        calls=["second"],
    )
    index = build_symbol_index([_file("mod.py", [first, second])])

    by_name = index.lookup_name("foo")
    by_qualname = index.lookup_qualname("foo")
    assert len(by_name) == 2
    assert len(by_qualname) == 2
    assert [entry["start_line"] for entry in by_name] == [1, 4]
    assert [entry["calls"] for entry in by_name] == [["first"], ["second"]]
    assert [entry["start_line"] for entry in by_qualname] == [1, 4]
    assert by_name[0] is by_qualname[0]
    assert by_name[1] is by_qualname[1]


def test_lookup_by_bare_name_groups_distinct_qualified_names():
    function_save = _symbol(
        name="save",
        kind="function",
        qualname="save",
        file_path="ops.py",
        start_line=1,
        calls=["write_file"],
    )
    method_a = _symbol(
        name="save",
        kind="method",
        qualname="A.save",
        file_path="models.py",
        start_line=3,
        parameters=["self"],
        calls=["store_a"],
    )
    method_b = _symbol(
        name="save",
        kind="method",
        qualname="B.save",
        file_path="models.py",
        start_line=9,
        parameters=["self", "item"],
        calls=["store_b"],
    )
    index = build_symbol_index([
        _file("ops.py", [function_save]),
        _file("models.py", [method_a, method_b]),
    ])

    found = index.lookup_name("save")
    assert [entry["qualname"] for entry in found] == ["save", "A.save", "B.save"]
    assert index.lookup_qualname("save") == (found[0],)
    assert index.lookup_qualname("A.save") == (found[1],)
    assert index.lookup_qualname("B.save") == (found[2],)


def test_lookup_by_qualified_name_returns_that_symbol_only():
    service = _symbol(
        name="AuthService",
        kind="class",
        qualname="AuthService",
        file_path="auth.py",
        parameters=[],
        calls=[],
    )
    authenticate = _symbol(
        name="authenticate",
        kind="method",
        qualname="AuthService.authenticate",
        file_path="auth.py",
        start_line=2,
        end_line=5,
        parameters=["self", "username", "password"],
        calls=["get_user", "verify_password"],
    )
    index = build_symbol_index([_file("auth.py", [service, authenticate])])

    found = index.lookup_qualname("AuthService.authenticate")
    assert len(found) == 1
    assert found[0]["kind"] == "method"
    assert found[0]["parameters"] == ["self", "username", "password"]
    assert found[0]["calls"] == ["get_user", "verify_password"]
    assert index.lookup_qualname("AuthService")[0]["kind"] == "class"
    assert index.lookup_name("AuthService")[0] is index.lookup_qualname("AuthService")[0]


def test_missing_lookup_returns_an_empty_tuple():
    index = build_symbol_index(_ordered_results())
    assert index.lookup_name("missing") == ()
    assert index.lookup_qualname("AuthService.missing") == ()
    assert isinstance(index.lookup_name("missing"), tuple)
    assert isinstance(index.lookup_qualname("AuthService.missing"), tuple)


def test_direct_dictionary_lookup_of_a_missing_key_raises():
    results = _ordered_results()
    definitions = build_definition_index(results)
    index = build_symbol_index(results)

    with pytest.raises(KeyError):
        definitions["missing"]
    with pytest.raises(KeyError):
        index.by_name["missing"]
    with pytest.raises(KeyError):
        index.by_qualname["missing"]


def test_encounter_order_is_preserved():
    results = _ordered_results()
    index = build_symbol_index(results)

    assert [(record["name"], record["file_path"]) for record in index.symbols] == [
        ("foo", "a.py"),
        ("bar", "a.py"),
        ("foo", "b.py"),
    ]
    assert [record["calls"] for record in index.by_name["foo"]] == [["first"], ["second"]]
    assert [record["calls"] for record in index.by_qualname["foo"]] == [["first"], ["second"]]
    assert list(index.by_name) == ["foo", "bar"]
    assert index.symbols[0] is index.by_name["foo"][0]
    assert index.symbols[0] is index.by_qualname["foo"][0]
    assert index.symbols[1] is index.by_name["bar"][0]
    assert index.symbols[2] is index.by_name["foo"][1]

    definitions = build_definition_index(results)
    assert list(definitions) == ["foo", "bar"]
    assert [record["file_path"] for record in definitions["foo"]] == ["a.py", "b.py"]
    assert [record["calls"] for record in definitions["bar"]] == [["from_bar"]]


def test_async_function_and_method_metadata_is_preserved():
    fetch_user = _symbol(
        name="fetch_user",
        kind="function",
        qualname="fetch_user",
        file_path="store.py",
        parameters=["user_id"],
        calls=["load"],
        is_async=True,
    )
    store = _symbol(
        name="Store",
        kind="class",
        qualname="Store",
        file_path="store.py",
        start_line=4,
        end_line=7,
        parameters=[],
        calls=[],
        is_async=False,
    )
    save = _symbol(
        name="save",
        kind="method",
        qualname="Store.save",
        file_path="store.py",
        start_line=5,
        end_line=6,
        parameters=["self", "item"],
        calls=["persist"],
        is_async=True,
    )
    sync_fn = _symbol(
        name="sync_fn",
        kind="function",
        qualname="sync_fn",
        file_path="store.py",
        start_line=9,
        end_line=10,
        parameters=[],
        calls=[],
        is_async=False,
    )
    index = build_symbol_index([_file("store.py", [fetch_user, store, save, sync_fn])])

    assert index.lookup_qualname("fetch_user")[0]["is_async"] is True
    assert index.lookup_qualname("fetch_user")[0]["kind"] == "function"
    assert index.lookup_qualname("Store.save")[0]["is_async"] is True
    assert index.lookup_qualname("Store.save")[0]["kind"] == "method"
    assert index.lookup_qualname("Store")[0]["is_async"] is False
    assert index.lookup_qualname("sync_fn")[0]["is_async"] is False

    definitions = build_definition_index([_file("store.py", [fetch_user, store, save, sync_fn])])
    assert definitions["fetch_user"][0]["is_async"] is True
    assert definitions["save"][0]["is_async"] is True
    assert definitions["Store"][0]["is_async"] is False


def test_parameters_and_calls_are_copied():
    symbol = _symbol(parameters=["value"], calls=["helper"])
    index = build_symbol_index([_file("mod.py", [symbol])])
    record = index.symbols[0]

    assert record is not symbol
    assert record["parameters"] == ["value"]
    assert record["calls"] == ["helper"]
    assert record["parameters"] is not symbol["parameters"]
    assert record["calls"] is not symbol["calls"]

    definitions = build_definition_index([_file("mod.py", [symbol])])
    assert definitions["widget"][0]["parameters"] is not symbol["parameters"]
    assert definitions["widget"][0]["calls"] is not symbol["calls"]
    assert record["call_sites"] == [{"line": None, "column": None}]
    assert record["call_sites"][0] is not definitions["widget"][0]["call_sites"][0]


def test_call_sites_and_their_dictionaries_are_copied():
    first = {"line": 2, "column": 4}
    second = {"line": 3, "column": 0}
    symbol = _symbol(calls=["helper", "other"], call_sites=[first, second])
    index = build_symbol_index([_file("mod.py", [symbol])])
    record = index.symbols[0]

    assert record["calls"] == ["helper", "other"]
    assert record["call_sites"] == [
        {"line": 2, "column": 4},
        {"line": 3, "column": 0},
    ]
    assert record["call_sites"] is not symbol["call_sites"]
    assert record["call_sites"][0] is not first
    assert record["call_sites"][1] is not second
    record["call_sites"][0]["line"] = 9
    record["call_sites"].append({"line": 4, "column": 1})
    assert symbol["call_sites"] == [first, second]
    assert first["line"] == 2
    assert second["column"] == 0

    definitions = build_definition_index([_file("mod.py", [symbol])])
    copied = definitions["widget"][0]["call_sites"]
    assert copied[0] is not symbol["call_sites"][0]
    assert copied[1] is not symbol["call_sites"][1]


def test_missing_call_sites_become_unknown_locations():
    symbol = _symbol(calls=["one", "two"])
    record = build_symbol_index([_file("mod.py", [symbol])]).symbols[0]
    assert record["calls"] == ["one", "two"]
    assert record["call_sites"] == [
        {"line": None, "column": None},
        {"line": None, "column": None},
    ]


def test_mismatched_call_sites_do_not_shift_locations():
    symbol = _symbol(
        calls=["authenticate", "validate", "authenticate"],
        call_sites=[{"line": 9, "column": 1}],
    )
    record = build_symbol_index([_file("mod.py", [symbol])]).symbols[0]
    assert record["calls"] == ["authenticate", "validate", "authenticate"]
    assert record["call_sites"] == [
        {"line": None, "column": None},
        {"line": None, "column": None},
        {"line": None, "column": None},
    ]


def test_invalid_call_site_clears_only_that_occurrence():
    symbol = _symbol(
        calls=["authenticate", "validate", "authenticate"],
        call_sites=[
            {"line": 2, "column": 4},
            {"line": "bad", "column": 8},
            "not-a-site",
        ],
    )
    record = build_symbol_index([_file("mod.py", [symbol])]).symbols[0]
    assert record["calls"] == ["authenticate", "validate", "authenticate"]
    assert record["call_sites"] == [
        {"line": 2, "column": 4},
        {"line": None, "column": None},
        {"line": None, "column": None},
    ]
    assert record["call_sites"][0] is not symbol["call_sites"][0]


def test_original_parser_symbol_mutations_do_not_affect_indexed_records():
    symbol = _symbol(
        name="widget",
        qualname="widget",
        parameters=["value"],
        calls=["helper"],
        file_path="mod.py",
    )
    results = [_file("mod.py", [symbol])]
    index = build_symbol_index(results)
    definitions = build_definition_index(results)

    symbol["parameters"].append("extra")
    symbol["calls"].append("other")
    symbol["name"] = "renamed"
    symbol["file_path"] = "changed.py"
    symbol["is_async"] = True

    record = index.symbols[0]
    assert record["parameters"] == ["value"]
    assert record["calls"] == ["helper"]
    assert record["name"] == "widget"
    assert record["file_path"] == "mod.py"
    assert record["is_async"] is False
    assert definitions["widget"][0]["calls"] == ["helper"]
    assert definitions["widget"][0]["parameters"] == ["value"]


def test_mutating_a_shared_record_is_visible_through_all_views():
    index = build_symbol_index(_ordered_results())
    record = index.lookup_name("foo")[0]

    record["calls"].append("seen")
    record["is_async"] = True

    assert index.symbols[0]["calls"] == ["first", "seen"]
    assert index.by_name["foo"][0]["calls"] == ["first", "seen"]
    assert index.by_qualname["foo"][0]["is_async"] is True
    assert index.lookup_name("foo")[0] is record
    assert index.lookup_qualname("foo")[0] is record
    assert index.symbols[0] is record


def test_mutating_a_returned_lookup_tuple_does_not_change_index_collections():
    index = build_symbol_index(_ordered_results())
    found = index.lookup_name("foo")
    assert isinstance(found, tuple)
    assert len(index.by_name["foo"]) == 2
    assert len(index.symbols) == 3

    with pytest.raises(TypeError):
        found[0] = _symbol(name="replaced")

    extended = found + (_symbol(name="extra", qualname="extra"),)
    assert len(extended) == 3
    assert len(index.by_name["foo"]) == 2
    assert [record["name"] for record in index.by_name["foo"]] == ["foo", "foo"]
    assert len(index.by_qualname["foo"]) == 2
    assert len(index.symbols) == 3
    assert index.lookup_name("foo") == found
    assert "extra" not in index.by_name


def test_file_path_none_is_preserved():
    symbol = _symbol(file_path=None)
    index = build_symbol_index([_file("ignored.py", [symbol])])
    assert index.symbols[0]["file_path"] is None
    assert index.lookup_name("widget")[0]["file_path"] is None

    definitions = build_definition_index([_file("ignored.py", [symbol])])
    assert definitions["widget"][0]["file_path"] is None


def test_calls_remain_unresolved_strings():
    shared = _symbol(
        name="shared",
        qualname="shared",
        file_path="alpha.py",
        parameters=[],
        calls=[],
    )
    caller = _symbol(
        name="caller",
        qualname="caller",
        file_path="beta.py",
        start_line=1,
        end_line=3,
        parameters=[],
        calls=["shared", "shared", "other.method"],
    )
    index = build_symbol_index([
        _file("alpha.py", [shared]),
        _file("beta.py", [caller]),
    ])
    record = index.lookup_name("caller")[0]

    assert record["calls"] == ["shared", "shared", "other.method"]
    assert all(isinstance(name, str) for name in record["calls"])
    assert set(record) == set(_SYMBOL_FIELDS)
    assert index.lookup_name("shared")[0]["file_path"] == "alpha.py"
    assert "alpha.py" not in record["calls"]


def test_both_public_builders_produce_matching_by_name_contents():
    results = _ordered_results()
    definitions = build_definition_index(results)
    by_name = build_symbol_index(results).by_name

    assert definitions == by_name
    assert definitions is not by_name
    assert definitions["foo"] is not by_name["foo"]
    assert definitions["foo"][0] is not by_name["foo"][0]
    assert definitions["bar"][0] == by_name["bar"][0]


def test_existing_parser_behavior_remains_unchanged():
    source = (
        "class AuthService:\n"
        "    def authenticate(self, username, password):\n"
        "        get_user(username)\n"
        "        verify_password(password)\n"
        "\n"
        "    async def logout(self, username):\n"
        "        delete_session(username)\n"
        "\n"
        "async def fetch_user(user_id):\n"
        "    return await load(user_id)\n"
        "\n"
        "def foo():\n"
        "    first()\n"
        "\n"
        "def foo():\n"
        "    second()\n"
        "    def nested():\n"
        "        nested_call()\n"
        "\n"
        "@logged()\n"
        "def handler(user=load_user()):\n"
        "    render(user)\n"
        "\n"
        "def mixed():\n"
        "    keep_me()\n"
        "    items[0].save()\n"
        "    get_client().connect()\n"
        "    keep_me()\n"
    )
    symbols = parse_code(source)["symbols"]
    assert [(item["kind"], item["qualname"], item["is_async"], item["parameters"], item["calls"]) for item in symbols] == [
        ("class", "AuthService", False, [], []),
        ("method", "AuthService.authenticate", False, ["self", "username", "password"], ["get_user", "verify_password"]),
        ("method", "AuthService.logout", True, ["self", "username"], ["delete_session"]),
        ("function", "fetch_user", True, ["user_id"], ["load"]),
        ("function", "foo", False, [], ["first"]),
        ("function", "foo", False, [], ["second"]),
        ("function", "handler", False, ["user"], ["render"]),
        ("function", "mixed", False, [], ["keep_me", "keep_me"]),
    ]
    assert all(item["file_path"] is None for item in symbols)
    names = [item["name"] for item in symbols]
    assert names.count("foo") == 2
    assert "nested" not in names
    assert "nested_call" not in symbols[5]["calls"]

    for symbol in symbols:
        symbol["file_path"] = "sample.py"
    results = [_file("sample.py", symbols)]
    index = build_symbol_index(results)
    definitions = build_definition_index(results)

    assert [(record["qualname"], record["calls"]) for record in index.symbols] == [
        (item["qualname"], item["calls"]) for item in symbols
    ]
    assert [record["start_line"] for record in index.lookup_name("foo")] == [
        symbols[4]["start_line"],
        symbols[5]["start_line"],
    ]
    assert definitions["authenticate"][0]["qualname"] == "AuthService.authenticate"
    assert definitions["authenticate"][0]["parameters"] == ["self", "username", "password"]
    assert definitions["foo"][0]["calls"] is not symbols[4]["calls"]
    assert definitions["foo"][0]["calls"] == ["first"]
