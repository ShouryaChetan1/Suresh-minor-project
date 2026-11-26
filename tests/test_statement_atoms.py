"""Direct statement atoms for module, function, and class suites."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spans import StatementAtom, definition_spans, suite_statement_atoms


def _atoms(source):
    found = suite_statement_atoms(source)
    assert found == suite_statement_atoms(source)
    for atom in found:
        assert type(atom) is StatementAtom
        assert type(atom.start_line) is int
        assert type(atom.end_line) is int
        assert 1 <= atom.start_line <= atom.end_line
        if atom.owner is None:
            continue
        assert type(atom.owner) is tuple and len(atom.owner) == 4
        kind, qualname, node_start, node_end = atom.owner
        assert kind in {"function", "class", "method"}
        assert type(qualname) is str and qualname != ""
        assert type(node_start) is int and type(node_end) is int
        assert node_start <= node_end
    return found


def _view(span):
    return (
        span.name,
        span.qualname,
        span.parent_qualname,
        span.symbol_kind,
        span.is_async,
        span.nested,
        span.indexed,
        span.node_start_line,
        span.node_end_line,
        span.decorator_start_line,
        span.effective_start_line,
        span.effective_end_line,
    )


def test_module_statements_keep_prelude_blanks():
    source = "import os\n\nVALUE = 1\n"
    assert _atoms(source) == (
        StatementAtom(None, 1, 1),
        StatementAtom(None, 2, 3),
    )


def test_function_body_statements_are_owned_by_the_function():
    source = (
        "def process():\n"
        "    first = 1\n"
        "\n"
        "    second = 2\n"
    )
    owner = ("function", "process", 1, 4)
    assert _atoms(source) == (
        StatementAtom(None, 1, 4),
        StatementAtom(owner, 2, 2),
        StatementAtom(owner, 3, 4),
    )


def test_class_body_statements_and_methods_keep_their_owners():
    source = (
        "class Box:\n"
        "    value = 1\n"
        "\n"
        "    def method(self):\n"
        "        return value\n"
    )
    box = ("class", "Box", 1, 5)
    method = ("method", "Box.method", 4, 5)
    assert _atoms(source) == (
        StatementAtom(None, 1, 5),
        StatementAtom(box, 2, 2),
        StatementAtom(box, 3, 5),
        StatementAtom(method, 5, 5),
    )
    spans = definition_spans(source)
    assert _view(spans[0]) == (
        "Box", "Box", None, "class", False, False, True,
        1, 5, None, 1, 5,
    )
    assert _view(spans[1]) == (
        "method", "Box.method", "Box", "method", False, False, True,
        4, 5, None, 3, 5,
    )


def test_nested_function_body_is_not_a_parent_statement():
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner\n"
    )
    outer = ("function", "outer", 1, 4)
    inner = ("function", "outer.<locals>.inner", 2, 3)
    assert _atoms(source) == (
        StatementAtom(None, 1, 4),
        StatementAtom(outer, 2, 3),
        StatementAtom(inner, 3, 3),
        StatementAtom(outer, 4, 4),
    )
    assert [span.qualname for span in definition_spans(source)] == [
        "outer",
        "outer.<locals>.inner",
    ]


def test_nested_class_and_method_keep_separate_body_atoms():
    source = (
        "def outer():\n"
        "    class Inner:\n"
        "        def method(self):\n"
        "            return 1\n"
    )
    outer = ("function", "outer", 1, 4)
    inner = ("class", "outer.<locals>.Inner", 2, 4)
    method = ("method", "outer.<locals>.Inner.method", 3, 4)
    assert _atoms(source) == (
        StatementAtom(None, 1, 4),
        StatementAtom(outer, 2, 4),
        StatementAtom(inner, 3, 4),
        StatementAtom(method, 4, 4),
    )
    spans = definition_spans(source)
    assert [span.qualname for span in spans] == [
        "outer",
        "outer.<locals>.Inner",
        "outer.<locals>.Inner.method",
    ]
    assert [span.symbol_kind for span in spans] == ["function", "class", "method"]
    assert [span.indexed for span in spans] == [True, False, False]


def test_compound_clauses_do_not_emit_their_statements():
    source = (
        "def outer(items):\n"
        "    if items:\n"
        "        def left():\n"
        "            return 1\n"
        "    else:\n"
        "        def right():\n"
        "            return 2\n"
        "        pass\n"
    )
    outer = ("function", "outer", 1, 8)
    left = ("function", "outer.<locals>.left", 3, 4)
    right = ("function", "outer.<locals>.right", 6, 7)
    assert _atoms(source) == (
        StatementAtom(None, 1, 8),
        StatementAtom(outer, 2, 8),
        StatementAtom(left, 4, 4),
        StatementAtom(right, 7, 7),
    )
    found = definition_spans(source)
    assert [span.qualname for span in found] == [
        "outer",
        "outer.<locals>.left",
        "outer.<locals>.right",
    ]
    assert [span.parent_qualname for span in found[1:]] == ["outer", "outer"]
    assert found[1].effective_end_line < 5
    assert found[2].effective_start_line > 5


def test_class_conditional_keeps_clause_definitions_out_of_the_class_atoms():
    source = (
        "class Box:\n"
        "    def direct(self):\n"
        "        return 1\n"
        "\n"
        "    if cond:\n"
        "        # note\n"
        "        def method(self):\n"
        "            def inner():\n"
        "                return 2\n"
        "            return inner\n"
        "\n"
        "        class Inner:\n"
        "            def deeper(self):\n"
        "                return 3\n"
    )
    box = ("class", "Box", 1, 14)
    direct = ("method", "Box.direct", 2, 3)
    method = ("method", "Box.method", 7, 10)
    inner = ("function", "Box.method.<locals>.inner", 8, 9)
    nested = ("class", "Box.Inner", 12, 14)
    deeper = ("method", "Box.Inner.deeper", 13, 14)
    assert _atoms(source) == (
        StatementAtom(None, 1, 14),
        StatementAtom(box, 2, 3),
        StatementAtom(direct, 3, 3),
        StatementAtom(box, 4, 14),
        StatementAtom(method, 8, 9),
        StatementAtom(inner, 9, 9),
        StatementAtom(method, 10, 10),
        StatementAtom(nested, 13, 14),
        StatementAtom(deeper, 14, 14),
    )
    found = definition_spans(source)
    by_name = {span.qualname: span for span in found}
    assert set(by_name) == {
        "Box",
        "Box.direct",
        "Box.method",
        "Box.method.<locals>.inner",
        "Box.Inner",
        "Box.Inner.deeper",
    }
    assert by_name["Box.method"].node_start_line == 7
    assert by_name["Box.method"].effective_start_line == 6
    assert by_name["Box.method"].indexed is False
    assert by_name["Box.direct"].indexed is True
    assert by_name["Box.Inner"].symbol_kind == "class"
    assert by_name["Box.Inner.deeper"].symbol_kind == "method"


def test_decorators_comments_and_trailing_suffixes_follow_span_ownership():
    decorated = "@decorator\ndef process():\n    return True\n"
    process = ("function", "process", 2, 3)
    assert _atoms(decorated) == (
        StatementAtom(None, 1, 3),
        StatementAtom(process, 3, 3),
    )
    assert _view(definition_spans(decorated)[0]) == (
        "process", "process", None, "function", False, False, True,
        2, 3, 1, 1, 3,
    )

    between = "@first\n# between\n@second\ndef process():\n    return True\n"
    between_owner = ("function", "process", 4, 5)
    assert _atoms(between) == (
        StatementAtom(None, 1, 5),
        StatementAtom(between_owner, 5, 5),
    )
    between_span = definition_spans(between)[0]
    assert between_span.decorator_start_line == 1
    assert (between_span.effective_start_line, between_span.effective_end_line) == (1, 5)

    blanks = "def first():\n    return 1\n\ndef second():\n    return 2\n"
    assert _atoms(blanks) == (
        StatementAtom(None, 1, 2),
        StatementAtom(("function", "first", 1, 2), 2, 2),
        StatementAtom(None, 3, 5),
        StatementAtom(("function", "second", 4, 5), 5, 5),
    )
    first, second = definition_spans(blanks)
    assert (first.effective_start_line, first.effective_end_line) == (1, 2)
    assert (second.node_start_line, second.effective_start_line, second.effective_end_line) == (4, 3, 5)

    trailing = "def process():\n    return True\n# done\n"
    assert _atoms(trailing) == (
        StatementAtom(None, 1, 3),
        StatementAtom(("function", "process", 1, 2), 2, 2),
    )
    trailing_span = definition_spans(trailing)[0]
    assert (trailing_span.node_start_line, trailing_span.node_end_line) == (1, 2)
    assert (trailing_span.effective_start_line, trailing_span.effective_end_line) == (1, 3)

    following = "def process():\n    return True\n# note\nVALUE = 2\n"
    assert _atoms(following) == (
        StatementAtom(None, 1, 2),
        StatementAtom(("function", "process", 1, 2), 2, 2),
        StatementAtom(None, 3, 4),
    )
    assert definition_spans(following)[0].effective_end_line == 2

    indented = "def process():\n    return True\n    # done\n"
    assert _atoms(indented) == (
        StatementAtom(None, 1, 3),
        StatementAtom(("function", "process", 1, 2), 2, 2),
    )


def test_class_docstring_stops_the_method_prelude():
    source = (
        "class Box:\n"
        '    """doc"""\n'
        "\n"
        "    def method(self):\n"
        "        return 1\n"
    )
    box = ("class", "Box", 1, 5)
    method = ("method", "Box.method", 4, 5)
    assert _atoms(source) == (
        StatementAtom(None, 1, 5),
        StatementAtom(box, 2, 2),
        StatementAtom(box, 3, 5),
        StatementAtom(method, 5, 5),
    )


def test_same_line_statements_merge_into_one_atom():
    assert _atoms("a(); b()\n") == (StatementAtom(None, 1, 1),)
    assert _atoms("a(); b()  # done\n") == (StatementAtom(None, 1, 1),)
    assert _atoms("a(); b()\n# done\n") == (StatementAtom(None, 1, 2),)

    shared = "value = (\n    1\n); other = 2\n"
    assert _atoms(shared) == (StatementAtom(None, 1, 3),)

    source = "def process():\n    a(); b()\n"
    owner = ("function", "process", 1, 2)
    assert _atoms(source) == (
        StatementAtom(None, 1, 2),
        StatementAtom(owner, 2, 2),
    )
    inline = "def process(): return True\n"
    assert _atoms(inline) == (
        StatementAtom(None, 1, 1),
        StatementAtom(("function", "process", 1, 1), 1, 1),
    )


def test_multiline_statements_keep_their_full_line_range():
    assignments = (
        "value = (\n"
        "    1,\n"
        "    2,\n"
        ")\n"
        "other = 3\n"
    )
    assert _atoms(assignments) == (
        StatementAtom(None, 1, 4),
        StatementAtom(None, 5, 5),
    )

    source = (
        "@decorator\n"
        "def process(\n"
        "    value,\n"
        "    other,\n"
        "):\n"
        "    return value\n"
    )
    owner = ("function", "process", 2, 6)
    assert _atoms(source) == (
        StatementAtom(None, 1, 6),
        StatementAtom(owner, 6, 6),
    )
    assert _view(definition_spans(source)[0]) == (
        "process", "process", None, "function", False, False, True,
        2, 6, 1, 1, 6,
    )

    body = (
        "def process():\n"
        "    value = (\n"
        "        1,\n"
        "        2,\n"
        "    )\n"
        "    return value\n"
    )
    process = ("function", "process", 1, 6)
    assert _atoms(body) == (
        StatementAtom(None, 1, 6),
        StatementAtom(process, 2, 5),
        StatementAtom(process, 6, 6),
    )


def test_statement_atoms_are_deterministic_and_frozen():
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner\n"
    )
    first = suite_statement_atoms(source)
    second = suite_statement_atoms(source)
    assert first == second
    assert type(first) is tuple
    with pytest.raises(AttributeError):
        first[0].start_line = 4


def test_empty_source_has_no_atoms_and_invalid_source_raises():
    assert suite_statement_atoms("") == ()
    assert suite_statement_atoms("\n") == ()
    assert suite_statement_atoms("   \n# comment\n") == ()
    with pytest.raises(TypeError):
        suite_statement_atoms(None)
    with pytest.raises(SyntaxError):
        suite_statement_atoms("def broken(\n")
    with pytest.raises(SyntaxError):
        definition_spans("def broken(\n")


def test_definition_spans_remain_unchanged_for_nested_and_elif_sources():
    elif_source = (
        "def outer(value):\n"
        "    if value == 1:\n"
        "        def a():\n"
        "            return 1\n"
        "    elif value == 2:\n"
        "        def b():\n"
        "            return 2\n"
        "    else:\n"
        "        def c():\n"
        "            return 3\n"
    )
    found = definition_spans(elif_source)
    assert [span.qualname for span in found] == [
        "outer",
        "outer.<locals>.a",
        "outer.<locals>.b",
        "outer.<locals>.c",
    ]
    assert [span.parent_qualname for span in found[1:]] == ["outer", "outer", "outer"]
    outer = ("function", "outer", 1, 10)
    assert [atom for atom in _atoms(elif_source) if atom.owner == outer] == [
        StatementAtom(outer, 2, 10),
    ]

    nested = (
        "class Outer:\n"
        "    class Inner:\n"
        "        def method(self):\n"
        "            def nested():\n"
        "                class Deep:\n"
        "                    pass\n"
        "\n"
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "    class Nested:\n"
        "        def m(self):\n"
        "            return 2\n"
        "\n"
        "class Box:\n"
        "    def method(self):\n"
        "        def inner():\n"
        "            return 3\n"
    )
    found = definition_spans(nested)
    assert [span.qualname for span in found] == [
        "Outer",
        "Outer.Inner",
        "Outer.Inner.method",
        "Outer.Inner.method.<locals>.nested",
        "Outer.Inner.method.<locals>.nested.<locals>.Deep",
        "outer",
        "outer.<locals>.inner",
        "outer.<locals>.Nested",
        "outer.<locals>.Nested.m",
        "Box",
        "Box.method",
        "Box.method.<locals>.inner",
    ]
    kinds = {span.qualname: span.symbol_kind for span in found}
    assert kinds["Outer.Inner"] == "class"
    assert kinds["outer.<locals>.Nested"] == "class"
    assert kinds["Box.method.<locals>.inner"] == "function"
    indexed = {span.qualname for span in found if span.indexed}
    assert indexed == {"Outer", "outer", "Box", "Box.method"}
    suite_statement_atoms(nested)
    assert definition_spans(nested) == found
