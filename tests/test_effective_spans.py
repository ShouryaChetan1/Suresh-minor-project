"""Effective spans for functions, classes, and methods."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import spans
from Codepilot import inspect_repository, parse_code
from spans import (
    comment_or_blank,
    definition_spans,
    definition_spans_from_report,
    normalized_source_lines,
    retained_source_pairs,
)


def _spans(source):
    """Parse first, then return spans and check ownership."""
    ast.parse(source)
    found = definition_spans(source)
    _assert_ownership(found)
    starts = [span.node_start_line for span in found]
    assert starts == sorted(starts)
    line_count = len(normalized_source_lines(source))
    for span in found:
        assert 1 <= span.effective_start_line <= span.effective_end_line <= line_count
        assert span.nested is (not span.indexed)
    return found


def _assert_ownership(found):
    for left in found:
        for right in found:
            if left is right:
                continue
            left_contains = (
                left.node_start_line <= right.node_start_line
                and right.node_end_line <= left.node_end_line
            )
            right_contains = (
                right.node_start_line <= left.node_start_line
                and left.node_end_line <= right.node_end_line
            )
            if left_contains:
                assert left.effective_start_line <= right.effective_start_line
                assert right.effective_end_line <= left.effective_end_line
            elif not right_contains:
                overlaps = (
                    left.effective_start_line <= right.effective_end_line
                    and right.effective_start_line <= left.effective_end_line
                )
                assert not overlaps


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


def test_normalized_source_lines_drop_one_trailing_newline():
    assert normalized_source_lines("") == ()
    assert normalized_source_lines("\n") == ("",)
    assert normalized_source_lines("a\n") == ("a",)
    assert normalized_source_lines("a\nb") == ("a", "b")
    assert normalized_source_lines("a\n\n") == ("a", "")


def test_comment_or_blank_ignores_code_with_a_trailing_comment():
    assert comment_or_blank("")
    assert comment_or_blank("   ")
    assert comment_or_blank("  # hi")
    assert comment_or_blank("#hi")
    assert not comment_or_blank("x = 1  # hi")
    assert not comment_or_blank("  x")


def test_empty_and_non_definition_sources_have_no_spans():
    assert _spans("") == ()
    assert _spans("\n") == ()
    assert _spans("VALUE = 1\n") == ()


def test_definition_spans_reject_non_strings():
    with pytest.raises(TypeError):
        definition_spans(None)
    with pytest.raises(TypeError):
        normalized_source_lines(b"def value():\n    return 1\n")
    with pytest.raises(TypeError):
        comment_or_blank(None)


def test_module_does_not_walk_entire_definition_trees():
    source = (ROOT / "spans.py").read_text(encoding="utf-8")
    assert "ast.walk(" not in source
    assert "RepositoryGraph" not in source
    assert "import Codepilot" not in source
    assert "build_repository_graph" not in source


def test_decorated_function_starts_at_the_decorator():
    source = "@decorator\ndef process():\n    return True\n"
    span = _spans(source)[0]
    assert _view(span) == (
        "process", "process", None, "function", False, False, True,
        2, 3, 1, 1, 3,
    )


def test_comment_between_decorators_stays_inside_the_effective_span():
    source = "@first\n# between\n@second\ndef process():\n    return True\n"
    span = _spans(source)[0]
    assert span.node_start_line == 4
    assert span.node_end_line == 5
    assert span.decorator_start_line == 1
    assert span.effective_start_line == 1
    assert span.effective_end_line == 5


def test_assignment_stops_the_prelude_before_a_decorator():
    source = "VALUE = 1\n\n# ready\n\n@decorator\ndef process():\n    return True\n"
    span = _spans(source)[0]
    assert _view(span) == (
        "process", "process", None, "function", False, False, True,
        6, 7, 5, 2, 7,
    )


def test_blank_line_between_functions_belongs_to_the_following_function():
    source = "def first():\n    return 1\n\ndef second():\n    return 2\n"
    first, second = _spans(source)
    assert (first.effective_start_line, first.effective_end_line) == (1, 2)
    assert (second.node_start_line, second.effective_start_line, second.effective_end_line) == (4, 3, 5)


def test_comment_after_a_definition_belongs_to_the_following_statement():
    source = "def process():\n    return True\n# note\nVALUE = 2\n"
    span = _spans(source)[0]
    assert (span.effective_start_line, span.effective_end_line) == (1, 2)
    assert (span.node_start_line, span.node_end_line) == (1, 2)


def test_trailing_comment_after_the_last_definition_is_a_suffix():
    source = "def process():\n    return True\n# done\n"
    span = _spans(source)[0]
    assert (span.node_start_line, span.node_end_line) == (1, 2)
    assert (span.effective_start_line, span.effective_end_line) == (1, 3)


def test_multiline_string_blocks_a_fake_comment():
    source = 'text = """\n# not a comment\n"""\n\ndef process():\n    return True\n'
    span = _spans(source)[0]
    assert (span.node_start_line, span.node_end_line) == (5, 6)
    assert (span.decorator_start_line, span.effective_start_line, span.effective_end_line) == (None, 4, 6)


def test_multiline_function_header_keeps_the_def_line_as_the_node_start():
    source = (
        "@decorator\n"
        "def process(\n"
        "    value,\n"
        "    other,\n"
        "):\n"
        "    return value\n"
    )
    span = _spans(source)[0]
    assert _view(span) == (
        "process", "process", None, "function", False, False, True,
        2, 6, 1, 1, 6,
    )


def test_multiline_class_header_includes_the_preceding_comment():
    source = (
        "# ready\n"
        "class Box(\n"
        "    object,\n"
        "):\n"
        '    """doc"""\n'
        "\n"
        "    value = 1\n"
    )
    span = _spans(source)[0]
    assert _view(span) == (
        "Box", "Box", None, "class", False, False, True,
        2, 7, None, 1, 7,
    )


def test_docstring_pass_and_same_line_statements_stay_one_span():
    docstring = _spans('def process():\n    """doc"""\n')[0]
    body = _spans("def process():\n    pass\n")[0]
    calls = _spans("def process():\n    a(); b()\n")[0]
    inline = _spans("def process(): return True\n")[0]
    assert (docstring.node_start_line, docstring.node_end_line) == (1, 2)
    assert (body.effective_start_line, body.effective_end_line) == (1, 2)
    assert (calls.node_start_line, calls.node_end_line, calls.effective_end_line) == (1, 2, 2)
    assert (inline.node_start_line, inline.node_end_line) == (1, 1)


def test_decorated_method_owns_the_comment_above_its_decorator():
    source = (
        "@wrap\n"
        "class Box:\n"
        "    # method note\n"
        "\n"
        "    @decorator\n"
        "    def process(self):\n"
        "        return True\n"
    )
    box, method = _spans(source)
    assert _view(box) == (
        "Box", "Box", None, "class", False, False, True,
        2, 7, 1, 1, 7,
    )
    assert _view(method) == (
        "process", "Box.process", "Box", "method", False, False, True,
        6, 7, 5, 3, 7,
    )
    parsed = parse_code(source)
    assert parsed["symbols"][0]["start_line"] == 2
    assert parsed["symbols"][1]["start_line"] == 6


def test_blank_between_methods_belongs_to_the_following_method():
    source = (
        "class Box:\n"
        "    def first(self):\n"
        "        return 1\n"
        "\n"
        "    def second(self):\n"
        "        return 2\n"
        "# done\n"
    )
    box, first, second = _spans(source)
    assert (first.node_start_line, first.effective_end_line) == (2, 3)
    assert (second.node_start_line, second.effective_start_line, second.effective_end_line) == (5, 4, 6)
    assert (box.node_end_line, box.effective_end_line) == (6, 7)
    assert second.effective_end_line == 6


def test_class_docstring_stops_a_following_method_prelude():
    source = (
        "class Box:\n"
        '    """doc"""\n'
        "\n"
        "    def method(self):\n"
        "        return 1\n"
    )
    box, method = _spans(source)
    assert (box.node_start_line, box.node_end_line) == (1, 5)
    assert method.effective_start_line == 3
    assert method.node_start_line == 4


def test_indexed_spans_match_parse_code_and_keep_node_coordinates():
    source = (
        "class Box:\n"
        "    def method(self):\n"
        "        def inner():\n"
        "            return 1\n"
        "        return inner\n"
        "\n"
        "async def top():\n"
        "    return 2\n"
    )
    found = _spans(source)
    assert [span.qualname for span in found] == [
        "Box", "Box.method", "Box.method.<locals>.inner", "top",
    ]
    inner = found[2]
    assert inner.indexed is False
    assert inner.symbol_kind == "function"
    assert inner.parent_qualname == "Box.method"
    indexed = [span for span in found if span.indexed]
    symbols = parse_code(source)["symbols"]
    assert [item["qualname"] for item in symbols] == [span.qualname for span in indexed]
    for symbol, span in zip(symbols, indexed):
        assert symbol["name"] == span.name
        assert symbol["kind"] == span.symbol_kind
        assert symbol["qualname"] == span.qualname
        assert symbol["start_line"] == span.node_start_line
        assert symbol["end_line"] == span.node_end_line
        assert symbol["is_async"] is span.is_async
    assert [span.qualname for span in indexed] == ["Box", "Box.method", "top"]
    assert found[3].is_async is True
    assert found[3].node_start_line == 7
    assert found[3].effective_start_line == 6
    assert "inner" not in [item["name"] for item in symbols]


def test_qualified_names_follow_class_and_function_scopes():
    source = (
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
    found = _spans(source)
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
    assert kinds["Outer.Inner.method"] == "method"
    assert kinds["outer.<locals>.Nested"] == "class"
    assert kinds["outer.<locals>.Nested.m"] == "method"
    assert kinds["Box.method.<locals>.inner"] == "function"
    indexed = {span.qualname for span in found if span.indexed}
    assert indexed == {"Outer", "outer", "Box", "Box.method"}


def test_class_body_conditional_definitions_are_discovered_and_not_indexed():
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
    found = _spans(source)
    by_name = {span.qualname: span for span in found}
    assert set(by_name) == {
        "Box",
        "Box.direct",
        "Box.method",
        "Box.method.<locals>.inner",
        "Box.Inner",
        "Box.Inner.deeper",
    }
    method = by_name["Box.method"]
    assert method.indexed is False
    assert method.nested is True
    assert method.symbol_kind == "method"
    assert method.parent_qualname == "Box"
    assert method.node_start_line == 7
    assert method.effective_start_line == 6
    assert by_name["Box.direct"].indexed is True
    assert by_name["Box.Inner"].indexed is False
    assert by_name["Box.Inner"].symbol_kind == "class"
    assert by_name["Box.Inner.deeper"].indexed is False
    assert by_name["Box.Inner.deeper"].symbol_kind == "method"
    assert by_name["Box.method.<locals>.inner"].parent_qualname == "Box.method"
    symbols = {item["qualname"] for item in parse_code(source)["symbols"]}
    assert symbols == {"Box", "Box.direct"}


def test_if_else_branches_keep_separate_clause_spans():
    source = (
        "def outer(value):\n"
        "    if value == 1:\n"
        "        def left():\n"
        "            return 1\n"
        "    else:\n"
        "        def right():\n"
        "            return 2\n"
    )
    outer, left, right = _spans(source)
    assert [span.qualname for span in (outer, left, right)] == [
        "outer", "outer.<locals>.left", "outer.<locals>.right",
    ]
    assert left.parent_qualname == "outer"
    assert right.parent_qualname == "outer"
    assert (left.node_start_line, left.node_end_line) == (3, 4)
    assert (right.node_start_line, right.node_end_line) == (6, 7)
    assert left.effective_end_line < 5
    assert right.effective_start_line > 5
    assert all(span.qualname != "if" for span in (outer, left, right))


def test_two_definitions_in_one_branch_share_that_clause():
    source = (
        "def outer():\n"
        "    if cond:\n"
        "        def a():\n"
        "            return 1\n"
        "\n"
        "        def b():\n"
        "            return 2\n"
    )
    found = _spans(source)
    assert [span.qualname for span in found] == [
        "outer", "outer.<locals>.a", "outer.<locals>.b",
    ]
    assert (found[1].effective_start_line, found[1].effective_end_line) == (3, 4)
    assert (found[2].node_start_line, found[2].effective_start_line, found[2].effective_end_line) == (6, 5, 7)


def test_elif_chain_does_not_nest_later_branches_under_the_first_function():
    source = (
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
    found = _spans(source)
    assert [span.qualname for span in found] == [
        "outer",
        "outer.<locals>.a",
        "outer.<locals>.b",
        "outer.<locals>.c",
    ]
    assert [span.parent_qualname for span in found[1:]] == ["outer", "outer", "outer"]


def test_else_containing_if_is_not_an_elif_chain():
    source = (
        "def outer(value):\n"
        "    if value == 1:\n"
        "        def left():\n"
        "            return 1\n"
        "    else:\n"
        "        if value == 2:\n"
        "            def right():\n"
        "                return 2\n"
    )
    found = _spans(source)
    assert [span.qualname for span in found] == [
        "outer", "outer.<locals>.left", "outer.<locals>.right",
    ]
    assert found[2].parent_qualname == "outer"
    assert found[1].effective_end_line < 5
    assert found[2].effective_start_line > 6


def test_comment_shaped_like_else_is_not_a_clause_header():
    source = (
        "def outer(value):\n"
        "    if value:\n"
        "        def left():\n"
        "            return 1\n"
        "        # else: not a header\n"
        "    else:\n"
        "        def right():\n"
        "            return 2\n"
    )
    outer, left, right = _spans(source)
    assert left.qualname == "outer.<locals>.left"
    assert right.qualname == "outer.<locals>.right"
    assert left.effective_end_line == 5
    assert right.effective_start_line == 7


def test_comment_before_if_does_not_belong_to_the_inner_definition():
    source = (
        "def outer():\n"
        "    # before if\n"
        "    if cond:\n"
        "        # before def\n"
        "        def inner():\n"
        "            return 1\n"
    )
    outer, inner = _spans(source)
    assert (outer.node_start_line, outer.node_end_line) == (1, 6)
    assert (inner.node_start_line, inner.node_end_line) == (5, 6)
    assert inner.effective_start_line == 4
    assert inner.qualname == "outer.<locals>.inner"


def test_for_while_try_with_and_match_clauses_discover_nested_definitions():
    source = (
        "def outer(items):\n"
        "    for item in items:\n"
        "        def each(item=item):\n"
        "            return item\n"
        "    else:\n"
        "        def done():\n"
        "            return 0\n"
        "    while items:\n"
        "        def step():\n"
        "            return 1\n"
        "    else:\n"
        "        def stopped():\n"
        "            return 2\n"
        "    try:\n"
        "        def tried():\n"
        "            return 3\n"
        "    except Error:\n"
        "        def handler():\n"
        "            return 4\n"
        "    else:\n"
        "        def no_error():\n"
        "            return 5\n"
        "    finally:\n"
        "        def cleanup():\n"
        "            return 6\n"
        "    with context():\n"
        "        def inside():\n"
        "            return 7\n"
        "    match items:\n"
        "        case 1:\n"
        "            def one():\n"
        "                return 8\n"
        "        case _:\n"
        "            def other():\n"
        "                return 9\n"
    )
    found = _spans(source)
    assert [span.qualname for span in found] == [
        "outer",
        "outer.<locals>.each",
        "outer.<locals>.done",
        "outer.<locals>.step",
        "outer.<locals>.stopped",
        "outer.<locals>.tried",
        "outer.<locals>.handler",
        "outer.<locals>.no_error",
        "outer.<locals>.cleanup",
        "outer.<locals>.inside",
        "outer.<locals>.one",
        "outer.<locals>.other",
    ]
    assert [span.parent_qualname for span in found[1:]] == ["outer"] * 11
    by_name = {span.name: span for span in found}
    assert (by_name["each"].node_start_line, by_name["each"].node_end_line) == (3, 4)
    assert by_name["each"].effective_end_line < 5
    assert by_name["done"].effective_start_line > 5
    assert by_name["step"].effective_end_line < 11
    assert by_name["stopped"].effective_start_line > 11
    assert (by_name["tried"].node_start_line, by_name["handler"].node_start_line) == (15, 18)
    assert by_name["no_error"].effective_start_line > 20
    assert by_name["cleanup"].effective_start_line > 23
    assert (by_name["inside"].node_start_line, by_name["inside"].node_end_line) == (27, 28)
    assert (by_name["one"].node_start_line, by_name["one"].effective_end_line) == (31, 32)
    assert by_name["other"].effective_start_line > 33


def test_comment_before_the_next_case_stays_with_the_previous_case():
    source = (
        "def outer(value):\n"
        "    match value:\n"
        "        case 1:\n"
        "            def one():\n"
        "                return 1\n"
        "        # next\n"
        "        case _:\n"
        "            def other():\n"
        "                return 0\n"
    )
    outer, one, other = _spans(source)
    assert one.effective_end_line == 6
    assert other.effective_start_line == 8
    assert one.qualname == "outer.<locals>.one"
    assert other.parent_qualname == "outer"


def test_async_compound_statements_and_except_star_are_searched():
    source = (
        "async def outer(items):\n"
        "    async for item in items:\n"
        "        def each():\n"
        "            return item\n"
        "    else:\n"
        "        def done():\n"
        "            return 0\n"
        "    async with context():\n"
        "        def inside():\n"
        "            return 1\n"
        "    try:\n"
        "        def tried():\n"
        "            return 2\n"
        "    except* Error:\n"
        "        def handler():\n"
        "            return 3\n"
    )
    found = _spans(source)
    assert [span.qualname for span in found] == [
        "outer",
        "outer.<locals>.each",
        "outer.<locals>.done",
        "outer.<locals>.inside",
        "outer.<locals>.tried",
        "outer.<locals>.handler",
    ]
    assert found[0].is_async is True
    assert found[0].indexed is True
    assert all(span.indexed is False for span in found[1:])


def test_decorated_nested_function_uses_the_decorator_as_its_effective_start():
    source = (
        "def outer():\n"
        "    @decorator\n"
        "    def inner():\n"
        "        return True\n"
        "    return inner\n"
    )
    outer, inner = _spans(source)
    assert (outer.node_start_line, outer.node_end_line, outer.effective_start_line, outer.effective_end_line) == (1, 5, 1, 5)
    assert (inner.node_start_line, inner.node_end_line) == (3, 4)
    assert (inner.decorator_start_line, inner.effective_start_line, inner.effective_end_line) == (2, 2, 4)
    assert inner.qualname == "outer.<locals>.inner"
    assert inner.indexed is False
    assert parse_code(source)["symbols"][0]["qualname"] == "outer"
    assert len(parse_code(source)["symbols"]) == 1


def test_trailing_suffix_after_a_nested_function_belongs_to_the_outer_function():
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "\n"
        "    # tail\n"
    )
    outer, inner = _spans(source)
    assert (inner.node_start_line, inner.node_end_line, inner.effective_end_line) == (2, 3, 3)
    assert (outer.node_start_line, outer.node_end_line) == (1, 3)
    assert (outer.effective_start_line, outer.effective_end_line) == (1, 5)


def test_comment_between_a_nested_function_and_a_later_statement_is_not_a_suffix():
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "    # tail\n"
        "    value = 1\n"
    )
    outer, inner = _spans(source)
    assert (outer.node_start_line, outer.node_end_line) == (1, 5)
    assert (inner.effective_start_line, inner.effective_end_line) == (2, 3)


def test_same_line_compound_statement_has_no_nested_definition():
    source = "def outer():\n    if True: pass\n"
    found = _spans(source)
    assert [span.qualname for span in found] == ["outer"]
    assert (found[0].node_start_line, found[0].node_end_line) == (1, 2)


def test_lambda_and_decorator_calls_are_not_definitions():
    source = (
        "def identity(fn):\n"
        "    return fn\n"
        "\n"
        "@identity\n"
        "def outer(value=(lambda: 1)):\n"
        "    return value\n"
    )
    found = _spans(source)
    assert [span.qualname for span in found] == ["identity", "outer"]
    assert found[1].decorator_start_line == 4
    assert found[1].node_start_line == 5


def test_definition_inside_a_decorator_function_is_not_part_of_the_decorated_function():
    source = (
        "def make():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner\n"
        "\n"
        "@make()\n"
        "def outer():\n"
        "    return 1\n"
    )
    found = _spans(source)
    assert [span.qualname for span in found] == [
        "make", "make.<locals>.inner", "outer",
    ]
    assert found[2].node_start_line == 7
    assert found[1].effective_end_line < found[2].effective_start_line


def test_module_level_definition_inside_if_is_discovered_without_a_local_component():
    source = "if True:\n    def helper():\n        return 1\n    class Box:\n        pass\n"
    found = _spans(source)
    assert [span.qualname for span in found] == ["helper", "Box"]
    assert [span.parent_qualname for span in found] == [None, None]
    assert all(span.indexed is False and span.nested is True for span in found)
    assert parse_code(source)["symbols"] == []


def test_deeply_nested_functions_terminate_in_source_order():
    lines = [("    " * depth) + f"def f{depth}():" for depth in range(12)]
    lines.append(("    " * 12) + "return 1")
    source = "\n".join(lines) + "\n"
    found = _spans(source)
    assert len(found) == 12
    assert found[0].qualname == "f0"
    assert found[1].qualname == "f0.<locals>.f1"
    expected = "f0"
    for depth in range(1, 12):
        expected += f".<locals>.f{depth}"
        assert found[depth].qualname == expected
        assert found[depth].parent_qualname == found[depth - 1].qualname


@pytest.mark.parametrize("source", [
    "def outer():\n    if True: def inner(): return 1\n",
    "def outer(value=def inner():\n    return 1):\n    return value\n",
    "@(def inner():\n    return 1)\ndef outer():\n    return 1\n",
])
def test_invalid_python_fails_before_span_assertions(source):
    with pytest.raises(SyntaxError):
        ast.parse(source)
    with pytest.raises(SyntaxError):
        definition_spans(source)


def test_retained_pairs_match_the_normalized_source(tmp_path):
    text = "def value():\n    return 1\n"
    (tmp_path / "value.py").write_text(text, encoding="utf-8")
    report = inspect_repository(str(tmp_path), retain_source=True)

    pairs = retained_source_pairs(report)
    assert pairs == ((report.results[0], text),)
    calculated = definition_spans_from_report(report)
    assert calculated == ((report.results[0], definition_spans(text)),)


def test_crlf_bytes_are_spanned_from_the_retained_normalized_text(tmp_path):
    (tmp_path / "value.py").write_bytes(b"def value():\r\n    return 1\r\n")
    report = inspect_repository(str(tmp_path), retain_source=True)
    pairs = retained_source_pairs(report)
    found = definition_spans(pairs[0][1])
    assert pairs[0][1] == "def value():\n    return 1\n"
    assert (found[0].node_start_line, found[0].node_end_line) == (1, 2)
    assert (found[0].effective_start_line, found[0].effective_end_line) == (1, 2)


def test_source_mismatch_fails_before_spans_are_returned(tmp_path, monkeypatch):
    first = "def alpha():\n    return 1\n"
    second = "def beta():\n    return 2\n"
    (tmp_path / "a.py").write_text(first, encoding="utf-8")
    (tmp_path / "b.py").write_text(second, encoding="utf-8")
    report = inspect_repository(str(tmp_path), retain_source=True)
    calls = []

    def _forbidden(source):
        calls.append(source)
        return ()

    monkeypatch.setattr(spans, "definition_spans", _forbidden)
    swapped = SimpleNamespace(results=report.results, sources=(second, first))
    with pytest.raises(ValueError, match="source_sha256"):
        definition_spans_from_report(swapped)

    corrupted = dict(report.results[0])
    corrupted["source_sha256"] = "0" * 64
    bad_hash = SimpleNamespace(results=(corrupted,), sources=(report.sources[0],))
    with pytest.raises(ValueError, match="source_sha256"):
        definition_spans_from_report(bad_hash)

    missing = dict(report.results[0])
    del missing["source_sha256"]
    bad_missing = SimpleNamespace(results=(missing,), sources=(report.sources[0],))
    with pytest.raises(ValueError, match="source_sha256"):
        definition_spans_from_report(bad_missing)

    bad_length = SimpleNamespace(results=report.results, sources=())
    with pytest.raises(ValueError, match="differ in length"):
        definition_spans_from_report(bad_length)
    assert calls == []


def test_retained_pairs_reject_malformed_reports():
    with pytest.raises(TypeError):
        retained_source_pairs(object())
    with pytest.raises(TypeError):
        retained_source_pairs(SimpleNamespace(results=({"source_sha256": "abc"},), sources=(None,)))
    with pytest.raises(TypeError):
        retained_source_pairs(SimpleNamespace(results=("not-a-mapping",), sources=("x",)))
