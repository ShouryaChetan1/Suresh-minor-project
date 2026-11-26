"""Effective source spans for Python definitions.

Spans are calculated from one normalized source string. Node coordinates
remain the AST ``lineno`` and ``end_lineno``. The effective span also owns
preceding decorator lines and the blank or comment lines assigned to that
definition.

``suite_statement_atoms`` uses that same walk. It reports each direct
statement of the module and of each function or class body. A compound
clause is searched for nested definitions, and its statements stay inside
the compound statement.

Compound statements are searched through their clause suites. The compound
statement itself is one ownership atom, not a definition span, so a nested
definition does not become a second peer owner of the same statement.
Decorator lists, defaults, bases, and match patterns are not traversed.
"""
import ast
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class DefinitionSpan:
    """One function, class, or method and the lines it owns.

    ``node_start_line`` and ``node_end_line`` are the AST span. Graph
    identities keep those coordinates. ``effective_start_line`` and
    ``effective_end_line`` include decorators, assigned comments and blank
    lines, and a trailing suffix when this definition is the last atom that
    can own it. All four numbers are 1-based and inclusive.

    ``indexed`` is true when ``parse_code`` would emit this definition.
    Discovered definitions inside another body or a clause have ``indexed``
    false and ``nested`` true.
    """

    name: str
    qualname: str
    parent_qualname: str | None
    symbol_kind: str
    is_async: bool
    nested: bool
    indexed: bool
    node_start_line: int
    node_end_line: int
    decorator_start_line: int | None
    effective_start_line: int
    effective_end_line: int


@dataclass(frozen=True)
class StatementAtom:
    """One direct statement of a module, function, or class suite.

    ``owner`` is None for a module statement. For a statement in a
    definition body it is ``(symbol_kind, qualname, node_start_line,
    node_end_line)``. ``start_line`` and ``end_line`` are 1-based and
    inclusive. They include the prelude and trailing suffix assigned to
    that statement.
    """

    owner: tuple | None
    start_line: int
    end_line: int


@dataclass(frozen=True)
class _Scope:
    """Qualname scope for the suite currently being visited.

    ``indexed_direct`` is true only for the module body and the body of a
    module-level class. Clause suites clear it, so a definition inside a
    branch is not treated as a ``parse_code`` symbol.
    """

    kind: str
    qualname: str | None
    indexed_direct: bool

    def in_clause(self):
        return _Scope(self.kind, self.qualname, False)


class _Block:
    """Line range occupied by one direct statement of a suite."""

    def __init__(self, start, end, span_index):
        self.start = start
        self.end = end
        self.span_index = span_index


def normalized_source_lines(source):
    """Return 1-based logical lines of a normalized source string.

    The string is the text ``read_file`` retained: newlines are already
    ``\\n``. A final ``\\n`` does not create an extra line. An empty string
    has no lines.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if source == "":
        return ()
    parts = source.split("\n")
    if source.endswith("\n"):
        parts = parts[:-1]
    return tuple(parts)


def comment_or_blank(line):
    """True when ``line`` has no code.

    A comment after code on the same line is not comment-only. The code
    statement keeps that line.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a string")
    stripped = line.strip()
    return stripped == "" or stripped.startswith("#")


def _source_sha256(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def retained_source_pairs(report):
    """Return ``(result, source)`` pairs after checking the retained digest.

    ``sources[i]`` must be the normalized text whose SHA-256 is
    ``results[i]["source_sha256"]``. A length mismatch or a different
    digest raises ``ValueError`` before any span is calculated.
    """
    try:
        results = tuple(report.results)
        sources = tuple(report.sources)
    except AttributeError as exc:
        raise TypeError("report must provide results and sources") from exc
    if len(results) != len(sources):
        raise ValueError("retained sources and results differ in length")
    pairs = []
    for result, source in zip(results, sources):
        if not isinstance(result, Mapping):
            raise TypeError("analysis result must be a mapping")
        if not isinstance(source, str):
            raise TypeError("retained source must be a string")
        expected = result.get("source_sha256")
        if not isinstance(expected, str) or expected != _source_sha256(source):
            raise ValueError("retained source does not match source_sha256")
        pairs.append((result, source))
    return tuple(pairs)


def definition_spans_from_report(report):
    """Calculate spans for each retained source after the digest check.

    ``retained_source_pairs`` runs first. A mismatch raises before
    ``definition_spans`` is called.
    """
    return tuple(
        (result, definition_spans(source))
        for result, source in retained_source_pairs(report)
    )


def definition_spans(source):
    """Return definition spans for one normalized source string.

    The result is in source order. A parent is emitted before the
    definitions discovered in its body. Invalid Python raises
    ``SyntaxError`` from ``ast.parse`` and returns no spans.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    lines = normalized_source_lines(source)
    tree = ast.parse(source)
    found = []
    _visit_suite(
        list(tree.body),
        lines,
        1,
        len(lines),
        _Scope("module", None, True),
        found,
    )
    for span in found:
        if not (
            span.effective_start_line
            <= span.node_start_line
            <= span.node_end_line
            <= span.effective_end_line
        ):
            raise RuntimeError(f"span coordinates are inconsistent for {span.qualname}")
        if span.decorator_start_line is not None and not (
            span.effective_start_line
            <= span.decorator_start_line
            < span.node_start_line
        ):
            raise RuntimeError(f"decorator coordinate is inconsistent for {span.qualname}")
    return tuple(found)


def suite_statement_atoms(source):
    """Return direct-statement atoms for one normalized source string.

    The source is parsed as a complete module. Each atom is a direct
    statement of the module or of a function or class body. Line ranges
    follow the prelude and suffix rules used for definition spans.
    Compound clauses are searched for nested definitions, and those
    clause statements are not emitted. Statements that share a line are
    one atom. Results are ordered by start line, end line, and owner.
    Invalid Python raises ``SyntaxError`` from ``ast.parse``.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    lines = normalized_source_lines(source)
    tree = ast.parse(source)
    found = []
    atoms = []
    _visit_suite(
        list(tree.body),
        lines,
        1,
        len(lines),
        _Scope("module", None, True),
        found,
        atoms,
        None,
        True,
    )
    for span in found:
        if not (
            span.effective_start_line
            <= span.node_start_line
            <= span.node_end_line
            <= span.effective_end_line
        ):
            raise RuntimeError(f"span coordinates are inconsistent for {span.qualname}")
        if span.decorator_start_line is not None and not (
            span.effective_start_line
            <= span.decorator_start_line
            < span.node_start_line
        ):
            raise RuntimeError(f"decorator coordinate is inconsistent for {span.qualname}")
    atoms.sort(key=_statement_atom_key)
    return tuple(atoms)


def _statement_atom_key(atom):
    owner = atom.owner
    return (
        atom.start_line,
        atom.end_line,
        owner is not None,
        owner if owner is not None else (),
    )


def _visit_suite(
    statements,
    lines,
    floor,
    ceiling,
    scope,
    found,
    atoms=None,
    owner=None,
    emit=False,
):
    blocked = []
    for stmt in statements:
        _visit_statement(stmt, lines, floor, ceiling, scope, found, blocked, atoms)
    if not blocked:
        return
    _extend_suffix(blocked[-1], ceiling, lines)
    index = blocked[-1].span_index
    if index is not None:
        found[index] = replace(
            found[index],
            effective_end_line=blocked[-1].end,
        )
    if emit and atoms is not None:
        _append_suite_atoms(atoms, blocked, owner)


def _append_suite_atoms(atoms, blocked, owner):
    """Emit one atom per direct statement, merging statements on one line."""
    ranges = []
    for block in blocked:
        if ranges and block.start <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], block.end))
        else:
            ranges.append((block.start, block.end))
    for start, end in ranges:
        atoms.append(StatementAtom(owner, start, end))


def _visit_statement(stmt, lines, floor, ceiling, scope, found, blocked, atoms=None):
    node_start = stmt.lineno
    node_end = stmt.end_lineno or stmt.lineno
    if _is_definition(stmt):
        anchor, decorator_start = _decorator_anchor(stmt)
        start = _prelude_start(anchor, floor, blocked, lines)
        qualname, parent, symbol_kind, indexed, is_async = _describe(stmt, scope)
        found.append(DefinitionSpan(
            name=stmt.name,
            qualname=qualname,
            parent_qualname=parent,
            symbol_kind=symbol_kind,
            is_async=is_async,
            nested=not indexed,
            indexed=indexed,
            node_start_line=node_start,
            node_end_line=node_end,
            decorator_start_line=decorator_start,
            effective_start_line=start,
            effective_end_line=node_end,
        ))
        index = len(found) - 1
        if isinstance(stmt, ast.ClassDef):
            child = _Scope("class", qualname, indexed and scope.kind == "module")
        else:
            child = _Scope("function", qualname, False)
        body_owner = None
        if atoms is not None:
            body_owner = (symbol_kind, qualname, node_start, node_end)
        _visit_suite(
            list(stmt.body),
            lines,
            node_start + 1,
            node_end,
            child,
            found,
            atoms,
            body_owner,
            atoms is not None,
        )
        blocked.append(_Block(start, node_end, index))
        return

    start = _prelude_start(node_start, floor, blocked, lines)
    if _is_compound(stmt):
        for suite, header, clause_ceiling in _clauses(stmt, lines):
            _visit_suite(
                suite,
                lines,
                max(header + 1, floor),
                min(clause_ceiling, ceiling),
                scope.in_clause(),
                found,
                atoms,
                None,
                False,
            )
    blocked.append(_Block(start, node_end, None))


def _is_definition(stmt):
    return isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))


_TRY_TYPES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _is_compound(stmt):
    return isinstance(stmt, (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        *_TRY_TYPES,
        ast.With,
        ast.AsyncWith,
        ast.Match,
    ))


def _describe(stmt, scope):
    is_async = isinstance(stmt, ast.AsyncFunctionDef)
    is_class = isinstance(stmt, ast.ClassDef)
    if scope.kind == "module":
        qualname = stmt.name
        parent = None
    elif scope.kind == "class":
        qualname = f"{scope.qualname}.{stmt.name}"
        parent = scope.qualname
    else:
        qualname = f"{scope.qualname}.<locals>.{stmt.name}"
        parent = scope.qualname
    if is_class:
        symbol_kind = "class"
    elif scope.kind == "class":
        symbol_kind = "method"
    else:
        symbol_kind = "function"
    indexed = False
    if scope.indexed_direct:
        if scope.kind == "module":
            indexed = True
        elif scope.kind == "class" and not is_class:
            indexed = True
    return qualname, parent, symbol_kind, indexed, is_async


def _decorator_anchor(stmt):
    preceding = [
        deco.lineno
        for deco in stmt.decorator_list
        if deco.lineno < stmt.lineno
    ]
    if not preceding:
        return stmt.lineno, None
    earliest = min(preceding)
    return earliest, earliest


def _prelude_start(anchor, floor, blocked, lines):
    start = anchor
    line = anchor - 1
    while (
        line >= floor
        and line >= 1
        and line <= len(lines)
        and comment_or_blank(lines[line - 1])
        and not _occupied(line, blocked)
    ):
        start = line
        line -= 1
    return start


def _occupied(line, blocked):
    return any(block.start <= line <= block.end for block in blocked)


def _extend_suffix(block, ceiling, lines):
    line = block.end + 1
    limit = min(ceiling, len(lines))
    while line <= limit and comment_or_blank(lines[line - 1]):
        block.end = line
        line += 1


def _clauses(stmt, lines):
    if isinstance(stmt, ast.If):
        yield from _if_clauses(stmt, lines)
    elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
        yield from _body_else_clauses(stmt, lines)
    elif isinstance(stmt, _TRY_TYPES):
        yield from _try_clauses(stmt, lines)
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        end = stmt.end_lineno or stmt.lineno
        yield list(stmt.body), stmt.lineno, end
    elif isinstance(stmt, ast.Match):
        yield from _match_clauses(stmt, lines)


def _if_clauses(node, lines):
    chain_end = node.end_lineno or node.lineno
    current = node
    while True:
        body = list(current.body)
        orelse = list(current.orelse)
        if not orelse:
            yield body, current.lineno, chain_end
            return
        if (
            len(orelse) == 1
            and isinstance(orelse[0], ast.If)
            and _header_kind(lines[orelse[0].lineno - 1]) == "elif"
        ):
            nxt = orelse[0]
            yield body, current.lineno, nxt.lineno - 1
            current = nxt
            continue
        else_line = _find_header(
            lines,
            _last_lineno(body, current.lineno),
            orelse[0].lineno,
            frozenset({"else"}),
        )
        yield body, current.lineno, else_line - 1
        yield orelse, else_line, chain_end
        return


def _body_else_clauses(node, lines):
    body = list(node.body)
    end = node.end_lineno or node.lineno
    if not node.orelse:
        yield body, node.lineno, end
        return
    else_line = _find_header(
        lines,
        _last_lineno(body, node.lineno),
        node.orelse[0].lineno,
        frozenset({"else"}),
    )
    yield body, node.lineno, else_line - 1
    yield list(node.orelse), else_line, end


def _try_clauses(node, lines):
    clauses = []
    cursor = _last_lineno(node.body, node.lineno)
    for handler in node.handlers:
        clauses.append((handler.lineno, list(handler.body)))
        cursor = max(cursor, _last_lineno(handler.body, handler.lineno))
    if node.orelse:
        else_line = _find_header(
            lines,
            cursor,
            node.orelse[0].lineno,
            frozenset({"else"}),
        )
        clauses.append((else_line, list(node.orelse)))
        cursor = max(cursor, _last_lineno(node.orelse, else_line))
    if node.finalbody:
        finally_line = _find_header(
            lines,
            cursor,
            node.finalbody[0].lineno,
            frozenset({"finally"}),
        )
        clauses.append((finally_line, list(node.finalbody)))
    points = [(node.lineno, list(node.body)), *clauses]
    end = node.end_lineno or node.lineno
    for index, (header, suite) in enumerate(points):
        if index + 1 < len(points):
            ceiling = points[index + 1][0] - 1
        else:
            ceiling = end
        yield suite, header, ceiling


def _match_clauses(node, lines):
    cases = list(node.cases)
    end = node.end_lineno or node.lineno
    for index, case in enumerate(cases):
        header = case.pattern.lineno
        if index + 1 < len(cases):
            ceiling = cases[index + 1].pattern.lineno - 1
        else:
            ceiling = end
        yield list(case.body), header, ceiling


def _last_lineno(statements, fallback):
    end = fallback
    for stmt in statements:
        end = max(end, stmt.end_lineno or stmt.lineno)
    return end


def _find_header(lines, start_after, stop_at, kinds):
    for lineno in range(start_after + 1, stop_at + 1):
        if _header_kind(lines[lineno - 1]) in kinds:
            return lineno
    raise ValueError(
        f"could not find {sorted(kinds)} between lines {start_after} and {stop_at}"
    )


def _header_kind(text):
    stripped = text.lstrip()
    for kind in ("elif", "except", "finally", "else"):
        if not stripped.startswith(kind):
            continue
        if len(stripped) == len(kind):
            return kind
        nxt = stripped[len(kind)]
        if not (nxt.isalnum() or nxt == "_"):
            return kind
    return None
