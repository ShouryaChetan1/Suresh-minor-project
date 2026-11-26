"""Exact source coverage for retained Python files.

Each validated file is partitioned into contiguous regions. A chunk is the
exclusive lines of one definition after nested definitions are removed. A
gap is a contiguous run of lines that no definition span owns, such as an
import or a module assignment. Gap text and coordinates stay exact so a
later milestone can reclassify a gap as a statement or file region without
reading the file again.

A failed file contributes no regions. Digest and pairing errors raised by
``definition_spans_from_report`` propagate before any region is built.
"""
import os
from dataclasses import dataclass

from Codepilot import _graph_relative_path
from spans import definition_spans_from_report, normalized_source_lines, retained_source_pairs


_SYMBOL_NODE_TYPES = frozenset({"function", "class", "method"})


class _Rejection(Exception):
    """One file cannot be partitioned. No regions are emitted for it."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class SourceRegion:
    """One contiguous, non-overlapping piece of a normalized file.

    ``definition_key`` identifies the definition that owns a chunk. Several
    regions can share it when nested definitions split the parent into
    exclusive pieces. Gaps keep the key null and use ``gap_reason``.
    ``symbol_node_id`` is a graph node id copied from a supplied graph. It
    is null when no graph was supplied, when the definition is not indexed,
    or when the region is a gap.
    """

    region_id: str
    file_path: str
    kind: str
    start_line: int
    end_line: int
    text: str
    line_count: int
    definition_key: tuple | None
    part_index: int
    part_count: int
    contains_header: bool
    name: str | None
    qualname: str | None
    parent_qualname: str | None
    symbol_kind: str | None
    is_async: bool | None
    nested: bool | None
    indexed: bool | None
    node_start_line: int | None
    node_end_line: int | None
    symbol_node_id: str | None
    gap_reason: str | None


@dataclass(frozen=True)
class FileCoverage:
    """Validated regions for one retained Python file."""

    file_path: str
    source_sha256: str
    line_count: int
    regions: tuple
    file_node_id: str | None
    covered: bool


@dataclass(frozen=True)
class UncoveredFile:
    """A path that has no coverage regions.

    Skipped files keep the ingestion reason. A file that fails partitioning
    uses a coverage reason. Neither record has a line count or text, so a
    skip is not presented as an empty file.
    """

    file_path: str
    reason: str


@dataclass(frozen=True)
class CoverageIndex:
    """Coverage of one repository inspection.

    ``files`` contains only files whose regions passed validation.
    ``complete`` is false when the inspection was incomplete or any retained
    file failed validation. ``graph_linked`` is true when a graph was
    supplied for symbol-id lookup.
    """

    files: tuple
    uncovered: tuple
    complete: bool
    graph_linked: bool


def build_coverage(report, graph=None):
    """Partition retained sources into exact chunks and gaps.

    ``definition_spans_from_report`` validates source length and SHA-256
    before spans or regions are produced. When ``graph`` is supplied, every
    indexed span must match one unused symbol node. Non-indexed spans do
    not receive graph ids.
    """
    if graph is not None and not hasattr(graph, "nodes"):
        raise TypeError("graph must provide nodes")
    root = getattr(report, "root", None)
    if not isinstance(root, str):
        raise TypeError("report must provide a repository root")
    spanned = definition_spans_from_report(report)
    paired = retained_source_pairs(report)
    if len(spanned) != len(paired):
        raise ValueError("retained sources and results differ in length")
    covered = []
    failures = []
    for (result, spans), (same_result, source) in zip(spanned, paired):
        if result is not same_result:
            raise ValueError("retained sources and results differ in length")
        try:
            covered.append(_cover_file(root, result, source, spans, graph))
        except _Rejection as exc:
            failures.append(UncoveredFile(
                _display_path(root, result.get("file_path")),
                exc.reason,
            ))
    uncovered = _uncovered_files(report, paired) + tuple(failures)
    complete = bool(getattr(report, "complete", False)) and not failures
    return CoverageIndex(
        files=tuple(covered),
        uncovered=uncovered,
        complete=complete,
        graph_linked=graph is not None,
    )


def _cover_file(root, result, source, found, graph):
    relative = _graph_relative_path(root, result.get("file_path"))
    if relative is None:
        raise _Rejection("path_outside_root")
    lines = normalized_source_lines(source)
    _validate_ranges(found, len(lines))
    parents = _containment_parents(found)
    parts = {
        id(span): _exclusive_parts(span, _direct_children(span, found, parents))
        for span in found
    }
    _validate_parts(found, parts)
    symbol_ids = _assign_symbol_ids(found, graph, relative)
    file_node_id = _file_node_id(graph, relative)
    regions = _regions(relative, lines, found, parts, symbol_ids)
    _validate_coverage(source, lines, regions, found, parts)
    digest = result.get("source_sha256")
    if not isinstance(digest, str):
        raise _Rejection("missing_source_sha256")
    return FileCoverage(
        file_path=relative,
        source_sha256=digest,
        line_count=len(lines),
        regions=tuple(regions),
        file_node_id=file_node_id,
        covered=True,
    )


def _validate_ranges(spans, line_count):
    for span in spans:
        if (
            span.effective_start_line < 1
            or span.effective_end_line > line_count
            or span.effective_start_line > span.effective_end_line
            or span.node_start_line < span.effective_start_line
            or span.node_end_line > span.effective_end_line
            or span.node_start_line > span.node_end_line
        ):
            raise _Rejection("invalid_containment")


def _containment_parents(spans):
    """Return the unique smallest container for each span.

    Equal ranges and partial overlaps are rejected before a parent is
    chosen. Two incomparable containers are a rejection. List order is not
    used to pick between them.
    """
    parents = {}
    for span in spans:
        containers = []
        current = _bounds(span)
        for other in spans:
            if other is span:
                continue
            relation = _relation(current, _bounds(other))
            if relation == "equal":
                raise _Rejection("equal_effective_boundaries")
            if relation == "overlap":
                raise _Rejection("partial_overlap")
            if relation == "inside":
                containers.append(other)
        minimal = _minimal_containers(containers)
        if len(minimal) > 1:
            raise _Rejection("ambiguous_container")
        parent = minimal[0] if minimal else None
        if parent is None:
            if span.parent_qualname is not None:
                raise _Rejection("invalid_containment")
        elif span.parent_qualname != parent.qualname:
            raise _Rejection("invalid_containment")
        elif _relation(_bounds(span), _bounds(parent)) != "inside":
            raise _Rejection("invalid_containment")
        parents[id(span)] = parent
    _reject_sibling_overlaps(spans, parents)
    return parents


def _minimal_containers(containers):
    minimal = []
    for candidate in containers:
        larger_than_another = False
        for other in containers:
            if other is candidate:
                continue
            if _relation(_bounds(candidate), _bounds(other)) == "contains":
                larger_than_another = True
                break
        if not larger_than_another:
            minimal.append(candidate)
    return minimal


def _reject_sibling_overlaps(spans, parents):
    groups = {}
    for span in spans:
        groups.setdefault(id(parents[id(span)]), []).append(span)
    for group in groups.values():
        ordered = sorted(group, key=lambda item: (
            item.effective_start_line,
            item.effective_end_line,
            item.qualname,
        ))
        for earlier, later in zip(ordered, ordered[1:]):
            if earlier.effective_end_line >= later.effective_start_line:
                raise _Rejection("sibling_overlap")


def _direct_children(span, spans, parents):
    return [other for other in spans if parents[id(other)] is span]


def _exclusive_parts(span, children):
    pieces = []
    cursor = span.effective_start_line
    ordered = sorted(children, key=lambda item: (
        item.effective_start_line,
        item.effective_end_line,
    ))
    for child in ordered:
        if child.effective_start_line > cursor:
            pieces.append((cursor, child.effective_start_line - 1))
        next_line = child.effective_end_line + 1
        if next_line > cursor:
            cursor = next_line
    if cursor <= span.effective_end_line:
        pieces.append((cursor, span.effective_end_line))
    return tuple(pieces)


def _validate_parts(spans, parts):
    for span in spans:
        pieces = parts[id(span)]
        if not pieces:
            raise _Rejection("invalid_containment")
        header_hits = [
            piece for piece in pieces
            if piece[0] <= span.node_start_line <= piece[1]
        ]
        if len(header_hits) != 1:
            raise _Rejection("invalid_containment")
        covered = set()
        for start, end in pieces:
            covered.update(range(start, end + 1))
        for other in spans:
            if other is span:
                continue
            if _relation(_bounds(span), _bounds(other)) == "contains":
                covered.update(range(
                    other.effective_start_line,
                    other.effective_end_line + 1,
                ))
        expected = set(range(
            span.effective_start_line,
            span.effective_end_line + 1,
        ))
        if covered != expected:
            raise _Rejection("invalid_containment")


def _assign_symbol_ids(spans, graph, relative):
    """Copy graph node ids onto indexed spans.

    Nodes are consumed once. A key with a different number of spans than
    unused nodes is missing or ambiguous and fails the file. Non-indexed
    spans stay unlinked, and a graph node with their identity is rejected.
    """
    if graph is None:
        return {id(span): None for span in spans}
    nodes_by_key = {}
    for node in graph.nodes:
        if node.file_path != relative or node.node_type not in _SYMBOL_NODE_TYPES:
            continue
        key = (
            node.node_type,
            node.qualname,
            node.start_line,
            node.end_line,
        )
        nodes_by_key.setdefault(key, []).append(node)
    spans_by_key = {}
    key_order = []
    for span in spans:
        key = (
            span.symbol_kind,
            span.qualname,
            span.node_start_line,
            span.node_end_line,
        )
        if not span.indexed:
            if key in nodes_by_key:
                raise _Rejection("unexpected_graph_match")
            continue
        if key not in spans_by_key:
            key_order.append(key)
            spans_by_key[key] = []
        spans_by_key[key].append(span)
    assigned = {id(span): None for span in spans}
    used = set()
    for key in key_order:
        matches = nodes_by_key.get(key, ())
        group = spans_by_key[key]
        if len(matches) != len(group):
            reason = (
                "symbol_node_missing"
                if len(matches) < len(group)
                else "ambiguous_symbol_node"
            )
            raise _Rejection(reason)
        for span, node in zip(group, matches):
            if node.node_id in used:
                raise _Rejection("ambiguous_symbol_node")
            used.add(node.node_id)
            assigned[id(span)] = node.node_id
    for span in spans:
        if not span.indexed and assigned[id(span)] is not None:
            raise _Rejection("unexpected_graph_match")
    return assigned


def _file_node_id(graph, relative):
    """Return the unique file node id for a repository-relative path."""
    if graph is None:
        return None

    matches = [
        node
        for node in graph.nodes
        if node.node_type == "file" and node.file_path == relative
    ]

    if len(matches) == 1:
        return matches[0].node_id

    if not matches:
        raise _Rejection("file_node_missing")

    raise _Rejection("ambiguous_file_node")


def _regions(relative, lines, spans, parts, symbol_ids):
    pending = []
    for span in spans:
        pieces = parts[id(span)]
        key = (
            relative,
            span.symbol_kind,
            span.qualname,
            span.node_start_line,
            span.node_end_line,
        )
        for index, (start, end) in enumerate(pieces):
            pending.append(_chunk_region(
                relative,
                lines,
                span,
                key,
                index,
                len(pieces),
                start,
                end,
                symbol_ids[id(span)],
            ))
    covered_lines = set()
    for region in pending:
        covered_lines.update(range(region.start_line, region.end_line + 1))
    gaps = []
    cursor = 1
    line_count = len(lines)
    while cursor <= line_count:
        if cursor in covered_lines:
            cursor += 1
            continue
        end = cursor
        while end + 1 <= line_count and (end + 1) not in covered_lines:
            end += 1
        gaps.append(_gap_region(relative, lines, cursor, end))
        cursor = end + 1
    regions = pending + gaps
    regions.sort(key=lambda region: (region.start_line, region.end_line))
    return regions


def _chunk_region(relative, lines, span, key, index, count, start, end, symbol_id):
    text = _slice_text(lines, start, end)
    return SourceRegion(
        region_id=f"cov:{relative}:{start}:{end}",
        file_path=relative,
        kind="chunk",
        start_line=start,
        end_line=end,
        text=text,
        line_count=end - start + 1,
        definition_key=key,
        part_index=index,
        part_count=count,
        contains_header=start <= span.node_start_line <= end,
        name=span.name,
        qualname=span.qualname,
        parent_qualname=span.parent_qualname,
        symbol_kind=span.symbol_kind,
        is_async=span.is_async,
        nested=span.nested,
        indexed=span.indexed,
        node_start_line=span.node_start_line,
        node_end_line=span.node_end_line,
        symbol_node_id=symbol_id,
        gap_reason=None,
    )


def _gap_region(relative, lines, start, end):
    text = _slice_text(lines, start, end)
    return SourceRegion(
        region_id=f"cov:{relative}:{start}:{end}",
        file_path=relative,
        kind="gap",
        start_line=start,
        end_line=end,
        text=text,
        line_count=end - start + 1,
        definition_key=None,
        part_index=0,
        part_count=1,
        contains_header=False,
        name=None,
        qualname=None,
        parent_qualname=None,
        symbol_kind=None,
        is_async=None,
        nested=None,
        indexed=None,
        node_start_line=None,
        node_end_line=None,
        symbol_node_id=None,
        gap_reason="unclaimed",
    )


def _slice_text(lines, start, end):
    return "\n".join(lines[start - 1:end])


def _validate_coverage(source, lines, regions, spans, parts):
    line_count = len(lines)
    if line_count == 0:
        if regions or source != "":
            raise _Rejection("coverage_incomplete")
        return
    if not regions:
        raise _Rejection("coverage_incomplete")
    if regions[0].start_line != 1 or regions[-1].end_line != line_count:
        raise _Rejection("coverage_incomplete")
    owned = []
    seen_ids = set()
    for previous, region in zip((None, *regions), regions):
        if region.region_id in seen_ids:
            raise _Rejection("coverage_incomplete")
        seen_ids.add(region.region_id)
        if region.start_line > region.end_line:
            raise _Rejection("coverage_incomplete")
        if region.line_count != region.end_line - region.start_line + 1:
            raise _Rejection("coverage_incomplete")
        if region.text != _slice_text(lines, region.start_line, region.end_line):
            raise _Rejection("coverage_incomplete")
        if previous is not None and previous.end_line + 1 != region.start_line:
            raise _Rejection("coverage_incomplete")
        owned.extend(range(region.start_line, region.end_line + 1))
    if owned != list(range(1, line_count + 1)):
        raise _Rejection("coverage_incomplete")
    rebuilt = "\n".join(region.text for region in regions)
    if source.endswith("\n"):
        rebuilt += "\n"
    if rebuilt != source:
        raise _Rejection("coverage_incomplete")
    for span in spans:
        header_regions = [
            region for region in regions
            if region.kind == "chunk"
            and region.qualname == span.qualname
            and region.node_start_line == span.node_start_line
            and region.node_end_line == span.node_end_line
            and region.contains_header
        ]
        if len(header_regions) != 1:
            raise _Rejection("coverage_incomplete")
        if len(parts[id(span)]) != header_regions[0].part_count:
            raise _Rejection("coverage_incomplete")


def _uncovered_files(report, pairs):
    analyzed = set()
    for result, _source in pairs:
        path = result.get("file_path")
        if isinstance(path, str):
            analyzed.add(_path_identity(path))
    uncovered = []
    seen = set()
    for skip in getattr(report, "skipped", ()) or ():
        path = getattr(skip, "path", None)
        reason = getattr(skip, "reason", None)
        if not isinstance(path, str) or not isinstance(reason, str):
            continue
        identity = _path_identity(path)
        if identity in seen:
            continue
        seen.add(identity)
        uncovered.append(UncoveredFile(path, reason))
    for path in getattr(report, "discovered_files", ()) or ():
        if not isinstance(path, str):
            continue
        identity = _path_identity(path)
        if identity in seen or identity in analyzed:
            continue
        if os.path.splitext(path)[1].casefold() == ".py":
            reason = "source_not_retained"
        else:
            reason = "not_python"
        seen.add(identity)
        uncovered.append(UncoveredFile(path, reason))
    return tuple(uncovered)


def _display_path(root, file_path):
    if not isinstance(file_path, str):
        return ""
    relative = _graph_relative_path(root, file_path)
    if relative is not None:
        return relative
    return file_path


def _path_identity(path):
    return os.path.normcase(os.path.normpath(path))


def _bounds(span):
    return (span.effective_start_line, span.effective_end_line)


def _relation(left, right):
    """Classify two inclusive ranges without choosing a winner."""
    if left == right:
        return "equal"
    if left[1] < right[0] or right[1] < left[0]:
        return "disjoint"
    if left[0] <= right[0] and right[1] <= left[1]:
        return "contains"
    if right[0] <= left[0] and left[1] <= right[1]:
        return "inside"
    return "overlap"
