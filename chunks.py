"""Chunk records and indexes.

A chunk is one immutable source slice. This module stores and validates
those records. ``build_chunks`` copies coverage regions into chunks. It
does not choose which source lines belong to a region.

``split_oversized_chunks`` starts from that projection. It divides a
chunk only when the chunk is over the caller's line budget and direct
statement boundaries sit safely inside it. Ordinals and parent ids are
recalculated for the resulting source order.

``validate_chunk_report`` checks a report against coverage. It does not
rebuild chunks, and it does not mutate either argument.

Identity is the tuple ``(chunk_type, file_path, start_line, end_line,
ordinal)``. ``file_path`` is repository-relative POSIX text, the same role
``file_path`` has on a graph node. The chunk id is that tuple rendered with
``:`` separators. ``chunk_type`` and ``file_path`` cannot contain ``:``, so
different tuples cannot render as the same id.

``file_node_id`` is the optional graph file node id. ``symbol_node_id``
is the optional graph symbol node id. Neither id is allocated here.
"""
import hashlib
import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from coverage import CoverageIndex, FileCoverage, SourceRegion, UncoveredFile
from spans import normalized_source_lines, suite_statement_atoms


class ChunkValidationError(ValueError):
    """A chunk record or index violates its contract."""


def chunk_source_sha256(source_text):
    """SHA-256 hex digest of ``source_text`` encoded as UTF-8.

    The text is hashed exactly as supplied. Newlines are not translated.
    """
    if type(source_text) is not str:
        raise TypeError("source_text must be a string")
    return hashlib.sha256(source_text.encode("utf-8")).hexdigest()


def make_chunk_id(chunk_type, file_path, start_line, end_line, ordinal):
    """Return the deterministic id for one identity tuple.

    The same arguments produce the same id. Object identity and mapping
    iteration order are not inputs.
    """
    _require_identity(chunk_type, file_path, start_line, end_line, ordinal)
    return (
        f"chunk:{chunk_type}:{file_path}:{start_line}:{end_line}:{ordinal}"
    )


def _require_identity(chunk_type, file_path, start_line, end_line, ordinal):
    _require_token(chunk_type, "chunk_type")
    _require_relative_path(file_path)
    _require_line(start_line, "start_line")
    _require_line(end_line, "end_line")
    if end_line < start_line:
        raise ChunkValidationError("end_line must be greater than or equal to start_line")
    if type(ordinal) is not int or ordinal < 0:
        raise ChunkValidationError("ordinal must be a non-negative integer")


def _require_nonempty(value, field_name):
    if type(value) is not str or value == "":
        raise ChunkValidationError(f"{field_name} must be a non-empty string")


def _require_token(value, field_name):
    _require_nonempty(value, field_name)
    if ":" in value:
        raise ChunkValidationError(f"{field_name} must not contain ':'")


def _require_relative_path(file_path):
    _require_token(file_path, "file_path")
    if file_path.startswith("/") or file_path.startswith("\\"):
        raise ChunkValidationError("file_path must be repository-relative")
    parts = file_path.split("/")
    if any(part in ("", ".", "..") for part in parts) or "\\" in file_path:
        raise ChunkValidationError("file_path must be repository-relative POSIX text")


def _require_line(value, field_name):
    if type(value) is not int or value < 1:
        raise ChunkValidationError(f"{field_name} must be an integer greater than or equal to 1")


def _optional_string(value, field_name):
    if value is None or type(value) is str:
        return
    raise TypeError(f"{field_name} must be a string or None")


@dataclass(frozen=True)
class Chunk:
    """One validated source slice.

    ``source_text`` is stored unchanged. ``source_sha256`` must be the
    SHA-256 hex digest of that exact UTF-8 text. ``chunk_id`` is derived
    from the identity fields and is not supplied separately.
    """

    chunk_type: str
    file_path: str
    source_text: str
    source_sha256: str
    start_line: int
    end_line: int
    ordinal: int
    file_node_id: str | None = None
    symbol_node_id: str | None = None
    parent_chunk_id: str | None = None
    name: str | None = None
    qualname: str | None = None
    module: str | None = None
    package: str | None = None
    chunk_id: str = field(init=False)

    def __post_init__(self):
        _require_identity(
            self.chunk_type,
            self.file_path,
            self.start_line,
            self.end_line,
            self.ordinal,
        )
        if self.file_node_id is not None:
            _require_nonempty(self.file_node_id, "file_node_id")
        if type(self.source_text) is not str:
            raise TypeError("source_text must be a string")
        if type(self.source_sha256) is not str:
            raise TypeError("source_sha256 must be a string")
        if self.source_sha256 != chunk_source_sha256(self.source_text):
            raise ChunkValidationError("source_sha256 does not match source_text")
        for field_name in (
            "symbol_node_id",
            "parent_chunk_id",
            "name",
            "qualname",
            "module",
            "package",
        ):
            _optional_string(getattr(self, field_name), field_name)
        object.__setattr__(
            self,
            "chunk_id",
            make_chunk_id(
                self.chunk_type,
                self.file_path,
                self.start_line,
                self.end_line,
                self.ordinal,
            ),
        )


@dataclass(frozen=True)
class ChunkBuildFailure:
    """One file that chunk construction could not accept.

    ``file_path`` and ``reason`` follow ``UncoveredFile``. The path is kept
    as supplied. An empty path or reason is rejected.
    """

    file_path: str
    reason: str

    def __post_init__(self):
        if type(self.file_path) is not str or self.file_path == "":
            raise TypeError("file_path must be a non-empty string")
        if type(self.reason) is not str or self.reason == "":
            raise TypeError("reason must be a non-empty string")


class ChunkIndex:
    """Chunks in encounter order, with file and id lookups.

    The input sequence is copied. ``by_file`` and ``by_id`` are mapping
    proxies. A repeated chunk id raises ``ChunkValidationError`` instead of
    keeping one of the records. A parent id must name a chunk in this index,
    and parent links must not form a cycle.
    """

    __slots__ = ("chunks", "by_file", "by_id", "_sealed")

    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError(f"cannot reassign {name}")
        object.__setattr__(self, name, value)

    def __init__(self, chunks):
        records = _record_tuple(chunks, Chunk, "chunks")
        by_id = {}
        by_file = {}
        for chunk in records:
            if chunk.chunk_id in by_id:
                raise ChunkValidationError(f"duplicate chunk id: {chunk.chunk_id}")
            by_id[chunk.chunk_id] = chunk
            by_file.setdefault(chunk.file_path, []).append(chunk)
        for chunk in records:
            parent = chunk.parent_chunk_id
            if parent is not None and parent not in by_id:
                raise ChunkValidationError(f"parent chunk id is not in the index: {parent}")
            if parent == chunk.chunk_id:
                raise ChunkValidationError("chunk cannot be its own parent")
        _reject_parent_cycles(by_id)
        frozen_files = {
            file_path: tuple(group)
            for file_path, group in by_file.items()
        }
        self.chunks = records
        self.by_file = MappingProxyType(frozen_files)
        self.by_id = MappingProxyType(by_id)
        self._sealed = True

    def lookup_file(self, file_path):
        """Return chunks in ``file_path``, in encounter order.

        An unknown path returns ``()``.
        """
        return self.by_file.get(file_path, ())

    def lookup_id(self, chunk_id):
        """Return the chunk for ``chunk_id``, or ``None``."""
        return self.by_id.get(chunk_id)

    def __eq__(self, other):
        if type(other) is not ChunkIndex:
            return NotImplemented
        return self.chunks == other.chunks

    def __hash__(self):
        return None


@dataclass(frozen=True)
class ChunkBuildReport:
    """Chunks that were accepted and files that were not.

    ``failures`` stays in the supplied order. ``complete`` is true only
    when that sequence is empty. Successful chunks live in ``index`` in
    their encounter order.
    """

    index: ChunkIndex
    failures: tuple
    complete: bool = field(init=False)

    def __post_init__(self):
        if type(self.index) is not ChunkIndex:
            raise TypeError("index must be a ChunkIndex")
        failures = _record_tuple(self.failures, ChunkBuildFailure, "failures")
        object.__setattr__(self, "failures", failures)
        object.__setattr__(self, "complete", len(failures) == 0)


class _FileRejection(Exception):
    """One covered file cannot be assigned. No chunks are emitted for it."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def build_chunks(coverage: CoverageIndex) -> ChunkBuildReport:
    """Project a coverage index onto semantic chunks.

    Each source region becomes one chunk. ``coverage.uncovered`` is copied
    first. A file that fails assignment adds one failure after those records
    and contributes no chunks. Later files are still assigned. Graph ids are
    copied from the coverage records.
    """
    if not isinstance(coverage, CoverageIndex):
        raise TypeError("coverage must be a CoverageIndex")
    failures = []
    for item in coverage.uncovered:
        if type(item) is not UncoveredFile:
            raise TypeError("uncovered element must be an UncoveredFile")
        failures.append(ChunkBuildFailure(item.file_path, item.reason))
    accepted = []
    for file_coverage in coverage.files:
        if type(file_coverage) is not FileCoverage:
            raise TypeError("files element must be a FileCoverage")
        if type(file_coverage.file_path) is not str or file_coverage.file_path == "":
            raise TypeError("file_path must be a non-empty string")
        try:
            accepted.extend(_assign_file(file_coverage))
        except _FileRejection as exc:
            failures.append(ChunkBuildFailure(file_coverage.file_path, exc.reason))
    return ChunkBuildReport(ChunkIndex(tuple(accepted)), tuple(failures))


def _assign_file(file_coverage):
    """Return chunks for one file, or reject the file with no chunks."""
    if type(file_coverage.line_count) is not int or file_coverage.line_count < 0:
        raise _FileRejection("coverage_incomplete")
    regions = _region_tuple(file_coverage.regions)
    for region in regions:
        _require_region(file_coverage, region)
    _require_exact_cover(file_coverage.line_count, regions)
    if not regions:
        return []
    typed = [_chunk_type(region) for region in regions]
    _require_consistent_symbols(regions)
    parent_indexes = [
        _parent_index(index, region, regions, chunk_type)
        for index, (region, chunk_type) in enumerate(zip(regions, typed))
    ]
    chunks = []
    for index, region in enumerate(regions):
        parent_id = None
        parent_index = parent_indexes[index]
        try:
            if parent_index is not None:
                parent = regions[parent_index]
                parent_id = make_chunk_id(
                    typed[parent_index],
                    parent.file_path,
                    parent.start_line,
                    parent.end_line,
                    parent_index,
                )
            chunks.append(Chunk(
                chunk_type=typed[index],
                file_path=region.file_path,
                source_text=region.text,
                source_sha256=chunk_source_sha256(region.text),
                start_line=region.start_line,
                end_line=region.end_line,
                ordinal=index,
                file_node_id=file_coverage.file_node_id,
                symbol_node_id=region.symbol_node_id,
                parent_chunk_id=parent_id,
                name=region.name,
                qualname=region.qualname,
                module=None,
                package=None,
            ))
        except (ChunkValidationError, TypeError):
            raise _FileRejection("invalid_chunk") from None
    return chunks


def _region_tuple(regions):
    if isinstance(regions, (str, bytes)) or not isinstance(regions, Sequence):
        raise _FileRejection("coverage_incomplete")
    return tuple(regions)


def _require_region(file_coverage, region):
    if type(region) is not SourceRegion:
        raise _FileRejection("coverage_incomplete")
    if region.file_path != file_coverage.file_path:
        raise _FileRejection("coverage_incomplete")
    if type(region.start_line) is not int or type(region.end_line) is not int:
        raise _FileRejection("coverage_incomplete")
    if region.start_line < 1 or region.end_line < region.start_line:
        raise _FileRejection("coverage_incomplete")
    if type(region.text) is not str:
        raise _FileRejection("coverage_incomplete")
    if len(region.text.split("\n")) != region.end_line - region.start_line + 1:
        raise _FileRejection("coverage_incomplete")
    if type(region.line_count) is not int:
        raise _FileRejection("coverage_incomplete")
    if region.line_count != region.end_line - region.start_line + 1:
        raise _FileRejection("coverage_incomplete")


def _require_exact_cover(line_count, regions):
    if line_count == 0:
        if regions:
            raise _FileRejection("coverage_incomplete")
        return
    if not regions:
        raise _FileRejection("coverage_incomplete")
    if regions[0].start_line != 1 or regions[-1].end_line != line_count:
        raise _FileRejection("coverage_incomplete")
    for previous, region in zip(regions, regions[1:]):
        if previous.end_line + 1 != region.start_line:
            raise _FileRejection("coverage_incomplete")


def _chunk_type(region):
    """Return the semantic type of one region."""
    if region.kind == "gap":
        return "file_region"
    if region.kind != "chunk":
        raise _FileRejection("unknown_region_kind")
    if region.definition_key is None:
        raise _FileRejection("coverage_incomplete")
    if region.contains_header is not True and region.contains_header is not False:
        raise _FileRejection("coverage_incomplete")
    if region.symbol_kind == "function":
        return "function"
    if region.symbol_kind == "method":
        return "method"
    if region.symbol_kind == "class":
        if region.contains_header:
            return "class"
        return "class_body"
    raise _FileRejection("unknown_symbol_kind")


def _require_consistent_symbols(regions):
    """Regions of one definition carry the same copied symbol id.

    The first region of a definition supplies the id. A later region with
    another id rejects the file. An unhashable key rejects that file too,
    so the rest of the index is still assigned.
    """
    seen = {}
    for region in regions:
        if region.kind != "chunk":
            continue
        key = region.definition_key
        try:
            found = key in seen
        except TypeError:
            raise _FileRejection("coverage_incomplete") from None
        if not found:
            seen[key] = region.symbol_node_id
            continue
        if seen[key] != region.symbol_node_id:
            raise _FileRejection("inconsistent_symbol_node")


def _parent_index(index, region, regions, chunk_type):
    """Return the parent region's position, or None for a root chunk.

    A header with a parent qualname selects the unique header whose node
    span contains this region. A later piece of the same definition selects
    that definition's header. More than one match is a rejection.
    """
    if chunk_type == "file_region":
        return None
    if region.contains_header is True:
        if region.parent_qualname is None:
            return None
        if type(region.parent_qualname) is not str:
            raise _FileRejection("coverage_incomplete")
        matches = [
            other_index
            for other_index, other in enumerate(regions)
            if other_index != index and _is_qualname_header(other, region)
        ]
        return _one_parent(matches)
    matches = [
        other_index
        for other_index, other in enumerate(regions)
        if other.kind == "chunk"
        and other.contains_header is True
        and other.definition_key == region.definition_key
    ]
    return _one_parent(matches)


def _is_qualname_header(other, region):
    return (
        other.kind == "chunk"
        and other.contains_header is True
        and other.qualname == region.parent_qualname
        and _node_contains(other, region)
    )


def _one_parent(matches):
    if not matches:
        raise _FileRejection("parent_chunk_unresolved")
    if len(matches) > 1:
        raise _FileRejection("ambiguous_parent_chunk")
    return matches[0]


def _node_contains(parent, child):
    start = parent.node_start_line
    end = parent.node_end_line
    child_start = child.node_start_line
    child_end = child.node_end_line
    if (
        type(start) is not int
        or type(end) is not int
        or type(child_start) is not int
        or type(child_end) is not int
    ):
        return False
    return start <= child_start and child_end <= end


_UNVISITED = 0
_VISITING = 1
_COMPLETED = 2


def _reject_parent_cycles(by_id):
    """Reject parent cycles with one visit per chunk.

    A chunk is unvisited, visiting, or completed. Following a parent into a
    visiting chunk is a cycle. The reported id is the first chunk, in
    encounter order, whose parent chain reaches that cycle.
    """
    state = dict.fromkeys(by_id, _UNVISITED)
    for start_id in by_id:
        if state[start_id] != _UNVISITED:
            continue
        trail = []
        current_id = start_id
        while state[current_id] == _UNVISITED:
            state[current_id] = _VISITING
            trail.append(current_id)
            parent_id = by_id[current_id].parent_chunk_id
            if parent_id is None or state[parent_id] == _COMPLETED:
                break
            if state[parent_id] == _VISITING:
                raise ChunkValidationError(
                    f"parent cycle includes chunk id: {start_id}"
                )
            current_id = parent_id
        for chunk_id in trail:
            state[chunk_id] = _COMPLETED


def _record_tuple(values, record_type, label):
    if isinstance(values, (str, bytes)) or isinstance(values, Mapping):
        raise TypeError(f"{label} must be a sequence of {record_type.__name__}")
    try:
        items = tuple(values)
    except TypeError:
        raise TypeError(
            f"{label} must be a sequence of {record_type.__name__}"
        ) from None
    for item in items:
        if type(item) is not record_type:
            raise TypeError(f"{label} element must be a {record_type.__name__}")
    return items


def split_oversized_chunks(
    coverage: CoverageIndex,
    *,
    max_chunk_lines: int = 100,
) -> ChunkBuildReport:
    """Split chunks that are taller than ``max_chunk_lines``.

    ``build_chunks`` runs first and its failures stay in front, in their
    original order. Each accepted file is rebuilt from its coverage regions
    and checked against ``FileCoverage.source_sha256``. Statement atoms come
    from that rebuilt source, once. A chunk is divided only on direct
    statement boundaries that are fully inside it and contiguous with each
    other. Lines before the first of those statements stay on the first
    piece, and lines after the last stay on the last piece. An uncovered
    run between those statements leaves the original chunk unchanged.

    Piece text and coordinates are slices of the rebuilt source. Graph ids
    are copied. Ordinals are the post-split source order. The piece that
    contains ``node_start_line`` is the definition header; other pieces of
    that definition parent to it, and file regions have no parent. A file
    that cannot be rebuilt or parsed adds one failure and no chunks. Later
    files are still split.
    """
    if type(max_chunk_lines) is not int:
        raise TypeError("max_chunk_lines must be an integer")
    if max_chunk_lines < 1:
        raise ChunkValidationError(
            "max_chunk_lines must be an integer greater than or equal to 1"
        )
    built = build_chunks(coverage)
    failures = list(built.failures)
    failed_paths = {item.file_path for item in built.failures}
    accepted = []
    records = built.index.chunks
    offset = 0
    for file_coverage in coverage.files:
        path = file_coverage.file_path
        group = []
        while offset < len(records) and records[offset].file_path == path:
            group.append(records[offset])
            offset += 1
        if not group and path in failed_paths:
            continue
        try:
            accepted.extend(
                _split_covered_file(file_coverage, tuple(group), max_chunk_lines)
            )
        except _FileRejection as exc:
            failures.append(ChunkBuildFailure(path, exc.reason))
    if offset != len(records):
        raise ChunkValidationError("coverage files do not account for every chunk")
    return ChunkBuildReport(ChunkIndex(tuple(accepted)), tuple(failures))


def _split_covered_file(file_coverage, chunks, max_chunk_lines):
    """Return split chunks for one file, or reject the file with no chunks."""
    regions = file_coverage.regions
    if isinstance(regions, (str, bytes)) or not isinstance(regions, Sequence):
        raise _FileRejection("coverage_incomplete")
    regions = tuple(regions)
    if len(chunks) != len(regions):
        raise _FileRejection("coverage_incomplete")
    source, lines = _rebuilt_source(file_coverage, regions)
    for chunk, region in zip(chunks, regions):
        if (
            chunk.file_path != file_coverage.file_path
            or region.file_path != file_coverage.file_path
            or chunk.start_line != region.start_line
            or chunk.end_line != region.end_line
            or chunk.source_text != region.text
        ):
            raise _FileRejection("coverage_incomplete")
    try:
        atoms = suite_statement_atoms(source)
    except SyntaxError:
        raise _FileRejection("syntax_error") from None
    except (TypeError, ValueError):
        raise _FileRejection("coverage_incomplete") from None
    groups = []
    planned = []
    for chunk, region in zip(chunks, regions):
        group = []
        for start, end in _statement_piece_ranges(
            chunk,
            region,
            atoms,
            max_chunk_lines,
        ):
            piece = {
                "origin": chunk,
                "region": region,
                "start": start,
                "end": end,
            }
            group.append(piece)
            planned.append(piece)
        groups.append((region, group))
    ordinal = 0
    for region, group in groups:
        for piece in group:
            piece["ordinal"] = ordinal
            piece["chunk_type"] = _split_chunk_type(piece)
            ordinal += 1
        _require_piece_text(region, group, lines)
    headers = _header_pieces(planned)
    key_by_id = _definition_keys(chunks, regions)
    produced = []
    for piece in planned:
        origin = piece["origin"]
        try:
            produced.append(Chunk(
                chunk_type=piece["chunk_type"],
                file_path=origin.file_path,
                source_text=piece["text"],
                source_sha256=chunk_source_sha256(piece["text"]),
                start_line=piece["start"],
                end_line=piece["end"],
                ordinal=piece["ordinal"],
                file_node_id=origin.file_node_id,
                symbol_node_id=origin.symbol_node_id,
                parent_chunk_id=_parent_id(piece, headers, key_by_id),
                name=origin.name,
                qualname=origin.qualname,
                module=origin.module,
                package=origin.package,
            ))
        except (ChunkValidationError, TypeError):
            raise _FileRejection("invalid_chunk") from None
    _reject_file_index(produced)
    return produced


def _rebuilt_source(file_coverage, regions):
    """Return the normalized source and its logical lines.

    The region texts omit a file-final newline. The stored digest selects
    that form or the same text with one ``\\n`` appended. Any other digest,
    or a slice that is not the region text, rejects the file.
    """
    digest = file_coverage.source_sha256
    if type(digest) is not str:
        raise _FileRejection("missing_source_sha256")
    try:
        joined = "\n".join(region.text for region in regions)
    except TypeError:
        raise _FileRejection("coverage_incomplete") from None
    plain = chunk_source_sha256(joined)
    with_newline = chunk_source_sha256(joined + "\n")
    if digest == plain and digest != with_newline:
        source = joined
    elif digest == with_newline and digest != plain:
        source = joined + "\n"
    else:
        raise _FileRejection("source_sha256_mismatch")
    lines = normalized_source_lines(source)
    if len(lines) != file_coverage.line_count:
        raise _FileRejection("coverage_incomplete")
    for region in regions:
        start = region.start_line
        end = region.end_line
        if (
            type(start) is not int
            or type(end) is not int
            or start < 1
            or end < start
            or end > len(lines)
            or region.text != "\n".join(lines[start - 1:end])
        ):
            raise _FileRejection("coverage_incomplete")
    return source, lines


def _statement_piece_ranges(chunk, region, atoms, max_chunk_lines):
    """Return inclusive ranges that replace one chunk.

    Fewer than two fully contained atoms, or any gap or overlap between
    those atoms, is not a safe statement partition. The chunk is then
    returned unchanged, even when it exceeds the budget.
    """
    whole = ((chunk.start_line, chunk.end_line),)
    if chunk.end_line - chunk.start_line + 1 <= max_chunk_lines:
        return whole
    selected = _contained_atoms(region, atoms, chunk.start_line, chunk.end_line)
    if len(selected) < 2 or not _contiguous_atoms(selected):
        return whole
    units = _units_covering(chunk.start_line, chunk.end_line, selected)
    return tuple(_pack_units(units, max_chunk_lines))


def _contained_atoms(region, atoms, start, end):
    """Return direct atoms whose whole range lies inside one chunk."""
    if region.kind == "gap":
        owner = None
    else:
        key = region.definition_key
        if type(key) is not tuple or len(key) != 5:
            raise _FileRejection("coverage_incomplete")
        owner = key[1:]
    selected = []
    for atom in atoms:
        if type(atom.start_line) is not int or type(atom.end_line) is not int:
            raise _FileRejection("coverage_incomplete")
        if atom.owner != owner:
            continue
        if atom.start_line < start or atom.end_line > end:
            continue
        selected.append(atom)
    selected.sort(key=lambda atom: (atom.start_line, atom.end_line))
    return tuple(selected)


def _contiguous_atoms(atoms):
    """True when atoms meet without a gap and without sharing a line."""
    previous_end = None
    for atom in atoms:
        if atom.start_line > atom.end_line:
            return False
        if previous_end is not None and atom.start_line != previous_end + 1:
            return False
        previous_end = atom.end_line
    return True


def _units_covering(start_line, end_line, atoms):
    """Attach the chunk's leading and trailing lines to the edge atoms."""
    units = [(start_line, atoms[0].end_line)]
    for atom in atoms[1:-1]:
        units.append((atom.start_line, atom.end_line))
    units.append((atoms[-1].start_line, end_line))
    cursor = start_line
    for start, end in units:
        if start != cursor or end < start:
            raise _FileRejection("coverage_incomplete")
        cursor = end + 1
    if cursor != end_line + 1:
        raise _FileRejection("coverage_incomplete")
    return units


def _pack_units(units, max_chunk_lines):
    """Pack contiguous units in order, leaving an oversized unit whole."""
    pieces = []
    start = None
    end = None
    for unit_start, unit_end in units:
        if start is None:
            start, end = unit_start, unit_end
            continue
        if unit_end - start + 1 > max_chunk_lines:
            pieces.append((start, end))
            start, end = unit_start, unit_end
            continue
        end = unit_end
    if start is not None:
        pieces.append((start, end))
    return pieces


def _split_chunk_type(piece):
    """Return the chunk type of one piece.

    A piece that still covers its whole region keeps that region's type.
    A class region that no longer contains its node start becomes a
    ``class_body`` piece. Function and method pieces keep their kind.
    """
    origin = piece["origin"]
    region = piece["region"]
    start = piece["start"]
    end = piece["end"]
    if start == origin.start_line and end == origin.end_line:
        return origin.chunk_type
    if region.kind == "gap":
        return "file_region"
    if region.symbol_kind == "function":
        return "function"
    if region.symbol_kind == "method":
        return "method"
    if region.symbol_kind == "class":
        node = region.node_start_line
        if type(node) is not int:
            raise _FileRejection("coverage_incomplete")
        if start <= node <= end:
            return "class"
        return "class_body"
    raise _FileRejection("unknown_symbol_kind")


def _require_piece_text(region, group, lines):
    """Store each piece's text and require it to rebuild the region."""
    texts = []
    cursor = region.start_line
    for piece in group:
        start = piece["start"]
        end = piece["end"]
        if start != cursor or end < start or end > region.end_line:
            raise _FileRejection("coverage_incomplete")
        text = "\n".join(lines[start - 1:end])
        piece["text"] = text
        texts.append(text)
        cursor = end + 1
    if cursor != region.end_line + 1 or "\n".join(texts) != region.text:
        raise _FileRejection("coverage_incomplete")


def _header_pieces(planned):
    """Map each definition key to the piece that contains its node start."""
    headers = {}
    for piece in planned:
        region = piece["region"]
        if region.kind != "chunk":
            continue
        node = region.node_start_line
        if type(node) is not int:
            raise _FileRejection("coverage_incomplete")
        if not piece["start"] <= node <= piece["end"]:
            continue
        key = region.definition_key
        try:
            if key in headers:
                raise _FileRejection("ambiguous_parent_chunk")
        except TypeError:
            raise _FileRejection("coverage_incomplete") from None
        headers[key] = piece
    for piece in planned:
        region = piece["region"]
        if region.kind != "chunk" and region.kind != "gap":
            raise _FileRejection("unknown_region_kind")
        if region.kind != "chunk":
            continue
        try:
            found = region.definition_key in headers
        except TypeError:
            raise _FileRejection("coverage_incomplete") from None
        if not found:
            raise _FileRejection("parent_chunk_unresolved")
    return headers


def _definition_keys(chunks, regions):
    """Map an original chunk id to the definition it was projected from."""
    keys = {}
    for chunk, region in zip(chunks, regions):
        if region.kind != "chunk":
            continue
        try:
            keys[chunk.chunk_id] = region.definition_key
        except TypeError:
            raise _FileRejection("coverage_incomplete") from None
    return keys


def _parent_id(piece, headers, key_by_id):
    """Return the parent id of one piece after every piece id is known."""
    region = piece["region"]
    if region.kind == "gap":
        return None
    key = region.definition_key
    header = headers[key]
    if header is not piece:
        return _planned_id(header)
    parent = piece["origin"].parent_chunk_id
    if parent is None:
        return None
    try:
        parent_key = key_by_id.get(parent)
    except TypeError:
        raise _FileRejection("coverage_incomplete") from None
    if parent_key is None or parent_key not in headers:
        raise _FileRejection("parent_chunk_unresolved")
    return _planned_id(headers[parent_key])


def _planned_id(piece):
    return make_chunk_id(
        piece["chunk_type"],
        piece["origin"].file_path,
        piece["start"],
        piece["end"],
        piece["ordinal"],
    )


def _reject_file_index(chunks):
    """Reject a file whose split chunks violate the index contract."""
    if not chunks:
        return
    try:
        ChunkIndex(tuple(chunks))
    except ChunkValidationError as exc:
        if "parent" in str(exc):
            raise _FileRejection("parent_chunk_unresolved") from None
        raise _FileRejection("invalid_chunk") from None


def validate_chunk_report(coverage: CoverageIndex, report: ChunkBuildReport) -> tuple[str, ...]:
    """Return deterministic messages for one chunk report.

    ``()`` means the report is consistent with ``coverage``. The arguments
    are only read. ``TypeError`` is raised when ``coverage`` or ``report``
    has the wrong type, or when ``files`` or ``uncovered`` is not a sequence
    of the matching records. Every other problem is a message. A problem in
    one file does not stop validation of the others.

    Chunk and ``ChunkIndex`` construction rules are not repeated. Those
    include chunk identity, per-chunk digests, parent existence, and parent
    cycles. ``module`` and ``package`` are ignored. Paths are compared
    exactly. Chunk size is not limited, and source is not parsed. The
    coverage and report ``complete`` flags are not compared.
    """
    _require_report_inputs(coverage, report)
    messages = []
    files = coverage.files
    uncovered = coverage.uncovered
    duplicates, invalid, counts, covered_order = _classify_coverage_paths(files)
    messages.extend(duplicates)
    messages.extend(invalid)
    uncovered_duplicates, uncovered_invalid, uncovered_counts = _classify_uncovered_paths(
        uncovered
    )
    messages.extend(uncovered_duplicates)
    messages.extend(uncovered_invalid)
    uncovered_paths = set(uncovered_counts)
    for path in covered_order:
        if path in uncovered_paths:
            messages.append(f"report: path is both covered and uncovered: {path}")
    _append_failure_correspondence(messages, report, files, uncovered, counts)
    _append_orphan_chunks(messages, report, set(counts))
    parents = _parent_messages_by_file(report)
    handled = set()
    failure_paths = {item.file_path for item in report.failures}
    for file_coverage in files:
        path = file_coverage.file_path
        if not _usable_path(path):
            continue
        if counts[path] > 1 or path in uncovered_paths or path in handled:
            continue
        handled.add(path)
        _validate_covered_file(
            messages,
            file_coverage,
            report,
            failure_paths,
            parents.get(path, ()),
        )
    for path, parent_messages in parents.items():
        if path not in handled:
            messages.extend(parent_messages)
    return tuple(messages)


def _require_report_inputs(coverage, report):
    if not isinstance(coverage, CoverageIndex):
        raise TypeError("coverage must be a CoverageIndex")
    if type(report) is not ChunkBuildReport:
        raise TypeError("report must be a ChunkBuildReport")
    _require_record_sequence(coverage.files, FileCoverage, "coverage.files")
    _require_record_sequence(coverage.uncovered, UncoveredFile, "coverage.uncovered")


def _require_record_sequence(values, record_type, label):
    if (
        isinstance(values, (str, bytes))
        or isinstance(values, Mapping)
        or not isinstance(values, Sequence)
    ):
        raise TypeError(f"{label} must be a sequence of {record_type.__name__}")
    for item in values:
        if type(item) is not record_type:
            raise TypeError(f"{label} element must be a {record_type.__name__}")


def _usable_path(path):
    return type(path) is str and path != ""


def _classify_coverage_paths(files):
    duplicates = []
    invalid = []
    counts = {}
    order = []
    seen = set()
    for index, record in enumerate(files):
        path = record.file_path
        if not _usable_path(path):
            invalid.append(
                f"coverage.files[{index}]: file_path must be a non-empty string"
            )
            continue
        counts[path] = counts.get(path, 0) + 1
        if path in seen:
            duplicates.append(f"report: duplicate coverage path: {path}")
        else:
            seen.add(path)
            order.append(path)
    return duplicates, invalid, counts, order


def _classify_uncovered_paths(uncovered):
    duplicates = []
    invalid = []
    counts = {}
    seen = set()
    for index, record in enumerate(uncovered):
        path = record.file_path
        if not _usable_path(path):
            invalid.append(
                f"coverage.uncovered[{index}]: file_path must be a non-empty string"
            )
            continue
        counts[path] = counts.get(path, 0) + 1
        if path in seen:
            duplicates.append(f"report: duplicate uncovered path: {path}")
        else:
            seen.add(path)
    return duplicates, invalid, counts


def _append_failure_correspondence(messages, report, files, uncovered, counts):
    expected = tuple((item.file_path, item.reason) for item in uncovered)
    actual = tuple((item.file_path, item.reason) for item in report.failures)
    if actual[:len(expected)] != expected:
        for index, item in enumerate(expected):
            if index >= len(actual):
                messages.append(f"report: uncovered file is not a failure: {item[0]}")
                continue
            found = actual[index]
            if found == item:
                continue
            messages.append(
                f"report: failure at position {index} is {found[0]!r} {found[1]!r}; "
                f"expected uncovered {item[0]!r} {item[1]!r}"
            )
        return
    covered = set(counts)
    usable_order = [item.file_path for item in files if _usable_path(item.file_path)]
    seen = set()
    cursor = 0
    for failure in report.failures[len(expected):]:
        path = failure.file_path
        if path in seen:
            messages.append(f"report: duplicate failure path: {path}")
            continue
        seen.add(path)
        if path not in covered:
            messages.append(f"report: failure path is not covered: {path}")
            continue
        found = None
        for index in range(cursor, len(usable_order)):
            if usable_order[index] == path:
                found = index
                break
        if found is None:
            messages.append(f"report: failure for {path} is out of coverage order")
        else:
            cursor = found + 1


def _append_orphan_chunks(messages, report, covered):
    seen = set()
    for chunk in report.index.chunks:
        path = chunk.file_path
        if path in covered or path in seen:
            continue
        seen.add(path)
        messages.append(f"report: chunks exist for a path that is not covered: {path}")


def _parent_messages_by_file(report):
    grouped = {}
    for chunk in report.index.chunks:
        parent_id = chunk.parent_chunk_id
        if parent_id is None:
            continue
        parent = report.index.lookup_id(parent_id)
        if parent is None or parent.file_path == chunk.file_path:
            continue
        grouped.setdefault(chunk.file_path, []).append(
            f"{chunk.file_path}: parent chunk belongs to {parent.file_path}"
        )
    return grouped


def _validate_covered_file(messages, file_coverage, report, failure_paths, parent_messages):
    path = file_coverage.file_path
    chunks = report.index.lookup_file(path)
    if path in failure_paths:
        if chunks:
            messages.append(f"{path}: failed file has accepted chunks")
        messages.extend(parent_messages)
        return
    line_count = file_coverage.line_count
    line_count_ok = type(line_count) is int and line_count >= 0
    if not line_count_ok:
        messages.append(f"{path}: line_count must be a non-negative integer")
    digest = file_coverage.source_sha256
    digest_ok = type(digest) is str
    if not digest_ok:
        messages.append(f"{path}: source_sha256 must be a string")
    if not line_count_ok:
        messages.extend(parent_messages)
        _append_region_messages(messages, path, file_coverage, chunks, None)
        return
    if line_count == 0:
        _append_empty_file_messages(messages, path, file_coverage, chunks, digest_ok)
        messages.extend(parent_messages)
        return
    if not chunks:
        messages.append(f"{path}: expected chunks covering lines 1-{line_count}")
    else:
        _append_ordinal_message(messages, path, chunks)
        _append_partition_message(messages, path, chunks, line_count)
        _append_text_span_messages(messages, path, chunks)
        if digest_ok:
            messages.extend(_digest_messages(path, chunks, digest, line_count))
    messages.extend(parent_messages)
    _append_region_messages(messages, path, file_coverage, chunks, line_count)


def _append_empty_file_messages(messages, path, file_coverage, chunks, digest_ok):
    if chunks:
        messages.append(f"{path}: empty file must not have chunks")
    elif digest_ok:
        messages.extend(
            _digest_messages(path, (), file_coverage.source_sha256, 0)
        )
    regions = file_coverage.regions
    if _region_sequence(regions) is None:
        messages.append(f"{path}: regions must be a sequence of SourceRegion")
        return
    if len(regions) != 0:
        messages.append(f"{path}: empty file must not have coverage regions")


def _append_ordinal_message(messages, path, chunks):
    for index, chunk in enumerate(chunks):
        if chunk.ordinal != index:
            messages.append(
                f"{path}: chunk ordinal at position {index} is {chunk.ordinal}; "
                f"expected {index}"
            )
            return


def _append_partition_message(messages, path, chunks, line_count):
    expected = 1
    for chunk in chunks:
        if chunk.start_line != expected:
            messages.append(
                f"{path}: chunk lines {chunk.start_line}-{chunk.end_line} "
                f"do not continue the partition; expected start line {expected}"
            )
            return
        expected = chunk.end_line + 1
    if chunks[-1].end_line != line_count:
        messages.append(
            f"{path}: partition ends at line {chunks[-1].end_line}; "
            f"expected line {line_count}"
        )


def _append_text_span_messages(messages, path, chunks):
    for chunk in chunks:
        expected = chunk.end_line - chunk.start_line + 1
        found = len(chunk.source_text.split("\n"))
        if found != expected:
            messages.append(
                f"{path}: chunk lines {chunk.start_line}-{chunk.end_line} "
                f"span {found} text lines; expected {expected}"
            )


def _digest_messages(path, chunks, digest, line_count):
    joined = "\n".join(chunk.source_text for chunk in chunks)
    plain = chunk_source_sha256(joined)
    trailed = chunk_source_sha256(joined + "\n")
    if digest == plain and digest != trailed:
        source = joined
    elif digest == trailed and digest != plain:
        source = joined + "\n"
    else:
        return [f"{path}: reconstructed source does not match source_sha256"]
    found = len(normalized_source_lines(source))
    if found != line_count:
        unit = "line" if found == 1 else "lines"
        return [
            f"{path}: reconstructed source has {found} {unit}; "
            f"coverage line_count is {line_count}"
        ]
    return []


def _region_sequence(regions):
    if (
        isinstance(regions, (str, bytes))
        or isinstance(regions, Mapping)
        or not isinstance(regions, Sequence)
    ):
        return None
    return regions


def _append_region_messages(messages, path, file_coverage, chunks, line_count):
    regions = _region_sequence(file_coverage.regions)
    if regions is None:
        messages.append(f"{path}: regions must be a sequence of SourceRegion")
        return
    if len(regions) == 0 and line_count is not None and line_count > 0:
        messages.append(
            f"{path}: expected coverage regions covering lines 1-{line_count}"
        )
        return
    geometric = []
    for index, region in enumerate(regions):
        if type(region) is not SourceRegion:
            messages.append(f"{path}: regions[{index}] must be a SourceRegion")
            continue
        if not _region_coordinates_ok(messages, path, index, region, line_count):
            continue
        if _different_path(region.file_path, path):
            messages.append(
                f"{path}: region lines {region.start_line}-{region.end_line} "
                f"belong to {region.file_path}"
            )
            continue
        geometric.append(region)
        if region.kind != "chunk" and region.kind != "gap":
            messages.append(
                f"{path}: region lines {region.start_line}-{region.end_line} "
                "kind must be \"chunk\" or \"gap\""
            )
    _append_overlap_messages(messages, path, geometric)
    usable = [
        region
        for region in geometric
        if region.kind == "chunk" or region.kind == "gap"
    ]
    _append_definition_messages(messages, path, usable)
    _append_containment_messages(messages, path, usable, chunks)


def _region_coordinates_ok(messages, path, index, region, line_count):
    start = region.start_line
    end = region.end_line
    start_ok = type(start) is int and start >= 1
    end_is_int = type(end) is int
    if not start_ok:
        messages.append(
            f"{path}: region[{index}] start_line must be an integer "
            "greater than or equal to 1"
        )
    if not end_is_int:
        messages.append(
            f"{path}: region[{index}] end_line must be an integer "
            "greater than or equal to start_line"
        )
    elif start_ok and end < start:
        messages.append(
            f"{path}: region lines {start}-{end} end_line must be "
            "greater than or equal to start_line"
        )
    if not start_ok or not end_is_int or end < start:
        return False
    if line_count is not None and end > line_count:
        messages.append(
            f"{path}: region lines {start}-{end} are outside "
            f"line_count {line_count}"
        )
        return False
    return True


def _different_path(region_path, path):
    try:
        return region_path != path
    except TypeError:
        return True


def _append_overlap_messages(messages, path, regions):
    """Report overlapping pairs in input order.

    A copy sorted by start line is swept from left to right. The active
    set holds regions that still reach the current start, keyed by end
    line. Each discovered pair is emitted later in the original nested
    order, so the messages stay stable.
    """
    if len(regions) < 2:
        return
    ordered = sorted(
        range(len(regions)),
        key=lambda index: (
            regions[index].start_line,
            regions[index].end_line,
            index,
        ),
    )
    active = []
    pairs = []
    for index in ordered:
        start = regions[index].start_line
        while active and active[0][0] < start:
            heapq.heappop(active)
        for _end, other in active:
            if other < index:
                pairs.append((other, index))
            else:
                pairs.append((index, other))
        heapq.heappush(active, (regions[index].end_line, index))
    pairs.sort()
    for left, right in pairs:
        earlier = regions[left]
        later = regions[right]
        messages.append(
            f"{path}: region lines {earlier.start_line}-{earlier.end_line} "
            f"overlap region lines {later.start_line}-{later.end_line}"
        )


def _append_definition_messages(messages, path, regions):
    groups = {}
    for region in regions:
        if region.kind != "chunk":
            continue
        key = region.definition_key
        if key is None:
            messages.append(
                f"{path}: chunk region lines {region.start_line}-{region.end_line} "
                "is missing definition_key"
            )
            continue
        try:
            found = key in groups
        except TypeError:
            messages.append(f"{path}: definition_key must be hashable")
            continue
        if not found:
            groups[key] = region.symbol_node_id
            continue
        try:
            same = groups[key] == region.symbol_node_id
        except TypeError:
            same = False
        if same:
            continue
        messages.append(
            f"{path}: symbol_node_id differs within one definition {key!r}: "
            f"{groups[key]!r} and {region.symbol_node_id!r}"
        )


def _append_containment_messages(messages, path, regions, chunks):
    if not chunks:
        return
    matches_by_chunk = _regions_containing_chunks(regions, chunks)
    for chunk, matches in zip(chunks, matches_by_chunk):
        span = f"{chunk.start_line}-{chunk.end_line}"
        if len(matches) == 0:
            messages.append(
                f"{path}: chunk lines {span} is not contained in one coverage region"
            )
            continue
        if len(matches) > 1:
            messages.append(
                f"{path}: chunk lines {span} is contained in more than one coverage region"
            )
            continue
        region = matches[0]
        if region.kind == "gap":
            if chunk.symbol_node_id is not None:
                messages.append(
                    f"{path}: gap chunk lines {span} has a symbol_node_id"
                )
            continue
        try:
            same = chunk.symbol_node_id == region.symbol_node_id
        except TypeError:
            same = False
        if same:
            continue
        messages.append(
            f"{path}: chunk lines {span} symbol_node_id does not match its definition"
        )


def _regions_containing_chunks(regions, chunks):
    """Return the regions that contain each chunk, in chunk order.

    ``regions`` is copied and sorted by start line. Disjoint regions use one
    forward pointer. Overlapping regions keep an active sweep set so a chunk
    inside several regions is still reported.
    """
    if not regions:
        return [() for _chunk in chunks]
    ordered = sorted(regions, key=lambda region: (region.start_line, region.end_line))
    if _sorted_regions_are_disjoint(ordered):
        return _containment_by_pointer(ordered, chunks)
    return _containment_by_active_set(ordered, chunks)


def _sorted_regions_are_disjoint(ordered):
    for earlier, later in zip(ordered, ordered[1:]):
        if earlier.end_line >= later.start_line:
            return False
    return True


def _containment_by_pointer(ordered, chunks):
    found = [() for _chunk in chunks]
    chunk_order = sorted(
        range(len(chunks)),
        key=lambda index: (chunks[index].start_line, index),
    )
    pointer = 0
    last = len(ordered)
    for index in chunk_order:
        chunk = chunks[index]
        start = chunk.start_line
        while pointer < last and ordered[pointer].end_line < start:
            pointer += 1
        if pointer == last:
            continue
        region = ordered[pointer]
        if region.start_line <= start and chunk.end_line <= region.end_line:
            found[index] = (region,)
    return found


def _containment_by_active_set(ordered, chunks):
    found = [() for _chunk in chunks]
    chunk_order = sorted(
        range(len(chunks)),
        key=lambda index: (chunks[index].start_line, chunks[index].end_line, index),
    )
    active = []
    tie = 0
    region_index = 0
    total = len(ordered)
    for index in chunk_order:
        chunk = chunks[index]
        start = chunk.start_line
        while region_index < total and ordered[region_index].start_line <= start:
            region = ordered[region_index]
            heapq.heappush(active, (region.end_line, tie, region))
            tie += 1
            region_index += 1
        while active and active[0][0] < start:
            heapq.heappop(active)
        matches = tuple(item[2] for item in active if item[0] >= chunk.end_line)
        found[index] = matches
    return found
