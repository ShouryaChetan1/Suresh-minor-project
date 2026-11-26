"""Build a chunk report from one retained repository inspection.

The inspection is not repeated. Symbol, graph, and coverage records come
from the ``RepositoryReport`` already produced by ``inspect_repository``.
"""

from Codepilot import RepositoryReport, build_repository_graph, build_symbol_index
from chunks import ChunkBuildReport, ChunkValidationError, split_oversized_chunks
from coverage import build_coverage


def build_chunk_report(
    report: RepositoryReport,
    *,
    max_chunk_lines: int = 100,
) -> ChunkBuildReport:
    """Return split chunks for a retained ``RepositoryReport``.

    ``build_symbol_index``, ``build_repository_graph``, ``build_coverage``,
    and ``split_oversized_chunks`` run in that order. ``max_chunk_lines`` is
    forwarded unchanged. Builder exceptions propagate unchanged. The report's
    results and sources are not replaced.
    """
    if type(max_chunk_lines) is not int:
        raise TypeError("max_chunk_lines must be an integer")
    if max_chunk_lines < 1:
        raise ChunkValidationError(
            "max_chunk_lines must be an integer greater than or equal to 1"
        )
    if type(report) is not RepositoryReport:
        raise TypeError("report must be a RepositoryReport")
    symbols = build_symbol_index(report.results)
    graph = build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )
    coverage = build_coverage(report, graph)
    return split_oversized_chunks(coverage, max_chunk_lines=max_chunk_lines)
