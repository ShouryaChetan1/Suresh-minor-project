"""Build one retrieval context and answer repeated queries from it.

The repository is inspected with source retained. Symbol, graph, coverage,
and chunk records follow the same calls as ``build_chunk_report``.
Coverage is kept only long enough to validate the chunk report. Later
queries embed the query string and reuse the stored indexes.
"""
from Codepilot import (
    IngestionSkip,
    build_repository_graph,
    build_symbol_index,
    inspect_repository,
)
from chunks import (
    ChunkBuildFailure,
    ChunkValidationError,
    split_oversized_chunks,
    validate_chunk_report,
)
from coverage import build_coverage
from embeddings import EmbeddingIndex, embed_documents, validate_embedding_index
from retrieval import RetrievalIndex, build_retrieval_index, validate_retrieval_index
from vector_search import search


class RetrievalOrchestrationError(ValueError):
    """A built index failed its validator.

    ``stage`` is ``"chunks"``, ``"retrieval"``, or ``"embeddings"``.
    ``messages`` is the validator tuple, in that order.
    """

    def __init__(self, stage, messages):
        self.stage = stage
        self.messages = tuple(messages)
        detail = "; ".join(self.messages)
        super().__init__(f"{self.stage}: {detail}")


class RetrievalContext:
    """One repository prepared for repeated queries.

    ``documents`` and ``embeddings`` are the sealed indexes. ``model`` is
    the object that embedded those documents. ``failures`` is the chunk
    report's failure tuple. ``skipped`` is the inspection skip tuple.
    """

    schema_version = 1
    __slots__ = (
        "root",
        "documents",
        "embeddings",
        "model",
        "failures",
        "skipped",
        "inspection_complete",
        "chunk_complete",
        "truncated",
        "truncation_reason",
        "_sealed",
    )

    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError(f"cannot reassign {name}")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        root,
        documents,
        embeddings,
        model,
        failures,
        skipped,
        inspection_complete,
        chunk_complete,
        truncated,
        truncation_reason,
    ):
        if type(root) is not str:
            raise TypeError("root must be a string")
        if type(documents) is not RetrievalIndex:
            raise TypeError("documents must be a RetrievalIndex")
        if type(embeddings) is not EmbeddingIndex:
            raise TypeError("embeddings must be an EmbeddingIndex")
        if type(failures) is not tuple:
            raise TypeError("failures must be a tuple of ChunkBuildFailure")
        for item in failures:
            if type(item) is not ChunkBuildFailure:
                raise TypeError("failures element must be a ChunkBuildFailure")
        if type(skipped) is not tuple:
            raise TypeError("skipped must be a tuple of IngestionSkip")
        for item in skipped:
            if type(item) is not IngestionSkip:
                raise TypeError("skipped element must be an IngestionSkip")
        if type(inspection_complete) is not bool:
            raise TypeError("inspection_complete must be a bool")
        if type(chunk_complete) is not bool:
            raise TypeError("chunk_complete must be a bool")
        if type(truncated) is not bool:
            raise TypeError("truncated must be a bool")
        if truncation_reason is not None and type(truncation_reason) is not str:
            raise TypeError("truncation_reason must be a string or None")
        self.root = root
        self.documents = documents
        self.embeddings = embeddings
        self.model = model
        self.failures = failures
        self.skipped = skipped
        self.inspection_complete = inspection_complete
        self.chunk_complete = chunk_complete
        self.truncated = truncated
        self.truncation_reason = truncation_reason
        self._sealed = True

    def __eq__(self, other):
        if type(other) is not RetrievalContext:
            return NotImplemented
        return (
            self.root == other.root
            and self.documents == other.documents
            and self.embeddings == other.embeddings
            and self.failures == other.failures
            and self.skipped == other.skipped
            and self.inspection_complete == other.inspection_complete
            and self.chunk_complete == other.chunk_complete
            and self.truncated == other.truncated
            and self.truncation_reason == other.truncation_reason
            and self.model.model_name == other.model.model_name
            and self.model.dimension == other.model.dimension
        )

    __hash__ = None


def _require_max_chunk_lines(max_chunk_lines):
    if type(max_chunk_lines) is not int:
        raise TypeError("max_chunk_lines must be an integer")
    if max_chunk_lines < 1:
        raise ChunkValidationError(
            "max_chunk_lines must be an integer greater than or equal to 1"
        )


def _raise_if_messages(stage, messages):
    if messages:
        raise RetrievalOrchestrationError(stage, messages)


def build_retrieval_context(
    repo_path,
    *,
    model,
    limits=None,
    max_chunk_lines=100,
    batch_size=32,
):
    """Return a context for repeated queries over ``repo_path``.

    Source is retained. A non-empty validator report raises
    ``RetrievalOrchestrationError`` and no context is returned. Chunk
    failures for individual files stay on the context.
    """
    _require_max_chunk_lines(max_chunk_lines)
    report = inspect_repository(repo_path, limits=limits, retain_source=True)
    symbols = build_symbol_index(report.results)
    graph = build_repository_graph(
        report.results,
        symbols,
        repository_root=report.root,
    )
    coverage = build_coverage(report, graph)
    chunk_report = split_oversized_chunks(
        coverage,
        max_chunk_lines=max_chunk_lines,
    )
    _raise_if_messages("chunks", validate_chunk_report(coverage, chunk_report))
    documents = build_retrieval_index(chunk_report.index)
    _raise_if_messages(
        "retrieval",
        validate_retrieval_index(chunk_report.index, documents),
    )
    embeddings = embed_documents(documents, model=model, batch_size=batch_size)
    _raise_if_messages(
        "embeddings",
        validate_embedding_index(documents, embeddings),
    )
    return RetrievalContext(
        report.root,
        documents,
        embeddings,
        model,
        chunk_report.failures,
        report.skipped,
        report.complete,
        chunk_report.complete,
        report.truncated,
        report.truncation_reason,
    )


def search_context(context, query, *, top_k):
    """Return up to ``top_k`` documents for ``query``.

    The stored indexes are read and left unchanged. The query string is
    embedded with the context's model. Repository documents are not
    embedded again.
    """
    if type(context) is not RetrievalContext:
        raise TypeError("context must be a RetrievalContext")
    return search(
        context.documents,
        context.embeddings,
        query,
        model=context.model,
        top_k=top_k,
    )
