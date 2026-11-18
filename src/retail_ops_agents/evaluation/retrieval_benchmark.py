"""Compare vector-only, hybrid, and BM25 policy retrieval on a labelled query set."""

import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from retail_ops_agents.config import Settings, get_settings
from retail_ops_agents.observability.metrics import percentile
from retail_ops_agents.retrieval.policy_chunks import PolicyChunk, load_policy_chunks

logger = logging.getLogger(__name__)

QueryKind = Literal["keyword", "paraphrase"]
Search = Callable[[str, int, float], list[PolicyChunk]]

# Fixed before the first run. Picking alpha by its score on this same set would
# report a tuned number as if it were a held-out one.
MODES: dict[str, float] = {"vector": 1.0, "hybrid": 0.5, "bm25": 0.0}
RESULTS_JSON = "retrieval_benchmark.json"
RESULTS_MD = "retrieval_benchmark.md"


class ChunkRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: str
    section: str


class RetrievalQuery(BaseModel):
    id: str
    kind: QueryKind
    query: str
    relevant: list[ChunkRef] = Field(min_length=1)


class QueryResult(BaseModel):
    id: str
    kind: QueryKind
    ranked: list[ChunkRef]
    hit_at_1: bool
    recall: float
    reciprocal_rank: float
    latency_ms: list[float]


class Scores(BaseModel):
    queries: int
    hit_at_1: float
    recall_at_k: float
    mrr: float


class ModeRun(BaseModel):
    alpha: float
    overall: Scores
    by_kind: dict[str, Scores]
    latency_p50_ms: float
    latency_p95_ms: float
    queries: list[QueryResult]


class BenchmarkResults(BaseModel):
    generated_at: str
    embedding_model: str
    chunk_count: int
    query_count: int
    k: int
    repeats: int
    modes: dict[str, ModeRun]


def load_queries(path: Path, chunks: Sequence[PolicyChunk]) -> list[RetrievalQuery]:
    """Parse the query set; ids must be unique and every label must name a real chunk."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    queries = TypeAdapter(list[RetrievalQuery]).validate_python(raw)
    ids = [query.id for query in queries]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate query ids in {path}")
    known = {ChunkRef(source=chunk.source, section=chunk.section) for chunk in chunks}
    for query in queries:
        unknown = set(query.relevant) - known
        if unknown:
            raise ValueError(f"{query.id}: labels name no chunk: {sorted(map(str, unknown))}")
    return queries


def reciprocal_rank(ranked: Sequence[ChunkRef], relevant: Sequence[ChunkRef]) -> float:
    """1/rank of the first relevant result, 0.0 when none was retrieved."""
    for position, ref in enumerate(ranked, start=1):
        if ref in relevant:
            return 1.0 / position
    return 0.0


def recall(ranked: Sequence[ChunkRef], relevant: Sequence[ChunkRef]) -> float:
    """Share of the relevant chunks that appear anywhere in the ranked list."""
    return len(set(ranked) & set(relevant)) / len(set(relevant))


def score_query(
    query: RetrievalQuery, ranked: Sequence[ChunkRef], latency_ms: list[float]
) -> QueryResult:
    return QueryResult(
        id=query.id,
        kind=query.kind,
        ranked=list(ranked),
        hit_at_1=bool(ranked) and ranked[0] in query.relevant,
        recall=recall(ranked, query.relevant),
        reciprocal_rank=reciprocal_rank(ranked, query.relevant),
        latency_ms=latency_ms,
    )


def summarize(results: Sequence[QueryResult]) -> Scores:
    count = len(results)
    if not count:
        return Scores(queries=0, hit_at_1=0.0, recall_at_k=0.0, mrr=0.0)
    return Scores(
        queries=count,
        hit_at_1=sum(result.hit_at_1 for result in results) / count,
        recall_at_k=sum(result.recall for result in results) / count,
        mrr=sum(result.reciprocal_rank for result in results) / count,
    )


def mode_run(alpha: float, results: Sequence[QueryResult]) -> ModeRun:
    timings = [ms for result in results for ms in result.latency_ms]
    kinds = sorted({result.kind for result in results})
    return ModeRun(
        alpha=alpha,
        overall=summarize(results),
        by_kind={kind: summarize([r for r in results if r.kind == kind]) for kind in kinds},
        latency_p50_ms=percentile(timings, 0.50),
        latency_p95_ms=percentile(timings, 0.95),
        queries=list(results),
    )


def run_benchmark(
    search: Search,
    queries: Sequence[RetrievalQuery],
    modes: dict[str, float],
    k: int,
    repeats: int,
) -> dict[str, ModeRun]:
    """Run every query in every mode `repeats` times; rankings come from the last run."""
    # The first query pays for model and connection warm-up, which neither mode should carry.
    for alpha in modes.values():
        search(queries[0].query, k, alpha)

    per_mode: dict[str, list[QueryResult]] = {name: [] for name in modes}
    for query in queries:
        # Modes are interleaved per query so drift in machine load hits all of them alike.
        for name, alpha in modes.items():
            timings: list[float] = []
            hits: list[PolicyChunk] = []
            for _ in range(repeats):
                started = time.perf_counter()
                hits = search(query.query, k, alpha)
                timings.append(round((time.perf_counter() - started) * 1000, 2))
            ranked = [ChunkRef(source=hit.source, section=hit.section) for hit in hits]
            per_mode[name].append(score_query(query, ranked, timings))
    return {name: mode_run(modes[name], per_mode[name]) for name in modes}


def render_markdown(results: BenchmarkResults) -> str:
    modes = list(results.modes)
    header = "| Metric | " + " | ".join(f"{m} (alpha {results.modes[m].alpha})" for m in modes)
    lines = [
        "# Retrieval benchmark",
        "",
        f"Generated {results.generated_at}. {results.query_count} labelled queries over "
        f"{results.chunk_count} policy chunks, top {results.k}, embedding model "
        f"`{results.embedding_model}`, {results.repeats} timed runs per query and mode.",
        "",
        header + " |",
        "| --- | " + " | ".join("---:" for _ in modes) + " |",
    ]
    rows: list[tuple[str, Callable[[ModeRun], str]]] = [
        ("Hit@1", lambda run: f"{run.overall.hit_at_1:.3f}"),
        (f"Recall@{results.k}", lambda run: f"{run.overall.recall_at_k:.3f}"),
        (f"MRR@{results.k}", lambda run: f"{run.overall.mrr:.3f}"),
        ("p50 latency (ms)", lambda run: f"{run.latency_p50_ms:.1f}"),
        ("p95 latency (ms)", lambda run: f"{run.latency_p95_ms:.1f}"),
    ]
    lines += [
        f"| {label} | " + " | ".join(cell(results.modes[m]) for m in modes) + " |"
        for label, cell in rows
    ]

    kinds = sorted({kind for run in results.modes.values() for kind in run.by_kind})
    for kind in kinds:
        count = results.modes[modes[0]].by_kind[kind].queries
        lines += [
            "",
            f"## {kind} queries ({count})",
            "",
            "| Metric | " + " | ".join(modes) + " |",
            "| --- | " + " | ".join("---:" for _ in modes) + " |",
        ]
        for label, field in (("Hit@1", "hit_at_1"), ("Recall", "recall_at_k"), ("MRR", "mrr")):
            values = [f"{getattr(results.modes[m].by_kind[kind], field):.3f}" for m in modes]
            lines.append(f"| {label} | " + " | ".join(values) + " |")

    misses = [
        f"- {mode} {result.id}: top hit {result.ranked[0].source} / {result.ranked[0].section}"
        for mode in modes
        for result in results.modes[mode].queries
        if not result.hit_at_1 and result.ranked
    ]
    lines += ["", "## Queries without a relevant top hit", "", *misses, ""]
    lines += [
        "Latency is wall time for `PolicyIndex.search` from the host: query embedding on CPU",
        "plus one Weaviate hybrid query over gRPC. All modes embed the query.",
        "",
    ]
    return "\n".join(lines)


def write_results(results: BenchmarkResults, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / RESULTS_JSON).write_text(
        results.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (results_dir / RESULTS_MD).write_text(render_markdown(results), encoding="utf-8")


def benchmark(settings: Settings, repeats: int) -> BenchmarkResults:
    # Imported here because it loads torch, which the unit tests of this module avoid.
    from retail_ops_agents.retrieval.policy_index import PolicyIndex, connect_weaviate

    chunks = load_policy_chunks(settings.data_dir / "policies")
    queries = load_queries(settings.data_dir / "retrieval_queries.yaml", chunks)
    with connect_weaviate(settings) as client:
        index = PolicyIndex(client, settings.embedding_model, settings.retrieval_alpha)
        index.rebuild(chunks)
        modes = run_benchmark(index.search, queries, MODES, settings.retrieval_top_k, repeats)
    return BenchmarkResults(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        embedding_model=settings.embedding_model,
        chunk_count=len(chunks),
        query_count=len(queries),
        k=settings.retrieval_top_k,
        repeats=repeats,
        modes=modes,
    )


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    results = benchmark(settings, repeats=5)
    write_results(results, settings.results_dir)
    for name, run in results.modes.items():
        logger.info(
            "%s: hit@1 %.3f recall@%d %.3f mrr %.3f p50 %.1f ms",
            name,
            run.overall.hit_at_1,
            results.k,
            run.overall.recall_at_k,
            run.overall.mrr,
            run.latency_p50_ms,
        )


if __name__ == "__main__":
    main()
