from pathlib import Path

import pytest

from retail_ops_agents.evaluation.retrieval_benchmark import (
    MODES,
    BenchmarkResults,
    ChunkRef,
    RetrievalQuery,
    load_queries,
    recall,
    reciprocal_rank,
    render_markdown,
    run_benchmark,
)
from retail_ops_agents.retrieval.policy_chunks import PolicyChunk, load_policy_chunks

A = ChunkRef(source="a.md", section="One")
B = ChunkRef(source="b.md", section="Two")
C = ChunkRef(source="c.md", section="Three")
CHUNKS = [PolicyChunk(source=ref.source, section=ref.section, text="") for ref in (A, B, C)]


def chunk(ref: ChunkRef) -> PolicyChunk:
    return PolicyChunk(source=ref.source, section=ref.section, text="")


def test_reciprocal_rank_uses_the_first_relevant_position() -> None:
    """REQ-22: MRR credits 1/rank of the first relevant chunk and 0 for a miss."""
    assert reciprocal_rank([A, B, C], [B, C]) == 0.5
    assert reciprocal_rank([A, B], [C]) == 0.0


def test_recall_counts_each_relevant_chunk_once() -> None:
    """REQ-22: recall is the share of labelled chunks retrieved."""
    assert recall([A, C], [A, B]) == 0.5
    assert recall([A, A], [A]) == 1.0


def test_benchmark_scores_each_mode_from_its_own_ranking() -> None:
    """REQ-22: modes are scored separately, overall and per query kind."""
    queries = [
        RetrievalQuery(id="K1", kind="keyword", query="k", relevant=[A]),
        RetrievalQuery(id="P1", kind="paraphrase", query="p", relevant=[B]),
    ]

    def search(query: str, k: int, alpha: float) -> list[PolicyChunk]:
        # Alpha 1 finds the paraphrase target first; alpha 0.5 finds the keyword target first.
        order = [B, A, C] if alpha == 1.0 else [A, C, B]
        return [chunk(ref) for ref in order[:k]]

    runs = run_benchmark(search, queries, {"vector": 1.0, "hybrid": 0.5}, k=2, repeats=3)

    vector, hybrid = runs["vector"], runs["hybrid"]
    assert (vector.overall.hit_at_1, vector.overall.mrr) == (0.5, 0.75)
    assert (hybrid.overall.hit_at_1, hybrid.overall.recall_at_k) == (0.5, 0.5)
    assert vector.by_kind["keyword"].mrr == 0.5
    assert hybrid.by_kind["paraphrase"].recall_at_k == 0.0
    assert all(len(result.latency_ms) == 3 for result in hybrid.queries)


def test_query_set_labels_must_name_real_chunks(tmp_path: Path) -> None:
    """REQ-22: a typo in a label fails loading instead of scoring as a miss."""
    path = tmp_path / "queries.yaml"
    path.write_text(
        "- {id: Q1, kind: keyword, query: q, relevant: [{source: a.md, section: Onee}]}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Q1: labels name no chunk"):
        load_queries(path, CHUNKS)


def test_shipped_query_set_is_balanced_and_matches_the_policy_corpus() -> None:
    """REQ-22: every label in data/retrieval_queries.yaml names a policy section."""
    chunks = load_policy_chunks(Path("data/policies"))

    queries = load_queries(Path("data/retrieval_queries.yaml"), chunks)

    kinds = [query.kind for query in queries]
    assert (kinds.count("keyword"), kinds.count("paraphrase")) == (20, 20)


def test_report_lists_every_mode_with_its_alpha() -> None:
    """REQ-22: the Markdown report names each mode and the alpha it ran with."""
    queries = [RetrievalQuery(id="K1", kind="keyword", query="k", relevant=[A])]
    runs = run_benchmark(
        lambda query, k, alpha: [chunk(B), chunk(A)], queries, MODES, k=2, repeats=1
    )
    results = BenchmarkResults(
        generated_at="2026-11-18T00:00:00+00:00",
        embedding_model="test-model",
        chunk_count=3,
        query_count=1,
        k=2,
        repeats=1,
        modes=runs,
    )

    report = render_markdown(results)

    assert "| Metric | vector (alpha 1.0) | hybrid (alpha 0.5) | bm25 (alpha 0.0) |" in report
    assert "| Hit@1 | 0.000 | 0.000 | 0.000 |" in report
    assert "- vector K1: top hit b.md / Two" in report
