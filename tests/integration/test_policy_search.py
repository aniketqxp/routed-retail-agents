from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from retail_ops_agents.config import get_settings
from retail_ops_agents.retrieval.policy_chunks import load_policy_chunks

if TYPE_CHECKING:
    from weaviate import WeaviateClient

    from retail_ops_agents.retrieval.policy_index import PolicyIndex

pytestmark = pytest.mark.integration

QUERIES = [
    "return policy for opened electronics",
    "when can a store ask for emergency replenishment",
    "purchase limit during a supplier delay",
]


@pytest.fixture(scope="module")
def client() -> Iterator[WeaviateClient]:
    from retail_ops_agents.retrieval.policy_index import connect_weaviate

    with connect_weaviate(get_settings()) as weaviate_client:
        yield weaviate_client


@pytest.fixture(scope="module")
def index(client: WeaviateClient) -> PolicyIndex:
    # Imported here so collecting the unit suite does not load torch.
    from retail_ops_agents.retrieval.policy_index import PolicyIndex

    settings = get_settings()
    policy_index = PolicyIndex(client, settings.embedding_model, settings.retrieval_alpha)
    policy_index.rebuild(load_policy_chunks(Path("data/policies")))
    return policy_index


@pytest.mark.parametrize(
    ("query", "source", "section"),
    [
        (QUERIES[0], "returns-and-refunds.md", "Opened electronics"),
        (QUERIES[1], "inventory-and-replenishment.md", "Emergency replenishment"),
        (QUERIES[2], "supplier-delay-response.md", "Sole-source products"),
    ],
)
@pytest.mark.parametrize("alpha", [None, 1.0])
def test_search_ranks_the_governing_section_in_the_top_results(
    index: PolicyIndex, query: str, source: str, section: str, alpha: float | None
) -> None:
    """REQ-02: hybrid and vector-only retrieval surface the section that answers the question."""
    hits = index.search(query, k=4, alpha=alpha)

    assert (source, section) in {(hit.source, hit.section) for hit in hits}


@pytest.mark.parametrize("query", QUERIES)
def test_alpha_one_ranks_like_a_pure_vector_query(
    index: PolicyIndex, client: WeaviateClient, query: str
) -> None:
    """REQ-02, REQ-22: the vector-only mode equals Weaviate near_vector, not a BM25 blend."""
    from langchain_huggingface import HuggingFaceEmbeddings

    from retail_ops_agents.retrieval.policy_index import COLLECTION_NAME, VECTOR_ONLY_ALPHA

    embeddings = HuggingFaceEmbeddings(
        model_name=get_settings().embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
    raw = client.collections.get(COLLECTION_NAME).query.near_vector(
        embeddings.embed_query(query), limit=4
    )

    hits = index.search(query, k=4, alpha=VECTOR_ONLY_ALPHA)

    assert [(hit.source, hit.section) for hit in hits] == [
        (obj.properties["source"], obj.properties["section"]) for obj in raw.objects
    ]
