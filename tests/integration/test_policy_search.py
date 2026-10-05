from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from retail_ops_agents.config import get_settings
from retail_ops_agents.retrieval.policy_chunks import load_policy_chunks

if TYPE_CHECKING:
    from retail_ops_agents.retrieval.policy_index import PolicyIndex

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def index(tmp_path_factory: pytest.TempPathFactory) -> PolicyIndex:
    # Imported here so collecting the unit suite does not load torch.
    from retail_ops_agents.retrieval.policy_index import PolicyIndex

    policy_index = PolicyIndex(tmp_path_factory.mktemp("chroma"), get_settings().embedding_model)
    policy_index.rebuild(load_policy_chunks(Path("data/policies")))
    return policy_index


@pytest.mark.parametrize(
    ("query", "source", "section"),
    [
        ("return policy for opened electronics", "returns-and-refunds.md", "Opened electronics"),
        (
            "when can a store ask for emergency replenishment",
            "inventory-and-replenishment.md",
            "Emergency replenishment",
        ),
        (
            "purchase limit during a supplier delay",
            "supplier-delay-response.md",
            "Sole-source products",
        ),
    ],
)
def test_search_ranks_the_governing_section_in_the_top_results(
    index: PolicyIndex, query: str, source: str, section: str
) -> None:
    """REQ-02: retrieval surfaces the section that answers the question."""
    hits = index.search(query, k=4)

    assert (source, section) in {(hit.source, hit.section) for hit in hits}
