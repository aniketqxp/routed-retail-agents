"""Chunk the policy documents and rebuild the Weaviate collection."""

import logging

from retail_ops_agents.config import get_settings
from retail_ops_agents.retrieval.policy_chunks import load_policy_chunks
from retail_ops_agents.retrieval.policy_index import COLLECTION_NAME, PolicyIndex, connect_weaviate

logger = logging.getLogger(__name__)


def ingest() -> None:
    settings = get_settings()
    chunks = load_policy_chunks(settings.data_dir / "policies")
    with connect_weaviate(settings) as client:
        PolicyIndex(client, settings.embedding_model, settings.retrieval_alpha).rebuild(chunks)
    logger.info(
        "indexed %d policy chunks into Weaviate collection %s", len(chunks), COLLECTION_NAME
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest()
