"""Chunk the policy documents and rebuild the Chroma collection."""

import logging

from retail_ops_agents.config import get_settings
from retail_ops_agents.retrieval.policy_chunks import load_policy_chunks
from retail_ops_agents.retrieval.policy_index import PolicyIndex

logger = logging.getLogger(__name__)


def ingest() -> None:
    settings = get_settings()
    chunks = load_policy_chunks(settings.data_dir / "policies")
    PolicyIndex(settings.chroma_path, settings.embedding_model).rebuild(chunks)
    logger.info("indexed %d policy chunks into %s", len(chunks), settings.chroma_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest()
