from typing import Any

import weaviate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_weaviate import WeaviateVectorStore
from weaviate import WeaviateClient
from weaviate.util import generate_uuid5

from retail_ops_agents.config import Settings
from retail_ops_agents.retrieval.policy_chunks import PolicyChunk

COLLECTION_NAME = "PolicyChunk"
TEXT_KEY = "text"
VECTOR_ONLY_ALPHA = 1.0

# Vectors come from the application. Source and section are exact labels, so they are
# tokenized as whole fields and kept out of the BM25 side of hybrid search.
SCHEMA: dict[str, Any] = {
    "class": COLLECTION_NAME,
    "vectorizer": "none",
    "vectorIndexConfig": {"distance": "cosine"},
    "properties": [
        {"name": TEXT_KEY, "dataType": ["text"]},
        {"name": "source", "dataType": ["text"], "tokenization": "field"},
        {"name": "section", "dataType": ["text"], "tokenization": "field"},
    ],
}


def connect_weaviate(settings: Settings) -> WeaviateClient:
    """Open a client to the configured Weaviate instance; the caller closes it."""
    return weaviate.connect_to_local(
        host=settings.weaviate_host,
        port=settings.weaviate_http_port,
        grpc_port=settings.weaviate_grpc_port,
    )


class PolicyIndex:
    """Weaviate collection of policy chunks, queried through LangChain's vector store."""

    def __init__(self, client: WeaviateClient, embedding_model: str, alpha: float) -> None:
        self._client = client
        self._alpha = alpha
        self._embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model, encode_kwargs={"normalize_embeddings": True}
        )
        self._store = self._open_store()

    def _open_store(self) -> WeaviateVectorStore:
        # The store creates the collection from SCHEMA when it does not exist yet.
        return WeaviateVectorStore(
            client=self._client,
            index_name=COLLECTION_NAME,
            text_key=TEXT_KEY,
            embedding=self._embeddings,
            schema=SCHEMA,
        )

    def rebuild(self, chunks: list[PolicyChunk]) -> None:
        """Replace the collection contents with the given chunks."""
        self._client.collections.delete(COLLECTION_NAME)
        self._store = self._open_store()
        self._store.add_texts(
            [chunk.text for chunk in chunks],
            metadatas=[{"source": chunk.source, "section": chunk.section} for chunk in chunks],
            uuids=[generate_uuid5(f"{chunk.source}#{chunk.section}") for chunk in chunks],
        )

    def search(self, query: str, k: int, alpha: float | None = None) -> list[PolicyChunk]:
        """Return the k best chunks; alpha 1 ranks by vector only, 0 by BM25 only."""
        # similarity_search always issues a Weaviate hybrid query; alpha sets the blend.
        documents = self._store.similarity_search(
            query,
            k=k,
            alpha=self._alpha if alpha is None else alpha,
            query_properties=[TEXT_KEY],
        )
        return [
            PolicyChunk(
                source=str(document.metadata["source"]),
                section=str(document.metadata["section"]),
                text=document.page_content,
            )
            for document in documents
        ]
