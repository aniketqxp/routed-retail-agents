from pathlib import Path

import chromadb

from retail_ops_agents.retrieval.policy_chunks import PolicyChunk

COLLECTION_NAME = "policies"


class PolicyIndex:
    """Chroma collection of policy chunks embedded with a local model."""

    def __init__(self, chroma_path: Path, embedding_model: str) -> None:
        self._client = chromadb.PersistentClient(path=str(chroma_path))
        # Imported here because it loads torch, which costs seconds and several hundred
        # megabytes that processes importing this module without an index should not pay.
        from sentence_transformers import SentenceTransformer

        self._encoder = SentenceTransformer(embedding_model)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._encoder.encode(texts, normalize_embeddings=True)
        return [[float(value) for value in vector] for vector in vectors]

    def rebuild(self, chunks: list[PolicyChunk]) -> None:
        """Replace the collection contents with the given chunks."""
        if COLLECTION_NAME in {collection.name for collection in self._client.list_collections()}:
            self._client.delete_collection(COLLECTION_NAME)
        # Embeddings are always supplied explicitly, so Chroma must not load its own model.
        collection = self._client.create_collection(
            COLLECTION_NAME,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        collection.add(
            ids=[f"{chunk.source}#{index}" for index, chunk in enumerate(chunks)],
            documents=[chunk.text for chunk in chunks],
            metadatas=[{"source": chunk.source, "section": chunk.section} for chunk in chunks],
            embeddings=self._embed([chunk.text for chunk in chunks]),  # type: ignore[arg-type]
        )

    def search(self, query: str, k: int) -> list[PolicyChunk]:
        """Return the k chunks nearest to the query, best first."""
        collection = self._client.get_collection(COLLECTION_NAME, embedding_function=None)
        result = collection.query(
            query_embeddings=self._embed([query]),  # type: ignore[arg-type]
            n_results=k,
            include=["documents", "metadatas"],
        )
        documents = (result["documents"] or [[]])[0]
        metadatas = (result["metadatas"] or [[]])[0]
        return [
            PolicyChunk(source=str(meta["source"]), section=str(meta["section"]), text=document)
            for document, meta in zip(documents, metadatas, strict=True)
        ]
