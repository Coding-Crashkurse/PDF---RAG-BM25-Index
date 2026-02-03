"""ChromaDB vector store - embed and query document chunks."""

from __future__ import annotations

from typing import Any

import chromadb
from openai import OpenAI

from config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, OPENAI_API_KEY
from chunker import Chunk


def _get_client() -> chromadb.ClientAPI:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_or_create_collection() -> chromadb.Collection:
    client = _get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _embed(texts: list[str], client: OpenAI | None = None) -> list[list[float]]:
    """Get embeddings from OpenAI."""
    if client is None:
        client = OpenAI(api_key=OPENAI_API_KEY)

    all_embeddings: list[list[float]] = []
    batch_size = 512

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        all_embeddings.extend([d.embedding for d in response.data])

    return all_embeddings


def add_chunks(
    collection: chromadb.Collection,
    chunks: list[Chunk],
    client: OpenAI | None = None,
) -> None:
    """Embed and upsert chunks into ChromaDB."""
    if not chunks:
        return

    if client is None:
        client = OpenAI(api_key=OPENAI_API_KEY)

    texts = [c.text for c in chunks]
    ids = [c.chunk_id for c in chunks]
    metadatas: list[dict[str, Any]] = []
    for c in chunks:
        meta = {k: str(v) for k, v in c.metadata.items()}
        metadatas.append(meta)

    embeddings = _embed(texts, client=client)

    batch_size = 5000
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            documents=texts[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )


def query_vectors(
    query: str,
    top_k: int = 10,
    client: OpenAI | None = None,
) -> list[dict[str, Any]]:
    """Query ChromaDB and return ranked results with scores."""
    if client is None:
        client = OpenAI(api_key=OPENAI_API_KEY)

    collection = get_or_create_collection()
    query_embedding = _embed([query], client=client)[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    items: list[dict[str, Any]] = []
    if results and results["ids"] and results["ids"][0]:
        for idx, doc_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][idx]  # type: ignore[index]
            similarity = 1 - distance

            items.append(
                {
                    "chunk_id": doc_id,
                    "text": results["documents"][0][idx],  # type: ignore[index]
                    "metadata": results["metadatas"][0][idx],  # type: ignore[index]
                    "score": similarity,
                }
            )

    return items
