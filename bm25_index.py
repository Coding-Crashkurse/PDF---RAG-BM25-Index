"""BM25 keyword index - build, persist, and query."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from chunker import Chunk

_SPLIT_RE = re.compile(r"\W+")
_STOP_WORDS = frozenset(
    "the a an and or but in on at with from to for is are was has have will be "
    "not also as it he she they this that of".split()
)


def _tokenize(text: str) -> list[str]:
    tokens = _SPLIT_RE.split(text.lower())
    return [t for t in tokens if t and t not in _STOP_WORDS]


def build_and_save_index(chunks: list[Chunk], path: Path) -> None:
    """Build a BM25 index from chunks and save metadata to disk."""
    data = {
        "chunk_ids": [c.chunk_id for c in chunks],
        "texts": [c.text for c in chunks],
        "metadatas": [c.metadata for c in chunks],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_index(path: Path) -> tuple[BM25Okapi, list[dict[str, Any]]]:
    """Load stored chunks and build an in-memory BM25 index."""
    data = json.loads(path.read_text(encoding="utf-8"))

    corpus_tokens = [_tokenize(t) for t in data["texts"]]
    bm25 = BM25Okapi(corpus_tokens)

    docs = []
    for idx in range(len(data["chunk_ids"])):
        docs.append(
            {
                "chunk_id": data["chunk_ids"][idx],
                "text": data["texts"][idx],
                "metadata": data["metadatas"][idx],
            }
        )

    return bm25, docs


_CACHE: dict[str, tuple[BM25Okapi, list[dict[str, Any]]]] = {}


def query_bm25(
    query: str,
    top_k: int = 10,
    index_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Score all chunks with BM25 and return top_k."""
    from config import BM25_PATH

    path = index_path or BM25_PATH
    cache_key = str(path)

    if cache_key not in _CACHE:
        _CACHE[cache_key] = _load_index(path)

    bm25, docs = _CACHE[cache_key]
    tokens = _tokenize(query)

    if not tokens:
        return []

    scores = bm25.get_scores(tokens)

    max_score = float(np.max(scores)) if np.max(scores) > 0 else 1.0
    normalized = scores / max_score

    ranked_indices = np.argsort(-normalized)[:top_k]

    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        if normalized[idx] <= 0:
            break
        item = dict(docs[int(idx)])
        item["score"] = float(normalized[idx])
        results.append(item)

    return results
