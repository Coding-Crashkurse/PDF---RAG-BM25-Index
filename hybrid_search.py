"""Hybrid search - merge vector and BM25 results with Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from bm25_index import query_bm25
from config import BM25_WEIGHT, OPENAI_API_KEY, TOP_K, VECTOR_WEIGHT
from vector_store import query_vectors


def reciprocal_rank_fusion(
    *result_lists: list[dict[str, Any]],
    weights: list[float] | None = None,
    k: int = 60,
) -> list[dict[str, Any]]:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    RRF score for document d = sum(weight_i / (k + rank_i(d)))
    """
    if weights is None:
        weights = [1.0] * len(result_lists)

    fused_scores: dict[str, float] = {}
    doc_map: dict[str, dict[str, Any]] = {}

    for weight, results in zip(weights, result_lists):
        for rank, doc in enumerate(results, start=1):
            cid = doc["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + weight / (k + rank)
            if cid not in doc_map:
                doc_map[cid] = doc

    sorted_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)

    merged: list[dict[str, Any]] = []
    for cid in sorted_ids:
        item = dict(doc_map[cid])
        item["rrf_score"] = fused_scores[cid]
        merged.append(item)

    return merged


def hybrid_search(
    query: str,
    top_k: int = TOP_K,
    client: OpenAI | None = None,
) -> list[dict[str, Any]]:
    """Run vector search + BM25, merge with RRF, return top_k results."""
    if client is None:
        client = OpenAI(api_key=OPENAI_API_KEY)

    n_candidates = top_k * 3

    vector_results = query_vectors(query, top_k=n_candidates, client=client)
    bm25_results = query_bm25(query, top_k=n_candidates)

    merged = reciprocal_rank_fusion(
        vector_results,
        bm25_results,
        weights=[VECTOR_WEIGHT, BM25_WEIGHT],
    )

    return merged[:top_k]
