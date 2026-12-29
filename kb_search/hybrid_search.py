from functools import lru_cache

from langchain_core.documents import Document

from kb_search.keyword_search import keyword_search
from kb_search.semantic_search import get_collection, semantic_search


@lru_cache(maxsize=1)
def validate_index():
    document_count = get_collection().count()
    if document_count == 0:
        raise ValueError(
            "The Chroma KB collection is empty. "
            "Run python -m kb_search.build_kb_index before retrieval."
        )
    return document_count


def reciprocal_rank_fusion(*ranked_lists, rrf_k=60, limit=5):
    """Fuse ranked document lists using reciprocal rank fusion."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")
    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    fused = {}
    documents = {}
    for ranked_list in ranked_lists:
        seen_ids = set()
        for rank, document in enumerate(ranked_list, start=1):
            if document.id is None:
                raise ValueError("Every retrieval result must have a stable document ID.")
            if document.id in seen_ids:
                continue
            seen_ids.add(document.id)

            documents[document.id] = document
            fused[document.id] = fused.get(document.id, 0.0) + 1 / (rrf_k + rank)

    results = []
    for document_id, score in sorted(
        fused.items(), key=lambda item: item[1], reverse=True
    )[:limit]:
        document = documents[document_id]
        results.append(
            Document(
                id=document.id,
                page_content=document.page_content,
                metadata={**document.metadata, "rrf_score": score},
            )
        )
    return results


def hybrid_search(query, k=5, rrf_k=60, candidate_k=20):
    """Return KB chunks ranked by fused semantic and BM25 search."""
    if not query.strip():
        raise ValueError("query must not be empty.")
    if k <= 0 or candidate_k <= 0:
        raise ValueError("k and candidate_k must be greater than zero.")

    document_count = validate_index()
    candidate_count = min(candidate_k, document_count)
    semantic_results = semantic_search(query, candidate_count)
    keyword_results = keyword_search(query, candidate_count)
    return reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        rrf_k=rrf_k,
        limit=k,
    )
