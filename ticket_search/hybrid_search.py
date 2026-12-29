from ticket_search.keyword_search import keyword_search
from ticket_search.semantic_search import semantic_search


def reciprocal_rank_fusion(*ranked_lists, rrf_k=60, limit=5):
    """Fuse ranked result lists using reciprocal rank fusion."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")
    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    fused = {}
    score_fields = {"similarity", "score", "score_type", "rrf_score"}

    for ranked_list in ranked_lists:
        seen_ids = set()
        for rank, result in enumerate(ranked_list, start=1):
            ticket_id = str(result["id"])
            if ticket_id in seen_ids:
                continue
            seen_ids.add(ticket_id)

            if ticket_id not in fused:
                fused[ticket_id] = {
                    key: value
                    for key, value in result.items()
                    if key not in score_fields
                }
                fused[ticket_id]["id"] = ticket_id
                fused[ticket_id]["rrf_score"] = 0.0

            fused[ticket_id]["rrf_score"] += 1 / (rrf_k + rank)

    return sorted(
        fused.values(), key=lambda result: result["rrf_score"], reverse=True
    )[:limit]


def hybrid_search(query, k=5, rrf_k=60, candidate_k=20):
    """Return tickets ranked by fused semantic and BM25 search results."""
    if k <= 0 or candidate_k <= 0:
        raise ValueError("k and candidate_k must be greater than zero.")

    candidate_count = max(k, candidate_k)
    semantic_results = semantic_search(query, candidate_count)
    keyword_results = keyword_search(query, candidate_count)
    return reciprocal_rank_fusion(
        semantic_results, keyword_results, rrf_k=rrf_k, limit=k
    )
