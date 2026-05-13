"""Hybrid fusion strategies for combining text and image search results."""

import numpy as np


def reciprocal_rank_fusion(text_results: dict[str, float],
                           image_results: dict[str, float],
                           k: int = 60) -> list[tuple[str, float]]:
    """RRF: score = sum(1 / (k + rank_i)) across modalities.

    Args:
        text_results: {chunk_id: L2_distance} from text search.
        image_results: {chunk_id: L2_distance} from image search.
        k: RRF constant (default 60, as in the original paper).

    Returns:
        List of (chunk_id, fused_score) sorted descending by score.
    """
    text_ranked = sorted(text_results.items(), key=lambda x: x[1])
    image_ranked = sorted(image_results.items(), key=lambda x: x[1])

    scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(text_ranked, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    for rank, (cid, _) in enumerate(image_ranked, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def weighted_score_fusion(text_results: dict[str, float],
                          image_results: dict[str, float],
                          text_weight: float = 0.5) -> list[tuple[str, float]]:
    """Weighted fusion: normalize distances, then weighted sum.

    Lower distance = better, so we convert to similarity scores first.
    """
    image_weight = 1.0 - text_weight
    all_ids = set(text_results) | set(image_results)

    # Convert L2 distances to similarities: exp(-dist) normalizes to (0, 1]
    fused: dict[str, float] = {}
    for cid in all_ids:
        t_sim = np.exp(-text_results.get(cid, 1e6))
        i_sim = np.exp(-image_results.get(cid, 1e6))
        t_contrib = t_sim if cid in text_results else 0.0
        i_contrib = i_sim if cid in image_results else 0.0
        fused[cid] = text_weight * t_contrib + image_weight * i_contrib

    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def rerank_exact(query_vec: np.ndarray,
                 candidate_vecs: np.ndarray,
                 candidate_ids: list[str],
                 top_k: int) -> tuple[list[str], list[float]]:
    """Exact L2-distance reranking of candidates using raw vectors."""
    if len(candidate_vecs) == 0:
        return [], []

    diff = candidate_vecs - query_vec
    distances = np.linalg.norm(diff, axis=1)
    order = np.argsort(distances)
    keep = order[:top_k]

    return ([candidate_ids[i] for i in keep],
            [float(distances[i]) for i in keep])
