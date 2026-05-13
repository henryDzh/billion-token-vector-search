"""Multi-stage search pipeline: coarse → fine → hybrid fusion."""

import time
import numpy as np

from server.config import TOP_K, OVER_SAMPLING, RRF_K
from server.index.shard_manager import ShardManager
from server.storage.db import MetadataDB
from server.embeddings.text_encoder import TextEncoder
from server.embeddings.image_encoder import ImageEncoder
from server.storage.models import SearchResult, SearchResponse
from server.search.fusion import reciprocal_rank_fusion, weighted_score_fusion


class SearchPipeline:
    def __init__(self, shard_manager: ShardManager, db: MetadataDB,
                 text_encoder: TextEncoder, image_encoder: ImageEncoder):
        self._sm = shard_manager
        self._db = db
        self._text_enc = text_encoder
        self._image_enc = image_encoder

    def search(self, query_text: str | None = None,
               query_image_path: str | None = None,
               top_k: int = TOP_K,
               mode: str = "text",
               text_weight: float = 0.5,
               nprobe: int = 16,
               use_hybrid_rerank: bool = True) -> SearchResponse:

        t0 = time.perf_counter()
        self._sm.ensure_all_trained()

        if mode == "text" and query_text:
            results = self._text_search(query_text, top_k, nprobe)
        elif mode == "image" and query_image_path:
            results = self._image_search(query_image_path, top_k, nprobe)
        elif mode == "hybrid" and query_text and query_image_path:
            results = self._hybrid_search(query_text, query_image_path,
                                          top_k, nprobe, text_weight,
                                          use_hybrid_rerank)
        elif mode == "hybrid" and query_text and not query_image_path:
            results = self._text_search(query_text, top_k, nprobe)
        elif mode == "hybrid" and query_image_path and not query_text:
            results = self._image_search(query_image_path, top_k, nprobe)
        else:
            return SearchResponse(results=[], elapsed_ms=0.0, mode=mode,
                                  total_searched=0)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        total = self._db.count_active()
        return SearchResponse(results=results, elapsed_ms=elapsed_ms,
                              mode=mode, total_searched=total)

    # ------------------------------------------------------------------
    # Text-only search
    # ------------------------------------------------------------------
    def _text_search(self, query: str, top_k: int, nprobe: int) -> list[SearchResult]:
        qv = self._text_enc.encode([query])[0]
        ids, scores = self._sm.search_all(qv, top_k * OVER_SAMPLING, nprobe, mode="text")

        results = self._to_results(ids, scores, top_k)
        return results[:top_k]

    # ------------------------------------------------------------------
    # Image-only search
    # ------------------------------------------------------------------
    def _image_search(self, image_path: str, top_k: int, nprobe: int) -> list[SearchResult]:
        qv = self._image_enc.encode([image_path])[0]
        ids, scores = self._sm.search_all(qv, top_k * OVER_SAMPLING, nprobe, mode="image")

        results = self._to_results(ids, scores, top_k)
        return results[:top_k]

    # ------------------------------------------------------------------
    # Hybrid search
    # ------------------------------------------------------------------
    def _hybrid_search(self, query_text: str, query_image_path: str,
                       top_k: int, nprobe: int, text_weight: float,
                       use_hybrid_rerank: bool) -> list[SearchResult]:

        t_qv = self._text_enc.encode([query_text])[0]
        i_qv = self._image_enc.encode([query_image_path])[0]

        fetch_k = top_k * OVER_SAMPLING

        t_ids, t_scores = self._sm.search_all(t_qv, fetch_k, nprobe, mode="text")
        i_ids, i_scores = self._sm.search_all(i_qv, fetch_k, nprobe, mode="image")

        t_dict = dict(zip(t_ids, t_scores))
        i_dict = dict(zip(i_ids, i_scores))

        if use_hybrid_rerank:
            fused = reciprocal_rank_fusion(t_dict, i_dict, k=RRF_K)
        else:
            fused = weighted_score_fusion(t_dict, i_dict, text_weight)

        keep = fused[:top_k]
        all_ids = set(t_ids) | set(i_ids)
        metadata = self._db.get_batch(list(all_ids))

        results = []
        for cid, score in keep:
            meta = metadata.get(cid, {})
            results.append(SearchResult(
                chunk_id=cid,
                text=meta.get("text"),
                image_path=meta.get("image_path"),
                score=score,
                text_score=t_dict.get(cid),
                image_score=i_dict.get(cid),
            ))
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _to_results(self, ids: list[str], scores: list[float],
                    top_k: int) -> list[SearchResult]:
        metadata = self._db.get_batch(ids)
        results = []
        for cid, score in zip(ids, scores):
            meta = metadata.get(cid, {})
            results.append(SearchResult(
                chunk_id=cid,
                text=meta.get("text"),
                image_path=meta.get("image_path"),
                score=score,
            ))
        return results
