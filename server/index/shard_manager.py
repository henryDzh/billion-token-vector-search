import hashlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from server.config import N_SHARDS, NPROBE, TOP_K, OVER_SAMPLING
from server.index.shard import Shard


class ShardManager:
    """Manages multiple Shard instances with consistent-hash routing."""

    def __init__(self, n_shards: int = N_SHARDS, text_dim: int = 1024,
                 image_dim: int = 512):
        self.n_shards = n_shards
        self.shards: list[Shard] = [
            Shard(i, text_dim, image_dim) for i in range(n_shards)
        ]

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------
    def _route(self, chunk_id: str) -> int:
        h = hashlib.md5(chunk_id.encode()).hexdigest()
        return int(h, 16) % self.n_shards

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------
    def add(self, chunk_ids: list[str],
            text_vecs: np.ndarray | None = None,
            image_vecs: np.ndarray | None = None):
        """Route chunks to shards and add vectors."""
        # Group by shard
        groups: dict[int, dict] = {}
        for i, cid in enumerate(chunk_ids):
            sid = self._route(cid)
            if sid not in groups:
                groups[sid] = {"ids": [], "tv": [], "iv": []}
            groups[sid]["ids"].append(cid)
            if text_vecs is not None:
                groups[sid]["tv"].append(text_vecs[i])
            if image_vecs is not None:
                groups[sid]["iv"].append(image_vecs[i])

        for sid, g in groups.items():
            tv = np.stack(g["tv"]).astype(np.float32) if g["tv"] else None
            iv = np.stack(g["iv"]).astype(np.float32) if g["iv"] else None
            self.shards[sid].add(g["ids"], tv, iv)

    def ensure_all_trained(self):
        for shard in self.shards:
            shard.ensure_trained()

    def get_shard_for_chunk(self, chunk_id: str) -> int:
        return self._route(chunk_id)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search_all(self, query_vec: np.ndarray, top_k: int = TOP_K,
                   nprobe: int = NPROBE, mode: str = "text") -> tuple[list[str], list[float]]:
        """Parallel search across all shards, then merge top results."""
        fetch_k = top_k * OVER_SAMPLING

        with ThreadPoolExecutor(max_workers=self.n_shards) as pool:
            futures = {
                pool.submit(shard.search, query_vec, fetch_k, nprobe, mode): shard.shard_id
                for shard in self.shards
            }
            all_ids: list[str] = []
            all_scores: list[float] = []
            for fut in as_completed(futures):
                ids, scores = fut.result()
                all_ids.extend(ids)
                all_scores.extend(scores)

        if not all_ids:
            return [], []

        # Merge and take top_k
        order = np.argsort(all_scores)
        keep = order[:top_k]
        return [all_ids[i] for i in keep], [all_scores[i] for i in keep]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_all(self, base_dir: str):
        for shard in self.shards:
            shard.save(base_dir)

    def load_all(self, base_dir: str):
        for shard in self.shards:
            shard.load(base_dir)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        total = sum(s.total_vectors for s in self.shards)
        trained = sum(1 for s in self.shards if s._text_trained)
        return {
            "n_shards": self.n_shards,
            "trained_shards": trained,
            "total_vectors": total,
        }
