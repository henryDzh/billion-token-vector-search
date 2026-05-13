import os
import math
import numpy as np
import faiss

from server.config import PQ_M, PQ_NBITS, NPROBE


class Shard:
    """A single FAISS shard holding an IVF+PQ index.

    Each shard maintains two independent FAISS indices — one for text vectors
    and one for image vectors — because their embedding dimensions differ.
    """

    MIN_TRAIN_VECTORS = 1000  # minimum vectors before training the index

    def __init__(self, shard_id: int, text_dim: int, image_dim: int,
                 nlist_factor: float = 0.05, pq_m: int = PQ_M,
                 pq_nbits: int = PQ_NBITS):
        self.shard_id = shard_id
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.nlist_factor = nlist_factor
        self.pq_m = pq_m
        self.pq_nbits = pq_nbits

        # Internal state
        self._text_ids: list[str] = []
        self._text_vecs: list[np.ndarray] = []
        self._image_ids: list[str] = []
        self._image_vecs: list[np.ndarray] = []

        # FAISS indices — built lazily after training
        self.text_index: faiss.IndexIVFPQ | None = None
        self.image_index: faiss.IndexIVFPQ | None = None
        self._text_trained = False
        self._image_trained = False

    # ------------------------------------------------------------------
    # Add
    # ------------------------------------------------------------------
    def add(self, chunk_ids: list[str],
            text_vecs: np.ndarray | None = None,
            image_vecs: np.ndarray | None = None):
        """Buffer vectors; training is deferred until enough data is gathered."""
        if text_vecs is not None and len(text_vecs) > 0:
            self._text_ids.extend(chunk_ids)
            self._text_vecs.append(text_vecs.astype(np.float32))
            if self._text_trained:
                self.text_index.add(text_vecs.astype(np.float32))
        if image_vecs is not None and len(image_vecs) > 0:
            self._image_ids.extend(chunk_ids)
            self._image_vecs.append(image_vecs.astype(np.float32))
            if self._image_trained:
                self.image_index.add(image_vecs.astype(np.float32))

    # ------------------------------------------------------------------
    # Train / build index
    # ------------------------------------------------------------------
    def ensure_trained(self):
        self._maybe_train_text()
        self._maybe_train_image()

    def _maybe_train_text(self):
        if self._text_trained or len(self._text_vecs) == 0:
            return
        all_vecs = np.concatenate(self._text_vecs, axis=0)
        if len(all_vecs) < self.MIN_TRAIN_VECTORS:
            return
        nlist = max(4, int(math.sqrt(len(all_vecs)) * self.nlist_factor))
        quantizer = faiss.IndexFlatL2(self.text_dim)
        self.text_index = faiss.IndexIVFPQ(
            quantizer, self.text_dim, nlist, self.pq_m, self.pq_nbits
        )
        self.text_index.train(all_vecs)
        self.text_index.add(all_vecs)
        self.text_index.nprobe = NPROBE
        self._text_trained = True
        self._text_vecs.clear()  # free memory after training

    def _maybe_train_image(self):
        if self._image_trained or len(self._image_vecs) == 0:
            return
        all_vecs = np.concatenate(self._image_vecs, axis=0)
        if len(all_vecs) < self.MIN_TRAIN_VECTORS:
            return
        nlist = max(4, int(math.sqrt(len(all_vecs)) * self.nlist_factor))
        quantizer = faiss.IndexFlatL2(self.image_dim)
        self.image_index = faiss.IndexIVFPQ(
            quantizer, self.image_dim, nlist, self.pq_m, self.pq_nbits
        )
        self.image_index.train(all_vecs)
        self.image_index.add(all_vecs)
        self.image_index.nprobe = NPROBE
        self._image_trained = True
        self._image_vecs.clear()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search(self, query_vec: np.ndarray, top_k: int, nprobe: int = NPROBE,
               mode: str = "text") -> tuple[list[str], list[float]]:
        """Search the shard. Returns (chunk_ids, scores)."""
        index = self.text_index if mode == "text" else self.image_index
        ids = self._text_ids if mode == "text" else self._image_ids
        if index is None or len(ids) == 0:
            return [], []

        index.nprobe = nprobe
        effective_k = min(top_k, index.ntotal)
        if effective_k == 0:
            return [], []

        query = query_vec.astype(np.float32).reshape(1, -1)
        distances, faiss_ids = index.search(query, effective_k)

        chunk_ids_out = []
        scores_out = []
        for dist, fid in zip(distances[0], faiss_ids[0]):
            if fid < 0 or fid >= len(ids):
                continue
            chunk_ids_out.append(ids[fid])
            scores_out.append(float(dist))
        return chunk_ids_out, scores_out

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, base_dir: str):
        os.makedirs(base_dir, exist_ok=True)
        prefix = os.path.join(base_dir, f"shard_{self.shard_id}")

        if self.text_index is not None:
            faiss.write_index(self.text_index, f"{prefix}_text.faiss")
        if self.image_index is not None:
            faiss.write_index(self.image_index, f"{prefix}_image.faiss")

        # Save id mappings
        for mode, ids in [("text", self._text_ids), ("image", self._image_ids)]:
            path = f"{prefix}_{mode}_ids.txt"
            with open(path, "w", encoding="utf-8") as f:
                for cid in ids:
                    f.write(cid + "\n")

    def load(self, base_dir: str):
        prefix = os.path.join(base_dir, f"shard_{self.shard_id}")

        text_faiss = f"{prefix}_text.faiss"
        if os.path.exists(text_faiss):
            self.text_index = faiss.read_index(text_faiss)
            self.text_index.nprobe = NPROBE
            self._text_trained = True

        image_faiss = f"{prefix}_image.faiss"
        if os.path.exists(image_faiss):
            self.image_index = faiss.read_index(image_faiss)
            self.image_index.nprobe = NPROBE
            self._image_trained = True

        for mode, store in [("text", self._text_ids), ("image", self._image_ids)]:
            path = f"{prefix}_{mode}_ids.txt"
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    store.extend(line.strip() for line in f)

    @property
    def total_vectors(self) -> int:
        t = self.text_index.ntotal if self.text_index is not None else 0
        i = self.image_index.ntotal if self.image_index is not None else 0
        return t + i
