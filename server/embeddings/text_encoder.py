import numpy as np
from sentence_transformers import SentenceTransformer

from server.config import TEXT_MODEL_NAME, TEXT_DIM, TEXT_MAX_LENGTH, TEXT_BATCH_SIZE
from server.embeddings.base import BaseEncoder


class TextEncoder(BaseEncoder):
    def __init__(self, model_name: str = TEXT_MODEL_NAME, device: str = "cpu"):
        self._model = SentenceTransformer(model_name, device=device)
        self._model.max_seq_length = TEXT_MAX_LENGTH

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=TEXT_BATCH_SIZE,
        )
        return embeddings.astype(np.float32)

    def encode_batch(self, texts: list[str], batch_size: int = TEXT_BATCH_SIZE) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=batch_size,
        )
        return embeddings.astype(np.float32)

    @property
    def dim(self) -> int:
        return TEXT_DIM
