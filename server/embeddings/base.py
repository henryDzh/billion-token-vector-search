from abc import ABC, abstractmethod
import numpy as np


class BaseEncoder(ABC):
    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode inputs into a [N, dim] float32 array."""
        ...

    @abstractmethod
    def encode_batch(self, texts: list[str], batch_size: int) -> np.ndarray:
        """Encode with batching to control memory."""
        ...

    @property
    @abstractmethod
    def dim(self) -> int:
        ...
