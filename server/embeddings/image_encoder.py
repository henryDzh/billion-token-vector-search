import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

from server.config import IMAGE_MODEL_NAME, IMAGE_DIM, IMAGE_BATCH_SIZE
from server.embeddings.base import BaseEncoder


class ImageEncoder(BaseEncoder):
    def __init__(self, model_name: str = IMAGE_MODEL_NAME, device: str = "cpu"):
        self._model = CLIPModel.from_pretrained(model_name).to(device)
        self._processor = CLIPProcessor.from_pretrained(model_name)
        self._device = device

    def _load_images(self, sources: list[str]) -> list[Image.Image]:
        images = []
        for src in sources:
            img = Image.open(src).convert("RGB")
            images.append(img)
        return images

    def encode(self, image_paths: list[str]) -> np.ndarray:
        if not image_paths:
            return np.empty((0, self.dim), dtype=np.float32)
        images = self._load_images(image_paths)
        inputs = self._processor(images=images, return_tensors="pt").to(self._device)
        outputs = self._model.get_image_features(**inputs)
        embeddings = outputs.detach().cpu().numpy().astype(np.float32)
        # L2 normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings /= norms
        return embeddings

    def encode_batch(self, image_paths: list[str], batch_size: int = IMAGE_BATCH_SIZE) -> np.ndarray:
        if not image_paths:
            return np.empty((0, self.dim), dtype=np.float32)
        all_embeddings = []
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i : i + batch_size]
            all_embeddings.append(self.encode(batch))
        return np.concatenate(all_embeddings, axis=0)

    @property
    def dim(self) -> int:
        return IMAGE_DIM
