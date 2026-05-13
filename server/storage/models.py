from pydantic import BaseModel
from typing import Optional
import time


class Chunk(BaseModel):
    chunk_id: str
    text: Optional[str] = None
    image_path: Optional[str] = None
    shard_id: int
    created_at: float = time.time()


class IngestRequest(BaseModel):
    chunks: list[dict]  # each dict has chunk_id, text (optional), image_path (optional)


class SearchRequest(BaseModel):
    query_text: Optional[str] = None
    query_image_path: Optional[str] = None
    top_k: int = 10
    mode: str = "text"  # "text", "image", "hybrid"
    text_weight: float = 0.5  # only for hybrid mode
    nprobe: int = 16


class SearchResult(BaseModel):
    chunk_id: str
    text: Optional[str] = None
    image_path: Optional[str] = None
    score: float
    text_score: Optional[float] = None
    image_score: Optional[float] = None


class SearchResponse(BaseModel):
    results: list[SearchResult]
    elapsed_ms: float
    mode: str
    total_searched: int
