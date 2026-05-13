"""百亿向量检索引擎 — FastAPI entry point."""

import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
import numpy as np

from server.config import HOST, PORT, INDICES_DIR, TOP_K, N_SHARDS, TEXT_DIM, IMAGE_DIM
from server.embeddings.text_encoder import TextEncoder
from server.embeddings.image_encoder import ImageEncoder
from server.index.shard_manager import ShardManager
from server.storage.db import MetadataDB
from server.storage.models import (
    IngestRequest, SearchRequest, SearchResponse, Chunk,
)
from server.search.pipeline import SearchPipeline


# ---------------------------------------------------------------------------
# State (initialised at startup)
# ---------------------------------------------------------------------------
text_enc: TextEncoder | None = None
image_enc: ImageEncoder | None = None
shard_mgr: ShardManager | None = None
db: MetadataDB | None = None
pipeline: SearchPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global text_enc, image_enc, shard_mgr, db, pipeline
    print("[init] Loading text encoder ...")
    text_enc = TextEncoder()
    print("[init] Loading image encoder ...")
    image_enc = ImageEncoder()
    print("[init] Initializing shard manager ...")
    shard_mgr = ShardManager(n_shards=N_SHARDS, text_dim=TEXT_DIM, image_dim=IMAGE_DIM)
    print("[init] Initializing metadata DB ...")
    db = MetadataDB()
    print("[init] Initializing search pipeline ...")
    pipeline = SearchPipeline(shard_mgr, db, text_enc, image_enc)

    # Restore persisted indices if present
    try:
        shard_mgr.load_all(str(INDICES_DIR))
        print(f"[init] Restored indices from {INDICES_DIR}")
    except Exception as e:
        print(f"[init] No persisted indices found ({e}), starting fresh.")

    yield

    # Shutdown: persist indices
    print("[shutdown] Persisting indices ...")
    try:
        shard_mgr.save_all(str(INDICES_DIR))
        print("[shutdown] Indices saved.")
    except Exception as e:
        print(f"[shutdown] Failed to save indices: {e}")


app = FastAPI(title="百亿向量检索引擎", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    stats = shard_mgr.stats()
    stats["db_chunks"] = db.count_active()
    return {"status": "ok", **stats}


@app.post("/ingest")
def ingest(req: IngestRequest):
    if not req.chunks:
        raise HTTPException(400, "Empty chunk list")

    chunk_ids = []
    texts = []
    image_paths = []

    for c in req.chunks:
        cid = c.get("chunk_id")
        if not cid:
            raise HTTPException(400, "Missing chunk_id")
        chunk_ids.append(cid)
        texts.append(c.get("text"))
        image_paths.append(c.get("image_path"))

    # Encode
    text_vecs = None
    image_vecs = None

    # Encode text: empty/None strings produce near-zero vectors — fine for the index
    text_vecs = text_enc.encode([t or "" for t in texts])

    # Encode image: only encode valid paths, fill the rest with zeros
    image_vecs = np.zeros((len(image_paths), IMAGE_DIM), dtype=np.float32)
    valid_idx = [i for i, p in enumerate(image_paths) if p]
    if valid_idx:
        valid_paths = [image_paths[i] for i in valid_idx]
        valid_embeddings = image_enc.encode(valid_paths)
        for j, idx in enumerate(valid_idx):
            image_vecs[idx] = valid_embeddings[j]

    # Ingest into shards
    shard_mgr.add(chunk_ids, text_vecs, image_vecs)
    shard_mgr.ensure_all_trained()

    # Persist metadata
    now = time.time()
    db_records = []
    for i, cid in enumerate(chunk_ids):
        sid = shard_mgr.get_shard_for_chunk(cid)
        db_records.append((cid, texts[i], image_paths[i], sid, now))
    db.insert_batch(db_records)

    return {"ingested": len(chunk_ids)}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if req.mode == "text" and not req.query_text:
        raise HTTPException(400, "text mode requires query_text")
    if req.mode == "image" and not req.query_image_path:
        raise HTTPException(400, "image mode requires query_image_path")
    if req.mode == "hybrid" and not req.query_text and not req.query_image_path:
        raise HTTPException(400, "hybrid mode requires at least one query")

    return pipeline.search(
        query_text=req.query_text,
        query_image_path=req.query_image_path,
        top_k=req.top_k,
        mode=req.mode,
        text_weight=req.text_weight,
        nprobe=req.nprobe,
    )


@app.delete("/chunks/{chunk_id}")
def delete_chunk(chunk_id: str):
    if not db.get(chunk_id):
        raise HTTPException(404, "Chunk not found")
    db.soft_delete(chunk_id)
    return {"deleted": chunk_id}


@app.get("/stats")
def stats():
    return {"total_chunks": db.count_active(), **shard_mgr.stats()}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.main:app", host=HOST, port=PORT, reload=False)
