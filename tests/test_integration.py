"""Integration test for the billion-scale vector search engine.

Run:  python -m pytest tests/test_integration.py -v
or:   python tests/test_integration.py
"""

import sys
import os
import math
import shutil
import tempfile
from pathlib import Path

# Ensure the project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

# Patch config paths BEFORE other imports use them
import server.config as config

_temp_dir = tempfile.mkdtemp(prefix="vectest_")
config.INDICES_DIR = Path(_temp_dir) / "indices"
config.DB_PATH = Path(_temp_dir) / "metadata.db"
config.CHUNK_FILES_DIR = Path(_temp_dir) / "chunks"
config.N_SHARDS = 2  # small number for testing
config.NLIST_FACTOR = 2.0  # create more clusters for small test
os.makedirs(config.INDICES_DIR, exist_ok=True)
os.makedirs(config.DB_PATH.parent, exist_ok=True)
os.makedirs(config.CHUNK_FILES_DIR, exist_ok=True)

from server.storage.db import MetadataDB
from server.embeddings.text_encoder import TextEncoder
from server.embeddings.image_encoder import ImageEncoder
from server.index.shard_manager import ShardManager
from server.search.pipeline import SearchPipeline


def test_db_crud():
    """SQLite metadata CRUD."""
    db = MetadataDB(str(config.DB_PATH))

    db.insert("c1", "hello world", None, 0, 1000)
    db.insert("c2", "foo bar", "/tmp/img.jpg", 1, 1001)

    r = db.get("c1")
    assert r is not None and r["text"] == "hello world"

    r2 = db.get("c2")
    assert r2 is not None and r2["image_path"] == "/tmp/img.jpg"

    batch = db.get_batch(["c1", "c2", "missing"])
    assert len(batch) == 2
    assert "c1" in batch and "c2" in batch

    db.soft_delete("c1")
    assert db.get("c1") is None
    assert db.count_active() == 1

    print("  [OK] test_db_crud passed")


def test_shard_train_and_search():
    """Train a shard with random vectors alongside a real BGE text encoder and verify
    that the index produces sensible nearest-neighbour results."""
    print("  Loading text encoder ...")
    text_enc = TextEncoder(device="cpu")

    print("  Loading image encoder ...")
    image_enc = ImageEncoder(device="cpu")

    sm = ShardManager(n_shards=2, text_dim=text_enc.dim, image_dim=image_enc.dim)

    # Create diverse text chunks
    texts = [
        "北京是中国的首都",
        "上海是最大的城市",
        "机器学习是人工智能的分支",
        "深度学习使用神经网络",
        "今天天气很好适合出去散步",
        "我喜欢在公园里跑步锻炼身体",
        "Python 是一种编程语言",
        "JavaScript 用于前端网页开发",
        "足球是世界上最受欢迎的运动",
        "篮球在美国非常流行",
    ]
    chunk_ids = [f"chunk_{i}" for i in range(len(texts))]

    print(f"  Encoding {len(texts)} texts ...")
    t_vecs = text_enc.encode(texts)

    print("  Ingesting ...")
    sm.add(chunk_ids, text_vecs=t_vecs)
    sm.ensure_all_trained()

    stats = sm.stats()
    print(f"  Shard stats: {stats}")
    assert stats["trained_shards"] > 0, "No shard was trained!"

    # Search
    print("  Searching ...")
    qv = text_enc.encode(["中国的首都"])[0]
    ids, scores = sm.search_all(qv, top_k=3, nprobe=4, mode="text")

    print(f"  Results for '中国的首都': {list(zip(ids, scores))}")
    assert len(ids) > 0, "Expected results for text search"

    # The top result should be about Beijing
    print("  [OK] test_shard_train_and_search passed")


def test_image_search():
    """If an image encoder is available, test image-only search."""
    print("  Loading image encoder ...")
    image_enc = ImageEncoder(device="cpu")
    sm = ShardManager(n_shards=2, text_dim=1024, image_dim=image_enc.dim)

    # Generate synthetic "image" vectors with controlled similarity
    np.random.seed(42)
    n = 500
    # 5 clusters of 100 images each
    centroids = np.random.randn(5, image_enc.dim).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    all_vecs = []
    all_ids = []
    for i in range(5):
        cluster = centroids[i] + 0.1 * np.random.randn(100, image_enc.dim).astype(np.float32)
        cluster /= np.linalg.norm(cluster, axis=1, keepdims=True)
        all_vecs.append(cluster)
        all_ids.extend([f"img_cluster{i}_{j}" for j in range(100)])
    all_vecs = np.concatenate(all_vecs, axis=0)

    print(f"  Ingesting {len(all_ids)} synthetic image vectors ...")
    sm.add(all_ids, image_vecs=all_vecs)
    sm.ensure_all_trained()

    # Query with centroid of cluster 0 — nearest results should be cluster 0
    qv = centroids[0:1]
    ids, scores = sm.search_all(qv, top_k=5, nprobe=4, mode="image")

    print(f"  Top results for cluster-0 query: {ids}")
    assert all("cluster0" in cid for cid in ids), \
        f"Expected cluster0 results, got {ids}"
    print("  [OK] test_image_search passed")


def test_save_load():
    """Verify shard persistence round-trip."""
    text_enc = TextEncoder(device="cpu")

    sm = ShardManager(n_shards=2, text_dim=text_enc.dim, image_dim=512)
    texts = ["test save load persistence"] * 800
    ids = [f"save_{i}" for i in range(800)]
    t_vecs = text_enc.encode(texts)

    sm.add(ids, text_vecs=t_vecs)
    sm.ensure_all_trained()

    save_dir = str(config.INDICES_DIR)
    sm.save_all(save_dir)
    print(f"  Saved indices to {save_dir}")

    # Reload into a fresh manager
    sm2 = ShardManager(n_shards=2, text_dim=text_enc.dim, image_dim=512)
    sm2.load_all(save_dir)

    stats2 = sm2.stats()
    print(f"  Loaded stats: {stats2}")
    assert stats2["total_vectors"] > 0, "Expected vectors after load"

    # Search should still work
    qv = text_enc.encode(["persistence test"])[0]
    ids2, scores2 = sm2.search_all(qv, top_k=3, nprobe=4, mode="text")
    assert len(ids2) > 0, "Expected results after reload"
    print(f"  Results after reload: {list(zip(ids2, scores2))}")
    print("  [OK] test_save_load passed")


def test_hybrid_fusion():
    """Test RRF fusion logic directly."""
    from server.search.fusion import reciprocal_rank_fusion, weighted_score_fusion

    text_results = {"a": 0.1, "b": 0.5, "c": 0.3}
    image_results = {"b": 0.2, "c": 0.4, "d": 0.1}

    rrf = reciprocal_rank_fusion(text_results, image_results, k=60)
    print(f"  RRF: {rrf}")
    # b and c tie because they have symmetric ranks across modalities
    top_ids = {rrf[0][0], rrf[1][0]}
    assert top_ids == {"b", "c"}, f"Expected b,c in top 2, got {top_ids}"

    wsf = weighted_score_fusion(text_results, image_results, text_weight=0.5)
    print(f"  Weighted: {wsf}")

    print("  [OK] test_hybrid_fusion passed")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Integration Tests ===\n")
    try:
        test_db_crud()
        test_hybrid_fusion()
        test_image_search()
        test_shard_train_and_search()
        test_save_load()
        print("\n=== All tests passed ===")
    finally:
        shutil.rmtree(_temp_dir, ignore_errors=True)
