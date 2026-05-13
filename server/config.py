import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# --- Embedding ---
TEXT_MODEL_NAME = "BAAI/bge-large-zh-v1.5"
TEXT_DIM = 1024
TEXT_MAX_LENGTH = 512
TEXT_BATCH_SIZE = 64

IMAGE_MODEL_NAME = "openai/clip-vit-base-patch32"
IMAGE_DIM = 512
IMAGE_BATCH_SIZE = 32

# --- Index ---
N_SHARDS = 8
NLIST_FACTOR = 0.05          # nlist = sqrt(N) * NLIST_FACTOR, tuned per shard
NPROBE = 16                   # coarse-stage probes
PQ_M = 64                     # PQ sub-vectors (must divide dim)
PQ_NBITS = 8                  # bits per PQ sub-vector

# --- Search ---
TOP_K = 100
OVER_SAMPLING = 3             # top_k * oversampling candidates before final rerank
RRF_K = 60                    # Reciprocal Rank Fusion constant

# --- Storage ---
INDICES_DIR = PROJECT_ROOT / "data" / "indices"
DB_PATH = PROJECT_ROOT / "data" / "db" / "metadata.db"
CHUNK_FILES_DIR = PROJECT_ROOT / "data" / "chunks"

# --- Server ---
HOST = "0.0.0.0"
PORT = 8000

os.makedirs(INDICES_DIR, exist_ok=True)
os.makedirs(DB_PATH.parent, exist_ok=True)
os.makedirs(CHUNK_FILES_DIR, exist_ok=True)
