import sqlite3
import numpy as np
from typing import Optional

from server.config import DB_PATH


class MetadataDB:
    def __init__(self, db_path: str = str(DB_PATH)):
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._create_tables()

    def _create_tables(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                text TEXT,
                image_path TEXT,
                shard_id INTEGER NOT NULL,
                created_at REAL NOT NULL,
                deleted INTEGER DEFAULT 0
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_shard_id ON chunks(shard_id)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_deleted ON chunks(deleted)
        """)
        self._conn.commit()

    def insert(self, chunk_id: str, text: Optional[str], image_path: Optional[str],
               shard_id: int, created_at: float):
        self._conn.execute(
            "INSERT OR REPLACE INTO chunks (chunk_id, text, image_path, shard_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (chunk_id, text, image_path, shard_id, created_at),
        )
        self._conn.commit()

    def insert_batch(self, chunks: list[tuple[str, Optional[str], Optional[str], int, float]]):
        self._conn.executemany(
            "INSERT OR REPLACE INTO chunks (chunk_id, text, image_path, shard_id, created_at) VALUES (?, ?, ?, ?, ?)",
            chunks,
        )
        self._conn.commit()

    def get(self, chunk_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT chunk_id, text, image_path, shard_id, created_at FROM chunks WHERE chunk_id = ? AND deleted = 0",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "chunk_id": row[0], "text": row[1], "image_path": row[2],
            "shard_id": row[3], "created_at": row[4],
        }

    def get_batch(self, chunk_ids: list[str]) -> dict[str, dict]:
        if not chunk_ids:
            return {}
        placeholders = ",".join(["?"] * len(chunk_ids))
        rows = self._conn.execute(
            f"SELECT chunk_id, text, image_path, shard_id, created_at FROM chunks WHERE chunk_id IN ({placeholders}) AND deleted = 0",
            chunk_ids,
        ).fetchall()
        return {r[0]: {"chunk_id": r[0], "text": r[1], "image_path": r[2],
                       "shard_id": r[3], "created_at": r[4]} for r in rows}

    def soft_delete(self, chunk_id: str):
        self._conn.execute("UPDATE chunks SET deleted = 1 WHERE chunk_id = ?", (chunk_id,))
        self._conn.commit()

    def count_active(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM chunks WHERE deleted = 0").fetchone()[0]

    def list_by_shard(self, shard_id: int, offset: int = 0, limit: int = 1000) -> list[dict]:
        rows = self._conn.execute(
            "SELECT chunk_id, text, image_path, shard_id, created_at FROM chunks WHERE shard_id = ? AND deleted = 0 LIMIT ? OFFSET ?",
            (shard_id, limit, offset),
        ).fetchall()
        return [{"chunk_id": r[0], "text": r[1], "image_path": r[2],
                 "shard_id": r[3], "created_at": r[4]} for r in rows]

    def all_chunk_ids(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM chunks WHERE deleted = 0"
        ).fetchall()
        return [r[0] for r in rows]
