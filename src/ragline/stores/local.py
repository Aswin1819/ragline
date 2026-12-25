"""Local vector store: SQLite for data, NumPy for search.

Why this exists: pgvector is the production default, but a laptop without
Docker (or a CI job, or a reviewer trying the project in 2 minutes) should
still get the full feature set - versioned indexes, atomic swap, embedding
cache, resumable runs - with zero services. Exact (brute-force) cosine search
over an in-memory float32 matrix is fast enough up to a few hundred thousand
chunks and, unlike ANN indexes, has perfect recall, which keeps benchmark
numbers about the *pipeline* rather than about index approximation.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import NotFoundError
from ..interfaces import VectorStore, match_filters
from ..registry import register
from ..types import Chunk, ScoredChunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS versions (
  version TEXT PRIMARY KEY, created_at REAL, status TEXT, dim INTEGER, fingerprint TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS docs (
  version TEXT, doc_id TEXT, uri TEXT, content_hash TEXT, source TEXT, metadata TEXT,
  PRIMARY KEY (version, doc_id));
CREATE TABLE IF NOT EXISTS chunks (
  version TEXT, chunk_id TEXT, doc_id TEXT, idx INTEGER, text TEXT, metadata TEXT, embedding BLOB,
  PRIMARY KEY (version, chunk_id));
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(version, doc_id);
CREATE TABLE IF NOT EXISTS emb_cache (model TEXT, text_hash TEXT, embedding BLOB, PRIMARY KEY (model, text_hash));
CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, started_at REAL, data TEXT);
"""


def _blob(vec: Sequence[float] | np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _vec(blob: bytes | None) -> list[float] | None:
    return None if blob is None else np.frombuffer(blob, dtype=np.float32).tolist()


@register("store", "local")
class LocalStore(VectorStore):
    def __init__(self, path: str | None = None, keep_versions: int = 3, state_dir: str = ".ragline") -> None:
        self.path = Path(path) if path else Path(state_dir) / "index.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.keep_versions = keep_versions
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)
        # version -> (matrix, chunks-without-embeddings); invalidated on write
        self._matrix_cache: dict[str, tuple[np.ndarray, list[Chunk]]] = {}

    # ------------------------------------------------------------ helpers
    def _q(self, sql: str, args: Sequence[Any] = ()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _tx(self, fn) -> Any:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                out = fn(self._db)
                self._db.execute("COMMIT")
                return out
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------ versions
    def create_version(self, dim: int, fingerprint: str, note: str = "") -> str:
        version = time.strftime("v%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self._tx(
            lambda db: db.execute(
                "INSERT INTO versions VALUES (?,?,?,?,?,?)", (version, time.time(), "staging", dim, fingerprint, note)
            )
        )
        return version

    def activate(self, version: str) -> None:
        """Atomic swap: one transaction flips the pointer and the statuses."""

        def fn(db: sqlite3.Connection) -> None:
            if not db.execute("SELECT 1 FROM versions WHERE version=?", (version,)).fetchone():
                raise NotFoundError(f"unknown version {version}")
            db.execute("UPDATE versions SET status='retired' WHERE status='active'")
            db.execute("UPDATE versions SET status='active' WHERE version=?", (version,))
            db.execute(
                "INSERT INTO meta VALUES ('active', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (version,)
            )

        self._tx(fn)
        self._gc()

    def _gc(self) -> None:
        """Keep the active version plus the newest ``keep_versions - 1`` retired ones (for rollback)."""
        retired = [
            r[0] for r in self._q("SELECT version FROM versions WHERE status='retired' ORDER BY created_at DESC")
        ]
        for v in retired[max(self.keep_versions - 1, 0) :]:
            self.drop_version(v)

    def active_version(self) -> str | None:
        row = self._q("SELECT value FROM meta WHERE key='active'")
        return row[0][0] if row else None

    def list_versions(self) -> list[dict[str, Any]]:
        rows = self._q("""SELECT v.version, v.created_at, v.status, v.dim, v.fingerprint, v.note,
                 (SELECT COUNT(*) FROM docs d WHERE d.version=v.version),
                 (SELECT COUNT(*) FROM chunks c WHERE c.version=v.version)
               FROM versions v ORDER BY v.created_at DESC""")
        keys = ["version", "created_at", "status", "dim", "fingerprint", "note", "n_docs", "n_chunks"]
        return [dict(zip(keys, r)) for r in rows]

    def version_info(self, version: str) -> dict[str, Any] | None:
        return next((v for v in self.list_versions() if v["version"] == version), None)

    def drop_version(self, version: str) -> None:
        if version == self.active_version():
            raise ValueError("refusing to drop the active version")

        def fn(db: sqlite3.Connection) -> None:
            db.execute("DELETE FROM chunks WHERE version=?", (version,))
            db.execute("DELETE FROM docs WHERE version=?", (version,))
            db.execute("DELETE FROM versions WHERE version=?", (version,))

        self._tx(fn)
        self._matrix_cache.pop(version, None)

    # ------------------------------------------------------------ writes
    def upsert_document(
        self,
        version: str,
        doc_id: str,
        uri: str,
        content_hash: str,
        source: str,
        metadata: dict[str, Any],
        chunks: list[Chunk],
    ) -> None:
        def fn(db: sqlite3.Connection) -> None:
            db.execute("DELETE FROM chunks WHERE version=? AND doc_id=?", (version, doc_id))
            db.execute(
                "INSERT OR REPLACE INTO docs VALUES (?,?,?,?,?,?)",
                (version, doc_id, uri, content_hash, source, json.dumps(metadata, default=str)),
            )
            db.executemany(
                "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        version,
                        c.chunk_id,
                        doc_id,
                        c.index,
                        c.text,
                        json.dumps(c.metadata, default=str),
                        None if c.embedding is None else _blob(c.embedding),
                    )
                    for c in chunks
                ],
            )

        self._tx(fn)
        self._matrix_cache.pop(version, None)

    def copy_docs(self, src_version: str, dst_version: str, doc_ids: Iterable[str]) -> int:
        ids = list(doc_ids)

        def fn(db: sqlite3.Connection) -> int:
            db.execute("CREATE TEMP TABLE IF NOT EXISTS _ids (doc_id TEXT PRIMARY KEY)")
            db.execute("DELETE FROM _ids")
            db.executemany("INSERT OR IGNORE INTO _ids VALUES (?)", [(i,) for i in ids])
            db.execute(
                """INSERT OR REPLACE INTO docs SELECT ?, doc_id, uri, content_hash, source, metadata
                          FROM docs WHERE version=? AND doc_id IN (SELECT doc_id FROM _ids)""",
                (dst_version, src_version),
            )
            cur = db.execute(
                """INSERT OR REPLACE INTO chunks SELECT ?, chunk_id, doc_id, idx, text, metadata, embedding
                          FROM chunks WHERE version=? AND doc_id IN (SELECT doc_id FROM _ids)""",
                (dst_version, src_version),
            )
            return cur.rowcount

        n = self._tx(fn)
        self._matrix_cache.pop(dst_version, None)
        return n

    # ------------------------------------------------------------ reads
    def _v(self, version: str | None) -> str | None:
        return version or self.active_version()

    def documents(self, version: str | None = None) -> list[dict[str, Any]]:
        v = self._v(version)
        rows = self._q(
            """SELECT d.doc_id, d.uri, d.content_hash, d.source, d.metadata,
                 (SELECT COUNT(*) FROM chunks c WHERE c.version=d.version AND c.doc_id=d.doc_id)
               FROM docs d WHERE d.version=? ORDER BY d.doc_id""",
            (v,),
        )
        return [
            {
                "doc_id": r[0],
                "uri": r[1],
                "content_hash": r[2],
                "source": r[3],
                "metadata": json.loads(r[4] or "{}"),
                "n_chunks": r[5],
            }
            for r in rows
        ]

    def chunks(
        self, version: str | None = None, doc_id: str | None = None, with_embeddings: bool = False
    ) -> list[Chunk]:
        v = self._v(version)
        cols = "chunk_id, doc_id, idx, text, metadata" + (", embedding" if with_embeddings else "")
        sql = f"SELECT {cols} FROM chunks WHERE version=?"
        args: list[Any] = [v]
        if doc_id is not None:
            sql += " AND doc_id=?"
            args.append(doc_id)
        sql += " ORDER BY doc_id, idx"
        return [
            Chunk(
                chunk_id=r[0],
                doc_id=r[1],
                index=r[2],
                text=r[3],
                metadata=json.loads(r[4] or "{}"),
                embedding=_vec(r[5]) if with_embeddings else None,
            )
            for r in self._q(sql, args)
        ]

    def _matrix(self, version: str) -> tuple[np.ndarray, list[Chunk]]:
        with self._lock:
            if version not in self._matrix_cache:
                rows = self._q(
                    "SELECT chunk_id, doc_id, idx, text, metadata, embedding FROM chunks "
                    "WHERE version=? AND embedding IS NOT NULL ORDER BY doc_id, idx",
                    (version,),
                )
                chunks = [
                    Chunk(chunk_id=r[0], doc_id=r[1], index=r[2], text=r[3], metadata=json.loads(r[4] or "{}"))
                    for r in rows
                ]
                mat = (
                    np.frombuffer(b"".join(r[5] for r in rows), dtype=np.float32).reshape(len(rows), -1)
                    if rows
                    else np.zeros((0, 1), dtype=np.float32)
                )
                self._matrix_cache[version] = (mat, chunks)
            return self._matrix_cache[version]

    def search(
        self, query_vec: np.ndarray, k: int, filters: dict[str, Any] | None = None, version: str | None = None
    ) -> list[ScoredChunk]:
        v = self._v(version)
        if v is None:
            return []
        mat, chunks = self._matrix(v)
        if not chunks:
            return []
        sims = mat @ np.asarray(query_vec, dtype=np.float32)
        if filters:
            mask = np.fromiter((match_filters(c.metadata, filters) for c in chunks), dtype=bool, count=len(chunks))
            sims = np.where(mask, sims, -np.inf)
        k = min(k, len(chunks))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [
            ScoredChunk(chunk=chunks[i], score=float(sims[i]), scores={"dense": float(sims[i])}, ranks={"dense": r + 1})
            for r, i in enumerate(top)
            if np.isfinite(sims[i])
        ]

    # ------------------------------------------------------------ embedding cache
    def cache_get(self, model: str, text_hashes: Sequence[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        hs = list(text_hashes)
        for i in range(0, len(hs), 500):
            part = hs[i : i + 500]
            rows = self._q(
                f"SELECT text_hash, embedding FROM emb_cache WHERE model=? AND text_hash IN "
                f"({','.join('?' * len(part))})",
                [model, *part],
            )
            out.update({h: _vec(b) for h, b in rows})
        return out

    def cache_put(self, model: str, items: dict[str, list[float]]) -> None:
        self._tx(
            lambda db: db.executemany(
                "INSERT OR REPLACE INTO emb_cache VALUES (?,?,?)", [(model, h, _blob(v)) for h, v in items.items()]
            )
        )

    # ------------------------------------------------------------ runs
    def save_run(self, run: dict[str, Any]) -> None:
        row = (run["run_id"], run.get("started_at", time.time()), json.dumps(run, default=str))
        self._tx(lambda db: db.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?)", row))

    def load_runs(self) -> list[dict[str, Any]]:
        return [json.loads(r[0]) for r in self._q("SELECT data FROM runs ORDER BY started_at DESC")]

    def close(self) -> None:
        with self._lock:
            self._db.close()
