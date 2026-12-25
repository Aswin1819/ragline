"""Postgres + pgvector store (the production default).

Same versioning model as the local store: every ingest writes a staging
version; ``activate`` flips a single-row pointer inside one transaction, so
readers switch from the old index to the new one atomically.

Index: HNSW with cosine distance (``vector_cosine_ops``), created per version
as a *partial* index (``WHERE version = '<v>'``) after the bulk load, which
is much faster than maintaining it during inserts. Metadata filters: equality
filters are pushed down as JSONB containment (``metadata @> ...``, GIN
indexed); range/``$in`` operators are applied in Python on an over-fetched
candidate set, using the exact same semantics as every other store
(:func:`ragline.interfaces.match_filters`).

The DSN comes from the ``dsn`` param or ``RAGLINE_PG_DSN`` (default matches
``docker compose up``: port 5507).
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from ..errors import NotFoundError
from ..interfaces import VectorStore, match_filters
from ..registry import register
from ..types import Chunk, ScoredChunk

DEFAULT_DSN = "postgresql://ragline:ragline@localhost:5507/ragline"


_VERSION_ID = re.compile(r"^v\d{8}-\d{6}-[0-9a-f]{6}$")


def _check_version_id(version: str) -> None:
    if not _VERSION_ID.match(version):
        raise NotFoundError(f"unknown version {version!r} (version ids look like v20260101-120000-abc123)")


@register("store", "pgvector")
class PgVectorStore(VectorStore):
    def __init__(
        self,
        dsn: str | None = None,
        schema: str = "ragline",
        keep_versions: int = 3,
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 64,
        ef_search: int = 100,
    ) -> None:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as e:  # pragma: no cover
            raise ImportError("pgvector store needs `pip install ragline[pgvector]`") from e
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", schema):
            raise ValueError("schema must be a simple identifier")
        self.schema, self.keep_versions = schema, keep_versions
        self.hnsw_m, self.hnsw_ef_construction, self.ef_search = hnsw_m, hnsw_ef_construction, ef_search
        self._conn = psycopg.connect(dsn or os.environ.get("RAGLINE_PG_DSN", DEFAULT_DSN), autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        s = schema
        self._conn.execute(f"""
          CREATE SCHEMA IF NOT EXISTS {s};
          CREATE TABLE IF NOT EXISTS {s}.meta (key TEXT PRIMARY KEY, value TEXT);
          CREATE TABLE IF NOT EXISTS {s}.versions (version TEXT PRIMARY KEY, created_at DOUBLE PRECISION,
              status TEXT, dim INT, fingerprint TEXT, note TEXT);
          CREATE TABLE IF NOT EXISTS {s}.docs (version TEXT, doc_id TEXT, uri TEXT, content_hash TEXT,
              source TEXT, metadata JSONB, PRIMARY KEY (version, doc_id));
          CREATE TABLE IF NOT EXISTS {s}.chunks (version TEXT, chunk_id TEXT, doc_id TEXT, idx INT, text TEXT,
              metadata JSONB, embedding vector, PRIMARY KEY (version, chunk_id));
          CREATE INDEX IF NOT EXISTS chunks_doc ON {s}.chunks (version, doc_id);
          CREATE INDEX IF NOT EXISTS chunks_meta ON {s}.chunks USING gin (metadata jsonb_path_ops);
          CREATE TABLE IF NOT EXISTS {s}.emb_cache (model TEXT, text_hash TEXT, embedding vector,
              PRIMARY KEY (model, text_hash));
          CREATE TABLE IF NOT EXISTS {s}.runs (run_id TEXT PRIMARY KEY, started_at DOUBLE PRECISION, data JSONB);
        """)

    def _x(self, sql: str, args: Sequence[Any] = ()) -> list[tuple]:
        cur = self._conn.execute(sql.replace("{s}", self.schema), args)
        return cur.fetchall() if cur.description else []

    # ------------------------------------------------------------ versions
    def create_version(self, dim: int, fingerprint: str, note: str = "") -> str:
        version = time.strftime("v%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self._x(
            "INSERT INTO {s}.versions VALUES (%s,%s,'staging',%s,%s,%s)", (version, time.time(), dim, fingerprint, note)
        )
        return version

    def activate(self, version: str) -> None:
        _check_version_id(version)  # it is interpolated into the partial-index DDL below
        dim = self._x("SELECT dim FROM {s}.versions WHERE version=%s", (version,))
        if not dim:
            raise NotFoundError(f"unknown version {version}")
        idx = "hnsw_" + re.sub(r"[^a-z0-9]", "_", version.lower())
        # Build the ANN index before the swap so the first query is already fast.
        self._x(
            f"CREATE INDEX IF NOT EXISTS {idx} ON {{s}}.chunks USING hnsw "
            f"((embedding::vector({int(dim[0][0])})) vector_cosine_ops) "
            f"WITH (m={self.hnsw_m}, ef_construction={self.hnsw_ef_construction}) "
            f"WHERE version = '{version}'"
        )
        with self._conn.transaction():
            self._x("UPDATE {s}.versions SET status='retired' WHERE status='active'")
            self._x("UPDATE {s}.versions SET status='active' WHERE version=%s", (version,))
            self._x(
                "INSERT INTO {s}.meta VALUES ('active', %s) ON CONFLICT (key) DO UPDATE SET value=excluded.value",
                (version,),
            )
        retired = [
            r[0] for r in self._x("SELECT version FROM {s}.versions WHERE status='retired' ORDER BY created_at DESC")
        ]
        for v in retired[max(self.keep_versions - 1, 0) :]:
            self.drop_version(v)

    def active_version(self) -> str | None:
        r = self._x("SELECT value FROM {s}.meta WHERE key='active'")
        return r[0][0] if r else None

    def list_versions(self) -> list[dict[str, Any]]:
        rows = self._x("""SELECT v.version, v.created_at, v.status, v.dim, v.fingerprint, v.note,
              (SELECT COUNT(*) FROM {s}.docs d WHERE d.version=v.version),
              (SELECT COUNT(*) FROM {s}.chunks c WHERE c.version=v.version)
            FROM {s}.versions v ORDER BY v.created_at DESC""")
        keys = ["version", "created_at", "status", "dim", "fingerprint", "note", "n_docs", "n_chunks"]
        return [dict(zip(keys, r)) for r in rows]

    def drop_version(self, version: str) -> None:
        if version == self.active_version():
            raise ValueError("refusing to drop the active version")
        idx = "hnsw_" + re.sub(r"[^a-z0-9]", "_", version.lower())
        with self._conn.transaction():
            self._x(f"DROP INDEX IF EXISTS {{s}}.{idx}")
            for t in ("chunks", "docs", "versions"):
                self._x(f"DELETE FROM {{s}}.{t} WHERE version=%s", (version,))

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
        with self._conn.transaction():
            self._x("DELETE FROM {s}.chunks WHERE version=%s AND doc_id=%s", (version, doc_id))
            self._x(
                """INSERT INTO {s}.docs VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (version, doc_id)
                       DO UPDATE SET uri=excluded.uri, content_hash=excluded.content_hash,
                       source=excluded.source, metadata=excluded.metadata""",
                (version, doc_id, uri, content_hash, source, json.dumps(metadata, default=str)),
            )
            with self._conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {self.schema}.chunks VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    [
                        (
                            version,
                            c.chunk_id,
                            doc_id,
                            c.index,
                            c.text,
                            json.dumps(c.metadata, default=str),
                            None if c.embedding is None else np.asarray(c.embedding, dtype=np.float32),
                        )
                        for c in chunks
                    ],
                )

    def copy_docs(self, src_version: str, dst_version: str, doc_ids: Iterable[str]) -> int:
        ids = list(doc_ids)
        with self._conn.transaction():
            self._x(
                """INSERT INTO {s}.docs SELECT %s, doc_id, uri, content_hash, source, metadata FROM {s}.docs
                       WHERE version=%s AND doc_id = ANY(%s) ON CONFLICT DO NOTHING""",
                (dst_version, src_version, ids),
            )
            cur = self._conn.execute(
                f"""INSERT INTO {self.schema}.chunks SELECT %s, chunk_id, doc_id, idx, text, metadata, embedding
                    FROM {self.schema}.chunks WHERE version=%s AND doc_id = ANY(%s) ON CONFLICT DO NOTHING""",
                (dst_version, src_version, ids),
            )
            return cur.rowcount

    # ------------------------------------------------------------ reads
    def documents(self, version: str | None = None) -> list[dict[str, Any]]:
        v = version or self.active_version()
        rows = self._x(
            """SELECT d.doc_id, d.uri, d.content_hash, d.source, d.metadata,
              (SELECT COUNT(*) FROM {s}.chunks c WHERE c.version=d.version AND c.doc_id=d.doc_id)
            FROM {s}.docs d WHERE d.version=%s ORDER BY d.doc_id""",
            (v,),
        )
        return [
            {
                "doc_id": r[0],
                "uri": r[1],
                "content_hash": r[2],
                "source": r[3],
                "metadata": r[4] or {},
                "n_chunks": r[5],
            }
            for r in rows
        ]

    def chunks(
        self, version: str | None = None, doc_id: str | None = None, with_embeddings: bool = False
    ) -> list[Chunk]:
        v = version or self.active_version()
        sql = (
            "SELECT chunk_id, doc_id, idx, text, metadata"
            + (", embedding" if with_embeddings else "")
            + " FROM {s}.chunks WHERE version=%s"
        )
        args: list[Any] = [v]
        if doc_id is not None:
            sql += " AND doc_id=%s"
            args.append(doc_id)
        rows = self._x(sql + " ORDER BY doc_id, idx", args)
        return [
            Chunk(
                chunk_id=r[0],
                doc_id=r[1],
                index=r[2],
                text=r[3],
                metadata=r[4] or {},
                embedding=(np.asarray(r[5]).tolist() if with_embeddings and r[5] is not None else None),
            )
            for r in rows
        ]

    def search(
        self, query_vec: np.ndarray, k: int, filters: dict[str, Any] | None = None, version: str | None = None
    ) -> list[ScoredChunk]:
        v = version or self.active_version()
        if v is None:
            return []
        dim = self._x("SELECT dim FROM {s}.versions WHERE version=%s", (v,))[0][0]
        eq = {key: val for key, val in (filters or {}).items() if not isinstance(val, dict)}
        rest = {key: val for key, val in (filters or {}).items() if isinstance(val, dict)}
        fetch = k * 5 if rest else k
        where, args = "version=%s", [np.asarray(query_vec, dtype=np.float32), v]
        if eq:
            where += " AND metadata @> %s::jsonb"
            args.append(json.dumps(eq))
        self._x(f"SET hnsw.ef_search = {max(self.ef_search, fetch)}")
        rows = self._x(
            f"""SELECT chunk_id, doc_id, idx, text, metadata,
                 1 - (embedding::vector({int(dim)}) <=> %s) AS sim
               FROM {{s}}.chunks WHERE {where}
               ORDER BY embedding::vector({int(dim)}) <=> %s LIMIT {int(fetch)}""",
            [args[0], *args[1:], args[0]],
        )
        out: list[ScoredChunk] = []
        for chunk_id, doc_id, idx, text, meta, sim in rows:
            if rest and not match_filters(meta or {}, rest):
                continue
            out.append(
                ScoredChunk(
                    chunk=Chunk(chunk_id=chunk_id, doc_id=doc_id, index=idx, text=text, metadata=meta or {}),
                    score=float(sim),
                    scores={"dense": float(sim)},
                    ranks={"dense": len(out) + 1},
                )
            )
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------ cache & runs
    def cache_get(self, model: str, text_hashes: Sequence[str]) -> dict[str, list[float]]:
        rows = self._x(
            "SELECT text_hash, embedding FROM {s}.emb_cache WHERE model=%s AND text_hash = ANY(%s)",
            (model, list(text_hashes)),
        )
        return {h: np.asarray(e).tolist() for h, e in rows}

    def cache_put(self, model: str, items: dict[str, list[float]]) -> None:
        with self._conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.schema}.emb_cache VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                [(model, h, np.asarray(v, dtype=np.float32)) for h, v in items.items()],
            )

    def save_run(self, run: dict[str, Any]) -> None:
        self._x(
            """INSERT INTO {s}.runs VALUES (%s,%s,%s) ON CONFLICT (run_id) DO UPDATE SET data=excluded.data""",
            (run["run_id"], run.get("started_at", time.time()), json.dumps(run, default=str)),
        )

    def load_runs(self) -> list[dict[str, Any]]:
        return [r[0] for r in self._x("SELECT data FROM {s}.runs ORDER BY started_at DESC")]

    def close(self) -> None:
        self._conn.close()
