"""FastAPI service (port 8107) - the same operations as the CLI, plus the
inspection endpoints the web UI uses. The UI itself is served on 3107 by
``ragline ui`` (or at ``/ui`` on this app for single-port setups).

Every state-changing request (POST) must carry the header ``X-Ragline: 1``.
A custom header forces browsers to send a CORS preflight, so a web page on
another origin cannot trigger an ingest or a version swap on a local API.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..errors import ConfigError, ConflictError, NotFoundError
from ..runtime.pipeline import Pipeline
from ..types import Answer, ScoredChunk

STATIC_DIR = Path(__file__).resolve().parent.parent / "web" / "static"


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(10, ge=1, le=200)
    mode: Literal["dense", "bm25", "hybrid"] | None = None
    rerank: bool | None = None
    filters: dict[str, Any] | None = None


class CompareConfig(BaseModel):
    label: str = ""
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    rerank: bool = False


class CompareRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(10, ge=1, le=100)
    filters: dict[str, Any] | None = None
    configs: list[CompareConfig] = Field(min_length=1, max_length=6)


def result_json(rank: int, sc: ScoredChunk) -> dict[str, Any]:
    c = sc.chunk
    return {
        "rank": rank,
        "chunk_id": c.chunk_id,
        "doc_id": c.doc_id,
        "uri": _public(c.metadata.get("uri", "")),
        "text": c.text,
        "metadata": _public(c.metadata),
        "score": sc.score,
        "scores": sc.scores,
        "ranks": sc.ranks,
    }


def answer_json(a: Answer) -> dict[str, Any]:
    return {
        "question": a.question,
        "text": a.text,
        "abstained": a.abstained,
        "abstain_reason": a.abstain_reason,
        "citations": [vars(c) for c in a.citations],
        "contexts": [result_json(i, sc) for i, sc in enumerate(a.contexts, start=1)],
        "usage": a.usage,
    }


CLIENT_HEADER = "X-Ragline"
_SECRET_KEY = re.compile(r"(^|_)(api_?key|token|secret|password|passwd)$", re.I)
_URL_PASSWORD = re.compile(r"(://[^:/@\s]+:)[^/\s]+@")  # greedy: a password may contain '@'
_KV_PASSWORD = re.compile(r"(\bpassword\s*=\s*)('[^']*'|\S+)", re.I)  # libpq "host=db password=x"


class _RevalidatingStatic(StaticFiles):
    """UI assets: let browsers cache, but revalidate (ETag) so an upgrade never shows stale JS/CSS."""

    def file_response(self, *args: Any, **kwargs: Any) -> Any:
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


def _public(obj: Any, key: str = "") -> Any:
    """Make stats safe to show: redact secrets and DSN passwords, and print local paths
    relative to the working directory (no home-directory paths in the UI or screenshots)."""
    if isinstance(obj, dict):
        return {k: _public(v, str(k)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_public(v, key) for v in obj]
    if not isinstance(obj, str):
        return obj
    if _SECRET_KEY.search(key) and obj:
        return "***"
    obj = _KV_PASSWORD.sub(r"\1***", _URL_PASSWORD.sub(r"\1***@", obj))
    if obj.startswith("file://") and len(obj) < 1000:
        path = unquote(urlsplit(obj).path)
        if re.match(r"^/[A-Za-z]:/", path):  # file:///C:/... on Windows
            path = path[1:]
        return _public(path, key)
    if len(obj) < 400 and os.path.isabs(obj):
        try:
            return Path(os.path.relpath(obj)).as_posix()
        except ValueError:  # another drive on Windows
            return Path(obj).name
    return obj


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"detail": message}, status_code=status)


def create_app(
    pipeline: Pipeline,
    bench_dir: Path | None = None,
    cors_origins: list[str] | None = None,
    close_on_shutdown: bool = False,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        if close_on_shutdown:
            pipeline.close()

    app = FastAPI(
        title="Ragline",
        version=__version__,
        description="Declarative, incremental, measurable RAG pipeline engine.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["http://localhost:3107", "http://127.0.0.1:3107"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", CLIENT_HEADER],
    )

    @app.middleware("http")
    async def require_client_header(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.method == "POST" and request.url.path.startswith("/api/") and CLIENT_HEADER not in request.headers:
            return _error(403, f"missing header {CLIENT_HEADER}: 1 (required on every POST, see the API docs)")
        return await call_next(request)

    # One mapping from errors to status codes for every route.
    @app.exception_handler(NotFoundError)
    async def not_found(_: Request, e: NotFoundError) -> JSONResponse:
        return _error(404, str(e))

    @app.exception_handler(ConfigError)
    async def bad_request(_: Request, e: ConfigError) -> JSONResponse:
        return _error(422, str(e))

    @app.exception_handler(ConflictError)
    async def conflict(_: Request, e: ConflictError) -> JSONResponse:
        return _error(409, str(e))

    @app.exception_handler(ImportError)
    async def missing_extra(_: Request, e: ImportError) -> JSONResponse:
        return _error(501, f"a feature needs an optional dependency: {e}")

    ingest_lock = threading.Lock()
    bench_dir = bench_dir or Path("bench/results")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        return _public(pipeline.stats())

    @app.get("/api/documents")
    def documents(q: str = "", limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> dict[str, Any]:
        docs = pipeline.store.documents()
        if q:
            ql = q.lower()
            docs = [d for d in docs if ql in d["doc_id"].lower() or ql in json.dumps(d["metadata"]).lower()]
        return {"total": len(docs), "items": _public(docs[offset : offset + limit])}

    @app.get("/api/documents/{doc_id:path}")
    def document(doc_id: str) -> dict[str, Any]:
        doc = next((d for d in pipeline.store.documents() if d["doc_id"] == doc_id), None)
        if doc is None:
            raise NotFoundError(f"document {doc_id!r} not in the active index")
        chunks = pipeline.store.chunks(doc_id=doc_id)
        return {
            "document": _public(doc),
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "index": c.index,
                    "text": c.text,
                    "metadata": _public(c.metadata),
                }
                for c in chunks
            ],
        }

    @app.post("/api/retrieve")
    def retrieve(req: RetrieveRequest) -> dict[str, Any]:
        res = pipeline.retrieve_detailed(req.query, k=req.k, mode=req.mode, rerank=req.rerank, filters=req.filters)
        return {
            "results": [result_json(i, sc) for i, sc in enumerate(res.results, start=1)],
            "timings_ms": res.timings_ms,
        }

    @app.post("/api/compare")
    def compare(req: CompareRequest) -> dict[str, Any]:
        runs = []
        for c in req.configs:
            res = pipeline.retrieve_detailed(req.query, k=req.k, mode=c.mode, rerank=c.rerank, filters=req.filters)
            runs.append(
                {
                    "label": c.label or f"{c.mode}{' + rerank' if c.rerank else ''}",
                    "mode": c.mode,
                    "rerank": c.rerank,
                    "timings_ms": res.timings_ms,
                    "results": [result_json(i, sc) for i, sc in enumerate(res.results, start=1)],
                }
            )
        return {"runs": runs}

    @app.post("/api/answer")
    def answer(req: RetrieveRequest) -> dict[str, Any]:
        try:
            return answer_json(
                pipeline.answer(req.query, k=req.k, mode=req.mode, rerank=req.rerank, filters=req.filters)
            )
        except (ImportError, ConfigError, NotFoundError, ConflictError):
            raise  # mapped by the handlers above
        except Exception as e:  # the LLM call itself (auth, network, rate limit): an upstream failure
            raise HTTPException(502, f"answer generation failed: {type(e).__name__}: {e}") from e

    @app.post("/api/ingest")
    def ingest(resume: bool = False, allow_mass_delete: bool = False) -> dict[str, Any]:
        if not ingest_lock.acquire(blocking=False):
            raise ConflictError("an ingest is already running")
        try:
            return pipeline.ingest(resume=resume, allow_mass_delete=allow_mass_delete).as_dict()
        finally:
            ingest_lock.release()

    @app.post("/api/versions/{version}/activate")
    def activate(version: str) -> dict[str, Any]:
        pipeline.activate(version)
        return {"active_version": version}

    @app.get("/api/bench")
    def bench() -> dict[str, Any]:
        runs = []
        for p in sorted(bench_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            runs.append(
                {
                    "name": data.get("name", p.stem),
                    "created_at": data.get("created_at"),
                    "rows": data.get("rows", []),
                    "datasets": data.get("datasets", {}),
                    "answers": data.get("answers", []),
                    "judge": data.get("judge"),
                }
            )
        return {"runs": runs}

    @app.get("/config.js")
    def config_js() -> Response:  # same-origin when the UI is served from /ui
        return Response('window.RAGLINE_API = "";', media_type="application/javascript")

    if STATIC_DIR.exists():
        app.mount("/ui", _RevalidatingStatic(directory=STATIC_DIR, html=True), name="ui")
    app.state.started_at = time.time()
    return app


def create_ui_app(api_url: str) -> FastAPI:
    """Static UI server for port 3107; points the browser at the API on 8107."""
    ui = FastAPI(title="Ragline UI")

    @ui.get("/config.js")
    def config_js() -> Response:
        return Response(f"window.RAGLINE_API = {json.dumps(api_url.rstrip('/'))};", media_type="application/javascript")

    ui.mount("/", _RevalidatingStatic(directory=STATIC_DIR, html=True), name="static")
    return ui
