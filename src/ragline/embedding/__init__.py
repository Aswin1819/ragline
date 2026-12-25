"""Embedders: local sentence-transformers (default), an OpenAI-compatible HTTP
provider (optional), and a deterministic hashing embedder for offline tests.

All return float32, L2-normalised vectors so that cosine similarity is a dot
product - every store relies on that.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from collections.abc import Sequence

import numpy as np

from ..interfaces import Embedder
from ..registry import register


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


_TOKEN = re.compile(r"[a-z0-9]+")


@register("embedder", "fake")
class HashingEmbedder(Embedder):
    """Feature-hashing bag of words (+ character trigrams).

    Not a toy: lexical-overlap vectors give sensible nearest neighbours, so
    offline tests exercise real retrieval behaviour - fast, deterministic,
    no model download. Obviously far weaker than a neural model.
    """

    def __init__(self, dim: int = 256, trigrams: bool = True) -> None:
        self.dim = dim
        self.trigrams = trigrams
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        toks = _TOKEN.findall(text.lower())
        feats = list(toks)
        if self.trigrams:
            for t in toks:
                padded = f"#{t}#"
                feats.extend(padded[i : i + 3] for i in range(len(padded) - 2))
        return feats

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for f in self._features(text):
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return l2_normalize(out)


_MODEL_CACHE: dict[tuple[str, str], object] = {}
_MODEL_LOCK = threading.Lock()


def load_sentence_transformer(model: str, device: str | None = None, cross_encoder: bool = False):
    """Process-wide model cache: loading MiniLM takes seconds, so the CLI,
    API server and benchmark grid all share one instance per model."""
    key = (("ce:" if cross_encoder else "") + model, device or "auto")
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            try:
                from sentence_transformers import CrossEncoder, SentenceTransformer
            except ImportError as e:  # pragma: no cover
                raise ImportError("Local models need `pip install ragline[local]`") from e
            cls = CrossEncoder if cross_encoder else SentenceTransformer
            _MODEL_CACHE[key] = cls(model, device=device)
        return _MODEL_CACHE[key]


@register("embedder", "sentence-transformers")
class SentenceTransformerEmbedder(Embedder):
    """Local embeddings (default ``all-MiniLM-L6-v2``: 384-d, fast on CPU).

    ``query_prefix``/``doc_prefix`` support instruction-tuned models such as
    e5 (``"query: "`` / ``"passage: "``) or bge.
    """

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        batch_size: int = 64,
        query_prefix: str = "",
        doc_prefix: str = "",
        max_seq_length: int | None = None,
    ) -> None:
        self._model = load_sentence_transformer(model, device)
        if max_seq_length:
            self._model.max_seq_length = max_seq_length
        self.name = model
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.batch_size = batch_size
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(
            [self.doc_prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        v = self._model.encode(
            [self.query_prefix + text], normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )
        return v[0].astype(np.float32)


@register("embedder", "openai-compatible")
class HTTPEmbedder(Embedder):
    """Any ``POST {base_url}/embeddings`` provider with the OpenAI wire format
    (OpenAI, Voyage, Together, a local TEI/vLLM server ...).

    The API key is read from the environment variable *named* by ``api_key_env``;
    secrets never live in pipeline configs.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        dim: int,
        api_key_env: str = "EMBEDDINGS_API_KEY",
        batch_size: int = 128,
        timeout: float = 60.0,
        price_per_mtok: float = 0.0,
    ) -> None:
        import httpx

        self.name, self.dim, self.batch_size = model, dim, batch_size
        self.price_per_mtok = price_per_mtok
        key = os.environ.get(api_key_env, "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            r = self._http.post("/embeddings", json={"model": self.name, "input": list(texts[i : i + self.batch_size])})
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
        return l2_normalize(np.array(out, dtype=np.float32).reshape(len(out), -1))
